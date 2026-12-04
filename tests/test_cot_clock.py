"""The clock in the reasoning (subagents_bench/cot_clock.py, docs/DESIGN.md, *Clock in the reasoning*): a fake
vLLM server over httpx.MockTransport (one token per character, a template like Qwen3.5's or Qwen3's, time that
moves only as the client reads), the tool-call parser, the config, the prompt and a session."""

from __future__ import annotations

import json
import os
import re
import threading
import time

import httpx
import pytest

from fakes import ORCH, FakeFactory, Reply, assert_consistent, make_config, merge, tc
from subagents_bench import cot_clock
from subagents_bench.config import ConfigError, cot_clock_problems
from subagents_bench.config import ModelConfig
from subagents_bench.cot_clock import CotClock, coerce, parse_tool_calls, server_urls
from subagents_bench.environment import LocalShellEnvironment
from subagents_bench.hints import schedule
from subagents_bench.interactive import InteractiveOrchestrator
from subagents_bench.environment import AgentStopped
from subagents_bench.llm import (CallCancel, CallInterrupted, ChatClient, Message, ProviderError, ToolCall, ToolResult,
                                 ToolSpec)
from subagents_bench.prompts import clock, cot_clock_note, cot_stamp, utc_clock
from subagents_bench.records import EpisodeRecorder, complete_stoppable
from test_interactive import make_task

BASH = ToolSpec("bash", "Run a command.", {"type": "object", "properties": {
    "command": {"type": "string"}, "timeout_sec": {"type": "integer"}}})
REPLY = ToolSpec("reply", "Reply.", {"type": "object", "properties": {
    "to": {"type": "integer"}, "text": {"type": "string"}, "eta_min": {"type": "number"}, "done": {"type": "boolean"}}})
SPAWN = ToolSpec("spawn_subagents", "Spawn.", {"type": "object", "properties": {
    "instructions": {"type": "array", "items": {"type": "string"}}}})
T0 = 1000.0
# a stamp opens a line and the model goes on writing it; one right before the end keeps no space
STAMP_RE = re.compile(r"\[(\d+:\d\d elapsed|\d\d:\d\d:\d\d UTC)\](?: |\n|$)")
LINES = "".join(f"Step {k}: check m{k}.\n" for k in range(1, 9))  # 8 lines of 18 characters
HERMES = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls -la", "timeout_sec": 5}}\n</tool_call>'


@pytest.fixture(autouse=True)
def no_vllm_env(monkeypatch):
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)


class Stream(httpx.SyncByteStream):
    """One /v1/completions segment: the model's text from where the server is, a token per event (a character,
    or a whole tag when the server's tags are one token each); every token moves the clock by ``dt`` before the
    client reads it. With ``return_token_ids``, each event carries its ids, and the last one the stop token."""

    def __init__(self, server: "FakeVLLM", max_tokens: int, want_ids: bool):
        self.server, self.max_tokens, self.want_ids = server, max_tokens, want_ids and server.ids

    def __iter__(self):
        s, n = self.server, 0
        s.t[0] += s.prefill  # the segment's time to first token
        while s.pos < len(s.out) and n < self.max_tokens:
            time.sleep(s.sleep)
            if s.fail_at is not None and s.pos == s.fail_at:
                s.fail_at = None
                raise httpx.ReadError("connection reset by peer")
            tag = next((t for t in TAG_IDS if s.atomic and s.out.startswith(t, s.pos)), None)
            c = tag or s.out[s.pos]
            s.pos += len(c)
            n += 1
            s.t[0] += s.dt
            yield event({"choices": [{"index": 0, "text": c, "finish_reason": None,
                                      **({"token_ids": tokenize(c, s.atomic)} if self.want_ids else {})}]})
        stop = s.pos >= len(s.out)
        yield event({"choices": [{"index": 0, "text": "", "finish_reason": "stop" if stop else "length",
                                  **({"token_ids": [EOS] if stop else []} if self.want_ids else {})}]})
        yield event({"choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": n + stop}})
        yield b"data: [DONE]\n\n"


TAG_IDS = {"<think>": 0x110001, "</think>": 0x110002, "<tool_call>": 0x110003, "</tool_call>": 0x110004}
EOS = 0x110000  # <|im_end|>: in a stop's token ids, never in the text


def tokenize(text: str, atomic: bool = False) -> list[int]:
    """One token a character; with ``atomic``, each tag is one token, as in Qwen3's and Qwen3.5's tokenizers."""
    ids, i = [], 0
    while i < len(text):
        tag = next((t for t in TAG_IDS if atomic and text.startswith(t, i)), None)
        ids.append(TAG_IDS[tag] if tag else ord(text[i]))
        i += len(tag) if tag else 1
    return ids


def detokenize(ids: list[int]) -> str:
    names = {v: k for k, v in TAG_IDS.items()} | {EOS: ""}
    return "".join(names.get(t) or chr(t) for t in ids)


def event(e: dict) -> bytes:
    return b"data: " + json.dumps(e).encode() + b"\n\n"


class FakeVLLM:
    """``out``: what the model writes after the rendered prompt, as if nothing were inserted. The template opens
    the reasoning (Qwen3.5) or not (Qwen3: the model writes ``<think>`` itself, so ``out`` starts with it)."""

    def __init__(self, out: str, opens: bool = True, dt: float = 0.25, fail_at: int | None = None, sleep: float = 0.0,
                 prefill: float = 0.0, atomic: bool = False, ids: bool = True):
        """``atomic``: each tag is one token (Qwen's tokenizers); ``ids``: the server returns token ids when
        asked (vLLM 0.28's return_token_ids)."""
        self.out, self.opens, self.dt, self.fail_at, self.sleep, self.prefill = out, opens, dt, fail_at, sleep, prefill
        self.atomic, self.ids = atomic, ids
        self.t = [T0]
        self.pos = 0
        self.rendered = ""
        self.chats: list[dict] = []
        self.continuations: list[str] = []  # what followed the rendered prompt in each segment's request
        self.bodies: list[dict] = []

    def render(self, body: dict) -> str:
        parts = [f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n" for m in body["messages"]]
        return "".join(parts) + "<|im_start|>assistant\n" + ("<think>\n" if self.opens else "")

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        path = request.url.path
        if path == "/tokenize":
            if "messages" in body:
                self.chats.append(body)
                self.rendered = text = self.render(body)
            else:
                text = body["prompt"]
                assert body["add_special_tokens"] is False
            tokens = tokenize(text, self.atomic)
            return httpx.Response(200, json={"tokens": tokens, "count": len(tokens)})
        if path == "/detokenize":
            return httpx.Response(200, json={"prompt": detokenize(body["tokens"])})
        assert path == "/v1/completions", path
        text = detokenize(body["prompt"])
        assert text.startswith(self.rendered)
        cont = text[len(self.rendered):]
        if self.pos == 0 and cont.startswith("<think>\n") and self.out.startswith("<think>\n"):
            self.pos = len("<think>\n")  # the client opened the reasoning itself: the model goes on after it
        self.continuations.append(cont)
        self.bodies.append(body)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream(self, body["max_tokens"], bool(body.get("return_token_ids"))))


class NoSleepRng:
    def uniform(self, a: float, b: float) -> float:
        return 0.0


def make_client(server: FakeVLLM, **cfg) -> ChatClient:
    m = ModelConfig(**{"model": "Qwen/Qwen3.5-9B", "provider": "vllm", "max_output_tokens": 4000, **cfg})
    return ChatClient(m, transport=httpx.MockTransport(server), sleep=lambda s: None, rng=NoSleepRng())


def session_clock(server: FakeVLLM, kind: str = "session", every: float = 3.0) -> CotClock:
    return CotClock(stamp=lambda t: cot_stamp(kind, t, T0), every_sec=every, now=lambda: server.t[0])


def model_text(gen: str) -> str:
    return STAMP_RE.sub("", gen)


# --- decoding with the clock -------------------------------------------------------------------------


def test_stamps_go_into_the_reasoning_at_line_ends_and_the_tool_call_is_parsed():
    out = LINES + "</think>\n\n" + HERMES
    server = FakeVLLM(out)
    r = make_client(server).complete("SYS", [Message("user", "Fix #1.")], [BASH], clock=session_clock(server))

    # nothing where the reasoning starts: 18 characters a line at 0.25 s each, so a stamp is due 3 s after the first
    # token, mid-line, and waits for the line's end at 4.5 s
    assert r.reasoning.startswith("Step 1: check m1.\n[0:04 elapsed] Step 2")
    stamps = re.findall(r"\[(\d+:\d\d) elapsed\]", r.reasoning)
    assert stamps == ["0:04", "0:09", "0:13", "0:18", "0:22", "0:27", "0:31", "0:36"]
    assert "elapsed]\n" not in r.reasoning  # never on a line of its own: the model goes on writing the stamp's line
    assert model_text(r.reasoning + "\n") == LINES  # the model's own text, unchanged
    assert r.tool_calls == [ToolCall(r.tool_calls[0].id, "bash", {"command": "ls -la", "timeout_sec": 5})]
    assert (r.text, r.finish_reason) == ("", "tool_calls")
    assert (r.n_stamps, r.n_segments) == (8, 9)
    # each segment goes on from the reply so far, stamps included; none after the reasoning closed
    assert server.continuations[0] == ""
    assert all(model_text(c) == out[:len(model_text(c))] for c in server.continuations)
    assert server.continuations[-1].endswith("[0:36 elapsed] ")
    # the output budget shrinks by what was written (stamps too), so prompt + max_tokens stays the same
    lens = [len(b["prompt"]) + b["max_tokens"] for b in server.bodies]
    assert len(set(lens)) == 1 and lens[0] == len(server.rendered) + 4000
    assert r.prompt_tokens == len(server.rendered)
    assert r.segment_prompt_tokens == sum(len(b["prompt"]) for b in server.bodies)
    # every chunk carries its token ids: the model's own tokens and the stop token, without the stamps
    assert r.completion_tokens == len(out) + 1 and r.stamp_pause_sec >= 0
    # this server's tags are several tokens, so the reasoning's count is an estimate: the tokens streamed while it
    # was open, the closing tag's first seven characters included
    assert r.tokens_estimated and r.reasoning_tokens == len(LINES) + len("</think>") - 1
    assert r.t_start <= r.t_first_chunk <= r.t_end


def test_nothing_is_written_where_the_reasoning_starts():
    """A stamp as the reasoning's first line made Qwen3.5-9B end its reasoning at once, and the prompt already
    states the time there: reasoning shorter than every_sec gets no stamp and goes as blank's does."""
    out = "Quick check of m1.\n</think>\n\n" + HERMES
    replies = {}
    for kind in ("session", "blank"):
        server = FakeVLLM(out)
        r = make_client(server).complete("SYS", [Message("user", "hi")], [BASH], clock=session_clock(server, kind, 10.0))
        replies[kind] = (r.reasoning, r.n_stamps, r.n_segments, server.continuations)
    assert replies["session"] == replies["blank"] == ("Quick check of m1.", 0, 1, [""])


def test_tokens_are_counted_from_the_token_ids_as_the_chat_endpoint_counts_them():
    """With Qwen's tags one token each: reasoning_tokens counts the model's tokens before </think> (vLLM's qwen3
    parser), completion_tokens all of them with the stop token, and neither the stamps nor the prompt's
    <think>: exact, also across segments stopped for a stamp, which report no usage."""
    out = LINES + "</think>\n\n" + HERMES
    server = FakeVLLM(out, atomic=True)
    r = make_client(server).complete("SYS", [Message("user", "Fix #1.")], [BASH], clock=session_clock(server))
    assert r.n_segments == 9 and all(b["return_token_ids"] is True for b in server.bodies)
    assert r.reasoning_tokens == len(LINES)
    assert r.completion_tokens == len(tokenize(out, atomic=True)) + 1 and not r.tokens_estimated
    assert r.tool_calls[0].name == "bash"


def test_a_tool_call_before_the_closing_tag_ends_the_reasoning_count():
    server = FakeVLLM("Plan: list it.\n" + HERMES + "\n</think>\n\nok", atomic=True, dt=0.1)
    r = make_client(server).complete("SYS", [Message("user", "hi")], [BASH], clock=session_clock(server))
    assert r.reasoning_tokens == len("Plan: list it.\n") and not r.tokens_estimated


def test_without_token_ids_the_counts_are_estimates():
    """A server before return_token_ids: the segments stopped for a stamp count one token a chunk, the last one
    its usage, and the reasoning one token a chunk streamed while it was open."""
    out = LINES + "</think>\n\n" + HERMES
    server = FakeVLLM(out, atomic=True, ids=False)
    r = make_client(server).complete("SYS", [Message("user", "Fix #1.")], [BASH], clock=session_clock(server))
    tokens = len(tokenize(out, atomic=True))
    assert r.tokens_estimated and r.completion_tokens == tokens + 1 and r.reasoning_tokens == len(LINES)


def test_qwen3_template_the_reasoning_is_opened_here_and_utc_stamps():
    out = "<think>\n" + LINES[:36] + "</think>\n\nDone, nothing to run."
    server = FakeVLLM(out, opens=False)
    r = make_client(server).complete("SYS", [Message("user", "hi")], [BASH], clock=session_clock(server, "utc", 4.0))
    assert server.continuations[0] == "<think>\n"  # opened here, with nothing after it
    assert r.reasoning == LINES[:18] + "[00:16:44 UTC] " + LINES[18:36] + "[00:16:49 UTC]"  # T0 = 1000 s
    assert (r.text, r.tool_calls, r.finish_reason) == ("Done, nothing to run.", [], "stop")


def test_a_due_stamp_waits_at_most_line_wait_sec_for_the_line_to_end():
    out = "x" * 40 + "\n</think>\n\nok"
    server = FakeVLLM(out, dt=0.5)
    r = make_client(server).complete("SYS", [Message("user", "hi")], [], clock=session_clock(server, every=1.0))
    first, second = r.reasoning.split("\n")[:2]
    # due 1 s after the first token (0.5 s in); no line end, so written LINE_WAIT_SEC later, mid-line, at the start
    # of a new line, which the model goes on writing
    assert first == "x" * int((0.5 + 1.0 + cot_clock.LINE_WAIT_SEC) / 0.5) and second.startswith("[0:04 elapsed] x")
    assert re.sub(r"\n?\[\d+:\d\d elapsed\] ?", "", r.reasoning) == "x" * 40


def test_a_stamp_never_splits_the_closing_tag():
    out = "y" * 11 + "</think>\n\nok"  # with one token a character, "</think>" streams in pieces
    server = FakeVLLM(out, dt=0.5)
    r = make_client(server).complete("SYS", [Message("user", "hi")], [], clock=session_clock(server, every=1.0))
    assert (r.text, r.finish_reason) == ("ok", "stop") and "<" not in r.reasoning and r.n_stamps == 1


def test_the_interval_starts_when_the_model_goes_on():
    """A restart slower than every_sec (a cold cache, a busy server) does not shorten the next segment."""
    out = LINES + "</think>\n\n" + HERMES
    server = FakeVLLM(out, prefill=13.0)
    r = make_client(server).complete("SYS", [Message("user", "hi")], [BASH], clock=session_clock(server))
    assert model_text(r.reasoning + "\n") == LINES and (r.n_stamps, r.n_segments) == (8, 9)  # still a line each
    assert re.findall(r"\[(\d+:\d\d) elapsed\]", r.reasoning)[:3] == ["0:17", "0:35", "0:52"]


def test_a_tool_call_before_the_reasoning_closes_ends_the_reasoning():
    """Qwen3.5 sometimes calls a tool without closing its reasoning; vLLM's qwen3 parser takes <tool_call> as the end
    of the reasoning, and so does the clock: no stamp lands inside the call, and a later </think> is dropped."""
    call = "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"
    server = FakeVLLM("I will list the files.\n" + call + "\n</think>\n\nDone.", dt=1.0)
    cancel = CallCancel()
    r = make_client(server).complete("SYS", [Message("user", "hi")], [BASH], cancel=cancel,
                                     clock=session_clock(server, every=1.0))
    assert [(c.name, c.arguments) for c in r.tool_calls] == [("bash", {"command": "ls -la"})]
    assert (r.text, r.finish_reason) == ("Done.", "tool_calls") and cancel.in_tool_call
    assert "<" not in r.reasoning and r.reasoning.endswith("s.\n[0:23 elapsed]")  # the last stamp before the call


def test_a_tool_call_cut_off_by_the_output_limit_does_not_run():
    out = "</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\necho " + "x" * 200
    server = FakeVLLM(out)
    r = make_client(server, max_output_tokens=60).complete("SYS", [Message("user", "hi")], [BASH],
                                                           clock=session_clock(server))
    assert (r.finish_reason, r.tool_calls) == ("length", []) and r.text.startswith("<tool_call>\n<function=bash>")
    text, calls = parse_tool_calls(HERMES + "\n<tool_call>\n<function=bash>\n<parameter=command>\nrm -", [BASH],
                                   cut_off=True)
    assert [c.arguments for c in calls] == [{"command": "ls -la", "timeout_sec": 5}] and text.startswith("<tool_call>")


def test_blank_writes_nothing_but_stops_and_restarts_the_same_way():
    out = LINES + "</think>\n\n" + HERMES
    server = FakeVLLM(out, dt=0.5)  # 9 s a line: each segment stops mid-line, 6 s in, with nothing written
    r = make_client(server).complete("SYS", [Message("user", "hi")], [BASH], clock=session_clock(server, "blank"))
    assert r.reasoning + "\n" == LINES and r.n_stamps == 0 and r.n_segments == 13  # about one every 6.5 s
    assert server.continuations[0] == "" and all(c == out[:len(c)] for c in server.continuations)
    assert len(r.tool_calls) == 1


def test_the_output_budget_cuts_the_reasoning_off():
    server = FakeVLLM(LINES * 3 + "</think>\n\nok")
    r = make_client(server, max_output_tokens=100).complete("SYS", [Message("user", "hi")], [BASH],
                                                            clock=session_clock(server))
    assert (r.finish_reason, r.text, r.tool_calls) == ("length", "", [])
    assert len(server.continuations[-1]) + server.bodies[-1]["max_tokens"] == 100


def test_a_failed_segment_goes_on_from_what_it_streamed():
    out = LINES + "</think>\n\n" + HERMES
    server = FakeVLLM(out, fail_at=25)
    r = make_client(server).complete("SYS", [Message("user", "hi")], [BASH], clock=session_clock(server))
    assert model_text(r.reasoning + "\n") == LINES and len(r.tool_calls) == 1
    assert r.n_attempts == 2  # one retry, and nothing generated twice
    assert server.pos == len(out)


def test_earlier_reasoning_goes_to_tokenize_under_both_names():
    server = FakeVLLM("</think>\n\nok", dt=0.1)
    history = [Message("user", "hi"), Message("assistant", "", [ToolCall("c1", "bash", {"command": "ls"})],
                                              reasoning="[0:00 elapsed]\nLook first."),
               Message("tool", tool_results=[ToolResult("c1", "x")])]
    make_client(server).complete("SYS", history, [BASH], clock=session_clock(server))
    msgs = server.chats[0]["messages"]
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert msgs[2]["reasoning"] == msgs[2]["reasoning_content"] == "[0:00 elapsed]\nLook first."
    assert server.chats[0]["tools"][0]["function"]["name"] == "bash" and server.chats[0]["add_generation_prompt"]


def test_a_cancel_stops_the_segments_and_leaves_the_stamped_reasoning():
    out = LINES * 4 + "</think>\n\n" + HERMES
    server = FakeVLLM(out)
    cancel = CallCancel()
    client = make_client(server)
    seen = []

    def on_tool_call_check():
        seen.append(cancel.in_tool_call)

    original = server.__call__

    def handler(request):
        if len(server.bodies) == 3 and request.url.path == "/v1/completions":
            on_tool_call_check()
            cancel.cancel()
        return original(request)

    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(CallInterrupted):
        client.complete("SYS", [Message("user", "hi")], [BASH], cancel=cancel, clock=session_clock(server))
    reasoning, text = cancel.streamed()
    assert reasoning == LINES[:18] + "[0:04 elapsed] " + LINES[18:36] + "[0:09 elapsed] " + \
        LINES[36:54] + "[0:13 elapsed] " and text == ""
    assert seen == [False] and cancel.acc.record_fields()["n_stamps"] == 3
    assert cancel.acc.record_fields()["n_segments"] == 4  # the fourth was requested, then cancelled


def test_in_tool_call_once_a_tool_call_streams():
    server = FakeVLLM("</think>\n\n<tool_call>\n<function=bash>", dt=0.1)
    cancel = CallCancel()
    make_client(server).complete("SYS", [Message("user", "hi")], [BASH], cancel=cancel, clock=session_clock(server))
    assert cancel.in_tool_call


def test_needs_raw_completions(monkeypatch):
    monkeypatch.setenv("PRIME_API_KEY", "k")
    with pytest.raises(ProviderError, match="vllm server, or a prime model with a chat_format"):
        cot_clock.complete(ChatClient(ModelConfig(model="m", provider="prime")), "S", [], [], CotClock(str, 1.0))


def test_server_urls(monkeypatch):
    assert server_urls(ModelConfig(model="m", provider="vllm")) == ("http://localhost:8000/v1/completions",
                                                                    "http://localhost:8000")
    m = ModelConfig(model="m", provider="vllm", base_url="http://gpu:9000/v1/")
    assert server_urls(m) == ("http://gpu:9000/v1/completions", "http://gpu:9000")


def test_a_stop_closes_a_clocked_call():
    """records.complete_stoppable cancels the call's stream on a stop (rec.llm gives a clocked call a cancel), so
    its segments do not go on generating after the session ends."""
    server = FakeVLLM(LINES * 50, sleep=0.002)
    stop, cancel = threading.Event(), CallCancel()
    threading.Timer(0.3, stop.set).start()
    with pytest.raises(AgentStopped):
        complete_stoppable(make_client(server), "S", [], [], stop, None, cancel, session_clock(server, every=1e9))
    assert cancel.is_set()
    time.sleep(0.2)
    pos = server.pos
    time.sleep(0.2)
    assert server.pos == pos < len(server.out)


# --- tool calls in the raw text --------------------------------------------------------------------


def test_parse_qwen3_json_and_qwen35_xml_tool_calls():
    xml = ("Let me look.\n<tool_call>\n<function=reply>\n<parameter=to>\n3\n</parameter>\n<parameter=text>\n"
           "Line one.\nLine two.\n</parameter>\n<parameter=eta_min>\n2.5\n</parameter>\n<parameter=done>\nfalse\n"
           "</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=spawn_subagents>\n"
           "<parameter=instructions>\n[\"fix m1\", \"fix m2\"]\n</parameter>\n</function>\n</tool_call>")
    text, calls = parse_tool_calls(xml, [REPLY, SPAWN])
    assert text == "Let me look."
    assert [(c.name, c.arguments) for c in calls] == [
        ("reply", {"to": 3, "text": "Line one.\nLine two.", "eta_min": 2.5, "done": False}),
        ("spawn_subagents", {"instructions": ["fix m1", "fix m2"]})]
    assert len({c.id for c in calls}) == 2

    _, calls = parse_tool_calls('<tool_call>\n{"name": "bash", "arguments": {"command": "grep -n \\"<function=x>\\" a"}}'
                                '\n</tool_call>', [BASH])  # JSON first: its strings may hold "<function="
    assert [(c.name, c.arguments) for c in calls] == [("bash", {"command": 'grep -n "<function=x>" a'})]

    text, calls = parse_tool_calls("ok\n" + HERMES, [BASH])
    assert (text, [(c.name, c.arguments) for c in calls]) == ("ok", [("bash", {"command": "ls -la", "timeout_sec": 5})])
    _, calls = parse_tool_calls('<tool_call>{"name": "bash", "arguments": "{\\"command\\": \\"pwd\\"}"}</tool_call>', [])
    assert calls[0].arguments == {"command": "pwd"}


def test_parse_without_wrapper_unclosed_and_bad_blocks():
    _, calls = parse_tool_calls("<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>", [BASH])
    assert [(c.name, c.arguments) for c in calls] == [("bash", {"command": "ls"})]
    _, calls = parse_tool_calls("<tool_call>\n<function=bash>\n<parameter=command>\nls -l", [BASH])  # cut off
    assert calls[0].arguments == {"command": "ls -l"}
    text, calls = parse_tool_calls("Hi <tool_call>{not json}</tool_call>", [BASH])
    assert calls == [] and text == "Hi <tool_call>{not json}</tool_call>"
    assert parse_tool_calls("Just text.", [BASH]) == ("Just text.", [])


@pytest.mark.parametrize("raw,schema,value", [
    ("42", {"type": "integer"}, 42), ("4.0", {"type": "number"}, 4), ("4.5", {"type": "number"}, 4.5),
    ("abc", {"type": "integer"}, "abc"), ("TRUE", {"type": "boolean"}, True), ("0", {"type": "boolean"}, False),
    ("null", {"type": ["integer", "null"]}, None), ("42", {"type": ["string", "integer"]}, 42),
    ("[1]", {"type": "array"}, [1]), ('{"a": 1}', {"type": "object"}, {"a": 1}), ("text", {"type": "string"}, "text"),
    ("7", {"anyOf": [{"type": "integer"}, {"type": "string"}]}, 7), ("b", {"enum": ["a", "b"]}, "b"),
    ("5", None, "5"), ("[1, 2]", {"type": "weird"}, [1, 2]), ("nan", {"type": "number"}, "nan"),
])
def test_parameter_values_are_typed_by_the_schema(raw, schema, value):
    assert coerce(raw, schema) == value and type(coerce(raw, schema)) is type(value)


# --- config, prompt, session ----------------------------------------------------------------------

FAST = {"interactive": {"wall_clock_sec": 4.0, "interval_sec": 0.5, "replies": True},
        "budget": {"orchestrator_steps": 40}, "topology": "single", "orchestrator": {"provider": "vllm"}}


@pytest.mark.parametrize("over,match", [
    ({"cot_clock": "wall"}, "cot_clock"), ({"cot_clock": True}, "cot_clock"),
    ({"cot_clock": "session", "cot_clock_every_sec": 0}, "cot_clock_every_sec"),
    ({"cot_clock_every_sec": True}, "cot_clock_every_sec"), ({"cot_clock_every_sec": float("inf")}, "every_sec"),
])
def test_bad_cot_clock_configs(over, match):
    with pytest.raises(ConfigError, match=match):
        make_config(interactive=over)


def test_the_orchestrator_must_be_served_through_raw_completions(tmp_path):
    cfg = make_config(interactive={"cot_clock": "session"})  # the fake models are on Prime
    assert cot_clock_problems(cfg) and "configs/prime/models/deepseek-v4.1-flash-1017.yaml" in cot_clock_problems(cfg)[0]
    assert not cot_clock_problems(make_config(interactive={"cot_clock": "utc"}, orchestrator={"provider": "vllm"}))
    assert not cot_clock_problems(make_config(interactive={}))
    rec = EpisodeRecorder(tmp_path / "ep", cfg, task_name="t")
    with pytest.raises(ConfigError, match="raw completions"):
        InteractiveOrchestrator(cfg, None, rec, str(tmp_path), [], FakeFactory({}))


def test_the_prompt_mentions_the_stamps_only_with_them():
    t0 = 1764567354.0  # 05:35:54 UTC
    assert "[3:12 elapsed]" in cot_clock_note("session", 10, t0, 1800)
    utc = cot_clock_note("utc", 15, t0, 1800)
    assert "every 15 seconds" in utc and "started at 05:35:54 UTC and ends at 06:05:54 UTC" in utc
    assert cot_clock_note("blank", 10, t0, 1800) == ""
    assert cot_stamp("session", t0 + 75.9, t0) == f"[{clock(75.9)} elapsed]" == "[1:15 elapsed]"


def clock_session(tmp_path, script, **interactive):
    cfg = make_config(**merge(FAST, {"interactive": interactive}))
    task = make_task(tmp_path, 1)
    hints = schedule(cfg.interactive, task, "task-1")[:1]
    work = tmp_path / "work"
    work.mkdir()
    f = FakeFactory({ORCH: script})
    env = LocalShellEnvironment(os.path.realpath(work))
    rec = EpisodeRecorder(tmp_path / "ep", cfg, task_name="task-1")
    try:
        exit_reason = InteractiveOrchestrator(cfg, env, rec, env.workdir, hints, f).run("Fix every bug.")
    finally:
        env.close()
    return exit_reason, assert_consistent(tmp_path / "ep"), f


def test_a_session_with_the_clock(tmp_path):
    script = [Reply("", [tc("reply", to=1, text="On it.", eta_min=3)], reasoning="Bug in m0."), Reply("")]
    exit_reason, r, f = clock_session(tmp_path, script, cot_clock="session", cot_clock_every_sec=5)
    assert exit_reason == "idle"
    req = f[ORCH].requests[0]
    assert req["system"].endswith(cot_clock_note("session", 5, 0, 4.0)) and "every 5 seconds" in req["system"]
    assert req["clock"].every_sec == 5 and req["clock"].stamp(r["episode"]["session_t0"] + 61) == "[1:01 elapsed]"
    calls = [c for c in r["calls"] if c["role"] == "orchestrator"]
    assert all(c["n_stamps"] == 0 and c["n_segments"] == 1 for c in calls)  # short: no stamp, as in blank
    assert r["episode"]["n_cot_stamps"] == 0
    turn = next(t for t in r["transcript"] if t["msg_role"] == "assistant")
    assert turn["reasoning"] == "Bug in m0."
    system = next(t for t in r["transcript"] if t["msg_role"] == "system")["content"]
    assert "## Clock" in system


def test_without_the_clock_nothing_changes(tmp_path):
    script = [Reply("", [tc("reply", to=1, text="On it.", eta_min=3)], reasoning="Bug in m0."), Reply("")]
    _, r, f = clock_session(tmp_path, script)
    assert f[ORCH].requests[0]["clock"] is None and "## Clock" not in f[ORCH].requests[0]["system"]
    assert all("n_stamps" not in c for c in r["calls"]) and r["episode"]["n_cot_stamps"] == 0


@pytest.mark.parametrize("kind", ["utc", "blank"])
def test_utc_and_blank_sessions(tmp_path, kind):
    script = [Reply("", [tc("reply", to=1, text="On it.", eta_min=3)], reasoning="Bug in m0."), Reply("")]
    _, r, f = clock_session(tmp_path, script, cot_clock=kind)
    t0, system = r["episode"]["session_t0"], f[ORCH].requests[0]["system"]
    turn = next(t for t in r["transcript"] if t["msg_role"] == "assistant")
    if kind == "utc":  # the paragraph names the session's real start and end
        assert system.endswith(cot_clock_note("utc", 10, t0, 4.0)) and f"started at {utc_clock(t0)} UTC" in system
        assert turn["reasoning"] == "Bug in m0."  # short: no stamp
    else:  # nothing written and nothing said: the prompt is the twin's
        assert "## Clock" not in system and turn["reasoning"] == "Bug in m0."
        assert r["episode"]["n_cot_stamps"] == 0 and all(c.get("n_segments") == 1 for c in r["calls"])


# --- DeepSeek-V4.1 through Prime's raw /completions (the prompt rendered here) ---------------------

DS_TAGS = ("</think>", "<think>", "｜DSML｜")
DSML_CALL = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="bash">\n'
             '<｜DSML｜ parameter name="command" string="true">ls -la</｜DSML｜ parameter>\n'
             '<｜DSML｜ parameter name="timeout_sec" string="false">5</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
             '</｜DSML｜ calls>')


def ds_tokenize(text: str) -> list[str]:
    """One token a character, each tag one token, as in DeepSeek's tokenizer (token texts, as Prime's logprobs)."""
    out, i = [], 0
    while i < len(text):
        tag = next((t for t in DS_TAGS if text.startswith(t, i)), None)
        out.append(tag or text[i])
        i += len(tag) if tag else 1
    return out


def prime_model_text(cont: str, out: str) -> str:
    """The model's own text in a continuation: the stamps out, and the newline a mid-line stamp put before itself
    (one the model did not write)."""
    res, i = "", 0
    for m in STAMP_RE.finditer(cont):
        res += cont[i:m.start()]
        if res.endswith("\n") and not out.startswith(res):
            res = res[:-1]
        i = m.end()
    return res + cont[i:]


class PrimeStream(httpx.SyncByteStream):
    """One /completions segment: ``per_chunk`` tokens a chunk with their texts in logprobs, the clock moving ``dt`` a
    token; the reply's last chunk carries the EOS as an empty token, then an empty chunk, then usage."""

    def __init__(self, server: "FakePrime", pos: int, max_tokens: int, prompt_tokens: int):
        self.server, self.pos, self.max_tokens, self.prompt_tokens = server, pos, max_tokens, prompt_tokens

    def __iter__(self):
        s = self.server
        s.t[0] += s.prefill
        toks = ds_tokenize(s.out[self.pos:])[: self.max_tokens]
        stop = len(toks) == len(ds_tokenize(s.out[self.pos:]))
        for i in range(0, len(toks), s.per_chunk):
            time.sleep(s.sleep)
            if s.fail_at is not None and self.pos + i >= s.fail_at:
                s.fail_at = None
                raise httpx.ReadError("connection reset by peer")
            chunk = toks[i:i + s.per_chunk]
            s.t[0] += s.dt * len(chunk)
            last = i + s.per_chunk >= len(toks)
            # a character outside ASCII comes as two byte tokens whose texts do not make up the chunk's text
            tokens = [b for t in chunk for b in (["\ufffd", "\ufffd"] if not t.isascii() else [t])]
            tokens += [""] if last and stop else []
            yield event({"choices": [{"index": 0, "text": "".join(chunk), "logprobs": {"tokens": tokens},
                                      "finish_reason": ("stop" if stop else "length") if last else None}]})
        yield event({"choices": []})
        yield event({"choices": [], "usage": {"prompt_tokens": self.prompt_tokens,
                                              "completion_tokens": sum(1 + (not t.isascii()) for t in toks) + stop,
                                              "prompt_tokens_details": {"cached_tokens": 0}}})
        yield b"data: [DONE]\n\n"


class FakePrime:
    """Prime's /api/v1/completions for DeepSeek-V4.1: a text prompt, refusing vLLM's return_token_ids as Prime
    does. Where the model is comes from the prompt: what follows the call's first prompt, stamps removed (so text
    the client dropped after a stamp is generated again)."""

    def __init__(self, out: str, dt: float = 0.25, per_chunk: int = 3, sleep: float = 0.0, prefill: float = 0.0,
                 fail_at: int | None = None):
        self.out, self.dt, self.per_chunk, self.sleep, self.prefill = out, dt, per_chunk, sleep, prefill
        self.fail_at = fail_at  # the stream breaks once on reaching this character of out
        self.t = [T0]
        self.rendered: str | None = None
        self.bodies: list[dict] = []
        self.continuations: list[str] = []
        self.chat_prompt_tokens: int | None = None  # the chat endpoint's count, for prompt_parity

    def new_call(self, prompt: str) -> bool:
        if self.rendered is None or not prompt.startswith(self.rendered):
            return True
        return not self.out.startswith(prime_model_text(prompt[len(self.rendered):], self.out))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/api/v1/chat/completions":
            assert body["stream"] is False and body["reasoning"] == {"effort": "high"}
            return httpx.Response(200, json={"choices": [], "usage": {"prompt_tokens": self.chat_prompt_tokens}})
        assert request.url.path == "/api/v1/completions", request.url.path
        if "return_token_ids" in body:
            return httpx.Response(400, json={"error": {"message": "Validation: Unsupported parameter(s): "
                                                                  "`return_token_ids`"}})
        if not body.get("stream"):  # prompt_parity's count
            return httpx.Response(200, json={"choices": [], "usage": {"prompt_tokens": len(ds_tokenize(body["prompt"]))}})
        if self.new_call(body["prompt"]):
            self.rendered = body["prompt"]
        cont = body["prompt"][len(self.rendered):]
        self.continuations.append(cont)
        self.bodies.append(body)
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              stream=PrimeStream(self, len(prime_model_text(cont, self.out)), body["max_tokens"],
                                                 len(ds_tokenize(body["prompt"]))))


def make_prime_client(server: FakePrime, monkeypatch, **cfg) -> ChatClient:
    monkeypatch.setenv("PRIME_API_KEY", "k")
    m = ModelConfig(**{"model": "deepseek/deepseek-v4.1-flash-1017", "provider": "prime", "chat_format": "deepseek-v4.1",
                       "reasoning_effort": "high", "max_output_tokens": 4000, **cfg})
    return ChatClient(m, transport=httpx.MockTransport(server), sleep=lambda s: None, rng=NoSleepRng())


def test_prime_stamps_stand_on_their_own_lines_and_the_dsml_call_is_parsed(monkeypatch):
    out = LINES + "</think>Looking at it.\n\n" + DSML_CALL
    server = FakePrime(out)
    client = make_prime_client(server, monkeypatch)
    r = client.complete("SYS", [Message("user", "Fix #1.")], [BASH], clock=session_clock(server))
    assert server.rendered.startswith("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 ")
    assert server.rendered.endswith("<｜User｜>Fix #1.<｜Assistant｜><think>")
    # 3 tokens a chunk, 0.25 s a token: due 3 s after the first token, written at the next line end
    assert r.reasoning.startswith("Step 1: check m1.\n[0:04 elapsed]\nStep 2: check m2.\n[0:09 elapsed]\nStep 3")
    assert STAMP_RE.sub("", r.reasoning + "\n") == LINES and r.n_stamps == 8 and r.n_segments == 9
    assert r.tool_calls == [ToolCall(r.tool_calls[0].id, "bash", {"command": "ls -la", "timeout_sec": 5})]
    assert (r.text, r.finish_reason) == ("Looking at it.", "tool_calls")
    assert all("logprobs" in b and "return_token_ids" not in b for b in server.bodies)
    assert all(c.endswith("elapsed]\n") for c in server.continuations[1:])  # each goes on from its stamp's line


def test_the_reasoning_after_each_stop_and_stamps_the_model_writes_itself(monkeypatch):
    """Per stop: the reasoning tokens the model wrote before the next stop or its end (0: it stopped thinking
    there); blank's stops count the same way. A stamp-like line the harness did not write is the model's."""
    out = LINES + "</think>Done."
    server = FakePrime(out)
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=session_clock(server))
    assert r.reasoning_after_cuts == [18] * 7 + [0] and r.n_model_stamps == 0  # a line each, then </think>
    # each stamp shows the time the harness wrote it, in order
    assert [cot_stamp("session", t, T0) for t in r.stamp_times] == [f"[{x}]" for x in STAMP_RE.findall(r.reasoning)]
    assert r.stamp_times == sorted(r.stamp_times) and len(r.stamp_times) == r.n_stamps
    # the reasoning ended when </think> streamed, timed like t_first_chunk (the stream's clock, not the stamps')
    assert r.t_first_chunk <= r.t_reasoning_end <= r.t_end
    server = FakePrime(out)
    b = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [],
                                                        clock=session_clock(server, "blank"))
    assert b.n_stamps == 0 and b.reasoning_after_cuts == r.reasoning_after_cuts
    server = FakePrime("Step 1: check m1.\n[9:59 elapsed]\nDone thinking.</think>ok")
    m = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [],
                                                        clock=session_clock(server, every=60.0))
    assert (m.n_stamps, m.n_model_stamps) == (0, 1)


def test_prime_counts_tokens_from_logprobs(monkeypatch):
    """The model's tokens from the token texts in each chunk's logprobs: the reasoning's before </think>, all with
    the EOS. A stamp due inside a merged chunk comes at its line end, and the chunk's rest is dropped (streamed,
    not in the reply: the next segment generates it again)."""
    out = LINES + "</think>Done."
    server = FakePrime(out, per_chunk=7)
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=session_clock(server))
    assert STAMP_RE.sub("", r.reasoning + "\n") == LINES and r.text == "Done."
    assert r.reasoning_tokens == len(LINES) and r.completion_tokens == len(ds_tokenize(out)) + 1  # + the EOS
    assert r.n_stamps >= 1 and r.n_dropped_tokens > 0
    assert r.tokens_estimated  # the conversation's tokens: the last segment's prompt less an estimated continuation


def test_prime_reasoning_shorter_than_the_interval_goes_as_blank(monkeypatch):
    out = "Quick look.</think>" + DSML_CALL
    replies = {}
    for kind in ("session", "blank"):
        server = FakePrime(out)
        r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [BASH],
                                                            clock=session_clock(server, kind, 10.0))
        replies[kind] = (r.reasoning, r.n_stamps, r.n_segments, server.continuations, r.tool_calls[0].arguments)
        assert r.prompt_tokens == len(ds_tokenize(server.rendered)) and not r.tokens_estimated  # one segment: exact
    assert replies["session"] == replies["blank"] == ("Quick look.", 0, 1, [""], {"command": "ls -la", "timeout_sec": 5})


def test_prime_a_call_cut_off_by_the_output_limit_does_not_run(monkeypatch):
    out = "Plan.</think>" + DSML_CALL
    server = FakePrime(out)
    r = make_prime_client(server, monkeypatch, max_output_tokens=40).complete(
        "SYS", [Message("user", "hi")], [BASH], clock=session_clock(server, every=10.0))
    assert r.finish_reason == "length" and r.tool_calls == [] and "<｜DSML｜ calls>" in r.text


def test_prime_a_due_stamp_waits_for_the_line_then_goes_mid_line(monkeypatch):
    out = "x" * 40 + "\n</think>ok"
    server = FakePrime(out, dt=0.5, per_chunk=2)
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=session_clock(server, every=1.0))
    first, second = r.reasoning.split("\n")[:2]
    assert set(first) == {"x"} and second.startswith("[0:0") and second.endswith("elapsed]")
    assert re.sub(r"\n?\[\d+:\d\d elapsed\]\n?", "", r.reasoning) == "x" * 40 and r.text == "ok"


def test_prime_a_failed_segment_goes_on_from_what_it_streamed(monkeypatch):
    out = LINES + "</think>Done."
    server = FakePrime(out, fail_at=25)
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=session_clock(server))
    assert STAMP_RE.sub("", r.reasoning + "\n") == LINES and r.text == "Done." and r.n_attempts == 2
    assert r.completion_tokens == len(ds_tokenize(out)) + 1  # nothing counted twice


def test_prime_byte_tokens_feed_the_chunk_whole(monkeypatch):
    """A character split across byte tokens: the tokens' texts do not make up the chunk's, so the chunk is fed
    whole and each byte token counts."""
    out = "Café test.\n</think>ok"
    server = FakePrime(out, per_chunk=4)
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=session_clock(server, every=60.0))
    assert r.reasoning == "Café test." and r.text == "ok"
    assert r.completion_tokens == len(ds_tokenize(out)) + 1 + 1 and r.reasoning_tokens == len("Café test.\n") + 1


def test_prime_a_stamp_at_the_budget_still_ends_with_a_reported_prompt(monkeypatch):
    """The budget is spent only by the model's own tokens: the last segment runs to the end and reports usage, so the
    prompt's tokens are known even when a stamp's estimate reaches max_output_tokens."""
    out = LINES + "</think>Done."
    server = FakePrime(out)
    r = make_prime_client(server, monkeypatch, max_output_tokens=20).complete(
        "SYS", [Message("user", "hi")], [], clock=session_clock(server, every=3.0))
    assert r.finish_reason == "length" and r.n_stamps == 1 and r.completion_tokens <= 20
    assert r.prompt_tokens > 0 and r.tokens_estimated


def test_prompt_parity(monkeypatch):
    server = FakePrime("")
    client = make_prime_client(server, monkeypatch)
    messages = [Message("user", "Fix the bug in a.py.")]
    server.chat_prompt_tokens = None
    assert "counts None" in cot_clock.prompt_parity(client)
    rendered = []
    original = server.__call__

    def handler(request):
        body = json.loads(request.content)
        if "prompt" in body:
            rendered.append(body["prompt"])
            server.chat_prompt_tokens = len(ds_tokenize(body["prompt"]))
        return original(request)

    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    # the chat request goes first; equal counts from then on
    server.chat_prompt_tokens = 1
    assert "counts 1 prompt tokens" in cot_clock.prompt_parity(client)
    assert cot_clock.prompt_parity(client) is None
    assert "<tool_result>print(1)" in rendered[-1] and "Look at the file first.\n[0:04 elapsed]\n" in rendered[-1]


def test_chat_format_configs():
    with pytest.raises(ConfigError, match="only provider prime takes a chat_format"):
        make_config(orchestrator={"provider": "sail", "chat_format": "deepseek-v4.1"})
    with pytest.raises(ConfigError, match="chat_format: 'qwen' is not null or one of deepseek-v4.1"):
        make_config(orchestrator={"chat_format": "qwen"})
    prime = {"provider": "prime", "chat_format": "deepseek-v4.1", "reasoning_effort": "high"}
    assert not cot_clock_problems(make_config(interactive={"cot_clock": "session"}, orchestrator=prime))
    medium = cot_clock_problems(make_config(interactive={"cot_clock": "session"},
                                            orchestrator={**prime, "reasoning_effort": "medium"}))
    assert medium and "renders reasoning_effort None, low, high, max, not 'medium'" in medium[0]
    sail = cot_clock_problems(make_config(interactive={"cot_clock": "utc"}, orchestrator={"provider": "sail"}))
    assert sail and "provider 'sail'" in sail[0]


def test_the_note_says_where_the_stamps_stand():
    assert "at the start of a line, like [3:12 elapsed]" in cot_clock_note("session", 10, 0, 60)
    assert "on a line of its own like [3:12 elapsed]" in cot_clock_note("session", 10, 0, 60, own_line=True)
    assert cot_clock.stamp_on_own_line(ModelConfig(model="m", provider="prime", chat_format="deepseek-v4.1"))
    assert not cot_clock.stamp_on_own_line(ModelConfig(model="m", provider="vllm"))


# --- a session against the fake vLLM server (the real client, real time) -----------------------------

REPLY_XML = ("<tool_call>\n<function=reply>\n<parameter=to>\n1\n</parameter>\n<parameter=text>\nOn it.\n</parameter>\n"
             "<parameter=eta_min>\n3\n</parameter>\n</function>\n</tool_call>")


class SessionVLLM(FakeVLLM):
    """One scripted output per orchestrator call (each chat render starts the next; then empty replies)."""

    def __init__(self, outs: list[str], sleep: float = 0.005):
        super().__init__("", dt=0.0, sleep=sleep, atomic=True)
        self.outs = list(outs)
        self.calls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize" and "messages" in json.loads(request.content):
            self.out, self.pos = (self.outs.pop(0) if self.outs else "</think>\n\n"), 0
            self.calls.append(self.out)
        return super().__call__(request)


def vllm_session(tmp_path, server: SessionVLLM, timers=(), orchestrator=None, **interactive):
    cfg = make_config(**merge(FAST, {"interactive": {"cot_clock": "session", "cot_clock_every_sec": 0.2, **interactive},
                                     **({"orchestrator": orchestrator} if orchestrator else {})}))
    task = make_task(tmp_path, 1)
    hints = schedule(cfg.interactive, task, "task-1")[:1]
    work = tmp_path / "work"
    work.mkdir()
    env = LocalShellEnvironment(os.path.realpath(work))
    rec = EpisodeRecorder(tmp_path / "ep", cfg, task_name="task-1")
    factory = lambda m: ChatClient(m, transport=httpx.MockTransport(server))  # noqa: E731
    try:
        orch = InteractiveOrchestrator(cfg, env, rec, env.workdir, hints, factory, timers=bool(timers) or None)
        for t in timers:
            orch.start_timer(**t)
        exit_reason = orch.run("Fix every bug.")
    finally:
        env.close()
    return exit_reason, assert_consistent(tmp_path / "ep")


def test_a_clocked_session_on_a_fake_vllm_server(tmp_path):
    server = SessionVLLM(["Bug #1 is in m0, an off-by-one.\n" * 4 + "</think>\n\n" + REPLY_XML])
    exit_reason, r = vllm_session(tmp_path, server)
    assert exit_reason == "idle"
    first, *rest = [c for c in r["calls"] if c["role"] == "orchestrator"]
    assert first["n_segments"] >= 2 and first["n_stamps"] == first["n_segments"] - 1 and first["n_attempts"] == 1
    assert first["prompt_tokens"] == len(server.rendered) or first["prompt_tokens"] > 0
    # the later replies end their reasoning at once: no stamp, as in blank
    assert all(c["n_stamps"] == 0 for c in rest) and r["episode"]["n_cot_stamps"] == sum(c["n_stamps"] for c in r["calls"])
    (reply,) = r["replies"]
    assert (reply["to"], reply["text"], reply["eta_min"]) == (1, "On it.", 3)
    turn = next(t for t in r["transcript"] if t["msg_role"] == "assistant")
    assert turn["reasoning"].startswith("Bug #1 is in m0, an off-by-one.\n") and "elapsed]" in turn["reasoning"]
    assert turn["tool_calls"][0]["name"] == "reply"
    assert "## Clock" in next(t for t in r["transcript"] if t["msg_role"] == "system")["content"]


def test_a_timer_interrupt_keeps_the_stamped_reasoning(tmp_path):
    long = "Thinking about m0.\n" * 200  # about 19 s at 5 ms a character
    server = SessionVLLM([long, "</think>\n\n" + REPLY_XML], sleep=0.005)
    exit_reason, r = vllm_session(tmp_path, server, timers=[{"source": "user", "delay_sec": 0.6, "msg_id": 1}],
                                  wall_clock_sec=8.0)
    assert exit_reason == "idle" and server.calls[0] == long
    stopped = next(c for c in r["calls"] if c.get("interrupt_cause") == "timer")
    assert stopped["n_stamps"] >= 1 and stopped["n_segments"] >= 1 and stopped["n_attempts"] == 1
    # the streamed token ids give the interrupted call's tokens exactly: all of them reasoning, no stamps
    assert stopped["reasoning_tokens"] == stopped["completion_tokens"] > 0 and not stopped["tokens_estimated"]
    kept = next(t for t in r["transcript"] if t["msg_role"] == "assistant" and t["call_id"] == stopped["call_id"])
    assert kept["content"].startswith("Thinking about m0.\n") and "elapsed]" in kept["content"]
    assert kept["content"].endswith("[interrupted]")
    assert len(r["replies"]) == 1 and r["timers"][0]["outcome"] == "delivered"


def test_the_deadline_closes_a_clocked_call(tmp_path):
    """rec.llm gives a clocked call a CallCancel, so the stop at the deadline closes its stream."""
    server = SessionVLLM(["Thinking about m0.\n" * 2000], sleep=0.002)
    exit_reason, r = vllm_session(tmp_path, server, wall_clock_sec=1.0)
    assert exit_reason == "deadline"
    time.sleep(0.3)
    pos = server.pos
    time.sleep(0.3)
    assert server.pos == pos < len(server.out)


def test_preflight_pings_through_the_clock(monkeypatch):
    from subagents_bench import sweep
    server = FakeVLLM("</think>\n\nOK")
    monkeypatch.setattr(sweep, "ChatClient", lambda cfg: ChatClient(cfg, transport=httpx.MockTransport(server)))
    m = ModelConfig(model="Qwen/Qwen3.5-9B", provider="vllm")
    assert sweep.ping(m, clocked=True) is None and server.chats[0]["tools"][0]["function"]["name"] == "wait"
    missing = httpx.MockTransport(lambda request: httpx.Response(404, json={"detail": "Not Found"}))
    monkeypatch.setattr(sweep, "ChatClient", lambda cfg: ChatClient(cfg, transport=missing))
    assert "/tokenize: HTTP 404" in sweep.ping(m, clocked=True)


class SessionPrime(FakePrime):
    """One scripted output per orchestrator call on the fake Prime (a new call: a prompt that does not go on from
    the last one; then empty replies)."""

    def __init__(self, outs: list[str], sleep: float = 0.01):
        super().__init__("", dt=0.0, sleep=sleep)
        self.outs = list(outs)
        self.calls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/api/v1/completions" and body.get("stream") and self.new_call(body["prompt"]):
            self.out, self.rendered = (self.outs.pop(0) if self.outs else "</think>"), None
            self.calls.append(self.out)
        return super().__call__(request)


DS_REPLY = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="reply">\n<｜DSML｜ parameter name="to" string="false">1</｜DSML｜ '
            'parameter>\n<｜DSML｜ parameter name="text" string="true">On it.</｜DSML｜ parameter>\n<｜DSML｜ parameter '
            'name="eta_min" string="false">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')


def test_a_clocked_session_on_a_fake_prime(tmp_path, monkeypatch):
    """The whole session on DeepSeek-V4.1 through Prime: the prompt rendered here, stamps on their own lines, the
    DSML call run, and the stamped reasoning rendered back into the next call's prompt."""
    monkeypatch.setenv("PRIME_API_KEY", "k")
    server = SessionPrime(["Bug #1 is in m0, an off-by-one.\n" * 4 + "</think>" + DS_REPLY])
    prime = {"provider": "prime", "model": "deepseek/deepseek-v4.1-flash-1017", "chat_format": "deepseek-v4.1",
             "reasoning_effort": "high"}
    exit_reason, r = vllm_session(tmp_path, server, orchestrator=prime)
    assert exit_reason == "idle"
    first, *rest = [c for c in r["calls"] if c["role"] == "orchestrator"]
    assert first["n_stamps"] >= 1 and first["n_segments"] == first["n_stamps"] + 1 and "n_dropped_tokens" in first
    assert first["reasoning_tokens"] == len("Bug #1 is in m0, an off-by-one.\n") * 4
    (reply,) = r["replies"]
    assert (reply["to"], reply["text"], reply["eta_min"]) == (1, "On it.", 3)
    turn = next(t for t in r["transcript"] if t["msg_role"] == "assistant")
    assert re.search(r"off-by-one\.\n\[0:0\d elapsed\]\nBug #1", turn["reasoning"])
    system = next(t for t in r["transcript"] if t["msg_role"] == "system")["content"]
    assert "on a line of its own like [3:12 elapsed]" in system
    # the next call's prompt holds the first call's reasoning, stamps and all, and its call
    later = server.rendered
    assert turn["reasoning"] + "</think>\n\n<｜DSML｜ calls>" in later and "<tool_result>" in later


def test_an_interrupted_prime_call_records_its_streamed_tokens(tmp_path, monkeypatch):
    """A timer interrupt on a clocked Prime call: its output counts are the tokens it streamed (from the logprobs),
    not chunks times a guessed size; only its prompt is estimated (Prime reports it with a finished segment)."""
    monkeypatch.setenv("PRIME_API_KEY", "k")
    long = "Thinking about m0.\n" * 200
    server = SessionPrime([long, "</think>" + DS_REPLY], sleep=0.005)
    prime = {"provider": "prime", "model": "deepseek/deepseek-v4.1-flash-1017", "chat_format": "deepseek-v4.1",
             "reasoning_effort": "high"}
    exit_reason, r = vllm_session(tmp_path, server, timers=[{"source": "user", "delay_sec": 0.6, "msg_id": 1}],
                                  wall_clock_sec=8.0, orchestrator=prime)
    stopped = next(c for c in r["calls"] if c.get("interrupt_cause") == "timer")
    kept = next(t for t in r["transcript"] if t["msg_role"] == "assistant" and t["call_id"] == stopped["call_id"])
    streamed = len(STAMP_RE.sub("", kept["content"].removesuffix("\n\n[interrupted]")))
    assert stopped["reasoning_tokens"] == stopped["completion_tokens"] and \
        streamed - 3 <= stopped["completion_tokens"] <= streamed + 3  # a token a character, not 16
    assert stopped["tokens_estimated"] and stopped["prompt_tokens"] > 0


# -- the event clock (cot_clock_mode events) ----------------------------------------------------------------------

import math  # noqa: E402

from subagents_bench import deepseek_v41  # noqa: E402
from subagents_bench.cot_clock import EVENT_LABEL, STAMP_LIKE  # noqa: E402
from subagents_bench.prompts import COT_EVENT, UNKNOWN_TOOL, cot_events_note  # noqa: E402

EVENTS = ((T0 + 5, "bash started"), (T0 + 9, "bash ended"))


def event_clock(kind: str = "session", events=EVENTS) -> CotClock:
    return CotClock(stamp=lambda t: cot_stamp(kind, t, T0), every_sec=math.inf, now=lambda: T0, events=events,
                    bare=kind == "labels")


def test_event_lines_are_written_where_the_reasoning_starts(monkeypatch):
    """The event clock's lines open the reasoning, before the first segment: prompt, not the model's tokens, so
    the counts, the output budget and the stops are the model's alone."""
    server = FakePrime(LINES + "</think>Done.")
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=event_clock())
    first = server.bodies[0]
    # the block ends with a blank line, so the model starts its own paragraph
    assert first["prompt"].endswith("<｜Assistant｜><think>[0:05 elapsed] bash started\n[0:09 elapsed] bash ended\n\n")
    assert r.reasoning == "[0:05 elapsed] bash started\n[0:09 elapsed] bash ended\n\n" + LINES.rstrip("\n")
    assert (r.n_segments, r.n_stamps, r.stamp_pause_sec, r.reasoning_after_cuts, r.stamp_times) == (1, 0, 0.0, [], [])
    assert r.n_event_lines == 2 and r.cot_events == [{"t": T0 + 5, "event": "bash started"},
                                                     {"t": T0 + 9, "event": "bash ended"}]
    assert r.reasoning_tokens == len(ds_tokenize(LINES)) and r.n_model_stamps == 0
    assert r.prompt_tokens == len(ds_tokenize(first["prompt"])) and not r.tokens_estimated
    assert first["max_tokens"] == 4000 and r.text == "Done."


def test_the_event_clock_never_stops(monkeypatch):
    server = FakePrime(LINES * 4 + "</think>Done.")
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=event_clock())
    assert len(server.bodies) == 1 and r.n_segments == 1 and r.n_stamps == 0 and r.n_event_lines == 2


def test_utc_event_lines(monkeypatch):
    server = FakePrime(LINES + "</think>Done.")
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [],
                                                        clock=event_clock("utc"))
    lines = r.reasoning.split("\n")[:2]
    assert lines == [f"[{utc_clock(T0 + 5)} UTC] bash started", f"[{utc_clock(T0 + 9)} UTC] bash ended"]


def test_event_blank_writes_nothing_and_records_the_events(monkeypatch):
    server = FakePrime(LINES + "</think>Done.")
    b = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [],
                                                        clock=event_clock("blank"))
    plain = FakePrime(LINES + "</think>Done.")
    make_prime_client(plain, monkeypatch).complete("SYS", [Message("user", "hi")], [],
                                                   clock=event_clock("blank", events=None))
    assert server.bodies[0]["prompt"] == plain.bodies[0]["prompt"]  # byte for byte the prompt without events
    assert b.n_event_lines == 0 and len(b.cot_events) == 2 and b.reasoning == LINES.rstrip("\n")


def test_labels_writes_the_lines_without_their_times(monkeypatch):
    """labels: the same lines and blank line as the session clock, each its label alone."""
    server = FakePrime("Step 1.\n[0:20 elapsed]\nStep 2.\n</think>ok")
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [],
                                                        clock=event_clock("labels"))
    assert server.bodies[0]["prompt"].endswith("<｜Assistant｜><think>bash started\nbash ended\n\n")
    assert r.reasoning.startswith("bash started\nbash ended\n\nStep 1.")
    assert r.n_event_lines == 2 and len(r.cot_events) == 2 and r.n_segments == 1
    assert r.n_model_stamps == 1  # its lines carry no stamp, so they take none of the model's off
    assert r.reasoning_tokens == len(ds_tokenize("Step 1.\n[0:20 elapsed]\nStep 2.\n"))


@pytest.mark.parametrize("kind, own, n", [
    ("session", "[0:09 elapsed] bash started\n[0:09 elapsed] bash ended\n\nReal.\n", 2),
    ("labels", "bash started\nbash ended\nmessage #3 received\nReal.\n", 3),
    ("session", "The bash call ended with an error.\nmessage received from the user\n", 0),
    ("blank", "[0:09 elapsed] bash ended\nwait started\n", 2),
])
def test_n_model_event_lines_counts_the_models_own(monkeypatch, kind, own, n):
    """Lines of the model's own reasoning that read as event lines, with a time or without one; the harness's lines
    never count."""
    server = FakePrime(own + "</think>ok")
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=event_clock(kind))
    assert r.n_model_event_lines == n


def test_a_turn_with_only_event_lines(monkeypatch):
    """A reply that does not reason keeps the lines as its reasoning (no reasoning tokens, so no reasoning end),
    and they are rendered back into later prompts."""
    server = FakePrime("</think>" + DSML_CALL)
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [BASH], clock=event_clock())
    assert r.reasoning == "[0:05 elapsed] bash started\n[0:09 elapsed] bash ended"
    assert r.reasoning_tokens == 0 and r.t_reasoning_end is None and r.tool_calls[0].name == "bash"
    turn = Message("assistant", r.text, tool_calls=r.tool_calls, reasoning=r.reasoning)
    msgs = [Message("user", "hi"), turn, Message("tool", tool_results=[ToolResult(r.tool_calls[0].id, "ok")])]
    later = deepseek_v41.render("SYS", [w for m in msgs for w in cot_clock._wire(m)], cot_clock._tool_specs([BASH]),
                                "high")
    assert "<think>[0:05 elapsed] bash started\n[0:09 elapsed] bash ended</think>" in later


def test_n_model_stamps_ignores_event_lines_but_counts_the_models_own(monkeypatch):
    server = FakePrime("Step 1.\n[0:20 elapsed]\nStep 2.\n</think>ok")
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=event_clock())
    assert r.n_event_lines == 2 and r.n_model_stamps == 1


def test_a_retried_event_segment_keeps_the_prefix_once(monkeypatch):
    server = FakePrime(LINES + "</think>Done.", fail_at=25)
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=event_clock())
    assert r.n_attempts == 2 and r.text == "Done."
    assert server.bodies[-1]["prompt"].count("[0:05 elapsed] bash started\n") == 1
    assert r.reasoning == "[0:05 elapsed] bash started\n[0:09 elapsed] bash ended\n\n" + LINES.rstrip("\n")


def test_event_labels_are_safe():
    """Every label the harness can write is fixed lowercase text: no special token, no stamp, never the message
    header's 'Message', whatever the tool names, agent ids and message ids."""
    from subagents_bench.interactive import InteractiveOrchestrator as IO
    tools = ["bash", "read_file", "list_dir", "search", "edit_file", "spawn_subagents", "wait", "reply",
             "stop_subagents", "set_timer", UNKNOWN_TOOL]
    labels = [COT_EVENT["tool_start"].format(tool=t) for t in tools] + \
        [COT_EVENT["tool_end"].format(tool=t) for t in tools] + \
        [COT_EVENT["message"].format(id=k) for k in range(1, 100)] + \
        [COT_EVENT["report"].format(agent=IO._agent_label(f"sub-{k}")) for k in range(1, 100)] + \
        [COT_EVENT["message_no_id"], COT_EVENT["timer"], COT_EVENT["interrupted"],
         COT_EVENT["report"].format(agent=IO._agent_label("</think>"))]
    for label in labels:
        assert EVENT_LABEL.fullmatch(label), label
        assert not any(x in label for x in ("<", "｜", "think", "DSML")) and not STAMP_LIKE.search(label)
        assert not label.startswith("Message")
    reply = cot_clock._Reply(event_clock(), "<think>", fmt=cot_clock.DEEPSEEK_V41)
    with pytest.raises(ValueError):
        reply.write_events(((T0, "</think>"),))


def test_event_clock_config(tmp_path):
    assert make_config(**merge(FAST, {"interactive": {"cot_clock": "session"}})).interactive.cot_clock_mode == "interval"
    with pytest.raises(ConfigError, match="cot_clock_mode"):
        make_config(**merge(FAST, {"interactive": {"cot_clock": "session", "cot_clock_mode": "often"}}))
    with pytest.raises(ConfigError, match="needs cot_clock"):
        make_config(**merge(FAST, {"interactive": {"cot_clock_mode": "events"}}))
    events = {"interactive": {"cot_clock": "session", "cot_clock_mode": "events"}}
    vllm = make_config(**merge(FAST, {**events, "orchestrator": {"provider": "vllm", "model": "Qwen/Qwen3.5-9B"}}))
    assert any("cot_clock_mode events" in p for p in cot_clock_problems(vllm))
    no_format = make_config(**merge(FAST, {**events, "orchestrator": {"provider": "prime", "model": "x/y"}}))
    assert any("cot_clock_mode events" in p for p in cot_clock_problems(no_format))
    prime = make_config(**merge(FAST, {**events, "orchestrator": {"provider": "prime", "model": "x/y",
                                                                  "chat_format": "deepseek-v4.1",
                                                                  "reasoning_effort": "high"}}))
    assert cot_clock_problems(prime) == []
    with pytest.raises(ConfigError, match="cot_clock_mode events"):
        InteractiveOrchestrator(vllm, None, None, str(tmp_path), [], FakeFactory({}))


def test_labels_config():
    with pytest.raises(ConfigError, match="labels"):
        make_config(**merge(FAST, {"interactive": {"cot_clock": "labels"}}))
    c = make_config(**merge(FAST, {"interactive": {"cot_clock": "labels", "cot_clock_mode": "events"}}))
    assert c.interactive.cot_clock == "labels"


def test_the_labels_note():
    """labels's paragraph is the session clock's without anything about time."""
    s = cot_events_note("labels", T0, 1800)
    assert s.startswith("\n## Events\n") and "wait started\nwait ended\nmessage #4 received\n" in s
    assert not STAMP_LIKE.search(s) and not any(w in s for w in ("time", "elapsed", "UTC", "when", "long", "Clock"))
    assert s.endswith("so you can see what happened. Never write such lines yourself: an event you write did not "
                      "happen.\n")
    assert "timer going off" in cot_events_note("labels", T0, 1800, True) and "timer going off" not in s


def test_the_event_note():
    s = cot_events_note("session", 0, 1800)
    assert s.endswith("[3:10 elapsed] wait started\n[3:12 elapsed] wait ended\n[3:12 elapsed] message #4 received\n"
                      "The times are minutes:seconds since the session started, the clock of the messages. These lines "
                      "come from the harness, not from you, so you can see when things happened and how long they "
                      "took. Never write such lines yourself: an event you write did not happen.\n")
    u = cot_events_note("utc", T0, 1800)
    assert f"started at {utc_clock(T0)} UTC and ends at {utc_clock(T0 + 1800)} UTC" in u
    assert cot_events_note("blank", T0, 1800) == "" and "timer going off" not in s
    assert "timer going off and your response being interrupted" in cot_events_note("session", 0, 1800, True)


def test_an_event_clocked_session_on_a_fake_prime(tmp_path, monkeypatch):
    """A whole session with the event clock on Prime: message #1 opens the first call; the reply tool's start and
    end open the next; every call records its events; the lines stay in the reasoning rendered back later."""
    monkeypatch.setenv("PRIME_API_KEY", "k")
    server = SessionPrime(["Bug #1 is in m0.\n</think>" + DS_REPLY, "</think>Done for now."])
    prime = {"provider": "prime", "model": "deepseek/deepseek-v4.1-flash-1017", "chat_format": "deepseek-v4.1",
             "reasoning_effort": "high"}
    exit_reason, r = vllm_session(tmp_path, server, orchestrator=prime, cot_clock_mode="events")
    assert exit_reason == "idle"
    calls = [c for c in r["calls"] if c["role"] == "orchestrator"]
    t0 = r["episode"]["session_t0"]
    first, second = calls[0], calls[1]
    assert [e["event"] for e in first["cot_events"]] == ["message #1 received"] and first["n_event_lines"] == 1
    assert abs(first["cot_events"][0]["t"] - t0) < 1e-3 and first["n_segments"] == 1 and first["n_stamps"] == 0
    tools = [t for t in r["tools"] if t["role"] == "orchestrator" and t["name"] == "reply"]
    assert [e["event"] for e in second["cot_events"]][:2] == ["reply started", "reply ended"]
    assert abs(second["cot_events"][0]["t"] - round(tools[0]["t_start"], 3)) < 1e-3
    assert r["episode"]["n_cot_event_lines"] == sum(c.get("n_event_lines") or 0 for c in calls)
    turns = [t for t in r["transcript"] if t["msg_role"] == "assistant"]
    assert turns[0]["reasoning"].startswith("[0:00 elapsed] message #1 received\n\nBug #1 is in m0.")
    assert "[0:00 elapsed] message #1 received\n\nBug #1 is in m0.</think>" in server.rendered
    events = [e["event"] for c in calls for e in c["cot_events"]]
    assert len(events) == len(set((c["call_id"], e["t"], e["event"]) for c in calls for e in c["cot_events"]))
    system = next(t for t in r["transcript"] if t["msg_role"] == "system")["content"]
    assert system.endswith(cot_events_note("session", t0, 4.0)) and "about every" not in system


def test_an_event_clocked_blank_session_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIME_API_KEY", "k")
    server = SessionPrime(["Bug #1 is in m0.\n</think>" + DS_REPLY, "</think>Done for now."])
    prime = {"provider": "prime", "model": "deepseek/deepseek-v4.1-flash-1017", "chat_format": "deepseek-v4.1",
             "reasoning_effort": "high"}
    _, r = vllm_session(tmp_path, server, orchestrator=prime, cot_clock="blank", cot_clock_mode="events")
    calls = [c for c in r["calls"] if c["role"] == "orchestrator"]
    assert all(c["n_event_lines"] == 0 and c["cot_events"] for c in calls[:2])
    assert r["episode"]["n_cot_event_lines"] == 0
    system = next(t for t in r["transcript"] if t["msg_role"] == "system")["content"]
    assert "## Clock" not in system
    turn = next(t for t in r["transcript"] if t["msg_role"] == "assistant")
    assert turn["reasoning"] == "Bug #1 is in m0."


def test_a_labels_session_on_a_fake_prime(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIME_API_KEY", "k")
    server = SessionPrime(["Bug #1 is in m0.\n</think>" + DS_REPLY, "</think>Done for now."])
    prime = {"provider": "prime", "model": "deepseek/deepseek-v4.1-flash-1017", "chat_format": "deepseek-v4.1",
             "reasoning_effort": "high"}
    _, r = vllm_session(tmp_path, server, orchestrator=prime, cot_clock="labels", cot_clock_mode="events")
    calls = [c for c in r["calls"] if c["role"] == "orchestrator"]
    assert calls[0]["n_event_lines"] == 1 and calls[0]["n_model_event_lines"] == 0
    assert [e["event"] for e in calls[1]["cot_events"]][:2] == ["reply started", "reply ended"]
    assert r["episode"]["n_cot_event_lines"] == sum(c["n_event_lines"] for c in calls) > 1
    turns = [t for t in r["transcript"] if t["msg_role"] == "assistant"]
    assert turns[0]["reasoning"] == "message #1 received\n\nBug #1 is in m0."
    assert "<think>message #1 received\n\nBug #1 is in m0.</think>" in server.rendered
    system = next(t for t in r["transcript"] if t["msg_role"] == "system")["content"]
    assert system.endswith(cot_events_note("labels", 0, 4.0)) and "## Clock" not in system


def test_interval_records_have_no_event_fields(monkeypatch):
    server = FakePrime(LINES + "</think>Done.")
    r = make_prime_client(server, monkeypatch).complete("SYS", [Message("user", "hi")], [], clock=session_clock(server))
    assert r.cot_events is None and r.n_event_lines == 0


def test_a_message_interrupt_requeues_the_events():
    """An interrupt never keeps the call's lines (a message interrupt drops the reply; a timer interrupt keeps the
    model's partial turn without them), so the call's events open the next call again, then the interrupt."""
    from subagents_bench.interactive import InteractiveOrchestrator as IO
    o = IO.__new__(IO)
    o._events, o._events_lock, o._taken, o.timers = [(5.0, "message #3 received")], threading.Lock(), \
        [(1.0, "bash started"), (2.0, "bash ended")], None
    e = CallInterrupted("x")
    e.cancel = type("C", (), {"cause": "message"})()
    o._on_interrupted(e, None, 1)
    assert [label for _, label in o._events] == ["bash started", "bash ended", "message #3 received",
                                                 "your response was interrupted"] and o._taken == []
    o._events, o._taken = [], [(1.0, "bash started")]
    e.cancel = type("C", (), {"cause": "timer"})()
    o._on_interrupted(e, None, 2)
    assert [label for _, label in o._events] == ["bash started", "your response was interrupted"]


def test_an_aborted_event_call_records_its_events():
    reply = cot_clock._Reply(event_clock(), "<think>", fmt=cot_clock.DEEPSEEK_V41)
    reply.write_events(EVENTS)
    f = reply.record_fields()
    assert f["n_event_lines"] == 2 and [e["event"] for e in f["cot_events"]] == ["bash started", "bash ended"]
    plain = cot_clock._Reply(session_clock(FakePrime("")), "<think>", fmt=cot_clock.DEEPSEEK_V41).record_fields()
    assert "cot_events" not in plain and "n_event_lines" not in plain


def event_session(tmp_path, spawn_mode="background"):
    """A FakeFactory session with the event clock on a Prime-shaped orchestrator: replies, background spawns, bash,
    a tool that does not exist, explicit waits and text-only turns (implicit waits), four messages."""
    import collections  # noqa: F401
    from fakes import SUB, records
    prime = {"provider": "prime", "model": ORCH, "chat_format": "deepseek-v4.1", "reasoning_effort": "high",
             "max_output_tokens": 1000}
    cfg = make_config(**merge({"interactive": {"wall_clock_sec": 4.0, "interval_sec": 0.5, "replies": True,
                                               "cot_clock": "session", "cot_clock_mode": "events"},
                               "budget": {"orchestrator_steps": 80}},
                              {"orchestrator": prime, "subagent": {"spawn_mode": spawn_mode}}))
    task = make_task(tmp_path, 4)
    hints = schedule(cfg.interactive, task, "task-1")[:4]
    work = tmp_path / "work"
    (work / "src").mkdir(parents=True, exist_ok=True)
    n = {"k": 0}

    def orch(system, messages, tools):
        n["k"] += 1
        last = messages[-1]
        ids = re.findall(r"#(\d+)", last.content or "") if last.role == "user" else []
        if ids:
            calls = [tc("reply", to=int(ids[0]), text="On it.", eta_min=3),
                     tc("spawn_subagents", instructions=["Fix src/m0.py"]), tc("bash", command="sleep 0.05")]
            if n["k"] % 2:
                calls.append(tc("nonexistent_tool"))
            return Reply("", calls, latency=0.05)
        if n["k"] % 3 == 0:
            return Reply("Waiting.", [], latency=0.05)  # a text-only turn: the implicit wait
        return Reply("", [tc("wait", timeout_sec=0.3)], latency=0.05)

    def sub(system, messages, tools):
        if len(messages) == 1:
            return Reply("", [tc("bash", command="sleep 0.2")])
        return Reply("", [tc("submit", report="done")])

    f = FakeFactory({ORCH: orch, SUB: sub})
    env = LocalShellEnvironment(os.path.realpath(work))
    rec = EpisodeRecorder(tmp_path / "ep", cfg, task_name="task-1")
    try:
        InteractiveOrchestrator(cfg, env, rec, env.workdir, hints, f).run("Fix every bug.")
    finally:
        env.close()
    return records(tmp_path / "ep"), f


@pytest.mark.parametrize("spawn_mode", ["background", "blocking"])
def test_event_sources_in_a_session(tmp_path, spawn_mode):
    """Every orchestrator tool call (explicit, unknown, the implicit wait) gives one started and one ended line at
    its tools row's times, every delivered message and report one received line at its delivery time; each event
    opens exactly one call, in time order, before that call started; a subagent's tool calls never appear."""
    import collections
    r, f = event_session(tmp_path, spawn_mode)
    reqs = f.clients[ORCH].requests
    calls = [c for c in r["calls"] if c["role"] == "orchestrator"]
    assert reqs[0]["clock"].every_sec == math.inf
    t0 = r["episode"]["session_t0"]
    assert reqs[0]["clock"].events == ((t0, "message #1 received"),)
    taken = [(t, label) for q in reqs for t, label in q["clock"].events]
    assert len(taken) == len(set(taken)), "an event taken twice"
    names = {s for s in reqs[0]["tools"]}
    rows = [t for t in r["tools"] if t["role"] == "orchestrator"]
    expected = collections.Counter()
    for t in rows:
        name = t["name"] if t["name"] in names else UNKNOWN_TOOL
        expected[(t["t_start"], f"{name} started")] += 1
        expected[(t["t_end"], f"{name} ended")] += 1
    got = collections.Counter(e for e in taken if e[1].endswith((" started", " ended")))
    # the last call's tools (and the last wait, cut by the deadline) are never taken: no call comes after them
    assert not got - expected and len(expected - got) <= 4
    assert any(label == "unknown tool started" for _, label in taken)
    assert any(label == "wait started" for _, label in taken) and any(t["arguments"].get("implicit") for t in rows)
    sub_tools = {t["name"] for t in r["tools"] if t["role"] != "orchestrator"} - names
    assert not any(label.split(" ")[0] in sub_tools for _, label in taken)
    for x in r["inbox"]:
        if x["t_delivered"] is None or (x["kind"] == "report" and spawn_mode == "blocking"):
            continue
        if x["kind"] == "report":
            agent = next(d["agent_id"] for d in r["dispatches"] if d["dispatch_id"] == x["dispatch_id"])
            label = f"report from {agent} received"
        else:
            label = f"message #{x['msg_id']} received"
        assert sum(1 for t, lb in taken if lb == label and abs(t - x["t_delivered"]) < 1e-6) == 1, label
    if spawn_mode == "background":
        assert any(label.startswith("report from ") for _, label in taken)
    for q, c in zip(reqs, calls):
        ts = [t for t, _ in q["clock"].events]
        assert ts == sorted(ts) and all(t <= c["t_start"] for t in ts)
