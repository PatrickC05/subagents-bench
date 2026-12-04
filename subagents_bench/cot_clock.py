"""Clock in the reasoning (docs/DESIGN.md, *Clock in the reasoning*): the harness writes the time into the
orchestrator's reasoning while the model is still thinking (``interactive.cot_clock``), through raw completions:
a vLLM server's, or Prime's for a model whose prompt is rendered here (``chat_format``; DeepSeek-V4.1).

A request cannot take new text while it generates, so the reply is decoded in segments. The prompt is the
conversation rendered by the vLLM server's own chat template (``/tokenize`` with the messages and tools, as
``/v1/chat/completions`` renders them), or here in the model's format (:mod:`subagents_bench.deepseek_v41`, the
prompt Prime's chat endpoint renders); each segment streams from the raw completions endpoint with that prompt
followed by the reply so far. The interval clock writes nothing where the reasoning starts (after ``<think>``,
which is opened here when the template does not end with it): the prompt already states the time, and a stamp as
the reasoning's first line made Qwen3.5 end its reasoning at once. A stamp opens a line (Qwen) or stands on a line of its own
(DeepSeek), as :class:`ChatFormat` says. While the model is still reasoning, once ``every_sec`` has passed since
it started or since the last stamp, the segment is stopped at the next line end (or ``LINE_WAIT_SEC`` later), a
stamp is appended, and the next segment goes on from there: the model reads the time and keeps thinking.
``every_sec`` counts from the model's first token, and after a stamp from when the model goes on, so a slow
restart never shortens the next segment. Closing the stream makes vLLM abort the request, and
its prefix cache keeps what the next segment repeats. Once the reasoning ends (``</think>``, or a ``<tool_call>``
written before it, which vLLM's qwen3 parser also takes as the end) the segment runs to the end.

Without the chat endpoint, the reply is parsed here: the reasoning is what comes before its end, the tool calls
are the ``<tool_call>`` blocks after it (Qwen3's JSON or Qwen3.5's ``<function=...>`` form, whose parameter values
are typed by the tool's schema as vLLM's qwen3_coder parser types them) or DeepSeek's ``<｜DSML｜ calls>`` block
(a block cut off at the output limit is left as text), and the text is the rest. The ``blank`` clock stops and restarts the same segments and writes
nothing: the control for the stamps.

On vLLM each segment's text is tokenized again for the next one (``/tokenize``), so a stamp also costs that round
trip; on Prime the text itself is the prompt. Either way a stamp costs the prefill of what the cache misses:
``stamp_pause_sec`` records the time from stopping a segment to the next one's first token. Every request of the call follows the chat path's retry rules; a segment that fails goes on
from the text it streamed. A segment stopped for a stamp reports no usage, so the call's completion and reasoning
tokens are counted from the tokens each chunk carries, as the chat endpoint counts them (:meth:`_Reply.count`):
token ids on vLLM (``return_token_ids``), token texts in logprobs on Prime (which merges tokens into a chunk, so
the chunk is fed token by token and a stamp still comes at a line end).

The event clock (``interactive.cot_clock_mode`` events; docs/DESIGN.md, *Event clock*; Prime with a chat_format
only) writes nothing while the model thinks. Each orchestrator call's reasoning opens with a line per thing the
orchestrator did or received since its previous call (``CotClock.events``: its tool calls starting and ending,
messages and reports delivered to it), "<stamp> <label>" each on a line of its own, written before the first
segment (:meth:`_Reply.write_events`). The lines are prompt, not the model's: they are never fed or counted, so
the reply's tokens and its output budget are the model's alone, and with ``every_sec`` infinite the reply is one
segment (no stops). blank records the events and writes nothing. The reasoning kept for later turns holds the
lines, as it holds the interval clock's stamps.
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from . import deepseek_v41
from .llm import (BACKOFF_BASE_SEC, BACKOFF_MAX_SEC, CallCancel, CallInterrupted, LLMError, LLMResponse, Message,
                  ProviderError, ToolCall, ToolResult, ToolSpec, _classify, _parse_arguments, _Retry, _Slot, _wire,
                  chat_url, vllm_message)

THINK_OPEN, THINK_CLOSE, TOOL_OPEN, TOOL_CLOSE = "<think>", "</think>", "<tool_call>", "</tool_call>"
LINE_WAIT_SEC = 3.0  # a due stamp waits this long for the model to end its line, then is written mid-line
STAMP_LIKE = re.compile(r"\[(\d+:\d\d elapsed|\d\d:\d\d:\d\d UTC)\]")  # a stamp, the harness's or the model's
TAIL_TOKENS = 16  # the prompt's last tokens, read back to see whether the template opened the reasoning


@dataclass(frozen=True)
class CotClock:
    """``stamp(t)``: the line written into the reasoning at time ``t`` ("" writes nothing: blank); one about
    every ``every_sec`` of generation while the model reasons, none where the reasoning starts (counted from the
    model's first token, then from the first token after the last stamp). ``now``: the clock (tests inject
    one). ``events`` (the event clock, cot_clock_mode events; None otherwise): the (time, label) of each thing the
    orchestrator did or received since its previous call, each written as "<stamp> <label>" on a line of its own
    where this call's reasoning starts (none for blank); ``every_sec`` is then ``math.inf``, so the reply is decoded
    in one segment. ``bare`` (the event clock's labels): each line is its label alone, without a time."""

    stamp: Callable[[float], str]
    every_sec: float
    now: Callable[[], float] = time.time
    events: tuple[tuple[float, str], ...] | None = None
    bare: bool = False


EVENT_LABEL = re.compile(r"[a-z0-9 #_-]+")  # an event line's label: never text the model or the user wrote
# a line of the model's own reasoning that reads as an event line (prompts.COT_EVENT), with or without a time
EVENT_LINE_LIKE = re.compile(r"(?:\[[^\]\n]*\]\s*)?(?:[a-z]+(?:_[a-z]+)*|unknown tool) (?:started|ended)|"
                             r"(?:\[[^\]\n]*\]\s*)?(?:message(?: #\d+)? received|report from [a-z0-9 _-]+ received|"
                             r"timer went off|your response was interrupted)")


def server_urls(cfg: Any) -> tuple[str, str]:
    """(the /v1/completions URL, the server root that serves /tokenize and /detokenize) of a vllm model."""
    v1 = chat_url(cfg).removesuffix("/chat/completions")
    return f"{v1}/completions", v1.removesuffix("/v1")


# -- one reply across its segments -----------------------------------------------------------------


class _Reply:
    """What follows the rendered prompt (``gen``: ``<think>`` if opened here, the stamps and the model's
    text) and the call's counters. It stands in for :class:`subagents_bench.llm._Accumulator` as
    ``CallCancel.acc``: ``reasoning`` and ``text`` for ``partial()`` and ``streamed()``, and a slot in
    ``slots`` once a tool call starts streaming, for ``in_tool_call``."""

    def __init__(self, clock: CotClock, tail: str, tags: tuple[frozenset[Any], frozenset[Any]] | None = None,
                 fmt: ChatFormat | None = None):
        """``tail``: the end of the rendered prompt. A template that opens the reasoning (Qwen3.5, DeepSeek-V4.1)
        leaves it open; one that closes it (thinking off) leaves no reasoning to write into; otherwise it is opened
        here. ``tags``: the tokens (ids, or token texts) that end the reasoning and those that never count in it.
        ``fmt``: the model family's text (Qwen's by default)."""
        self.clock, self.tags, self.fmt = clock, tags, fmt or QWEN
        tail = tail.rstrip()
        self.gen = "" if tail.endswith((THINK_OPEN, THINK_CLOSE)) else f"{THINK_OPEN}\n"
        self.head = len(self.gen)  # characters of gen before the reasoning
        # where THINK_CLOSE starts in gen, and where the text after it starts (0, 0: no reasoning at all)
        self.close_at: int | None = 0 if tail.endswith(THINK_CLOSE) else None
        self.t_reasoning_end: float | None = None  # when the token ending the reasoning streamed (_segment)
        self.text_from = 0
        self.t_stamp = 0.0  # when the model went on after the last stamp (the next is due every_sec later)
        self.resumed = False
        self.slots: dict[int, _Slot] = {}
        self.details: dict[Any, Any] = {}
        self.usage: dict[str, Any] = {}  # the prompt's tokens once known: an aborted call's output is estimated
        self.n_chunks = self.n_reasoning_chunks = 0
        self.n_stamps = self.n_segments = self.segment_prompt_tokens = 0
        self.stamp_pause_sec = 0.0
        # the model's own tokens, from the token ids each chunk carries (return_token_ids)
        self.n_tokens = self.n_reasoning_tokens = 0
        self.ids_ended = False  # an id that ends the reasoning has streamed
        self.ids_missing = False  # a chunk came without token ids (a server before return_token_ids)
        self.n_dropped_tokens = 0  # streamed after a stamp's point in the same chunk: not in the reply
        self.stamps: list[str] = []
        self.stamp_times: list[float] = []  # when the harness wrote each stamp (the time it shows)
        self.conts: list[int] = []  # each segment's continuation tokens (the reply so far, stamps included)
        self.cuts: list[int] = []  # the reasoning's tokens at each stop for a stamp (blank's stops too)
        self.event_lines: list[str] = []  # the event clock's lines written where the reasoning starts
        self.cot_events: list[dict[str, Any]] | None = None  # the events this call took (blank's too)
        self.events_end = self.head  # where the model's own reasoning starts in gen, after the event lines

    def write_events(self, events: tuple[tuple[float, str], ...]) -> None:
        """The event clock: record the events, and write a line for each ("<stamp> <label>", none for blank) where
        the reasoning starts, then a blank line, before the first segment (in the smoke, DeepSeek went on writing
        lines of its own after a block that ended without one). The lines are prompt, not the model's: they are never fed,
        counted or stamped, so the reply's tokens, its output budget and its stops are the model's alone."""
        self.cot_events = [{"t": round(t, 3), "event": label} for t, label in events]
        if self.close_at is not None:  # no reasoning to write into (thinking off)
            return
        for t, label in events:
            if not EVENT_LABEL.fullmatch(label):
                raise ValueError(f"event label {label!r} is not fixed lowercase text")
            stamp = self.clock.stamp(t)
            if stamp or self.clock.bare:
                line = f"{stamp} {label}" if stamp else label
                self.gen += ("" if not self.gen or self.gen.endswith("\n") else "\n") + line + "\n"
                self.event_lines.append(line)
        if self.event_lines:  # a blank line ends the block: the model starts its own paragraph, not one more line
            self.gen += "\n"
        self.events_end = len(self.gen)

    @property
    def reasoning(self) -> list[str]:
        return [self.gen[self.head:len(self.gen) if self.close_at is None else self.close_at]]

    @property
    def text(self) -> list[str]:
        return [] if self.close_at is None else [self.gen[self.text_from:]]

    def feed(self, text: str, now: float) -> None:
        if not self.resumed:  # the first token after a stamp: the interval starts now
            self.t_stamp, self.resumed = now, True
        start = max(self.head, len(self.gen) - max(map(len, self.fmt.ends)) + 1)
        self.gen += text
        self.n_chunks += 1
        if self.close_at is None:
            # </think>, or (Qwen) a call written before it: the reasoning ends where the call starts
            ends = [(i, i + len(e) if e == THINK_CLOSE else i) for e in self.fmt.ends
                    for i in [self.gen.find(e, start)] if i >= 0]
            if ends:
                self.close_at, self.text_from = min(ends)
            else:
                self.n_reasoning_chunks += 1
        if self.close_at is not None and not self.slots:
            after = self.gen[self.text_from:]
            if any(mark in after for mark in self.fmt.tool_marks):
                self.slots[0] = _Slot(name="tool_call")

    def count(self, ids: list[Any], stop: bool) -> None:
        """Count a chunk's tokens (after :meth:`feed` has its text): token ids (vLLM) or token texts (Prime's
        logprobs). The reasoning's are counted as vLLM's qwen3 parser counts the chat endpoint's
        ``reasoning_tokens``: the tokens before the first one that ends the reasoning (``</think>``; Qwen's
        ``<tool_call>``), except ``<think>``, ``</tool_call>`` and the stop token that ends a reply (``stop``:
        the chunk's last token). Without the tags' ids, the tokens of the chunks that left the reasoning open (an
        estimate)."""
        self.n_tokens += len(ids)
        n = len(ids) - 1 if stop and ids else len(ids)
        if self.tags is None:
            if self.close_at is None:
                self.n_reasoning_tokens += n
        else:
            ends, skip = self.tags
            for t in ids[:n]:
                if self.ids_ended:
                    break
                if t in ends:
                    self.ids_ended = True
                elif t not in skip:
                    self.n_reasoning_tokens += 1
        if not self.ids_missing:  # what an interrupted call records (records.EpisodeRecorder._interrupted)
            self.usage["completion_tokens"] = self.n_tokens
            if self.tags is not None:
                self.usage["completion_tokens_details"] = {"reasoning_tokens": self.n_reasoning_tokens}

    def no_ids(self) -> None:
        """A chunk came without token ids: the counts are the chunks' (one token each on vLLM), estimates."""
        if not self.ids_missing:
            self.ids_missing = True
            self.usage.pop("completion_tokens", None)
            self.usage.pop("completion_tokens_details", None)

    def stamp(self, now: float) -> None:
        """Write the stamp for ``now`` at the start of a line, while the reasoning is open (nothing for blank),
        followed by the format's ``stamp_end``: a space for Qwen, which then goes on writing that line (a stamp on
        a line of its own ended Qwen3.5-9B's reasoning), a newline for DeepSeek-V4.1 (which ended its reasoning
        more often after a stamp it had to go on from mid-line)."""
        line = self.clock.stamp(now) if self.close_at is None else ""
        self.t_stamp, self.resumed = now, False
        if self.close_at is None:
            self.cuts.append(self.n_reasoning_tokens)
        if line:
            self.gen += ("" if not self.gen or self.gen.endswith("\n") else "\n") + line + self.fmt.stamp_end
            self.n_stamps += 1
            self.stamps.append(line)
            self.stamp_times.append(now)

    def stamp_due(self, now: float) -> bool:
        if self.close_at is not None or now - self.t_stamp < self.clock.every_sec:
            return False
        if any(self.gen.endswith(tag[:k]) for tag in self.fmt.ends for k in range(1, len(tag))):
            return False  # never inside a tag that is still streaming
        return self.gen.endswith("\n") or now - self.t_stamp >= self.clock.every_sec + LINE_WAIT_SEC

    @property
    def reasoning_after_cuts(self) -> list[int]:
        """The reasoning tokens the model wrote after each stop, up to the next stop or the reasoning's end (or, in
        a call cut short, the end of what it streamed): a stamp the model stops thinking at shows as 0."""
        ends = self.cuts[1:] + [self.n_reasoning_tokens]
        return [b - a for a, b in zip(self.cuts, ends)]

    @property
    def n_model_stamps(self) -> int:
        """Stamp-like lines in the reasoning that the harness did not write (the model imitating the clock)."""
        ours = sum(1 for line in self.event_lines if STAMP_LIKE.search(line))  # labels's lines carry no stamp
        return max(0, len(STAMP_LIKE.findall(self.reasoning[0])) - self.n_stamps - ours)

    @property
    def n_model_event_lines(self) -> int:
        """Lines of the model's own reasoning (after the event clock's lines) that read as event lines, with a time
        or without one (labels): the model writing events of its own."""
        own = self.reasoning[0][max(0, self.events_end - self.head):]
        return sum(1 for line in own.split("\n") if EVENT_LINE_LIKE.fullmatch(line.strip()))

    def record_fields(self) -> dict[str, Any]:
        """The calls.jsonl fields of the clock (docs/DATA.md)."""
        return {"n_segments": self.n_segments, "n_stamps": self.n_stamps,
                "segment_prompt_tokens": self.segment_prompt_tokens, "stamp_pause_sec": self.stamp_pause_sec,
                "n_dropped_tokens": self.n_dropped_tokens, "reasoning_after_cuts": self.reasoning_after_cuts,
                "n_model_stamps": self.n_model_stamps, "stamp_times": [round(t, 3) for t in self.stamp_times],
                **({"n_event_lines": len(self.event_lines), "cot_events": self.cot_events,
                    "n_model_event_lines": self.n_model_event_lines} if self.cot_events is not None else {})}


# -- requests ---------------------------------------------------------------------------------------


class _Retries:
    """The chat path's retry rules (``ChatClient.complete``) for every request of one call: full-jitter backoff
    per request, at most ``max_retries`` failed attempts in the call that are not throttling, and none that
    would start past ``retry_budget_sec``. A cancel stops a backoff (CallInterrupted)."""

    def __init__(self, client: Any, cancel: CallCancel | None, t_start: float):
        self.client, self.cancel, self.t_start = client, cancel, t_start
        self.failures = self.retries = 0
        self.backoff = 0.0

    @property
    def n_attempts(self) -> int:
        return 1 + self.retries

    def run(self, fn: Callable[[], Any]) -> Any:
        cfg, tries = self.client.cfg, 0
        while True:
            tries += 1
            try:
                return fn()
            except _Retry as e:
                if self.cancel is not None and self.cancel.is_set():
                    raise CallInterrupted("interrupted") from None
                self.failures += not e.throttled
                delay = self.client._rng.uniform(0.0, min(BACKOFF_MAX_SEC, BACKOFF_BASE_SEC * 2 ** (tries - 1)))
                if self.failures > cfg.max_retries or time.time() + delay - self.t_start > cfg.retry_budget_sec:
                    raise ProviderError(
                        f"{cfg.model}: giving up after {self.n_attempts} attempt(s) in "
                        f"{time.time() - self.t_start:.0f}s: {e}",
                        status=e.status, n_attempts=self.n_attempts, backoff_sec=self.backoff,
                    ) from None
                if self.cancel is None:
                    self.client._sleep(delay)
                elif self.cancel.wait(delay):
                    raise CallInterrupted("interrupted during a retry's backoff") from None
                self.retries += 1
                self.backoff += delay
                if self.cancel is not None:
                    self.cancel.n_attempts, self.cancel.backoff_sec = self.n_attempts, self.backoff
            except LLMError as e:
                e.n_attempts, e.backoff_sec = self.n_attempts, self.backoff
                raise


def _check_cancel(cancel: CallCancel | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CallInterrupted("interrupted")


def _post(client: Any, url: str, body: dict[str, Any], headers: dict[str, str],
          cancel: CallCancel | None) -> dict[str, Any]:
    """One JSON request (/tokenize, /detokenize): its answer, or the error to raise or retry."""
    _check_cancel(cancel)
    try:
        resp = client._http.post(url, json=body, headers=headers)
    except httpx.TransportError as e:
        _check_cancel(cancel)
        raise _Retry(f"{url}: {type(e).__name__}: {e}") from None
    if resp.status_code >= 300:
        err = _classify(resp.status_code, resp.text)
        if err is not None:
            err.args = (f"{url}: {err}",)
            raise err
        raise _Retry(f"{url}: HTTP {resp.status_code}: {resp.text[:300]}", resp.status_code)
    try:
        return resp.json()
    except ValueError as e:
        raise _Retry(f"{url}: unparseable JSON: {e}", resp.status_code) from None


def _tag_ids(client: Any, root: str, headers: dict[str, str], cancel: CallCancel | None,
             retries: _Retries) -> tuple[frozenset[int], frozenset[int]] | None:
    """(the ids that end the reasoning, the ids that never count in it) when ``</think>``, ``<tool_call>``,
    ``<think>`` and ``</tool_call>`` are one token each, as in Qwen3 and Qwen3.5; else None. Looked up once per
    client."""
    if not hasattr(client, "_cot_tag_ids"):
        body = {"model": client.cfg.model, "prompt": THINK_CLOSE + TOOL_OPEN + THINK_OPEN + TOOL_CLOSE,
                "add_special_tokens": False}
        ids = retries.run(lambda: _post(client, f"{root}/tokenize", body, headers, cancel))["tokens"]
        client._cot_tag_ids = (frozenset(ids[:2]), frozenset(ids[2:])) if len(ids) == 4 else None
    return client._cot_tag_ids


def _tool_specs(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                              "parameters": t.parameters}} for t in tools]


class _Vllm:
    """A vLLM server: its /tokenize renders the conversation with the server's own template, prompts are token ids,
    and each chunk carries its token ids (``return_token_ids``)."""

    def __init__(self, client: Any, headers: dict[str, str], cancel: CallCancel | None, retries: _Retries):
        self.client, self.headers, self.cancel, self.retries = client, headers, cancel, retries
        self.url, self.root = server_urls(client.cfg)
        self.prompt: list[int] = []

    def start(self, system: str, messages: list[Message], tools: list[ToolSpec], clock: CotClock) -> _Reply:
        cfg, post = self.client.cfg, self._post
        chat: dict[str, Any] = {"model": cfg.model, "add_generation_prompt": True,
                                "messages": [{"role": "system", "content": system}]
                                + [vllm_message(w) for m in messages for w in _wire(m)]}
        if tools:
            chat["tools"] = _tool_specs(tools)
        self.prompt = self.retries.run(lambda: post("/tokenize", chat))["tokens"]
        tail = self.retries.run(lambda: post("/detokenize", {"model": cfg.model, "tokens": self.prompt[-TAIL_TOKENS:]}))
        reply = _Reply(clock, tail["prompt"], _tag_ids(self.client, self.root, self.headers, self.cancel, self.retries))
        reply.usage = {"prompt_tokens": len(self.prompt)}  # known: an interrupted call's output is what is estimated
        return reply

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        return _post(self.client, f"{self.root}{path}", body, self.headers, self.cancel)

    def body(self, reply: _Reply) -> tuple[dict[str, Any] | None, int]:
        """The next segment's request (None: no output budget left) and its continuation's tokens."""
        cfg = self.client.cfg
        cont = self._post("/tokenize", {"model": cfg.model, "prompt": reply.gen, "add_special_tokens": False}
                          )["tokens"] if reply.gen else []
        left = cfg.max_output_tokens - len(cont)  # stamps take from the output budget too: the context stays fixed
        if left <= 0:
            return None, len(cont)
        return {"model": cfg.model, "prompt": self.prompt + cont, "max_tokens": left, "temperature": cfg.temperature,
                "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}, len(cont)

    @staticmethod
    def pieces(choice: dict[str, Any]) -> list[tuple[str, list[Any] | None, bool]]:
        ids = choice.get("token_ids")  # also on a chunk without text (a character still incomplete)
        return [(choice.get("text") or "", ids if isinstance(ids, list) else None, choice.get("finish_reason") == "stop")]

    def prompt_tokens(self, reply: _Reply, state: dict[str, Any]) -> tuple[int, bool]:
        return len(self.prompt), False


class _Raw:
    """A provider's raw /completions with the conversation rendered here in the model's own format (``chat_format``;
    Prime, which has no /tokenize): text prompts, and each chunk's tokens from its logprobs (token texts, one per
    generated token; Prime merges up to about 20 tokens into a chunk)."""

    def __init__(self, client: Any, headers: dict[str, str], cancel: CallCancel | None, retries: _Retries,
                 fmt: ChatFormat):
        self.client, self.headers, self.fmt = client, headers, fmt
        self.url = completions_url(client.cfg)
        self.prompt = ""

    def start(self, system: str, messages: list[Message], tools: list[ToolSpec], clock: CotClock) -> _Reply:
        assert self.fmt.render is not None
        cfg = self.client.cfg
        self.prompt = self.fmt.render(system, [w for m in messages for w in _wire(m)], _tool_specs(tools),
                                      cfg.reasoning_effort)
        # the prompt's tokens come with a finished segment's usage
        return _Reply(clock, self.prompt[-TAIL_TOKENS * 8:], (frozenset({THINK_CLOSE}), frozenset({THINK_OPEN})),
                      self.fmt)

    def body(self, reply: _Reply) -> tuple[dict[str, Any] | None, int]:
        cfg = self.client.cfg
        # the reply so far: its tokens as generated, and the stamps' (estimated: no tokenizer here). The budget is
        # spent only by the model's own tokens, so the last segment always runs to the end and reports usage (a
        # stamp's estimate can then overrun max_output_tokens by a few tokens)
        cont = reply.n_tokens + sum(len(st) // 3 + 1 for st in reply.stamps)
        if reply.n_tokens >= cfg.max_output_tokens:
            return None, cont
        left = max(1, cfg.max_output_tokens - cont)
        return {"model": cfg.model, "prompt": self.prompt + reply.gen, "max_tokens": left,
                "temperature": cfg.temperature, "stream": True, "stream_options": {"include_usage": True},
                "logprobs": 1}, cont

    @staticmethod
    def pieces(choice: dict[str, Any]) -> list[tuple[str, list[Any] | None, bool]]:
        """The chunk token by token when its tokens' texts make up its text (so a stamp can come at the line end
        inside a merged chunk); else whole (a character split across byte tokens)."""
        text, stop = choice.get("text") or "", choice.get("finish_reason") == "stop"
        tokens = (choice.get("logprobs") or {}).get("tokens")
        if not isinstance(tokens, list):
            return [(text, None, stop)]
        if len(tokens) > 1 and "".join(tokens) == text:
            return [(t, [t], stop and k == len(tokens) - 1) for k, t in enumerate(tokens)]
        return [(text, tokens, stop)]

    def prompt_tokens(self, reply: _Reply, state: dict[str, Any]) -> tuple[int, bool]:
        """The conversation's tokens: the last segment's prompt less the reply it went on from (estimated when there
        was one: its stamps' tokens are estimates)."""
        reported = state.get("prompt_usage")
        if reported is None:  # no segment finished (the budget ran out first): about 4 characters a token
            return round(len(self.prompt) / 4), True
        return max(0, reported - (reply.conts[-1] if reply.conts else 0)), len(reply.conts) > 1


def completions_url(cfg: Any) -> str:
    """The raw /completions URL beside a provider's chat endpoint (Prime: .../api/v1/completions)."""
    return chat_url(cfg).removesuffix("/chat/completions") + "/completions"


def complete(client: Any, system: str, messages: list[Message], tools: list[ToolSpec], clock: CotClock,
             cancel: CallCancel | None = None) -> LLMResponse:
    """One orchestrator call with the clock in its reasoning, through ``client`` (a vllm
    :class:`~subagents_bench.llm.ChatClient`, or a Prime one whose model has a ``chat_format``: its HTTP pool,
    retry settings and headers)."""
    cfg = client.cfg
    t_start = time.time()
    headers = client.headers()
    retries = _Retries(client, cancel, t_start)
    server: _Vllm | _Raw
    if cfg.provider == "vllm":
        server = _Vllm(client, headers, cancel, retries)
    elif getattr(cfg, "chat_format", None) in CHAT_FORMATS:
        server = _Raw(client, headers, cancel, retries, CHAT_FORMATS[cfg.chat_format])
    else:
        raise ProviderError(f"{cfg.model}: the clock in the reasoning needs a vllm server, or a prime model with a "
                            f"chat_format, not provider {cfg.provider!r}", n_attempts=0)
    reply = server.start(system, messages, tools, clock)
    if clock.events is not None:  # the event clock: its lines open the reasoning, before the first segment
        reply.write_events(clock.events)
    if cancel is not None:
        cancel.acc, cancel.n_attempts = reply, retries.n_attempts
    state: dict[str, Any] = {"t_first": None, "t_stop": None, "finish": None, "completion": 0, "estimated": False,
                             "cached": 0, "prompt_usage": None}

    def segment() -> str | None:
        """The reply so far as the next segment's prompt, and that segment streamed: its finish reason, or None if
        stopped for a stamp."""
        body, cont = server.body(reply)
        if body is None:
            return "length"
        reply.n_segments += 1
        reply.conts.append(cont)
        reply.segment_prompt_tokens += reply.usage.get("prompt_tokens", 0) + cont
        return _segment(client, server, body, headers, cancel, reply, state)

    while state["finish"] is None:
        state["finish"] = retries.run(segment)
        if state["finish"] is None:
            now = clock.now()
            state["t_stop"] = time.time()
            reply.stamp(now)
    reasoning = reply.reasoning[0].strip("\n").rstrip()  # a stamp right before the end leaves its space
    after = reply.text[0].replace(THINK_CLOSE, "") if reply.text else ""  # a second </think> is dropped, as vLLM does
    text, calls = reply.fmt.parse(after, tools, state["finish"] == "length")
    prompt_tokens, prompt_estimated = server.prompt_tokens(reply, state)
    if isinstance(server, _Raw):  # the conversation's tokens are only known now
        reply.segment_prompt_tokens = reply.n_segments * prompt_tokens + sum(reply.conts)
    t_end = time.time()
    if reply.ids_missing:  # a server without token ids: one token a chunk where no usage came
        completion, reasoning_tokens, estimated = state["completion"], reply.n_reasoning_chunks, True
    else:
        completion, reasoning_tokens, estimated = reply.n_tokens, reply.n_reasoning_tokens, reply.tags is None
    return LLMResponse(
        text=text, tool_calls=calls, finish_reason="tool_calls" if calls else state["finish"], reasoning=reasoning,
        prompt_tokens=prompt_tokens, cached_tokens=min(state["cached"], prompt_tokens), completion_tokens=completion,
        reasoning_tokens=reasoning_tokens, t_start=t_start, t_first_chunk=state["t_first"],
        t_reasoning_end=(reply.t_reasoning_end or t_end) if reasoning_tokens else None, t_end=t_end,  # as the chat path
        n_attempts=retries.n_attempts, backoff_sec=retries.backoff, n_chunks=reply.n_chunks,
        n_segments=reply.n_segments, n_stamps=reply.n_stamps, segment_prompt_tokens=reply.segment_prompt_tokens,
        stamp_pause_sec=reply.stamp_pause_sec, tokens_estimated=estimated or prompt_estimated,
        n_dropped_tokens=reply.n_dropped_tokens, reasoning_after_cuts=reply.reasoning_after_cuts,
        n_model_stamps=reply.n_model_stamps, stamp_times=[round(t, 3) for t in reply.stamp_times],
        n_event_lines=len(reply.event_lines), cot_events=reply.cot_events, n_model_event_lines=reply.n_model_event_lines,
    )


def _segment(client: Any, server: _Vllm | _Raw, body: dict[str, Any], headers: dict[str, str],
             cancel: CallCancel | None, reply: _Reply, state: dict[str, Any]) -> str | None:
    """Stream one segment into ``reply``. Fails (retryable) once ``request_timeout_sec`` pass without data, like
    the chat path. Returning None leaves the ``with``, which closes the stream: the server aborts the request."""
    timeout = client.cfg.request_timeout_sec
    finish, done, chunks, counted, last = None, False, 0, False, time.time()

    def went_on(now: float) -> None:
        """The model's text came: the stall timer, the first chunk, and the pause since the last stamp."""
        nonlocal last
        last = now
        if state["t_first"] is None:
            state["t_first"] = now
        if cancel is not None:
            cancel.t_first = cancel.t_first or now
        if state["t_stop"] is not None:
            reply.stamp_pause_sec += now - state["t_stop"]
            state["t_stop"] = None

    try:
        with client._http.stream("POST", server.url, json=body, headers=headers) as resp:
            if resp.status_code >= 300:
                text = resp.read().decode("utf-8", "replace")
                raise _classify(resp.status_code, text) or _Retry(f"HTTP {resp.status_code}: {text[:300]}",
                                                                   resp.status_code)
            for line in resp.iter_lines():
                _check_cancel(cancel)
                now = time.time()
                carried = False
                if line.startswith("data:"):
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise _Retry(f"stream error: {str(chunk['error'])[:300]}", 200)
                    usage = chunk.get("usage")
                    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                        state["completion"] += usage["completion_tokens"]
                        counted = True
                        if usage.get("prompt_tokens") is not None:
                            state["prompt_usage"] = usage["prompt_tokens"]
                        # the cache of the last segment that reports usage (only a segment that runs to the end
                        # does): its prompt is the conversation and the reply so far, so complete() caps it
                        state["cached"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                    for choice in chunk.get("choices") or []:
                        if choice.get("index", 0) != 0:
                            continue
                        fin = choice.get("finish_reason")
                        pieces = server.pieces(choice)
                        for k, (text, units, stop) in enumerate(pieces):
                            if text:
                                was_open = reply.close_at is None
                                reply.feed(text, reply.clock.now())
                                if was_open and reply.close_at is not None:  # the reasoning ended in this chunk
                                    reply.t_reasoning_end = now
                                chunks += 1
                                carried = True
                            if units is not None:
                                reply.count(units, stop)
                            elif text:
                                reply.no_ids()
                            if text and fin is None and k < len(pieces) - 1 and reply.stamp_due(reply.clock.now()):
                                # due at a line end inside a merged chunk: the rest of it is not part of the reply
                                reply.n_dropped_tokens += sum(len(u or ()) for _, u, _ in pieces[k + 1:])
                                went_on(now)
                                return None
                        finish = fin or finish
                if carried:
                    went_on(now)
                    if finish is None and reply.stamp_due(reply.clock.now()):
                        return None
                elif now - last > timeout:
                    raise _Retry(f"stalled: no data for {now - last:.0f}s (keep-alive bytes only)", 200)
    except httpx.TransportError as e:
        _check_cancel(cancel)
        raise _Retry(f"{type(e).__name__}: {e}") from None
    except json.JSONDecodeError as e:
        raise _Retry(f"unparseable SSE data: {e}", 200) from None
    finally:
        # a segment stopped for a stamp (or failed, or ended without usage) reports no usage: one token a chunk;
        # what a failed segment streamed stays in the reply, and the retry goes on from it
        if chunks and not counted:
            state["completion"] += chunks
            state["estimated"] = True
    if not done and finish is None:
        raise _Retry("stream ended without finish_reason or [DONE]", 200)
    return finish


# -- tool calls in the raw text ---------------------------------------------------------------------

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.S)
FUNCTION_RE = re.compile(r"<function=([^>\n]*)>(.*?)(?:</function>|\Z)", re.S)
PARAMETER_RE = re.compile(r"<parameter=([^>\n]*)>(.*?)(?:</parameter>|(?=<parameter=)|\Z)", re.S)
TYPE_ALIASES = {"str": "string", "text": "string", "varchar": "string", "char": "string", "enum": "string",
                "int": "integer", "long": "integer", "short": "integer", "unsigned": "integer", "float": "number",
                "double": "number", "bool": "boolean", "dict": "object", "list": "array", "arr": "array",
                "sequence": "array"}
TYPE_ORDER = ("null", "integer", "number", "boolean", "object", "array", "string")


def parse_tool_calls(text: str, tools: list[ToolSpec], cut_off: bool = False) -> tuple[str, list[ToolCall]]:
    """(the visible text, the tool calls) of a reply's text after its reasoning. A ``<tool_call>`` block holds
    Qwen3's JSON (``{"name": ..., "arguments": {...}}``) or Qwen3.5's ``<function=NAME>`` with
    ``<parameter=KEY>`` values (also read without the ``<tool_call>`` wrapper). A block that is not a call (bad
    JSON, no name) stays in the text, as vLLM's parsers leave it. ``cut_off`` (the reply hit the output limit):
    an unclosed last block stays in the text too, rather than run with its arguments cut short."""
    schemas = {t.name: t.parameters for t in tools}
    calls: list[ToolCall] = []
    spans: list[tuple[int, int]] = []
    blocks = list(TOOL_CALL_RE.finditer(text)) or list(FUNCTION_RE.finditer(text))
    for m in blocks:
        if cut_off and not m.group(0).endswith(("</tool_call>", "</function>")):
            continue
        call = _call(m.group(0) if m.re is FUNCTION_RE else m.group(1), schemas)
        if call is not None:
            calls.append(call)
            spans.append(m.span())
    for a, b in reversed(spans):
        text = text[:a] + text[b:]
    return text.strip(), calls


def _call(body: str, schemas: dict[str, dict[str, Any]]) -> ToolCall | None:
    """One block's call: JSON first when it starts with "{" (its strings may hold ``<function=``), else XML."""
    body = body.strip()
    if body.startswith("{"):
        call = _json_call(body)
        if call is not None:
            return call
    fn = FUNCTION_RE.search(body)
    if fn is not None:
        name = fn.group(1).strip()
        props = (schemas.get(name) or {}).get("properties")
        args: dict[str, Any] = {}
        for p in PARAMETER_RE.finditer(fn.group(2)):
            key, raw = p.group(1).strip(), p.group(2)
            raw = raw[1:] if raw.startswith("\n") else raw
            raw = raw[:-1] if raw.endswith("\n") else raw
            args[key] = coerce(raw, props.get(key) if isinstance(props, dict) else None)
        return ToolCall(_new_id(), name, args) if name else None
    return _json_call(body)


def _json_call(body: str) -> ToolCall | None:
    try:
        obj = json.loads(body)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"]:
        return None
    raw = obj.get("arguments", obj.get("parameters", {}))
    args = raw if isinstance(raw, dict) else _parse_arguments(raw) if isinstance(raw, str) else {"_raw": raw}
    return ToolCall(_new_id(), obj["name"], args)


def _new_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


def coerce(raw: str, schema: Any) -> Any:
    """A ``<parameter>`` value typed by its JSON schema, as vLLM's qwen3_coder parser does: a parameter the
    schema does not name stays text; otherwise the first of null, integer, number, boolean, object, array, string
    that the schema allows and the text converts to, else JSON, else the text."""
    if not isinstance(schema, dict):
        return raw
    allowed = _types(schema) or {"string"}
    for kind in TYPE_ORDER:
        if kind in allowed:
            ok, value = _convert(raw, kind)
            if ok:
                return value
    ok, value = _json(raw)
    return value if ok else raw


def _types(schema: Any) -> set[str]:
    if not isinstance(schema, dict):
        return set()
    out: set[str] = set()
    kinds = schema.get("type")
    for k in [kinds] if isinstance(kinds, str) else kinds if isinstance(kinds, list) else []:
        if isinstance(k, str):
            out.add(TYPE_ALIASES.get(k.lower(), k.lower()))
    for v in schema.get("enum") or []:
        out.add({type(None): "null", bool: "boolean", int: "integer", float: "number", str: "string", dict: "object",
                 list: "array"}.get(type(v), "string"))
    for key in ("anyOf", "oneOf", "allOf"):
        for sub in schema.get(key) or []:
            out |= _types(sub)
    return out


def _json(raw: str) -> tuple[bool, Any]:
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return False, None
    return (False, None) if isinstance(value, float) and not math.isfinite(value) else (True, value)


def _convert(raw: str, kind: str) -> tuple[bool, Any]:
    text = raw.strip()
    if kind == "null":
        return (True, None) if text.lower() == "null" else (False, None)
    if kind in ("integer", "number"):
        try:
            return True, int(text)
        except ValueError:
            pass
        if kind == "integer":
            return False, None
        try:
            x = float(text)
        except ValueError:
            return False, None
        if not math.isfinite(x):
            return False, None
        return True, int(x) if x.is_integer() else x
    if kind == "boolean":
        low = text.lower()
        return (True, True) if low in ("true", "1") else (True, False) if low in ("false", "0") else (False, None)
    if kind in ("object", "array"):
        ok, value = _json(text)
        return (True, value) if ok and isinstance(value, dict if kind == "object" else list) else (False, None)
    return True, raw


# -- model families ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChatFormat:
    """How a model family's reply reads as raw text: what ends the reasoning, what shows a tool call has started,
    what follows a stamp, how the text after the reasoning parses (``parse(after, tools, cut_off)``), and, for a
    provider without /tokenize, how a conversation renders (``render(system, wire messages, tools, effort)``)."""

    name: str
    ends: tuple[str, ...]
    tool_marks: tuple[str, ...]
    stamp_end: str
    parse: Callable[[str, list[ToolSpec], bool], tuple[str, list[ToolCall]]]
    render: Callable[[str, list[dict[str, Any]], list[dict[str, Any]], str | None], str] | None = None


def _parse_dsml(after: str, tools: list[ToolSpec], cut_off: bool = False) -> tuple[str, list[ToolCall]]:
    text, calls = deepseek_v41.parse_calls(after, cut_off)
    return text, [ToolCall(_new_id(), name, args) for name, args in calls]


QWEN = ChatFormat("qwen", ends=(THINK_CLOSE, TOOL_OPEN), tool_marks=(TOOL_OPEN, "<function="), stamp_end=" ",
                  parse=parse_tool_calls)
DEEPSEEK_V41 = ChatFormat("deepseek-v4.1", ends=(THINK_CLOSE,), tool_marks=(deepseek_v41.CALLS_OPEN,),
                          stamp_end="\n", parse=_parse_dsml, render=deepseek_v41.render)
CHAT_FORMATS = {f.name: f for f in (DEEPSEEK_V41,)}  # config.CHAT_FORMATS names these


def chat_format(cfg: Any) -> ChatFormat:
    """The orchestrator model's family: its ``chat_format`` (a model whose prompt is rendered here), else Qwen's
    (a vLLM server renders it)."""
    return CHAT_FORMATS[cfg.chat_format] if getattr(cfg, "chat_format", None) else QWEN


def stamp_on_own_line(cfg: Any) -> bool:
    """Whether the model's stamps stand on a line of their own (the system prompt's clock paragraph says so)."""
    return chat_format(cfg).stamp_end == "\n"


def prompt_parity(client: Any) -> str | None:
    """Preflight for a model whose prompt the clock renders itself (``chat_format``): its chat endpoint and the
    rendering here must count the same prompt tokens, or the clocked conditions would not see what their chat-path
    twins see. The conversation has what sessions have: earlier reasoning with event lines and a stamp, a turn whose
    reasoning is only event lines (the event clock), two calls in one turn
    (results in call order), array and object arguments, a turn of text only, and a later user message. A fresh
    system prompt keeps an earlier request's cache out of it. The count does not see a change that keeps the
    length (the render's effort budget and its opening ``<think>`` are fixed by the code and the tests). The
    mismatch, or None."""
    cfg = client.cfg
    tools = [ToolSpec("bash", "Run a shell command.", {"type": "object", "properties": {
        "command": {"type": "string"}, "timeout_sec": {"type": "integer"}}, "required": ["command"]}),
             ToolSpec("reply", "Reply to the user.", {"type": "object", "properties": {
                 "to": {"type": "integer"}, "text": {"type": "string"}, "tags": {"type": "array"},
                 "meta": {"type": "object"}}})]
    messages = [
        Message("user", "Fix the bug in a.py."),
        Message("assistant", "", tool_calls=[ToolCall("call_1", "bash", {"command": "cat a.py", "timeout_sec": 5}),
                                             ToolCall("call_2", "bash", {"command": "ls"})],
                reasoning="[0:00 elapsed] message #1 received\nLook at the file first.\n[0:04 elapsed]\nThen run the tests."),
        Message("tool", tool_results=[ToolResult("call_2", "a.py\nb.py"),
                                      ToolResult("call_1", "print(1)\n\n[0:05 of 30:00 elapsed]")]),
        Message("assistant", "Looking at a.py now.\n\n[interrupted]"),
        Message("user", "[0:06 elapsed] Message from the user:\nAny progress?"),
        Message("assistant", "", tool_calls=[ToolCall("call_3", "reply", {"to": 1, "text": "Soon.", "tags": ["eta"],
                                                                          "meta": {"eta_min": 3}})],
                reasoning="[0:06 elapsed] message #2 received\n[0:06 elapsed] wait ended"),
        Message("tool", tool_results=[ToolResult("call_3", "sent")]),
    ]
    system = f"You are a careful engineer. Check {uuid.uuid4().hex[:12]}."
    headers = client.headers()
    chat = {**client._body(system, messages, tools), "stream": False, "max_tokens": 1}
    chat.pop("stream_options", None)
    raw = {"model": cfg.model, "prompt": chat_format(cfg).render(system, [w for m in messages for w in _wire(m)],
                                                                 _tool_specs(tools), cfg.reasoning_effort),
           "max_tokens": 1, "temperature": cfg.temperature}
    counts = []
    for url, body in ((chat_url(cfg), chat), (completions_url(cfg), raw)):
        for attempt in range(2):
            resp = client._http.post(url, json=body, headers=headers)
            if resp.status_code != 429 or attempt:  # busy, not down: once more after a moment
                break
            client._sleep(5.0)
        if resp.status_code >= 300:
            return f"{url}: HTTP {resp.status_code}: {resp.text[:200]}"
        counts.append((resp.json().get("usage") or {}).get("prompt_tokens"))
    if counts[0] != counts[1] or counts[0] is None:
        return (f"{cfg.model}: the chat endpoint counts {counts[0]} prompt tokens and the clock's {cfg.chat_format} "
                f"rendering {counts[1]} for the same conversation: the clocked conditions would not see the twins' "
                "prompt")
    return None
