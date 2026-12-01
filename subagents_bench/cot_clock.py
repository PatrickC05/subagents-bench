"""Clock in the reasoning (docs/DESIGN.md, *Clock in the reasoning*): the harness writes the time into the
orchestrator's reasoning while the model is still thinking (``interactive.cot_clock``; a vLLM server only).

A request cannot take new text while it generates, so the reply is decoded in segments. The prompt is the
conversation rendered by the server's own chat template (``/tokenize`` with the messages and tools, as
``/v1/chat/completions`` renders them); each segment streams from ``/v1/completions`` with that prompt followed
by the reply so far. Nothing is written where the reasoning starts (after ``<think>``, which is opened here when
the template does not end with it): the prompt already states the time, and a stamp as the reasoning's first line
makes Qwen3.5 end its reasoning at once. While the model is still reasoning, once ``every_sec`` has passed since
it started or since the last stamp, the segment is stopped at the next line end (or ``LINE_WAIT_SEC`` later), a
stamp is appended, and the next segment goes on from there: the model reads the time and keeps thinking.
``every_sec`` counts from the model's first token, and after a stamp from when the model goes on, so a slow
restart never shortens the next segment. Closing the stream makes vLLM abort the request, and
its prefix cache keeps what the next segment repeats. Once the reasoning ends (``</think>``, or a ``<tool_call>``
written before it, which vLLM's qwen3 parser also takes as the end) the segment runs to the end.

Without the chat endpoint, the reply is parsed here: the reasoning is what comes before its end, the tool calls
are the ``<tool_call>`` blocks after it (Qwen3's JSON or Qwen3.5's ``<function=...>`` form, whose parameter values
are typed by the tool's schema as vLLM's qwen3_coder parser types them; a block cut off at the output limit is
left as text), and the text is the rest. The ``blank`` clock stops and restarts the same segments and writes
nothing: the control for the stamps.

Each segment's text is tokenized again for the next one (``/tokenize``), so a stamp also costs that round trip and
the prefill of what the cache misses: ``stamp_pause_sec`` records the time from stopping a segment to the next
one's first token. Every request of the call follows the chat path's retry rules; a segment that fails goes on
from the text it streamed. A segment stopped for a stamp reports no usage, so each segment asks for the token ids
it streams (``return_token_ids``): the call's completion and reasoning tokens are counted from them, as the chat
endpoint counts them (:meth:`_Reply.count`).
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

from .llm import (BACKOFF_BASE_SEC, BACKOFF_MAX_SEC, CallCancel, CallInterrupted, LLMError, LLMResponse, Message,
                  ProviderError, ToolCall, ToolSpec, _classify, _parse_arguments, _Retry, _Slot, _wire, chat_url,
                  vllm_message)

THINK_OPEN, THINK_CLOSE, TOOL_OPEN, TOOL_CLOSE = "<think>", "</think>", "<tool_call>", "</tool_call>"
LINE_WAIT_SEC = 3.0  # a due stamp waits this long for the model to end its line, then is written mid-line
TAIL_TOKENS = 16  # the prompt's last tokens, read back to see whether the template opened the reasoning


@dataclass
class CotClock:
    """``stamp(t)``: the line written into the reasoning at time ``t`` ("" writes nothing: blank); one about
    every ``every_sec`` of generation while the model reasons, none where the reasoning starts (counted from the
    model's first token, then from the first token after the last stamp). ``now``: the clock (tests inject
    one)."""

    stamp: Callable[[float], str]
    every_sec: float
    now: Callable[[], float] = time.time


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

    def __init__(self, clock: CotClock, tail: str, tags: tuple[frozenset[int], frozenset[int]] | None = None):
        """``tail``: the end of the rendered prompt. A template that opens the reasoning (Qwen3.5) leaves it open;
        one that closes it (thinking off) leaves no reasoning to write into; otherwise it is opened here.
        ``tags``: the token ids that end the reasoning and those that never count in it (:func:`_tag_ids`)."""
        self.clock, self.tags = clock, tags
        tail = tail.rstrip()
        self.gen = "" if tail.endswith((THINK_OPEN, THINK_CLOSE)) else f"{THINK_OPEN}\n"
        self.head = len(self.gen)  # characters of gen before the reasoning
        # where THINK_CLOSE starts in gen, and where the text after it starts (0, 0: no reasoning at all)
        self.close_at: int | None = 0 if tail.endswith(THINK_CLOSE) else None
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

    @property
    def reasoning(self) -> list[str]:
        return [self.gen[self.head:len(self.gen) if self.close_at is None else self.close_at]]

    @property
    def text(self) -> list[str]:
        return [] if self.close_at is None else [self.gen[self.text_from:]]

    def feed(self, text: str, now: float) -> None:
        if not self.resumed:  # the first token after a stamp: the interval starts now
            self.t_stamp, self.resumed = now, True
        start = max(self.head, len(self.gen) - len(TOOL_OPEN) + 1)
        self.gen += text
        self.n_chunks += 1
        if self.close_at is None:
            ends = [(i, i + len(THINK_CLOSE)) for i in [self.gen.find(THINK_CLOSE, start)] if i >= 0] + \
                [(i, i) for i in [self.gen.find(TOOL_OPEN, start)] if i >= 0]  # a call written before </think>
            if ends:
                self.close_at, self.text_from = min(ends)
            else:
                self.n_reasoning_chunks += 1
        if self.close_at is not None and not self.slots:
            after = self.gen[self.text_from:]
            if "<tool_call>" in after or "<function=" in after:
                self.slots[0] = _Slot(name="tool_call")

    def count(self, ids: list[int], stop: bool) -> None:
        """Count a chunk's token ids (after :meth:`feed` has its text). The reasoning's are counted as vLLM's
        qwen3 parser counts the chat endpoint's ``reasoning_tokens``: the ids before the first one that ends the
        reasoning (``</think>``, ``<tool_call>``), except ``<think>``, ``</tool_call>`` and the stop token that
        ends a reply (``stop``: the chunk's last id). Without the tags' ids, the ids of the chunks that left the
        reasoning open (an estimate)."""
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
        """Write the stamp for ``now`` on a line of its own, while the reasoning is open (nothing for blank)."""
        line = self.clock.stamp(now) if self.close_at is None else ""
        self.t_stamp, self.resumed = now, False
        if line:
            self.gen += ("" if not self.gen or self.gen.endswith("\n") else "\n") + line + "\n"
            self.n_stamps += 1

    def stamp_due(self, now: float) -> bool:
        if self.close_at is not None or now - self.t_stamp < self.clock.every_sec:
            return False
        if any(self.gen.endswith(tag[:k]) for tag in (THINK_CLOSE, TOOL_OPEN) for k in range(1, len(tag))):
            return False  # never inside a tag that is still streaming
        return self.gen.endswith("\n") or now - self.t_stamp >= self.clock.every_sec + LINE_WAIT_SEC

    def record_fields(self) -> dict[str, Any]:
        """The calls.jsonl fields of the clock (docs/DATA.md)."""
        return {"n_segments": self.n_segments, "n_stamps": self.n_stamps,
                "segment_prompt_tokens": self.segment_prompt_tokens, "stamp_pause_sec": self.stamp_pause_sec}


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


def complete(client: Any, system: str, messages: list[Message], tools: list[ToolSpec], clock: CotClock,
             cancel: CallCancel | None = None) -> LLMResponse:
    """One orchestrator call with the clock in its reasoning, through ``client`` (a vllm
    :class:`~subagents_bench.llm.ChatClient`: its HTTP pool, retry settings and headers)."""
    cfg = client.cfg
    if cfg.provider != "vllm":
        raise ProviderError(f"{cfg.model}: the clock in the reasoning needs a vllm server, not provider "
                            f"{cfg.provider!r}", n_attempts=0)
    headers = client.headers()
    completions_url, root = server_urls(cfg)
    t_start = time.time()
    retries = _Retries(client, cancel, t_start)
    chat: dict[str, Any] = {"model": cfg.model, "add_generation_prompt": True,
                            "messages": [{"role": "system", "content": system}]
                            + [vllm_message(w) for m in messages for w in _wire(m)]}
    if tools:
        chat["tools"] = _tool_specs(tools)
    prompt = retries.run(lambda: _post(client, f"{root}/tokenize", chat, headers, cancel))["tokens"]
    tail = retries.run(lambda: _post(client, f"{root}/detokenize", {"model": cfg.model, "tokens": prompt[-TAIL_TOKENS:]},
                                     headers, cancel))["prompt"]
    reply = _Reply(clock, tail, _tag_ids(client, root, headers, cancel, retries))
    reply.usage = {"prompt_tokens": len(prompt)}  # an interrupted call's prompt is known; its output is estimated
    if cancel is not None:
        cancel.acc, cancel.n_attempts = reply, retries.n_attempts
    state: dict[str, Any] = {"t_first": None, "t_stop": None, "finish": None, "completion": 0, "estimated": False,
                             "cached": 0}

    def segment() -> str | None:
        """Tokenize the reply so far and stream one segment: its finish reason, or None if stopped for a stamp."""
        cont = _post(client, f"{root}/tokenize", {"model": cfg.model, "prompt": reply.gen, "add_special_tokens": False},
                     headers, cancel)["tokens"] if reply.gen else []
        left = cfg.max_output_tokens - len(cont)  # stamps take from the output budget too: the context stays fixed
        if left <= 0:
            return "length"
        body = {"model": cfg.model, "prompt": prompt + cont, "max_tokens": left, "temperature": cfg.temperature,
                "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}
        reply.n_segments += 1
        reply.segment_prompt_tokens += len(prompt) + len(cont)
        return _segment(client, completions_url, body, headers, cancel, reply, state)

    while state["finish"] is None:
        state["finish"] = retries.run(segment)
        if state["finish"] is None:
            now = clock.now()
            state["t_stop"] = time.time()
            reply.stamp(now)
    reasoning = reply.reasoning[0].strip("\n")
    after = reply.text[0].replace(THINK_CLOSE, "") if reply.text else ""  # a second </think> is dropped, as vLLM does
    text, calls = parse_tool_calls(after, tools, cut_off=state["finish"] == "length")
    if reply.ids_missing:  # a server without return_token_ids: one token a chunk where no usage came
        completion, reasoning_tokens, estimated = state["completion"], reply.n_reasoning_chunks, True
    else:
        completion, reasoning_tokens, estimated = reply.n_tokens, reply.n_reasoning_tokens, reply.tags is None
    return LLMResponse(
        text=text, tool_calls=calls, finish_reason="tool_calls" if calls else state["finish"], reasoning=reasoning,
        prompt_tokens=len(prompt), cached_tokens=state["cached"], completion_tokens=completion,
        reasoning_tokens=reasoning_tokens, t_start=t_start, t_first_chunk=state["t_first"], t_end=time.time(),
        n_attempts=retries.n_attempts, backoff_sec=retries.backoff, n_chunks=reply.n_chunks,
        n_segments=reply.n_segments, n_stamps=reply.n_stamps, segment_prompt_tokens=reply.segment_prompt_tokens,
        stamp_pause_sec=reply.stamp_pause_sec, tokens_estimated=estimated,
    )


def _segment(client: Any, url: str, body: dict[str, Any], headers: dict[str, str], cancel: CallCancel | None,
             reply: _Reply, state: dict[str, Any]) -> str | None:
    """Stream one segment into ``reply``. Fails (retryable) once ``request_timeout_sec`` pass without data, like
    the chat path. Returning None leaves the ``with``, which closes the stream: vLLM aborts the request."""
    timeout = client.cfg.request_timeout_sec
    first_segment = reply.n_segments == 1
    finish, done, chunks, counted, last = None, False, 0, False, time.time()
    try:
        with client._http.stream("POST", url, json=body, headers=headers) as resp:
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
                        if first_segment:
                            state["cached"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                    for choice in chunk.get("choices") or []:
                        if choice.get("index", 0) != 0:
                            continue
                        if choice.get("text"):
                            reply.feed(choice["text"], reply.clock.now())
                            chunks += 1
                            carried = True
                        ids = choice.get("token_ids")
                        if isinstance(ids, list):  # also on a chunk without text (a character still incomplete)
                            reply.count(ids, stop=choice.get("finish_reason") == "stop")
                        elif choice.get("text"):
                            reply.no_ids()
                        finish = choice.get("finish_reason") or finish
                if carried:
                    last = now
                    if state["t_first"] is None:
                        state["t_first"] = now
                    if cancel is not None:
                        cancel.t_first = cancel.t_first or now
                    if state["t_stop"] is not None:
                        reply.stamp_pause_sec += now - state["t_stop"]
                        state["t_stop"] = None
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
