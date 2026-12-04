"""Episode records: one JSONL file per kind plus ``episode.json``, written as events happen.

The recorder is thread-safe. ``finalize`` computes every episode total from the records
written (so totals equal the JSONL sums) and closes the episode: later records (a thread
still unwinding after harbor's cancel) are dropped and counted in ``dropped``.

Tool listeners (``add_tool_listener``) see every ``tools`` record written by :meth:`EpisodeRecorder.tool`
right after it is written, in the agent's thread: the workspace snapshots
(:mod:`subagents_bench.snapshots`) are triggered this way. A listener must return at once; what it
raises is swallowed, so it never changes the tool call.
"""

from __future__ import annotations

import functools
import json
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from .config import ExperimentConfig
from .environment import AgentStopped
from .llm import (BillingError, CallCancel, CallInterrupted, LLMError, LLMResponse, Message, ProviderError, ToolCall,
                  ToolSpec)
from .tools import ToolOutput

ROLES = ("orchestrator", "subagent", "arbiter", "debate")
KINDS = ("calls", "tools", "steps", "spawns", "dispatches", "arbitrations", "inbox", "replies", "snapshots",
         "timers", "transcript")
POLL_SEC = 0.2
ABORT_GRACE_SEC = 2.0  # an interrupted call not unwound by then is abandoned (its thread ends on its own)
CHARS_PER_TOKEN = 4.0  # an aborted call's prompt estimate when no earlier call of the agent reported usage
# ... and its completion estimate's tokens per streamed chunk: Sail sends about 16 tokens a chunk
# (DeepSeek-V4.1-Flash, 2026-10-16: median 16, 10th-90th percentile 14-20 over 128 calls)
TOKENS_PER_CHUNK = 16.0
ARG_CHARS = 2000  # per string argument of a tool call in its record (the transcript has them whole)


def clip_arguments(arguments: Any) -> Any:
    """A tool call's arguments for its record: long strings cut to ``ARG_CHARS``."""
    if not isinstance(arguments, dict):
        return arguments
    return {k: v[:ARG_CHARS] if isinstance(v, str) else v for k, v in arguments.items()}


@functools.cache
def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True)
    except OSError:
        return None
    return out.stdout.strip() or None


@dataclass(frozen=True)
class Who:
    """The agent an event belongs to."""

    role: str
    agent_id: str
    dispatch_id: str | None = None
    group_id: str | None = None
    arbitration_id: str | None = None

    def fields(self) -> dict[str, Any]:
        return {"role": self.role, "agent_id": self.agent_id, "dispatch_id": self.dispatch_id,
                "group_id": self.group_id, "arbitration_id": self.arbitration_id}

    def with_group(self, group_id: str) -> "Who":
        return replace(self, group_id=group_id)


def complete_stoppable(client: Any, system: str, messages: list[Message], tools: list[ToolSpec],
                       stop: threading.Event, interrupt: Callable[[CallCancel], bool] | None = None,
                       cancel: CallCancel | None = None, clock: Any = None) -> LLMResponse:
    """``client.complete`` that is abandoned (AgentStopped) as soon as ``stop`` is set. With
    ``interrupt`` (and its ``cancel``), the call is aborted once ``interrupt(cancel)`` is true (a
    cause string, or True for ``message``; it becomes ``cancel.cause``): the stream is closed and
    CallInterrupted raised (a reply that ends meanwhile is kept)."""
    if stop.is_set():
        raise AgentStopped("episode stopped")
    box: dict[str, Any] = {}
    done = threading.Event()

    def target() -> None:
        try:
            kw: dict[str, Any] = {} if cancel is None else {"cancel": cancel}
            if clock is not None:  # the clock in the reasoning (cot_clock.py)
                kw["clock"] = clock
            box["r"] = client.complete(system, messages, tools, **kw)
        except BaseException as e:  # re-raised in the caller's thread
            box["e"] = e
        finally:
            done.set()

    threading.Thread(target=target, daemon=True).start()
    t_cancel = None
    while not done.wait(POLL_SEC):
        if stop.is_set():
            if cancel is not None:
                cancel.cancel()  # close the stream rather than leave it running
            raise AgentStopped("episode stopped during an LLM call")
        cause = cancel is not None and t_cancel is None and interrupt is not None and interrupt(cancel)
        if cause:
            cancel.cause = cause if isinstance(cause, str) else "message"
            cancel.cancel()
            t_cancel = time.time()
        if t_cancel is not None and time.time() - t_cancel > ABORT_GRACE_SEC:
            raise CallInterrupted("abandoned: the stream did not close in time")
    if "e" in box:
        raise box["e"]
    return box["r"]


def prompt_chars(system: str, messages: list[Message], tools: list[ToolSpec]) -> int:
    """A request's size in characters (system prompt, messages, tool specs), for token estimates."""
    n = len(system) + sum(len(json.dumps(t.parameters)) + len(t.name) + len(t.description) for t in tools)
    for m in messages:
        n += len(m.content or "") + len(m.reasoning or "") + sum(len(r.content) for r in m.tool_results)
        n += sum(len(c.name) + len(json.dumps(c.arguments, default=str)) for c in m.tool_calls)
    return n


class EpisodeRecorder:
    def __init__(self, episode_dir: str | Path, config: ExperimentConfig, *, task_name: str,
                 trial_name: str | None = None):
        self.dir = Path(episode_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.episode_id = uuid.uuid4().hex[:12]
        self.stop_event = threading.Event()
        self.failure: LLMError | None = None  # the first provider or billing failure
        self.records: dict[str, list[dict]] = {k: [] for k in KINDS if k != "transcript"}
        self.dropped = 0
        self.finalized = False
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {}
        self._tool_listeners: list[Callable[[dict[str, Any]], None]] = []
        self._last_prompt: dict[str, tuple[int, int]] = {}  # agent_id -> (prompt chars, prompt tokens) of its last call
        self._chunk_tokens: dict[str, tuple[int, int]] = {}  # agent_id -> (completion tokens, chunks) of its calls
        subagents = config.topology == "subagents"
        self.episode: dict[str, Any] = {
            "episode_id": self.episode_id,
            "condition": config.name,
            "topology": config.topology,
            "strategy": config.subagent.strategy if subagents else None,
            "scope": config.subagent.scope if subagents else None,
            "orchestrator_model": config.orchestrator.model,
            "subagent_model": config.subagent_model.model if subagents else None,
            "task_name": task_name,
            "trial_name": trial_name,
            "git_commit": git_commit(),
            "config": config.to_dict(),
            "t_start": time.time(),
            "exit_reason": None,
        }
        for kind in KINDS:
            (self.dir / f"{kind}.jsonl").touch()
        self._write_episode()

    def new_id(self, kind: str) -> str:
        with self._lock:
            self._counters[kind] = n = self._counters.get(kind, 0) + 1
        return f"{kind}-{n}"

    def write(self, kind: str, record: dict[str, Any]) -> None:
        line = json.dumps({"episode_id": self.episode_id, **record}, default=str, ensure_ascii=False)
        with self._lock:
            if self.finalized:
                self.dropped += 1
                return
            with open(self.dir / f"{kind}.jsonl", "a", encoding="utf-8") as f:
                f.write(line + "\n")
            if kind != "transcript":
                self.records[kind].append(json.loads(line))

    def add_tool_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        """Call ``fn(record)`` after each ``tools`` record :meth:`tool` writes (in the agent's thread)."""
        with self._lock:
            self._tool_listeners.append(fn)

    def remove_tool_listener(self, fn: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            if fn in self._tool_listeners:
                self._tool_listeners.remove(fn)

    def fail(self, e: LLMError) -> None:
        """Provider fail-fast: remember the first failure and stop the episode."""
        with self._lock:
            self.failure = self.failure or e
        self.stop_event.set()

    def transcript(self, who: Who, message: Message, call_id: str | None = None) -> None:
        self.write("transcript", {
            "agent_id": who.agent_id, "role": who.role, "dispatch_id": who.dispatch_id, "call_id": call_id,
            "t": time.time(), "msg_role": message.role, "content": message.content, "reasoning": message.reasoning,
            "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in message.tool_calls],
            "tool_results": [{"call_id": r.call_id, "content": r.content, "is_error": r.is_error}
                             for r in message.tool_results],
        })

    def llm(self, who: Who, client: Any, system: str, messages: list[Message], tools: list[ToolSpec],
            step: int, interrupt: Callable[[CallCancel], bool] | None = None,
            clock: Any = None) -> tuple[LLMResponse, str]:
        """One recorded, stop-aware LLM call -> (response, call_id). A provider or billing
        failure of any role stops the episode (fail-fast) and is re-raised. With ``interrupt``
        (interactive interrupts) the call is aborted once it says so: recorded with error and
        finish_reason ``interrupted``, its ``interrupt_cause`` and estimated tokens, then
        CallInterrupted is re-raised carrying ``call_id`` and ``cancel`` (the partial reply).
        With ``clock`` (the clock in the reasoning, cot_clock.py) the record adds the clock's fields,
        and a stop closes the call's stream (a cancel) rather than leave its segments running."""
        call_id = self.new_id("call")
        base = {"call_id": call_id, **who.fields(), "step": step, "model": client.cfg.model}
        cancel = CallCancel() if interrupt is not None or clock is not None else None
        t0 = time.time()
        try:
            r = complete_stoppable(client, system, list(messages), tools, self.stop_event, interrupt, cancel, clock)
        except CallInterrupted as e:
            self.write("calls", {**base, **self._interrupted(who, cancel, system, messages, tools), "t_start": t0,
                                 "t_end": time.time()})
            e.call_id, e.cancel = call_id, cancel
            raise
        except BaseException as e:
            self.write("calls", {
                **base, "t_start": t0, "t_first_chunk": None, "t_end": time.time(), "prompt_tokens": 0,
                "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": None, "finish_reason": None,
                "n_tool_calls": 0, "n_attempts": getattr(e, "n_attempts", 0), "backoff_sec": getattr(e, "backoff_sec", 0.0),
                "stream_repairs": 0, "one_call_retry": False, "error": "cancelled" if isinstance(e, AgentStopped) else f"{type(e).__name__}: {e}"[:2000],
                "n_chunks": None, "tokens_estimated": False,
            })
            if isinstance(e, (ProviderError, BillingError)):
                self.fail(e)
            raise
        self.write("calls", {
            **base, "t_start": r.t_start, "t_first_chunk": r.t_first_chunk, "t_reasoning_end": r.t_reasoning_end,
            "t_end": r.t_end,
            "prompt_tokens": r.prompt_tokens, "cached_tokens": r.cached_tokens, "completion_tokens": r.completion_tokens,
            "reasoning_tokens": r.reasoning_tokens, "finish_reason": r.finish_reason, "n_tool_calls": len(r.tool_calls),
            "n_attempts": r.n_attempts, "backoff_sec": r.backoff_sec, "stream_repairs": r.stream_repairs,
            "one_call_retry": r.one_call_retry, "error": None, "n_chunks": r.n_chunks,
            "tokens_estimated": r.tokens_estimated,
            **({"n_segments": r.n_segments, "n_stamps": r.n_stamps, "segment_prompt_tokens": r.segment_prompt_tokens,
                "stamp_pause_sec": r.stamp_pause_sec, "n_dropped_tokens": r.n_dropped_tokens,
                "reasoning_after_cuts": r.reasoning_after_cuts, "n_model_stamps": r.n_model_stamps,
                "stamp_times": r.stamp_times,
                **({"n_event_lines": r.n_event_lines, "cot_events": r.cot_events,
                    "n_model_event_lines": r.n_model_event_lines} if r.cot_events is not None else {})}
               if r.n_segments else {}),
        })
        if r.prompt_tokens and cancel is not None:
            with self._lock:
                self._last_prompt[who.agent_id] = (prompt_chars(system, messages, tools), r.prompt_tokens)
                if r.completion_tokens and r.n_chunks:
                    tok, chunks = self._chunk_tokens.get(who.agent_id, (0, 0))
                    self._chunk_tokens[who.agent_id] = (tok + r.completion_tokens, chunks + r.n_chunks)
        return r, call_id

    def _interrupted(self, who: Who, cancel: CallCancel, system: str, messages: list[Message],
                     tools: list[ToolSpec]) -> dict[str, Any]:
        """An aborted call's record fields. The provider reports usage only at a stream's end, so
        unless it came, the tokens are estimates (``tokens_estimated``): the prompt from its
        characters at the ratio of the agent's last call that reported usage (else
        ``CHARS_PER_TOKEN``), cached up to that call's prompt (the prefix the provider has seen),
        and the streamed chunks (reasoning: the reasoning chunks) at the tokens per chunk of the
        agent's completed calls (else ``TOKENS_PER_CHUNK``)."""
        part = cancel.partial()
        usage = part["usage"]
        chars = prompt_chars(system, messages, tools)
        with self._lock:
            last = self._last_prompt.get(who.agent_id)
            tok, chunks = self._chunk_tokens.get(who.agent_id, (0, 0))
        per_chunk = tok / chunks if chunks else TOKENS_PER_CHUNK
        # the prompt and the output each from usage where it has them (a clocked call's reply counts its tokens as
        # they stream; on Prime its prompt comes only with a finished segment), else estimated
        if usage.get("prompt_tokens"):
            prompt, cached = usage["prompt_tokens"], (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        else:
            prompt = round(chars * last[1] / last[0]) if last else round(chars / CHARS_PER_TOKEN)
            cached = min(last[1], prompt) if last else 0
        if usage.get("completion_tokens"):
            completion = usage["completion_tokens"]
            reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        else:
            completion = round(part["chunks"] * per_chunk)
            reasoning = ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") if usage.get("prompt_tokens")
                         else round(part["reasoning_chunks"] * per_chunk))
        estimated = not (usage.get("prompt_tokens") and usage.get("completion_tokens"))
        return {
            "t_first_chunk": cancel.t_first, "prompt_tokens": prompt, "cached_tokens": cached,
            "completion_tokens": completion, "reasoning_tokens": reasoning, "finish_reason": "interrupted",
            "interrupt_cause": cancel.cause,
            "n_tool_calls": 0, "n_attempts": cancel.n_attempts, "backoff_sec": cancel.backoff_sec,
            "stream_repairs": 0, "one_call_retry": False, "error": "interrupted", "n_chunks": part["chunks"],
            "tokens_estimated": estimated, "partial_text_chars": part["text_chars"],
            "partial_reasoning_chars": part["reasoning_chars"], "prompt_chars": chars,
            **(fields() if callable(fields := getattr(cancel.acc, "record_fields", None)) else {}),
        }

    def tool(self, who: Who, step: int, call_id: str, tc: ToolCall, run: Callable[[], ToolOutput]) -> ToolOutput:
        """One recorded tool call; an exception (e.g. AgentStopped) is recorded, then re-raised.
        The tool listeners see the record either way."""
        t0 = time.time()
        try:
            out = run()
        except BaseException as e:
            out = ToolOutput(f"[{type(e).__name__}: {e}]", is_error=True)
            raise
        finally:
            record = {
                **who.fields(), "step": step, "call_id": call_id, "name": tc.name, "t_start": t0, "t_end": time.time(),
                "exit_code": out.exit_code, "timed_out": out.timed_out, "is_error": out.is_error,
                "output_chars": out.output_chars or len(out.text), "tool_call_id": tc.id,
                "arguments": clip_arguments(tc.arguments),
            }
            self.write("tools", record)
            with self._lock:
                listeners = list(self._tool_listeners)
            for fn in listeners:
                try:
                    fn(record)
                except Exception:  # a listener never changes the tool call
                    pass
        return out

    def finalize(self, exit_reason: str, error: str | None = None) -> dict[str, Any]:
        """Write the final ``episode.json`` (the first call wins) and close the episode."""
        with self._lock:
            if self.finalized:
                return self.episode
            self.finalized = True
            calls = self.records["calls"]
            tokens = {role: {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0} for role in ROLES}
            for c in calls:
                t = tokens[c["role"]]
                t["prompt"] += c["prompt_tokens"]
                t["cached"] += c["cached_tokens"]
                t["completion"] += c["completion_tokens"]
                t["reasoning"] += c["reasoning_tokens"] or 0
            t_end = time.time()
            self.episode.update(
                t_end=t_end,
                wall_clock_sec=t_end - self.episode["t_start"],
                exit_reason=exit_reason,
                error=error,
                orchestrator_steps=len(self.records["steps"]),
                spawn_calls=len(self.records["spawns"]),
                dispatches=len(self.records["dispatches"]),
                arbitrations=len(self.records["arbitrations"]),
                tokens_by_role=tokens,
                n_calls=len(calls),
                n_provider_errors=sum(1 for c in calls if (c["error"] or "").startswith("ProviderError")),
                n_interrupts=sum(1 for c in calls if c["error"] == "interrupted"),
                n_stream_repairs=sum(c["stream_repairs"] for c in calls),
                cancel_kill=None,
                reward=None,
                resolved=None,
            )
            if self.episode["config"].get("interactive") is not None:
                hints = [r for r in self.records["inbox"] if r["kind"] == "hint"]
                self.episode.update(n_hints=len(hints),
                                    n_hints_delivered=sum(1 for h in hints if h["t_delivered"] is not None),
                                    n_questions=sum(1 for r in self.records["inbox"] if r["kind"] == "question"),
                                    n_replies=len(self.records["replies"]),
                                    n_timers=len(self.records["timers"]),
                                    n_timers_fired=sum(1 for t in self.records["timers"] if t["t_fire"] <= t["t_end"]),
                                    n_timers_delivered=sum(1 for t in self.records["timers"]
                                                           if t["outcome"] == "delivered"),
                                    n_timer_interrupts=sum(1 for c in calls if c.get("interrupt_cause") == "timer"),
                                    n_cot_stamps=sum(c.get("n_stamps") or 0 for c in calls),
                                    n_cot_event_lines=sum(c.get("n_event_lines") or 0 for c in calls))
            self._write_episode()
            return self.episode

    def update(self, **fields: Any) -> None:
        """Change ``episode.json`` after finalize (harbor's cancel kill, a local verdict)."""
        with self._lock:
            self.episode.update(fields)
            self._write_episode()

    def _write_episode(self) -> None:
        tmp = self.dir / "episode.json.tmp"
        tmp.write_text(json.dumps(self.episode, indent=2, default=str))
        tmp.replace(self.dir / "episode.json")
