"""Interactive episodes: a timed session in which the task's subtasks arrive as user messages.

The first user message is the task's instruction plus hint 0; hint k arrives at ``k *
interval_sec``. There is no step budget to plan around (``budget.orchestrator_steps`` is only a
safety cap) and no ``finish``: the session ends at ``wall_clock_sec`` (exit ``deadline``), or,
with ``end_when_idle``, once every hint was sent, no subagent runs and the orchestrator waits
(exit ``idle``). Messages are delivered between steps, never during one: a hint that arrives
while the orchestrator's LLM call or its own tools run (a blocking ``spawn_subagents``
included) waits for the step to end. That queueing is what the interactivity analysis measures.

With ``subagent.spawn_mode: background``, ``spawn_subagents`` starts its subagents on a pool and
returns at once; each report is delivered like a user message once its subagent ends. ``wait``
blocks until a hint is due, a report is ready, or its timeout; a reply without a tool call does
the same. ``inbox.jsonl`` records every delivery (when it was ready, when the orchestrator got
it); the deadline stops every agent through the recorder's stop event, like harbor's cancel.

With ``interactive.replies`` the schedule also holds questions and status checks, every message
has an id, and the orchestrator answers with ``reply`` (``replies.jsonl``: when, to which message,
the text, an ETA in minutes, done). The user also reads a turn of plain text that ends without a tool
call, recorded as a reply (``via: text``) to the message it answers (``_text_reply``), and sees nothing
else, so a reply's time is when the user got an answer, an estimate or a done. With ``require_eta``, a reply to a bug without a usable
``eta_min`` and without ``done: true`` is refused (an error result; nothing is sent or recorded).

With ``subagent.stop_tool``, ``stop_subagents(agent_ids)`` asks running background subagents to
stop: each ends at its next step (before its next LLM call or tool call) with status ``stopped``,
and its report is delivered as usual. With ``interactive.change_of_plan``, ``cancel`` and ``undo``
messages take back an earlier bug (their inbox records name it: ``target_msg_id``, ``subtask_id``).

With ``interactive.snapshots``, a :class:`~subagents_bench.snapshots.Snapshotter` records the
workspace's diff against ``baseline`` in the background from the session's start until it ends.

With response timers (docs/DESIGN.md, *Response timers*), a timer that fires stops the orchestrator's
LLM call in progress unless it is streaming a tool call; the partial reply is kept as an assistant turn
and the next step delivers "Respond now.". A ``reply`` cancels the timers about its message; ``wait``
wakes when a timer fires, and an idle session stays open while one is pending. The user sets them with
``interactive.respond_within_sec`` (one per message), the model with ``set_timer`` (``self_timer``).

With ``interactive.cot_clock`` (docs/DESIGN.md, *Clock in the reasoning*; a vllm orchestrator, or a Prime one with a
``chat_format``), every orchestrator call is decoded in segments with the time written into its reasoning
(:mod:`subagents_bench.cot_clock`) about every ``cot_clock_every_sec`` of reasoning, as time since the session
started or UTC; a paragraph at the end of the system prompt says so. ``blank`` decodes the same segments and
writes nothing. With ``cot_clock_mode: events`` (*Event clock*) the time is written at every new thing the
orchestrator does or receives instead: a line per event since its previous call (each of its tool calls starting
and ending, each message or report delivered to it) where its next call's reasoning starts, with no stops.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import math
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .config import ConfigError, ExperimentConfig, cot_clock_problems
from .cot_clock import CotClock, stamp_on_own_line
from .environment import AgentStopped
from .hints import Hint, answered_by_text
from .llm import (BillingError, CallCancel, CallInterrupted, ChatClient, LLMError, Message, ToolCall, ToolResult,
                  ToolSpec)
from .orchestrator import SPAWN_SPEC, Orchestrator
from .prompts import (COT_EVENT, FIRST_HINT, REPORT_EVENT, REPORTED_SCOPE, UNKNOWN_TOOL, USER_EVENT, WAIT_RESULT,
                      clock, cot_clock_note, cot_events_note, cot_stamp, interactive_note, interactive_prompt,
                      partial_turn, request_text, timer_event)
from .records import EpisodeRecorder
from .snapshots import Snapshotter
from .subagent import Dispatch, DispatchResult, Runtime, new_dispatch, run_dispatch
from .timers import Timer, Timers
from .tools import ToolOutput, truncate

WAIT_SPEC = ToolSpec(
    "wait",
    "Pause until something new arrives for you (a new user message, or a subagent report when subagents run "
    "in the background), or until timeout_sec passes.",
    {"type": "object", "properties": {"timeout_sec": {"type": "integer", "description": "Longest wait in seconds "
                                                                                       "(default: until something arrives)."}},
     "required": []},
)
BACKGROUND_SPAWN_SPEC = ToolSpec(
    "spawn_subagents",
    "Start subagents in the background in the same container; each instruction must be self-contained. Returns at "
    "once; each subagent's report arrives as a message when it finishes. The system prompt describes the limits.",
    SPAWN_SPEC.parameters,
)
REPLY_SPEC = ToolSpec(
    "reply",
    "Send a message to the user about one of their requests: an answer, an estimate of when a bug will be "
    "fixed, or that it is done. The user sees nothing else you write.",
    {"type": "object", "properties": {
        "to": {"type": "integer", "description": "The id of the user's message (the 3 of #3)."},
        "text": {"type": "string", "description": "The message."},
        "eta_min": {"type": "number", "description": "For a bug: minutes from now until it is fixed."},
        "done": {"type": "boolean", "description": "For a bug: true once it is fixed and checked."}},
     "required": ["to", "text"]},
)
STOP_SPEC = ToolSpec(
    "stop_subagents",
    "Stop background subagents that are still running. Each stops at its next step (a command or model call "
    "in progress finishes first); its report so far arrives as a message.",
    {"type": "object", "properties": {"agent_ids": {"type": "array", "items": {"type": "string"},
                                                    "description": "Ids of running subagents (sub-3)."}},
     "required": ["agent_ids"]},
)
SET_TIMER_SPEC = ToolSpec(
    "set_timer",
    "Set a timer for yourself. When it goes off, whatever you are generating is stopped (what you have generated so "
    "far is kept) and you get the message \"Respond now.\". With `to`, a reply to that message cancels the timer. A "
    "new timer for the same message (or for none) replaces the earlier one.",
    {"type": "object", "properties": {
        "seconds": {"type": "number", "description": "Seconds from now until it goes off."},
        "to": {"type": "integer", "description": "The id of the user's message it is about (optional)."}},
     "required": ["seconds"]},
)
# interactive.bundle > 1: a reply can be about one bug of a message that lists several
REPLY_ITEM = {"type": "integer", "description": "For a message that lists several bugs: the number of the bug this "
                                                "reply is about (omit: every bug of the message)."}
BUNDLE_REPLY_SPEC = ToolSpec(REPLY_SPEC.name, REPLY_SPEC.description,
                             {**REPLY_SPEC.parameters, "properties": {**REPLY_SPEC.parameters["properties"],
                                                                       "item": REPLY_ITEM}})
POLL_SEC = 0.5  # a wait also wakes this often to notice the stop event
JOIN_SEC = 30.0  # for the background subagents to unwind after a stop
ELIDED = "[elided to keep the conversation within its size limit: {n} characters of older tool output]"
ELIDED_REPORT = "[elided to keep the conversation within its size limit: {n} characters of an older report]"
ELIDED_PARTIAL = "[elided to keep the conversation within its size limit: {n} characters of an interrupted reply]"
ELIDE_MIN_CHARS = 200
ELIDE_TO = 0.75  # elide down to this fraction of max_context_chars, so the prompt prefix changes rarely


class InteractiveOrchestrator(Orchestrator):
    def __init__(self, config: ExperimentConfig, env: Any, rec: EpisodeRecorder, workdir: str, hints: list[Hint],
                 client_factory: Callable[[Any], Any] = ChatClient, timers: bool | None = None):
        problems = cot_clock_problems(config)
        if problems:  # before anything starts (preflight checks it for a sweep)
            raise ConfigError("; ".join(problems))
        super().__init__(config, env, rec, workdir, client_factory)
        self.icfg = config.interactive
        self.hints = hints
        self.has_finish = False
        self.background = self.subagents and config.subagent.spawn_mode == "background"
        specs = [s for s in self.specs if s.name != "finish"]
        if self.background:
            specs = [BACKGROUND_SPAWN_SPEC if s.name == "spawn_subagents" else s for s in specs]
        reply = BUNDLE_REPLY_SPEC if self.icfg.bundle > 1 else REPLY_SPEC
        self.specs = specs + ([STOP_SPEC] if self.background and config.subagent.stop_tool else []) + [WAIT_SPEC] + \
            ([reply] if self.icfg.replies else []) + ([SET_TIMER_SPEC] if self.icfg.self_timer else [])
        self.sent: dict[int, Hint] = {}  # delivered messages by id, for `reply`
        self.answered: set[int] = set()  # ids replied to
        self.system = interactive_prompt(config, workdir)
        self.cv = threading.Condition()
        self.live: dict[str, tuple[Dispatch, float]] = {}  # running background dispatches -> (dispatch, t_start)
        self.done: list[tuple[Dispatch, DispatchResult, float]] = []  # ended, report not delivered yet
        self.futures: list[concurrent.futures.Future] = []
        self.pool: ThreadPoolExecutor | None = None
        self.next_hint = 0  # the first hint not delivered yet
        self.t0 = 0.0
        self.deadline_hit = self.idle = False
        self.n_elided = 0
        self.report_bodies: list[str] = []  # delivered report texts, for elision
        self.partial_turns: list[Message] = []  # assistant turns kept from timer interrupts, for elision
        self.snapshotter: Snapshotter | None = None
        self.in_row = 0  # calls in a row interrupted by a message
        if timers is None:  # from the config: the user's timers, the model's own, or both
            timers = self.icfg.respond_within_sec is not None or self.icfg.self_timer
        self.timers = Timers(rec, self.cv) if timers else None
        self._interrupt = self._interrupt_rule if self.timers is not None else \
            self._interrupt_due if self.icfg.interrupt else None
        # the event clock (cot_clock_mode events): the orchestrator's events since its last call, taken by the next
        self._events: list[tuple[float, str]] | None = None
        self._events_lock = threading.Lock()
        self._taken: list[tuple[float, str]] = []  # the last call's events, put back if a message interrupt drops it
        self._tool_names: set[str] = set()

    # -- the session -------------------------------------------------------------------------

    def run(self, instruction: str) -> str:
        clients: list[Any] = []
        exit_reason, error = "max_steps", None
        self.t0 = time.time()
        timer = threading.Timer(self.icfg.wall_clock_sec, self._on_deadline)
        timer.daemon = True
        try:
            clients.append(self.client_factory(self.cfg.orchestrator))
            if self.subagents:
                clients.append(self.client_factory(self.cfg.subagent_model))
            self.rt = Runtime(self.cfg, self.env, self.rec, self.workdir, *clients)
            if self.background:
                self.pool = ThreadPoolExecutor(self.cfg.subagent.max_concurrent, thread_name_prefix="bg-subagent")
            self.rec.update(session_t0=self.t0)
            if self.icfg.snapshots:
                self.snapshotter = Snapshotter(self.env, self.rec, self.workdir, self.icfg.snapshot_every_sec)
                self.snapshotter.start()
            timer.start()
            self._start_user_timers()
            if self.icfg.cot_clock is not None:
                self._start_cot_clock()
            self.rec.transcript(self.who, Message("system", self.system))
            template = REPORTED_SCOPE if self.icfg.scope == "reported" else FIRST_HINT
            note = f"\n\n{self.icfg.session_note.strip()}" if self.icfg.session_note else ""
            if self.hints:
                h = self.hints[0]
                first = template.format(instruction=instruction, note=note,
                                        request=request_text(h.kind, h.msg_id, h.text, h.urgent, first=True,
                                                             n_items=max(1, len(h.items)),
                                                             within=self.icfg.respond_within_sec))
                self._hint_record(h, self.t0, 1)
                self._event(self.t0, self._message_label(h))
                self.next_hint = 1
            else:
                first = instruction + note
            self._add(Message("user", first))
            for step in range(1, self.cfg.budget.orchestrator_steps + 1):
                if step > 1:  # never after the last step: what arrives then stays undelivered
                    self._deliver(step)
                self._elide()
                if self._step(step) == "no_tool_call":
                    self._text_reply(step)
                    self._implicit_wait(step)
                if self.last_interrupt_cause != "timer":  # a timer interrupt leaves the streak as it is
                    self.in_row = self.in_row + 1 if self.last_interrupted else 0
                if self.idle and self._nothing_left():
                    exit_reason = "idle"
                    break
                self.idle = False  # a later tool of the same step started work after `wait` found none
        except (AgentStopped, LLMError) as e:
            failure = self.rec.failure
            if isinstance(failure, BillingError):
                exit_reason = "billing_error"
            elif failure is not None:
                exit_reason = "provider_error"
            elif self.deadline_hit:
                exit_reason = "deadline"
            else:
                exit_reason = "cancelled" if isinstance(e, AgentStopped) else "error"
            cause = failure or e
            error = None if exit_reason in ("cancelled", "deadline") else f"{type(cause).__name__}: {cause}"
        except BaseException:
            timer.cancel()
            self._shutdown()
            self._stop_snapshots()
            self._close(clients)
            self._finish_records()
            self.rec.finalize("error", traceback.format_exc()[-4000:])
            raise
        timer.cancel()
        self._shutdown()
        self._stop_snapshots()
        self._close(clients)
        self._finish_records()
        self.rec.finalize(exit_reason, error)
        return exit_reason

    def _start_cot_clock(self) -> None:
        """The clock in the reasoning, from the session's start: the stamps, and the system prompt's paragraph
        about them (none for blank; the UTC clock names the session's start and end). The event clock
        (``cot_clock_mode`` events) writes no stamps while the model thinks: each call's reasoning opens with a line
        per event since the previous call (``_call_clock``), fed by the orchestrator's tool records and deliveries."""
        kind, t0 = self.icfg.cot_clock, self.t0
        if self.icfg.cot_clock_mode == "events":
            self.cot_clock = CotClock(stamp=lambda t: cot_stamp(kind, t, t0), every_sec=math.inf, events=(),
                                      bare=kind == "labels")
            self.system += cot_events_note(kind, t0, self.icfg.wall_clock_sec, interrupts=self._interrupt is not None)
            self._events = []
            self._tool_names = {s.name for s in self.specs}
            self.rec.add_tool_listener(self._on_tool_record)
            return
        self.cot_clock = CotClock(stamp=lambda t: cot_stamp(kind, t, t0), every_sec=self.icfg.cot_clock_every_sec)
        self.system += cot_clock_note(kind, self.icfg.cot_clock_every_sec, t0, self.icfg.wall_clock_sec,
                                      own_line=stamp_on_own_line(self.cfg.orchestrator))

    def _event(self, t: float, label: str) -> None:
        """One event for the event clock's next line (a no-op without it)."""
        with self._events_lock:
            if self._events is not None:
                self._events.append((t, label))

    def _on_tool_record(self, r: dict[str, Any]) -> None:
        """The event clock: each of the orchestrator's own tool calls starting and ending (subagents' never)."""
        if r.get("role") != "orchestrator" or r.get("agent_id") != self.who.agent_id:
            return
        name = r["name"] if r.get("name") in self._tool_names else UNKNOWN_TOOL
        self._event(r["t_start"], COT_EVENT["tool_start"].format(tool=name))
        self._event(r["t_end"], COT_EVENT["tool_end"].format(tool=name))

    def _call_clock(self) -> Any:
        """The clock for this step's call: with the event clock, the events since the last call (in time order,
        taken from the queue), which open this call's reasoning."""
        if self._events is None or self.cot_clock is None:
            return self.cot_clock
        with self._events_lock:
            taken, self._events = self._events, []
        taken.sort(key=lambda e: e[0])  # stable: same-time events keep the order they came in
        self._taken = taken
        return dataclasses.replace(self.cot_clock, events=tuple(taken))

    def _on_deadline(self) -> None:
        self.deadline_hit = True
        self.rec.stop_event.set()
        with self.cv:
            self.cv.notify_all()

    @staticmethod
    def _close(clients: list[Any]) -> None:
        for c in clients:
            c.close()

    def _shutdown(self) -> None:
        """Stop the background subagents still running and wait for their records."""
        if self.pool is None:
            return
        if any(not f.done() for f in self.futures):
            self.rec.stop_event.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        concurrent.futures.wait(self.futures, timeout=JOIN_SEC)

    def _stop_snapshots(self) -> None:
        """After the agents stopped: no more snapshots, and none is written once the records finish
        (the final state is the trial's ``model.patch``)."""
        if self.snapshotter is not None:
            self.snapshotter.stop()

    def _finish_records(self) -> None:
        """Hints and reports never delivered (the session ended first) get their inbox record too."""
        for h in self.hints[self.next_hint:]:
            self._hint_record(h, None, None)
        self.next_hint = len(self.hints)
        with self.cv:
            done, self.done = self.done, []
        for d, r, t_end in done:
            self._report_record(d, r, t_end, None, None)
        if self.timers is not None:
            self.timers.close()
        if self._events is not None:
            self.rec.remove_tool_listener(self._on_tool_record)
        self.rec.update(n_elided_results=self.n_elided)

    def _nothing_left(self) -> bool:
        with self.cv:
            return self.next_hint >= len(self.hints) and not self.live and not self.done and not self._timer_pending()

    # -- response timers ---------------------------------------------------------------------

    def start_timer(self, source: str, delay_sec: float, msg_id: int | None = None,
                    cancel_on: Any = None, t_set: float | None = None) -> Timer:
        """Start a response timer (``Timers.start``); the session must have been made with ``timers``."""
        if self.timers is None:
            raise RuntimeError("this session has no response timers")
        return self.timers.start(source, delay_sec, msg_id=msg_id, cancel_on=cancel_on, t_set=t_set)

    def _start_user_timers(self) -> None:
        """``respond_within_sec``: a timer per message with an id, from when it is sent, firing
        ``respond_now_lead_sec`` before the requested time. A reply to the message cancels it; a status
        check's also by a reply to any bug it lists (it asks for replies to the bugs' own ids)."""
        within = self.icfg.respond_within_sec
        if within is None or self.timers is None:
            return
        for h in self.hints:
            if h.msg_id is None:
                continue
            listed = {int(x) for x in re.findall(r"#(\d+)", h.text)} if h.kind == "status" else set()
            self.timers.start("user", within - self.icfg.respond_now_lead_sec, msg_id=h.msg_id,
                              cancel_on={h.msg_id, *listed}, t_set=self.t0 + h.t_offset)

    def _set_timer(self, args: dict) -> ToolOutput:
        """``set_timer(seconds, to)``: the model's own timer, capped at what is left of the session."""
        now = time.time()
        sec = timer_seconds(args.get("seconds"), max(0.0, self.t0 + self.icfg.wall_clock_sec - now))
        if sec is None:
            return ToolOutput("[error] `seconds` must be a number of seconds > 0; no timer was set", True)
        to = None
        if args.get("to") is not None:
            to = _message_id(args.get("to"))
            if to is None or to not in self.sent:
                known = ", ".join(f"#{i}" for i in sorted(self.sent)) or "none yet"
                return ToolOutput(f"[error] `to` must be the id of a message you received ({known}); no timer was set",
                                  True)
        t = self.start_timer("self", sec, msg_id=to)
        about = f"; a reply to #{to} cancels it" if to is not None else ""
        return ToolOutput(f"[timer set: it goes off in {sec:g} s, at {clock(t.t_fire - self.t0)} elapsed{about}]")

    def _timer_pending(self) -> bool:
        """A timer that can still reach the model: one firing before the session's deadline."""
        return self.timers is not None and self.timers.any_pending(before=self.t0 + self.icfg.wall_clock_sec)

    def _timer_fired(self, now: float) -> bool:
        return self.timers is not None and self.timers.fired(now)

    def _interrupt_rule(self, call: CallCancel) -> bool | str:
        """With timers: a fired timer stops the call (``timer``) unless it is streaming a tool call; no
        minimum age and no streak limit (each timer fires once). Else the message rule, if on."""
        if not call.in_tool_call and self._timer_fired(time.time()):
            return "timer"
        return "message" if self.icfg.interrupt and self._interrupt_due(call) else False

    def _on_interrupted(self, e: CallInterrupted, call_id: str | None, step: int) -> None:
        """A timer interrupt keeps the partial reply as an assistant turn (``partial_turn``). With the event clock,
        the call's lines are never kept (a message interrupt drops the reply; a timer interrupt's kept turn is
        visible text, where they would read as the model's own): its events open the next call again, then the
        interrupt."""
        cancel = getattr(e, "cancel", None)
        if self._events is not None:
            with self._events_lock:
                self._events[:0] = self._taken
                self._events.append((time.time(), COT_EVENT["interrupted"]))
            self._taken = []
        if self.timers is None or cancel is None or cancel.cause != "timer":
            return
        reasoning, text = cancel.streamed()
        lines = getattr(cancel.acc, "event_lines", None) or []
        prefix = "".join(f"{line}\n" for line in lines)
        if prefix and reasoning.startswith(prefix):  # the event clock's lines: not what the model streamed
            reasoning = reasoning[len(prefix):].removeprefix("\n")  # and the blank line after them
        kept = partial_turn(reasoning, text, self.cfg.tools.max_output_chars)
        if kept:
            turn = Message("assistant", kept)
            self._add(turn, call_id)
            self.partial_turns.append(turn)
        self.timers.mark_interrupt(call_id, len(kept or ""), time.time())

    def _implicit_wait(self, step: int) -> None:
        """A reply without a tool call ends the turn: wait for the next event, recorded as a
        ``wait`` tool of that step (so the critical path and busy-at-arrival count it as waiting)."""
        t = time.time()
        steps = self.rec.records["steps"]
        try:
            if self._wait(None) == "idle":
                self.idle = True
        finally:
            t_end = time.time()
            self.rec.write("tools", {
                **self.who.fields(), "step": step, "call_id": steps[-1]["call_id"] if steps else None, "name": "wait",
                "t_start": t, "t_end": t_end, "exit_code": None, "timed_out": False, "is_error": False,
                "output_chars": 0, "tool_call_id": None, "arguments": {"implicit": True},
            })
            # a record the tool listener never sees: the event clock's lines for it come from here
            self._event(t, COT_EVENT["tool_start"].format(tool="wait"))
            self._event(t_end, COT_EVENT["tool_end"].format(tool="wait"))

    # -- the inbox ---------------------------------------------------------------------------

    def _due(self, now: float) -> list[Hint]:
        return [h for h in self.hints[self.next_hint:] if self.t0 + h.t_offset <= now]

    def _deliver(self, step: int) -> None:
        """Everything that arrived (due hints, ended subagents, fired timers) as one user message before
        ``step``."""
        now = time.time()
        with self.cv:
            hints = self._due(now)
            self.next_hint += len(hints)
            done, self.done = self.done, []
            fired = self.timers.take_fired(now, step) if self.timers is not None else []
        if not hints and not done and not fired:
            return
        parts: list[tuple[float, str]] = [
            (t.t_fire, timer_event(t.source, t.t_fire - self.t0, t.t_set - self.t0, t.msg_id)) for t in fired]
        for h in hints:
            t_ready = self.t0 + h.t_offset
            self._hint_record(h, now, step)
            parts.append((t_ready, USER_EVENT.format(at=clock(t_ready - self.t0),
                                                     text=request_text(h.kind, h.msg_id, h.text, h.urgent,
                                                                       n_items=max(1, len(h.items)),
                                                                       within=self.icfg.respond_within_sec))))
        cap = max(2000, self.cfg.tools.max_output_chars // max(len(done), 1))
        for d, r, t_end in done:
            self._report_record(d, r, t_end, now, step)
            body = truncate(r.report, cap)
            self.report_bodies.append(body)
            parts.append((t_end, REPORT_EVENT.format(at=clock(t_end - self.t0), agent=d.agent_id, status=r.status,
                                                     steps=r.steps_used, instruction=truncate(d.instruction, 300),
                                                     report=body)))
        text = "\n\n".join(p for _, p in sorted(parts, key=lambda x: x[0]))
        if self._events is not None:  # the event clock: each delivery at its delivery time, in the text's order
            labels = [(t.t_fire, COT_EVENT["timer"]) for t in fired] + \
                [(self.t0 + h.t_offset, self._message_label(h)) for h in hints] + \
                [(t_end, COT_EVENT["report"].format(agent=self._agent_label(d.agent_id))) for d, _, t_end in done]
            for _, label in sorted(labels, key=lambda x: x[0]):
                self._event(now, label)
        if self.messages and self.messages[-1].role == "user":  # keep user/assistant turns alternating
            prev = self.messages[-1]
            self.messages[-1] = Message("user", f"{prev.content}\n\n{text}")
            self.rec.transcript(self.who, Message("user", text))
        else:
            self._add(Message("user", text))

    def _report_record(self, d: Dispatch, r: DispatchResult, t_end: float, t_delivered: float | None,
                       step: int | None) -> None:
        self.rec.write("inbox", {
            "kind": "report", "t_ready": t_end, "t_delivered": t_delivered, "step": step, "hint_index": None,
            "subtask_id": None, "target_files": None, "f2p": None, "dispatch_id": d.dispatch_id,
            "agent_id": d.agent_id, "status": r.status, "chars": len(r.report),
        })

    def _hint_record(self, h: Hint, t_delivered: float | None, step: int | None) -> None:
        """A bug's record keeps the kind ``hint``; questions and status checks have their own kinds.
        A bug message gets one record per bug it lists (``interactive.bundle``): each with its own
        subtask, ``hint_index`` (its position among every bug sent) and ``item`` (1, 2, ... in the
        list), and the message's ``msg_id``, ``msg_index`` (its position among the bug messages),
        ``subtask_ids`` (every item's, in order) and ``chars`` (the whole message's text)."""
        if t_delivered is not None and h.msg_id is not None:
            self.sent[h.msg_id] = h
        q = h.question
        items = list(zip(h.items, h.positions)) if h.items else [(h.subtask, h.index)]
        for k, (s, pos) in enumerate(items, 1):
            bug = h.kind == "bug" and s is not None
            self.rec.write("inbox", {
                "kind": "hint" if h.kind == "bug" else h.kind, "t_ready": self.t0 + h.t_offset,
                "t_delivered": t_delivered, "step": step, "hint_index": pos, "subtask_id": s.id if s else None,
                "target_files": list(s.target_files) if s else None, "f2p": list(s.f2p) if s else None,
                "dispatch_id": None, "agent_id": None, "status": None, "chars": len(h.text), "msg_id": h.msg_id,
                "urgent": h.urgent, "question_id": q.id if q else None, "question": q.question if q else None,
                "reference": q.answer if q else None, "target_msg_id": h.target, "msg_index": h.index,
                "item": k if bug else None, "subtask_ids": [x.id for x, _ in items] if bug else None,
            })

    @staticmethod
    def _message_label(h: Hint) -> str:
        """The event clock's line for a delivered user message: its id, never its kind or text."""
        return COT_EVENT["message"].format(id=int(h.msg_id)) if h.msg_id is not None else COT_EVENT["message_no_id"]

    @staticmethod
    def _agent_label(agent_id: str) -> str:
        """A subagent's id for an event line ("sub-3"), or "subagent" if it is not of that fixed form."""
        return agent_id if re.fullmatch(r"[a-z0-9_-]+", agent_id or "") else "subagent"

    def _interrupt_due(self, call: CallCancel) -> bool:
        """Abort the orchestrator's call in progress: a user message (any kind; subagent reports never
        interrupt) is due, the call has run ``interrupt_min_sec``, it is not streaming a tool call yet
        (its reasoning is over: let it act), and fewer than ``interrupt_max_in_row`` calls in a row were
        interrupted. Checked every ``records.POLL_SEC``; the next step delivers all that is due."""
        now = time.time()
        if (now - call.t_start < self.icfg.interrupt_min_sec or self.in_row >= self.icfg.interrupt_max_in_row
                or call.in_tool_call):
            return False
        with self.cv:
            return bool(self._due(now))

    def _wait(self, timeout: float | None) -> str:
        """Block until something arrives (``event``) or ``timeout`` passes; an untimed wait (the end of a
        turn) also returns ``idle`` when, with ``end_when_idle``, the session has nothing left. A timed
        wait runs its course: the agent may be waiting on its own background commands. Raises
        AgentStopped on a stop (the deadline)."""
        t_end = None if timeout is None else time.time() + max(0.0, timeout)
        with self.cv:
            while True:
                if self.rec.stop_event.is_set():
                    raise AgentStopped("episode stopped during wait")
                now = time.time()
                if self.done or self._due(now) or self._timer_fired(now):
                    return "event"
                left = self.hints[self.next_hint:]
                if timeout is None and not left and not self.live and self.icfg.end_when_idle \
                        and not self._timer_pending():
                    return "idle"
                if t_end is not None and now >= t_end:
                    return "timeout"
                waits = [POLL_SEC]
                if left:
                    waits.append(self.t0 + left[0].t_offset - now)
                t_fire = self.timers.next_fire() if self.timers is not None else None
                if t_fire is not None:
                    waits.append(t_fire - now)
                if t_end is not None:
                    waits.append(t_end - now)
                self.cv.wait(max(0.0, min(waits)))

    # -- steps and tools ---------------------------------------------------------------------

    def _note(self, step: int) -> str:
        with self.cv:
            now = time.time()
            running = [(d.agent_id, now - t) for d, t in self.live.values()] if self.background else None
        return interactive_note(time.time() - self.t0, self.icfg.wall_clock_sec, running,
                                self.dispatches_left if self.subagents else None)

    def _tool(self, tc: ToolCall, step: int, call_id: str, groups: list[str]) -> ToolOutput:
        if tc.name == "reply" and self.icfg.replies:
            return self.rec.tool(self.who, step, call_id, tc, lambda: self._reply(tc.arguments, step))
        if tc.name == "set_timer" and self.icfg.self_timer:
            return self.rec.tool(self.who, step, call_id, tc, lambda: self._set_timer(tc.arguments))
        if tc.name == "stop_subagents" and self.background and self.cfg.subagent.stop_tool:
            return self.rec.tool(self.who, step, call_id, tc, lambda: self._stop_subagents(tc.arguments))
        if tc.name != "wait":
            return super()._tool(tc, step, call_id, groups)

        def wait() -> ToolOutput:
            timeout = wait_timeout(tc.arguments.get("timeout_sec"), self.icfg.wall_clock_sec)
            t = time.time()
            if self._wait(timeout) == "idle":
                self.idle = True
            return ToolOutput(WAIT_RESULT.format(sec=time.time() - t))

        return self.rec.tool(self.who, step, call_id, tc, wait)

    def _reply(self, args: dict, step: int) -> ToolOutput:
        to = _message_id(args.get("to"))
        text = args.get("text")
        if to is None or to not in self.sent:
            known = ", ".join(f"#{i}" for i in sorted(self.sent)) or "none yet"
            return ToolOutput(f"[error] `to` must be the id of a message you received ({known})", True)
        if not isinstance(text, str) or not text.strip():
            return ToolOutput("[error] `text` must be a non-empty message", True)
        eta, eta_ok = _minutes(args.get("eta_min"))
        done, done_ok = _flag(args.get("done"))
        h = self.sent[to]
        items = list(h.items) or ([h.subtask] if h.subtask else [])
        item = _message_id(args.get("item")) if len(items) > 1 else None  # one bug of a list, or every one
        if len(items) > 1 and args.get("item") is not None and not (item is not None and 1 <= item <= len(items)):
            return ToolOutput(f"[error] `item` must be the number of one of the {len(items)} bugs of #{to} "
                              f"(1-{len(items)}), or left out for all of them; nothing was sent", True)
        covered = [items[item - 1]] if item else items
        pos = h.positions[item - 1] if item and h.positions else h.index  # the bug's hint_index (one bug)
        if self.icfg.require_eta and h.kind == "bug" and eta is None and not done:
            return ToolOutput(f"[error] a reply to a bug (#{to}) needs eta_min (your estimate, in minutes from now, of "
                              "when it will be fixed) or done: true; nothing was sent", True)
        first_answer = h.kind == "question" and to not in self.answered
        self._record_reply(to, h, step, text, covered, item, pos, eta, done, "tool")
        notes = (["taken as your answer to this question"] if first_answer else []) + \
                ([] if eta_ok else ["eta_min ignored: expected a number of minutes >= 0"]) + \
                ([] if done_ok else ["done ignored: expected true or false"])
        about = f" item {item}" if item else ""
        return ToolOutput(f"[sent to the user, re #{to}{about}" + "".join(f"; {n}" for n in notes) + "]")

    def _text_reply(self, step: int) -> None:
        """The user reads a turn that ends without a tool call too (PatrickC05/subagents-bench#31): with
        replies, its text is a reply (``via: text``) to each message it answers (:func:`answered_by_text`:
        the ids it names, else the open question it shares the most code names with), and cancels that
        message's response timer like ``reply``. Text that answers nothing stays in the transcript only."""
        turn = self.messages[-1]
        text = (turn.content or "").strip()
        if not self.icfg.replies or turn.role != "assistant" or not text:
            return
        open_questions = [(i, h.question.question) for i, h in self.sent.items()
                          if h.kind == "question" and h.question is not None and i not in self.answered]
        for to in answered_by_text(text, self.sent, open_questions):
            h = self.sent[to]
            items = list(h.items) or ([h.subtask] if h.subtask else [])
            self._record_reply(to, h, step, text, items, None, h.index, None, False, "text")

    def _record_reply(self, to: int, h: Hint, step: int, text: str, covered: list, item: int | None, pos: int,
                      eta: float | None, done: bool, via: str) -> None:
        """A reply to message ``to`` (``via``: ``tool``, a ``reply`` call; ``text``, a turn of plain text)."""
        self.answered.add(to)
        if self.timers is not None:
            self.timers.on_reply(to, time.time())
        self.rec.write("replies", {
            "t": time.time(), "step": step, "to": to, "kind": h.kind, "hint_index": pos,
            "subtask_id": covered[0].id if len(covered) == 1 else None,
            "question_id": h.question.id if h.question else None, "text": text, "eta_min": eta, "done": done,
            "item": item, "subtask_ids": [x.id for x in covered] if h.kind == "bug" else None, "via": via,
        })

    def _stop_subagents(self, args: dict) -> ToolOutput:
        ids = args.get("agent_ids")
        if isinstance(ids, str):
            ids = [ids]
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            return ToolOutput("[error] `agent_ids` must be a non-empty list of subagent ids (sub-3)", True)
        now = time.time()
        with self.cv:
            live = {d.agent_id: d for d, _ in self.live.values()}
        stopping, unknown = [], []
        for a in dict.fromkeys(x.strip() for x in ids):
            d = live.get(a)
            if d is None:
                unknown.append(a)
                continue
            if not d.stop.is_set():
                d.t_stop = now
                d.stop.set()
            stopping.append(a)
        parts = [f"[stop_subagents: {', '.join(stopping)} will stop at its next step; each report arrives as a "
                 "message]"] if stopping else []
        if unknown:
            parts.append(f"[not running: {', '.join(unknown)}]")
        return ToolOutput("\n".join(parts), not stopping)

    def _spawn(self, instructions: list[str], step: int, group_id: str) -> ToolOutput:
        if not self.background:
            return super()._spawn(instructions, step, group_id)
        s = self.cfg.subagent
        t_start = time.time()
        with self.cv:
            free = s.max_concurrent - len(self.live)
        granted = max(0, min(len(instructions), free, self.dispatches_left))
        self.dispatches_left -= granted
        ds = [new_dispatch(self.rt, text, i, group_id, step) for i, text in enumerate(instructions[:granted])]
        with self.cv:
            for d in ds:
                self.live[d.dispatch_id] = (d, time.time())
        try:
            for d in ds:
                self.futures.append(self.pool.submit(self._run_background, d))
        finally:
            self.rec.write("spawns", {
                "group_id": group_id, "step": step, "strategy": s.strategy, "scope": s.scope,
                "spawn_mode": "background", "requested": len(instructions), "granted": granted,
                "dispatch_ids": [d.dispatch_id for d in ds], "arbitration_ids": [], "t_start": t_start,
                "t_end": time.time(),
            })
        with self.cv:
            running = len(self.live)
        started = ", ".join(d.agent_id for d in ds) or "none"
        parts = [f"[spawn_subagents: background, scope {s.scope}; started {granted} of {len(instructions)} "
                 f"instruction(s): {started}; running now: {running} of at most {s.max_concurrent}; dispatch budget "
                 f"left: {self.dispatches_left}. Each report arrives as a message when its subagent finishes.]"]
        if granted < len(instructions):
            parts.append(f"[note: instruction(s) {granted + 1}-{len(instructions)} were NOT run: no free subagent "
                         "slot or the episode's dispatch budget is used up; wait for a report and spawn them again]")
        text = "\n".join(parts)
        return ToolOutput(text, output_chars=len(text))

    def _run_background(self, d: Dispatch) -> None:
        try:
            r = run_dispatch(self.rt, d)
        except BaseException as e:  # run_dispatch catches everything an agent raises; this is a harness bug
            r = DispatchResult("error", f"(no report: harness error {type(e).__name__}: {e})", 0)
        with self.cv:
            self.live.pop(d.dispatch_id, None)
            if not self.rec.stop_event.is_set():
                self.done.append((d, r, time.time()))
            self.cv.notify_all()

    # -- context size ------------------------------------------------------------------------

    def _elide(self) -> None:
        """While the conversation is over its limit, replace, oldest message first, tool outputs, subagent
        reports and turns kept from timer interrupts with a marker and drop old reasoning (never the task
        message or the newest message, and never the newest assistant turn or its reasoning: Anthropic and
        Gemini reject a tool loop whose current turn lost its signed thinking or thought signature)."""
        limit = self.icfg.max_context_chars
        if limit is None:
            return
        size = sum(_chars(m) for m in self.messages)
        if size <= limit:
            return
        newest_turn = next((m for m in reversed(self.messages) if m.role == "assistant"), None)
        for m in self.messages[1:-1]:
            if size <= ELIDE_TO * limit:
                break
            if m.role == "tool":
                results = []
                for r in m.tool_results:
                    if len(r.content) > ELIDE_MIN_CHARS and not r.content.startswith("[elided"):
                        marker = ELIDED.format(n=len(r.content))
                        size -= len(r.content) - len(marker)
                        r = ToolResult(r.call_id, marker, r.is_error)
                        self.n_elided += 1
                    results.append(r)
                m.tool_results = results
            elif m.role == "user":
                for body in self.report_bodies:
                    if len(body) > ELIDE_MIN_CHARS and body in (m.content or ""):
                        marker = ELIDED_REPORT.format(n=len(body))
                        m.content = m.content.replace(body, marker, 1)
                        size -= len(body) - len(marker)
                        self.n_elided += 1
            elif m.role == "assistant" and m is not newest_turn and any(m is t for t in self.partial_turns) \
                    and len(m.content or "") > ELIDE_MIN_CHARS and not m.content.startswith("[elided"):
                marker = ELIDED_PARTIAL.format(n=len(m.content))
                size -= len(m.content) - len(marker)
                m.content = marker
                self.n_elided += 1
            elif m.role == "assistant" and m is not newest_turn and (m.reasoning or m.reasoning_details):
                size -= _reasoning_chars(m)
                m.reasoning = m.reasoning_details = None
                self.n_elided += 1


def _message_id(raw: Any) -> int | None:
    """``reply``'s ``to``: 3, 3.0, "3" or "#3"."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    if isinstance(raw, str):
        raw = raw.strip().lstrip("#")
        return int(raw) if raw.isascii() and raw.isdigit() and len(raw) <= 9 else None
    return raw if isinstance(raw, int) else None


def _minutes(raw: Any) -> tuple[float | None, bool]:
    """``reply``'s ``eta_min`` -> (minutes or None, whether it was absent or usable)."""
    if raw is None:
        return None, True
    if isinstance(raw, bool):
        return None, False
    try:
        x = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None, False
    return (x, True) if 0 <= x < 1e6 else (None, False)


def _flag(raw: Any) -> tuple[bool, bool]:
    """``reply``'s ``done`` -> (done, whether it was absent or readable)."""
    if raw is None or isinstance(raw, bool):
        return raw is True, True
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return raw == 1, True
    if isinstance(raw, str) and raw.strip().lower() in ("true", "false", "yes", "no"):
        return raw.strip().lower() in ("true", "yes"), True
    return False, False


def timer_seconds(raw: Any, cap: float) -> float | None:
    """``set_timer``'s seconds: a number (or numeric string) > 0, capped at ``cap`` (what is left of the
    session); None if unusable."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        t = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return min(t, cap) if t > 0 else None  # NaN is not > 0


def wait_timeout(raw: Any, cap: float) -> float | None:
    """``wait``'s timeout_sec: None (absent or unreadable) waits for an event; 0 or less checks
    once; anything else is capped at the session length."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        t = float(raw)
    except OverflowError:  # an integer beyond a float: as long as possible
        return cap
    except (TypeError, ValueError):
        return None
    if t != t:  # NaN
        return None
    return min(max(t, 0.0), cap)


def _chars(m: Message) -> int:
    return (len(m.content or "") + _reasoning_chars(m) + sum(len(r.content) for r in m.tool_results)
            + sum(len(str(c.arguments)) for c in m.tool_calls))


def _reasoning_chars(m: Message) -> int:
    """The reasoning sent back with ``m``: its reasoning_details if any (llm._wire), else its reasoning."""
    return len(json.dumps(m.reasoning_details)) if m.reasoning_details else len(m.reasoning or "")
