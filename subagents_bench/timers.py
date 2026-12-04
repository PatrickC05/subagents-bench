"""Response timers (docs/DESIGN.md, *Response timers*): deadlines in an interactive session after which the
orchestrator's LLM call in progress is stopped and "Respond now." is sent.

A timer is set by the user (a requested reply time, ``source`` ``user``) or by the model (``set_timer``,
``source`` ``self``), optionally about one message (``msg_id``). A ``reply`` to a message in its
``cancel_on`` cancels a timer that has started (``t_set`` passed) and is not delivered yet. A new timer
with the same source and message replaces the pending one. Once ``t_fire`` passes, the timer has
fired: the orchestrator's interrupt rule stops its call, and the next step delivers it.

:class:`Timers` shares the orchestrator's condition variable, so a ``wait`` wakes when a timer is set
(to recompute its deadline) and sees one fire. Each timer writes one ``timers.jsonl`` record when it
ends: ``delivered``, ``cancelled``, ``replaced`` or ``session_ended``.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable

SOURCES = ("user", "self")


@dataclass
class Timer:
    timer_id: str
    source: str  # user | self
    t_set: float  # when it starts (a user timer: when its message is sent, possibly in the future)
    t_fire: float
    msg_id: int | None = None  # the message it is about, if any
    cancel_on: frozenset[int] = frozenset()  # a reply to one of these message ids cancels it
    outcome: str | None = None  # None while pending; delivered | cancelled | replaced | session_ended
    t_end: float | None = None
    step: int | None = None  # the step that delivered it
    call_id: str | None = None  # the LLM call it interrupted, if any
    kept_chars: int | None = None  # the characters of that call's partial output kept in the conversation

    def record(self) -> dict[str, Any]:
        return {
            "timer_id": self.timer_id, "source": self.source, "msg_id": self.msg_id,
            "cancel_on": sorted(self.cancel_on), "t_set": self.t_set, "delay_sec": self.t_fire - self.t_set,
            "t_fire": self.t_fire, "outcome": self.outcome, "t_end": self.t_end, "step": self.step,
            "call_id": self.call_id, "kept_chars": self.kept_chars,
        }


class Timers:
    """The session's timers; thread-safe through ``cv`` (the orchestrator's re-entrant condition)."""

    def __init__(self, rec: Any, cv: threading.Condition):
        self.rec, self.cv = rec, cv
        self._pending: list[Timer] = []

    def start(self, source: str, delay_sec: float, *, msg_id: int | None = None,
              cancel_on: Iterable[int] | None = None, t_set: float | None = None) -> Timer:
        """A timer that fires ``delay_sec`` after ``t_set`` (default: now); ``cancel_on`` defaults to
        ``{msg_id}``. It replaces the pending timer of the same source and message."""
        if source not in SOURCES:
            raise ValueError(f"timer source {source!r} is not one of {', '.join(SOURCES)}")
        with self.cv:
            now = time.time()
            t_set = now if t_set is None else t_set
            for old in [t for t in self._pending if (t.source, t.msg_id) == (source, msg_id)]:
                self._end(old, "replaced", now)
            ids = frozenset(cancel_on) if cancel_on is not None else frozenset(() if msg_id is None else (msg_id,))
            timer = Timer(self.rec.new_id("timer"), source, t_set, t_set + max(0.0, delay_sec), msg_id, ids)
            self._pending.append(timer)
            self.cv.notify_all()
            return timer

    def on_reply(self, msg_id: int, now: float) -> list[Timer]:
        """A reply to ``msg_id``: cancel the started, undelivered timers it answers (fired ones too)."""
        with self.cv:
            hit = [t for t in self._pending if msg_id in t.cancel_on and t.t_set <= now]
            for t in hit:
                self._end(t, "cancelled", now)
            return hit

    def fired(self, now: float) -> bool:
        with self.cv:
            return any(t.t_fire <= now for t in self._pending)

    def next_fire(self) -> float | None:
        with self.cv:
            return min((t.t_fire for t in self._pending), default=None)

    def any_pending(self, before: float | None = None) -> bool:
        """A pending timer (``before``: one that fires before then)."""
        with self.cv:
            return any(before is None or t.t_fire < before for t in self._pending)

    def mark_interrupt(self, call_id: str | None, kept_chars: int, now: float) -> None:
        """The fired timers stopped ``call_id``, keeping ``kept_chars`` of its partial output."""
        with self.cv:
            for t in self._pending:
                if t.t_fire <= now and t.call_id is None:
                    t.call_id, t.kept_chars = call_id, kept_chars

    def take_fired(self, now: float, step: int) -> list[Timer]:
        """The fired timers, in firing order, now delivered at ``step``."""
        with self.cv:
            fired = sorted((t for t in self._pending if t.t_fire <= now), key=lambda t: t.t_fire)
            for t in fired:
                t.step = step
                self._end(t, "delivered", now)
            return fired

    def close(self, now: float | None = None) -> None:
        """The session ended: every pending timer gets its record."""
        with self.cv:
            now = time.time() if now is None else now
            for t in list(self._pending):
                self._end(t, "session_ended", now)

    def _end(self, t: Timer, outcome: str, now: float) -> None:
        t.outcome, t.t_end = outcome, now
        self._pending.remove(t)
        self.rec.write("timers", t.record())
