"""Response timers (docs/DESIGN.md, *Response timers*): the registry, and "Respond now." interrupts of the
orchestrator's LLM call in interactive sessions, end to end with fake streaming models."""

from __future__ import annotations

import threading
import time

from fakes import make_config
from subagents_bench.records import EpisodeRecorder
from subagents_bench.timers import Timers


# --- the registry ---------------------------------------------------------------------------------


def test_timers_start_replace_cancel_fire_and_close(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ep", make_config(interactive={}), task_name="task-1")
    timers = Timers(rec, threading.Condition())
    now = time.time()
    a = timers.start("user", 10, msg_id=1, t_set=now)  # a reply to #1 cancels it
    b = timers.start("user", 5, msg_id=2, cancel_on={2, 1}, t_set=now + 100)  # not started: a reply now leaves it
    c = timers.start("self", 1, t_set=now)
    c2 = timers.start("self", 2, t_set=now)  # the same (source, message): replaces c
    assert timers.next_fire() == now + 2 and timers.any_pending()
    assert [t.timer_id for t in timers.on_reply(1, now + 1)] == [a.timer_id]
    assert not timers.fired(now + 1.5) and timers.fired(now + 2)
    timers.mark_interrupt("call-7", 42, now + 2)
    assert timers.take_fired(now + 2.5, step=3) == [c2]
    assert not timers.fired(now + 3) and timers.next_fire() == now + 105
    timers.close(now + 4)
    assert not timers.any_pending() and timers.next_fire() is None

    recs = {r["timer_id"]: r for r in rec.records["timers"]}
    assert len(rec.records["timers"]) == 4  # one record per timer, when it ends
    assert recs[c.timer_id]["outcome"] == "replaced"
    assert (recs[a.timer_id]["outcome"], recs[a.timer_id]["t_end"], recs[a.timer_id]["cancel_on"]) == \
        ("cancelled", now + 1, [1])
    d = recs[c2.timer_id]
    assert (d["outcome"], d["source"], d["msg_id"], d["step"], d["call_id"], d["kept_chars"], d["delay_sec"],
            d["t_fire"], d["t_end"]) == ("delivered", "self", None, 3, "call-7", 42, 2, now + 2, now + 2.5)
    assert (recs[b.timer_id]["outcome"], recs[b.timer_id]["cancel_on"], recs[b.timer_id]["call_id"]) == \
        ("session_ended", [1, 2], None)
    ep = rec.finalize("idle")
    assert (ep["n_timers"], ep["n_timers_delivered"], ep["n_timer_interrupts"]) == (4, 1, 0)
