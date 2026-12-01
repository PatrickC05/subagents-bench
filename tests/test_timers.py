"""Response timers (docs/DESIGN.md, *Response timers*): the registry, and "Respond now." interrupts of the
orchestrator's LLM call in interactive sessions, end to end with fake streaming models."""

from __future__ import annotations

import os
import threading
import time

from fakes import ORCH, FakeFactory, Reply, assert_consistent, make_config, merge, tc
from subagents_bench.environment import LocalShellEnvironment
from subagents_bench.hints import schedule
from subagents_bench.interactive import InteractiveOrchestrator
from subagents_bench.records import EpisodeRecorder
from subagents_bench.timers import Timers
from test_interactive import make_task

FAST = {"interactive": {"wall_clock_sec": 8.0, "interval_sec": 0.5, "replies": True},
        "budget": {"orchestrator_steps": 40}, "topology": "single"}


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


# --- the session ----------------------------------------------------------------------------------


def timer_session(tmp_path, script, timers=(), n_hints=1, with_timers=True, **overrides):
    """One interactive session (replies on: bug #1 at 0 s, #2 at 0.5 s, ...) with the timers ``timers``
    (``start_timer`` keyword arguments, delays from just before the session starts) ->
    (exit, records, factory)."""
    cfg = make_config(**merge(FAST, overrides))
    task = make_task(tmp_path, max(n_hints, 1))
    hints = schedule(cfg.interactive, task, "task-1")[:n_hints]
    work = tmp_path / "work"
    (work / "src").mkdir(parents=True, exist_ok=True)
    f = FakeFactory({ORCH: script})
    env = LocalShellEnvironment(os.path.realpath(work))
    rec = EpisodeRecorder(tmp_path / "ep", cfg, task_name="task-1")
    try:
        orch = InteractiveOrchestrator(cfg, env, rec, env.workdir, hints, f, timers=with_timers)
        for t in timers:
            orch.start_timer(**t)
        exit_reason = orch.run("Fix every bug.")
    finally:
        env.close()
    return exit_reason, assert_consistent(tmp_path / "ep"), f


def orch_calls(r):
    return [c for c in r["calls"] if c["role"] == "orchestrator"]


def respond_now_in(request) -> bool:
    return any("Respond now." in (m.content or "") for m in request["messages"])


def test_timer_interrupts_a_long_call_keeps_partial_and_sends_respond_now(tmp_path):
    script = [Reply("Looking.", [tc("wait")], reasoning="The bug is in m0, probably an off-by-one.", latency=3.0),
              Reply("", [tc("reply", to=1, text="Fixing it now.", eta_min=5)]),
              Reply("")]
    exit_reason, r, f = timer_session(tmp_path, script, [{"source": "user", "delay_sec": 0.5, "msg_id": 1}])
    assert exit_reason == "idle"
    first = orch_calls(r)[0]
    assert (first["error"], first["finish_reason"], first["interrupt_cause"]) == ("interrupted", "interrupted", "timer")
    assert first["t_end"] - first["t_start"] < 1.4  # stopped at the timer, not after 3 s
    assert r["steps"][0]["interrupted"] is True
    msgs = f[ORCH].requests[1]["messages"]
    kept = "The bug is in m0, probably an off-by-one.\n\n[interrupted]"  # the text had not streamed yet
    assert [m.role for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1].content == kept and msgs[1].reasoning is None and not msgs[1].tool_calls
    assert msgs[2].content.startswith("[0:00 elapsed] Message from the user (re #1):\nRespond now.")
    [t] = r["timers"]
    assert (t["outcome"], t["source"], t["msg_id"], t["step"], t["call_id"], t["kept_chars"]) == \
        ("delivered", "user", 1, 2, first["call_id"], len(kept))
    ep = r["episode"]
    assert (ep["n_timers"], ep["n_timers_delivered"], ep["n_timer_interrupts"], ep["n_interrupts"]) == (1, 1, 1, 1)
    assert any(x["msg_role"] == "assistant" and x["call_id"] == first["call_id"] and x["content"] == kept
               for x in r["transcript"])


def test_timer_does_not_interrupt_a_tool_call_and_a_reply_cancels_it(tmp_path):
    script = [Reply("", [tc("reply", to=1, text="On it.", eta_min=2)], latency=1.0, tool_at=0.1), Reply("")]
    exit_reason, r, f = timer_session(tmp_path, script, [{"source": "user", "delay_sec": 0.4, "msg_id": 1}])
    assert exit_reason == "idle"
    assert orch_calls(r)[0]["error"] is None  # it had started its reply: let through
    [t] = r["timers"]
    assert t["outcome"] == "cancelled" and t["t_fire"] < t["t_end"]  # fired, then the reply came first
    assert not any(respond_now_in(q) for q in f[ORCH].requests)
    assert r["episode"]["n_timer_interrupts"] == 0


def test_timer_wakes_wait(tmp_path):
    script = [Reply("", [tc("wait")]), Reply("", [tc("reply", to=1, text="Here.")]), Reply("")]
    exit_reason, r, f = timer_session(tmp_path, script, [{"source": "self", "delay_sec": 0.6}])
    assert exit_reason == "idle"
    wait = next(x for x in r["tools"] if x["name"] == "wait")
    assert 0.4 < wait["t_end"] - wait["t_start"] < 1.2  # not idle at once: a timer was pending
    last = f[ORCH].requests[1]["messages"][-1]
    assert last.role == "user" and "] Your timer (set at 0:00) went off:\nRespond now." in last.content
    [t] = r["timers"]
    assert (t["outcome"], t["call_id"], t["kept_chars"]) == ("delivered", None, None)
    assert not any(c["error"] for c in orch_calls(r))


def test_pending_timer_keeps_an_idle_session_open(tmp_path):
    exit_reason, r, f = timer_session(tmp_path, [Reply("Done for now."), Reply("ok")],
                                      [{"source": "self", "delay_sec": 1.0}])
    assert exit_reason == "idle" and len(f[ORCH].requests) == 2
    assert r["episode"]["wall_clock_sec"] >= 1.0 and r["timers"][0]["outcome"] == "delivered"
    assert respond_now_in(f[ORCH].requests[1])


def test_timer_during_a_tool_waits_for_it(tmp_path):
    script = [Reply("", [tc("bash", command="sleep 1")]), Reply("")]
    exit_reason, r, f = timer_session(tmp_path, script, [{"source": "self", "delay_sec": 0.3}])
    bash = next(x for x in r["tools"] if x["name"] == "bash")
    [t] = r["timers"]
    assert t["outcome"] == "delivered" and t["t_end"] >= bash["t_end"] and t["call_id"] is None
    assert respond_now_in(f[ORCH].requests[1]) and not any(c["error"] for c in orch_calls(r))


def test_timer_firing_before_any_chunk_adds_no_turn(tmp_path):
    script = [Reply("", [tc("wait")], latency=2.0), Reply("")]
    exit_reason, r, f = timer_session(tmp_path, script, [{"source": "user", "delay_sec": 0.3, "msg_id": 1}])
    first = orch_calls(r)[0]
    assert first["interrupt_cause"] == "timer"
    msgs = f[ORCH].requests[1]["messages"]
    assert [m.role for m in msgs] == ["user"]  # nothing streamed: no turn; the message joins the first one
    assert msgs[0].content.startswith("Fix every bug.") and "(re #1):\nRespond now." in msgs[0].content
    assert r["timers"][0]["kept_chars"] == 0


def test_message_interrupt_drops_partial_and_records_its_cause(tmp_path):
    script = [Reply("partial", [tc("wait")], reasoning="thinking", latency=3.0), Reply("", [tc("wait")])]
    exit_reason, r, f = timer_session(tmp_path, script, n_hints=2, with_timers=False,
                                      interactive={"interrupt": True, "interrupt_min_sec": 0.1})
    first = orch_calls(r)[0]
    assert (first["error"], first["interrupt_cause"]) == ("interrupted", "message")  # bug #2 came due
    msgs = f[ORCH].requests[1]["messages"]
    assert [m.role for m in msgs] == ["user"] and "Request #2" in msgs[0].content  # the partial is dropped
    assert r["timers"] == [] and r["episode"]["n_timers"] == 0 and r["episode"]["n_timer_interrupts"] == 0


def test_fired_counts_every_timer_whose_deadline_passed(tmp_path):
    rec = EpisodeRecorder(tmp_path / "ep", make_config(interactive={}), task_name="task-1")
    timers = Timers(rec, threading.Condition())
    now = time.time()
    timers.start("user", 0.5, msg_id=1, t_set=now)
    timers.on_reply(1, now + 1)  # fired at +0.5, then a reply came before it was delivered
    timers.start("user", 5, msg_id=2, t_set=now)
    timers.on_reply(2, now + 1)  # answered in time
    timers.start("self", 1, t_set=now)
    timers.take_fired(now + 2, step=2)
    ep = rec.finalize("idle")
    assert (ep["n_timers"], ep["n_timers_fired"], ep["n_timers_delivered"]) == (3, 2, 1)


def test_a_timer_past_the_session_end_does_not_keep_it_open(tmp_path):
    exit_reason, r, f = timer_session(tmp_path, [Reply("All done.")], [{"source": "self", "delay_sec": 1000}])
    assert exit_reason == "idle" and r["episode"]["wall_clock_sec"] < 1.5  # not the 8 s deadline
    assert r["timers"][0]["outcome"] == "session_ended"


def test_older_partial_turns_are_elided_first(tmp_path):
    script = [Reply("", [tc("wait")], reasoning="a" * 6000, latency=3.0),
              Reply("", [tc("wait")], reasoning="b" * 6000, latency=3.0), Reply("")]
    exit_reason, r, f = timer_session(tmp_path, script, [{"source": "self", "delay_sec": 0.3},
                                                         {"source": "user", "delay_sec": 1.2}],
                                      interactive={"max_context_chars": 10000}, tools={"max_output_chars": 8000})
    msgs = f[ORCH].requests[2]["messages"]
    assert [m.role for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[1].content == "[elided to keep the conversation within its size limit: 6015 characters of an " \
                              "interrupted reply]"
    assert msgs[3].content == "b" * 6000 + "\n\n[interrupted]"  # the newest turn stays whole
    assert r["episode"]["n_elided_results"] == 1
    assert any(x["content"] == "a" * 6000 + "\n\n[interrupted]" for x in r["transcript"])  # the record keeps it
