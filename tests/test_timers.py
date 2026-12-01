"""Response timers (docs/DESIGN.md, *Response timers*): the registry, and "Respond now." interrupts of the
orchestrator's LLM call in interactive sessions, end to end with fake streaming models."""

from __future__ import annotations

import os
import re
import threading
import time

import pytest

from fakes import ORCH, FakeFactory, Reply, assert_consistent, make_config, merge, tc
from subagents_bench.config import ConfigError
from subagents_bench.environment import LocalShellEnvironment
from subagents_bench.hints import schedule
from subagents_bench.interactive import InteractiveOrchestrator, timer_seconds
from subagents_bench.prompts import interactive_prompt, request_text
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


def timer_session(tmp_path, script, timers=(), n_hints=1, with_timers: bool | None = True, **overrides):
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


# --- configurations: who sets the timer -----------------------------------------------------------


@pytest.mark.parametrize("over, msg", [
    ({"respond_within_sec": 60}, r"respond_within_sec: .*set replies: true"),
    ({"respond_within_sec": 0, "replies": True}, r"respond_within_sec: expected null or a positive number, got 0"),
    ({"respond_within_sec": "60", "replies": True}, r"respond_within_sec: expected null or a positive number"),
    ({"respond_within_sec": True, "replies": True}, r"respond_within_sec: expected null or a positive number"),
    ({"respond_within_sec": float("inf"), "replies": True}, r"respond_within_sec: expected null or a positive"),
    ({"respond_within_sec": 10, "respond_now_lead_sec": 10, "replies": True},
     r"respond_now_lead_sec: expected a number >= 0 and below respond_within_sec \(10\), got 10"),
    ({"respond_now_lead_sec": -1}, r"respond_now_lead_sec: expected a number >= 0, got -1"),
    ({"respond_now_lead_sec": "5"}, r"respond_now_lead_sec: expected a number >= 0"),
    ({"self_timer": "yes"}, r"self_timer: expected true or false, got 'yes'"),
])
def test_timer_config_checks(over, msg):
    with pytest.raises(ConfigError, match=msg):
        make_config(interactive=over)


def test_timer_config_defaults():
    i = make_config(interactive={}).interactive
    assert (i.respond_within_sec, i.respond_now_lead_sec, i.self_timer) == (None, 10.0, False)
    on = make_config(interactive={"respond_within_sec": 60, "respond_now_lead_sec": 5, "replies": True}).interactive
    assert (on.respond_within_sec, on.respond_now_lead_sec) == (60, 5)
    assert make_config(interactive={"self_timer": True}).interactive.self_timer is True  # no replies needed


def test_request_text_states_the_requested_reply_time():
    bug = request_text("bug", 3, "There is a bug in `a.py`.", within=60)
    assert bug == ("Request #3: another bug, while you keep working on the earlier ones.\n\nHint: There is a bug "
                   "in `a.py`.\n\nPlease reply within 60 seconds.")
    assert request_text("question", 2, "Why?", within=12.5) == "Question #2: Why?\n\nPlease reply within 12.5 seconds."
    assert request_text("status", 4, "#1, #3") == request_text("status", 4, "#1, #3", within=None)
    assert "Please reply" not in request_text("status", 4, "#1, #3")
    assert request_text("bug", None, "x", within=60) == request_text("bug", None, "x")  # no ids: nothing to reply to


def test_prompt_explains_timers_only_when_on():
    plain = interactive_prompt(make_config(interactive={"replies": True}), "/w")
    assert "set_timer" not in plain and "Respond now" not in plain
    mine = interactive_prompt(make_config(interactive={"replies": True, "self_timer": True}), "/w")
    assert "- `set_timer`: set a timer for yourself" in mine and '"Respond now."' in mine
    users = interactive_prompt(make_config(interactive={"replies": True, "respond_within_sec": 60}), "/w")
    assert "- Each message says how soon the user wants a reply." in users and "set_timer" not in users


@pytest.mark.parametrize("raw, want", [(30, 30.0), ("5", 5.0), (1e9, 100.0), (float("inf"), 100.0), (0, None),
                                       (-1, None), ("soon", None), (True, None), (None, None), (float("nan"), None)])
def test_timer_seconds(raw, want):
    assert timer_seconds(raw, 100.0) == want


USER_TIMER = {"respond_within_sec": 2, "respond_now_lead_sec": 1.5}  # "Respond now." 0.5 s after a message is sent


def test_user_timer_fires_for_an_unanswered_message_and_not_for_an_answered_one(tmp_path):
    script = [Reply("", [tc("reply", to=1, text="On it.", eta_min=3)]),  # #1 answered at once
              Reply("Thinking", [tc("wait")], reasoning="Long think.", latency=3.0),  # #2 (0.5 s) waits: stopped at 1 s
              Reply("", [tc("reply", to=2, text="Here.")]), Reply("")]
    exit_reason, r, f = timer_session(tmp_path, script, n_hints=2, with_timers=None, interactive=USER_TIMER)
    assert exit_reason == "idle"
    first = f[ORCH].requests[0]
    assert first["messages"][0].content.endswith("Please reply within 2 seconds.") and "set_timer" not in first["tools"]
    t0 = r["episode"]["session_t0"]
    by_msg = {t["msg_id"]: t for t in r["timers"]}
    assert by_msg[1]["outcome"] == "cancelled" and by_msg[1]["cancel_on"] == [1]
    t2 = by_msg[2]
    assert (t2["source"], t2["outcome"], round(t2["t_set"] - t0, 3), t2["delay_sec"]) == ("user", "delivered", 0.5, 0.5)
    second = orch_calls(r)[1]
    assert (second["interrupt_cause"], t2["call_id"]) == ("timer", second["call_id"])
    msgs = f[ORCH].requests[2]["messages"]
    assert msgs[-2].content == "Long think.\n\n[interrupted]"  # its text streams at 1.5 s, after the stop
    last = msgs[-1].content
    assert "Request #2" in last and last.index("Request #2") < last.index("(re #2):\nRespond now.")
    assert r["episode"]["n_timer_interrupts"] == 1


def status_session(tmp_path, script):
    """Bug #1 at 0 s and a status check #2 about it at 0.25 s, each with a user timer 0.5 s after it is sent."""
    return timer_session(tmp_path, script, n_hints=2, with_timers=None,
                         interactive={**USER_TIMER, "status_every": 1, "interval_sec": 0.5})


def test_status_check_timer_is_cancelled_by_a_reply_to_a_listed_bug(tmp_path):
    script = [Reply("", [tc("wait", timeout_sec=2)]),  # until the status check arrives
              Reply("", [tc("reply", to=1, text="Two more minutes.", eta_min=2)]), Reply("")]
    exit_reason, r, f = status_session(tmp_path, script)
    assert "Status check #2" in f[ORCH].requests[1]["messages"][-1].content
    by_msg = {t["msg_id"]: t for t in r["timers"]}
    assert by_msg[2]["cancel_on"] == [1, 2]
    assert by_msg[1]["outcome"] == by_msg[2]["outcome"] == "cancelled"
    assert not any(respond_now_in(q) for q in f[ORCH].requests)


def test_status_check_timer_needs_a_reply_after_it_was_sent(tmp_path):
    script = [Reply("", [tc("reply", to=1, text="On it.", eta_min=2)]),  # before the status check: leaves its timer
              Reply("", [tc("wait")]), Reply(""),
              Reply("", [tc("reply", to=1, text="Still two minutes.", eta_min=2)]), Reply("")]
    exit_reason, r, f = status_session(tmp_path, script)
    by_msg = {t["msg_id"]: t for t in r["timers"]}
    assert by_msg[1]["outcome"] == "cancelled" and by_msg[2]["outcome"] == "delivered"
    assert "(re #2):\nRespond now." in f[ORCH].requests[3]["messages"][-1].content


def test_set_timer_interrupts_and_validates_arguments(tmp_path):
    script = [Reply("", [tc("set_timer", seconds=0), tc("set_timer", seconds="soon"), tc("set_timer", seconds=1, to=99),
                         tc("set_timer", seconds=0.5, to=1)]),
              Reply("Hmm", [tc("wait")], reasoning="Planning the fix.", latency=3.0),
              Reply("", [tc("reply", to=1, text="Done thinking.")]), Reply("")]
    exit_reason, r, f = timer_session(tmp_path, script, with_timers=None, interactive={"self_timer": True})
    assert exit_reason == "idle" and "set_timer" in f[ORCH].requests[0]["tools"]
    results = f[ORCH].requests[1]["messages"][-1].tool_results
    assert [x.is_error for x in results] == [True, True, True, False]
    assert results[0].content == "[error] `seconds` must be a number of seconds > 0; no timer was set"
    assert results[2].content.startswith("[error] `to` must be the id of a message you received (#1)")
    assert re.match(r"\[timer set: it goes off in 0.5 s, at 0:00 elapsed; a reply to #1 cancels it\]", results[3].content)
    [t] = r["timers"]
    assert (t["source"], t["msg_id"], t["outcome"], t["delay_sec"]) == ("self", 1, "delivered", 0.5)
    assert orch_calls(r)[1]["interrupt_cause"] == "timer"
    assert "] Your timer for #1 (set at 0:00) went off:\nRespond now." in f[ORCH].requests[2]["messages"][-1].content


def test_set_timer_past_the_session_end_does_not_hold_it_open(tmp_path):
    exit_reason, r, f = timer_session(tmp_path, [Reply("", [tc("set_timer", seconds=1000)]), Reply("All done.")],
                                      with_timers=None, interactive={"self_timer": True, "wall_clock_sec": 3.0})
    assert exit_reason == "idle" and r["episode"]["wall_clock_sec"] < 1.5  # capped at the end: it can never fire
    assert r["timers"][0]["outcome"] == "session_ended" and len(f[ORCH].requests) == 2
