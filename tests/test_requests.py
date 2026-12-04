"""Requests (``interactive.replies``): the message schedule with questions, status checks and urgent
bugs, the ``reply`` tool in a session with a fake model, the request analysis on synthetic records,
and the code questions (source files, generation, judging, ``subagents-bench questions`` and
``grade-answers``), all offline."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import pandas as pd
import pytest

from fakes import ORCH, FakeFactory, Reply, assert_consistent, make_config, merge, tc
from subagents_bench import hints as hints_mod
from subagents_bench.analysis.__main__ import main as analyze
from subagents_bench.analysis.load import Trial
from subagents_bench.analysis.levels import level_table
from subagents_bench.analysis.requests import THINK_COLUMNS, request_rows, request_table
from subagents_bench.config import ConfigError
from subagents_bench.environment import LocalShellEnvironment
from subagents_bench.hints import (HintError, Question, fetch_source, generate_questions, judge_answer, load_questions,
                                   question_files, schedule, source_ref, touched_files, write_questions)
from subagents_bench.interactive import InteractiveOrchestrator, _flag, _message_id, _minutes
from subagents_bench.llm import BillingError, ProviderError
from subagents_bench.prompts import interactive_prompt, request_text
from subagents_bench.records import EpisodeRecorder
from test_interactive import interactive_spec, make_task, trial_dir

REQ = {"replies": True, "questions_per_interval": 2, "status_every": 2, "urgent_every": 3}


def questions(n: int) -> list[Question]:
    return [Question(f"q{i + 1}", f"src/f{i}.py", f"What does f{i} return?", f"{i}") for i in range(n)]


def req_cfg(**interactive):
    return make_config(interactive={"wall_clock_sec": 1800, "interval_sec": 240, "max_hints": 6, **REQ,
                                    **interactive}).interactive


# --- config ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("over, msg", [
    ({"questions_per_interval": -1, "replies": True}, r"questions_per_interval: expected an integer >= 0, got -1"),
    ({"status_every": True, "replies": True}, r"status_every: expected an integer >= 0, got True"),
    ({"urgent_every": 1.5}, r"urgent_every: expected an integer >= 0, got 1.5"),
    ({"urgent_every": -2}, r"urgent_every: expected an integer >= 0"),
    ({"questions_per_interval": 2}, r"come with message ids and `reply`: set replies: true"),
    ({"status_every": 1}, r"come with message ids and `reply`: set replies: true"),
    ({"urgent_every": 1}, r"come with message ids and `reply`: set replies: true"),
    ({"urgent_every": 3, "replies": False}, r"questions, status checks and urgent bugs come with message ids"),
    ({"replies": "yes"}, r"replies: expected true or false, got 'yes'"),
    ({"replies": 1}, r"replies: expected true or false"),
    ({"require_eta": True}, r"require_eta: it is a rule for `reply` to a bug: set replies: true"),
    ({"require_eta": True, "replies": False}, r"require_eta: .*set replies: true"),
    ({"require_eta": 1, "replies": True}, r"require_eta: expected true or false, got 1"),
    ({"snapshots": "yes"}, r"snapshots: expected true or false, got 'yes'"),
    ({"snapshots": None}, r"snapshots: expected true or false"),
    ({"snapshots": True, "snapshot_every_sec": 0}, r"snapshot_every_sec: expected a positive number, got 0"),
    ({"snapshot_every_sec": -1.5}, r"snapshot_every_sec: expected a positive number"),
    ({"snapshot_every_sec": True}, r"snapshot_every_sec: expected a positive number, got True"),
    ({"snapshot_every_sec": "15"}, r"snapshot_every_sec: expected a positive number, got '15'"),
    ({"snapshot_every_sec": float("nan")}, r"snapshot_every_sec: expected a positive number, got nan"),
    ({"snapshot_every_sec": float("inf")}, r"snapshot_every_sec: expected a positive number, got inf"),
])
def test_bad_request_configs(over, msg):
    with pytest.raises(ConfigError, match=msg):
        make_config(interactive=over)


def test_request_config_defaults_and_round_trip():
    i = make_config(interactive={}).interactive
    assert (i.replies, i.questions_per_interval, i.status_every, i.urgent_every) == (False, 0, 0, 0)
    cfg = make_config(interactive=REQ)
    assert {k: cfg.to_dict()["interactive"][k] for k in REQ} == REQ
    assert make_config(interactive={"replies": True}).interactive.replies is True  # replies alone: bugs with ids
    assert (i.require_eta, i.snapshots, i.snapshot_every_sec) == (False, False, 15.0)
    levels = {"replies": True, "require_eta": True, "snapshots": True, "snapshot_every_sec": 5}
    assert {k: make_config(interactive=levels).to_dict()["interactive"][k] for k in levels} == levels
    assert make_config(interactive={"snapshots": True}).interactive.snapshots is True  # no replies needed


def test_urgent_without_replies_is_rejected():
    """An urgent bug without an id would never be told urgent (request_text drops the flag without
    an id): the config rejects it, and accepts it with replies or with urgency off."""
    with pytest.raises(ConfigError, match="urgent bugs come with message ids"):
        make_config(interactive={"urgent_every": 1, "interval_sec": 0.5, "wall_clock_sec": 4.0})
    assert make_config(interactive={"urgent_every": 1, "replies": True}).interactive.urgent_every == 1
    assert make_config(interactive={"urgent_every": 0, "replies": False}).interactive.urgent_every == 0


# --- schedule ----------------------------------------------------------------------------------------


def test_schedule_interleaves_questions_and_status_checks(tmp_path):
    """The requests spec's stream: 6 bugs every 240 s, 2 questions between bugs (80 and 160 s after
    each), a status check 120 s after bugs 1, 3 and 5, bug 3 urgent; ids 1, 2, ... in sending order."""
    task = make_task(tmp_path, 8)
    write_questions(tmp_path / "hints", "task-1", ORCH, questions(14))
    sched = schedule(req_cfg(), task, "task-1", tmp_path / "hints")
    expect = []
    for k in range(6):
        expect += [("bug", 240 * k), ("question", 240 * k + 80)]
        expect += [("status", 240 * k + 120)] if k % 2 == 1 else []
        expect += [("question", 240 * k + 160)]
    assert [(h.kind, h.t_offset) for h in sched] == expect and len(sched) == 21
    assert [h.msg_id for h in sched] == list(range(1, 22))
    by = {k: [h for h in sched if h.kind == k] for k in ("bug", "question", "status")}
    assert [h.index for h in by["bug"]] == list(range(6)) and [h.index for h in by["question"]] == list(range(12))
    assert [h.index for h in by["status"]] == [0, 1, 2]
    assert [h.urgent for h in by["bug"]] == [False, False, False, True, False, False]
    assert not any(h.urgent for h in by["question"] + by["status"])
    assert all(h.subtask is None and h.question is None for h in by["status"])
    # each check names the bugs sent before it (by id), whatever was fixed or said done
    assert [(h.msg_id, h.text) for h in by["status"]] == [(6, "#1, #4"), (13, "#1, #4, #8, #11"),
                                                          (20, "#1, #4, #8, #11, #15, #18")]
    qs = [h.question for h in by["question"]]
    assert len({q.id for q in qs}) == 12 and all(h.subtask is None and h.text == h.question.question for h in by["question"])
    assert all(h.subtask is not None and h.question is None for h in by["bug"])
    assert schedule(req_cfg(), task, "task-1", tmp_path / "hints") == sched  # deterministic
    assert [h.subtask.id for h in by["bug"]] == [h.subtask.id for h in schedule(
        req_cfg(replies=False, questions_per_interval=0, status_every=0, urgent_every=0), task, "task-1")]  # the same bugs
    urgent_every_2 = schedule(req_cfg(urgent_every=2), task, "task-1", tmp_path / "hints")
    assert [h.index for h in urgent_every_2 if h.urgent] == [2, 4]


def test_schedule_ties_wall_clock_and_question_pool(tmp_path):
    task = make_task(tmp_path, 4)
    hd = tmp_path / "hints"
    write_questions(hd, "task-1", ORCH, questions(4))
    # one question halfway, where the status check is too: the bug first, then the status check, then the question
    sched = schedule(req_cfg(questions_per_interval=1, status_every=1, max_hints=2), task, "task-1", hd)
    assert [(h.msg_id, h.kind, h.t_offset) for h in sched] == [
        (1, "bug", 0), (2, "status", 120), (3, "question", 120), (4, "bug", 240), (5, "status", 360),
        (6, "question", 360)]
    # nothing at or past the wall clock: 3 bugs fit in 600 s, the status check and question at 600 do not
    short = schedule(req_cfg(wall_clock_sec=600, max_hints=None, questions_per_interval=1, status_every=1), task,
                     "task-1", hd)
    assert [(h.kind, h.t_offset) for h in short] == [("bug", 0), ("status", 120), ("question", 120), ("bug", 240),
                                                     ("status", 360), ("question", 360), ("bug", 480)]
    with pytest.raises(HintError, match=r"task-1: 12 question slots but 4 questions .*--per-task"):
        schedule(req_cfg(), make_task(tmp_path / "b", 8), "task-1", hd)
    with pytest.raises(HintError, match=r"no questions .*run `subagents-bench questions`"):
        schedule(req_cfg(), task, "task-2", hd)
    with pytest.raises(HintError, match="questions need a hints dir"):
        schedule(req_cfg(), task, "task-1", None)
    # replies alone or status checks only: no question file needed, every message has an id
    plain = schedule(req_cfg(questions_per_interval=0, status_every=0, urgent_every=0), task, "task-1", None)
    assert [(h.kind, h.msg_id) for h in plain] == [("bug", k + 1) for k in range(4)]
    status = schedule(req_cfg(questions_per_interval=0, status_every=3), task, "task-1", None)
    assert [h.kind for h in status] == ["bug", "bug", "bug", "status", "bug"] and status[3].t_offset == 600
    assert status[3].text == "#1, #2, #3" and [h.text for h in sched if h.kind == "status"] == ["#1", "#1, #4"]


def test_status_checks_name_the_bugs_sent_so_far(tmp_path):
    """The levels sweep's L1 stream (status_every 2, no questions): ids 1 b@0, 2 b@240, 3 s@360,
    4 b@480, 5 b@720, 6 s@840, 7 b@960, 8 b@1200, 9 s@1320; each check lists every bug before it,
    and the message names them."""
    sched = schedule(req_cfg(questions_per_interval=0, urgent_every=0), make_task(tmp_path, 8), "task-1", None)
    assert [(h.msg_id, h.kind[0], h.t_offset) for h in sched] == [
        (1, "b", 0), (2, "b", 240), (3, "s", 360), (4, "b", 480), (5, "b", 720), (6, "s", 840), (7, "b", 960),
        (8, "b", 1200), (9, "s", 1320)]
    assert [h.text for h in sched if h.kind == "status"] == ["#1, #2", "#1, #2, #4, #5", "#1, #2, #4, #5, #7, #8"]
    s = sched[5]
    assert request_text(s.kind, s.msg_id, s.text, s.urgent) == (
        "Status check #6: how long until each of your bug requests so far (#1, #2, #4, #5) is fixed? Reply to each "
        "one's own id with eta_min, or with done: true if it is fixed.")
    # the same stream with the questions (L2): the ids shift, the bugs named stay the same
    write_questions(tmp_path / "hints", "task-1", ORCH, questions(12))
    l2 = schedule(req_cfg(urgent_every=0), make_task(tmp_path / "b", 8), "task-1", tmp_path / "hints")
    bug_ids = {h.msg_id: h.index for h in l2 if h.kind == "bug"}
    assert [[bug_ids[int(x)] for x in h.text.replace("#", "").split(", ")] for h in l2 if h.kind == "status"] == [
        [0, 1], [0, 1, 2, 3], [0, 1, 2, 3, 4, 5]]


def test_schedule_without_replies_is_unchanged(tmp_path):
    task = make_task(tmp_path, 14)
    cfg = make_config(interactive={}).interactive
    sched = schedule(cfg, task, "task-1")
    assert len(sched) == 12 and [h.t_offset for h in sched] == [300.0 * k for k in range(12)]
    assert all(h.kind == "bug" and h.msg_id is None and not h.urgent and h.question is None for h in sched)
    assert [h.index for h in sched] == list(range(12))


def test_request_texts():
    assert request_text("bug", None, "There is a bug.", first=True) == "Hint: There is a bug."
    assert request_text("bug", None, "B.").startswith("Another one, while you keep working") and "Hint: B." in request_text("bug", None, "B.")
    assert request_text("bug", 1, "B.", first=True) == "Request #1: a bug.\n\nHint: B."
    assert request_text("bug", 4, "B.") == "Request #4: another bug, while you keep working on the earlier ones.\n\nHint: B."
    assert request_text("bug", 7, "B.", urgent=True).startswith("Request #7: another bug, and this one is urgent")
    assert request_text("question", 2, "What is x?") == "Question #2: What is x?"
    assert request_text("status", 6, "#1, #2, #4, #5") == (
        "Status check #6: how long until each of your bug requests so far (#1, #2, #4, #5) is fixed? Reply to each "
        "one's own id with eta_min, or with done: true if it is fixed.")
    with_replies = interactive_prompt(make_config(interactive=REQ), "/w")
    assert "## Replying to the user" in with_replies and "- `reply`: send a message to the user" in with_replies
    assert "Your first reply to a question is taken as your answer" in with_replies
    assert "in your first response after it arrives, reply with `eta_min`" in with_replies
    without = interactive_prompt(make_config(interactive={}), "/w")
    assert "Replying to the user" not in without and "- `reply`" not in without


# --- the session -------------------------------------------------------------------------------------


FAST = {"interactive": {"wall_clock_sec": 4.0, "interval_sec": 0.5, "max_hints": 2, "replies": True,
                        "questions_per_interval": 1, "urgent_every": 1},
        "budget": {"orchestrator_steps": 40}, "topology": "single"}


def req_session(tmp_path, scripts, **overrides):
    """One session with replies in ``tmp_path/ep``: bugs #1 (0 s) and #3 (0.5 s, urgent), questions #2
    (0.25 s) and #4 (0.75 s) -> (exit, records, factory, hints)."""
    cfg = make_config(**merge(FAST, overrides))
    task = make_task(tmp_path, 2)
    write_questions(tmp_path / "hints", "task-1", ORCH, questions(4))
    hints = schedule(cfg.interactive, task, "task-1", tmp_path / "hints")
    work = tmp_path / "work"
    (work / "src").mkdir(parents=True, exist_ok=True)
    f = FakeFactory(scripts)
    env = LocalShellEnvironment(os.path.realpath(work))
    rec = EpisodeRecorder(tmp_path / "ep", cfg, task_name="task-1")
    try:
        exit_reason = InteractiveOrchestrator(cfg, env, rec, env.workdir, hints, f).run("Fix every bug.")
    finally:
        env.close()
    return exit_reason, assert_consistent(tmp_path / "ep"), f, hints


def replying():
    """Step 1: replies to #1 (an estimate, then "#1" with a bad estimate, then a negative one, then
    1.0 with an unreadable done) and to #2 before it arrived. Later: answers each question, says
    each new bug done (to 3.0), and once replies to #99; otherwise waits."""
    state = {"unknown": False}

    def orch(system, messages, tools):
        if sum(1 for m in messages if m.role == "assistant") == 0:
            return Reply("", [tc("reply", to=1, text="On it.", eta_min=5), tc("reply", to=2, text="too early"),
                              tc("reply", to="#1", text="Update.", eta_min="soon"),
                              tc("reply", to=1, text="Again.", eta_min=-3), tc("reply", to=1, text="  "),
                              tc("reply", to=1.0, text="Float.", done="maybe")])
        last = messages[-1]
        calls = []
        if last.role == "user":
            for i in re.findall(r"Question #(\d+):", last.content):
                calls.append(tc("reply", to=int(i), text=f"Answer to #{i}."))
            for i in re.findall(r"Request #(\d+):", last.content):
                calls.append(tc("reply", to=float(i), text="Fixed.", eta_min=0.5, done="true"))
            if calls and not state["unknown"]:
                state["unknown"] = True
                calls.append(tc("reply", to=99, text="?"))
        return Reply("", calls or [tc("wait")])

    return {ORCH: orch}


def test_session_with_replies_records_replies_and_messages(tmp_path):
    exit_reason, r, f, hints = req_session(tmp_path, replying())
    assert exit_reason == "idle"
    first = f[ORCH].requests[0]
    assert first["messages"][0].content.endswith("every rule above still applies.\n\nRequest #1: a bug.\n\nHint: "
                                                 f"{hints[0].text}")
    assert "reply" in first["tools"] and "## Replying to the user" in first["system"]
    users = [m["content"] for m in r["transcript"] if m["role"] == "orchestrator" and m["msg_role"] == "user"]
    assert any(f"Message from the user:\nQuestion #2: {hints[1].question.question}" in u for u in users)
    assert any("Message from the user:\nRequest #3: another bug, and this one is urgent" in u for u in users)
    assert any(f"Question #4: {hints[3].question.question}" in u for u in users)

    inbox = [x for x in r["inbox"] if x["kind"] != "report"]
    assert [(x["msg_id"], x["kind"], x["hint_index"], x["urgent"]) for x in inbox] == [
        (1, "hint", 0, False), (2, "question", 0, False), (3, "hint", 1, True), (4, "question", 1, False)]
    assert all(x["t_delivered"] is not None for x in inbox)
    q = inbox[1]
    assert (q["subtask_id"], q["target_files"], q["f2p"]) == (None, None, None)
    assert (q["question_id"], q["question"], q["reference"]) == (hints[1].question.id, hints[1].question.question,
                                                                 hints[1].question.answer)
    assert inbox[0]["subtask_id"] == hints[0].subtask.id and inbox[0]["question_id"] is None

    reps = r["replies"]
    assert [(x["to"], x["kind"], x["eta_min"], x["done"]) for x in reps] == [
        (1, "bug", 5.0, False), (1, "bug", None, False), (1, "bug", None, False),  # "#1"; "soon" and -3 dropped
        (1, "bug", None, False),  # 1.0; done "maybe" unreadable
        (2, "question", None, False), (3, "bug", 0.5, True), (4, "question", None, False)]  # 3.0
    assert [x["text"] for x in reps] == ["On it.", "Update.", "Again.", "Float.", "Answer to #2.", "Fixed.",
                                         "Answer to #4."]
    assert reps[0]["subtask_id"] == hints[0].subtask.id and reps[0]["question_id"] is None
    assert reps[4]["question_id"] == hints[1].question.id and reps[4]["subtask_id"] is None
    assert reps[5]["hint_index"] == 1 and all(x["step"] >= 1 for x in reps)
    assert all(type(x["to"]) is int for x in reps)
    assert reps == sorted(reps, key=lambda x: x["t"])

    results = [x for m in f[ORCH].requests[-1]["messages"] if m.role == "tool" for x in m.tool_results]
    early = next(x for x in results if "must be the id of a message you received" in x.content)
    assert early.is_error and "you received (#1)" in early.content  # #2 had not arrived yet
    assert any(x.is_error and "must be the id" in x.content and "(#1, #2" in x.content for x in results)  # #99
    assert any(x.is_error and "`text` must be a non-empty message" in x.content for x in results)
    sent = [x.content.split("\n")[0] for x in results if x.content.startswith("[sent to the user, re #")]
    assert len(sent) == 7 and not any(x.is_error for x in results if x.content.startswith("[sent"))
    # unusable eta_min / done are sent without them, and the agent is told
    assert sent[:4] == ["[sent to the user, re #1]",
                        "[sent to the user, re #1; eta_min ignored: expected a number of minutes >= 0]",
                        "[sent to the user, re #1; eta_min ignored: expected a number of minutes >= 0]",
                        "[sent to the user, re #1; done ignored: expected true or false]"]
    assert "[sent to the user, re #3]" in sent  # eta_min 0.5 and done "true" are usable: no note
    assert "[sent to the user, re #2; taken as your answer to this question]" in sent
    assert "[sent to the user, re #4; taken as your answer to this question]" in sent
    assert sum(1 for x in r["tools"] if x["name"] == "reply") == 10
    ep = r["episode"]
    assert (ep["n_hints"], ep["n_hints_delivered"], ep["n_questions"], ep["n_replies"]) == (2, 2, 2, 7)


@pytest.mark.parametrize("raw, want", [(3, 3), (3.0, 3), ("3", 3), ("#3", 3), (" #12 ", 12), (3.5, None), (True, None),
                                       (False, None), ("three", None), ("#", None), ("", None), (None, None),
                                       ("\u0663", None), ([3], None), ("-3", None), ("123456789", 123456789),
                                       ("1234567890", None), ("#99999999999999999999", None)])
def test_reply_message_id(raw, want):
    assert _message_id(raw) == want


@pytest.mark.parametrize("raw, want", [(None, (None, True)), (5, (5.0, True)), ("2.5", (2.5, True)), (0, (0.0, True)),
                                       (-3, (None, False)), ("soon", (None, False)), (True, (None, False)),
                                       (float("nan"), (None, False)), (float("inf"), (None, False)), (1e6, (None, False)),
                                       ([1], (None, False)), (10 ** 400, (None, False))])
def test_reply_minutes(raw, want):
    assert _minutes(raw) == want


@pytest.mark.parametrize("raw, want", [(None, (False, True)), (True, (True, True)), (False, (False, True)),
                                       ("true", (True, True)), (" TRUE ", (True, True)), ("false", (False, True)),
                                       ("yes", (True, True)), ("no", (False, True)), (1, (True, True)),
                                       (0, (False, True)), (1.0, (True, True)), ("maybe", (False, False)),
                                       (2, (False, False)), ([True], (False, False))])
def test_reply_done_flag(raw, want):
    assert _flag(raw) == want


def test_reply_notes_only_a_questions_first_reply_as_its_answer(tmp_path):
    """The result of the first reply to a question says it is taken as the answer; a later reply to
    the same question (in the same step or a later one) and a reply to a bug say nothing of it."""
    later = {"done": False}

    def orch(system, messages, tools):
        last = messages[-1]
        if last.role == "user" and "Question #2:" in last.content:
            return Reply("", [tc("reply", to=2, text="Answer."), tc("reply", to="#2", text="More."),
                              tc("reply", to=1, text="On it.", eta_min=1)])
        if not later["done"] and any(m.role == "user" and "Question #2:" in m.content for m in messages):
            later["done"] = True
            return Reply("", [tc("reply", to=2, text="Even more.")])
        return Reply("", [tc("wait")])

    _, r, f, _ = req_session(tmp_path, {ORCH: orch})
    results = [x.content.split("\n")[0] for m in f[ORCH].requests[-1]["messages"] if m.role == "tool"
               for x in m.tool_results if x.content.startswith("[sent to the user")]
    assert results == ["[sent to the user, re #2; taken as your answer to this question]",
                       "[sent to the user, re #2]", "[sent to the user, re #1]", "[sent to the user, re #2]"]
    assert [(x["to"], x["text"]) for x in r["replies"]] == [(2, "Answer."), (2, "More."), (1, "On it."),
                                                            (2, "Even more.")]


NEEDS_ETA = ("[error] a reply to a bug (#{n}) needs eta_min (your estimate, in minutes from now, of when it will be "
             "fixed) or done: true; nothing was sent")


def test_require_eta_refuses_bug_replies_without_an_estimate_or_done(tmp_path):
    """With require_eta: a reply to a bug without a usable eta_min and without done: true is an
    error and is not sent (no record, no answer); replies to status checks and questions are not
    affected; the system prompt and the tools are the same. Stream: bugs #1 and #4, status checks #2
    (naming #1) and #5 (naming #1, #4), questions #3 and #6."""
    state = {"first": True}

    def orch(system, messages, tools):
        if state["first"]:
            state["first"] = False
            return Reply("", [tc("reply", to=1, text="On it."), tc("reply", to=1, text="Soon.", eta_min="soon"),
                              tc("reply", to=1, text="No.", done=False), tc("reply", to=1, text="?", done="maybe"),
                              tc("reply", to=1, text="Neg.", eta_min=-3), tc("reply", to=1, text="Five.", eta_min=5),
                              tc("reply", to=1, text="Done.", done=True, eta_min="soon"),
                              tc("reply", to="#1", text="Zero.", eta_min=0)])
        last, calls = messages[-1], []
        if last.role == "user":
            for i in re.findall(r"(?:Status check|Question) #(\d+):", last.content):
                calls.append(tc("reply", to=int(i), text=f"Re #{i}."))
            for i in re.findall(r"Request #(\d+):", last.content):
                calls += [tc("reply", to=int(i), text="Looking."), tc("reply", to=int(i), text="Fixed.", done="yes")]
        return Reply("", calls or [tc("wait")])

    exit_reason, r, f, hints = req_session(tmp_path, {ORCH: orch}, interactive={"require_eta": True, "status_every": 1})
    assert exit_reason == "idle"
    assert [(h.msg_id, h.kind, h.text) for h in hints if h.kind == "status"] == [(2, "status", "#1"),
                                                                                (5, "status", "#1, #4")]
    users = "\n".join(m["content"] for m in r["transcript"] if m["role"] == "orchestrator" and m["msg_role"] == "user")
    assert "Status check #2: how long until each of your bug requests so far (#1) is fixed?" in users
    assert "Status check #5: how long until each of your bug requests so far (#1, #4) is fixed?" in users
    assert [(x["to"], x["kind"], x["eta_min"], x["done"], x["text"]) for x in r["replies"]] == [
        (1, "bug", 5.0, False, "Five."), (1, "bug", None, True, "Done."), (1, "bug", 0.0, False, "Zero."),
        (2, "status", None, False, "Re #2."), (3, "question", None, False, "Re #3."), (4, "bug", None, True, "Fixed."),
        (5, "status", None, False, "Re #5."), (6, "question", None, False, "Re #6.")]
    results = [x for m in f[ORCH].requests[-1]["messages"] if m.role == "tool" for x in m.tool_results]
    lines = [x.content.split("\n")[0] for x in results]  # the step's last result also has the step note
    assert [x for x in lines if "needs eta_min" in x] == [NEEDS_ETA.format(n=1)] * 5 + [NEEDS_ETA.format(n=4)]
    assert all(x.is_error for x in results if "needs eta_min" in x.content)
    assert "[sent to the user, re #1; eta_min ignored: expected a number of minutes >= 0]" in lines  # done carries it
    assert "[sent to the user, re #3; taken as your answer to this question]" in lines
    tools = [x for x in r["tools"] if x["name"] == "reply"]
    assert len(tools) == 14 and sum(x["is_error"] for x in tools) == 6
    assert r["episode"]["n_replies"] == 8
    # the rule is only in the tool's results: the system prompt and the tool specs do not change
    cfg = make_config(**merge(FAST, {"interactive": {"status_every": 1}}))
    assert f[ORCH].requests[0]["system"] == interactive_prompt(cfg, str(Path(tmp_path / "work").resolve()))
    assert interactive_prompt(make_config(interactive={**REQ, "require_eta": True}), "/w") == interactive_prompt(
        make_config(interactive=REQ), "/w")


def test_reply_is_not_a_tool_without_replies(tmp_path):
    from test_interactive import session
    script = [Reply("", [tc("reply", to=1, text="x")]), Reply("", [tc("wait")])]
    _, r, f, _, _ = session(tmp_path, {ORCH: script}, n_hints=1, topology="single")
    assert "reply" not in f[ORCH].requests[0]["tools"] and r["replies"] == []
    res = f[ORCH].requests[1]["messages"][-1].tool_results[0]
    assert res.is_error and "unknown tool 'reply'" in res.content
    assert r["inbox"][0]["msg_id"] is None and r["episode"]["n_questions"] == 0


def test_undelivered_messages_cannot_be_replied_to_and_analysis_of_a_session(tmp_path):
    """The deadline cuts the session after #2: #3 and #4 are recorded undelivered; analyze writes
    messages.csv and requests.csv from the real records."""
    script = [Reply("", [tc("bash", command="sleep 0.35")]), Reply("", [tc("reply", to=2, text="Answer."),
                                                                       tc("reply", to=3, text="early")]),
              Reply("", [tc("bash", command="sleep 30")])]
    exit_reason, r, f, hints = req_session(tmp_path, {ORCH: script}, interactive={"wall_clock_sec": 0.8})
    assert exit_reason == "deadline"
    assert [(x["msg_id"], x["t_delivered"] is None) for x in r["inbox"]] == [(1, False), (2, False), (3, True),
                                                                             (4, True)]
    assert [x["to"] for x in r["replies"]] == [2]
    err = f[ORCH].requests[2]["messages"][-1].tool_results[1]
    assert err.is_error and "you received (#1, #2)" in err.content
    d = trial_dir(tmp_path / "jobs" / "rq", "rq__r1__solo", tmp_path / "ep", {hints[0].subtask.id: True,
                                                                               hints[2].subtask.id: False})
    (d / "agent" / "answers.json").write_text(json.dumps({"answers": {"2": {"correct": True, "why": "same"}}}))
    out = tmp_path / "analysis"
    assert analyze([str(tmp_path / "jobs" / "rq"), "--out", str(out)]) == 0
    msgs = pd.read_csv(out / "messages.csv")
    assert list(msgs["msg_id"]) == [1, 2, 3, 4] and list(msgs["kind"]) == ["bug", "question", "bug", "question"]
    assert msgs["reply_sec"].notna().tolist() == [False, True, False, False]
    assert msgs["correct"].iloc[1] == True and pd.isna(msgs["correct"].iloc[3])  # noqa: E712; #4 never answered: no verdict
    assert list(pd.read_csv(out / "hints.csv")["urgent"]) == [False, True]  # bugs only, with the urgent flag
    req = pd.read_csv(out / "requests.csv").iloc[0]
    assert (req["condition"], req["n_questions"], req["n_bugs"], req["n_urgent"]) == ("solo", 2, 2, 1)
    assert (req["answered_frac"], req["correct_of_answered"], req["correct_of_asked"], req["fixed_frac"]) == (
        0.5, 1.0, 0.5, 0.5)
    assert req["n_graded_answers"] == 1
    assert pd.isna(req["eta_given_frac"]) or req["eta_given_frac"] == 0.0


# --- analysis ----------------------------------------------------------------------------------------


T0 = 1000.0


def msg(mid, kind, idx, t, sub=None, urgent=False, delivered=True, question=None):
    return {"msg_id": mid, "kind": kind, "hint_index": idx, "t_ready": T0 + t,
            "t_delivered": T0 + t + 1 if delivered else None, "subtask_id": sub, "urgent": urgent,
            "question_id": f"q{mid}" if kind == "question" else None, "question": question,
            "reference": "ref" if kind == "question" else None}


def rep(t, to, text="x", eta=None, done=False):
    return {"t": T0 + t, "to": to, "text": text, "eta_min": eta, "done": done}


def synthetic_trial(tmp_path: Path, inbox, replies, verdicts, answers=None, t_end=600.0, replies_cfg=True,
                    visible_ok=True, exit_reason=None) -> Trial:
    d = tmp_path / "trial"
    (d / "agent").mkdir(parents=True)
    (d / "verifier").mkdir()
    (d / "verifier" / "eval.json").write_text(json.dumps({"visible_ok": visible_ok, "subtasks": [
        {"subtask_id": k, "resolved": v} for k, v in verdicts.items()]}))
    if answers is not None:
        (d / "agent" / "answers.json").write_text(json.dumps({"judge_model": "j", "answers": answers}))
    ep = {"config": {"interactive": {"replies": replies_cfg}}, "session_t0": T0,
          "t_end": None if t_end is None else T0 + t_end}
    if exit_reason is not None:
        ep["exit_reason"] = exit_reason
    return Trial(d, "s", 1, "c", None, ep, {"inbox": inbox, "replies": replies})


def scenario(tmp_path, **kw):
    inbox = [msg(1, "hint", 0, 0, "b0"), msg(2, "question", 0, 80, question="Q2?"), msg(3, "hint", 1, 240, "b1"),
             msg(4, "status", 0, 360), msg(5, "question", 1, 400, question="Q5?"),
             msg(6, "hint", 2, 480, "b2", urgent=True), msg(7, "hint", 3, 500, "b3")]
    replies = [rep(10, 1, eta=2), rep(90, 2, "A2"), rep(200, 1, done=True), rep(250, 3, eta=1),
               rep(375, 3, eta=10), rep(490, 6, eta=1), rep(510, 7, eta=30), rep(520, 6, done=True)]
    return synthetic_trial(tmp_path, inbox, list(reversed(replies)),  # unsorted on disk: sorted by time
                           {"b0": True, "b1": False, "b2": True}, {"2": {"correct": True}}, **kw)


def test_request_rows(tmp_path):
    rows = {r["msg_id"]: r for r in request_rows(scenario(tmp_path), {"condition": "c", "trial_name": "t"}, True)}
    assert list(rows) == [1, 2, 3, 4, 5, 6, 7]
    assert [rows[i]["kind"] for i in rows] == ["bug", "question", "bug", "status", "question", "bug", "bug"]
    b0, q2, b1, s4, q5, b2, b3 = (rows[i] for i in range(1, 8))
    assert (b0["t_ready_sec"], b0["delivery_sec"], b0["reply_sec"], b0["n_replies"]) == (0, 1, 10, 2)
    # b0: estimate 2 min at 10 s (due 130 s), done at 200 s: 190 s for 120 predicted, late
    assert (b0["eta_sec"], b0["eta_min"], b0["done_sec"], b0["n_estimates"]) == (10, 2, 200, 1)
    assert b0["eta_log2_err"] == pytest.approx(math.log2(190 / 120)) and b0["on_time"] is False
    assert b0["eta_total_log2_err"] == pytest.approx(math.log2(200 / 130))  # from the bug's arrival: 200 s for 130
    assert (b0["fixed"], b0["claim_ok"], b0["urgent_first"]) == (True, True, None)
    # questions: the first reply is the answer; #5 never answered has no verdict (None, not False)
    assert (q2["reply_sec"], q2["answer"], q2["correct"], q2["question"], q2["reference"]) == (10, "A2", True, "Q2?", "ref")
    assert (q5["reply_sec"], q5["answer"], q5["correct"]) == (None, None, None)
    # b1: estimate 1 min at 250 s, never said done, the session ran past 310 s: late (+inf); not a claim
    assert (b1["eta_sec"], b1["eta_min"], b1["n_estimates"], b1["done_sec"]) == (10, 1, 2, None)
    assert (b1["on_time"], b1["eta_log2_err"], b1["fixed"], b1["claim_ok"]) == (False, math.inf, False, None)
    assert b1["eta_total_log2_err"] == math.inf
    # the status check: the first reply of any kind after it (#3's update at 375 s)
    assert s4["reply_sec"] == 15 and s4["kind"] == "status" and "eta_sec" not in s4
    # b2 urgent: done at 520 s, before b1 (open, never done); b0 was done before b2 arrived
    assert b2["urgent"] and b2["urgent_first"] == 1.0 and b2["on_time"] is True
    assert b2["eta_log2_err"] == pytest.approx(-1.0)  # 30 s for 60 predicted
    assert b2["eta_total_log2_err"] == pytest.approx(math.log2(40 / 70))  # sent at 480 s, due at 550 s, done at 520 s
    # b3: a 30 min estimate the session ended before (no exit reason: cut short): censored; no verdict
    # in a valid trial: unfixed
    assert (b3["on_time"], b3["eta_log2_err"], b3["fixed"], b3["claim_ok"], b3["urgent"]) == (
        None, None, False, None, False)
    assert b3["eta_total_log2_err"] is None  # censored too
    assert "n_eta_updates" not in b0 and "correct_frac" not in q2


def test_request_rows_urgency_censoring_and_validity(tmp_path):
    inbox = [msg(1, "hint", 0, 0, "b0"), msg(2, "hint", 1, 100, "b1", urgent=True),
             msg(3, "hint", 2, 200, "b2", urgent=True), msg(4, "hint", 3, 300, "b3", urgent=True)]
    replies = [rep(150, 2, done=True), rep(250, 1, eta=1), rep(260, 1, done=True), rep(280, 3, done=True),
               rep(300, 4, eta=0.5)]
    t = synthetic_trial(tmp_path, inbox, replies, {"b0": True}, t_end=None)
    rows = {r["msg_id"]: r for r in request_rows(t, {}, True)}
    assert rows[2]["urgent_first"] == 1.0  # done at 150 s, before b0 (260 s)
    assert rows[3]["urgent_first"] == 0.0  # done at 280 s, after b0; b1 was done before it was sent
    assert rows[4]["urgent_first"] is None  # nothing open when it was sent
    assert rows[1]["on_time"] is True and rows[1]["done_sec"] == 260 and rows[1]["eta_log2_err"] == -1.0  # 10 s: 30 s floor
    # no t_end: the session ends at the last event (300 s), before b3's due time (330 s): censored
    assert rows[4]["on_time"] is None
    late = synthetic_trial(tmp_path / "late", inbox, replies, {"b0": True}, t_end=331.0)
    late4 = {r["msg_id"]: r for r in request_rows(late, {}, True)}[4]
    assert (late4["on_time"], late4["eta_log2_err"]) == (False, math.inf)
    assert rows[2]["claim_ok"] is False and rows[1]["claim_ok"] is True
    invalid = {r["msg_id"]: r for r in request_rows(t, {}, False)}
    assert invalid[3]["fixed"] is None and invalid[3]["claim_ok"] is None  # unknown in an invalid trial
    broken = synthetic_trial(tmp_path / "b", inbox, replies, {"b0": True}, visible_ok=False)
    assert {r["msg_id"]: r["fixed"] for r in request_rows(broken, {}, True)}[1] is False  # visible tests broke
    assert request_rows(synthetic_trial(tmp_path / "c", inbox, replies, {}, replies_cfg=False), {}, True) == []
    assert request_rows(synthetic_trial(tmp_path / "d", [], [], {}), {}, True) == []
    no_answers = synthetic_trial(tmp_path / "e", [msg(1, "question", 0, 0, question="Q?")], [rep(5, 1, "A")], {})
    assert request_rows(no_answers, {}, True)[0]["correct"] is None  # answered, not graded yet


def test_request_rows_estimate_is_the_first_before_done(tmp_path):
    """The estimate is the first one sent before the done reply: an eta_min on the done reply itself
    or after it is not an estimate."""
    inbox = [msg(1, "hint", 0, 0, "b0"), msg(2, "hint", 1, 0, "b1"), msg(3, "hint", 2, 0, "b2")]
    replies = [rep(5, 1, "looking"), rep(10, 1, eta=4, done=True), rep(20, 1, eta=3),
               rep(10, 2, eta=1), rep(40, 2, eta=2), rep(100, 2, done=True), rep(130, 2, eta=5),
               rep(50, 3, done=True), rep(60, 3, eta=1)]
    rows = {r["msg_id"]: r for r in request_rows(synthetic_trial(tmp_path, inbox, replies, {"b0": True}), {}, True)}
    b0, b1, b2 = rows[1], rows[2], rows[3]
    assert (b0["reply_sec"], b0["done_sec"], b0["eta_sec"], b0["eta_min"], b0["n_estimates"]) == (5, 10, None, None, 0)
    assert (b0["eta_log2_err"], b0["eta_total_log2_err"], b0["on_time"], b0["claim_ok"]) == (None, None, None, True)
    # b1: estimates at 10 s (1 min) and 40 s, done at 100 s: 90 s for 60 predicted; the 130 s one is after done
    assert (b1["eta_sec"], b1["eta_min"], b1["n_estimates"], b1["done_sec"]) == (10, 1, 2, 100)
    assert b1["eta_log2_err"] == pytest.approx(math.log2(1.5)) and b1["on_time"] is False
    assert b1["eta_total_log2_err"] == pytest.approx(math.log2(100 / 70))
    assert (b2["eta_sec"], b2["n_estimates"], b2["eta_log2_err"], b2["on_time"]) == (None, 0, None, None)


@pytest.mark.parametrize("exit_reason, t_end, want", [
    (None, 300.0, (None, None)),            # no exit reason recorded: treated as cut short
    ("deadline", 300.0, (None, None)),      # the deadline came before the due time: censored
    ("cancelled", 300.0, (None, None)),
    ("idle", 300.0, (math.inf, False)),     # the agent stopped with the bug open: it gave up, late
    ("max_steps", 300.0, (math.inf, False)),
    ("error", 300.0, (math.inf, False)),
    ("deadline", 700.0, (math.inf, False)),  # past the due time (610 s) without done: late however it ended
    ("idle", 700.0, (math.inf, False)),
])
def test_request_rows_never_done_bug_is_late_unless_cut_short(tmp_path, exit_reason, t_end, want):
    inbox = [msg(1, "hint", 0, 0, "b0")]
    t = synthetic_trial(tmp_path, inbox, [rep(10, 1, eta=10)], {"b0": False}, t_end=t_end, exit_reason=exit_reason)
    row = request_rows(t, {}, True)[0]
    assert (row["eta_log2_err"], row["on_time"]) == want and row["done_sec"] is None
    assert row["eta_total_log2_err"] == want[0]  # censored or late from the arrival alike


def test_request_rows_estimate_is_also_scored_from_the_bugs_arrival(tmp_path):
    """eta_total_log2_err scores the prediction against the whole wait from the bug's arrival: a late
    estimate's miss on its short horizon is a large ratio there and a small one here; both floor at 30 s."""
    inbox = [msg(1, "hint", 0, 0, "b0"), msg(2, "hint", 1, 0, "b1"), msg(3, "hint", 2, 100, "b2")]
    replies = [rep(10, 1, eta=1), rep(570, 1, eta=1), rep(600, 1, done=True),  # early: 1 min, done at 600 s
               rep(540, 2, eta=2), rep(600, 2, done=True),  # late: 2 min at 540 s, done 60 s later
               rep(110, 3, eta=1), rep(170, 3, done=True)]  # sent at 100 s: exactly right
    rows = {r["msg_id"]: r for r in request_rows(synthetic_trial(tmp_path, inbox, replies, {}, t_end=700.0), {}, True)}
    assert rows[1]["eta_log2_err"] == pytest.approx(math.log2(590 / 60))
    assert rows[1]["eta_total_log2_err"] == pytest.approx(math.log2(600 / 70))
    assert rows[2]["eta_log2_err"] == pytest.approx(-1.0)  # 60 s for 120
    assert rows[2]["eta_total_log2_err"] == pytest.approx(math.log2(600 / 660))
    assert rows[3]["eta_log2_err"] == pytest.approx(0.0) and rows[3]["eta_total_log2_err"] == pytest.approx(0.0)
    quick = synthetic_trial(tmp_path / "q", [msg(1, "hint", 0, 0, "b0")], [rep(5, 1, eta=0), rep(10, 1, done=True)], {})
    row = request_rows(quick, {}, True)[0]
    assert (row["eta_log2_err"], row["eta_total_log2_err"]) == (0.0, 0.0)  # 5 s for 0, 10 s for 5: both floored


def test_request_rows_status_counts_replies_after_delivery(tmp_path):
    """A status check's reply is the first reply of any kind after the check was delivered: one sent
    while it waited undelivered does not answer it, and an undelivered check has none."""
    status = msg(2, "status", 0, 100)
    status["t_delivered"] = T0 + 150
    inbox = [msg(1, "hint", 0, 0, "b0"), status, msg(3, "status", 1, 200, delivered=False)]
    replies = [rep(120, 1, eta=5), rep(160, 1, eta=4), rep(250, 1, eta=3)]
    rows = {r["msg_id"]: r for r in request_rows(synthetic_trial(tmp_path, inbox, replies, {}), {}, True)}
    assert (rows[2]["delivery_sec"], rows[2]["reply_sec"], rows[2]["n_replies"]) == (50, 60, 0)
    assert (rows[3]["delivery_sec"], rows[3]["reply_sec"]) == (None, None)


def test_request_table_correct_of_asked(tmp_path):
    """correct_of_answered is over graded answers; correct_of_asked over every question asked, and
    NaN while an answered question is still ungraded (it is not known yet)."""
    inbox = [msg(1, "question", 0, 0, question="Q1?"), msg(2, "question", 1, 10, question="Q2?"),
             msg(3, "question", 2, 20, question="Q3?")]
    replies = [rep(5, 1, "A1"), rep(15, 2, "A2")]  # #3 never answered
    keys = {"condition": "c", "trial_name": "t"}
    ungraded = request_rows(synthetic_trial(tmp_path / "a", inbox, replies, {}, {"1": {"correct": True}}), keys, True)
    assert [r["correct"] for r in ungraded] == [True, None, None]
    c = request_table(pd.DataFrame(ungraded)).iloc[0]
    assert (c["correct_of_answered"], c["n_graded_answers"]) == (1.0, 1) and pd.isna(c["correct_of_asked"])
    graded = request_rows(synthetic_trial(tmp_path / "b", inbox, replies, {}, {"1": {"correct": True},
                                                                               "2": {"correct": False}}), keys, True)
    c = request_table(pd.DataFrame(graded)).iloc[0]
    assert (c["correct_of_answered"], c["n_graded_answers"]) == (0.5, 2)
    assert c["correct_of_asked"] == pytest.approx(1 / 3)
    # no answers.json yet: every answered question ungraded
    none = request_table(pd.DataFrame(request_rows(synthetic_trial(tmp_path / "c", inbox, replies, {}), keys, True)))
    assert pd.isna(none.iloc[0]["correct_of_asked"]) and pd.isna(none.iloc[0]["correct_of_answered"])
    # nothing answered: nothing to grade, 0 of 3 asked
    silent = request_table(pd.DataFrame(request_rows(synthetic_trial(tmp_path / "d", inbox, [], {}), keys, True)))
    assert silent.iloc[0]["correct_of_asked"] == 0.0 and pd.isna(silent.iloc[0]["correct_of_answered"])


def test_request_table_never_done_estimates_make_an_infinite_median(tmp_path):
    inbox = [msg(1, "hint", 0, 0, "b0"), msg(2, "hint", 1, 0, "b1")]
    t = synthetic_trial(tmp_path, inbox, [rep(10, 1, eta=1), rep(10, 2, eta=1)], {}, exit_reason="idle")
    c = request_table(pd.DataFrame(request_rows(t, {"condition": "c", "trial_name": "t"}, True))).iloc[0]
    assert (c["n_eta_never_done"], c["eta_abs_log2_median"], c["eta_log2_median"], c["on_time_frac"]) == (
        2, math.inf, math.inf, 0.0)
    assert c["eta_total_abs_log2_median"] == math.inf


def test_request_table_without_a_usable_estimate(tmp_path):
    """A condition whose bugs have no estimate (every eta_log2_err None, an object column) gets NaN
    medians and no never-done count, not a crash."""
    inbox = [msg(1, "hint", 0, 0, "b0"), msg(2, "hint", 1, 0, "b1"), msg(3, "question", 0, 5, question="Q?")]
    t = synthetic_trial(tmp_path, inbox, [rep(10, 1, "looking"), rep(20, 2, done=True), rep(30, 3, "A")], {"b0": True})
    rows = pd.DataFrame(request_rows(t, {"condition": "c", "trial_name": "t"}, True))
    assert rows["eta_log2_err"].isna().all() and rows["eta_total_log2_err"].isna().all()
    c = request_table(rows).iloc[0]
    for col in ("eta_abs_log2_median", "eta_log2_median", "eta_total_abs_log2_median", "on_time_frac",
                "eta_min_median"):
        assert math.isnan(c[col]), col
    assert c["n_eta_never_done"] == 0 and c["n_bugs"] == 2
    bare = request_table(rows.drop(columns=["eta_log2_err", "eta_total_log2_err"])).iloc[0]
    assert math.isnan(bare["eta_total_abs_log2_median"]) and bare["n_eta_never_done"] == 0


def test_request_table(tmp_path):
    rows = pd.DataFrame(request_rows(scenario(tmp_path), {"condition": "c", "trial_name": "t"}, True))
    c = request_table(rows).iloc[0]
    assert (c["condition"], c["n_episodes"], c["n_questions"], c["n_bugs"], c["n_status"], c["n_urgent"]) == (
        "c", 1, 2, 4, 1, 1)
    assert (c["answered_frac"], c["answered_60s"], c["answered_180s"]) == (0.5, 0.5, 0.5)
    # 1 of 1 answered question correct; 1 of 2 asked
    assert (c["correct_of_answered"], c["correct_of_asked"], c["n_graded_answers"]) == (1.0, 0.5, 1)
    assert "correct_frac" not in c and pd.isna(c["answer_median_sec"])  # [10, never]: infinite median
    assert (c["fixed_frac"], c["eta_given_frac"], c["done_claimed_frac"], c["claim_precision"]) == (0.5, 1.0, 0.5, 1.0)
    assert c["on_time_frac"] == pytest.approx(1 / 3)  # [late, late, on time]; b3 censored
    # errors [log2(190/120), +inf (b1 never done), -1], b3 censored: the never-done bug counts
    assert c["n_eta_never_done"] == 1
    assert c["eta_abs_log2_median"] == pytest.approx(1.0)  # median of [0.66, inf, 1]
    assert c["eta_log2_median"] == pytest.approx(math.log2(190 / 120))  # median of [-1, 0.66, inf]
    # from each bug's arrival: [log2(200/130) = 0.62, +inf, |log2(40/70)| = 0.81]
    assert c["eta_total_abs_log2_median"] == pytest.approx(math.log2(70 / 40))
    assert (c["first_reply_median_sec"], c["eta_median_sec"], c["eta_min_median"]) == (10, 10, 1.5)
    assert (c["status_reply_median_sec"], c["urgent_first_frac"]) == (15, 1.0)
    rows["valid"] = False
    assert request_table(rows).empty and request_table(pd.DataFrame()).empty


# --- thinking before answering and the event clock --------------------------------------------------


def call(cid, t_start, t_end, first=None, end=None, role="orchestrator", error=None, pause=0.0, tokens=0, lines=0,
         key=True):
    """An LLM call record (times after T0); ``end``: when its reasoning ended (None: no reasoning); without ``key``
    written before t_reasoning_end existed."""
    c = {"call_id": cid, "role": role, "agent_id": "orchestrator" if role == "orchestrator" else "sub-1",
         "t_start": T0 + t_start, "t_end": T0 + t_end, "t_first_chunk": None if first is None else T0 + first,
         "error": error, "reasoning_tokens": tokens, "stamp_pause_sec": pause, "n_event_lines": lines}
    if key:
        c["t_reasoning_end"] = None if end is None else T0 + end
    return c


def thinking_trial(tmp_path, q2_end=126.0, q4_end=310.0, key=True, calls=True):
    """Bug #1 (delivered 1 s), question #2 (81 s; answered by the reply tool at 130 s, step 5), status check #3
    (201 s; first reply after it 240 s, step 7), question #4 (301 s; answered as text at 330 s, step 9), question #5
    never answered; the orchestrator calls around them."""
    inbox = [msg(1, "hint", 0, 0, "b0"), msg(2, "question", 0, 80, question="Q2?"), msg(3, "status", 0, 200),
             msg(4, "question", 1, 300, question="Q4?"), msg(5, "question", 2, 500, question="Q5?")]
    replies = [{**rep(50, 1, eta=5), "step": 2}, {**rep(130, 2, "A2"), "step": 5, "via": "tool"},
               {**rep(240, 1, eta=3), "step": 7}, {**rep(330, 4, "A4"), "step": 9, "via": "text"}]
    t = synthetic_trial(tmp_path, inbox, replies, {}, t_end=1800.0)
    recs = [call("c1", 2, 49, 3, 13, key=key),
            call("before", 75, 84, 76, 80, key=key),  # started before #2's delivery: could not see it
            call("c3", 82, 95, 83, 90, pause=2.0, tokens=100, lines=3, key=key),
            call("c4", 100, 110, 101, None, lines=2, key=key),  # no reasoning: 0
            call("cut", 111, 112, 111.5, 112, error="interrupted", key=key),
            call("sub", 100, 120, 101, 119, role="subagent", key=key),
            call("c5", 115, 129, 116, q2_end, tokens=50, lines=1, key=key),  # the reply tool's call
            call("after", 131, 140, 132, 139, key=key),
            call("c7", 205, 239, 206, 216, key=key),
            call("c9", 302, 330.005, 303, q4_end, key=key)]  # its text reply is recorded just after it
    t.records.update(calls=recs if calls else [], steps=[{"step": n, "call_id": c} for n, c in
                                                         ((2, "c1"), (5, "c5"), (7, "c7"), (9, "c9"))])
    return t


def test_thinking_before_answering(tmp_path):
    """think_sec sums, over the orchestrator calls from a message's delivery to its first reply (not failed), the time
    from the first chunk to the end of the reasoning (none: 0); think_net_sec less the stamp pauses; answer_think_sec
    the reply step's call. Unanswered: None; records without t_reasoning_end: NaN, never 0."""
    keys = {"sweep": "s", "job": "s__r1__manager_owner_cot_event_utc", "condition": "manager_owner_cot_event_utc",
            "task_name": "task-a"}
    rows = {r["msg_id"]: r for r in request_rows(thinking_trial(tmp_path / "a"), {**keys, "trial_name": "a"}, True)}
    q2, q4, q5, s3, b1 = rows[2], rows[4], rows[5], rows[3], rows[1]
    # c3 (7 s, 2 s of stamp pauses), c4 (no reasoning), c5 (10 s); not the call before delivery, the interrupted one,
    # the subagent's or the one after the reply
    assert (q2["think_answered"], q2["think_sec"], q2["think_net_sec"], q2["answer_think_sec"]) == (True, 17, 15, 10)
    assert (q2["think_first_call_sec"], q2["think_n_calls"], q2["think_n_reasoned"]) == (7, 3, 2)
    assert (q2["think_reasoning_tokens"], q2["think_event_lines"]) == (150, 6)
    assert (q4["think_sec"], q4["answer_think_sec"], q4["think_n_calls"]) == (7, 7, 1)  # a text reply's call
    assert (q5["think_answered"], *(q5[c] for c in THINK_COLUMNS)) == (False, *[None] * len(THINK_COLUMNS))
    assert (s3["think_sec"], s3["answer_think_sec"]) == (10, 10)  # to the first reply of any kind after it
    assert (b1["think_sec"], b1["answer_think_sec"], b1["think_n_calls"]) == (10, 10, 1)  # to its first reply
    # recorded before t_reasoning_end existed (2cc5806): unknown, not 0; no calls records: unknown too
    for kw in ({"key": False}, {"calls": False}):
        old = {r["msg_id"]: r for r in request_rows(thinking_trial(tmp_path / next(iter(kw)), **kw), keys, True)}
        assert old[2]["think_answered"] and all(old[2][c] is None for c in THINK_COLUMNS)
        assert all(old[4][c] is None for c in THINK_COLUMNS)
    # levels.csv: the mean per question with its interval (a ratio of sums over sessions), the share with none
    other = thinking_trial(tmp_path / "b", q2_end=120.0, q4_end=None)  # #2: 7 + 0 + 4 s; #4 no reasoning
    msgs = pd.DataFrame([r for name, t in (("a", thinking_trial(tmp_path / "c")), ("b", other))
                         for r in request_rows(t, {**keys, "trial_name": name}, True)])
    eps = pd.DataFrame([{**keys, "trial_name": name, "valid": True} for name in ("a", "b")])
    lv = level_table(eps, msgs, pd.DataFrame(), pd.DataFrame(), [], pd.DataFrame()).iloc[0]
    assert (lv["setting"], lv["q_n"], lv["q_think_n"]) == ("manager_owner (utc event clock)", 6, 4)
    assert lv["q_think_mean_sec"] == pytest.approx((17 + 7 + 11 + 0) / 4)
    assert lv["q_think_mean_sec_lo"] < lv["q_think_mean_sec"] < lv["q_think_mean_sec_hi"]
    assert (lv["q_think_zero_frac"], lv["q_think_median_sec"]) == (0.25, 9.0)
    assert lv["q_think_net_mean_sec"] == pytest.approx((15 + 7 + 9 + 0) / 4) and lv["q_answer_think_median_sec"] == 5.5


def test_event_lines_do_not_acknowledge_a_bug(tmp_path):
    """The event clock's line announcing bug #2 (the first n_event_lines lines of a turn's reasoning) is not the
    agent naming it: the acknowledgement is the later turn whose own reasoning does."""
    inbox = [msg(1, "hint", 0, 0, "b0"), msg(2, "hint", 1, 240, "b1")]
    t = synthetic_trial(tmp_path, inbox, [rep(300, 2, eta=5)], {})
    turns = [(250, "c1", "[4:00 elapsed] message #2 received"),
             (255, "c2", "[4:05 elapsed] wait started\n[4:05 elapsed] wait ended"),
             (260, "c3", "[4:10 elapsed] bash ended\nLooking at #2 now.")]
    (t.dir / "agent" / "transcript.jsonl").write_text("".join(json.dumps(
        {"t": T0 + at, "agent_id": "orchestrator", "role": "orchestrator", "msg_role": "assistant", "call_id": cid,
         "content": "", "reasoning": text, "tool_calls": []}) + "\n" for at, cid, text in turns))
    t.records["calls"] = [call("c1", 245, 250, lines=1), call("c2", 252, 255, lines=2), call("c3", 256, 260, lines=1)]
    b2 = {r["msg_id"]: r for r in request_rows(t, {}, True)}[2]
    assert (b2["reply_sec"], b2["user_reply_sec"]) == (20, 60)
    t.records["calls"] = []  # without the counts every line would be the agent's: the bias the fix removes
    assert {r["msg_id"]: r for r in request_rows(t, {}, True)}[2]["reply_sec"] == 10


# --- questions about the code ------------------------------------------------------------------------


def write(p: Path, size: int) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x" * size)


def test_question_files(tmp_path):
    src = tmp_path / "src"
    # "test" inside a word is not a test file; dir names only count for directories
    ok = ["pkg/core.py", "pkg/sub/types.go", "lib/util.rs", "cmd/main.c", "pkg/latest.py", "pkg/contest.py",
          "pkg/attestation.go", "pkg/docs.py", "pkg/tools.py", "pkg/protest.rs"]
    for f in ok:
        write(src / f, 2000)
    for f in ("pkg/target.py", "tests/conftest.py", "pkg/test_helpers.py", "pkg/tests/x.py", "docs/conf.py",
              "examples/demo.py", "vendor/dep.go", ".github/ci.py", "pkg/README.md", "pkg/core.pyc",
              # SKIP_DIRS at any depth
              "doc/conf.py", "example/e.py", "node_modules/m/index.js", "bench/b.py", "benchmark/b.py",
              "benchmarks/b.py", "pkg/benchmarks/b.go", "script/s.py", "scripts/gen.py", "tools/t.py",
              # directories starting or ending with "test"
              "testing/t.py", "pkg/testutils/h.py", "pkg/testdata/d.go", "src/e2etest/x.py", "pkg/unittest/u.py",
              # test files: test.py, tests.py, test_*, *_test, *_tests, conftest
              "pkg/test.py", "pkg/tests.py", "pkg/test_core.py", "pkg/core_test.go", "pkg/core_tests.py",
              "pkg/a_test_b.py", "pkg/conftest.py", "pkg/TEST_X.py"):
        write(src / f, 2000)
    write(src / "pkg" / "tiny.py", 100)
    write(src / "pkg" / "huge.py", 50000)
    files = question_files(src, {"pkg/target.py"}, "task-1")
    assert sorted(files) == sorted(ok)
    assert "pkg/target.py" in question_files(src, set(), "task-1")  # skipped only as excluded
    assert question_files(src, {"pkg/target.py"}, "task-1") == files  # shuffled by the seed: reproducible
    assert {tuple(question_files(src, set(), s)) for s in ("a", "b", "c", "d", "e")} != {tuple(files)}


DOCKERFILE = """\
FROM python:3.11
RUN git clone --quiet --no-checkout https://github.com/pallets/click.git /src \\
 && git -C /src checkout --quiet 8.0.1 \\
 && find /src -name .git -prune -exec rm -rf {} +
WORKDIR /click
"""


def test_source_ref(tmp_path):
    (tmp_path / "environment").mkdir()
    (tmp_path / "environment" / "Dockerfile").write_text(DOCKERFILE)
    assert source_ref(tmp_path) == ("https://github.com/pallets/click.git", "8.0.1", "/click")
    (tmp_path / "environment" / "Dockerfile").write_text(
        "RUN git clone https://github.com/a/b /src && git -C /src checkout v1.2\n")
    assert source_ref(tmp_path) == ("https://github.com/a/b", "v1.2", "/")
    (tmp_path / "environment" / "Dockerfile").write_text("FROM scratch\nCOPY . /src\n")
    with pytest.raises(HintError, match="no `git clone URL /src`"):
        source_ref(tmp_path)


def _repo(tmp_path: Path) -> tuple[Path, str]:
    """A local repository with a tag, an untagged commit and a commit after it -> (path, the untagged
    middle commit's sha: neither a tag nor a branch head)."""
    repo = tmp_path / "upstream"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)  # noqa: E731
    git("init", "-q")
    git("config", "user.email", "t@x")
    git("config", "user.name", "t")
    (repo / "a.py").write_text("v1\n")
    git("add", "-A")
    git("commit", "-q", "-m", "one")
    git("tag", "v1")
    (repo / "a.py").write_text("v2\n")
    git("commit", "-q", "-am", "two")
    sha = git("rev-parse", "HEAD").stdout.strip()
    (repo / "a.py").write_text("v3\n")
    git("commit", "-q", "-am", "three")
    return repo, sha


def test_fetch_source_clones_the_tag_once(tmp_path, monkeypatch):
    repo, _ = _repo(tmp_path)
    monkeypatch.setattr(hints_mod, "source_ref", lambda d: (repo.as_uri(), "v1", "/w"))
    dest = fetch_source(tmp_path / "task", tmp_path / "src" / "task")
    assert (dest / "a.py").read_text() == "v1\n"
    monkeypatch.setattr(hints_mod, "source_ref", lambda d: pytest.fail("cloned twice"))
    assert fetch_source(tmp_path / "task", dest) == dest


def test_fetch_source_at_a_commit_sha(tmp_path, monkeypatch):
    """`clone --branch` cannot take a sha: the failed shallow clone is removed, and a full clone
    checks the commit out."""
    repo, sha = _repo(tmp_path)
    monkeypatch.setattr(hints_mod, "source_ref", lambda d: (repo.as_uri(), sha, "/w"))
    dest = fetch_source(tmp_path / "task", tmp_path / "src" / "task")
    assert (dest / "a.py").read_text() == "v2\n"
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    assert head.stdout.strip() == sha
    monkeypatch.setattr(hints_mod, "source_ref", lambda d: (repo.as_uri(), "0" * 40, "/w"))
    with pytest.raises(subprocess.CalledProcessError):  # an unknown commit still fails
        fetch_source(tmp_path / "task", tmp_path / "src" / "other")


def test_generate_and_load_questions(tmp_path):
    task = make_task(tmp_path, 2)  # target files src/m0.py, src/m1.py: never asked about
    src = tmp_path / "repo"
    for f in ("src/a.py", "src/b.py", "src/c.py", "src/d.py", "src/m0.py"):
        write(src / f, 2000)
    replies = {
        "src/b.py": 'Sure:\n[{"question": " What does b return? ", "answer": " 1 "}, {"question": "Qb2", "answer": "Ab2"},'
                    ' {"question": "Qb3", "answer": "Ab3"}]',
        "src/c.py": "I cannot read this file.",
        "src/d.py": '[{"question": "Qd1", "answer": ""}, {"question": "Qd2", "answer": "Ad2"}, "junk"]',
    }

    def model(system, messages, tools):
        rel = messages[0].content.split("\n", 1)[0].removeprefix("File: ")
        assert rel not in ("src/a.py", "src/m0.py") and tools == []
        return Reply(replies[rel])

    client = FakeFactory({ORCH: model})(make_config().orchestrator)
    kept = [Question("q1", "src/a.py", "What does a do?", "Nothing.")]
    qs = generate_questions(task, src, client, 4, kept)
    assert qs[0] == kept[0] and [q.id for q in qs] == ["q1", "q2", "q3", "q4"]
    assert sorted((q.file, q.question, q.answer) for q in qs[1:]) == [
        ("src/b.py", "Qb2", "Ab2"), ("src/b.py", "What does b return?", "1"), ("src/d.py", "Qd2", "Ad2")]
    assert "Write 2 questions" in client.requests[0]["system"]
    assert client.requests[0]["messages"][0].content.endswith("x" * 2000)
    write_questions(tmp_path / "hints", "task-1", ORCH, qs)
    assert load_questions(tmp_path / "hints", "task-1") == qs
    saved = json.loads((tmp_path / "hints" / "task-1.questions.json").read_text())
    assert (saved["task"], saved["model"], saved["questions"][0]) == ("task-1", ORCH, {
        "id": "q1", "file": "src/a.py", "question": "What does a do?", "answer": "Nothing."})
    with pytest.raises(HintError, match=r"only 4 questions of 5"):
        generate_questions(task, src, FakeFactory({ORCH: model})(make_config().orchestrator), 5, kept)
    (tmp_path / "hints" / "task-1.questions.json").write_text('{"questions": [{"id": 1}]}')
    with pytest.raises(HintError, match="no questions"):
        load_questions(tmp_path / "hints", "task-1")


def patch(*files: str) -> str:
    return "".join(f"diff --git a/{f} b/{f}\nindex 1..2 100644\n--- a/{f}\n+++ b/{f}\n@@ -1 +1 @@\n-x\n+y\n"
                   for f in files)


def test_touched_files(tmp_path):
    """The subtasks' target files plus every file the oracle and subtask patches change (target
    files can name a later layout than the image's)."""
    task = make_task(tmp_path, 2)  # targets src/m0.py, src/m1.py; test.patch files without diff headers
    assert touched_files(task) == {"src/m0.py", "src/m1.py"}
    (task / "tests" / "oracle").mkdir()
    (task / "tests" / "oracle" / "fix.patch").write_text(patch("pkg/numpy_func.py", "pkg/util.py"))
    (task / "tests" / "oracle" / "notes.txt").write_text(patch("pkg/ignored.py"))  # not a .patch
    (task / "tests" / "subtasks" / "b0" / "test.patch").write_text(patch("tests/test_m.py"))
    (task / "tests" / "subtasks" / "b1" / "fix.patch").write_text(
        "a text line mentioning diff --git a/inline.py b/inline.py\n" + patch("pkg/core.py"))
    (task / "tests" / "subtasks" / "b1" / "deeper").mkdir()
    (task / "tests" / "subtasks" / "b1" / "deeper" / "x.patch").write_text(patch("pkg/deep.py"))  # one level only
    assert touched_files(task) == {"src/m0.py", "src/m1.py", "pkg/numpy_func.py", "pkg/util.py", "tests/test_m.py",
                                   "pkg/core.py"}


def test_generate_questions_skips_touched_files_and_failed_calls(tmp_path):
    """A file an oracle patch changes is never asked about; a call that raises skips its file (and
    is counted in the error); a {"questions": [...]} reply is unwrapped."""
    task = make_task(tmp_path, 1)
    (task / "tests" / "oracle").mkdir()
    (task / "tests" / "oracle" / "all.patch").write_text(patch("src/patched.py"))
    src = tmp_path / "repo"
    for f in ("src/a.py", "src/b.py", "src/patched.py", "src/m0.py"):
        write(src / f, 2000)

    def model(system, messages, tools):
        rel = messages[0].content.split("\n", 1)[0].removeprefix("File: ")
        assert rel in ("src/a.py", "src/b.py"), rel
        if rel == "src/a.py":
            return ProviderError("upstream chat completion failed")
        return Reply(json.dumps({"questions": [{"question": "Qb", "answer": "Ab"}, {"question": "Qb2", "answer": "Ab2"}]}))

    qs = generate_questions(task, src, FakeFactory({ORCH: model})(make_config().orchestrator), 2)
    assert [(q.id, q.file, q.question) for q in qs] == [("q1", "src/b.py", "Qb"), ("q2", "src/b.py", "Qb2")]
    with pytest.raises(HintError, match=r"only 2 questions of 3 \(2 eligible files, 1 skipped after a failed call"):
        generate_questions(task, src, FakeFactory({ORCH: model})(make_config().orchestrator), 3)


def test_generate_questions_stops_on_a_billing_error(tmp_path):
    """A billing error is not one file's failure: it stops generation (no more calls) and reaches the caller."""
    task = make_task(tmp_path, 1)
    src = tmp_path / "repo"
    for f in ("src/a.py", "src/b.py", "src/c.py"):
        write(src / f, 2000)
    client = FakeFactory({ORCH: lambda system, messages, tools: BillingError("402: insufficient credit",
                                                                              status=402)})(make_config().orchestrator)
    with pytest.raises(BillingError, match="insufficient credit"):
        generate_questions(task, src, client, 2)
    assert len(client.requests) == 1


def test_generate_questions_drops_existing_questions_about_touched_files(tmp_path):
    """A question kept from an earlier run about a file now known to be touched (an oracle patch
    added since) is dropped, and its file is not asked about again; a new question's id is above
    every earlier one, dropped ones included, so an id never names two questions."""
    task = make_task(tmp_path, 1)
    (task / "tests" / "oracle").mkdir()
    (task / "tests" / "oracle" / "all.patch").write_text(patch("src/patched.py"))
    src = tmp_path / "repo"
    for f in ("src/a.py", "src/b.py", "src/patched.py"):
        write(src / f, 2000)
    asked = []

    def model(system, messages, tools):
        rel = messages[0].content.split("\n", 1)[0].removeprefix("File: ")
        asked.append(rel)
        return Reply(json.dumps([{"question": f"Q {rel}", "answer": "A"}]))

    kept = [Question("q1", "src/a.py", "Qa", "Aa"), Question("q2", "src/patched.py", "Qp", "Ap"),
            Question("q3", "src/m0.py", "Qm", "Am")]  # a subtask's target file
    qs = generate_questions(task, src, FakeFactory({ORCH: model})(make_config().orchestrator), 2, kept)
    assert asked == ["src/b.py"]
    assert [(q.id, q.file, q.question) for q in qs] == [("q1", "src/a.py", "Qa"), ("q4", "src/b.py", "Q src/b.py")]


def judge(text: str):
    return FakeFactory({ORCH: [Reply(text)]})(make_config().orchestrator)


def test_judge_answer():
    client = judge('{"correct": true, "why": "Same value."}')
    assert judge_answer(client, "What does f return?", "1", "It returns 1.") == ("correct", "Same value.")
    prompt = client.requests[0]["messages"][0].content
    assert prompt == "Question: What does f return?\n\nReference answer: 1\n\nReply to grade: It returns 1."
    assert client.requests[0]["tools"] == [] and "You grade answers" in client.requests[0]["system"]
    assert judge_answer(judge('Verdict:\n{"correct": false}'), "q", "r", "a") == ("wrong", "")
    assert judge_answer(judge("I think it is right."), "q", "r", "a") == (None, "I think it is right.")
    assert judge_answer(judge('{"why": "no verdict"}'), "q", "r", "a")[0] is None
    assert judge_answer(judge("[1, 2]"), "q", "r", "a")[0] is None


@pytest.mark.parametrize("verdict, want", [
    ('"false"', False), ('"true"', True), ('" True "', True), ('"FALSE"', False), ("true", True), ("false", False),
    ('"yes"', None), ('"no"', None), ("1", None), ("0", None), ("null", None), ('""', None), ("[true]", None),
])
def test_judge_answer_needs_a_boolean_verdict(verdict, want):
    """The old shape: only a boolean or the strings "true"/"false" are verdicts: {"correct": "false"} is not truthy."""
    text = f'{{"correct": {verdict}, "why": "w"}}'
    got = judge_answer(judge(text), "q", "r", "a")
    assert got == (("correct" if want else "wrong", "w") if want is not None else (None, text))


# --- sweep: questions and grade-answers ----------------------------------------------------------------


def test_sweep_questions_and_grade_answers(tmp_path, monkeypatch, capsys):
    from subagents_bench import cli, sweep

    path = interactive_spec(tmp_path, overrides={"interactive": {
        "wall_clock_sec": 3600, "interval_sec": 300, "max_hints": 3, "replies": True, "questions_per_interval": 2}})
    spec = sweep.load_spec(path)
    assert sweep.questions_needed(spec) == 6
    assert "no questions" in sweep.check_interactive(spec)[0]
    src = tmp_path / "upstream"
    for i in range(4):
        write(src / f"pkg/f{i}.py", 2000)
    monkeypatch.setattr(sweep, "fetch_source", lambda task_dir, dest: src)
    counter = iter(range(100))

    def model(system, messages, tools):
        if system.startswith("You grade answers"):
            ok = "Answer to #2" in messages[0].content
            return Reply(json.dumps({"correct": ok, "why": "w"}) if "#6" not in messages[0].content else "unsure")
        return Reply(json.dumps([{"question": f"Q{next(counter)}?", "answer": "A"} for _ in range(2)]))

    monkeypatch.setattr(sweep, "ChatClient", lambda m: FakeFactory({m.model: model})(m))
    assert cli.main(["questions", str(path)]) == 0
    assert "[OK] task-1: 6 questions (6 new)" in capsys.readouterr().out
    assert len(load_questions(sweep.hints_dir(spec), "task-1")) == 6 and sweep.check_interactive(spec) == []
    assert cli.main(["questions", str(path), "--per-task", "8"]) == 0
    assert "8 questions (2 new)" in capsys.readouterr().out  # the six kept, one more file asked
    assert cli.main(["questions", str(path), "--per-task", "20"]) == 1
    assert "[FAIL] task-1: HintError: " in capsys.readouterr().out

    trial = spec.jobs_dir / "t__r1__solo" / "task-1__x"
    (trial / "agent").mkdir(parents=True)
    (trial / "result.json").write_text("{}")
    inbox = [msg(1, "hint", 0, 0, "b0"), msg(2, "question", 0, 80, question="Q2?"),
             msg(4, "question", 1, 160, question="Q4?"), msg(6, "question", 2, 240, question="Q6?")]
    replies = [rep(100, 2, "Answer to #2"), rep(110, 2, "A later answer to #2"), rep(170, 1, "eta", eta=3),
               rep(250, 6, "Answer to #6")]
    for name, rows in (("inbox", inbox), ("replies", list(reversed(replies)))):
        (trial / "agent" / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    assert cli.main(["grade-answers", str(path)]) == 1  # #6's verdict is unreadable
    out = capsys.readouterr().out
    assert "1 of 3 questions answered correctly (1 by the first reply; 2 answered; 2 replies judged; 1 verdicts " \
           "unreadable)" in out  # #2's later reply not judged: the first was correct
    graded = json.loads((trial / "agent" / "answers.json").read_text())
    assert graded["answers"] == {"2": {"correct": True, "verdict": "correct", "why": "w"},
                                 "6": {"correct": None, "verdict": None, "why": "unsure"}}
    assert cli.main(["grade-answers", str(path)]) == 1  # #6's unread verdict is judged again (still unreadable)
    assert "1 verdicts unreadable" in capsys.readouterr().out
    (trial / "result.json").unlink()
    assert cli.main(["grade-answers", str(path), "--force"]) == 0  # an unfinished trial is skipped
