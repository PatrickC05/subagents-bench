"""Plain-text answers count as replies (PatrickC05/subagents-bench#31): a turn that ends without a tool call is
recorded as a reply (``via: text``) to the message it names, else to the open question it shares code names with,
and cancels that message's response timer like ``reply`` does."""

from __future__ import annotations

import os

from fakes import ORCH, FakeFactory, Reply, assert_consistent, make_config, merge, tc
from subagents_bench.environment import LocalShellEnvironment
from subagents_bench.hints import Question, answered_by_text, code_names, schedule, write_questions
from subagents_bench.interactive import InteractiveOrchestrator
from subagents_bench.records import EpisodeRecorder
from test_interactive import make_task

# --- attribution ----------------------------------------------------------------------------------


def test_code_names_finds_backticked_paths_dotted_snake_and_camel_names():
    names = code_names("In src/click/termui.py, what does `prompt` raise? See locale.getpreferredencoding, fs_enc, "
                       "MethodOverride() and DefaultBodyDumpConfig.")
    assert {"src/click/termui.py", "termui.py", "termui", "prompt", "locale.getpreferredencoding",
            "getpreferredencoding", "fs_enc", "methodoverride", "defaultbodydumpconfig"} <= names
    assert not names & {"what", "does", "raise", "see", "and", "in"}


BN = (2, "In src/locale/bn.js, what does the `ordinal` function return?")
KA = (4, "In src/locale/ka.js, what does the `ordinal` function return?")


def test_answered_by_text_prefers_cited_ids_then_the_question_sharing_most_code_names():
    sent = {1, 2, 3, 4}
    assert answered_by_text("The `ordinal` function in `src/locale/ka.js` returns n.", sent, [BN, KA]) == [4]
    assert answered_by_text("The `ordinal` in src/locale/bn.js returns n + 'th'.", sent, [BN, KA]) == [2]
    assert answered_by_text("#1 is fixed; #3 needs 5 more minutes.", sent, [BN, KA]) == [1, 3]
    assert answered_by_text("`ordinal` returns n.", sent, [BN, KA]) == [4]  # a tie: the later question
    assert answered_by_text("#9 is fixed.", sent, [BN, KA]) == []  # no such message, no shared name
    assert answered_by_text("Let me think about this.", sent, [BN, KA]) == []
    assert answered_by_text("The `ordinal` function returns n.", sent, []) == []


# --- the session ----------------------------------------------------------------------------------


FAST = {"interactive": {"wall_clock_sec": 3.0, "interval_sec": 0.5, "max_hints": 2, "replies": True,
                        "questions_per_interval": 1},
        "budget": {"orchestrator_steps": 40}, "topology": "single"}
QUESTIONS = [Question("q1", "src/digits.py", "In src/digits.py, what does `parse_digits` return for ''?", "None"),
             Question("q2", "src/config.py", "In src/config.py, what is the default of `load_config`'s strict?", "False")]
ANSWERS = {"Question #2": "`parse_digits` in `src/digits.py` returns None for an empty string.",
           "Question #4": "The default of `strict` in `load_config` is False."}


def text_session(tmp_path, orch, **overrides):
    """Bugs #1 (0 s) and #3 (0.5 s), questions #2 (0.25 s) and #4 (0.75 s) -> (exit, records, factory)."""
    cfg = make_config(**merge(FAST, overrides))
    task = make_task(tmp_path, 2)
    write_questions(tmp_path / "hints", "task-1", ORCH, QUESTIONS)
    hints = schedule(cfg.interactive, task, "task-1", tmp_path / "hints")
    work = tmp_path / "work"
    (work / "src").mkdir(parents=True, exist_ok=True)
    f = FakeFactory({ORCH: orch})
    env = LocalShellEnvironment(os.path.realpath(work))
    rec = EpisodeRecorder(tmp_path / "ep", cfg, task_name="task-1")
    try:
        exit_reason = InteractiveOrchestrator(cfg, env, rec, env.workdir, hints, f).run("Fix every bug.")
    finally:
        env.close()
    return exit_reason, assert_consistent(tmp_path / "ep"), f


def answers_in_text(acknowledge: bool = False):
    """Answers each question in a turn without a tool call; with ``acknowledge``, replies to bug #1 with
    `reply` first. Otherwise waits."""
    state = {"acked": False}

    def orch(system, messages, tools):
        last = messages[-1]
        if acknowledge and not state["acked"]:
            state["acked"] = True
            return Reply("", [tc("reply", to=1, text="On it.", eta_min=5)])
        if last.role == "user":
            for q, answer in ANSWERS.items():
                if q in last.content:
                    return Reply(answer)
        return Reply("", [tc("wait", timeout_sec=1)])

    return orch


def test_a_plain_text_answer_is_recorded_as_a_reply_to_its_question(tmp_path):
    exit_reason, r, f = text_session(tmp_path, answers_in_text(acknowledge=True))
    by_to = {x["to"]: x for x in r["replies"]}
    assert by_to[1]["via"] == "tool" and by_to[1]["eta_min"] == 5
    for to, q in ((2, "Question #2"), (4, "Question #4")):
        x = by_to[to]
        assert (x["via"], x["kind"], x["text"], x["eta_min"], x["done"]) == ("text", "question", ANSWERS[q], None, False)
        assert x["question_id"] == f"q{to // 2}"
    assert r["episode"]["n_replies"] == 3


def test_text_that_answers_no_message_is_not_a_reply(tmp_path):
    exit_reason, r, f = text_session(tmp_path, lambda s, m, t: Reply("Still working on the bugs."))
    assert r["replies"] == [] and r["episode"]["n_replies"] == 0


def test_a_plain_text_answer_cancels_the_questions_response_timer(tmp_path):
    exit_reason, r, f = text_session(tmp_path, answers_in_text(),
                                     interactive={"respond_within_sec": 2, "respond_now_lead_sec": 1.5})
    by_msg = {t["msg_id"]: t for t in r["timers"]}
    assert by_msg[2]["outcome"] == by_msg[4]["outcome"] == "cancelled"
    assert by_msg[1]["outcome"] == "delivered"  # bug #1 got no answer: its "Respond now." still comes
    later = " ".join(m.content or "" for q in f[ORCH].requests for m in q["messages"])
    assert "(re #2):\nRespond now." not in later and "(re #4):\nRespond now." not in later
