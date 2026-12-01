"""DeepSeek-V4.1's prompt format (subagents_bench/deepseek_v41.py): the reference encoder's own test case, and the
tool calls read back from raw text."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from subagents_bench import deepseek_v41 as ds

DATA = Path(__file__).parent / "data" / "deepseek_v41"
CALL = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="bash">\n'
        '<｜DSML｜ parameter name="command" string="true">ls -la "my dir" < x</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="timeout_sec" string="false">5</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
        '<｜DSML｜ invoke name="reply">\n<｜DSML｜ parameter name="to" string="false">1</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="text" string="true">On it.\nSoon.</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n'
        '</｜DSML｜ calls>')


@pytest.mark.parametrize("case_id", [1, 2, 3])
def test_renders_the_reference_encoders_test_cases(case_id):
    """As the reference test runs them: chat mode unless the case says thinking."""
    case = json.loads((DATA / f"test_input_{case_id}.json").read_text(encoding="utf-8"))
    case = case if isinstance(case, dict) else {"messages": case}
    msgs = [dict(m) for m in case["messages"]]
    if case.get("tools"):
        msgs[0]["tools"] = case["tools"]
    got = ds.render_messages(msgs, budget=ds.EFFORT[case.get("reasoning_effort") or "high"],
                             thinking=case.get("thinking_mode") == "thinking")
    assert got == (DATA / f"test_output_{case_id}.txt").read_text(encoding="utf-8")


def test_render_for_the_next_turn():
    """The harness's wire messages: arguments as JSON text, earlier reasoning kept (tools are present), tool results
    and the next user message in one user turn, the prompt opening the reasoning."""
    tools = [{"type": "function", "function": {"name": "bash", "description": "Run.", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}}}}]
    msgs = [{"role": "user", "content": "Fix #1."},
            {"role": "assistant", "content": "", "reasoning_content": "Look first.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash",
                                                                         "arguments": json.dumps({"command": "ls"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.py"},
            {"role": "user", "content": "[0:06 elapsed] Any progress?"}]
    p = ds.render("SYS", msgs, tools, "high")
    assert p.startswith("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the "
                        "more thorough the reasoning)\n\nSYS\n\n## Tools\n")
    assert '{"name": "bash", "description": "Run.", "parameters": {"type": "object", "properties": {"command": ' \
           '{"type": "string"}}}}' in p
    assert p.endswith('<｜User｜>Fix #1.<｜Assistant｜><think>Look first.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke '
                      'name="bash">\n<｜DSML｜ parameter name="command" string="true">ls</｜DSML｜ parameter>\n'
                      '</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>a.py</tool_result>'
                      '\n\n[0:06 elapsed] Any progress?<｜Assistant｜><think>')
    assert ds.render("SYS", msgs, tools, "max").count("Reasoning Effort: 100") == 1


def test_parse_calls_types_values_by_the_string_flag():
    text, calls = ds.parse_calls("Looking.\n\n" + CALL)
    assert text == "Looking."
    assert calls == [("bash", {"command": 'ls -la "my dir" < x', "timeout_sec": 5}),
                     ("reply", {"to": 1, "text": "On it.\nSoon."})]
    assert ds.parse_calls(CALL) == ("", calls)
    assert ds.parse_calls("Just text.") == ("Just text.", [])


def test_an_unclosed_block_runs_only_its_finished_calls_and_never_when_cut_off():
    cut = CALL[: CALL.index('<｜DSML｜ invoke name="reply">') + 40]
    assert ds.parse_calls("ok\n\n" + cut) == ("ok", [("bash", {"command": 'ls -la "my dir" < x', "timeout_sec": 5})])
    assert ds.parse_calls("ok\n\n" + cut, cut_off=True) == (("ok\n\n" + cut).strip(), [])
    assert ds.parse_calls("ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"x\">") == \
        ("ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"x\">", [])  # nothing finished: stays text


def test_a_bad_json_value_stays_text():
    raw = '<｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n<｜DSML｜ parameter name="n" string="false">nope</｜DSML｜ ' \
          'parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>'
    assert ds.parse_calls(raw) == ("", [("f", {"n": "nope"})])
