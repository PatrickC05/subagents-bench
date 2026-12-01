"""DeepSeek-V4.1's prompt format, for the clock in the reasoning on a provider without vLLM's /tokenize (Prime's
raw /completions; docs/DESIGN.md, *Clock in the reasoning*): render a conversation into the prompt text the chat
endpoint would render, and read the tool calls back from the raw text after the reasoning.

A text-only port of encoding/encoding.py from huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 (MIT license;
the same encoder ships with DeepSeek-V4.1-Flash). On Prime, a conversation rendered here has the chat endpoint's
prompt-token count and shares its prefix cache (preflight checks the count: cot_clock.prompt_parity). Not ported:
images, quick-instruction tasks, response_format."""

from __future__ import annotations

import json
import re
from typing import Any

BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"  # special: EOS never shows in /completions text
SYSTEM, USER, ASSISTANT = "<｜System｜>", "<｜User｜>", "<｜Assistant｜>"
LATEST_REMINDER = "<｜latest_reminder｜>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"  # one token each, in the text
DSML = "｜DSML｜"  # one token, in the text
CALLS_OPEN, CALLS_CLOSE = f"<{DSML} calls>", f"</{DSML} calls>"
INVOKE_CLOSE, PARAM_CLOSE = f"</{DSML} invoke>", f"</{DSML} parameter>"

EFFORT = {"low": 50, "high": 75, "max": 100}  # encoding.py's budgets; Prime renders effort "high" as 75
EFFORT_LINE = "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"

TOOLS_HEADER = (
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
    f"writing a \"<{DSML} calls>\" block like the following:\n\n"
    f"<{DSML} calls>\n<{DSML} invoke name=\"$TOOL_NAME\">\n"
    f"<{DSML} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML} parameter>\n...\n"
    f"</{DSML} invoke>\n<{DSML} invoke name=\"$TOOL_NAME2\">\n...\n</{DSML} invoke>\n</{DSML} calls>\n\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, "
    "arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside "
    "<think>...</think> BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n"
    "### Available Tool Schemas\n\n"
)
TOOLS_FOOTER = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"


def _json(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False)  # the default separators, key order kept


def _text(content: Any) -> str:
    if isinstance(content, list):  # content parts: their texts, a blank line apart
        return "\n\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content or ""


def _arguments(arguments: Any) -> dict[str, Any]:
    a = arguments
    for _ in range(2):  # JSON text (even encoded twice) is decoded, as encoding.py does
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                break
    return a if isinstance(a, dict) else {"arguments": arguments}


def render_tools(tools: list[dict[str, Any]]) -> str:
    """The tools paragraph of the system prompt: each tool's function object as one line of JSON."""
    return TOOLS_HEADER + "\n".join(_json(t.get("function", t)) for t in tools) + TOOLS_FOOTER


def render_calls(tool_calls: list[dict[str, Any]]) -> str:
    """An assistant turn's tool calls: a string parameter as is, any other value as JSON."""
    invokes = []
    for tc in tool_calls:
        fn = tc.get("function", tc)
        params = [f'<{DSML} parameter name="{k}" string="{"true" if isinstance(v, str) else "false"}">'
                  f'{v if isinstance(v, str) else _json(v)}{PARAM_CLOSE}'
                  for k, v in _arguments(fn.get("arguments")).items()]
        invokes.append(f'<{DSML} invoke name="{fn["name"]}">\n' + "\n".join(params) + f"\n{INVOKE_CLOSE}")
    return f"\n\n{CALLS_OPEN}\n" + "\n".join(invokes) + f"\n{CALLS_CLOSE}"


def render(system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], effort: str | None) -> str:
    """The prompt for the next assistant turn, thinking on: ``messages`` are chat messages (user, assistant with
    ``reasoning_content`` and ``tool_calls``, tool), ``tools`` the chat endpoint's tool objects. It ends with
    ``<｜Assistant｜><think>``."""
    return render_messages([{"role": "system", "content": system, **({"tools": tools} if tools else {})}]
                           + list(messages), budget=EFFORT[effort or "high"])


def render_messages(msgs: list[dict[str, Any]], budget: int = 75, thinking: bool = True) -> str:
    """encoding.py's rendering. Tool results (and a user message after them) merge into one user turn, ordered as
    the calls before them. With tools, every assistant turn keeps its reasoning; without, only those after the
    last user message with text."""
    merged: list[dict[str, Any]] = []
    for m in msgs:
        role = m["role"]
        if role in ("tool", "user"):
            block = ({"type": "tool_result", "id": m.get("tool_call_id", ""), "text": _text(m.get("content"))}
                     if role == "tool" else {"type": "text", "text": _text(m.get("content"))})
            if merged and merged[-1]["role"] == "user":
                merged[-1]["blocks"].append(block)
            else:
                merged.append({"role": "user", "blocks": [block]})
        else:
            merged.append(dict(m))
    order: dict[str, int] = {}
    for m in merged:  # tool results in the order of the calls before them (stable; an unknown id first)
        if m["role"] == "assistant" and m.get("tool_calls"):
            order = {tc.get("id", ""): i for i, tc in enumerate(m["tool_calls"]) if tc.get("id")}
        elif m["role"] == "user":
            results = sorted((b for b in m["blocks"] if b["type"] == "tool_result"), key=lambda b: order.get(b["id"], 0))
            if len(results) > 1:
                it = iter(results)
                m["blocks"] = [next(it) if b["type"] == "tool_result" else b for b in m["blocks"]]
    last_user = max((i for i, m in enumerate(merged)
                     if (m["role"] == "user" and any(b["type"] == "text" for b in m["blocks"]))
                     or (m["role"] == "system" and i > 0)), default=-1)
    drop = not any(m.get("tools") for m in merged)  # with tools, every turn keeps its reasoning

    out = BOS
    for i, m in enumerate(merged):
        role = m["role"]
        if i == 0:
            if thinking or role == "system":
                out += SYSTEM
            if thinking:
                out += EFFORT_LINE.format(budget)
        if role == "system":
            out += (SYSTEM if i > 0 else "") + _text(m.get("content"))
            if m.get("tools"):
                out += "\n\n" + render_tools(m["tools"])
        elif role == "user":
            out += USER + "\n\n".join(f"<tool_result>{b['text']}</tool_result>" if b["type"] == "tool_result"
                                      else b["text"] for b in m["blocks"])
        elif role == "latest_reminder":
            out += LATEST_REMINDER + _text(m.get("content"))
        elif role == "assistant":
            if thinking and (not drop or i > last_user):
                out += (m.get("reasoning_content") or m.get("reasoning") or "") + THINK_CLOSE
            out += _text(m.get("content"))
            if m.get("tool_calls"):
                out += render_calls(m["tool_calls"])
            out += EOS
        else:
            raise ValueError(f"DeepSeek-V4.1 has no {role!r} role")
        last = i == len(merged) - 1
        if last or merged[i + 1]["role"] in ("assistant", "latest_reminder"):
            if role == "user" or (role == "system" and i > 0):
                out += ASSISTANT + (THINK_OPEN if thinking and (not drop or i >= last_user) else THINK_CLOSE)
    return out


_INVOKE = re.compile(rf'<{DSML} invoke name="([^"]*)">\n?(.*?){re.escape(INVOKE_CLOSE)}', re.S)
_PARAM = re.compile(rf'<{DSML} parameter name="([^"]*)" string="(true|false)">(.*?){re.escape(PARAM_CLOSE)}', re.S)


def parse_calls(after: str, cut_off: bool = False) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
    """(the visible text, the tool calls as (name, arguments)) of the text after the reasoning. The calls are
    one ``<｜DSML｜ calls>`` block after the text; ``string="false"`` values are JSON. An unclosed block stays
    text: always when ``cut_off`` (the reply hit the output limit: it does not run with its arguments cut
    short), and otherwise its finished calls run, as the chat endpoint's parser runs them."""
    after = after.split(EOS, 1)[0]
    start = after.find(CALLS_OPEN)
    if start < 0:
        return after.strip(), []
    stop = after.find(CALLS_CLOSE, start)
    if stop < 0 and cut_off:
        return after.strip(), []
    block = after[start:] if stop < 0 else after[start:stop]
    calls = []
    for name, body in _INVOKE.findall(block):
        args: dict[str, Any] = {}
        for key, is_str, value in _PARAM.findall(body):
            if is_str == "true":
                args[key] = value
            else:
                try:
                    args[key] = json.loads(value)
                except ValueError:
                    args[key] = value
        calls.append((name, args))
    if not calls:
        return after.strip(), []
    return after[:start].strip(), calls
