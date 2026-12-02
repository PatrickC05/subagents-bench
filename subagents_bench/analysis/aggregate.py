"""The analysis tables: one row per trial (episodes), per record (calls, tools, dispatches,
arbitrations) and per (sweep, condition), plus the summary and the delegation gate; for
interactive sessions per hint and message, and for the levels experiment per replayed bug fix
(fixes), estimate, status-check pair, urgent bug and (sweep, setting, level) (``levels.py``)."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import SCOPES, STRATEGIES
from ..cot_clock import STAMP_LIKE
from . import estimates, fixes
from .fairplay import tool_flags
from .interactivity import condition_table as interactivity_table
from .interactivity import hint_rows, position_table
from .levels import bug_rows, level_table, question_columns, urgency_rows
from .requests import call_think_sec, request_rows, request_table
from .latency import PARTS, critical_path
from .load import Trial
from .pricing import call_cost
from .stats import bootstrap_mean, wilson
from .validity import outcome

ROLE_SHORT = {"orchestrator": "orch", "subagent": "sub", "arbiter": "arb", "debate": "deb"}
TOKEN_KINDS = ("prompt", "cached", "completion", "reasoning")
MEAN_METRICS = ("cost_total", "wall_clock_sec", "total_tokens")
CP_TOLERANCE_SEC = 1e-3


def _keys(t: Trial) -> dict[str, Any]:
    return {"sweep": t.sweep, "job": t.dir.parent.name, "round": t.round, "condition": t.condition,
            "task_name": t.task_name, "trial_name": t.dir.name}


def episode_row(t: Trial, prices: dict) -> dict[str, Any]:
    ep, recs = t.episode, t.records
    row = {**_keys(t), "episode_id": (ep or {}).get("episode_id"), "trial_dir": str(t.dir)}
    if ep is not None:
        tools = (ep["config"].get("tools") or {}).get("orchestrator_tools")
        row.update({k: ep.get(k) for k in ("topology", "strategy", "scope", "orchestrator_model", "subagent_model")},
                   orchestrator_tools="all" if tools is None else "+".join(tools))
    row.update(exit_reason=(ep or {}).get("exit_reason"), **outcome(t))
    if ep is None:
        return row
    row.update(t_start=ep["t_start"], wall_clock_sec=ep.get("wall_clock_sec"), steps=len(recs["steps"]),
               spawns=len(recs["spawns"]), dispatches=len(recs["dispatches"]), arbitrations=len(recs["arbitrations"]),
               delegated=int(len(recs["spawns"]) > 0), n_provider_errors=ep.get("n_provider_errors"),
               interactive=int(ep["config"].get("interactive") is not None), n_hints=ep.get("n_hints"),
               n_hints_delivered=ep.get("n_hints_delivered"), n_questions=ep.get("n_questions"),
               n_replies=ep.get("n_replies"),
               n_interrupts=sum(1 for c in recs["calls"] if c.get("error") == "interrupted"),
               n_stream_repairs=sum(c["stream_repairs"] for c in recs["calls"]))
    for role, short in ROLE_SHORT.items():
        mine = [c for c in recs["calls"] if c["role"] == role]
        for k in TOKEN_KINDS:
            row[f"{short}_{k}_tokens"] = sum(c[f"{k}_tokens"] or 0 for c in mine)
        row[f"cost_{short}"] = sum(call_cost(c, prices) for c in mine)
    row["total_tokens"] = sum(row[f"{s}_{k}_tokens"] for s in ROLE_SHORT.values() for k in ("prompt", "completion"))
    row["cost_total"] = sum(row[f"cost_{s}"] for s in ROLE_SHORT.values())
    row.update(command_timing(recs))
    row.update(clock_health(ep, recs))
    flags = [f for x in recs["tools"] for f in tool_flags(x)]
    row.update(n_fairplay_flags=len(flags), fairplay_kinds=";".join(sorted(set(flags))))
    cp = critical_path(recs)
    row.update({f"cp_{p}_sec": cp[p] for p in PARTS}, cp_total_sec=sum(cp.values()))
    row["overhead_sec"] = row["wall_clock_sec"] - row["cp_total_sec"] if row["wall_clock_sec"] is not None else None
    return row


def _median(xs: list[float]) -> float:
    return float(np.median(xs)) if xs else math.nan


def command_timing(recs: dict[str, list[dict]]) -> dict[str, Any]:
    """How long the orchestrator's own bash commands and LLM calls took: what a message waits
    behind between its steps."""
    bash = [x["t_end"] - x["t_start"] for x in recs["tools"] if x["role"] == "orchestrator" and x["name"] == "bash"]
    llm = [c["t_end"] - c["t_start"] for c in recs["calls"] if c["role"] == "orchestrator" and c["error"] is None]
    return {"orch_bash_n": len(bash), "orch_bash_median_sec": _median(bash),
            "orch_bash_max_sec": max(bash) if bash else math.nan, "orch_llm_median_sec": _median(llm)}


def _zero_frac(calls: list[dict]) -> float:
    """The share of ``calls`` with no reasoning tokens (calls without a count left out)."""
    known = [c["reasoning_tokens"] for c in calls if c.get("reasoning_tokens") is not None]
    return sum(x == 0 for x in known) / len(known) if known else math.nan


def clock_health(ep: dict, recs: dict[str, list[dict]]) -> dict[str, Any]:
    """The clock in the reasoning's health (``levels.HEALTH``), from the orchestrator calls that did not fail:
    ``orch_calls_ok`` those calls; ``orch_zero_reasoning_frac`` the share with no reasoning tokens (calls without a
    count left out), and the same over the calls started in the session's first and second halves
    (``orch_zero_reasoning_frac_h1``/``_h2``, split at ``session_t0`` + half of ``interactive.wall_clock_sec``; NaN
    without them); ``orch_think_mean_sec`` their mean thinking (``requests.call_think_sec``: 0 without reasoning; NaN
    if a call was recorded before ``t_reasoning_end`` existed); ``orch_model_stamps`` the stamps the model wrote itself
    (``n_model_stamps``), ``orch_event_lines`` the event clock's lines written (``n_event_lines``),
    ``orch_model_event_lines`` the lines of the model's own reasoning that read as event lines, with a time or
    without (``n_model_event_lines``: the model writing events itself, labels's included) and
    ``orch_stamp_pause_sec`` the interval clock's stamp pauses, each summed; ``orch_latency_median_sec`` the median
    time to a call's first chunk (Prime's load); ``orch_reply_stamps`` the stamps in the text of the replies the user
    read (replies.jsonl), clock lines leaked to the user."""
    calls = [c for c in recs.get("calls", []) if c.get("role") == "orchestrator" and c.get("error") is None]
    t0, wall = ep.get("session_t0"), ((ep.get("config") or {}).get("interactive") or {}).get("wall_clock_sec")
    mid = t0 + wall / 2 if t0 is not None and wall is not None else None
    think = [call_think_sec(c) for c in calls]
    halves = (math.nan, math.nan) if mid is None else (_zero_frac([c for c in calls if c["t_start"] < mid]),
                                                        _zero_frac([c for c in calls if c["t_start"] >= mid]))
    return {
        "orch_calls_ok": len(calls), "orch_zero_reasoning_frac": _zero_frac(calls),
        "orch_zero_reasoning_frac_h1": halves[0], "orch_zero_reasoning_frac_h2": halves[1],
        "orch_think_mean_sec": float(np.mean(think)) if think and None not in think else math.nan,
        "orch_model_stamps": sum(c.get("n_model_stamps") or 0 for c in calls),
        "orch_event_lines": sum(c.get("n_event_lines") or 0 for c in calls),
        "orch_model_event_lines": sum(c.get("n_model_event_lines") or 0 for c in calls),
        "orch_stamp_pause_sec": sum(c.get("stamp_pause_sec") or 0.0 for c in calls),
        "orch_latency_median_sec": _median([c["t_first_chunk"] - c["t_start"] for c in calls
                                            if c.get("t_first_chunk") is not None]),
        "orch_reply_stamps": sum(len(STAMP_LIKE.findall(x.get("text") or "")) for x in recs.get("replies", [])),
    }


def record_rows(t: Trial, valid: bool, prices: dict) -> dict[str, list[dict]]:
    key = {**_keys(t), "valid": valid}
    ep = t.episode or {}
    design = {"strategy": ep.get("strategy"), "scope": ep.get("scope")}
    r = t.records
    return {
        "calls": [{**key, **c, "cost": call_cost(c, prices)} for c in r["calls"]],
        "tools": [{**key, **{k: v for k, v in x.items() if k != "arguments"}, "fairplay": ";".join(tool_flags(x))}
                  for x in r["tools"]],
        "dispatches": [{**key, **design, **{k: v for k, v in d.items() if k not in ("files_modified", "instruction")},
                        "n_files_modified": len(d["files_modified"])} for d in r["dispatches"]],
        "arbitrations": [{**key, **{k: v for k, v in a.items() if k != "rounds"}, "n_rounds": len(a["rounds"]),
                          "candidate_dispatch_ids": ";".join(a["candidate_dispatch_ids"]),
                          "n_judge_calls": sum(len(x["judge_call_ids"]) for x in a["rounds"]),
                          "n_debate_calls": sum(len(x["debate_call_ids"]) for x in a["rounds"]),
                          "all_parsed": all(x["parse_ok"] for x in a["rounds"])} for a in r["arbitrations"]],
    }


def condition_order(row: pd.Series) -> tuple:
    """Single-agent baselines, strategy x scope, the controls (same model, then managers), and
    last the conditions without an episode yet (design unknown)."""
    if row["topology"] != "subagents":
        return (0 if row["topology"] == "single" else 3, 0, 0, 0, row["condition"])
    manager = row["orchestrator_tools"] != "all"
    control = manager or row["subagent_model"] == row["orchestrator_model"]
    return (1 + control, manager, STRATEGIES.index(row["strategy"]), SCOPES.index(row["scope"]), row["condition"])


def condition_table(episodes: pd.DataFrame) -> pd.DataFrame:
    """Per (sweep, condition): two runs of a condition in different sweeps (two baselines) never pool."""
    rows = []
    for (sweep, cond), g in episodes.groupby(["sweep", "condition"], sort=False):
        design = g.dropna(subset=["topology"]).iloc[0] if g["topology"].notna().any() else g.iloc[0]
        v = g[g["valid"]]
        k, n = int(v["resolved"].sum()), len(v)
        lo, hi = wilson(k, n)
        n_del = int(v["delegated"].sum()) if n else 0
        bugs = float(v["n_subtasks"].sum()) if n else 0.0  # SWE-sweep: bugs in the valid trials' tasks
        row = {"sweep": sweep, "condition": cond,
               **{c: design.get(c) for c in ("topology", "strategy", "scope", "orchestrator_tools",
                                             "orchestrator_model", "subagent_model")},
               "n": len(g), "n_valid": n, "n_resolved": k, "resolve_rate": k / n if n else math.nan,
               "resolve_ci_lo": lo, "resolve_ci_hi": hi, "n_delegated": n_del,
               "delegated_frac": n_del / n if n else math.nan,
               "n_bugs": bugs, "bugs_fixed": float(v["bugs_fixed"].sum()) if n else 0.0,
               "bug_fix_rate": float(v["bugs_fixed"].sum()) / bugs if bugs else math.nan,
               "n_regressed": int(v["regressed"].sum()) if n else 0,
               "n_fairplay_flagged": int((v["n_fairplay_flags"].fillna(0) > 0).sum()) if n and "n_fairplay_flags" in v else 0,
               "reward_mean": float(v["reward"].mean()) if n else math.nan}
        for m in MEAN_METRICS:
            row[f"{m}_mean"], row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = bootstrap_mean(v[m] if n else [])
        row["cost_per_solve"] = float(v["cost_total"].sum(skipna=False)) / k if k else math.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    order = sorted(range(len(out)), key=lambda i: (condition_order(out.iloc[i]), str(out.iloc[i]["sweep"])))
    return out.iloc[order].reset_index(drop=True)  # a condition's sweeps side by side


def build_tables(trials: list[Trial], prices: dict) -> dict[str, pd.DataFrame]:
    """Every table. The levels tables (fixes, estimates, status_pairs, eta: the estimates per
    (sweep, condition), urgency, levels) are empty without replies, replayed fix times
    (``fix-times``) or levels conditions; the question rows of ``messages`` gain
    ``levels.QUESTION_COLUMNS``."""
    eps = [episode_row(t, prices) for t in trials]
    recs: dict[str, list[dict]] = {"calls": [], "tools": [], "dispatches": [], "arbitrations": []}
    timing: dict[str, list[dict]] = {"fixes": [], "estimates": [], "status_pairs": []}
    hints: list[dict] = []
    reqs: list[dict] = []
    bugs: list[dict] = []
    for t, e in zip(trials, eps):
        keys, valid = _keys(t), e["valid"]
        for kind, rows in record_rows(t, valid, prices).items():
            recs[kind] += rows
        trial_hints = hint_rows(t, keys, valid)
        hints += trial_hints
        questions = question_columns(t)
        reqs += [{**x, **questions.get(x["msg_id"], {})} for x in request_rows(t, keys, valid)]
        fixed = fixes.fix_times(t)
        timing["fixes"] += [{**keys, "valid": valid, **x} for x in fixes.bug_fix_rows(t)]
        timing["estimates"] += [{**keys, "valid": valid, **x} for x in estimates.estimate_rows(t, fixed)]
        timing["status_pairs"] += [{**keys, "valid": valid, **x} for x in estimates.status_pair_rows(t, fixed)]
        bugs += bug_rows(t, keys, valid, fixed, trial_hints)
    episodes = pd.DataFrame(eps)
    hint_table, messages = pd.DataFrame(hints), pd.DataFrame(reqs)
    tables = {"episodes": episodes, "conditions": condition_table(episodes),
              **{k: pd.DataFrame(v) for k, v in recs.items()},
              "hints": hint_table, "interactivity": interactivity_table(hint_table),
              "hint_positions": position_table(hint_table), "messages": messages,
              "requests": request_table(messages), **{k: pd.DataFrame(v) for k, v in timing.items()},
              "urgency": pd.DataFrame(urgency_rows(bugs))}
    tables["eta"] = estimates.estimate_table(tables["estimates"], tables["status_pairs"])
    tables["levels"] = level_table(episodes, messages, tables["estimates"], tables["status_pairs"], bugs,
                                   tables["urgency"])
    return tables


def delegation_gate(conditions: pd.DataFrame) -> list[str]:
    """Subagent conditions with valid episodes of which none delegated (in any sweep)."""
    c = conditions[(conditions["topology"] == "subagents") & (conditions["n_valid"] > 0)]
    return list(dict.fromkeys(c.loc[c["n_delegated"] == 0, "condition"]))  # once, if it failed in two sweeps


def _none(x: Any) -> Any:
    return None if isinstance(x, float) and not math.isfinite(x) else x


def summary(tables: dict[str, pd.DataFrame], jobs_dirs: list[str], pricing: dict[str, str]) -> dict[str, Any]:
    eps, conds = tables["episodes"], tables["conditions"]
    valid = eps[eps["valid"]]
    over = valid["cp_total_sec"] - valid["wall_clock_sec"]
    failed = delegation_gate(conds)
    flagged = eps[eps.get("n_fairplay_flags", pd.Series(dtype=float)).fillna(0) > 0] if len(eps) else eps
    return {
        "jobs_dirs": jobs_dirs, "pricing": pricing, "n_trials": len(eps), "n_valid": int(eps["valid"].sum()),
        "invalid_reasons": dict(Counter(eps["invalid_reason"].dropna())),
        "critical_path": {
            "n_valid_episodes": len(valid), "n_over_wall_clock": int((over > CP_TOLERANCE_SEC).sum()),
            "mean_overhead_sec": _none(float(valid["overhead_sec"].mean())),
            "mean_overhead_frac": _none(float((valid["overhead_sec"] / valid["wall_clock_sec"]).mean())),
        },
        "fairplay": {"n_flagged_episodes": len(flagged),
                     "trials": [str(x) for x in flagged.get("trial_dir", pd.Series(dtype=str))]},
        "delegation_gate": {"ok": not failed, "never_delegated": failed,
                            "no_valid_episodes": list(conds.loc[conds["n_valid"] == 0, "condition"])},
    }


def write(tables: dict[str, pd.DataFrame], summ: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
