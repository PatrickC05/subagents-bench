"""``python -m subagents_bench.analysis.clocks ANALYSIS_DIR --batch interval=SWEEP[,SWEEP] --batch event=SWEEP
[--boot 2000]``: thinking before answering under the two clocks in the reasoning, each harness against its own blank
and its own no-clock control, and the two harnesses against each other (``clock_contrasts.csv``).

ANALYSIS_DIR is one analysis run (``python -m subagents_bench.analysis``) over every batch's jobs dirs (e.g. the
interval clock's, final_levels' and the event clock's); its ``messages.csv`` and ``episodes.csv`` are read and
``clock_contrasts.csv`` is written there.

**Arms.** A batch is named for its harness (``interval``: ``interactive.cot_clock_mode`` interval; ``event``: events)
and lists its sweeps; only those count, each in one batch. A valid L2 session of such a sweep is in (batch, base
setting, arm): arm ``session``, ``utc``, ``blank`` or ``labels`` (the event clock's lines without their times) for
a clock condition of the batch's own harness
(``levels.clock_of``), ``none`` for the no-clock ``<setting>_questions``; anything else (another level, the other
harness's clock) is left out. Its question rows count when answered with a known ``think_sec`` (``requests.py``;
NaN for records written before ``t_reasoning_end`` existed).

**Metrics**, each a mean per question as a ratio of sums over sessions: ``think_sec`` (the main metric),
``think_net_sec``, ``answer_think_sec`` (over the questions where it is known) and ``think_zero`` (the share with
``think_sec`` 0); and per session ``orch_latency_median_sec`` (``episodes.csv``: the median time to an orchestrator
call's first chunk, Prime's load; ``n_questions`` empty).

**Rows**, per batch, scope (each base setting, descriptive, and ``pooled`` over them) and metric: ``kind`` ``arm``
(``term`` the arm) with its ``n_sessions`` and ``n_questions``; ``kind`` ``contrast``, one arm's mean less another's
(``term`` ``session-blank`` and ``utc-blank``: the text written, with its system-prompt paragraph; ``blank-none``: the
raw decoding path, with the interval clock's stops; ``session-none`` and ``utc-none``: the total; with labels,
``labels-blank``: the lines' text without any time, ``session-labels`` and ``utc-labels``: the times themselves, and
``labels-none``), with the n's of both arms summed. Batch ``event-interval``: each contrast in event less the same contrast in interval (a difference in
differences), and the ``none`` arm's mean in event less in interval (``kind`` ``arm``: drift between the batches).
The raw levels of the two batches are not compared otherwise: they ran at different times and at different doses.

``estimate`` with ``lo``/``hi``, a 95% percentile interval from ``--boot`` resamples (seed 0) that draw sessions with
replacement within strata, as ``stats.cluster_bootstrap`` does (resamples with nothing in a denominator left out; NaN
bounds when every stratum of the sessions involved has one session). The strata are batch, arm and setting
(``--strata``): with one round, each (batch, arm, setting, task) holds a single session, nothing to resample, so the
task is a stratum only on request (``--strata batch,arm,setting,task``, with several rounds).
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .levels import SETTINGS, _flag, clock_of, setting_level

BATCHES = ("interval", "event")  # a batch's name is its harness (levels.clock_of)
CROSS = "event-interval"
ARMS = ("none", "blank", "session", "utc", "labels")  # labels: the event clock's lines without their times
CONTRASTS = (("session", "blank"), ("utc", "blank"), ("blank", "none"), ("session", "none"), ("utc", "none"),
             ("labels", "blank"), ("session", "labels"), ("utc", "labels"), ("labels", "none"))
QUESTION_METRICS = ("think_sec", "think_net_sec", "answer_think_sec", "think_zero")
SESSION_METRICS = ("orch_latency_median_sec",)
METRICS = (*QUESTION_METRICS, *SESSION_METRICS)
STRATA = ("batch", "arm", "setting")
STRATA_KEYS = ("batch", "arm", "setting", "task")
COLUMNS = ("batch", "scope", "metric", "kind", "term", "estimate", "lo", "hi", "n_sessions", "n_questions")
POOLED = "pooled"
Terms = list[tuple[float, np.ndarray]]  # a statistic: the sum of coef x the mean of the mask's sessions


def arm_of(sweep: str, condition: str, batches: dict[str, tuple[str, ...]]) -> tuple[str, str, str] | None:
    """(batch, base setting, arm) of a session of ``condition`` in ``sweep``, None when it is in no arm (module doc)."""
    batch = next((b for b, sweeps in batches.items() if sweep in sweeps), None)
    if batch is None or setting_level(condition)[1] != "L2":
        return None
    base, harness, clock = clock_of(condition)
    if harness is None:
        return batch, base, "none"
    return (batch, base, clock) if harness == batch else None


def _armed(df: pd.DataFrame, batches: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    """The valid rows of ``df`` in an arm, with batch, setting, arm, task and session (job/trial)."""
    if df.empty or not {"sweep", "condition", "valid"} <= set(df):
        return pd.DataFrame(columns=["batch", "setting", "arm", "task", "session"])
    d = df[_flag(df["valid"])]
    arms = [arm_of(s, c, batches) for s, c in zip(d["sweep"], d["condition"])]
    keep = [a is not None for a in arms]
    d = d[keep].copy()
    d["batch"], d["setting"], d["arm"] = ([a[k] for a in arms if a is not None] for k in range(3))
    d["task"] = d["task_name"]
    d["session"] = d["job"].astype(str) + "/" + d["trial_name"].astype(str)
    return d


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce").astype(float) if col in df else pd.Series(math.nan, index=df.index)


def session_table(messages: pd.DataFrame, episodes: pd.DataFrame, batches: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    """One row per session in an arm (``session``, ``batch``, ``setting``, ``arm``, ``task``) with each metric's
    ``<metric>_sum`` and ``<metric>_n`` (its questions; 1 for a per-session metric when known)."""
    q = _armed(messages, batches)
    if len(q):
        think = _num(q, "think_sec")
        q = q[(q["kind"] == "question") & _num(q, "reply_sec").notna() & think.notna()].copy()
        q["think_zero"] = (think[q.index] == 0).astype(float)
    eps = _armed(episodes, batches)
    keys = ["session", "batch", "setting", "arm", "task"]
    out = pd.concat([eps[keys], q[keys]]).drop_duplicates("session").reset_index(drop=True)
    for m in QUESTION_METRICS:
        x = _num(q, m)
        known = q[x.notna()]
        out[f"{m}_sum"] = out["session"].map(x[x.notna()].groupby(known["session"]).sum()).fillna(0.0)
        out[f"{m}_n"] = out["session"].map(known.groupby("session").size()).fillna(0).astype(float)
    for m in SESSION_METRICS:
        x = _num(eps, m)
        value = dict(zip(eps["session"][x.notna()], x[x.notna()]))
        out[f"{m}_sum"] = out["session"].map(value).fillna(0.0)
        out[f"{m}_n"] = out["session"].map(lambda s: float(s in value))
    return out


def _weights(strata: list, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, sessions): how often each session is drawn in each resample, the sessions of each stratum drawn with
    replacement, as many as it has (``stats.cluster_bootstrap``'s draws)."""
    groups: dict = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, len(strata)))
    for g in groups.values():
        draws = rng.choice(g, (n_boot, len(g)))
        np.add.at(w, (np.repeat(np.arange(n_boot), len(g)), draws.ravel()), 1)
    return w


def _mean(w: np.ndarray, s: np.ndarray, n: np.ndarray, mask: np.ndarray) -> np.ndarray | float:
    """The ratio of sums of the ``mask`` sessions under session weights ``w`` (NaN with nothing in the denominator)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ (s * mask)) / (w @ (n * mask))


def _estimate(terms: Terms, w: np.ndarray, s: np.ndarray, n: np.ndarray,
              size: np.ndarray) -> tuple[float, float, float]:
    """(estimate, lo, hi) of the sum of ``coef`` x the mean of each ``mask`` (``terms``); ``size``: each session's
    stratum size."""
    est = float(sum(c * _mean(np.ones(len(s)), s, n, m) for c, m in terms))
    involved = np.any([m for _, m in terms], axis=0)
    if math.isnan(est) or not (size[involved] >= 2).any():
        return est, math.nan, math.nan
    boot = sum(c * _mean(w, s, n, m) for c, m in terms)
    boot = boot[~np.isnan(boot)]
    if not boot.size:
        return est, math.nan, math.nan
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return est, float(lo), float(hi)


def _scopes(settings: set[str]) -> list[str]:
    rank = {s: i for i, s in enumerate(SETTINGS)}
    return sorted(settings, key=lambda s: (rank.get(s, len(rank)), s)) + [POOLED]


def _plan(sessions: pd.DataFrame) -> list[tuple[str, str, str, str, Terms]]:
    """(batch, scope, kind, term, terms) of every row of a metric (module doc)."""
    batch, arm, setting = (sessions[c].to_numpy() for c in ("batch", "arm", "setting"))
    present = [b for b in BATCHES if (batch == b).any()]
    settings = {b: set(setting[batch == b]) for b in present}

    def mask(b: str, a: str, scope: str) -> np.ndarray:
        return (batch == b) & (arm == a) & ((setting == scope) if scope != POOLED else True)

    out = []
    for b in present:
        for scope in _scopes(settings[b]):
            arms = [a for a in ARMS if mask(b, a, scope).any()]
            out += [(b, scope, "arm", a, [(1.0, mask(b, a, scope))]) for a in arms]
            out += [(b, scope, "contrast", f"{x}-{y}", [(1.0, mask(b, x, scope)), (-1.0, mask(b, y, scope))])
                    for x, y in CONTRASTS if x in arms and y in arms]
    if present != list(BATCHES):
        return out
    for scope in _scopes(settings["interval"] & settings["event"]):
        both = [a for a in ARMS if all(mask(b, a, scope).any() for b in BATCHES)]
        if "none" in both:  # drift between the batches
            out.append((CROSS, scope, "arm", "none", [(1.0, mask("event", "none", scope)),
                                                      (-1.0, mask("interval", "none", scope))]))
        out += [(CROSS, scope, "contrast", f"{x}-{y}", [(1.0, mask("event", x, scope)), (-1.0, mask("event", y, scope)),
                                                         (-1.0, mask("interval", x, scope)),
                                                         (1.0, mask("interval", y, scope))])
                for x, y in CONTRASTS if x in both and y in both]
    return out


def contrast_table(sessions: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                   strata: tuple[str, ...] = STRATA) -> pd.DataFrame:
    """The ``clock_contrasts.csv`` rows (module doc) of ``session_table``'s sessions: every metric's statistics from
    the same resamples."""
    if sessions.empty:
        return pd.DataFrame(columns=COLUMNS)
    keys = list(zip(*(sessions[c] for c in strata)))
    count = Counter(keys)
    size = np.array([count[k] for k in keys])
    w = _weights(keys, n_boot, seed)
    plan = _plan(sessions)
    rows = []
    for metric in METRICS:
        s, n = sessions[f"{metric}_sum"].to_numpy(float), sessions[f"{metric}_n"].to_numpy(float)
        for b, scope, kind, term, terms in plan:
            est, lo, hi = _estimate(terms, w, s, n, size)
            masks = [m for _, m in terms]
            rows.append({"batch": b, "scope": scope, "metric": metric, "kind": kind, "term": term, "estimate": est,
                         "lo": lo, "hi": hi, "n_sessions": int(np.any(masks, axis=0).sum()),
                         "n_questions": int(sum(n[m].sum() for m in masks)) if metric in QUESTION_METRICS else None})
    return pd.DataFrame(rows, columns=COLUMNS).astype({"n_questions": "Int64"})  # empty for a per-session metric


def summary_text(table: pd.DataFrame) -> str:
    """The pooled rows of the main metric and of the latency, each with its interval."""
    t = table[(table["scope"] == POOLED) & table["metric"].isin(("think_sec", "orch_latency_median_sec"))].copy()
    t["estimate [95%]"] = [f"{e:.2f}" if pd.isna(lo) else f"{e:.2f} [{lo:.2f}, {hi:.2f}]"
                           for e, lo, hi in zip(t["estimate"], t["lo"], t["hi"])]
    return t[["metric", "batch", "kind", "term", "estimate [95%]", "n_sessions", "n_questions"]].to_string(index=False)


def parse_batches(specs: list[str]) -> dict[str, tuple[str, ...]]:
    """``NAME=SWEEP[,SWEEP]`` each -> name -> sweeps; ValueError for a name not in ``BATCHES``, a name given twice or
    a sweep in two batches."""
    out: dict[str, tuple[str, ...]] = {}
    for spec in specs:
        name, _, sweeps = spec.partition("=")
        listed = tuple(x.strip() for x in sweeps.split(",") if x.strip())
        if name not in BATCHES or not listed:
            raise ValueError(f"--batch {spec!r}: expected NAME=SWEEP[,SWEEP] with NAME one of {', '.join(BATCHES)}")
        if name in out:
            raise ValueError(f"--batch {name} given twice")
        twice = [x for x in listed if any(x in v for v in out.values())]
        if twice:
            raise ValueError(f"--batch {name}: {', '.join(twice)} already in another batch")
        out[name] = listed
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m subagents_bench.analysis.clocks", description=__doc__.split("\n\n")[0])
    p.add_argument("analysis_dir", type=Path,
                   help="an analysis output dir over every batch (messages.csv, episodes.csv)")
    p.add_argument("--batch", action="append", required=True, metavar="NAME=SWEEP[,SWEEP]",
                   help="a batch (interval or event) and its sweeps; once per batch")
    p.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
    p.add_argument("--strata", default=",".join(STRATA),
                   help=f"bootstrap strata, of {', '.join(STRATA_KEYS)} (default {','.join(STRATA)})")
    args = p.parse_args(argv)
    try:
        batches = parse_batches(args.batch)
    except ValueError as e:
        p.error(str(e))
    strata = tuple(x.strip() for x in args.strata.split(",") if x.strip())
    if not strata or not set(strata) <= set(STRATA_KEYS):
        p.error(f"--strata {args.strata!r}: expected a comma list of {', '.join(STRATA_KEYS)}")
    paths = [args.analysis_dir / f for f in ("messages.csv", "episodes.csv")]
    missing = [str(x) for x in paths if not x.is_file()]
    if missing:
        print(f"[FAIL] not found: {' '.join(missing)}", flush=True)
        return 2
    sessions = session_table(*(pd.read_csv(x, low_memory=False) for x in paths), batches)
    if not len(sessions) or not sessions["think_sec_n"].sum():
        print(f"[FAIL] no answered question with think_sec in the sweeps of {' '.join(args.batch)}", flush=True)
        return 2
    table = contrast_table(sessions, n_boot=args.boot, strata=strata)
    out = args.analysis_dir / "clock_contrasts.csv"
    table.to_csv(out, index=False)
    print("thinking before answering, pooled over settings (seconds per question; contrasts: an arm's mean less "
          "another's; event-interval: event's contrast less interval's) and the orchestrator's median latency:")
    print(summary_text(table))
    print(f"table: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
