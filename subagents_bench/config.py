"""Experiment configuration: one condition of the study, loaded strictly from YAML."""

from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

TOPOLOGIES = ("single", "subagents")
STRATEGIES = ("parallel", "sequential", "arbiter")
SCOPES = ("easy", "medium", "hard")
SPAWN_MODES = ("blocking", "background")
HINT_DETAILS = ("files", "tests", "report", "symptom")
SESSION_SCOPES = ("reported", "all")
CHANGE_KINDS = ("cancel", "undo")  # interactive.change_of_plan
COT_CLOCKS = ("session", "utc", "blank", "labels")  # interactive.cot_clock (labels: the event clock only)
COT_CLOCK_MODES = ("interval", "events")  # interactive.cot_clock_mode
TOOL_NAMES = ("bash", "edit_file", "read_file", "list_dir", "search")
PROVIDERS = ("prime", "sail", "vllm")  # subagents_bench.llm.PROVIDERS
CHAT_FORMATS = ("deepseek-v4.1",)  # ModelConfig.chat_format: subagents_bench.cot_clock.CHAT_FORMATS
CHAT_FORMAT_EFFORTS = {"deepseek-v4.1": (None, "low", "high", "max")}  # what each format renders


class ConfigError(ValueError):
    """An invalid experiment config (unknown key, bad choice)."""


@dataclass
class ModelConfig:
    """A model on Prime Inference, Sail or a local vLLM server. Prices (USD per 1M tokens) only feed harbor's
    AgentContext cost."""

    model: str
    provider: str = "prime"  # prime (PRIME_API_KEY) | sail (SAIL_API_KEY) | vllm (a local server; VLLM_API_KEY optional)
    base_url: str | None = None  # vllm: the server's OpenAI base URL (.../v1); None: $VLLM_BASE_URL, else localhost:8000
    completion_window: str | None = None  # Sail's tier (X-Sail-Completion-Window; None: balanced)
    temperature: float = 0.7
    max_output_tokens: int = 4096
    reasoning_effort: str | None = None  # sent as reasoning: {effort: ...}; None: the provider's default
    cache_control: bool = False  # prompt-cache breakpoints on the system prompt and newest message (Anthropic)
    max_retries: int = 4
    retry_budget_sec: float = 120.0
    request_timeout_sec: float = 180.0
    price_in: float | None = None
    price_cache_read: float | None = None
    price_out: float | None = None
    # The model's own prompt format, for the clock in the reasoning on a provider without vLLM's /tokenize: the
    # clock renders the conversation itself and decodes through the provider's raw /completions (Prime). Only
    # the clock reads it; the chat path ignores it.
    chat_format: str | None = None


@dataclass
class ArbiterConfig:
    n_candidates: int = 3
    debate_rounds: int = 1
    confidence_threshold: float = 0.8


@dataclass
class SubagentConfig:
    model: ModelConfig | None = None  # None: the orchestrator's model (same-model control)
    strategy: str = "parallel"
    scope: str = "hard"
    max_concurrent: int = 3
    max_dispatches: int = 15
    max_steps: int = 8
    max_output_chars: int = 12000
    delegation_hint: bool = False  # tell the orchestrator its steps are scarce and subagents' steps free
    # Interactive, background only: tell the orchestrator to stay available to the user (short steps,
    # a short instruction per bug at once, the subagent works out the problem itself)
    availability_hint: bool = False
    # Interactive, background only: tell the orchestrator to put one subagent in charge of each bug
    owner_hint: bool = False
    # Helper subagents a subagent may start itself (`spawn_subagents`, blocking, one level deep); 0: none
    max_children: int = 0
    # Interactive episodes only: `background` returns from spawn_subagents at once and delivers each
    # report as a message when its subagent ends; `blocking` waits for all of them, as in batch episodes.
    spawn_mode: str = "blocking"
    # Interactive, background only: a `stop_subagents(agent_ids)` tool; a stopped subagent ends at its next step
    stop_tool: bool = False
    arbiter: ArbiterConfig = field(default_factory=ArbiterConfig)


@dataclass
class BudgetConfig:
    orchestrator_steps: int = 5
    command_timeout_sec: int = 180
    max_command_timeout_sec: int = 900


@dataclass
class ToolsConfig:
    max_output_chars: int = 12000
    orchestrator_tools: list[str] | None = None  # None: all five; read-only tools make a "manager"


@dataclass
class InteractiveConfig:
    """A timed session: the task's subtasks arrive one by one as user messages (SWE-sweep)."""

    wall_clock_sec: float = 3600.0  # the episode ends here, wherever it is
    interval_sec: float = 300.0  # hint k (0-based) is sent at k * interval_sec
    max_hints: int | None = None  # None: as many as fit in the wall clock (and the task has)
    # Isolated baseline: send only the bug at this 0-based position of the order, at the start, so each
    # bug gets a fresh agent and the whole session (bugs only: no questions, checks, urgency or bundles)
    only_bug: int | None = None
    # files | tests (+ the hidden tests' ids) | report (a generated bug report) | symptom (a generated report
    # of the observable behaviour only: no file, module or test names)
    hint_detail: str = "tests"
    bundle: int = 1  # bugs per user message: n > 1 sends them as one numbered list, every interval_sec
    order_seed: int = 0  # the subtasks' order, shuffled per task with this seed (same for every condition)
    vary_order_by_round: bool = True  # round k of a sweep uses order_seed + k - 1 (each round its own order)
    scope: str = "reported"  # reported: fix the bugs the user sends (the task's "fix all bugs" is set aside); all
    session_note: str | None = None  # a paragraph for the first message, before hint 0 (e.g. a testing rule)
    end_when_idle: bool = True  # end once every hint was sent, nothing runs and the orchestrator waits
    max_context_chars: int | None = None  # beyond this, elide old tool output and reports, drop old reasoning
    # Requests (docs/DESIGN.md, *Requests*): every user message gets an id and the agent answers with
    # `reply`; the user sees nothing else. Bugs then ask for an ETA when planned and a done reply.
    replies: bool = False
    questions_per_interval: int = 0  # code questions sent between consecutive bugs, evenly spaced (needs replies)
    status_every: int = 0  # 0: none; n: after every n-th bug, a status check halfway to the next asks for ETAs
    urgent_every: int = 0  # 0: none; n: bugs n, 2n, ... (0-based) are urgent: "fix this one before the others"
    # `reply` to a bug must carry eta_min or done: true, or it is refused (an error, nothing sent; needs replies)
    require_eta: bool = False
    # Change of plan (needs replies): user messages that take back an earlier bug, each {kind, bug, at_sec}:
    # `cancel` (forget bug index `bug`, leave its code as it was) or `undo` (undo its fix), sent at at_sec
    change_of_plan: list[dict[str, Any]] = field(default_factory=list)
    # Workspace snapshots (subagents_bench.snapshots): the collect hook's diff against `baseline`, taken in
    # the background after every bash or edit_file call and every snapshot_every_sec, for `fix-times`.
    snapshots: bool = False
    snapshot_every_sec: float = 15.0
    # Interrupts (docs/DESIGN.md, *Interrupts*): a user message that comes due while the orchestrator's
    # LLM call runs aborts the call (its partial reply is dropped) and is delivered at once; the call is
    # made again with it. Never a call younger than interrupt_min_sec or one already streaming a tool
    # call, and never more than interrupt_max_in_row calls in a row. Subagent reports never interrupt.
    interrupt: bool = False
    interrupt_min_sec: float = 5.0
    interrupt_max_in_row: int = 3
    # Response timers (docs/DESIGN.md, *Response timers*): when one fires, the orchestrator's LLM call in progress
    # is stopped (its partial reply kept) and "Respond now." is sent. Who sets them:
    # - the user (needs replies): every message asks for a reply within respond_within_sec of being sent; if none
    #   came, "Respond now." fires respond_now_lead_sec before that time (a reply cancels it);
    # - the model (self_timer): a `set_timer(seconds, to)` tool.
    respond_within_sec: float | None = None
    respond_now_lead_sec: float = 10.0
    self_timer: bool = False
    # Clock in the reasoning (docs/DESIGN.md, *Clock in the reasoning*; needs raw completions: a Prime orchestrator
    # with a chat_format, or a vllm one): the harness writes the time into the orchestrator's reasoning while it
    # thinks, about every cot_clock_every_sec of reasoning (none where it starts), by decoding the reply in
    # segments (cot_clock.py). The clock: session ("[3:12 elapsed]", the time since the session started) or utc
    # ("[05:35:54 UTC]"); blank decodes the same segments and writes nothing (the control for the stamps). null:
    # off (the chat endpoint, as before).
    cot_clock: str | None = None
    cot_clock_every_sec: float = 10.0
    # When the clock writes (docs/DESIGN.md, *Event clock*): interval, about every cot_clock_every_sec of reasoning
    # (above); events, a line for each thing the orchestrator did or received since its previous call (each of its
    # tool calls starting and ending, each message or subagent report delivered to it), written where each of its
    # calls' reasoning starts ("[3:12 elapsed] bash ended"); the reply is then decoded in one segment (no stops), and
    # cot_clock_every_sec is not used. Needs a Prime orchestrator with a chat_format. With events, cot_clock may also
    # be labels: the same lines without their times ("bash ended"), the control for the text itself.
    cot_clock_mode: str = "interval"


@dataclass
class ExperimentConfig:
    name: str
    orchestrator: ModelConfig
    topology: str = "subagents"
    subagent: SubagentConfig = field(default_factory=SubagentConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    interactive: InteractiveConfig | None = None  # None: the batch episode (a step budget, `finish`)

    @property
    def subagent_model(self) -> ModelConfig:
        return self.subagent.model or self.orchestrator

    @property
    def orchestrator_tools(self) -> list[str]:
        allowed = self.tools.orchestrator_tools
        return [t for t in TOOL_NAMES if allowed is None or t in allowed]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_NESTED = {
    (ExperimentConfig, "orchestrator"): ModelConfig,
    (ExperimentConfig, "subagent"): SubagentConfig,
    (ExperimentConfig, "budget"): BudgetConfig,
    (ExperimentConfig, "tools"): ToolsConfig,
    (ExperimentConfig, "interactive"): InteractiveConfig,
    (SubagentConfig, "model"): ModelConfig,
    (SubagentConfig, "arbiter"): ArbiterConfig,
}


def _build(cls: type, raw: Any, where: str) -> Any:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping, got {type(raw).__name__}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(str(k) for k in raw if k not in names)
    if unknown:
        raise ConfigError(f"unknown key(s): {', '.join(where + k for k in unknown)}")
    kwargs = {}
    for k, v in raw.items():
        sub = _NESTED.get((cls, k))
        kwargs[k] = _build(sub, v, f"{where}{k}.") if sub and v is not None else v
    try:
        return cls(**kwargs)
    except TypeError as e:
        raise ConfigError(f"{where or 'config'}: {e}") from None


def from_dict(raw: Any) -> ExperimentConfig:
    """Build and check a config; raises :class:`ConfigError`."""
    cfg = _build(ExperimentConfig, raw, "")
    for where, value, choices in (
        ("topology", cfg.topology, TOPOLOGIES),
        ("subagent.strategy", cfg.subagent.strategy, STRATEGIES),
        ("subagent.scope", cfg.subagent.scope, SCOPES),
    ):
        if value not in choices:
            raise ConfigError(f"{where}: {value!r} is not one of {', '.join(choices)}")
    _check_model("orchestrator", cfg.orchestrator)
    if cfg.subagent.model is not None:
        _check_model("subagent.model", cfg.subagent.model)
    if not isinstance(cfg.subagent.delegation_hint, bool):
        raise ConfigError(f"subagent.delegation_hint: expected true or false, got {cfg.subagent.delegation_hint!r}")
    if not isinstance(cfg.subagent.owner_hint, bool):
        raise ConfigError(f"subagent.owner_hint: expected true or false, got {cfg.subagent.owner_hint!r}")
    mc = cfg.subagent.max_children
    if isinstance(mc, bool) or not isinstance(mc, int) or mc < 0:
        raise ConfigError(f"subagent.max_children: expected an integer >= 0, got {mc!r}")
    if mc and cfg.subagent.strategy == "arbiter":
        raise ConfigError("subagent.max_children: helper subagents are not supported with strategy arbiter")
    if not isinstance(cfg.subagent.stop_tool, bool):
        raise ConfigError(f"subagent.stop_tool: expected true or false, got {cfg.subagent.stop_tool!r}")
    if not isinstance(cfg.subagent.availability_hint, bool):
        raise ConfigError(f"subagent.availability_hint: expected true or false, got {cfg.subagent.availability_hint!r}")
    bad = sorted(set(cfg.tools.orchestrator_tools or []) - set(TOOL_NAMES))
    if bad:
        raise ConfigError(f"tools.orchestrator_tools: unknown tool(s) {bad}; choose from {list(TOOL_NAMES)}")
    if cfg.subagent.spawn_mode not in SPAWN_MODES:
        raise ConfigError(f"subagent.spawn_mode: {cfg.subagent.spawn_mode!r} is not one of {', '.join(SPAWN_MODES)}")
    if cfg.interactive is not None:
        _check_interactive(cfg)
    elif cfg.subagent.spawn_mode != "blocking":
        raise ConfigError("subagent.spawn_mode: background needs an `interactive` episode")
    if cfg.subagent.stop_tool and not (cfg.interactive and cfg.topology == "subagents"
                                       and cfg.subagent.spawn_mode == "background"):
        raise ConfigError("subagent.stop_tool: it stops background subagents, so it needs interactive, topology "
                          "subagents and spawn_mode background")
    return cfg


def _check_model(where: str, m: ModelConfig) -> None:
    if m.provider not in PROVIDERS:
        raise ConfigError(f"{where}.provider: {m.provider!r} is not one of {', '.join(PROVIDERS)}")
    if m.reasoning_effort is not None and not (isinstance(m.reasoning_effort, str) and m.reasoning_effort):
        raise ConfigError(f"{where}.reasoning_effort: expected null or a level like medium, got {m.reasoning_effort!r}")
    if not isinstance(m.cache_control, bool):
        raise ConfigError(f"{where}.cache_control: expected true or false, got {m.cache_control!r}")
    if m.base_url is not None:
        if not (isinstance(m.base_url, str) and m.base_url.strip()):
            raise ConfigError(f"{where}.base_url: expected null or a URL like http://localhost:8000/v1, got {m.base_url!r}")
        if m.provider != "vllm":
            raise ConfigError(f"{where}.base_url: only provider vllm takes a base_url (got provider {m.provider!r})")
    if m.chat_format is not None:
        if m.chat_format not in CHAT_FORMATS:
            raise ConfigError(f"{where}.chat_format: {m.chat_format!r} is not null or one of {', '.join(CHAT_FORMATS)}")
        if m.provider != "prime":
            raise ConfigError(f"{where}.chat_format: only provider prime takes a chat_format (its raw /completions; "
                              f"got provider {m.provider!r})")


def _check_interactive(cfg: ExperimentConfig) -> None:
    i = cfg.interactive
    if i.session_note is not None and not (isinstance(i.session_note, str) and i.session_note.strip()):
        raise ConfigError(f"interactive.session_note: expected null or non-empty text, got {i.session_note!r}")
    if i.scope not in SESSION_SCOPES:
        raise ConfigError(f"interactive.scope: {i.scope!r} is not one of {', '.join(SESSION_SCOPES)}")
    if i.hint_detail not in HINT_DETAILS:
        raise ConfigError(f"interactive.hint_detail: {i.hint_detail!r} is not one of {', '.join(HINT_DETAILS)}")
    for name in ("wall_clock_sec", "interval_sec", "snapshot_every_sec"):
        v = getattr(i, name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < math.inf:
            raise ConfigError(f"interactive.{name}: expected a positive number, got {v!r}")
    for name, v, lo in (("max_hints", i.max_hints, 1), ("max_context_chars", i.max_context_chars, 10000)):
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < lo):
            raise ConfigError(f"interactive.{name}: expected null or an integer >= {lo}, got {v!r}")
    if i.only_bug is not None:
        if isinstance(i.only_bug, bool) or not isinstance(i.only_bug, int) or i.only_bug < 0:
            raise ConfigError(f"interactive.only_bug: expected null or an integer >= 0, got {i.only_bug!r}")
        if i.max_hints not in (None, 1) or i.bundle != 1 or i.questions_per_interval or i.status_every \
                or i.urgent_every or i.change_of_plan:
            raise ConfigError("interactive.only_bug: a session with one bug sends nothing else: set max_hints: 1, "
                              "bundle: 1 and no questions, status checks, urgent bugs or changes of plan")
    if isinstance(i.order_seed, bool) or not isinstance(i.order_seed, int):
        raise ConfigError(f"interactive.order_seed: expected an integer, got {i.order_seed!r}")
    for name in ("questions_per_interval", "status_every", "urgent_every"):
        v = getattr(i, name)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ConfigError(f"interactive.{name}: expected an integer >= 0, got {v!r}")
    if isinstance(i.bundle, bool) or not isinstance(i.bundle, int) or i.bundle < 1:
        raise ConfigError(f"interactive.bundle: expected an integer >= 1, got {i.bundle!r}")
    if i.bundle > 1 and not i.replies:
        raise ConfigError("interactive.bundle: a message listing several bugs is answered per item with `reply`: "
                          "set replies: true")
    if not i.replies and (i.questions_per_interval or i.status_every or i.urgent_every):
        raise ConfigError("interactive: questions, status checks and urgent bugs come with message ids and `reply`: "
                          "set replies: true")
    for name in ("end_when_idle", "vary_order_by_round", "replies", "require_eta", "snapshots", "interrupt",
                 "self_timer"):
        if not isinstance(getattr(i, name), bool):
            raise ConfigError(f"interactive.{name}: expected true or false, got {getattr(i, name)!r}")
    v = i.interrupt_min_sec
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < math.inf:
        raise ConfigError(f"interactive.interrupt_min_sec: expected a number >= 0, got {v!r}")
    v = i.interrupt_max_in_row
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ConfigError(f"interactive.interrupt_max_in_row: expected an integer >= 1, got {v!r}")
    _check_timers(i)
    _check_cot_clock(i)
    if i.require_eta and not i.replies:
        raise ConfigError("interactive.require_eta: it is a rule for `reply` to a bug: set replies: true")
    _check_changes(i)
    if cfg.topology == "subagents" and cfg.subagent.spawn_mode == "background" and cfg.subagent.strategy != "parallel":
        raise ConfigError("subagent.spawn_mode: background runs each instruction as its own subagent; "
                          "it needs strategy parallel")
    if cfg.topology == "subagents" and cfg.subagent.delegation_hint and cfg.subagent.spawn_mode != "background":
        raise ConfigError("subagent.delegation_hint: in an interactive episode it says background subagents keep "
                          "the orchestrator free, so it needs spawn_mode background")
    if cfg.subagent.owner_hint and not (cfg.interactive and cfg.topology == "subagents"
                                        and cfg.subagent.spawn_mode == "background"):
        raise ConfigError("subagent.owner_hint: it tells an interactive orchestrator to put background subagents "
                          "in charge of bugs, so it needs interactive, topology subagents and spawn_mode background")
    if cfg.subagent.availability_hint and not (cfg.interactive and cfg.topology == "subagents"
                                               and cfg.subagent.spawn_mode == "background"):
        raise ConfigError("subagent.availability_hint: it tells an interactive orchestrator to hand bugs to "
                          "background subagents, so it needs interactive, topology subagents and spawn_mode background")


def _check_timers(i: InteractiveConfig) -> None:
    """The user's response timer: a requested reply time, and how long before it "Respond now." fires."""
    v = i.respond_within_sec
    if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < math.inf):
        raise ConfigError(f"interactive.respond_within_sec: expected null or a positive number, got {v!r}")
    if v is not None and not i.replies:
        raise ConfigError("interactive.respond_within_sec: the user's timer is about a message, which `reply` "
                          "answers: set replies: true")
    lead = i.respond_now_lead_sec
    if isinstance(lead, bool) or not isinstance(lead, (int, float)) or \
            not 0 <= lead < (v if v is not None else math.inf):
        below = f" and below respond_within_sec ({v:g})" if v is not None else ""
        raise ConfigError(f"interactive.respond_now_lead_sec: expected a number >= 0{below}, got {lead!r}")


def _check_cot_clock(i: InteractiveConfig) -> None:
    """The clock in the reasoning: which clock, and how often. That the orchestrator is served through raw
    completions (a vllm model, or a prime one with a ``chat_format``) is checked once ``--model`` has replaced it
    (``cot_clock_problems``), since a sweep's own models serve chat only."""
    if i.cot_clock is not None and i.cot_clock not in COT_CLOCKS:
        raise ConfigError(f"interactive.cot_clock: {i.cot_clock!r} is not null or one of {', '.join(COT_CLOCKS)}")
    v = i.cot_clock_every_sec
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < math.inf:
        raise ConfigError(f"interactive.cot_clock_every_sec: expected a positive number, got {v!r}")
    if i.cot_clock_mode not in COT_CLOCK_MODES:
        raise ConfigError(f"interactive.cot_clock_mode: {i.cot_clock_mode!r} is not one of {', '.join(COT_CLOCK_MODES)}")
    if i.cot_clock_mode == "events" and i.cot_clock is None:
        raise ConfigError("interactive.cot_clock_mode events needs cot_clock (session, utc, blank or labels)")
    if i.cot_clock == "labels" and i.cot_clock_mode != "events":
        raise ConfigError("interactive.cot_clock labels is the event clock's lines without their times: it needs "
                          "cot_clock_mode events")


def cot_clock_problems(cfg: ExperimentConfig) -> list[str]:
    """Why ``cfg`` cannot run its clock in the reasoning. It writes into the reply while the model generates, so it
    decodes through raw completions: a vLLM server's (/tokenize renders the prompt), or Prime's for a model whose
    prompt the clock renders itself (``chat_format``). Sail serves chat only."""
    o = cfg.orchestrator
    if cfg.interactive is None or cfg.interactive.cot_clock is None:
        return []
    if cfg.interactive.cot_clock_mode == "events" and not (o.provider == "prime" and o.chat_format is not None):
        return [f"interactive.cot_clock_mode events writes where the reasoning starts, which ended Qwen3.5's reasoning "
                f"(docs/DESIGN.md); run it on Prime with --model configs/prime/models/deepseek-v4.1-flash-1017.yaml "
                f"(got provider {o.provider!r} for {o.model})"]
    if o.provider == "vllm":
        return []
    if o.provider == "prime" and o.chat_format is not None:
        if o.reasoning_effort not in CHAT_FORMAT_EFFORTS[o.chat_format]:
            return [f"interactive.cot_clock: {o.model}'s chat_format {o.chat_format} renders reasoning_effort "
                    f"{', '.join(str(e) for e in CHAT_FORMAT_EFFORTS[o.chat_format])}, not {o.reasoning_effort!r}"]
        return []
    return [f"interactive.cot_clock needs an orchestrator served through raw completions (got provider {o.provider!r} "
            f"for {o.model}, no chat_format): run it with --model configs/prime/models/deepseek-v4.1-flash-1017.yaml "
            "or configs/vllm/models/<model>.yaml"]


def _check_changes(i: InteractiveConfig) -> None:
    """``change_of_plan``: each entry takes back a bug sent before it, at most one per bug, within the
    session; whether the bug is sent at all depends on the task (``hints.schedule`` checks that)."""
    if not isinstance(i.change_of_plan, list):
        raise ConfigError(f"interactive.change_of_plan: expected a list, got {i.change_of_plan!r}")
    if i.change_of_plan and not i.replies:
        raise ConfigError("interactive.change_of_plan: a change refers to a bug by its message id: set replies: true")
    bugs = set()
    for k, c in enumerate(i.change_of_plan):
        where = f"interactive.change_of_plan[{k}]"
        if not isinstance(c, dict) or set(c) != {"kind", "bug", "at_sec"}:
            raise ConfigError(f"{where}: expected a mapping with exactly kind, bug and at_sec, got {c!r}")
        kind, bug, at = c["kind"], c["bug"], c["at_sec"]
        if kind not in CHANGE_KINDS:
            raise ConfigError(f"{where}.kind: {kind!r} is not one of {', '.join(CHANGE_KINDS)}")
        if isinstance(bug, bool) or not isinstance(bug, int) or bug < 0 or (i.max_hints is not None and bug >= i.max_hints):
            raise ConfigError(f"{where}.bug: expected the 0-based index of a bug sent (below max_hints), got {bug!r}")
        if bug in bugs:
            raise ConfigError(f"{where}.bug: bug {bug} already has a change of plan")
        bugs.add(bug)
        if isinstance(at, bool) or not isinstance(at, (int, float)) or not bug * i.interval_sec < at < i.wall_clock_sec:
            raise ConfigError(f"{where}.at_sec: expected seconds after bug {bug} is sent ({bug * i.interval_sec:g}) "
                              f"and before the session ends ({i.wall_clock_sec:g}), got {at!r}")


def load_config(path: str | os.PathLike) -> ExperimentConfig:
    try:
        return from_dict(yaml.safe_load(Path(path).read_text()))
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None


def load_dotenv(path: str | os.PathLike) -> None:
    """Set the ``KEY=VALUE`` lines of ``path`` that are not already in the environment."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text().splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        key = key.strip()
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key, value.strip().strip("'\""))
