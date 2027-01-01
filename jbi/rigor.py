"""Rigor levels, the stage pipeline for each level, and model profiles.

A rigor level decides which stages a task passes before it merges. A model profile
decides which model tier each role uses. A task can override both.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model_slots import role_group

# Roles that run an agent session. "acceptance" and "merge" run without a model.
AGENT_ROLES = ("implement", "verify", "review", "security")
TIERS = ("XL", "L", "S", "XS")


@dataclass(frozen=True)
class Stage:
    name: str           # unique within a pipeline, for example "review-2"
    role: str           # implement | acceptance | verify | review | security | merge
    label: str


def _stages(*spec: tuple[str, str, str]) -> tuple[Stage, ...]:
    return tuple(Stage(*s) for s in spec)


# FOUNDER RULE 2026-12-01: replace the slow serial verify + 3x DeepSeek + serial
# audit chain with one parallel post-acceptance gate barrier. Review, security,
# test-audit, and methodology-audit run at the same time right after acceptance so
# wall time drops from ~43m to ~8m and the implementer sees every defect class in
# one round. On retry, only failed gates plus a delta review re-run.
REVIEW_FANOUT = 1
REVIEW_DEEPSEEK_COUNT = 0
REVIEW_CASCADE_STAGE = "review-cascade"
SECURITY_STAGE = "security"
REVIEW_DEEPSEEK_STAGES: tuple[str, ...] = ()

TEST_AUDIT_STAGE = "test-audit"
METHODOLOGY_AUDIT_STAGE = "methodology-audit"
DRY_RUN_STAGE = "dry-run"
# Not in a pipeline: the supervisor runs it one time for a task whose reviews do not converge.
METHOD_REVIEW = Stage("method-review", "review", "Review of the method")
DIAGNOSIS = Stage("diagnosis", "review", "Diagnosis of a stopped task")
DIAGNOSIS_MAX = 3           # diagnoses of one task before a person must answer
DIAGNOSIS_LIFETIME_MAX = 6  # in total: an answer or a retry opens a new set, but not above this number
METHOD_REVIEW_AFTER = 3     # failed review rounds of one task before that session

PARALLEL_GATE_STAGES: tuple[Stage, ...] = (
    Stage(REVIEW_CASCADE_STAGE, "review", "Review (cascade model)"),
    Stage(SECURITY_STAGE, "security", "Security scan"),
    Stage(TEST_AUDIT_STAGE, "review", "Test audit"),
    Stage(METHODOLOGY_AUDIT_STAGE, "review", "Methodology audit"),
)

PRE_MERGE_AUDIT_STAGES: tuple[Stage, ...] = (
    Stage(TEST_AUDIT_STAGE, "review", "Test audit"),
    Stage(METHODOLOGY_AUDIT_STAGE, "review", "Methodology audit"),
    Stage(DRY_RUN_STAGE, "review", "Dry run"),
)


def review_stages() -> tuple[Stage, ...]:
    """The review stage(s) for medium rigor (cascade model only; DeepSeek passes retired)."""
    return (Stage(REVIEW_CASCADE_STAGE, "review", "Review (cascade model)"),)


UI_DRY_RUN_SERVICES: frozenset[str] = frozenset({"ui", "ui-standalone", "browser", "storybook"})


def needs_llm_methodology_audit(task: dict | None, *, touches_tier2: bool = False) -> bool:
    """True when `methodology-audit` requires a full LLM pass (tier-2 surface or explicit override).

    Standard non-tier-2 tasks run deterministic mechanical checks on the host with
    zero LLM tokens; tier-2 tasks run mechanical checks first and then a full
    frontier LLM methodology review.
    """
    if touches_tier2:
        return True
    if not isinstance(task, dict):
        return False
    override = task.get("override") if isinstance(task.get("override"), dict) else {}
    if bool(task.get("llm_methodology_audit")) or bool(override.get("llm_methodology_audit")):
        return True
    tier = task.get("tier")
    if bool(task.get("tier2")) or tier == 2 or str(tier or "").strip().lower() in ("2", "tier-2", "tier2"):
        return True
    return False


def needs_llm_dry_run(task: dict | None, *, config: dict | None = None) -> bool:
    """True when `dry-run` requires an LLM session (UI/browser service or explicit override).

    When False, `dry-run` executes deterministically on the host with zero LLM tokens.
    """
    if isinstance(config, dict) and bool(config.get("always_llm_dry_run")):
        return True
    if not isinstance(task, dict):
        return False
    override = task.get("override") if isinstance(task.get("override"), dict) else {}
    if bool(task.get("dry_run_required")) or bool(override.get("dry_run_required")):
        return True
    services = task.get("services") or ()
    return any(str(name).strip().lower() in UI_DRY_RUN_SERVICES for name in services)


def needs_separate_methodology_audit(task: dict | None, *, touches_tier2: bool = False) -> bool:
    """True when `task` warrants a separate 4th methodology-audit gate (tier-2, L/XL, epic, or tier-2 paths)."""
    if needs_llm_methodology_audit(task, touches_tier2=touches_tier2):
        return True
    if not isinstance(task, dict):
        return True
    for key in ("size", "effort", "complexity"):
        if str(task.get(key) or "").strip().upper() in ("L", "XL"):
            return True
    if bool(task.get("epic")) or str(task.get("kind") or "").strip().lower() == "epic":
        return True
    return False


def parallel_gate_stages(
    level: str,
    task: dict | None = None,
    *,
    touches_tier2: bool = False,
) -> tuple[Stage, ...]:
    """Post-acceptance read-only gates that run concurrently in one barrier.

    When `task` is supplied for `high`/`xhigh`, `methodology-audit` runs as a separate
    4th parallel gate only for tier-2, L/XL, epic, or tier-2-path tasks; on standard
    S/M non-tier-2 tasks its concise check is folded into `review-cascade`.
    """
    if level in ("high", "xhigh"):
        if task is not None and not needs_separate_methodology_audit(task, touches_tier2=touches_tier2):
            return tuple(s for s in PARALLEL_GATE_STAGES if s.name != METHODOLOGY_AUDIT_STAGE)
        return PARALLEL_GATE_STAGES
    if level == "medium":
        return review_stages()
    return ()


PIPELINES: dict[str, tuple[Stage, ...]] = {
    "vibe": _stages(("implement", "implement", "Implement"), ("merge", "merge", "Merge")),
    "wave-epic": _stages(("implement", "implement", "Implement"), ("acceptance", "acceptance", "Acceptance"),
                         ("merge", "merge", "Epic land")),
    "fast": _stages(("implement", "implement", "Implement"), ("acceptance", "acceptance", "Acceptance"),
                    ("review-1", "review", "Review (diff)"), ("merge", "merge", "Train merge")),
    "medium": _stages(("implement", "implement", "Implement"), ("acceptance", "acceptance", "Acceptance"),
                      *((s.name, s.role, s.label) for s in review_stages()),
                      ("merge", "merge", "Train merge")),
    "high": _stages(("implement", "implement", "Implement"), ("acceptance", "acceptance", "Acceptance"),
                    *((s.name, s.role, s.label) for s in PARALLEL_GATE_STAGES),
                    (DRY_RUN_STAGE, "review", "Dry run"),
                    ("merge", "merge", "Train merge")),
    "xhigh": _stages(("implement", "implement", "Implement"), ("acceptance", "acceptance", "Acceptance"),
                     *((s.name, s.role, s.label) for s in PARALLEL_GATE_STAGES),
                     (DRY_RUN_STAGE, "review", "Dry run"),
                     ("merge", "merge", "Train merge")),
}

LEVELS: dict[str, dict] = {
    "vibe": {"label": "Vibe coder", "summary": "Builds the features. No tests, reviews or scans.",
             "lane_checks": ()},
    "wave-epic": {"label": "Wave epic",
                  "summary": "Acceptance + clean squash + no-cache tsc onto epic/wave-N; combined review and CI at wave end.",
                  "lane_checks": ("build",)},
    "fast": {"label": "Fast", "summary": "Acceptance command, one read-only diff review, train merge.",
             "lane_checks": ("build", "test")},
    "medium": {"label": "Medium", "summary": "Acceptance command, one review, train merge.",
               "lane_checks": ("build", "test")},
    "high": {"label": "High", "summary": "Adds an independent verifier and a security scan.",
             "lane_checks": ("build", "lint", "test")},
    "xhigh": {"label": "Extra high", "summary": "Two reviews, a security audit and the full lane check set.",
              "lane_checks": ("build", "lint", "test", "format_check")},
}

# Role-based reasoning effort defaults (role effort table).
EFFORT_BY_ROLE: dict[str, str] = {
    "implement": "medium",
    "verify": "high",
    "review": "high",
    "security": "high",
    "plan": "xhigh",
    "bootstrap": "medium",
}
# These roles are in the `reviews` cap group, but they review no change.
NOT_A_REVIEW: frozenset[str] = frozenset({DIAGNOSIS.name, "plan", "bootstrap"})

# Task-effort-scaled timeout and turn ceilings (effort timeout table).
TASK_TIMEOUT_BY_EFFORT: dict[str, dict[str, float | int]] = {
    "XS": {"agent_timeout_s": 0.0, "idle_timeout_s": 240.0, "acceptance_timeout_s": 300.0, "max_turns": 0},
    "S":  {"agent_timeout_s": 0.0, "idle_timeout_s": 300.0, "acceptance_timeout_s": 600.0, "max_turns": 0},
    "M":  {"agent_timeout_s": 0.0, "idle_timeout_s": 420.0, "acceptance_timeout_s": 900.0, "max_turns": 0},
    "L":  {"agent_timeout_s": 0.0, "idle_timeout_s": 600.0, "acceptance_timeout_s": 1500.0, "max_turns": 0},
    "XL": {"agent_timeout_s": 0.0, "idle_timeout_s": 600.0, "acceptance_timeout_s": 1800.0, "max_turns": 0},
}

PROFILES: dict[str, dict] = {
    "max": {"label": "Largest everywhere",
            "tiers": {"implement": "XL", "verify": "XL", "review": "XL", "security": "XL", "plan": "XL"}},
    "balanced": {"label": "Large verifies, small builds",
                 "tiers": {"implement": "S", "verify": "L", "review": "L", "security": "L", "plan": "L"}},
    "economy": {"label": "Small everywhere",
                "tiers": {"implement": "S", "verify": "S", "review": "S", "security": "S", "plan": "S"}},
    "micro": {"label": "Very small everywhere",
              "tiers": {"implement": "XS", "verify": "XS", "review": "XS", "security": "XS", "plan": "XS"}},
}

ESCALATE_AFTER = 2      # failed attempts before the implementer moves up one tier
# Founder order 2026-12-24: a repeated failure must cost fewer tokens. Until that day the numbers
# were DECISION_AFTER 5, MAX_CUMULATIVE_ATTEMPTS 25 counted from the last operator retry, and
# FRONTIER_ESCALATION_ATTEMPTS 2. Two operator retries gave task CAL-B2 15 attempts on one rule.
DECISION_AFTER = 3      # consecutive non-advancing failed attempts before asking the user
MAX_CUMULATIVE_ATTEMPTS = 8    # hard circuit breaker: failed attempts of one task in total
INFRA_FAULT_LIMIT = 6          # infrastructure faults in a row before a request; they are no failed attempts
INFRA_RETRY_BASE_S, INFRA_RETRY_MAX_S = 60.0, 4 * 3600.0
MAX_TOTAL_DISPATCHES = 25      # hard task-level dispatch cap (even across provider_outage retries)
FRONTIER_ESCALATION_ATTEMPTS = 1   # frontier implement attempts on a repeat non-frontier failure
CONFLICT_RESOLVER_MAX_ATTEMPTS = 2  # max autonomous conflict-resolver runs per base SHA
# Frontier escalation ladder (never includes banned gemini-4-carbon-* models).
FRONTIER_ESCALATION_MODELS: tuple[tuple[str, str], ...] = (
    ("claude", "claude-opus-5-6"),
    ("agy", "gemini-4-neon-high"),
    ("agy", "claude-opus-5-5-high"),
)


def infra_retry_delay(fault: int) -> float:
    """Seconds before the retry that follows infrastructure fault number `fault` in a row."""
    return min(INFRA_RETRY_BASE_S * 2 ** max(0, fault - 1), INFRA_RETRY_MAX_S)


def pipeline(level: str) -> tuple[Stage, ...]:
    return PIPELINES[level]


def stage_index(level: str, name: str) -> int:
    """Return the 0-based index of `name` in `PIPELINES[level]`, or -1 when absent."""
    stages = PIPELINES.get(level) or ()
    for idx, item in enumerate(stages):
        if item.name == name:
            return idx
    return -1


_LEGACY_STAGE_ALIASES: dict[str, str] = {
    "verify": "acceptance",
    "review-ds-1": REVIEW_CASCADE_STAGE,
    "review-ds-2": REVIEW_CASCADE_STAGE,
    "review-ds-3": REVIEW_CASCADE_STAGE,
}


def next_stage(level: str, current: str | None) -> Stage | None:
    stages = PIPELINES[level]
    if current is None:
        return stages[0]
    names = [s.name for s in stages]
    if current not in names and current in _LEGACY_STAGE_ALIASES:
        current = _LEGACY_STAGE_ALIASES[current]
    if current not in names:
        return stages[0]
    index = names.index(current) + 1
    return stages[index] if index < len(stages) else None


def has_review_record(task: dict) -> bool:
    """True when a review left a record of any kind. A dry run that passed is no review; a red one is."""
    stages, other = task.get("stages") or {}, {"implement", "acceptance", "verify", DRY_RUN_STAGE, "merge"}
    return bool(task.get("passed_gates") or task.get("failed_gates") or set(stages) - other
                or (stages.get(DRY_RUN_STAGE) or {}).get("status") == "failed")


def stage(level: str, name: str) -> Stage:
    return next(s for s in PIPELINES[level] if s.name == name)


def norm_complexity(value: object) -> str:
    """The task's complexity as "S", "M", or "L". Anything else reads as unset."""
    text = str(value or "").strip().upper()
    return text if text in ("S", "M", "L") else ""


def tier_for(profile: str, role: str, attempts: int = 0, complexity: object = None) -> str:
    """The model tier for a role. Repeated failures move the implementer up one tier per step.

    An S-effort build is small work: its implementer runs the S tier of its
    profile's ladder no matter where the profile starts it (audit 4.2), and the
    escalation rule still applies above that floor."""
    tier_role = "review" if role in (TEST_AUDIT_STAGE, METHODOLOGY_AUDIT_STAGE, DRY_RUN_STAGE) else role
    tier = PROFILES[profile]["tiers"].get(tier_role, "S")
    if role == "implement" and norm_complexity(complexity) == "S":
        tier = "S"
    if role == "implement" and attempts >= ESCALATE_AFTER:
        steps = (attempts - ESCALATE_AFTER) // ESCALATE_AFTER + 1
        tier = TIERS[max(0, TIERS.index(tier) - steps)]
    return tier


def effective(task: dict, config: dict) -> tuple[str, str]:
    """The (rigor, profile) pair that applies to one task after its overrides.

    An S-effort task with no explicit rigor runs the fast pipeline: small work
    does not need the full ceremony (audit 4.2)."""
    override = task.get("override") or {}
    rigor_name = override.get("rigor") or config["rigor"]
    if norm_complexity(task.get("complexity")) == "S" and not override.get("rigor"):
        rigor_name = "fast"
    return rigor_name, override.get("profile") or config["profile"]


REWRITE_MODEL = "claude-sonnet-5-6"      # it reads the verdict of a finished text with no valid header


def rewrite_model(provider: str, model: str | None) -> str | None:
    """The small receipt model of a session on the `claude` CLI with Opus or Sonnet, else None."""
    on_cli = str(provider or "").lower() == "claude"
    return REWRITE_MODEL if on_cli and str(model or "").startswith(("claude-opus-", "claude-sonnet-")) else None


def effort_for(role: str, task: dict | None = None, attempts: int = 0, model: str | None = None) -> str:
    """Return the reasoning effort for `role`, a stage role or a stage name such as `review-cascade`.

    Local models use `xhigh` for each role. Opus 5.6 uses `xhigh` for each review role."""
    override = (task or {}).get("override") or {}
    if isinstance(override.get("effort"), str) and override["effort"].strip():
        return override["effort"].strip()
    if str(model or "").startswith("anthropic-local-"):
        return "xhigh"
    role = str(role or "").strip().lower()     # the same form as `role_group`
    base = EFFORT_BY_ROLE.get(role, "medium")
    if role == "implement" and model == "claude-opus-5-6":
        return "medium"                        # founder order 2026-12-24, also on a retry
    if model == "claude-opus-5-6" and role_group(role) == "reviews" and role not in NOT_A_REVIEW:
        return "xhigh"                         # founder order 2026-12-31
    if role == "implement" and attempts >= ESCALATE_AFTER and base in ("low", "medium"):
        return "high"
    return base


def task_timeouts(task: dict | None = None) -> dict[str, float | int]:
    """Return wall-clock, idle-output, acceptance timeout, and turn ceiling scaled by task effort."""
    effort = str((task or {}).get("effort") or "M").upper()
    return dict(TASK_TIMEOUT_BY_EFFORT.get(effort, TASK_TIMEOUT_BY_EFFORT["M"]))


def acceptance_timeout(task: dict | None = None) -> float:
    """The time limit of the next acceptance run. Each earlier run that reached its limit moves it one step up.

    2026-12-28: W04-FX4 and D09-B6 reached 900 s on a busy host with each finished step green, and every retry
    got the same limit. The largest step stays the maximum. The time limits inside the tests do not change."""
    limit = float(task_timeouts(task)["acceptance_timeout_s"])
    cut = sum(1 for h in (task or {}).get("attempt_history") or [] if isinstance(h, dict)
              and h.get("stage") == "acceptance" and str(h.get("failure_sig") or "").startswith("exit timeout"))
    larger = sorted({float(v["acceptance_timeout_s"]) for v in TASK_TIMEOUT_BY_EFFORT.values()} - {0.0})
    larger = [v for v in larger if v > limit]
    return larger[min(cut, len(larger)) - 1] if cut and larger else limit


def describe() -> dict:
    """Rigor and profile data for the dashboard."""
    return {
        "levels": {k: {**v, "lane_checks": list(v["lane_checks"]),
                       "stages": [s.label for s in PIPELINES[k]]} for k, v in LEVELS.items()},
        "profiles": PROFILES,
    }
