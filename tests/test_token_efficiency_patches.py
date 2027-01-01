"""Unit tests for the Token Efficiency Meta-Audit patches (P0, P1, P2)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import models, rigor, supervisor, tracking
from tests.fixtures.fake_supervisor import make_fake_supervisor


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---- Patch 1 (P0): Per-lane consecutive-failure circuit breaker -----------------


def test_circuit_breaker_exponential_cooldown_and_reset():
    clock = _FakeClock()
    wall = _FakeClock(1_700_000_000.0)
    cd = models.ProviderCooldowns(clock=clock, wall_clock=wall)

    # First 2 failures do not trip the breaker.
    assert cd.record_failure("agy", "gemini-4-neon-high", "err-1") is None
    assert cd.record_failure("agy", "gemini-4-neon-high", "err-2") is None
    assert not cd.cooling("agy/gemini-4-neon-high")

    # 3rd consecutive failure within 10m trips 300s cooldown.
    assert cd.record_failure("agy", "gemini-4-neon-high", "err-3") == 300.0
    assert cd.cooling("agy/gemini-4-neon-high")
    assert 299.0 <= cd.remaining("agy/gemini-4-neon-high") <= 300.0

    # After cooldown expires, 3 more failures escalate to 900s.
    clock.advance(301.0)
    wall.advance(301.0)
    assert not cd.cooling("agy/gemini-4-neon-high")
    assert cd.record_failure("agy", "gemini-4-neon-high", "err-4") is None
    assert cd.record_failure("agy", "gemini-4-neon-high", "err-5") is None
    assert cd.record_failure("agy", "gemini-4-neon-high", "err-6") == 900.0

    # Next trip escalates to 3600s and caps at 3600s.
    clock.advance(901.0)
    wall.advance(901.0)
    for i in range(2):
        assert cd.record_failure("agy", "gemini-4-neon-high", f"err-7-{i}") is None
    assert cd.record_failure("agy", "gemini-4-neon-high", "err-9") == 3600.0

    # Success resets the trip counter back to 300s.
    clock.advance(3601.0)
    wall.advance(3601.0)
    cd.record_success("agy", "gemini-4-neon-high")
    assert cd.record_failure("agy", "gemini-4-neon-high", "after-ok-1") is None
    assert cd.record_failure("agy", "gemini-4-neon-high", "after-ok-2") is None
    assert cd.record_failure("agy", "gemini-4-neon-high", "after-ok-3") == 300.0


def test_circuit_breaker_window_expiry_and_simulator_ignored():
    clock = _FakeClock()
    cd = models.ProviderCooldowns(clock=clock, wall_clock=clock)

    assert cd.record_failure("agy", "gemini-4-neon-high", "f1") is None
    assert cd.record_failure("agy", "gemini-4-neon-high", "f2") is None
    # Advance past 10-minute window -> prior failures expire.
    clock.advance(601.0)
    assert cd.record_failure("agy", "gemini-4-neon-high", "f3") is None
    assert not cd.cooling("agy/gemini-4-neon-high")

    # Simulator never trips circuit breaker.
    for _ in range(5):
        assert cd.record_failure("simulator", "sim", "boom") is None
    assert not cd.cooling("simulator/sim")


# ---- Patch 2 (P0): Hard task-level dispatch cap ---------------------------------


def test_hard_dispatch_cap_escalates_even_on_provider_outage(tmp_path: Path):
    assert rigor.MAX_TOTAL_DISPATCHES == 25

    sup = make_fake_supervisor(run_dir=tmp_path)
    tid = "T-cap"
    task_doc = {
        "id": tid,
        "status": "running",
        "attempts": 2,
        "owns": ["a.py"],
        "stages": {},
        "attempt_history": [],
    }
    cfg = {"rigor": "fast", "profile": "balanced"}
    sup.store = MagicMock()
    sup.store.read.side_effect = lambda path: (
        task_doc if path == f"/plan/tasks/{tid}" else (
            "running" if path == f"/plan/tasks/{tid}/status" else (
                cfg if path == "/config" else None
            )
        )
    )
    sup.store.snapshot.return_value = (1, {"config": cfg})
    sup.tracking = MagicMock()
    sup.tracking.get_task.return_value = None
    sup.tracking.fleet.return_value = {"leases": [], "merges": []}
    sup.tracking.count_dispatches.return_value = 26  # exceeds MAX_TOTAL_DISPATCHES (25)
    sup.metrics = MagicMock()
    sup._stopping = ""
    sup._repo = tmp_path
    sup.run_dir = tmp_path
    sup._handovers = {}
    sup._guard_failed = set()
    sup._zero_work_reroute = set()
    sup._last_gate_results = {}
    sup.cooldowns = models.ProviderCooldowns()
    sup._capability_preflight = lambda _tid: True
    sup._acquire_task_lease_or_wait = lambda _tid, _wt: True
    sup._initial_lease_conflicts = lambda _tid, _owns: []
    sup._worktree_for = lambda _tid, _task: tmp_path / "worktrees" / tid
    sup._sync_with_origin_base = lambda *_a, **_kw: (True, [])
    sup.services_config = None
    sup.branch = "develop"
    sup.base_branch = "develop"
    sup._is_task_interrupted_by_pause = lambda _tid: False
    sup._stage_provider = lambda _tid, _stage, _att: "agy"
    sup._start_task_services = lambda _tid, _wt: None
    sup._end_task_services = lambda _tid: None
    sup._unresolved_conflict_files = lambda _wt: []
    sup._sync_base_branch = lambda _lvl=None: "develop"
    sup._stage_position = {}
    sup._taskkey = lambda *_a, **_kw: "k1"
    sup._task_cache = MagicMock()
    sup._task_cache.before.return_value = None
    sup._task_update = MagicMock()
    sup._open_request = MagicMock()
    sup._emit_task_terminal_metrics = MagicMock()
    sup._pause_task_for_quota = MagicMock()
    # Return a provider_outage (HTTP 429) from the stage.
    sup._run_stage = MagicMock(return_value=(False, "HTTP 429 rate limit exceeded", "gemini-4-neon-high"))

    with patch.object(supervisor.wt, "head", return_value="a" * 40), \
         patch.object(supervisor.wt, "git", return_value=""), \
         patch.object(supervisor.wt, "restore_worktree", return_value=tmp_path / "worktrees" / tid), \
         patch.object(supervisor.wt, "pin_git_metadata"), \
         patch.object(supervisor.wt, "prepare_worktree"):
        sup._run_task_body(tid)

    sup._open_request.assert_called_once()
    args = sup._open_request.call_args[0]
    assert args[0] == tid
    assert "hard dispatch cap exceeded (26 > 25)" in args[2][0]
    sup._emit_task_terminal_metrics.assert_called_once_with(tid, "request")
    sup._pause_task_for_quota.assert_not_called()


# ---- Patch 3 (P1): Preserve passed_gates on provider_outage ---------------------


def test_parallel_gate_fanout_preserves_passed_gates_on_provider_outage():
    sup = make_fake_supervisor()
    tid = "T-outage"
    head_sha = "b" * 40
    task_doc = {
        "id": tid,
        "size": "S",
        "attempts": 1,
        "commit": head_sha,
        "passed_gates": {},
        "failed_gates": [],
        "gate_base_commit": "",
        "review_rounds": 0,
    }
    committed: list[dict] = []

    def fake_commit(_kind, changes, _meta):
        # Capture ops from Changes
        snap = {}
        for op in changes.ops:
            path = op.get("path", "")
            if path.endswith("/passed_gates"):
                snap["passed_gates"] = op["value"]
            elif path.endswith("/failed_gates"):
                snap["failed_gates"] = op["value"]
            elif path.endswith("/gate_base_commit"):
                snap["gate_base_commit"] = op["value"]
        committed.append(snap)

    sup.store = MagicMock()
    sup.store.snapshot.return_value = (1, {"config": {"rigor": "high", "profile": "balanced"}})
    sup.store.read.return_value = {}
    sup.store.commit.side_effect = fake_commit
    sup.provider_pool = None
    sup.cooldowns = models.ProviderCooldowns()
    sup._folded_methodology = {}
    sup._last_gate_results = {}
    sup._stopping = ""
    sup._sync_base_branch = lambda _lvl=None: "develop"
    sup._has_empty_diff = lambda _wt, _b: False
    sup._task_touches_tier2 = lambda _wt, _t, _b: False
    sup._commit_exists = lambda _wt, rev: bool(rev)
    sup._delta_touches_tier2 = lambda _wt, _rev: False
    sup._delta_touches_tests = lambda _wt, _rev: False
    sup._stage_provider = lambda _tid, _stage, _att: "agy"

    dispatched_round1: list[str] = []

    def fake_agent_stage_r1(_task, stage, _wt, _findings, **_kw):
        dispatched_round1.append(stage.name)
        if stage.name == rigor.TEST_AUDIT_STAGE:
            return False, "HTTP 429 rate limit exceeded", "gemini-4-neon-high"
        return True, "ok", "gemini-4-neon-high"

    sup._agent_stage = fake_agent_stage_r1

    with patch.object(supervisor.wt, "head", return_value=head_sha), \
         patch.object(supervisor.wt, "discard_changes"), \
         patch.object(models, "select", return_value=models.Choice("agy", "gemini-4-neon-high", "L")):
        ok1, _detail1, _m1 = sup._parallel_gate_fanout(task_doc, "high", Path("/tmp/wt"), [])

    assert not ok1
    assert set(dispatched_round1) == {rigor.REVIEW_CASCADE_STAGE, rigor.SECURITY_STAGE, rigor.TEST_AUDIT_STAGE}
    assert committed[-1]["passed_gates"] == {
        rigor.REVIEW_CASCADE_STAGE: head_sha,
        rigor.SECURITY_STAGE: head_sha,
    }
    assert committed[-1]["failed_gates"] == [rigor.TEST_AUDIT_STAGE]

    # Retry on same head_rev: only the outage-failed gate (`test-audit`) should run.
    task_doc["passed_gates"] = dict(committed[-1]["passed_gates"])
    task_doc["failed_gates"] = list(committed[-1]["failed_gates"])
    task_doc["gate_base_commit"] = committed[-1]["gate_base_commit"]

    dispatched_round2: list[str] = []

    def fake_agent_stage_r2(_task, stage, _wt, _findings, **_kw):
        dispatched_round2.append(stage.name)
        return True, "ok", "gemini-4-neon-high"

    sup._agent_stage = fake_agent_stage_r2

    with patch.object(supervisor.wt, "head", return_value=head_sha), \
         patch.object(supervisor.wt, "discard_changes"), \
         patch.object(models, "select", return_value=models.Choice("agy", "gemini-4-neon-high", "L")):
        ok2, _detail2, _m2 = sup._parallel_gate_fanout(task_doc, "high", Path("/tmp/wt"), [])

    assert ok2
    assert dispatched_round2 == [rigor.TEST_AUDIT_STAGE]


# ---- Patch 4 (P2): Telemetry price table & methodology fold ---------------------


def test_tracking_cost_estimation_populates_cost_usd(tmp_path: Path):
    tr = tracking.Tracking(tmp_path / "fleet.db")
    base = "a" * 40
    tr.create_task(task_id="T1", title="t", goal="g", owns=["a.py"], branch="b", worktree=tmp_path, base_commit=base)
    d = tr.dispatch("T1", session_id="S1", owns=["a.py"], branch="b", worktree=tmp_path,
                    model="gemini-4-neon-high")
    did = d["dispatch_id"]

    # Recording tokens without cost_usd populates cost_usd from MODEL_PRICES_PER_M.
    tr.record_cost(did, input_tokens=1_000_000, output_tokens=100_000)
    row = tr.fleet()["costs"][0]
    assert row["cost_usd"] == 2.25  # 1.25 + 1.00

    # Explicit cost_usd is preserved and not overwritten by a subsequent token-only update.
    tr.record_cost(did, cost_usd=9.5)
    tr.record_cost(did, cache_read=500)
    row2 = tr.fleet()["costs"][0]
    assert row2["cost_usd"] == 9.5


def test_methodology_audit_folded_by_default_for_non_tier2():
    standard_task = {"id": "T1", "size": "S"}
    stages_std = rigor.parallel_gate_stages("high", task=standard_task, touches_tier2=False)
    names_std = [s.name for s in stages_std]
    assert rigor.METHODOLOGY_AUDIT_STAGE not in names_std
    assert names_std == [rigor.REVIEW_CASCADE_STAGE, rigor.SECURITY_STAGE, rigor.TEST_AUDIT_STAGE]

    # Tier-2 task keeps separate methodology-audit.
    tier2_task = {"id": "T2", "tier": 2}
    stages_t2 = rigor.parallel_gate_stages("high", task=tier2_task, touches_tier2=False)
    assert rigor.METHODOLOGY_AUDIT_STAGE in [s.name for s in stages_t2]

    # touches_tier2=True keeps separate methodology-audit.
    stages_path = rigor.parallel_gate_stages("high", task=standard_task, touches_tier2=True)
    assert rigor.METHODOLOGY_AUDIT_STAGE in [s.name for s in stages_path]
