"""Tests for ready-task prioritization with lease waiters, stage progress, and aging."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import waves


def _task(tid: str, deps: list[str] | None = None, **extra) -> dict:
    return {
        "id": tid,
        "title": tid,
        "goal": f"Implement {tid}",
        "deps": list(deps or ()),
        "owns": [f"src/{tid}.ts"],
        "acceptance": "true",
        **extra,
    }


def test_prioritize_ready_prefers_task_unblocking_lease_waiters() -> None:
    """Task B with 3 lease waiters beats task A with 0 waiters; without a map the order stays unchanged."""
    plan = waves.compile_plan([_task("A"), _task("B")])
    assert waves.prioritize_ready(plan) == ["A", "B"]
    assert waves.prioritize_ready(plan, lease_waiters={"A": 0, "B": 3}) == ["B", "A"]


def test_prioritize_ready_combines_lease_waiters_and_dag_descendants() -> None:
    """blocked_total adds lease waiters and >=3 DAG descendants, then breaks ties by DAG descendants."""
    plan = waves.compile_plan([
        _task("A"),
        _task("B"),
        _task("C"),
        _task("A1", ["A"]),
        _task("A2", ["A"]),
        _task("A3", ["A"]),
        _task("C1", ["C"]),
        _task("C2", ["C"]),
    ])
    ordered = waves.prioritize_ready(plan, lease_waiters={"A": 0, "B": 4, "C": 3})
    assert ordered == ["B", "A", "C"]


def test_prioritize_ready_prefers_higher_stage_progress_on_tie() -> None:
    """When blocked_total and DAG descendants tie, tasks nearer to merge rank ahead."""
    plan = waves.compile_plan([_task("A"), _task("B"), _task("C")])
    plan["tasks"]["A"]["resume_after"] = None
    plan["tasks"]["B"]["resume_after"] = "acceptance"
    plan["tasks"]["C"]["resume_after"] = "dry-run"
    ordered = waves.prioritize_ready(
        plan,
        config={"rigor": "high", "profile": "balanced"},
        lease_waiters={"A": 0, "B": 0, "C": 0},
    )
    assert ordered == ["C", "B", "A"]


def test_prioritize_ready_aging_prevents_starvation() -> None:
    """Ready tasks gain one aging point per 2 hours so a 0-waiter task does not starve."""
    now_dt = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    plan = waves.compile_plan([_task("A"), _task("B"), _task("C")])
    plan["tasks"]["A"]["not_started"] = {
        "reason": "all 4 session places are in use",
        "since": (now_dt - timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    plan["tasks"]["B"]["not_started"] = {
        "reason": "all 4 session places are in use",
        "since": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    plan["tasks"]["C"]["not_started"] = {
        "reason": "all 4 session places are in use",
        "since": (now_dt - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    ordered = waves.prioritize_ready(
        plan,
        lease_waiters={"A": 0, "B": 3, "C": 0},
        now_ts=now_dt.timestamp(),
    )
    assert ordered == ["A", "B", "C"]
