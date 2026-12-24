"""A stop during the wait for a sibling lease keeps the review findings (2026-12-25: W04-FX1)."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor

TASK = {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/**"], "acceptance": "true"}
VERDICT = "HIGH: an admitted run can be stranded in src/runs.ts:47"


@pytest.mark.parametrize("ends_by", ["standdown", "pause"])
def test_findings_survive_the_lease_wait(tmp_path: Path, ends_by: str) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], rigor_level="fast", name="wait")
    try:
        def run_stage(task, stage, *a):
            return (False, VERDICT, None) if stage.name == "review-1" else (True, "ok", None)

        def wait(tid, conflicts):
            if ends_by == "standdown":
                sup._stopping = "standdown"
            else:
                sup._task_update(tid, status="paused")
            return False

        sup._run_stage = run_stage
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)
        sup._widen_unleased_or_collect_conflicts = mock.Mock(return_value=([], [("lib/other.ts", "T2")]))
        sup._wait_for_sibling_leases = mock.Mock(side_effect=wait)
        with mock.patch("jbi.supervisor._extract_widenable_paths", return_value=["lib/other.ts"]):
            sup._run_task_body("T1")
        assert sup._wait_for_sibling_leases.called
        if ends_by == "standdown":
            sup._stand_down_task("T1")
        assert store.read("/plan/tasks/T1/status") == "paused"
        assert VERDICT in "\n".join(store.read("/plan/tasks/T1/findings") or [])
        assert store.read("/plan/tasks/T1/resume_after") is None
    finally:
        store.close()
        sup.tracking.close()
