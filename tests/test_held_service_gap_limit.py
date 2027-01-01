"""A gap about a service that the task holds gets one free retry, not one for each session (2026-12-25)."""
from pathlib import Path
from unittest.mock import MagicMock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import services as services_mod
from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor

GAP = "OUT_OF_SCOPE [typst worker `src/stream.rs`]: the worker panics, and it needs its own task."


def test_a_repeated_held_service_gap_becomes_a_counted_failure(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(
        tmp_path, repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true",
          "services": ["typst"]}],
        rigor_level="vibe", name="held-gap", base_branch="develop", enable_agy=True)
    try:
        spec = services_mod.ServiceSpec("typst", "container", 50051, image="tangram-typst-compiler:sparky",
                                        build_context="tangram-typst")
        sup.services_config = services_mod.ServicesConfig({"typst": spec})
        sup._start_task_services = MagicMock(return_value=None)
        sup._open_service_channel = MagicMock(return_value=None)
        sessions = []

        def stage(task, stage, wt_path, findings, **_kw):
            sessions.append(int(store.read("/plan/tasks/T1/attempts") or 0))
            assert len(sessions) <= 5, "the free retry has no limit"
            if sessions[-1] >= 1:
                sup._task_update("T1", status="paused")
            return False, GAP, "claude-opus-5-6"

        sup._agent_stage = stage
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))
        sup._open_request = MagicMock()
        sup._open_ownership_gap_request = MagicMock()
        sup._run_task_body("T1")
        assert sessions[:2] == [0, 0]                                   # one free retry
        assert int(store.read("/plan/tasks/T1/attempts") or 0) >= 1     # then the failure counts
    finally:
        store.close()
        sup.tracking.close()
