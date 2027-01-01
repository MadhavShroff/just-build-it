"""A task never gets two services on one port (2026-12-25: S01-B5b held `ui` and `ui-prod`)."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import services as services_mod
from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor

CONFIG = services_mod.parse_config({"version": 1, "services": {
    "backend": {"kind": "process", "start": "true", "port": 4517},
    "redis": {"kind": "process", "start": "true", "port": 6391},
    "ui": {"kind": "process", "start": "true", "port": 3919, "depends_on": ["backend"]},
    "ui-prod": {"kind": "process", "start": "true", "port": 3919, "depends_on": ["backend"]}}})
GAP = "OUT_OF_SCOPE [.jbi/services.json service grant]: the task needs the services `ui` and `redis`."


def test_an_operator_list_with_two_services_on_one_port_is_refused() -> None:
    services_mod.validate_task_services(CONFIG, {"T1": {"services": ["backend", "ui-prod", "backend"]}})
    with pytest.raises(services_mod.ServicesConfigError, match="port 3919"):
        services_mod.validate_task_services(CONFIG, {"T1": {"services": ["ui-prod", "ui"]}})


@pytest.mark.parametrize("held,expected", [(["ui-prod"], ["ui-prod", "redis"]), (["backend"], ["backend", "redis", "ui"])])
def test_the_automatic_grant_leaves_out_a_service_on_a_held_port(tmp_path: Path, held, expected) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(
        tmp_path, repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true",
          "services": held}],
        rigor_level="vibe", name="port-clash", base_branch="develop", enable_agy=True)
    try:
        sup.services_config = CONFIG
        sup._start_task_services = MagicMock(return_value=None)
        sup._open_service_channel = MagicMock(return_value=None)

        def stage(task, stage, wt_path, findings, **_kw):
            stage_calls.append(1)
            if len(stage_calls) >= 2:
                sup._task_update("T1", status="paused")
            return False, GAP, "claude-opus-5-6"

        stage_calls: list[int] = []
        sup._agent_stage = stage
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))
        sup._open_request = MagicMock()
        sup._open_ownership_gap_request = MagicMock()
        sup._run_task_body("T1")
        assert sorted(store.read("/plan/tasks/T1/services")) == sorted(expected)
    finally:
        store.close()
        sup.tracking.close()
