"""A server that the kernel stops at its memory limit is not a failed attempt of the task (2026-12-25)."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import services as services_mod, supervisor as sup_mod, worktrees as wt
from tests.test_services_round2b import _make_repo_with_origin, _make_supervisor


@pytest.mark.parametrize("verdict, fault", [
    ("unit failed, result oom-kill, rc 15", "service memory limit"),
    ("unit failed, result exit-code, rc 1", None),
])
def test_acceptance_after_a_memory_kill(tmp_path: Path, verdict: str, fault: str | None) -> None:
    _origin, repo, base = _make_repo_with_origin(tmp_path)
    sup, store = _make_supervisor(tmp_path, repo, [
        {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"],
         "acceptance": "true", "services": ["ui"]}], rigor_level="vibe", name="memory-kill")
    try:
        sup.services_config = mock.MagicMock(home_allow=[])
        tree = wt.restore_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(tree, repo)
        lease = mock.MagicMock(sock_dir=tmp_path, running={"ui": SimpleNamespace(gate_id="27818")})
        lease.env.return_value = {}
        sup.services.gate = services_mod.Gate("gatectl")
        real_run = services_mod.subprocess.run

        def run(argv, *args, **kw):
            if argv[0] == "gatectl":
                rows = [{"id": 27818, "verdict": verdict}, {"id": 1, "verdict": "unit failed, result oom-kill"}]
                return SimpleNamespace(returncode=0, stdout=json.dumps({"finished": rows}), stderr="")
            return real_run(argv, *args, **kw)

        with mock.patch.object(sup.services, "up", return_value=lease), \
             mock.patch.object(sup.services, "release_after_acceptance"), \
             mock.patch.object(sup.services, "stop_code_backed"), \
             mock.patch.dict(sup.services.leases, {"A": lease}), \
             mock.patch.object(services_mod.subprocess, "run", side_effect=run), \
             mock.patch("jbi.supervisor.run_command",
                        return_value=mock.MagicMock(returncode=1, output="net::ERR_EMPTY_RESPONSE")), \
             mock.patch("claude_mux_lite.sandbox.acceptance_argv", return_value=["true"]):
            ok, detail = sup._run_acceptance_command(store.read("/plan/tasks/A"), tree)
        assert not ok and "ERR_EMPTY_RESPONSE" in detail
        assert sup_mod._infra_fault("acceptance", detail) == fault
    finally:
        store.close()
        sup.tracking.close()


def test_the_words_in_test_output_are_not_a_fault() -> None:
    text = "exit 1\nFAIL a.spec.ts\na service ended at its memory limit during acceptance: ui"
    assert sup_mod._infra_fault("acceptance", text) is None


def test_a_container_killed_at_its_limit_is_found_in_the_journal(tmp_path: Path) -> None:
    """GATE says "exit-code, rc 137" for a container, and later forgets the job (2026-12-26: W05-B7, W03-FX2)."""
    manager = services_mod.ServiceManager.__new__(services_mod.ServiceManager)
    manager._lock, manager.gate = threading.Lock(), services_mod.Gate("gatectl")
    running = {"mongo": SimpleNamespace(gate_id="31264", container="c1"),
               "redis": SimpleNamespace(gate_id="31265", container="c2"),
               "ui": SimpleNamespace(gate_id="31266", container=None)}
    manager.leases = {"A": SimpleNamespace(running=running)}

    def run(argv, *args, **kw):
        if argv[0] == "gatectl":
            return SimpleNamespace(returncode=0, stdout=json.dumps({"finished": []}), stderr="")
        code = 0 if "gate-job-31265.service" in argv else 137
        return SimpleNamespace(returncode=0, stdout=f"x: Main process exited, code=exited, status={code}/n/a", stderr="")

    with mock.patch.object(services_mod.subprocess, "run", side_effect=run):
        assert manager.memory_killed("A") == ["mongo"]


def test_a_dead_container_starts_again_on_up(tmp_path: Path) -> None:
    config = services_mod.parse_config({"version": 1, "services": {
        "mongo": {"kind": "container", "image": "mongo:7.0", "port": 27191, "health": {"kind": "tcp"}}}})
    manager = services_mod.ServiceManager.__new__(services_mod.ServiceManager)
    manager._lock, manager._stopping, manager.leases = threading.RLock(), threading.Event(), {}
    manager.clock, started, stopped, alive = (lambda: 0.0), [], [], {"value": True}
    lease = SimpleNamespace(running={}, root=tmp_path, last_used=0.0, worktree=None)

    def start(*a, **kw):
        started.append(1)
        return SimpleNamespace(container=f"c{len(started)}")

    with mock.patch.multiple(manager, create=True, _new_lease=lambda task: lease, _start=start,
                             _task_lock=lambda task: threading.RLock(), _alive=lambda r: alive["value"],
                             _stop_one=stopped.append, _checkout_pooled=lambda *a: None, _ensure_reaper=lambda ttl: None,
                             _write_manifest=lambda l: None, _prune_unused_snapshots=lambda l: None):
        for value in (True, True, False):
            alive["value"] = value
            manager.up("A", ["mongo"], "worktree", config=config, worktree=tmp_path)
    assert len(started) == 2 and [r.container for r in stopped] == ["c1"]
    assert lease.running["mongo"].container == "c2"
