"""Change D1: GATE wait backoff, log deduplication, lease release after 120s, and scheduler room checks."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import rigor, services as services_mod, supervisor as sup_mod, worktrees as wt
from jbi.store import Changes
from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor

REFUSAL = "api: GATE refused jbi-svc-T1-api: rejected: cap 4G exceeds free budget 1G (committed 115G of 116G)"


class _FakeClock:
    """Instant clock for `jbi.supervisor.time`: sleep advances monotonic time without real waiting."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.buckets: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if not self.buckets:
            self.buckets.append(0.0)
        self.buckets[-1] += seconds

    def next_attempt(self) -> None:
        self.buckets.append(0.0)


def _write_services(repo: Path, memory_gb: float = 4.0, cpus: float = 2.0) -> None:
    cfg_dir = repo / ".jbi"
    cfg_dir.mkdir(exist_ok=True)
    doc = {
        "version": 1,
        "services": {
            "api": {
                "kind": "process",
                "start": "true",
                "port": 18080,
                "memory_gb": memory_gb,
                "cpus": cpus,
            }
        },
    }
    (cfg_dir / "services.json").write_text(json.dumps(doc), encoding="utf-8")


def _build_supervisor(tmp_path: Path, *, rigor_level: str = "fast", memory_gb: float = 4.0, cpus: float = 2.0):
    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    _write_services(repo, memory_gb=memory_gb, cpus=cpus)
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{
            "id": "T1",
            "title": "T1",
            "goal": "G",
            "deps": [],
            "owns": ["src/t1.ts"],
            "acceptance": "true",
            "services": ["api"],
        }],
        rigor_level=rigor_level,
        name="gate-wait",
        base_branch="develop",
        enable_agy=True,
    )
    sup.load_services_config()
    sup.services.starts_dir = tmp_path / "starts"
    return sup, store, repo, base


def _live_leases(sup) -> list[dict]:
    return [row for row in sup.tracking.fleet()["leases"] if row.get("released_at") is None]


def test_gate_refusal_releases_lease_and_dedups_logs(tmp_path: Path) -> None:
    """A transient GATE refusal for 3 retries releases the claim after 120s and writes at most 2 log lines."""
    sup, store, repo, base = _build_supervisor(tmp_path, rigor_level="vibe")
    clock = _FakeClock()
    calls = 0

    def fake_start(tid: str, worktree: Path) -> str | None:
        nonlocal calls
        calls += 1
        if calls >= 5:
            # Safety valve so an unpatched loop that never releases still exits cleanly.
            sup._stopping = "quit"
            return REFUSAL
        clock.next_attempt()
        return REFUSAL

    try:
        # Seed one committed change in T1's worktree to prove commits survive lease release.
        tree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")
        (tree / "src").mkdir(exist_ok=True)
        (tree / "src" / "t1.ts").write_text("export const v = 1;\n", encoding="utf-8")
        kept_commit = wt.commit_all(tree, "T1: initial work")

        sup._start_task_services = fake_start
        sup._sync_with_origin_base = mock.MagicMock(return_value=(True, []))
        sup._run_stage = mock.MagicMock(side_effect=AssertionError("stage must not run while GATE refuses"))

        with mock.patch.object(sup_mod.time, "monotonic", side_effect=clock.monotonic), \
             mock.patch.object(sup_mod.time, "sleep", side_effect=clock.sleep):
            sup._run_task("T1")

        # Claim and services are released; worktree and commit are preserved.
        task_logs = [e for e in (store.read("/timeline") or []) if e.get("task") == "T1"]
        assert _live_leases(sup) == [], f"lease still held after {calls} calls; logs={len(task_logs)}"
        assert len(task_logs) <= 2, [e["text"] for e in task_logs]
        assert any("waiting for GATE capacity" in e["text"] for e in task_logs)

        # Initial attempt + 3 retries (20s + 40s + 60s = 120s), then release.
        assert calls == 4
        waits = [round(w, 3) for w in clock.buckets[:3]]
        assert waits == [20.0, 40.0, 60.0], waits
        assert sup._gate_backoff(3) == 120.0
        assert sup._gate_backoff(10) == 120.0

        assert store.read("/plan/tasks/T1/status") == "ready"
        assert store.read("/plan/tasks/T1/gate_wait") is True
        assert (sup.run_dir / "worktrees" / "T1").is_dir()
        restored = wt.restore_worktree(
            repo, "T1", base, sup.run_dir / "worktrees",
            expected_head=sup.tracking.get_task("T1")["head_commit"],
        )
        assert wt.head(restored, "HEAD") == kept_commit
        assert (restored / "src" / "t1.ts").read_text(encoding="utf-8") == "export const v = 1;\n"
    finally:
        sup._stopping = "quit"
        store.close()
        sup.tracking.close()


def test_gate_log_relogs_on_changed_reason_or_five_minutes(tmp_path: Path) -> None:
    """Log 'waiting for GATE capacity' only when the refusal text changes or 5 minutes pass."""
    sup, store, _repo, _base = _build_supervisor(tmp_path, rigor_level="vibe")
    clock = _FakeClock()
    try:
        with mock.patch.object(sup_mod.time, "monotonic", side_effect=clock.monotonic):
            assert sup._log_gate_wait("T1", "GATE refused: free budget 1G") is True
            clock.now += 20.0
            assert sup._log_gate_wait("T1", "GATE refused: free budget 1G") is False
            clock.now += 40.0
            assert sup._log_gate_wait("T1", "GATE refused: held for a higher-priority waiting job") is True
            clock.now += 60.0
            assert sup._log_gate_wait("T1", "GATE refused: held for a higher-priority waiting job") is False
            clock.now += 240.0
            assert sup._log_gate_wait("T1", "GATE refused: held for a higher-priority waiting job") is True
        logs = [e for e in (store.read("/timeline") or []) if e.get("task") == "T1"]
        assert len(logs) == 3, [e["text"] for e in logs]
    finally:
        sup._stopping = "quit"
        store.close()
        sup.tracking.close()


def test_acceptance_gate_refusal_releases_lease_and_scheduler_waits_for_room(tmp_path: Path) -> None:
    """Acceptance GATE refusal releases lease with resume_after='implement'; scheduler waits for GATE room."""
    sup, store, repo, _base = _build_supervisor(tmp_path, rigor_level="fast", memory_gb=4.0, cpus=2.0)
    clock = _FakeClock()
    stages_run: list[str] = []
    acc_up_calls = 0

    try:
        sup._start_task_services = mock.MagicMock(return_value=None)
        sup._sync_with_origin_base = mock.MagicMock(return_value=(True, []))

        def fake_agent_stage(task, stage, worktree, findings, **_kw):
            stages_run.append(stage.name)
            (worktree / "src").mkdir(exist_ok=True)
            (worktree / "src" / "t1.ts").write_text("export const done = true;\n", encoding="utf-8")
            wt.commit_all(worktree, "T1: implement done")
            return True, "ok", "sim"

        def fake_merge(tid, level, worktree):
            stages_run.append("merge")
            store.commit("task.merged", Changes().set("plan", "tasks", tid, "status", "merged"), {"task": tid})
            return True

        fake_lease = mock.MagicMock(sock_dir=tmp_path)
        fake_lease.env.return_value = {}
        orig_room = sup.services.room
        room_attempts = 0

        def counting_room(*a, **kw):
            nonlocal room_attempts
            room_attempts += 1
            clock.next_attempt()
            return orig_room(*a, **kw)

        def fake_up(*_a, **_kw):
            nonlocal acc_up_calls
            acc_up_calls += 1
            return fake_lease

        sup._agent_stage = fake_agent_stage
        sup._merge = fake_merge
        sup.services.gate.free = lambda: (1.0, 1.0)
        sup.services.gate.held_by_jbi = lambda: 0.0
        sup.services.room = counting_room
        sup.services.end_task = mock.MagicMock(return_value=[])
        sup.services.stop_code_backed = mock.MagicMock(return_value=[])
        sup.services.release_after_acceptance = mock.MagicMock(return_value=[])
        sup.services.evict_warm_pool = mock.MagicMock()
        sup.services.up = fake_up

        with mock.patch.object(sup_mod.time, "monotonic", side_effect=clock.monotonic), \
             mock.patch.object(sup_mod.time, "sleep", side_effect=clock.sleep), \
             mock.patch("jbi.supervisor.run_command", return_value=mock.MagicMock(returncode=0, output="ok")), \
             mock.patch("claude_mux_lite.sandbox.acceptance_argv", return_value=["true"]):
            sup._run_task("T1")

        # Implement ran once; acceptance hit 3 retries (4 room checks) and yielded without counting a fault.
        assert stages_run == ["implement"]
        assert room_attempts == 4
        assert acc_up_calls == 0
        assert _live_leases(sup) == []
        assert store.read("/plan/tasks/T1/status") == "ready"
        assert store.read("/plan/tasks/T1/resume_after") == "implement"
        assert store.read("/plan/tasks/T1/gate_wait") is True
        assert int(store.read("/plan/tasks/T1/infra_faults") or 0) == 0
        logs_after_defer = [e for e in (store.read("/timeline") or []) if e.get("task") == "T1"]
        assert len(logs_after_defer) <= 2, [e["text"] for e in logs_after_defer]

        # Scheduler checks GATE room before starting T1: 2 GB < 4 GB keeps T1 waiting with 1 log per 5 min.
        store.commit("run.phase", [{"op": "replace", "path": "/run/phase", "value": "execute"}], {})
        sup.services.gate.free = lambda: (2.0, 4.0)
        with mock.patch.object(sup_mod.time, "monotonic", side_effect=clock.monotonic), \
             mock.patch.object(sup, "_run_task") as start:
            for _ in range(4):
                sup._admit()
            assert not start.called
            assert store.read("/plan/tasks/T1/not_started/reason") == "waiting for GATE capacity"
            assert len([e for e in (store.read("/timeline") or []) if e.get("task") == "T1"]) == len(logs_after_defer)

            # 5 minutes later, still no room (enough memory, too few CPUs): one more log line, still waiting.
            clock.now += 301.0
            sup.services.gate.free = lambda: (8.0, 1.0)
            sup._admit()
            sup._admit()
            assert not start.called
            logs_after_5m = [e for e in (store.read("/timeline") or []) if e.get("task") == "T1"]
            assert len(logs_after_5m) == len(logs_after_defer) + 1

            # Room arrives (8 GB, 4 CPUs >= 4 GB, 2 CPUs): scheduler starts T1.
            sup.services.gate.free = lambda: (8.0, 4.0)
            sup._admit()
            assert start.called
            assert store.read("/plan/tasks/T1/gate_wait") is None

        # Running T1 now continues directly at acceptance and merge without re-running implement.
        sup._running.clear()
        with mock.patch.object(sup_mod.time, "monotonic", side_effect=clock.monotonic), \
             mock.patch.object(sup_mod.time, "sleep", side_effect=clock.sleep), \
             mock.patch("jbi.supervisor.run_command", return_value=mock.MagicMock(returncode=0, output="ok")), \
             mock.patch("claude_mux_lite.sandbox.acceptance_argv", return_value=["true"]):
            sup._run_task("T1")

        assert stages_run == ["implement", "review-1", "merge"]
        assert acc_up_calls == 1
        assert store.read("/plan/tasks/T1/status") == "merged"
    finally:
        sup._stopping = "quit"
        store.close()
        sup.tracking.close()


def test_gate_wait_ends_at_once_on_pause_or_stop(tmp_path: Path) -> None:
    """A run stop or a task pause ends the GATE wait loop immediately."""
    for action in ("pause", "stop"):
        case_dir = tmp_path / action
        case_dir.mkdir()
        sup, store, _repo, _base = _build_supervisor(case_dir, rigor_level="vibe")
        entered = threading.Event()
        try:
            def fake_start(tid: str, worktree: Path) -> str | None:
                entered.set()
                return REFUSAL

            sup._start_task_services = fake_start
            sup._sync_with_origin_base = mock.MagicMock(return_value=(True, []))
            sup._run_stage = mock.MagicMock(side_effect=AssertionError("stage must not run"))

            t0 = time.monotonic()
            th = threading.Thread(target=sup._run_task, args=("T1",), daemon=True)
            th.start()
            assert entered.wait(5.0)
            if action == "pause":
                sup.control("T1", "pause")
            else:
                sup._stopping = "quit"
            th.join(timeout=3.0)
            assert not th.is_alive(), f"{action} did not end the GATE wait loop at once"
            assert time.monotonic() - t0 < 3.0
        finally:
            sup._stopping = "quit"
            store.close()
            sup.tracking.close()
