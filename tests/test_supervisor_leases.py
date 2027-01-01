"""Tests for supervisor file-claim release on ready, paused, and request tasks."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from unittest.mock import MagicMock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import ci_adapter as ci_mod
from jbi import peer_coordination as pc
from jbi import protocol, tracking, waves, worktrees as wt
from jbi.store import Changes, Store, now
from jbi.supervisor import Supervisor


class _NoopHooks:
    def bootstrap_finished(self, ok, detail, commit):
        pass

    def task_merged(self, task, commit, patch):
        pass

    def wave_completed(self, wave):
        pass

    def all_merged(self):
        pass

    def stopped(self, mode):
        pass


def _init_repo(repo: Path) -> str:
    wt.init_repo(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    return wt.commit_all(repo, "init")


def _make_sup(tmp_path: Path, tasks: list[dict], *, max_sessions: int = 4) -> tuple[Supervisor, Store, Path, str]:
    repo = tmp_path / "repo"
    base = _init_repo(repo)
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "r-main"
    run_dir.mkdir(parents=True, exist_ok=True)
    state = protocol.initial_state(
        "r-main", now(), name="main", mode="feature", target=str(repo),
        max_sessions=max_sessions, lanes=1, tmux="",
    )
    state["config"]["rigor"] = "vibe"
    state["config"]["dry_run"] = False
    store = Store(run_dir / "run.db", state)
    plan = waves.compile_plan(tasks, 1)
    store.commit(
        "plan.updated",
        Changes()
        .replace("plan", plan)
        .replace("run", "phase", "execute")
        .set("bootstrap", "branch", "main")
        .set("bootstrap", "base_branch", "main"),
        {},
    )
    sup = Supervisor(store, _NoopHooks(), run_dir, repo=repo, use_tmux=False)
    sup._reconcile_quota_pause = lambda: False
    sup._peer_monitor = pc.PeerFleetMonitor(runs_root, run_dir, repo, ttl_s=0.0)
    return sup, store, runs_root, base


def _make_peer_run(runs_root: Path, name: str, repo: Path, tasks: dict[str, dict],
                   leases: list[tuple[str, list[str]]] = ()) -> Path:
    run_dir = runs_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    st = Store(run_dir / "run.db", initial={"run": {"id": name, "target": str(repo)}, "plan": {"tasks": tasks}, "timeline": []})
    st.close()
    (run_dir / "control.json").write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    if leases:
        tr = tracking.Tracking(run_dir / "fleet.db")
        try:
            for tid, owns in leases:
                tree = run_dir / "worktrees" / tid
                tree.mkdir(parents=True, exist_ok=True)
                tr.create_task(task_id=tid, title=tid, owns=owns, branch=f"jbi/{tid}",
                               worktree=tree, base_commit="0" * 40, node=name)
                tr.dispatch(tid, session_id=f"s-{tid}", owns=owns, branch=f"jbi/{tid}", worktree=tree)
        finally:
            tr.close()
    return run_dir


def _lease_task(sup: Supervisor, repo: Path, base: str, tid: str, file_path: str) -> tuple[Path, str]:
    tree = wt.create_worktree(repo, tid, base, sup.run_dir / "worktrees")
    wt.pin_git_metadata(tree, repo)
    sup._task_lease(tid, tree)
    target = tree / file_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"// work from {tid}\n", encoding="utf-8")
    head = wt.commit_all(tree, f"{tid}: work")
    sup.tracking.record_commit(tid, head)
    return tree, head


def _live_leases(sup: Supervisor, tid: str) -> list[dict]:
    return [row for row in sup.tracking.fleet()["leases"] if row["task_id"] == tid and row["released_at"] is None]


def test_red_ci_clears_handover_and_ready_task_releases_lease(tmp_path: Path) -> None:
    """Red CI + request -> ready task blocked on a peer frees its lease so sibling B starts at once."""
    tasks = [
        {"id": "A", "title": "Task A", "goal": "Change A", "deps": [], "owns": ["src/a.ts", "src/shared.ts"], "acceptance": "true"},
        {"id": "B", "title": "Task B", "goal": "Change B", "deps": [], "owns": ["src/shared.ts"], "acceptance": "true"},
    ]
    sup, store, runs_root, base = _make_sup(tmp_path, tasks)
    try:
        _tree, head = _lease_task(sup, sup.repo, base, "A", "src/a.ts")
        sup._task_update("A", status="merging", commit=head)
        reply = {"type": "queued", "job": "job-2", "bound": {"task": "A", "pr_number": 1473, "head_sha": head}}
        sup.tracking.record_ci("A", pr_number=1473, head_sha=head, base_commit=base, service_reply=reply, state="submitted")
        sup._handovers["A"] = ci_mod.HandoverResult(
            task="A", branch="jbi/A", pr_number=1473, head_sha=head, reply=reply, base_commit=base,
        )
        sup.ci_adapter = MagicMock()
        sup.ci_adapter.confirm_merge.side_effect = ci_mod.CIAdapterError("the job is red")

        # Peer run holds src/a.ts (blocks A, not B).
        _make_peer_run(
            runs_root, "r-peer", sup.repo,
            {"P1": {"id": "P1", "status": "running", "owns": ["src/a.ts"]}},
            leases=[("P1", ["src/a.ts"])],
        )

        # Red CI clears the handover and closes the pending CI row.
        sup.ci_notice("A", {"verdict": "red", "job": "job-2", "first_failure_excerpt": "FAIL erase.e2e-spec.ts"})
        assert "A" not in sup._handovers
        assert sup.tracking.pending_ci("A") == []

        # Request opens and returns A to ready (diagnosis due); fleet.db records queued, not running.
        sup._open_request("A", 8, ["FAIL erase.e2e-spec.ts"], reason="8 failed attempts")
        assert store.read("/plan/tasks/A/status") == "ready"
        fleet_state_when_ready = sup.tracking.get_task("A")["state"]

        started: list[str] = []
        done = threading.Event()

        def fake_run(tid: str) -> None:
            started.append(tid)
            done.set()

        sup._run_task = fake_run
        sup._admit()
        done.wait(1.0)
        for th in list(sup._running.values()):
            th.join(timeout=2.0)

        assert "A" not in sup._handovers
        assert sup.tracking.pending_ci("A") == []
        assert _live_leases(sup, "A") == []
        assert started == ["B"]
        assert fleet_state_when_ready == "queued"
    finally:
        sup.tracking.close()
        store.close()


def test_ready_and_paused_tasks_keep_lease_while_session_runs_and_log_reason(tmp_path: Path) -> None:
    """Keep the eb2cdbd rule: a paused or ready task keeps its lease while its session thread runs."""
    tasks = [
        {"id": "A", "title": "Task A", "goal": "Change A", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
    ]
    sup, store, _runs_root, base = _make_sup(tmp_path, tasks)
    try:
        _lease_task(sup, sup.repo, base, "A", "src/a.ts")
        stop_thread = threading.Event()
        worker = threading.Thread(target=stop_thread.wait, args=(5.0,), daemon=True)
        worker.start()
        sup._running["A"] = worker

        sup._task_update("A", status="ready")
        assert sup._release_paused_lease("A") is False
        assert sup._release_paused_lease("A") is False
        assert len(_live_leases(sup, "A")) == 1
        kept_ready = [e["text"] for e in store.read("/timeline") if "A: ready, lease kept (live session)" in e.get("text", "")]
        assert len(kept_ready) == 1

        sup._task_update("A", status="paused")
        assert sup._release_paused_lease("A") is False
        assert len(_live_leases(sup, "A")) == 1
        kept_paused = [e["text"] for e in store.read("/timeline") if "A: paused, lease kept (live session)" in e.get("text", "")]
        assert len(kept_paused) == 1

        stop_thread.set()
        worker.join(timeout=5.0)
        sup._task_update("A", status="ready")
        assert sup._release_paused_lease("A") is True
        assert _live_leases(sup, "A") == []
    finally:
        sup.tracking.close()
        store.close()


def test_ready_task_with_active_handover_keeps_lease_and_logs_reason(tmp_path: Path) -> None:
    """A ready task with an active CI handover keeps its lease and logs why once."""
    tasks = [
        {"id": "A", "title": "Task A", "goal": "Change A", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
    ]
    sup, store, _runs_root, base = _make_sup(tmp_path, tasks)
    try:
        _tree, head = _lease_task(sup, sup.repo, base, "A", "src/a.ts")
        sup._task_update("A", status="ready", commit=head)
        sup._handovers["A"] = ci_mod.HandoverResult(
            task="A", branch="jbi/A", pr_number=1474, head_sha=head, reply={"job": "job-9"}, base_commit=base,
        )
        assert sup._release_paused_lease("A") is False
        assert sup._release_paused_lease("A") is False
        assert len(_live_leases(sup, "A")) == 1
        lines = [e["text"] for e in store.read("/timeline") if "A: ready, lease kept (active CI handover)" in e.get("text", "")]
        assert len(lines) == 1
    finally:
        sup.tracking.close()
        store.close()


def test_ready_status_maps_to_queued_in_fleet_db(tmp_path: Path) -> None:
    """Status ready maps to fleet state queued, not running."""
    tasks = [
        {"id": "A", "title": "Task A", "goal": "Change A", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
    ]
    sup, store, _runs_root, base = _make_sup(tmp_path, tasks)
    try:
        _lease_task(sup, sup.repo, base, "A", "src/a.ts")
        sup._task_update("A", status="ready")
        assert sup.tracking.get_task("A")["state"] == "queued"
    finally:
        sup.tracking.close()
        store.close()


def test_red_ci_on_request_task_releases_lease(tmp_path: Path) -> None:
    """When red CI arrives after a task is already in request, its handover closes and its lease releases."""
    tasks = [
        {"id": "A", "title": "Task A", "goal": "Change A", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
    ]
    sup, store, _runs_root, base = _make_sup(tmp_path, tasks)
    try:
        _tree, head = _lease_task(sup, sup.repo, base, "A", "src/a.ts")
        reply = {"type": "queued", "job": "job-3", "bound": {"task": "A", "pr_number": 1475, "head_sha": head}}
        sup.tracking.record_ci("A", pr_number=1475, head_sha=head, base_commit=base, service_reply=reply, state="submitted")
        sup._handovers["A"] = ci_mod.HandoverResult(
            task="A", branch="jbi/A", pr_number=1475, head_sha=head, reply=reply, base_commit=base,
        )
        sup._task_update("A", status="request")
        assert sup._release_paused_lease("A") is False
        assert len(_live_leases(sup, "A")) == 1

        sup.ci_adapter = MagicMock()
        sup.ci_adapter.confirm_merge.side_effect = ci_mod.CIAdapterError("the job is red")
        sup.ci_notice("A", {"verdict": "red", "job": "job-3", "first_failure_excerpt": "FAIL api.spec.ts"})
        assert "A" not in sup._handovers
        assert sup.tracking.pending_ci("A") == []
        assert _live_leases(sup, "A") == []
    finally:
        sup.tracking.close()
        store.close()


def test_admit_passes_lease_waiters_map_from_in_run_and_peer_runs(tmp_path: Path, monkeypatch) -> None:
    """_admit counts in-run and peer lease waiters and passes the map to waves.prioritize_ready."""
    tasks = [
        {"id": "A", "title": "Task A", "goal": "Change A", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
        {"id": "B", "title": "Task B", "goal": "Change B", "deps": [], "owns": ["src/shared.ts"], "acceptance": "true"},
        {"id": "W1", "title": "Waiter 1", "goal": "Wait on shared", "deps": [], "owns": ["src/shared.ts"], "acceptance": "true"},
    ]
    sup, store, runs_root, _base = _make_sup(tmp_path, tasks, max_sessions=1)
    try:
        ts_now = now()
        # W1 waits in this run on src/shared.ts.
        sup._task_update(
            "W1",
            status="waiting-model",
            not_started={"reason": "B holds src/shared.ts", "since": ts_now},
        )
        # Two peer tasks in a live peer run also wait on src/shared.ts.
        _make_peer_run(
            runs_root,
            "r-peer",
            sup.repo,
            {
                "P1": {
                    "id": "P1", "status": "ready", "owns": ["src/shared.ts"],
                    "not_started": {"reason": "r-main:B holds src/shared.ts", "since": ts_now},
                },
                "P2": {
                    "id": "P2", "status": "ready", "owns": ["src/shared.ts"],
                    "not_started": {"reason": "other:X holds src/shared.ts", "since": ts_now},
                },
            },
        )

        seen_maps: list[dict[str, int] | None] = []
        orig_prioritize = waves.prioritize_ready

        def spy_prioritize(*args, **kwargs):
            seen_maps.append(kwargs.get("lease_waiters"))
            return orig_prioritize(*args, **kwargs)

        monkeypatch.setattr(waves, "prioritize_ready", spy_prioritize)

        started: list[str] = []
        done = threading.Event()

        def fake_run(tid: str) -> None:
            started.append(tid)
            done.set()

        sup._run_task = fake_run
        sup._admit()
        assert done.wait(2.0), "candidate B did not start"
        for th in list(sup._running.values()):
            th.join(timeout=2.0)

        assert any(isinstance(m, dict) and m.get("A") == 0 and m.get("B") == 3 for m in seen_maps), seen_maps
        assert started == ["B"]
    finally:
        sup.tracking.close()
        store.close()
