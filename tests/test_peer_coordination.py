"""Unit tests for JBI native cross-run peer coordination (jbi/peer_coordination.py)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import peer_coordination as pc
from jbi import supervisor as sup_mod
from jbi import tracking
from jbi.store import Changes, Store


def _init_git_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for args in (
        ["init", "-q", "-b", "develop"],
        ["config", "user.email", "t@t"],
        ["config", "user.name", "t"],
    ):
        subprocess.run(["git", "-C", str(path), *args], check=True)
    (path / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "init"], check=True)
    return path


def _make_peer_run(
    runs_root: Path,
    name: str,
    repo: Path,
    tasks: dict[str, dict],
    *,
    live_pid: int | None = None,
    leases: list[tuple[str, list[str]]] | None = None,
) -> Path:
    run_dir = runs_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    Store(run_dir / "run.db", initial={"run": {"id": name, "target": str(repo)}, "plan": {"tasks": tasks}, "timeline": []})
    if live_pid is not None:
        (run_dir / "control.json").write_text(json.dumps({"pid": live_pid}), encoding="utf-8")
    if leases:
        tr = tracking.Tracking(run_dir / "fleet.db")
        for tid, owns in leases:
            wt = run_dir / "wt" / tid
            wt.mkdir(parents=True, exist_ok=True)
            tr.create_task(
                task_id=tid, title=tid, owns=owns,
                branch=f"jbi/{tid}", worktree=wt, base_commit="0" * 40, node=name,
            )
            tr.dispatch(tid, session_id=f"s-{tid}", owns=owns, branch=f"jbi/{tid}", worktree=wt)
    return run_dir


def _hold(sup, tid: str, tree: Path) -> None:
    tree.mkdir(exist_ok=True)
    sup.tracking.create_task(task_id=tid, title=tid, owns=["src/core.ts"], branch=f"jbi/{tid}", worktree=tree,
                             base_commit="0" * 40, node="t")
    sup.tracking.dispatch(tid, session_id=f"s-{tid}", owns=["src/core.ts"], branch=f"jbi/{tid}", worktree=tree)


class PeerCoordinationTests(unittest.TestCase):
    def test_parse_hold_deps_string_and_list(self) -> None:
        self.assertEqual(pc.parse_hold_deps("waits for A03-B6, W02-B5 to merge"), ["A03-B6", "W02-B5"])
        self.assertEqual(pc.parse_hold_deps(["D06-B1a", "L02-B1"]), ["D06-B1a", "L02-B1"])
        self.assertEqual(pc.parse_hold_deps(None), [])

    def test_repo_identity_unifies_worktrees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _init_git_repo(root / "main-repo")
            wt = root / "wt-work13"
            subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b", "w13", str(wt)], check=True)
            self.assertEqual(pc.repo_identity(repo), pc.repo_identity(wt))

    def test_monitor_reads_merged_ids_and_live_leases_across_worktrees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _init_git_repo(root / "repo")
            wt = root / "wt13"
            subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b", "w13", str(wt)], check=True)
            other_repo = _init_git_repo(root / "other-repo")
            runs = root / "runs"

            # Peer 1 (same repo via worktree, LIVE): W02-B5 merged, R01-B7 active lease
            _make_peer_run(
                runs, "r-wave5", wt,
                {"W02-B5": {"status": "merged"}, "R01-B7": {"status": "running"}},
                live_pid=os.getpid(),
                leases=[("R01-B7", ["src/shared/exclusive.ts", "src/config/features.ts"])],
            )
            # Peer 2 (same repo, DEAD pid): A03-B6 merged, stale lease must NOT block
            _make_peer_run(
                runs, "r-wave4", repo,
                {"A03-B6": {"status": "merged"}},
                live_pid=999999999,
                leases=[("OLD-1", ["src/dead.ts"])],
            )
            # Peer 3 (DIFFERENT repo): must be completely ignored
            _make_peer_run(
                runs, "r-other", other_repo,
                {"OTHER-1": {"status": "merged"}},
                live_pid=os.getpid(),
                leases=[("OTHER-2", ["src/shared/exclusive.ts"])],
            )

            self_run = _make_peer_run(runs, "r-wave6", repo, {"W03-B1b": {"status": "paused", "hold": "waits for W02-B5 to merge"}})
            mon = pc.PeerFleetMonitor(runs, self_run, repo, ttl_s=0.0)
            snap = mon.snapshot(force=True)

            self.assertIn("W02-B5", snap.merged_ids)
            self.assertIn("A03-B6", snap.merged_ids)
            self.assertNotIn("OTHER-1", snap.merged_ids)
            self.assertEqual(len(snap.active_leases), 1)
            self.assertEqual(snap.active_leases[0].task_id, "R01-B7")

            # Non-additive conflict blocks; additive-only overlap does NOT block.
            additive = {"src/config/features.ts"}
            hit = pc.find_peer_lease_conflict(["src/shared/exclusive.ts"], snap.active_leases, additive=additive)
            self.assertIsNotNone(hit)
            self.assertEqual(hit[0].task_id, "R01-B7")
            self.assertIsNone(pc.find_peer_lease_conflict(["src/config/features.ts"], snap.active_leases, additive=additive))

    def test_two_runs_never_hold_the_same_path(self) -> None:
        """2026-12-29: D06-B4h and S03-B6b of two live runs both held artifact-core.storage.ts."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _init_git_repo(root / "repo")
            runs, sups = root / "runs", {}
            for name, tid in (("r-one", "A"), ("r-two", "B")):
                run_dir = _make_peer_run(runs, name, repo, {
                    tid: {"status": "ready", "title": tid, "owns": ["src/core.ts"]}}, live_pid=os.getpid())
                sup = object.__new__(sup_mod.Supervisor)
                sup.store, sup.run_dir = Store(run_dir / "run.db"), run_dir
                sup.tracking = tracking.Tracking(run_dir / "fleet.db")
                sup._lock, sup._handovers, sup._stopping = threading.RLock(), {}, None
                sup._waiting_for_lease, sup.base_branch = set(), "develop"
                sup._peer_monitor = pc.PeerFleetMonitor(runs, run_dir, repo)
                self.addCleanup(sup.store.close)
                self.addCleanup(sup.tracking.close)
                sups[tid] = sup
            one, two = sups["A"], sups["B"]
            for sup in (one, two):
                sup._additive_paths = lambda: ()
                sup.dag_name = lambda: "t"
                sup._task_lease = lambda tid, tree, sup=sup: _hold(sup, tid, tree)
            self.assertEqual(two._peer_monitor.snapshot(force=True).active_leases, ())     # B sees A as `ready`
            self.assertTrue(one._acquire_task_lease_or_wait("A", root / "a"))
            self.assertEqual(one.store.read("/plan/tasks/A/status"), "running")
            # The commit of A is only in the WAL of run one, and B must see it.
            self.assertEqual([x.task_id for x in two._peer_monitor.snapshot(force=True).active_leases], ["A"])
            self.assertFalse(two._acquire_task_lease_or_wait("B", root / "b"))
            self.assertEqual(two.tracking.fleet()["leases"], [])
            self.assertEqual(two.store.read("/plan/tasks/B/status"), "ready")

    def test_a_paused_task_keeps_its_claim_until_its_session_ends(self) -> None:
        """2026-12-29: W05-B7 was paused and resumed while its session ran, and D06-B4h took its file."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _init_git_repo(root / "repo")
            run_dir = _make_peer_run(root / "runs", "r-one", repo, {"A": {"status": "running", "title": "A"}},
                                     live_pid=os.getpid(), leases=[("A", ["src/core.ts"])])
            store = Store(run_dir / "run.db")
            self.addCleanup(store.close)
            monitor = pc.PeerFleetMonitor(root / "runs", root / "runs" / "r-two", repo)

            def write(status: str, session: str) -> list[str]:
                changes = Changes()
                changes.set("plan", "tasks", "A", "status", status)
                changes.set("sessions", {"s1": {"task": "A", "role": "implement", "status": session}})
                store.commit("test", changes)
                return [x.task_id for x in monitor.snapshot(force=True).active_leases]

            for status in ("paused", "ready"):
                self.assertEqual(write(status, "running"), ["A"], status)
                self.assertEqual(write(status, "ended"), [], status)

    def test_supervisor_reconcile_peer_holds_releases_only_satisfied_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _init_git_repo(root / "repo")
            runs = root / "runs"

            # Peer Wave 5 has merged W02-B5, but A03-B6 is still running.
            _make_peer_run(
                runs, "r-wave5", repo,
                {"W02-B5": {"status": "merged"}, "A03-B6": {"status": "running"}},
                live_pid=os.getpid(),
            )
            self_dir = _make_peer_run(
                runs, "r-wave6", repo,
                {
                    "W03-B1b": {"status": "paused", "paused_by": "user", "hold": "waits for W02-B5 to merge"},
                    "W03-B5c": {"status": "paused", "paused_by": "hold", "hold": "waits for A03-B6, W02-B5 to merge"},
                    "MANUAL-1": {"status": "paused", "paused_by": "user"},
                },
            )
            store = Store(self_dir / "run.db")
            sup = object.__new__(sup_mod.Supervisor)
            sup.store = store
            sup._peer_monitor = pc.PeerFleetMonitor(runs, self_dir, repo, ttl_s=0.0)

            sup._reconcile_peer_holds(store.read("/plan"))
            tasks = store.read("/plan")["tasks"]

            # Satisfied cross-run hold is released to ready, hold and paused_by cleared.
            self.assertEqual(tasks["W03-B1b"]["status"], "ready")
            self.assertIsNone(tasks["W03-B1b"]["hold"])
            self.assertIsNone(tasks["W03-B1b"]["paused_by"])
            # Partially satisfied hold stays paused.
            self.assertEqual(tasks["W03-B5c"]["status"], "paused")
            self.assertEqual(tasks["W03-B5c"]["hold"], "waits for A03-B6, W02-B5 to merge")
            # Manual pause without hold is untouched.
            self.assertEqual(tasks["MANUAL-1"]["status"], "paused")
            self.assertEqual(tasks["MANUAL-1"]["paused_by"], "user")

    def test_sibling_glob_does_not_false_conflict_with_disjoint_or_additive_hub(self) -> None:
        additive = {
            "src/bootstrap/startup-assertions.service.ts",
            "src/bootstrap/__tests__/startup-assertions.service.spec.ts",
            "src/memory/privacy/pii-collections.ts",
        }
        peer = pc.PeerLease(
            run_name="r-wave9",
            task_id="I05-B1b",
            owns=(
                "src/bootstrap/startup-assertions.*.ts",
                "src/memory/privacy/export-assembler.*.ts",
            ),
        )
        # Disjoint sibling file in same directory does not match export-assembler.*.ts
        self.assertIsNone(
            pc.find_peer_lease_conflict(["src/memory/privacy/pii-collections.ts"], [peer], additive=additive)
        )
        # Concrete additive hub + test do not conflict with sibling glob startup-assertions.*.ts
        self.assertIsNone(
            pc.find_peer_lease_conflict(
                [
                    "src/bootstrap/startup-assertions.service.ts",
                    "src/bootstrap/__tests__/startup-assertions.service.spec.ts",
                ],
                [peer],
                additive=additive,
            )
        )
        # Non-additive concrete file matching sibling glob STILL conflicts
        hit = pc.find_peer_lease_conflict(["src/bootstrap/startup-assertions.auth.ts"], [peer], additive=additive)
        self.assertIsNotNone(hit)


if __name__ == "__main__":
    unittest.main()
