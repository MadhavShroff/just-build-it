"""Round 2b: a services override on an old plan (F1), a paused task holds no lease (F2),
and a user pause survives a restart (F3)."""
from __future__ import annotations

import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, protocol, waves
from jbi import worktrees as wt
from jbi.engine import Engine
from jbi.store import Changes, Store, now

from tests.test_autonomous_hardening import _make_repo_with_origin, _make_supervisor


def _live(sup, tid):
    return [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == tid and r["released_at"] is None]


class F1OverrideOnAnOldPlan(unittest.TestCase):
    def setUp(self):
        tmp = Path(tempfile.mkdtemp(prefix="jbi-r2b-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        self.store = Store(tmp / "run.db", protocol.initial_state("r-r2b", now(), name="d", mode="new",
                                                                  target="", max_sessions=1, lanes=1, tmux=""))
        self.addCleanup(self.store.close)
        plan = waves.compile_plan([{"id": "T1", "title": "T1", "goal": "G", "deps": [],
                                    "acceptance": "true", "owns": ["src"]}], 1)
        # A plan built before the fields existed: no `services`, no `override`.
        plan["tasks"]["T1"].pop("services", None)
        plan["tasks"]["T1"].pop("override", None)
        self.store.commit("plan.updated", Changes().replace("plan", plan).replace("run", "phase", "configure"))

        class Runtime:
            services_config = None
            repo = None
        self.engine = Engine(self.store, completer=None, runtime=Runtime())

    def test_a_task_with_no_services_key_takes_the_override(self):
        self.assertNotIn("services", self.store.read("/plan/tasks/T1"))
        self.engine.submit({"id": "c1", "type": "task.override", "payload": {"task": "T1", "services": []}})
        self.assertEqual(self.store.read("/plan/tasks/T1/services"), [])
        lines = [e.get("text", "") for e in self.store.read("/timeline") or []]
        self.assertTrue(any("T1: services (none)" in ln for ln in lines), lines)

    def test_a_task_with_no_override_key_takes_a_rigor_override(self):
        self.assertNotIn("override", self.store.read("/plan/tasks/T1"))
        self.engine.submit({"id": "c2", "type": "task.override", "payload": {"task": "T1", "rigor": "vibe"}})
        self.assertEqual(self.store.read("/plan/tasks/T1/override"), {"rigor": "vibe"})


class F2PausedLease(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-r2b-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        _origin, self.repo, self.base = _make_repo_with_origin(self.tmp)
        self.sup, self.store = _make_supervisor(self.tmp, self.repo, [
            {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/x.ts"], "acceptance": "true"},
            {"id": "B", "title": "B", "goal": "G", "deps": [], "owns": ["src/x.ts"], "acceptance": "true"},
        ], rigor_level="vibe", name="paused-lease")
        self.addCleanup(self.store.close)
        self.addCleanup(self.sup.tracking.close)

    def lease(self, tid):
        tree = wt.restore_worktree(self.repo, tid, self.base, self.sup.run_dir / "worktrees",
                                   expected_head=(self.sup.tracking.get_task(tid) or {}).get("head_commit"))
        wt.pin_git_metadata(tree, self.repo)
        self.sup._task_lease(tid, tree)
        self.sup.tracking.record_commit(tid, wt.head(tree, "HEAD"))
        return tree

    def test_a_paused_task_with_no_session_frees_its_paths(self):
        self.lease("A")
        self.sup.control("A", "pause")
        self.assertEqual(_live(self.sup, "A"), [])
        self.lease("B")
        self.assertEqual(len(_live(self.sup, "B")), 1)

    def test_a_resumed_task_waits_for_the_sibling_then_takes_the_path(self):
        self.lease("A")
        self.sup.control("A", "pause")
        b_tree = self.lease("B")
        self.sup.control("A", "resume")
        self.assertEqual(self.store.read("/plan/tasks/A/status"), "ready")
        a_tree = wt.restore_worktree(self.repo, "A", self.base, self.sup.run_dir / "worktrees",
                                     expected_head=self.sup.tracking.get_task("A")["head_commit"])
        result = {}
        waiter = threading.Thread(target=lambda: result.update(ok=self.sup._acquire_task_lease_or_wait("A", a_tree)))
        waiter.start()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if any("waiting on sibling lease from B" in e.get("text", "") for e in self.store.read("/timeline") or []):
                break
            time.sleep(0.02)
        self.assertEqual(_live(self.sup, "A"), [])
        self.sup.tracking.release("B", reason="abandon", abandon=True, repository=self.repo)
        self.sup.wake()
        waiter.join(timeout=5)
        self.assertTrue(result.get("ok"))
        self.assertEqual(len(_live(self.sup, "A")), 1)
        self.assertTrue(b_tree.exists())

    def test_a_paused_task_with_a_live_session_keeps_its_lease_until_the_session_ends(self):
        self.lease("A")
        ended = threading.Event()
        self.sup._run_task_body = lambda tid: ended.wait(5)
        thread = threading.Thread(target=self.sup._run_task, args=("A",), daemon=True)
        self.sup._running["A"] = thread
        thread.start()
        self.sup.control("A", "pause")
        self.assertEqual(len(_live(self.sup, "A")), 1)
        ended.set()
        thread.join(timeout=5)
        self.assertEqual(_live(self.sup, "A"), [])

    def test_a_merging_task_keeps_its_lease_when_paused(self):
        self.lease("A")
        self.sup._task_update("A", status="merging")
        self.sup.control("A", "pause")
        self.assertEqual(self.store.read("/plan/tasks/A/status"), "paused")
        self.assertEqual(len(_live(self.sup, "A")), 1)


class F3PauseSurvivesRestart(unittest.TestCase):
    def test_a_user_pause_is_still_paused_after_a_restart(self):
        tmp = Path(tempfile.mkdtemp(prefix="jbi-r2b-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        _origin, repo, _base = _make_repo_with_origin(tmp)
        sup, store = _make_supervisor(tmp, repo, [
            {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
            {"id": "S", "title": "S", "goal": "G", "deps": [], "owns": ["src/s.ts"], "acceptance": "true"},
        ], rigor_level="vibe", name="pause-restart")
        self.addCleanup(store.close)
        self.addCleanup(sup.tracking.close)
        sup._task_update("A", status="running")
        sup.control("A", "pause")
        sup._task_update("S", status="paused")        # a stand-down pause, not a user pause
        cli.prepare_resume(store, offline=True)
        self.assertEqual(store.read("/plan/tasks/A/status"), "paused")
        self.assertEqual(store.read("/plan/tasks/S/status"), "ready")


class HoldSurvivesRestart(unittest.TestCase):
    """Verifier finding H1 (2026-11-30): a pending_deps hold carries no paused_by, so a restart set the
    held task to ready and the scheduler offered it before its outside task merged."""

    def test_a_held_task_stays_paused_after_a_restart_until_the_user_resumes_it(self):
        tmp = Path(tempfile.mkdtemp(prefix="jbi-r2b-hold-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        _origin, repo, _base = _make_repo_with_origin(tmp)
        sup, store = _make_supervisor(tmp, repo, [
            {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
        ], rigor_level="vibe", name="hold-restart")
        self.addCleanup(store.close)
        self.addCleanup(sup.tracking.close)
        sup._task_update("A", status="paused", hold="waits for OUT-1 to merge")
        cli.prepare_resume(store, offline=True)
        self.assertEqual(store.read("/plan/tasks/A/status"), "paused")
        sup.control("A", "resume")                    # the outside task merged; the user releases the hold
        self.assertEqual(store.read("/plan/tasks/A/status"), "ready")
        self.assertIsNone(store.read("/plan/tasks/A/hold"))
        sup._task_update("A", status="paused")        # a later stand-down pause is not a hold
        cli.prepare_resume(store, offline=True)
        self.assertEqual(store.read("/plan/tasks/A/status"), "ready")

    def test_resuming_a_held_task_with_unmet_deps_sets_blocked_not_ready(self):
        tmp = Path(tempfile.mkdtemp(prefix="jbi-r2b-hold-deps-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        _origin, repo, _base = _make_repo_with_origin(tmp)
        sup, store = _make_supervisor(tmp, repo, [
            {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
            {"id": "B", "title": "B", "goal": "G", "deps": ["A"], "owns": ["src/b.ts"], "acceptance": "true"},
        ], rigor_level="vibe", name="hold-deps")
        self.addCleanup(store.close)
        self.addCleanup(sup.tracking.close)
        sup._task_update("A", status="paused", hold="waits for OUT-1")
        sup._task_update("B", status="paused", hold="waits for OUT-1")
        sup.control("A", "resume")
        sup.control("B", "resume")
        self.assertEqual(store.read("/plan/tasks/A/status"), "ready")
        self.assertEqual(store.read("/plan/tasks/B/status"), "blocked")
        # Reconciling a previously mislabeled ready task on restart also restores blocked.
        sup._task_update("B", status="ready")
        cli.prepare_resume(store, offline=True)
        self.assertEqual(store.read("/plan/tasks/B/status"), "blocked")

    def test_open_request_survives_standdown_and_resume_without_relaunching(self):
        tmp = Path(tempfile.mkdtemp(prefix="jbi-r2b-open-req-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        _origin, repo, _base = _make_repo_with_origin(tmp)
        sup, store = _make_supervisor(tmp, repo, [
            {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
        ], rigor_level="vibe", name="open-req-restart")
        self.addCleanup(store.close)
        self.addCleanup(sup.tracking.close)
        tree = wt.restore_worktree(repo, "A", _base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(tree, repo)
        sup._task_lease("A", tree)
        # Commit f957345 routes to diagnosis first until diagnoses are exhausted.
        sup._task_update("A", diagnosis={"count": 99})
        sup._open_request("A", 1, ["details"])
        self.assertEqual(store.read("/plan/tasks/A/status"), "request")
        sup._stand_down_task("A")
        self.assertEqual(store.read("/plan/tasks/A/status"), "request")
        # Even if an older daemon wrote status=paused during stand-down without closing the open request,
        # prepare_resume restores request (commit 2026-12-04 made _task_update close stale requests).
        store.commit("old.standdown", Changes().set("plan", "tasks", "A", "status", "paused"))
        cli.prepare_resume(store, offline=True)
        self.assertEqual(store.read("/plan/tasks/A/status"), "request")


class OldPauseCarry(unittest.TestCase):
    """2026-11-30: a run paused before F3 carries no paused_by. The operator lists those
    tasks in <run>/keep-paused.json; one resume keeps them paused and marks them, and
    the file is gone after it, so the rule applies one time."""

    def test_listed_old_pauses_stay_paused_and_the_file_is_used_once(self):
        tmp = Path(tempfile.mkdtemp(prefix="jbi-r2b-keep-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        _origin, repo, _base = _make_repo_with_origin(tmp)
        sup, store = _make_supervisor(tmp, repo, [
            {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
            {"id": "B", "title": "B", "goal": "G", "deps": [], "owns": ["src/b.ts"], "acceptance": "true"},
        ], rigor_level="vibe", name="keep-paused")
        self.addCleanup(store.close)
        self.addCleanup(sup.tracking.close)
        sup._task_update("A", status="paused")        # an old user pause: no paused_by
        sup._task_update("B", status="paused")        # an old pause that is not listed
        keep = Path(store.path).parent / "keep-paused.json"
        keep.write_text(json.dumps(["A"]), encoding="utf-8")
        cli.prepare_resume(store, offline=True)
        self.assertEqual(store.read("/plan/tasks/A/status"), "paused")
        self.assertEqual(store.read("/plan/tasks/A/paused_by"), "user")
        self.assertEqual(store.read("/plan/tasks/B/status"), "ready")
        self.assertFalse(keep.exists())
        cli.prepare_resume(store, offline=True)       # a later restart keeps A by paused_by
        self.assertEqual(store.read("/plan/tasks/A/status"), "paused")


if __name__ == "__main__":
    unittest.main()
