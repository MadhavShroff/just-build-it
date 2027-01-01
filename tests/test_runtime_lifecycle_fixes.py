"""Regression tests for zombie process liveness checks and scheduler shutdown after finish."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import protocol, shim, waves, worktrees as wt
from jbi.store import Store
from jbi.supervisor import Supervisor


class _Hooks:
    def __init__(self) -> None:
        self.stopped_event = threading.Event()

    def bootstrap_finished(self, ok, detail, commit):
        pass

    def task_merged(self, task, commit, patch):
        pass

    def wave_completed(self, wave):
        pass

    def all_merged(self):
        pass

    def stopped(self, mode):
        self.stopped_event.set()


class RuntimeLifecycleFixesTest(unittest.TestCase):
    def test_alive_returns_false_for_unreaped_zombie_child(self) -> None:
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.05)"])
        try:
            start = shim.process_start(proc.pid)
            self.assertTrue(shim.alive(proc.pid, start))
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    state = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
                except OSError:
                    break
                if state == "Z":
                    break
                time.sleep(0.02)
            self.assertFalse(shim.alive(proc.pid, start), "a zombie process must not read as alive")
            self.assertFalse(shim.alive(proc.pid), "a zombie process must not read as alive without start")
        finally:
            proc.wait(timeout=5)

    def test_scheduler_exits_after_finish_stop_and_store_close(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-sched-stop-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        repo, run_dir = tmp / "repo", tmp / "run"
        run_dir.mkdir()
        wt.init_repo(repo)
        (repo / "README").write_text("base\n")
        wt.commit_all(repo, "base")
        state = protocol.initial_state(
            "t-sched", "now", name="t", mode="new", target=str(repo),
            max_sessions=1, lanes=1, tmux="",
        )
        state["config"]["rigor"] = "vibe"
        state["plan"] = waves.compile_plan(
            [{"id": "a", "title": "a", "goal": "g", "deps": [], "acceptance": "true", "owns": ["src/a.txt"]}], 1,
        )
        state["plan"]["tasks"]["a"]["status"] = "merged"
        store = Store(run_dir / "run.db", state)
        hooks = _Hooks()
        sup = Supervisor(store, hooks, run_dir, repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)
        sup._scheduler = threading.Thread(target=sup._schedule, name="jbi-scheduler-test", daemon=True)
        sup._scheduler.start()
        sup.stop("finish")
        self.assertTrue(hooks.stopped_event.wait(10))
        store.close()
        sup._scheduler.join(timeout=3.0)
        self.assertFalse(sup._scheduler.is_alive(), "scheduler thread kept spinning after stop('finish') and store.close()")

    def test_tracking_task_and_live_lease_hold_lock(self) -> None:
        from jbi.tracking import Tracking
        tmp = Path(tempfile.mkdtemp(prefix="jbi-track-lock-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        tr = Tracking(tmp / "fleet.db")
        self.addCleanup(tr.close)
        tr.create_task(title="t", owns=["a.txt"], branch="jbi/t", worktree=tmp, base_commit="a" * 40, task_id="t")
        seen_locked: list[bool] = []
        orig_lock = tr._lock

        class _ProbeLock:
            def __init__(self) -> None:
                self.depth = 0

            def __enter__(self):
                orig_lock.acquire()
                self.depth += 1
                return self

            def __exit__(self, *args):
                self.depth -= 1
                orig_lock.release()

        probe = _ProbeLock()
        tr._lock = probe
        orig_db = tr._db

        class _CheckingDB:
            def execute(self, *args, **kwargs):
                seen_locked.append(probe.depth > 0)
                return orig_db.execute(*args, **kwargs)

            def close(self):
                return orig_db.close()

        tr._db = _CheckingDB()
        tr._task("t")
        tr._live_lease("t")
        self.assertEqual(seen_locked, [True, True])


if __name__ == "__main__":
    unittest.main()
