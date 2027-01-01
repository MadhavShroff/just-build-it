"""Runs that start at the same time: the worktree of a live peer stays, and no window opens in a dying tmux server.

Each test has invented run ids and an own TMUX_TMPDIR and JBI_HOME (review of 2026-12-31)."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import protocol, resume, worktrees as wt
from jbi.store import Store
from jbi.supervisor import Tmux
from jbi.tracking import Tracking

DEAD = 2 ** 22 + 1
HOLD = ("import sys,time; from pathlib import Path; from jbi.store import Store; s=Store(Path(sys.argv[1])); "
        "print(1, flush=True); time.sleep(600)")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sr-", dir="/tmp"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        env = mock.patch.dict(os.environ, {"TMUX_TMPDIR": str(self.tmp), "JBI_HOME": str(self.tmp / "home")})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("TMUX", None)
        self.id = f"t-race-{uuid.uuid4().hex[:8]}"

    def process(self, *argv):
        proc = subprocess.Popen(argv or ["sleep", "600"], stdout=subprocess.PIPE)
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        return proc


class PeerWorktree(Base):
    def setUp(self):
        super().setUp()
        self.runs = self.tmp / "home" / "runs"
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        wt.init_repo(self.repo)
        (self.repo / "a").write_text("a\n")
        self.base = wt.commit_all(self.repo, "base")
        self.run_dir = self.runs / self.id
        self.run_dir.mkdir(parents=True)

    def store(self):
        Store(self.run_dir / "run.db", protocol.initial_state(
            self.id, "now", name="n", mode="existing", target=str(self.repo), max_sessions=1, lanes=1, tmux="")).close()

    def control(self):
        (self.run_dir / "control.json").write_text(json.dumps({"run_id": self.id, "pid": DEAD}))

    def reclaim(self):
        return resume.reclaim_start_orphans(self.repo, current_run_dir=self.runs / "t-race-me", runs_root=self.runs)

    def assert_kept(self, root=None):
        tree = wt.create_worktree(self.repo, "XA", self.base, root or self.run_dir / "worktrees")
        report = self.reclaim()
        self.assertTrue(tree.is_dir(), report.as_dict())
        self.assertIsNotNone(wt.head(self.repo, "jbi/XA"))
        self.assertEqual((report.worktrees_removed, report.branches_removed), ([], []))
        return tree

    def live(self):
        self.store()
        peer = self.process(sys.executable, "-c", HOLD, str(self.run_dir / "run.db"))
        peer.stdout.readline()
        return peer

    def test_a_new_run_before_its_control_file_keeps_its_worktree(self):
        self.live()
        self.assert_kept()

    def test_a_resumed_run_with_the_old_control_file_keeps_its_worktree_until_it_is_dead(self):
        peer = self.live()
        self.control()
        Tracking(self.run_dir / "fleet.db").close()
        tree = self.assert_kept()
        peer.kill()
        peer.wait()
        self.assertEqual(self.reclaim().worktrees_removed, [str(tree)])

    def test_a_worktree_that_names_no_owner_stays(self):
        self.assert_kept(self.tmp / "other")

    def test_a_worktree_of_a_folder_without_a_record_stays(self):
        self.assert_kept()

    def test_a_registration_without_a_folder_is_cleaned(self):
        shutil.rmtree(wt.create_worktree(self.repo, "XA", self.base, self.tmp / "other"))
        self.assertEqual(self.reclaim().branches_removed, ["jbi/XA"])

    def test_an_unreadable_task_store_keeps_every_branch(self):
        wt.git(self.repo, "branch", "jbi/XB", self.base)
        (self.run_dir / "fleet.db").write_text("no database, no database, no database")
        report = self.reclaim()
        self.assertIsNotNone(wt.head(self.repo, "jbi/XB"))
        self.assertIn("none removed", " ".join(report.notes))
        with self.assertRaises(sqlite3.Error):
            resume._open_tasks({self.run_dir})


@unittest.skipUnless(shutil.which("tmux"), "tmux is required")
class DyingServer(Base):
    def setUp(self):
        super().setUp()
        self.socket = f"jbi-{self.id}"
        self.addCleanup(self.tmux, "kill-server")

    def tmux(self, *args):
        return subprocess.run(["tmux", "-L", self.socket, "-f", "/dev/null", *args], capture_output=True, text=True)

    def old_server(self, watch):
        self.assertEqual(self.tmux("new-session", "-d", "-s", "jbi", "-n", "control", "--", "sh", "-c", watch).returncode, 0)

    def test_a_window_of_a_restart_outlives_the_server_of_the_dead_process(self):
        self.old_server(f"sleep 1; tmux -L {self.socket} kill-server; rm -f {self.tmp}/tmux-{os.getuid()}/{self.socket}")
        server = Tmux(self.socket, self.tmp)
        window = server.open("new", ["sleep", "600"])
        self.assertIsNotNone(window)
        time.sleep(1.5)
        self.assertIn(window.wid, server._windows())
        server.kill_server()
        self.assertEqual(server._windows(), {})

    def test_the_server_of_another_live_process_gets_no_window_and_stays(self):
        self.old_server("sleep 600")
        server = Tmux(self.socket, self.tmp)
        server._server_wait = 0.3
        self.assertIsNone(server.open("new", ["sleep", "600"]))
        started = time.monotonic()
        self.assertIsNone(server.open("new", ["sleep", "600"]))
        self.assertLess(time.monotonic() - started, 0.25, "each window waits again")
        server.kill_server()
        self.assertEqual(self.tmux("list-windows", "-t", "jbi", "-F", "#{window_name}").stdout.split(), ["control"])

    def test_a_server_that_ended_after_its_start_opens_again(self):
        server = Tmux(self.socket, self.tmp)
        self.assertIsNotNone(server.open("one", ["sleep", "600"]))
        self.tmux("kill-server")
        window = server.open("two", ["sleep", "600"])
        self.assertIn(window.wid, server._windows())

    def test_the_watch_ends_its_own_server_and_not_the_next_one(self):
        owner = self.process()
        old = Tmux(self.socket, self.tmp, owner.pid)
        self.assertIsNotNone(old.open("old", ["sleep", "600"]))
        pid = int(self.tmux("display-message", "-p", "#{pid}").stdout)
        (self.tmp / f"tmux-{os.getuid()}" / self.socket).unlink()       # the next process has a server with this name
        new = Tmux(self.socket, self.tmp)
        window = new.open("new", ["sleep", "600"])
        owner.kill()
        owner.wait()
        deadline = time.monotonic() + 10
        while resume.pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(resume.pid_alive(pid), "the server of a dead process stays")
        self.assertIn(window.wid, new._windows())


if __name__ == "__main__":
    unittest.main()
