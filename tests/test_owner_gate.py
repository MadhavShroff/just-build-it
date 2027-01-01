"""A resume ends something only for the registered folder of a run whose owner is dead (2026-12-31).

Each test has invented run ids, an own TMUX_TMPDIR, HOME and JBI_HOME, and stubs for GATE and docker."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from argparse import Namespace
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, peer_coordination, protocol, resume, worktrees as wt
from jbi.client import Control
from jbi.store import Store

DEAD = 2 ** 22 + 1


@unittest.skipUnless(shutil.which("tmux"), "tmux is required")
class OwnerGate(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="og-", dir="/tmp"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "t").mkdir()
        self.runs = self.tmp / "home" / "runs"
        self.runs.mkdir(parents=True)
        self.log = self.tmp / "calls.log"
        self.log.touch()
        for name in ("gatectl", "docker"):
            stub = self.tmp / "bin" / name
            stub.parent.mkdir(exist_ok=True)
            stub.write_text(f'#!/bin/sh\necho "{name} $@" >> {self.log}\n[ "$1" = ps ] && echo c1\nexit 0\n')
            stub.chmod(0o755)
        env = mock.patch.dict(os.environ, {
            "TMUX_TMPDIR": str(self.tmp / "t"), "HOME": str(self.tmp), "JBI_HOME": str(self.tmp / "home"),
            "PATH": f"{self.tmp / 'bin'}:{os.environ['PATH']}"})
        env.start()
        account = mock.patch.object(resume.pwd, "getpwuid", return_value=Namespace(pw_dir=str(self.tmp / "account")))
        account.start()
        self.addCleanup(account.stop)
        self.addCleanup(env.stop)
        os.environ.pop("TMUX", None)
        self.run_id = f"t-gate-{uuid.uuid4().hex[:8]}"
        self.addCleanup(self.tmux, "kill-server")
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        wt.init_repo(self.repo)
        (self.repo / "a").write_text("a\n")
        self.base = wt.commit_all(self.repo, "base")

    def tmux(self, *args):
        return subprocess.run(["tmux", "-L", f"jbi-{self.run_id}", *args], capture_output=True, text=True)

    def up(self):
        return self.tmux("list-sessions").returncode == 0

    def process(self, *argv):
        proc = subprocess.Popen(argv or ["sleep", "600"], stdout=subprocess.PIPE)
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        return proc

    def old_run(self, pid, folder=None):
        """A run of bc9542f: no folder mark, no start time, a server, a GATE job, a clean worktree, an index lock."""
        run_dir = folder or self.runs / self.run_id
        run_dir.mkdir(parents=True)
        state = protocol.initial_state(self.run_id, "now", name="n", mode="existing", target=str(self.repo),
                                       max_sessions=1, lanes=1, tmux="")
        state["gate_jobs"] = ["71"]
        Store(run_dir / "run.db", state).close()
        (run_dir / resume.FOLDER_FILE).unlink()
        if pid:
            (run_dir / "control.json").write_text(json.dumps({"url": "u", "token": "x", "run_id": self.run_id, "pid": pid}))
        (run_dir / "services" / "t1-aa").mkdir(parents=True)
        self.tree = wt.create_worktree(self.repo, "T1", self.base, run_dir / "worktrees")
        self.lock = self.repo / ".git" / "worktrees" / "T1" / "index.lock"
        made = subprocess.run(["tmux", "-L", f"jbi-{self.run_id}", "-f", "/dev/null", "new-session", "-d", "-s", "jbi",
                               "-n", "control", "--", "sleep", "600"], cwd=run_dir, capture_output=True, text=True)
        self.assertEqual(made.returncode, 0, made.stderr)
        return run_dir

    def resume(self, run_dir):
        store = Store(run_dir / "run.db")
        try:
            cli.prepare_resume(store, offline=True)
            return store.read("/gate_jobs")
        finally:
            store.close()

    def assert_nothing_ended(self, run_dir, text):
        self.lock.touch()
        with self.assertRaises(SystemExit) as refused:
            cli._refuse_resume_of_a_live_run(run_dir)
        self.assertRegex(str(refused.exception), text)
        name = "run.db" if (run_dir / "run.db").exists() else "snapshot.db"
        store = Store(run_dir / name)
        try:
            before = store.snapshot()
            with self.assertRaises(SystemExit):
                cli.prepare_resume(store, offline=True)
            cli._reclaim_orphans_on_resume(store, resume)
            self.assertEqual(store.snapshot(), before)
            self.assertEqual(store.read("/gate_jobs"), ["71"])
        finally:
            store.close()
        report = resume.orphaned(self.run_id, run_dir, target_repo=self.repo, gate_ids=["71"])
        self.assertRegex(report.refused, text)
        self.assertTrue(self.up())
        self.assertEqual(self.log.read_text(), "")
        self.assertTrue(self.tree.exists() and self.lock.exists())
        self.assertTrue((run_dir / "services" / "t1-aa").exists())

    def assert_cleaned(self, run_dir):
        cli._refuse_resume_of_a_live_run(run_dir)
        jobs = self.resume(run_dir)
        self.assertFalse(self.up())
        self.assertEqual(jobs, [])
        calls = self.log.read_text()
        self.assertIn("gatectl stop 71", calls)
        self.assertIn("docker rm -v -f c1", calls)
        self.assertFalse(self.tree.exists())
        self.assertFalse((run_dir / "services" / "t1-aa").exists())

    def copy(self, run_dir, to="copy"):
        shutil.copytree(run_dir, self.tmp / to, symlinks=True)
        return self.tmp / to

    def test_the_event_a_copy_of_the_store_ends_nothing(self):
        owner = self.process()
        real = self.old_run(owner.pid)
        copy = self.tmp / "copy"
        copy.mkdir()
        shutil.copy(real / "run.db", copy)
        (copy / "services" / "t1-aa").mkdir(parents=True)
        self.assert_nothing_ended(copy, f"is a copy. Resume {re.escape(str(real))}")

    def test_a_copy_under_another_home_ends_nothing(self):
        (self.tmp / ".just-build-it" / "runs").mkdir(parents=True)
        real = self.old_run(self.process().pid, self.tmp / ".just-build-it" / "runs" / self.run_id)
        copy = self.copy(real, f"home/runs/{self.run_id}")
        (copy / "control.json").unlink()
        self.assert_nothing_ended(copy, "is a copy")

    def test_a_copy_under_other_homes_finds_the_run_in_the_home_of_the_account(self):
        real = self.old_run(self.process().pid, self.tmp / "account" / ".just-build-it" / "runs" / self.run_id)
        copy = self.runs / self.run_id
        copy.mkdir()
        shutil.copy(real / "run.db", copy)
        (copy / "services" / "t1-aa").mkdir(parents=True)
        self.assert_nothing_ended(copy, f"{re.escape(str(real))} is the folder of run")

    def test_a_copied_store_with_another_name_ends_nothing(self):
        real = self.old_run(self.process().pid)
        for place, text in ((self.tmp / "copy", "is a copy"), (self.tmp / "copy2", "not registered")):
            place.mkdir()
            shutil.copy(real / "run.db", place / "snapshot.db")
            (place / "services" / "t1-aa").mkdir(parents=True)
            if text == "not registered":
                (real / "run.db").rename(real / "hidden")
            self.assert_nothing_ended(place, text)

    def test_a_copied_store_with_another_name_at_the_run_path_ends_nothing(self):
        real = self.old_run(self.process().pid, self.tmp / "moved")
        place = self.runs / self.run_id
        place.mkdir()
        shutil.copy(real / "run.db", place / "snapshot.db")
        (place / "services" / "t1-aa").mkdir(parents=True)
        self.assert_nothing_ended(place, "not registered")

    def test_a_folder_without_a_store_never_cleans_a_known_run(self):
        self.old_run(self.process().pid)
        empty = self.tmp / "empty"
        empty.mkdir()
        report = resume.orphaned(self.run_id, empty, gate_ids=["71"])
        self.assertIn("is the folder of run", report.refused)
        self.assertTrue(self.up())
        self.assertEqual(self.log.read_text(), "")

    def test_a_call_with_the_id_of_another_run_ends_nothing(self):
        run_dir = self.old_run(DEAD)
        report = resume.orphaned("t-gate-other", run_dir, gate_ids=["71"])
        self.assertIn(f"holds run {self.run_id}, not run t-gate-other", report.refused)
        self.assertEqual(self.log.read_text(), "")

    def test_a_crashed_run_in_the_default_home_is_cleaned_under_another_jbi_home(self):
        self.assert_cleaned(self.old_run(DEAD, self.tmp / ".just-build-it" / "runs" / self.run_id))

    def test_a_damaged_control_file_counts_as_no_owner(self):
        run_dir = self.old_run(DEAD)
        for text in ("null", "[]", "3", "{"):
            (run_dir / "control.json").write_text(text)
            self.assertIsNone(resume.control_pid(run_dir))
            self.assertIsNone(resume._control_run_id(run_dir))
            self.assertFalse(peer_coordination._run_is_live(run_dir))
            with self.assertRaises(ValueError):
                Control.load(run_dir / "control.json")
        (run_dir / "control.json").write_text("null")
        self.assert_cleaned(run_dir)

    def test_a_damaged_folder_mark_ends_nothing(self):
        run_dir = self.old_run(DEAD, self.tmp / "marked")
        for text in ("{}", "null", "{"):
            (run_dir / resume.FOLDER_FILE).write_text(text)
            self.assertIn("is a copy of the folder", resume.why_not_ours(run_dir))
        self.assert_nothing_ended(run_dir, "is a copy of the folder")

    def test_a_live_process_with_an_unknown_start_time_is_live(self):
        run_dir = self.old_run(self.process().pid)
        with mock.patch.object(resume.os, "sysconf", side_effect=ValueError):
            self.assert_nothing_ended(run_dir, "is live")

    def test_an_open_store_with_unknown_flags_is_live(self):
        run_dir = self.old_run(None)
        live = self.process(sys.executable, "-c", "import sys,time; f=open(sys.argv[1]); print(1, flush=True); "
                            "time.sleep(600)", str(run_dir / "run.db"))
        live.stdout.readline()
        with mock.patch.object(resume.re, "search", return_value=None):
            self.assertEqual(resume.store_writer(run_dir), live.pid)

    def test_a_link_names_the_real_folder(self):
        run_dir = self.old_run(self.process().pid)
        (self.tmp / "link").symlink_to(run_dir)
        self.assertIn(f"Run {self.run_id} is live", resume.why_not_ours(self.tmp / "link"))

    def test_a_copy_of_a_registered_run_in_any_folder_ends_nothing(self):
        real = self.old_run(None, self.tmp / "elsewhere")
        resume.register_folder(real)
        copy = self.copy(real)
        self.assert_nothing_ended(copy, "is a copy of the folder of run")

    def test_a_crashed_old_run_is_cleaned_as_before(self):
        self.assert_cleaned(self.old_run(DEAD))

    def test_a_number_that_came_back_after_a_reboot_blocks_nothing(self):
        other = self.process(sys.executable, "-c", "import time; time.sleep(600)", "jbi", "resume")
        run_dir = self.old_run(other.pid)
        before = time.time() - 7200
        os.utime(run_dir / "control.json", (before, before))
        self.assert_cleaned(run_dir)

    def test_the_number_of_this_process_blocks_nothing(self):
        self.assert_cleaned(self.old_run(os.getpid()))

    def test_a_live_run_is_never_touched(self):
        run_dir = self.old_run(self.process().pid)
        self.assert_nothing_ended(run_dir, "is live .pid .* stop it before resuming.*control.json")

    def test_a_live_run_without_a_record_is_seen_by_its_open_store(self):
        run_dir = self.old_run(None)
        code = "import sqlite3,sys,time; d=sqlite3.connect(sys.argv[1]); d.execute('select 1 from events').fetchone(); " \
               "print(1, flush=True); time.sleep(600)"
        live = self.process(sys.executable, "-c", code, str(run_dir / "run.db"))
        live.stdout.readline()
        self.assert_nothing_ended(run_dir, f"pid {live.pid} has its run.db open")
        live.kill()
        live.wait()
        self.lock.unlink()
        self.assert_cleaned(run_dir)

    def test_a_peer_that_reads_the_store_blocks_nothing(self):
        run_dir = self.old_run(DEAD)
        reader = self.process(sys.executable, "-c", "import sys,time; f=open(sys.argv[1]); print(1, flush=True); "
                              "time.sleep(600)", str(run_dir / "run.db"))
        reader.stdout.readline()
        self.assert_cleaned(run_dir)

    def test_a_renamed_registered_folder_is_cleaned(self):
        run_dir = self.old_run(DEAD)
        cli._refuse_resume_of_a_live_run(run_dir)           # the first look registers a run of an older version
        shutil.rmtree(run_dir / "worktrees")
        wt.git(self.repo, "worktree", "prune")
        self.assert_cleaned(run_dir.rename(self.tmp / "renamed"))

    def test_an_unregistered_folder_names_the_way_out_and_the_way_works(self):
        run_dir = self.old_run(DEAD, self.tmp / "unknown")
        self.assert_nothing_ended(run_dir, f"not registered.*move it to {re.escape(str(self.runs / self.run_id))}")
        self.lock.unlink()
        shutil.rmtree(run_dir / "worktrees")
        wt.git(self.repo, "worktree", "prune")
        run_dir.rename(self.runs / self.run_id)
        self.assert_cleaned(self.runs / self.run_id)

    def test_a_restored_folder_names_the_way_out_and_the_way_works(self):
        run_dir = self.old_run(DEAD)
        (run_dir / resume.FOLDER_FILE).write_text('{"inode": 1}')
        self.assert_nothing_ended(run_dir, f"was restored.*delete {re.escape(str(run_dir / resume.FOLDER_FILE))}")
        self.lock.unlink()
        (run_dir / resume.FOLDER_FILE).unlink()
        self.assert_cleaned(run_dir)

    def test_an_unreadable_run_id_ends_nothing(self):
        run_dir = self.old_run(DEAD)
        with mock.patch("jbi.peer_coordination._read_run_state_ro", return_value=None):
            self.assert_nothing_ended(run_dir, "cannot read the run id")

    def test_a_store_that_names_no_run_uses_the_name_of_its_folder(self):
        folder = self.tmp / "nameless"
        folder.mkdir()
        Store(folder / "run.db", {"run": {}}).close()
        self.assertIsNone(resume.why_not_ours(folder, "nameless"))
        self.old_run(DEAD)
        self.assertIn("not run", resume.why_not_ours(folder, self.run_id))

    def test_an_error_in_the_proof_ends_nothing(self):
        run_dir = self.old_run(DEAD)
        with mock.patch.object(resume, "_not_registered", side_effect=OSError("disk")):
            self.assert_nothing_ended(run_dir, "cannot prove.*disk. Make that path readable")

    def test_recover_refuses_a_copy(self):
        copy = self.copy(self.old_run(self.process().pid))
        (copy / "control.json").unlink()
        with self.assertRaises(SystemExit) as refused:
            cli.recover_command(Namespace(run_dir=copy), then_resume=False)
        self.assertIn("is a copy", str(refused.exception))

    def test_a_new_run_registers_its_folder(self):
        run_dir = self.old_run(DEAD, self.tmp / "new")
        (run_dir / "run.db").unlink()
        Store(run_dir / "run.db", {"run": {"id": self.run_id}}).close()
        self.assertEqual(json.loads((run_dir / resume.FOLDER_FILE).read_text()), {"inode": os.stat(run_dir).st_ino})


if __name__ == "__main__":
    unittest.main()
