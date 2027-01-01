"""Several real runs share one repository. They stop together and start together, and keep every edit."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import worktrees as wt
from tests.test_branch_flags import ROOT, make_repo

RUNS = ("r1", "r2", "r3", "r4")


class RestartTogether(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-together-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = make_repo(self.tmp)
        self.env = {**os.environ, "JBI_HOME": str(self.tmp / "home"), "JBI_SIM_SLOW": "3"}
        self.procs: dict[str, subprocess.Popen] = {}
        self.addCleanup(lambda: [p.kill() for p in self.procs.values()])

    def jbi(self, *args):
        return [sys.executable, "-m", "jbi", *args]

    def spawn(self, run, *args):
        log = open(self.tmp / f"{run}.log", "a")
        self.addCleanup(log.close)
        self.procs[run] = subprocess.Popen(self.jbi(*args), env=self.env, cwd=ROOT, stdout=log, stderr=log)

    def wait(self, what, check, seconds=45):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if check():
                return
            time.sleep(0.2)
        self.fail(f"{what}\n" + "\n".join((self.tmp / f"{r}.log").read_text()[-600:] for r in RUNS))

    def dir(self, run):
        return self.tmp / "home" / "runs" / run

    def tree(self, run):
        return self.dir(run) / "worktrees" / f"{run}-a"

    def on_branch(self, run):
        return (self.tree(run) / ".git").exists() and wt.current_branch_or_none(self.tree(run)) == f"jbi/{run}-a"

    def control_pid(self, run):
        try:
            return json.loads((self.dir(run) / "control.json").read_text()).get("pid")
        except (OSError, ValueError):
            return None

    def state(self, run):
        done = subprocess.run(self.jbi("status", str(self.dir(run)), "--json"), env=self.env, cwd=ROOT,
                              capture_output=True, text=True, timeout=30)
        data = json.loads(done.stdout)
        return data.get("state", data)

    def start_all_with_edits(self):
        for run in RUNS:
            dag = self.tmp / f"{run}.json"
            dag.write_text(json.dumps({"tasks": [{"id": f"{run}-a", "title": "A", "goal": "build", "acceptance": "true",
                                                  "owns": [f"src/{run}.py", f"notes/{run}.txt"]}]}))
            self.spawn(run, "--repo", str(self.repo), "--dag", str(dag), "--offline", "--no-tailscale", "--no-menu",
                       "--registry", str(self.tmp / f"{run}-reg.json"), "--run-id", run, "--start")
        for run in RUNS:
            self.wait(f"{run} has no session", lambda: self.on_branch(run) and self.sessions(run) > 0)
            (self.tree(run) / "notes").mkdir(exist_ok=True)
            (self.tree(run) / "notes" / f"{run}.txt").write_text(f"uncommitted work of {run}\n")

    def stop_all(self, sig):
        for proc in self.procs.values():
            proc.send_signal(sig)
        for proc in self.procs.values():
            proc.wait(60)
        self.before = {run: self.sessions(run) for run in RUNS}

    def resume_all(self):
        for run in RUNS:
            self.spawn(run, "--start", "resume", str(self.dir(run)), "--offline", "--no-tailscale", "--no-menu")
        for run in RUNS:
            self.wait(f"{run} did not start again", lambda: self.control_pid(run) == self.procs[run].pid)

    def sessions(self, run):
        """How many agent sessions the run started, over all its processes."""
        if not (self.dir(run) / "run.db").exists():
            return 0
        with sqlite3.connect(f"file:{self.dir(run)}/run.db?mode=ro", uri=True) as db:
            return db.execute("SELECT count(*) FROM events WHERE type='session.status' "
                              "AND ops LIKE '%\"status\": \"running\"%'").fetchone()[0]

    def assert_every_edit_is_back(self):
        """The first session after the start works in a tree that has the edit."""
        for run in RUNS:
            self.wait(f"{run} started no session", lambda: self.sessions(run) > self.before[run])
            note = self.tree(run) / "notes" / f"{run}.txt"
            self.assertTrue(self.on_branch(run), run)
            self.assertEqual(note.read_text(), f"uncommitted work of {run}\n")

    def test_a_normal_stop_and_start_of_all_runs(self):
        self.start_all_with_edits()
        self.stop_all(signal.SIGTERM)
        self.resume_all()
        self.assert_every_edit_is_back()

    def test_a_kill_9_and_start_of_all_runs(self):
        self.start_all_with_edits()
        self.stop_all(signal.SIGKILL)
        self.resume_all()
        self.assert_every_edit_is_back()

    def test_pause_then_stop_then_start_then_unpause(self):
        self.start_all_with_edits()
        for run in RUNS:
            done = subprocess.run(self.jbi("pause", "all", "--run-dir", str(self.dir(run))), env=self.env, cwd=ROOT,
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
        self.stop_all(signal.SIGTERM)
        self.resume_all()
        for run in RUNS:
            self.wait(f"{run} is not paused after the start",
                      lambda: (self.dir(run) / "control.json").exists() and self.state(run)["run"].get("operator_pause"))
            done = subprocess.run(self.jbi("resume", "all", "--run-dir", str(self.dir(run))), env=self.env, cwd=ROOT,
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
        self.assert_every_edit_is_back()


if __name__ == "__main__":
    unittest.main()
