"""A merged task leaves no parked branch and no saved ref behind (2026-12-26)."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import gc, worktrees as wt

HEX = "0123456789abcdef0123456789abcdef"


class MergedRefs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo, self.runs = Path(tmp.name) / "repo", Path(tmp.name) / "runs"
        self.repo.mkdir()
        wt.init_repo(self.repo)
        (self.repo / "a.txt").write_text("base\n")
        sha = wt.commit_all(self.repo, "base")
        self.keep = ["refs/heads/jbi-parked/T1-B-" + HEX, "refs/heads/jbi-parked/T10-" + HEX,
                     "refs/heads/jbi/T1", "refs/jbi-saved/T10/1"]
        self.gone = ["refs/heads/jbi-parked/T1-" + HEX, "refs/jbi-saved/T1/1", "refs/jbi-saved/T1/2"]
        for ref in self.keep + self.gone:
            wt.git(self.repo, "update-ref", ref, sha)

    def run_with(self, name, state):
        run = self.runs / name
        run.mkdir(parents=True)
        con = sqlite3.connect(run / "fleet.db")
        con.execute("CREATE TABLE tasks (id TEXT, state TEXT)")
        con.execute("CREATE TABLE leases (task_id TEXT, released_at TEXT)")
        con.execute("INSERT INTO tasks VALUES ('T1', ?)", (state,))
        con.commit()
        con.close()
        return run

    def refs(self):
        return set(wt.git(self.repo, "for-each-ref", "--format=%(refname)").splitlines())

    def test_only_the_refs_of_the_merged_task_go(self):
        mine = self.run_with("mine", "merged")
        self.assertEqual(sorted(gc.drop_merged_task_refs(self.repo, "T1", self.runs, mine)), sorted(self.gone))
        self.assertTrue(set(self.keep) <= self.refs())
        self.assertFalse(set(self.gone) & self.refs())

    def test_another_live_run_that_did_not_merge_the_task_keeps_the_refs(self):
        mine = self.run_with("mine", "merged")
        self.run_with("other", "running")
        with mock.patch.object(gc.resume, "pid_alive", return_value=True):
            self.assertEqual(gc.drop_merged_task_refs(self.repo, "T1", self.runs, mine), [])
        self.assertTrue(set(self.gone) <= self.refs())

    def test_gc_sweeps_the_saved_refs_of_merged_tasks(self):
        self.run_with("mine", "merged")
        out = gc.run_gc(repo=self.repo, runs_dir=self.runs, docker_path="")
        self.assertEqual(sorted(out["saved_refs_removed"]), ["refs/jbi-saved/T1/1", "refs/jbi-saved/T1/2"])
        self.assertTrue(set(self.keep) <= self.refs())


if __name__ == "__main__":
    unittest.main()
