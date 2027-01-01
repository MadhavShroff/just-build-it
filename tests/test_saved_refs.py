"""Cleanup drops no saved or parked ref of a stopped run that did not merge the task (2027-01-01)."""
from __future__ import annotations

import sqlite3
import unittest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import gc, worktrees as wt
from tests.test_host_env import write
from tests.test_work_is_kept import Trees

HEX = "0123456789abcdef0123456789abcdef"
REFS = ["refs/heads/jbi-parked/T1-" + HEX, "refs/jbi-saved/T1/1"]


class SharedNames(Trees):
    """A ref names its task and not its run. No run is alive here, except where a test says so."""

    def setUp(self):
        super().setUp()
        self.repo, self.runs = self.repository(self.top, "repo"), self.top / "runs"
        for ref in REFS:
            wt.git(self.repo, "update-ref", ref, "main")

    def add(self, name, state, task="T1"):
        run = self.runs / name
        run.mkdir(parents=True)
        with sqlite3.connect(run / "fleet.db") as con:
            con.execute("CREATE TABLE tasks (id TEXT, state TEXT)")
            con.execute("CREATE TABLE leases (task_id TEXT, released_at TEXT)")
            con.execute("INSERT INTO tasks VALUES (?, ?)", (task, state))
        con.close()
        return run

    def left(self):
        return wt.git(self.repo, "for-each-ref", "--format=%(refname)", "refs/heads/jbi-parked", "refs/jbi-saved").splitlines()

    def gc(self, **kw):
        return gc.run_gc(repo=self.repo, runs_dir=self.runs, docker_path="", **kw)

    def test_the_refs_of_a_stopped_run_stay(self):
        mine = self.add("a-merged", "merged")
        for state in ("paused", "abandoned", "queued"):
            with self.subTest(state):
                other = self.add(f"b-{state}", state)
                out = self.gc()
                self.assertEqual((out["parked_refs_removed"], out["saved_refs_removed"], out["errors"]), ([], [], []))
                self.assertEqual(gc.drop_merged_task_refs(self.repo, "T1", self.runs, mine), [])
                self.assertEqual(self.left(), REFS)
                other.rename(self.top / other.name)

    def test_the_refs_go_when_each_run_merged_the_task(self):
        for by in ("gc", "merge"):
            with self.subTest(by):
                mine = self.add(f"{by}-1", "merged")
                self.add(f"{by}-2", "merged")
                self.add(f"{by}-3", "paused", task="T10")
                if by == "gc":
                    self.gc()
                    for ref in REFS:
                        self.assertNotIn(ref, self.left())
                        wt.git(self.repo, "update-ref", ref, "main")
                else:
                    self.assertEqual(sorted(gc.drop_merged_task_refs(self.repo, "T1", self.runs, mine)), REFS)
                    self.assertEqual(self.left(), [])

    def test_no_ref_goes_when_one_run_cannot_be_read(self):
        mine = self.add("mine", "merged")
        write(self.runs / "broken", {"fleet.db": "no database"})
        out = self.gc()
        self.assertEqual((out["parked_refs_removed"], out["saved_refs_removed"], len(out["errors"])), ([], [], 1))
        self.assertRaises(sqlite3.Error, gc.drop_merged_task_refs, self.repo, "T1", self.runs, mine)
        self.assertEqual(self.left(), REFS)


for _name in [n for n in dir(Trees) if n.startswith("test_")]:
    setattr(SharedNames, _name, None)       # they run in their own module
del Trees

if __name__ == "__main__":
    unittest.main()
