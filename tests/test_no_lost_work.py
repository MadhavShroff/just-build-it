"""No stop, abort, discard or removal can lose an edit (2026-12-24)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import worktrees as wt
from tests.test_standalone_runtime import NeutralDispatch


class SavedWork(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / "repo"
        self.repo.mkdir()
        wt.init_repo(self.repo)
        for name in ("a.txt", "b.txt", "c.txt"):
            (self.repo / name).write_text("base\n")
        self.base = wt.commit_all(self.repo, "base")
        self.tree = wt.create_worktree(self.repo, "T1", self.base, Path(self.tmp.name) / "worktrees")

    def show(self, ref, name):
        return wt.git(self.repo, "show", f"{ref}:{name}")

    def saved(self):
        return wt.git(self.repo, "for-each-ref", "--format=%(refname)", "refs/jbi-saved/T1/").splitlines()

    def edit(self):
        (self.tree / "a.txt").write_text("edited\n")
        (self.tree / "new.txt").write_text("untracked\n")

    def test_discard_keeps_edits_and_untracked_files(self):
        self.edit()
        wt.discard_changes(self.tree)
        self.assertEqual(wt.dirty_paths(self.tree), [])
        ref, = self.saved()
        self.assertEqual((self.show(ref, "a.txt"), self.show(ref, "new.txt")), ("edited", "untracked"))

    def test_remove_worktree_keeps_edits(self):
        self.edit()
        wt.remove_worktree(self.repo, self.tree)
        self.assertFalse(self.tree.exists())
        self.assertEqual(self.show(self.saved()[0], "new.txt"), "untracked")

    def test_a_clean_tree_and_a_repeated_save_add_no_ref(self):
        self.assertIsNone(wt.save_work(self.tree, "x"))
        self.edit()
        before = wt.git(self.tree, "status", "--porcelain")
        self.assertEqual(wt.save_work(self.tree, "x"), wt.save_work(self.tree, "x"))
        self.assertEqual(len(self.saved()), 1)
        self.assertEqual(wt.git(self.tree, "status", "--porcelain"), before)

    def conflict(self):
        for name in ("a.txt", "b.txt"):
            (self.tree / name).write_text("task\n")
            (self.repo / name).write_text("develop\n")
        wt.commit_all(self.tree, "task")
        wt.commit_all(self.repo, "develop")
        self.develop = wt.git(self.repo, "symbolic-ref", "--short", "HEAD")
        self.assertEqual(wt.start_merge_no_commit(self.tree, self.develop)[1], ["a.txt", "b.txt"])

    def test_an_interrupted_merge_takes_its_finished_files_back(self):
        self.conflict()
        (self.tree / "a.txt").write_text("task and develop\n")      # finished; b.txt still has markers
        (self.tree / "c.txt").write_text("follow-up edit\n")
        wt.abort_merge(self.tree, interrupted=True)
        self.assertFalse(wt.merge_in_progress(self.tree))
        wt.start_merge_no_commit(self.tree, self.develop)
        self.assertEqual(sorted(wt.restore_interrupted_merge(self.tree)), ["a.txt", "c.txt"])
        self.assertEqual((self.tree / "a.txt").read_text(), "task and develop\n")
        self.assertIn("<<<<<<<", (self.tree / "b.txt").read_text())

    def test_a_binary_file_in_the_interrupted_merge_does_not_stop_the_task(self):
        self.conflict()
        (self.tree / "a.txt").write_text("task and develop\n")
        (self.tree / "state.gz").write_bytes(b"\x1f\x8b\x08\x00binary")
        wt.abort_merge(self.tree, interrupted=True)
        wt.start_merge_no_commit(self.tree, self.develop)
        self.assertEqual(sorted(wt.restore_interrupted_merge(self.tree)), ["a.txt", "state.gz"])
        self.assertIn("<<<<<<<", (self.tree / "b.txt").read_text())

    def test_a_file_that_moved_on_develop_is_not_taken_back(self):
        self.conflict()
        (self.tree / "a.txt").write_text("old resolution\n")
        wt.abort_merge(self.tree, interrupted=True)
        (self.repo / "a.txt").write_text("develop moved\n")
        wt.commit_all(self.repo, "develop 2")
        wt.start_merge_no_commit(self.tree, self.develop)
        self.assertEqual(wt.restore_interrupted_merge(self.tree), [])

    def test_a_failed_merge_is_kept_but_not_taken_back(self):
        self.conflict()
        (self.tree / "a.txt").write_text("bad resolution\n")
        wt.abort_merge(self.tree)
        self.assertEqual(self.show(self.saved()[0], "a.txt"), "bad resolution")
        wt.start_merge_no_commit(self.tree, self.develop)
        self.assertEqual(wt.restore_interrupted_merge(self.tree), [])


class StandDown(NeutralDispatch):
    def test_owned_edits_are_committed_when_an_unowned_edit_is_present(self):
        self.sup._task_lease("t1", self.worktree)
        (self.worktree / "src").mkdir(exist_ok=True)
        (self.worktree / "src" / "t1.txt").write_text("owned work\n")
        (self.worktree / "other.txt").write_text("unowned\n")
        self.sup._stand_down_task("t1")
        self.assertEqual(wt.git(self.worktree, "show", "HEAD:src/t1.txt"), "owned work")
        self.assertEqual((self.worktree / "other.txt").read_text(), "unowned\n")
        self.assertEqual(self.sup.tracking.get_task("t1")["head_commit"], wt.head(self.worktree, "HEAD"))

    def test_a_stop_before_the_branch_is_back_keeps_the_recorded_work(self):
        self.sup._task_lease("t1", self.worktree)
        (self.worktree / "src").mkdir(exist_ok=True)
        (self.worktree / "src" / "t1.txt").write_text("work\n")
        work = wt.commit_all(self.worktree, "work")
        self.sup.tracking.record_commit("t1", work)
        wt.git(self.worktree, "checkout", "-q", "--detach", f"{work}^")      # where a release leaves it
        self.sup._stand_down_task("t1")
        self.assertEqual(self.sup.tracking.get_task("t1")["head_commit"], work)


for _name in [n for n in dir(NeutralDispatch) if n.startswith("test_")]:
    setattr(StandDown, _name, None)         # the inherited arms run in their own module
del NeutralDispatch
if __name__ == "__main__":
    unittest.main()
