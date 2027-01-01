"""After a stop, approved work starts first and a yarn state file does not refuse a checkout (2026-12-25)."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import waves, worktrees as wt


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


class RestartOrder(unittest.TestCase):
    def plan(self, **merge):
        row = {"status": "ready", "deps": [], "attempts": 9}
        return {"order": ["new", "approved"], "tasks": {
            "new": {**row, "id": "new", "stage": "implement"},
            "approved": {**row, "id": "approved", "attempts": 2, **merge}}}

    def test_a_task_that_stopped_at_merge_starts_first(self):
        plan = self.plan(stage="merge", resume_after="implement")
        self.assertEqual(waves.prioritize_ready(plan), ["approved", "new"])

    def test_a_task_that_goes_back_to_implement_keeps_its_place(self):
        plan = self.plan(stage="merge", resume_after=None)
        self.assertEqual(waves.prioritize_ready(plan), ["new", "approved"])

    def test_a_task_that_waited_for_the_paths_of_another_goes_after_it(self):
        """2026-12-27: a restart gave the paths of S04-B3b to C01-B3a, which had waited for them."""
        plan = self.plan(stage="implement")
        self.assertEqual(waves.prioritize_ready(plan), ["new", "approved"])
        plan["tasks"]["new"]["not_started"] = {"reason": "approved holds a path that this task owns", "since": "x"}
        self.assertEqual(waves.prioritize_ready(plan), ["approved", "new"])
        plan["tasks"]["approved"]["status"] = "merged"
        self.assertEqual(waves.prioritize_ready(plan), ["new"])


class ParkedCheckout(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo, self.root = Path(tmp.name) / "repo", Path(tmp.name) / "trees"
        (self.repo / "app/.yarn").mkdir(parents=True)
        self.root.mkdir()
        git(self.repo, "init", "-q", "-b", "main")
        (self.repo / "app/.yarn/install-state.gz").write_text("base")
        (self.repo / "code.ts").write_text("base")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "base")
        self.base = git(self.repo, "rev-parse", "HEAD")
        git(self.repo, "checkout", "-q", "-b", "jbi-parked/T1-abc")
        (self.repo / "work.ts").write_text("work")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", "work")
        self.head = git(self.repo, "rev-parse", "HEAD")
        git(self.repo, "checkout", "-q", "main")
        self.tree = self.root / "T1"
        git(self.repo, "worktree", "add", "-q", "--detach", str(self.tree), self.base)

    def test_a_yarn_state_file_does_not_refuse_the_checkout(self):
        (self.tree / "app/.yarn/install-state.gz").write_text("yarn wrote this")
        wt.restore_worktree(self.repo, "T1", self.base, self.root, self.head)
        self.assertEqual((self.tree / "work.ts").read_text(), "work")

    def test_an_edit_of_a_code_file_still_refuses_and_stays(self):
        (self.tree / "code.ts").write_text("edited")
        with self.assertRaises(wt.GitError):
            wt.restore_worktree(self.repo, "T1", self.base, self.root, self.head)
        self.assertEqual((self.tree / "code.ts").read_text(), "edited")


if __name__ == "__main__":
    unittest.main()
