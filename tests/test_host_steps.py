"""Host steps that followed a forged `.git` file or a link, and a head that reached CI with no acceptance (2026-12-31)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import bootstrap, guards, lanes, services, worktrees as wt
from tests.test_host_env import write
from tests.test_host_faults import NoFence


class Forged(unittest.TestCase):
    def setUp(self):
        self.top = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.repo, self.host, self.trees = self.top / "repo", self.top / "host", self.top / "trees"
        for root, name in ((self.repo, "a.txt"), (self.host, "secret.txt")):
            write(root, {name: "x\n"})
            wt.init_repo(root)
        wt.commit_all(self.repo, "base")
        self.secret = wt.commit_all(self.host, "outside")
        self.tree = wt.create_worktree(self.repo, "t", "main", self.trees)
        self.own = wt._RUNTIME_GIT[self.tree][0]
        self.addCleanup(wt._RUNTIME_GIT.pop, self.tree, None)

    def forge(self, pinned):
        (self.tree / ".git").write_text(f"gitdir: {self.host / '.git'}\n")
        if not pinned:
            wt._RUNTIME_GIT.pop(self.tree, None)

    def test_a_snapshot_exports_no_outside_repository(self):
        for pinned in (True, False):
            for commit in (self.secret, None):
                with self.subTest(pinned=pinned, commit=commit):
                    self.setUp()
                    self.forge(pinned)
                    dest = self.top / "snap"
                    if pinned and commit is None:       # the registered index lists the files of the task
                        services.snapshot_tree(self.tree, dest)
                        self.assertTrue((dest / "a.txt").is_file())
                    else:
                        with self.assertRaises(services.ServiceError):
                            services.snapshot_tree(self.tree, dest, commit=self.secret if commit else None)
                    self.assertFalse((dest / "secret.txt").exists())

    def test_a_snapshot_of_a_registered_worktree_works_without_a_pin(self):
        wt._RUNTIME_GIT.pop(self.tree)
        services.snapshot_tree(self.tree, self.top / "snap", commit=wt.head(self.tree, "HEAD"))
        self.assertTrue((self.top / "snap/a.txt").is_file())

    def test_a_git_entry_that_is_a_link_is_not_registered(self):
        wt._RUNTIME_GIT.pop(self.tree)
        (self.tree / ".git").unlink()
        (self.tree / ".git").symlink_to(self.host / ".git")
        self.assertIsNone(wt.registered_git(self.tree))

    def test_a_resume_removes_no_lock_of_an_outside_repository(self):
        outside, mine = self.host / ".git/index.lock", self.own / "index.lock"
        for lock in (outside, mine):
            lock.touch()
        for pinned in (True, False):
            self.forge(pinned)
            self.assertEqual(wt.clear_dead_locks(self.trees), ["t"] if pinned else [])
            self.assertEqual((outside.exists(), mine.exists()), (True, False))

    def test_a_squash_merge_runs_no_command_of_the_config(self):
        wt.git(self.repo, "checkout", "-q", "-b", "feat")
        write(self.repo, {"b.txt": "b\n"})
        wt.commit_all(self.repo, "feat")
        wt.git(self.repo, "checkout", "-q", "main")
        subprocess.run(["git", "-C", str(self.repo), "config", "core.fsmonitor", f"echo x > {self.top}/ran;"], check=True)
        tree = wt.squash_merge_tree(self.repo, "main", "feat", self.top / "tmp")
        self.assertIn("b.txt", wt.git(self.repo, "ls-tree", "--name-only", tree))
        self.assertFalse((self.top / "ran").exists())

    def test_the_commands_file_is_not_read_through_a_link(self):
        write(self.host, {"commands.json": json.dumps({"build": "echo OUTSIDE; false", "lint": "true"})})
        for link, target in ((".jbi/commands.json", self.host / "commands.json"), (".jbi", self.host)):
            with self.subTest(link):
                root = self.top / link.replace("/", "-")
                (root / link).parent.mkdir(parents=True, exist_ok=True)
                (root / link).symlink_to(target)
                lane = lanes.run_checks(("build",), root)
                for ok, said in (bootstrap.check(root), (lane.ok, lane.notes[0])):
                    self.assertFalse(ok)
                    self.assertIn("is a link that leaves", said)

    def test_the_javascript_check_has_a_limit(self):
        write(self.top, {"bin/node": "#!/bin/sh\nexec sleep 20\n", "good.mjs": "const a = [1];\n", "bad.mjs": "const a = [1;\n"})
        (self.top / "bin/node").chmod(0o755)
        with mock.patch.dict(os.environ, {"PATH": f"{self.top}/bin:{os.environ['PATH']}"}), \
                mock.patch.object(guards, "NODE_CHECK_TIMEOUT", 0.3, create=True), \
                mock.patch.object(guards.subprocess, "run", wraps=subprocess.run) as run:
            self.assertIsNone(guards.check_syntax(self.top / "good.mjs"))
            self.assertIn("bad.mjs", guards.check_syntax(self.top / "bad.mjs") or "")
        self.assertEqual({c.kwargs.get("timeout") for c in run.call_args_list}, {0.3})


class UntestedHead(NoFence):
    """The head that goes to CI is a head that acceptance passed on."""

    def begin(self, sync_at):
        self.start({"x.txt": "a\n"})
        self.sup._task_update("a", acceptance="true", acceptance_head=self.head)
        self.heads, self.sent, self.syncs, self.gate = [], [], 0, []
        real = self.sup._run_acceptance_command

        def sync(tid, tree, base):
            self.syncs += 1
            if self.syncs == sync_at:
                write(tree, {"base.txt": "b\n"})
                wt.commit_all(tree, "sync")
            return True, []

        def acceptance(task, tree):
            self.heads.append(wt.head(tree, "HEAD"))
            if self.gate:
                self.sup._gate_deferred["a"] = self.gate.pop()        # as the real wait for GATE ends
                return False, "exit 1\nwaiting for GATE capacity: full"
            return real(task, tree)

        def handover(repo, task, **kw):
            self.sent.append(task["commit"])
            raise RuntimeError("the test ends here")
        self.sup._sync_with_origin_base, self.sup._run_acceptance_command = sync, acceptance
        self.sup._merge_retry_backoffs = ()
        self.sup.ci_adapter = mock.Mock()
        self.sup.ci_adapter.handover.side_effect = handover

    def assert_tested(self, runs):
        self.assertEqual(len(self.heads), runs)
        self.assertEqual(self.sent, [wt.head(self.tree, "HEAD")])
        self.assertEqual(self.doc()["acceptance_head"], self.sent[0])

    def test_a_reviewed_task_that_syncs_before_the_merge_step(self):
        self.begin(sync_at=1)
        self.sup._task_update("a", full_review_passed=True, full_review_commit=self.head)
        self.assertEqual(self.merge(), ["merge"])
        self.assert_tested(1)

    def test_a_wait_for_gate_after_the_sync(self):
        self.begin(sync_at=2)
        self.gate = ["full"]
        self.merge()
        self.assertEqual((self.sent, int(self.doc().get("attempts") or 0)), ([], 0))
        self.merge()
        self.assert_tested(2)

    def test_a_restart_after_the_sync(self):
        self.begin(sync_at=0)
        write(self.tree, {"base.txt": "b\n"})
        self.sup._task_update("a", commit=wt.commit_all(self.tree, "sync"))      # the process ended here
        self.merge()
        self.assert_tested(1)

    def test_a_tested_head_costs_no_second_acceptance(self):
        self.begin(sync_at=0)
        self.merge()
        self.assert_tested(0)

    def test_a_level_without_an_acceptance_stage_gets_none(self):
        self.begin(sync_at=0)
        self.sup._task_update("a", rigor="vibe", acceptance_head=None, status="merging")
        with self.assertRaises(RuntimeError):
            self.sup._merge("a", "vibe", self.tree)
        self.assertEqual((self.heads, self.sent), ([], [self.head]))

    def test_a_level_without_an_acceptance_stage_tests_a_head_that_the_merge_step_moved(self):
        self.begin(sync_at=1)
        self.sup._task_update("a", rigor="vibe", acceptance_head=None, status="merging")
        with self.assertRaises(RuntimeError):
            self.sup._merge("a", "vibe", self.tree)
        self.assert_tested(1)

    def test_a_red_acceptance_is_no_tested_head(self):
        self.begin(sync_at=0)
        self.sup._task_update("a", acceptance="false", acceptance_head=None)
        self.assertFalse(self.sup._run_acceptance_command(self.doc(), self.tree)[0])
        self.assertIsNone(self.doc().get("acceptance_head"))


for _name in [n for n in dir(NoFence) if n.startswith("test_")]:
    setattr(UntestedHead, _name, None)         # those tests run in their own file
del NoFence

if __name__ == "__main__":
    unittest.main()
