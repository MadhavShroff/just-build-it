"""A host git command uses the record of JBI, never the `.git` entry that an agent can write (2026-12-31)."""
from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import sandbox
from jbi import cli, gc, guards, open_files, registry_tests, resume, services, shim, supervisor, tool_fence, worktrees as wt
from tests.test_host_env import write
from tests.test_host_faults import NoFence
from tests import test_host_steps

ROOT = Path(__file__).resolve().parent.parent


class Record(unittest.TestCase):
    def setUp(self):
        self.top = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.repo, self.host, self.trees = self.top / "repo", self.top / "host", self.top / "trees"
        for root, files in ((self.repo, {"a.txt": "x\n"}), (self.host, {"a.txt": "1\n2\n3\n", "secret.txt": "s\n"})):
            write(root, files)
            wt.init_repo(root)
        self.enterContext(mock.patch.dict(wt._RUNTIME_GIT, clear=True))
        self.enterContext(mock.patch.dict(getattr(wt, "_REPOSITORIES", {}), clear=True))
        self.base = wt.commit_all(self.repo, "base")
        self.secret = wt.commit_all(self.host, "outside")
        self.tree = wt.create_worktree(self.repo, "t", "main", self.trees)
        self.own = wt._RUNTIME_GIT[self.tree][0]
        self.outside = self.refs()

    def refs(self):
        return wt.git(self.host, "for-each-ref")

    def forge(self, pinned=True, known=True):
        (self.tree / ".git").write_text(f"gitdir: {self.host / '.git'}\n")
        if not pinned:
            wt._RUNTIME_GIT.clear()
        if not known:
            wt._REPOSITORIES.clear()

    def folder(self, tree):
        """A `.git` folder that an agent made, with each object of the outside repository behind a link or a name."""
        git = tree / ".git"
        git.unlink(missing_ok=True)
        write(git, {"HEAD": "ref: refs/heads/main\n", "refs/heads/x": self.secret + "\n"})
        (git / "objects/info").mkdir(parents=True)
        return git

    def assert_no_export(self, tree, commit):
        dest = Path(tempfile.mkdtemp(dir=self.top))
        with self.assertRaises(services.ServiceError):
            services.snapshot_tree(tree, dest, commit=commit)
        self.assertEqual(list(dest.iterdir()), [])

    # ---- the record

    def test_a_worktree_without_a_pin_gets_the_record_of_the_main_repository(self):
        self.forge(pinned=False)
        self.assertEqual(wt.task_git(self.tree), (self.own, self.repo / ".git"))
        self.assertEqual(wt.head(self.tree, "HEAD"), self.base)

    def test_a_record_that_leads_elsewhere_is_no_record(self):
        for name, text in (("commondir", str(self.host / ".git")), ("gitdir", str(self.top / "else/.git"))):
            with self.subTest(name):
                wt._RUNTIME_GIT.clear()
                old = (self.own / name).read_text()
                (self.own / name).write_text(text + "\n")
                self.assertIsNone(wt.task_git(self.tree))
                with self.assertRaises(wt.GitError):
                    wt.pin_git_metadata(self.tree, self.repo)
                (self.own / name).write_text(old)

    def test_a_record_with_another_name_is_found(self):
        other = self.top / "trees2/t"
        wt.git(self.repo, "worktree", "add", "-q", "--detach", str(other), "main")
        self.assertEqual(wt.pin_git_metadata(other, self.repo)[0].name, "t1")

    def test_a_session_uses_the_record_of_its_spec(self):
        spec = {"workdir": str(self.tree), "git_record": [str(self.own), str(self.repo / ".git")]}
        self.forge(pinned=False, known=False)
        sandbox.adopt_git_record({"workdir": str(self.tree)})          # the spec of an older version
        self.assertEqual(wt._RUNTIME_GIT, {})
        sandbox.adopt_git_record(spec)
        self.assertEqual(sandbox.discover_git(self.tree), (self.own, self.repo / ".git"))
        self.assertEqual(sandbox._registered_git_dirs(self.tree), [self.own, self.repo / ".git"])
        self.assertEqual(wt.head(self.tree, "HEAD"), self.base)

    def test_both_programs_of_a_session_take_the_record(self):
        spec = self.top / "spec.json"
        spec.write_text(json.dumps({"workdir": str(self.tree), "tracking": str(self.top / "none.db"), "usage_path": str(self.top / "u"),
                                    "git_record": [str(self.own), str(self.repo / ".git")]}))
        for name in ("claude_mux_lite.__main__", "claude_mux_lite.mcp_tools"):
            with self.subTest(name):
                code = (f"import sys\nfrom {name} import main\nfrom claude_mux_lite import sandbox\n"
                        "try:\n    main([sys.argv[1]])\nexcept KeyError:\n    pass\nprint(len(sandbox.GIT_RECORD))")
                got = subprocess.run([sys.executable, "-c", code, str(spec)], cwd=ROOT, capture_output=True, text=True, timeout=60)
                self.assertEqual(got.stdout.split()[-1:], ["1"], got.stderr)

    # ---- F1 and F2: what a snapshot and a resume read

    def test_a_git_folder_of_an_agent_exports_nothing(self):
        for known in (True, False):
            for way in ("alternates", "alternates link", "objects", "pack", "index"):
                with self.subTest(way, known=known):
                    tree = self.top / f"f-{known}-{way.replace(' ', '-')}"
                    if known:
                        wt.git(self.repo, "worktree", "add", "-q", "--detach", str(tree), "main")
                    else:
                        wt._REPOSITORIES.clear()
                        write(tree, {"secret.txt": "tree\n"})
                    git, store = self.folder(tree), self.host / ".git/objects"
                    if way == "alternates":
                        (git / "objects/info/alternates").write_text(f"{store}\n")
                    elif way == "alternates link":
                        write(self.top, {f"alt-{known}": f"{store}\n"})
                        (git / "objects/info/alternates").symlink_to(self.top / f"alt-{known}")
                    elif way == "objects":
                        shutil.rmtree(git / "objects")
                        (git / "objects").symlink_to(store)
                    elif way == "pack":
                        for part in store.iterdir():
                            if len(part.name) == 2:
                                (git / "objects" / part.name).mkdir()
                                for one in part.iterdir():
                                    (git / "objects" / part.name / one.name).symlink_to(one)
                    else:
                        (git / "index").symlink_to(self.host / ".git/index")
                    self.assert_no_export(tree, None if way == "index" else self.secret)

    def test_a_linked_object_folder_is_refused_when_it_is_empty_too(self):
        tree = self.top / "plain"
        git = self.folder(tree)
        self.assertEqual(wt.registered_git(tree), (git, git))
        shutil.rmtree(git / "objects")
        (self.top / "empty").mkdir()
        (git / "objects").symlink_to(self.top / "empty")
        self.assertIsNone(wt.registered_git(tree))

    def test_an_outside_git_folder_that_points_back_is_not_registered(self):
        fake = self.top / "fake"
        write(fake, {"HEAD": self.secret + "\n", "gitdir": f"{self.tree / '.git'}\n", "commondir": f"{self.host / '.git'}\n",
                     "index.lock": ""})
        (self.tree / ".git").write_text(f"gitdir: {fake}\n")
        for known in (True, False):
            wt._RUNTIME_GIT.clear()
            if not known:
                wt._REPOSITORIES.clear()
            self.assertEqual(sandbox._registered_git_dirs(self.tree), [])
            self.assert_no_export(self.tree, self.secret)
            self.assertEqual(wt.clear_dead_locks(self.trees), [])
        self.assertTrue((fake / "index.lock").exists())

    def test_a_resume_finds_the_record_in_the_target_repository(self):
        wt._RUNTIME_GIT.clear()
        wt._REPOSITORIES.clear()
        (self.own / "index.lock").touch()
        self.assertEqual(wt.clear_dead_locks(self.trees, str(self.repo)), ["t"])
        self.assertEqual(wt._REPOSITORIES, {self.repo: self.repo / ".git"})

    def test_a_target_that_is_a_linked_worktree_is_no_task_worktree(self):
        wt._RUNTIME_GIT.clear()
        wt._REPOSITORIES.clear()
        inner = wt.create_worktree(self.tree, "u", "main", self.trees)
        self.assertIsNone(wt.task_git(self.tree))
        self.assertEqual(wt.task_git(inner)[1], self.repo / ".git")

    # ---- F3: a removal

    def test_a_removal_writes_nothing_in_an_outside_repository(self):
        write(self.repo, {"b.txt": "b\n"})
        wt.git(self.repo, "checkout", "-q", "-b", "feat")
        wt.commit_all(self.repo, "feat")
        wt.git(self.repo, "checkout", "-q", "main")
        tmp = self.top / "tmp"
        write(tmp, {".git": f"gitdir: {self.host / '.git'}\n", "new.txt": "n\n"})
        with self.assertRaises(wt.GitError):
            wt.squash_merge_tree(self.repo, "main", "feat", tmp)
        self.assertEqual(self.refs(), self.outside)
        self.assertTrue((tmp / "new.txt").is_file())

    def test_a_removal_saves_the_work_in_the_main_repository(self):
        write(self.tree, {"new.txt": "n\n"})
        self.forge(pinned=False, known=False)
        wt.remove_worktree(self.repo, self.tree)
        self.assertEqual(self.refs(), self.outside)
        ref = wt.git(self.repo, "for-each-ref", "--format=%(refname)", wt.SAVED_REFS)
        self.assertIn("new.txt", wt.git(self.repo, "ls-tree", "--name-only", ref))

    def test_the_sweeps_judge_a_merged_worktree_by_its_record(self):
        run = self.top / "runs/r-invented"
        run.mkdir(parents=True)
        db = supervisor.Tracking(run / "fleet.db")
        self.addCleanup(db.close)
        rows = mock.Mock(execute=lambda sql: mock.Mock(fetchall=lambda: [("t", "merged")] if "state" in sql else []))
        for sweep in ("gc", "resume"):
            with self.subTest(sweep):
                self.tree = run / "worktrees" / "t"
                wt._RUNTIME_GIT.clear()
                wt.git(self.repo, "worktree", "add", "-q", "--detach", str(self.tree), "main")
                write(self.tree, {"new.txt": "n\n"})
                self.forge(known=False)
                with mock.patch.object(gc.sqlite3, "connect", return_value=rows), \
                        mock.patch.object(resume, "_leased_worktrees", return_value={str(self.tree): ("merged", "t")}), \
                        mock.patch.object(wt, "dirty_paths", wraps=wt.dirty_paths) as dirty:
                    if sweep == "gc":
                        gc.run_gc(repo=self.repo, runs_dir=self.top / "runs", dry_run=True, docker_path="")
                    else:
                        resume.reclaim_worktrees(self.repo, run, resume.OrphanReport())
                    self.assertTrue(dirty.called)
                    self.assertEqual(wt.task_git(self.tree)[1], self.repo / ".git")
                self.assertTrue((self.tree / "new.txt").exists())
                self.assertEqual(self.refs(), self.outside)
                (self.tree / ".git").write_text(f"gitdir: {wt.task_git(self.tree)[0]}\n")
                wt.remove_worktree(self.repo, self.tree)

    def test_the_sweeps_read_no_folder_that_the_repository_did_not_register(self):
        run = self.top / "runs/r-invented"
        tree = run / "worktrees/t2"
        write(tree, {".git": f"gitdir: {self.host / '.git'}\n"})
        write(run, {"fleet.db": ""})
        rows = mock.Mock(execute=lambda sql: mock.Mock(fetchall=lambda: [("t2", "merged")] if "state" in sql else []))
        with mock.patch.object(gc.sqlite3, "connect", return_value=rows), \
                mock.patch.object(resume, "_leased_worktrees", return_value={str(tree): ("merged", "t2")}), \
                mock.patch.object(wt, "dirty_paths", side_effect=AssertionError("git ran on the outside repository")):
            gc.run_gc(repo=self.repo, runs_dir=self.top / "runs", dry_run=True, docker_path="")
            report = resume.OrphanReport()
            resume.reclaim_worktrees(self.repo, run, report)
        self.assertEqual([r["path"] for r in report.worktrees_kept], [str(tree)])

    # ---- F6: each other host step

    def test_no_read_step_follows_the_git_entry(self):
        self.forge()
        self.assertEqual(guards._git_head_line_count(self.tree, "a.txt"), 1)
        self.assertTrue(wt.is_ancestor(self.tree, self.base, "HEAD"))
        self.assertFalse(wt.base_conflicts(self.tree, self.base))
        with self.assertRaises(wt.GitError):
            wt.is_ancestor(self.tree, self.secret, "HEAD")
        write(self.tree, {"a.txt": "<<<<<<< a\n=======\n>>>>>>> b\n", "secret.txt": "<<<<<<< a\n=======\n>>>>>>> b\n"})
        self.assertEqual(wt.has_conflict_markers(self.tree), ["a.txt"])
        self.assertEqual(supervisor.Supervisor._unresolved_conflict_files(self.tree), ["a.txt"])

    def test_the_preflight_repairs_the_entry_and_keeps_the_work(self):
        for way in ("file", "folder"):
            with self.subTest(way):
                self.forge()
                if way == "folder":
                    self.folder(self.tree)
                write(self.tree, {"work.txt": "w\n"})
                ok, notes = wt.preflight_worktree(self.tree, self.repo)
                self.assertTrue(ok, notes)
                self.assertIn("auto-restored broken worktree .git metadata", notes)
                self.assertEqual((self.tree / ".git").read_text(), f"gitdir: {self.own}\n")
                self.assertTrue((self.tree / "work.txt").is_file())
        self.assertNotIn("auto-restored broken worktree .git metadata", wt.preflight_worktree(self.tree, self.repo)[1])

    def test_no_raw_git_call_uses_an_environment_without_the_record(self):
        """A new raw call in these files must use `task_env`. The named functions run in the main repository."""
        allowed = {"worktrees.py": 7, "guards.py": 2, "supervisor.py": 1}
        for name, count in allowed.items():
            text = (ROOT / "jbi" / name).read_text()
            self.assertEqual(text.count("_host_env()") - text.count("def _host_env()"), count, name)


class Syntax(unittest.TestCase):
    def test_a_check_at_its_limit_says_so_and_is_no_error(self):
        top = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write(top, {"bin/node": "#!/bin/sh\nexec sleep 20\n", "a.mjs": "const = 123;\n"})
        (top / "bin/node").chmod(0o755)
        wt.init_repo(top)
        lines = []
        with mock.patch.dict(os.environ, {"PATH": f"{top}/bin:{os.environ['PATH']}"}), \
                mock.patch.object(guards, "NODE_CHECK_TIMEOUT", 0.3):
            self.assertEqual(guards.validate_worktree_edits(top, ["a.mjs", "bin"], log=lines.append), [])
        self.assertEqual(lines, ["a.mjs: syntax not checked: node --check reached its limit of 0.3 s"])


class AmendedAcceptance(NoFence):
    begin, assert_tested = test_host_steps.UntestedHead.begin, test_host_steps.UntestedHead.assert_tested

    def test_an_amended_command_runs_before_ci(self):
        self.amend()
        self.merge()
        self.assert_tested(1)
        self.assertFalse(supervisor._acceptance_changed(self.doc()))

    def test_an_amended_command_of_an_older_version_runs_before_ci(self):
        self.amend()
        self.sup._task_update("a", acceptance_hash=None)
        self.merge()
        self.assert_tested(1)

    def amend(self):
        self.begin(sync_at=0)
        self.assertTrue(self.sup._run_acceptance_command(self.doc(), self.tree)[0])
        self.sup._task_update("a", acceptance="true && true", amendments=[{"after": {"acceptance": "true && true"}}])
        self.heads.clear()

    def test_the_same_command_costs_no_second_run(self):
        self.begin(sync_at=0)
        self.sup._run_acceptance_command(self.doc(), self.tree)
        self.sup._task_update("a", amendments=[{"after": {"acceptance": "true"}}])
        self.heads.clear()
        self.merge()
        self.assert_tested(0)


class FullHost(NoFence):
    """No free descriptor: the fence did not start, and no check passed."""

    def test_no_pipe_and_no_scratch_folder_are_a_fence_that_did_not_start(self):
        full = OSError(errno.EMFILE, "Too many open files")
        tree = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with mock.patch.object(open_files, "pipe", side_effect=full):
            got = shim.run_command("true", cwd=tree, env=dict(os.environ), timeout=9, life=True)
            self.assertEqual((got.returncode, got.started), (127, False))
            with self.assertRaises(tool_fence.FenceError):
                tool_fence.run(["true"], tree, cwd=tree, env=dict(os.environ), timeout=9)
        with mock.patch.object(tool_fence.tempfile, "TemporaryDirectory", side_effect=full), self.assertRaises(tool_fence.FenceError):
            tool_fence.run(["true"], tree, cwd=tree, env=dict(os.environ), timeout=9)

    def test_registry_tests_on_a_full_host_are_no_pass(self):
        self.start({"x.txt": "a\n"})
        write(self.tree, {"y.txt": "y\n"})
        wt.commit_all(self.tree, "work")
        for code, passed in ((errno.EMFILE, False), (errno.ENFILE, False), (errno.ENOENT, True)):
            with mock.patch.object(registry_tests, "check", side_effect=OSError(code, "x")):
                ok, notes = self.sup._run_registry_tests("a", self.tree, "main")
            self.assertEqual(ok, passed)
            self.assertEqual(bool(supervisor._host_fault_of(notes)), not passed)

    def test_the_pipe_takes_no_standard_descriptor(self):
        code = ("import os, sys\nsys.path.insert(0, sys.argv[1])\nfrom jbi import open_files\nout = os.dup(1)\n"
                "for fd in map(int, sys.argv[2]): os.close(fd)\nn = len(os.listdir('/proc/self/fd'))\na, b = open_files.pipe()\n"
                "os.write(b, b'x')\nok = min(a, b) > 2 and os.read(a, 1) == b'x' and not os.get_inheritable(b)\n"
                "ok = ok and len(os.listdir('/proc/self/fd')) == n + 2\nos.write(out, b'yes' if ok else b'no')")
        for closed in ("0", "01", "02", "12", "012", ""):
            got = subprocess.run([sys.executable, "-c", code, str(ROOT), closed], capture_output=True, text=True, timeout=30)
            self.assertEqual(got.stdout, "yes", (closed, got.stderr))

    def test_a_pipe_that_fails_half_way_leaves_no_descriptor(self):
        before = len(os.listdir("/proc/self/fd"))
        with mock.patch.object(open_files.fcntl, "fcntl", side_effect=[os.dup(2), OSError(errno.EMFILE, "x")]), \
                self.assertRaises(OSError):
            open_files.pipe()
        self.assertEqual(len(os.listdir("/proc/self/fd")), before)


class Sync(NoFence):
    def test_a_sync_fetches_nothing_into_an_outside_repository(self):
        self.start({"x.txt": "a\n"})
        with tempfile.TemporaryDirectory() as top:
            host, remote = Path(top) / "host", Path(top) / "remote"
            for root in (host, remote):
                write(root, {"h.txt": "h\n"})
                wt.init_repo(root)
                wt.commit_all(root, "h")
            wt.git(host, "remote", "add", "origin", str(remote))
            (self.tree / ".git").write_text(f"gitdir: {host / '.git'}\n")
            type(self.sup)._sync_with_origin_base(self.sup, "a", self.tree, "main")
            self.assertIsNone(wt.head(host, "refs/remotes/origin/main"))

    def test_a_resume_names_the_target_repository(self):
        self.start({"x.txt": "a\n"})
        with mock.patch.object(wt, "clear_dead_locks", return_value=[]) as clear, \
                mock.patch.object(cli, "_reclaim_orphans_on_resume"), mock.patch.object(resume, "why_not_ours", return_value=None):
            cli.prepare_resume(self.sup.store, offline=True)
        self.assertEqual(clear.call_args.args[1], self.sup.store.read("/run/target"))
        self.assertTrue(clear.call_args.args[1])

    def test_the_spec_of_a_session_holds_the_record(self):
        self.start({"x.txt": "a\n"})
        brief = self.sup.run_dir / "brief.md"
        brief.write_text("b\n")
        path = self.sup._store_lite_spec("a", "implement", self.tree, "m", 0, brief, brief, self.sup.run_dir / "s", 0)
        self.assertEqual(json.loads(path.read_text())["git_record"], [str(p) for p in wt.task_git(self.tree)])


if __name__ == "__main__":
    unittest.main()
