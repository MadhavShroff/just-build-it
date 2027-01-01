"""JBI deletes no file of a worktree before it saved the work (review of 587ac68, 2026-12-31)."""
from __future__ import annotations

import errno
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import peer_coordination, registry_tests, resume, rigor, supervisor, worktrees as wt
from tests.test_host_env import write
from tests.test_host_faults import NoFence

WORK = {"a.txt": "changed\n", "staged.txt": "staged\n", "new.txt": "new\n"}
KINDS = ("normal", "relative", "numbered", "absolute commondir", "slash commondir", "bare", "known as a repository",
         "linked target", "link in the path", "moved", "record gone", "own repository")
ENTRIES = ("right", "outside", "other task", "link", "dangling link", "garbage", "folder", "read-only folder",
           "read-only child", "deleted")


class Trees(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(wt._RUNTIME_GIT, clear=True))
        self.enterContext(mock.patch.dict(wt._REPOSITORIES, clear=True))
        self.top = Path(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))).resolve()

    def repository(self, top, name):
        write(top / name, {"a.txt": "base\n"})
        wt.init_repo(top / name)
        wt.commit_all(top / name, "base")
        return top / name

    def make(self, kind="normal", entry="right"):
        """(top, repository, host, worktree with work) for one row of the table."""
        top = Path(tempfile.mkdtemp(dir=self.top))
        repo, host, tree = self.repository(top, "repo"), self.repository(top, "host"), top / "run/worktrees/t"
        other = wt.create_worktree(repo, "o", "main", top / "run/worktrees")
        if kind == "own repository":
            tree = self.repository(top / "run/worktrees", "t")
        elif kind == "bare":
            subprocess.run(["git", "clone", "-q", "--bare", str(repo), str(top / "bare")], check=True)
            repo = top / "bare"
        elif kind == "numbered":
            wt.git(repo, "worktree", "add", "-q", "--detach", str(top / "else/t"), "main")
        elif kind == "linked target":
            repo = wt.create_worktree(repo, "target", "main", top / "targets")
        elif kind == "link in the path":
            (top / "real").mkdir()
            tree = top / "links/t"
            tree.parent.symlink_to(top / "real")
        if kind != "own repository":
            wt.git(repo, "worktree", "add", "-q", "-b", "jbi/t", str(tree), "main")
        write(tree, WORK)
        subprocess.run(["git", "-C", str(tree), "add", "staged.txt"], check=True)
        own = Path(subprocess.run(["git", "-C", str(tree), "rev-parse", "--absolute-git-dir"], capture_output=True, text=True).stdout.strip())
        if kind == "relative":
            (tree / ".git").write_text(f"gitdir: {os.path.relpath(own, tree)}\n")
            (own / "gitdir").write_text(f"{os.path.relpath(tree / '.git', own)}\n")
        elif kind == "absolute commondir":
            (own / "commondir").write_text(f"{own.parent.parent}\n")
        elif kind == "slash commondir":
            (own / "commondir").write_text("../../\n")
        elif kind == "moved":
            tree = tree.rename(tree.with_name("t-moved"))
        elif kind == "record gone":
            shutil.rmtree(own)
        wt._RUNTIME_GIT.clear()
        wt._REPOSITORIES.clear()
        if kind == "known as a repository":
            wt.know_repository(tree)
        self.enter(tree / ".git", entry, host, other)
        return top, repo, host, tree

    def enter(self, git, entry, host, other):
        if entry == "right":
            return
        shutil.rmtree(git) if git.is_dir() else git.unlink()
        if entry in ("outside", "other task", "garbage"):
            git.write_text({"outside": f"gitdir: {host / '.git'}\n", "garbage": "x\n"}.get(entry) or (other / ".git").read_text())
        elif entry in ("link", "dangling link"):
            git.symlink_to(host / ".git" if entry == "link" else host / "none")
        elif "folder" in entry or "child" in entry:
            write(git, {"HEAD": "ref: refs/heads/main\n", "sub/x": "x\n"})
            (git / "sub" if "child" in entry else git).chmod(0o755 if entry == "folder" else 0o555)

    def content(self, top, tree):
        """Each file of the work: from the worktree, or from a saved ref of a repository of this row."""
        if all((tree / n).is_file() and (tree / n).read_text() == text for n, text in WORK.items()):
            return WORK
        for repo in (top / "repo", top / "bare", tree):
            if repo.exists():
                for ref in wt.git(repo, "for-each-ref", "--format=%(refname)", wt.SAVED_REFS, check=False).split():
                    if all(wt.git(repo, "show", f"{ref}:{n}", check=False) + "\n" == text for n, text in WORK.items()):
                        return WORK
        return None


class Kept(Trees):
    def test_the_table(self):
        for kind in KINDS:
            for entry in ENTRIES:
                for step in ("preflight", "remove"):
                    with self.subTest(kind=kind, entry=entry, step=step):
                        top, repo, host, tree = self.make(kind, entry)
                        refs = wt.git(host, "for-each-ref")
                        if step == "preflight":
                            for _time in range(2):
                                wt.preflight_worktree(tree, repo, task="t")
                                self.assertTrue(all((tree / n).read_text() == text for n, text in WORK.items()))
                        else:
                            gone = wt.remove_worktree(repo, tree)
                            self.assertTrue(gone or tree.exists())
                        self.assertEqual(self.content(top, tree), WORK)
                        self.assertEqual(wt.git(host, "for-each-ref"), refs)

    def test_a_registered_worktree_is_removed_and_saved(self):
        for kind in KINDS[:9]:
            if kind != "relative":                  # this git refuses to remove it
                with self.subTest(kind):
                    top, repo, _host, tree = self.make(kind)
                    self.assertTrue(wt.remove_worktree(repo, tree))
                    self.assertFalse(tree.exists())
                    self.assertEqual(self.content(top, tree), WORK)

    def test_the_repair_moves_the_entry_aside(self):
        _top, repo, _host, tree = self.make(entry="read-only folder")
        lines = []
        ok, notes = wt.preflight_worktree(tree, repo, task="t", log=lines.append)
        self.assertTrue(ok, notes)
        self.assertTrue((tree / ".git").is_file())
        aside = list((tree.parent.parent / "set-aside").iterdir())
        self.assertEqual((aside[0] / "sub/x").read_text(), "x\n")
        self.assertIn(str(aside[0]), lines[0])

    def test_an_empty_or_missing_folder_is_made_again(self):
        for empty in (True, False):
            _top, repo, _host, tree = self.make()
            shutil.rmtree(tree)
            if empty:
                tree.mkdir()
            ok, notes = wt.preflight_worktree(tree, repo, task="t")
            self.assertTrue(ok, notes)
            self.assertEqual((tree / "a.txt").read_text(), "base\n")

    def test_an_empty_folder_gets_its_recorded_commit(self):
        _top, repo, _host, tree = self.make()
        shutil.rmtree(tree)
        tree.mkdir()
        wt.git(repo, "branch", "jbi-parked/t-1", "main")        # the restore then refuses a folder that exists
        ok, notes = wt.preflight_worktree(tree, repo, task="t", expected_head=wt.head(repo, "jbi/t"))
        self.assertTrue(ok, notes)
        self.assertEqual((tree / "a.txt").read_text(), "base\n")

    def test_a_worktree_that_was_a_target_is_repaired_too(self):
        _top, repo, _host, tree = self.make("known as a repository", "outside")
        ok, notes = wt.preflight_worktree(tree, repo, task="t")
        self.assertTrue(ok, notes)
        self.assertIn(str(repo / ".git/worktrees"), (tree / ".git").read_text())

    def test_no_entry_moves_when_there_is_no_record(self):
        _top, repo, _host, tree = self.make("record gone", "garbage")
        ok, notes = wt.preflight_worktree(tree, repo, task="t")
        self.assertFalse(ok)
        self.assertIn("JBI keeps them", notes[0])
        self.assertEqual((tree / ".git").read_text(), "x\n")

    def test_a_dangling_entry_does_not_stop_the_save(self):
        top, repo, _host, tree = self.make(entry="dangling link")
        wt.know_repository(repo)
        ref = wt.save_work(tree, "s")
        self.assertEqual(wt.git(repo, "show", f"{ref}:new.txt"), "new")

    def test_a_folder_that_cannot_be_saved_stays_with_one_line(self):
        for why in ("no record", "inner repository", "save fails"):
            with self.subTest(why):
                _top, repo, _host, tree = self.make("record gone" if why == "no record" else "normal")
                if why == "inner repository":
                    self.repository(tree, "inner")
                with mock.patch("sys.stderr") as err:
                    if why == "save fails":
                        with mock.patch.object(wt, "_index_git", side_effect=wt.GitError("disk full")), self.assertRaises(wt.GitError):
                            wt.remove_worktree(repo, tree)
                    else:
                        self.assertFalse(wt.remove_worktree(repo, tree))
                        self.assertIn("kept", str(err.write.call_args_list[0]))
                self.assertEqual((tree / "new.txt").read_text(), "new\n")

    def test_the_start_sweep_deletes_no_folder_that_was_not_saved(self):
        for saved in (True, False):
            _top, repo, _host, tree = self.make()
            write(tree.parent.parent, {"control.json": "{}\n"})
            with mock.patch.object(wt, "remove_worktree", return_value=saved), mock.patch.object(resume, "_not_proven_dead", return_value=None), \
                    mock.patch.object(resume, "_unfinished_run", return_value=False), mock.patch.object(resume, "pid_alive", return_value=False), \
                    mock.patch.object(resume, "reclaim_tmux"):
                resume.reclaim_start_orphans(repo, runs_root=tree.parent.parent.parent)
            self.assertEqual(tree.exists(), not saved)

    def test_test_outputs_are_saved_before_they_go(self):
        top, _repo, _host, tree = self.make()
        write(tree, {"x/.out/r.txt": "r\n"})
        wt.know_repository(top / "repo")
        self.assertEqual(wt._clean_untracked_test_outputs(tree), ["x/.out"])
        self.assertEqual(wt.git(tree, "show", f"{wt.saved_refs(tree)[0]}:x/.out/r.txt"), "r")

    def test_a_revert_saves_the_files_first(self):
        top, _repo, _host, tree = self.make()
        wt.know_repository(top / "repo")
        supervisor.Supervisor._revert_uncommitted_paths(tree, ["a.txt", "new.txt"])
        self.assertFalse((tree / "new.txt").exists())
        self.assertEqual(self.content(top, tree), WORK)


class Trusted(Trees):
    def test_a_linked_part_of_a_git_folder_is_refused(self):
        for name in ("config", "config.worktree", "packed-refs", "refs", "refs/heads/x", "HEAD"):
            with self.subTest(name):
                top = Path(tempfile.mkdtemp(dir=self.top))
                tree, outside = self.repository(top, "plain"), top / "outside"
                self.assertIsNotNone(wt.registered_git(tree))
                part = tree / ".git" / name
                if part.is_dir():
                    part.rename(outside)
                else:
                    outside.write_text(part.read_text() if part.exists() else "")
                    part.unlink(missing_ok=True)
                part.symlink_to(outside)
                self.assertIsNone(wt.registered_git(tree))

    def test_a_save_runs_no_filter_and_no_include_of_an_agent(self):
        for where in ("main repository", "plain", "plain include"):
            with self.subTest(where):
                top, repo, _host, tree = self.make()
                ran, target = top / "ran", repo
                if where != "main repository":
                    target = tree = self.repository(top, "plain")
                else:
                    wt.know_repository(repo)
                text = f'[filter "x"]\n\tclean = "touch {ran}; cat"\n'
                if where == "plain include":
                    write(top, {"inc": text})
                    text = f"[include]\n\tpath = {top / 'inc'}\n"
                with open(target / ".git/config", "a") as config:
                    config.write(text)
                write(tree, {".gitattributes": "* filter=x\n", "new.txt": "new\n"})
                if where == "main repository":
                    self.assertTrue(wt.save_work(tree, "s"))
                else:
                    with self.assertRaises(wt.GitError), tempfile.TemporaryDirectory() as tmp:
                        wt._index_git(tree, Path(tmp) / "i", "add", "-A")
                self.assertFalse(ran.exists())

    def test_the_link_step_names_the_repository(self):
        _top, repo, _host, tree = self.make(entry="outside")
        wt.prepare_worktree(tree, repo=repo)
        self.assertIsNotNone(wt.task_git(tree))

    def test_the_fallbacks_use_the_record_without_a_pin(self):
        source = Path(wt.__file__).with_name("supervisor.py").read_text()
        self.assertNotIn("_RUNTIME_GIT", source)
        top, repo, host, tree = self.make(entry="outside")
        wt.know_repository(repo)
        for name in ("start_merge_no_commit", "finalize_merge_commit"):
            with mock.patch.object(wt, "trusted_git", wraps=wt.trusted_git) as git:
                wt.start_merge_no_commit(tree, "main") if "start" in name else wt.finalize_merge_commit(tree, "m")
            self.assertTrue(any(name[:5] == "start" and "merge" in c.args or "commit" in c.args for c in git.call_args_list))
        self.assertEqual(wt.git(host, "log", "--format=%s"), "base")

    def test_the_environment_of_the_unit_names_no_repository(self):
        repo, trap = self.repository(self.top, "r"), self.repository(self.top, "trap")
        with mock.patch.dict(os.environ, {"GIT_DIR": str(trap / ".git"), "GIT_COMMON_DIR": str(trap / ".git"),
                                          "GIT_WORK_TREE": str(trap), "GIT_INDEX_FILE": str(trap / "i")}):
            self.assertEqual(peer_coordination.repo_identity(repo), str(repo / ".git"))


class Faults(NoFence):
    def test_a_new_supervisor_knows_its_repository(self):
        self.start({"x.txt": "a\n"})
        with mock.patch.dict(wt._REPOSITORIES, clear=True), mock.patch.dict(wt._RUNTIME_GIT, clear=True):
            self.assertTrue(self.sup.repo)
            self.assertIsNotNone(wt.task_git(self.tree))

    def test_the_start_of_a_supervisor_names_the_repository_first(self):
        with mock.patch.object(wt, "know_repository", side_effect=InterruptedError), self.assertRaises(InterruptedError):
            supervisor.Supervisor(None, None, "/none", repo="/none/repo")

    def test_a_worktree_that_cannot_be_repaired_costs_no_attempt(self):
        self.start({"x.txt": "a\n"})
        write(self.tree, {"new.txt": "n\n"})
        own = wt.task_git(self.tree)[0]
        shutil.rmtree(own)
        (self.tree / ".git").write_text("gitdir: /none\n")
        self.sup._agent_stage = mock.Mock(side_effect=AssertionError("no session"))
        ok, detail, _model = self.sup._run_stage(self.doc(), rigor.Stage("implement", "implement", "Implement"), "vibe", self.tree, [])
        self.assertFalse(ok)
        self.assertIn(wt.NOT_REPAIRED, detail)
        self.assertEqual(self.sup._stage_fault("a", "implement", detail, None), "worktree not repaired")
        self.assertIsNone(self.sup._stage_fault("a", "implement", detail, None))
        self.assertEqual((self.tree / "new.txt").read_text(), "n\n")

    def test_near_tests_on_a_full_host_are_no_pass(self):
        self.start({"x.txt": "a\n"})
        write(self.tree, {"y.txt": "y\n"})
        wt.commit_all(self.tree, "work")
        for code, passed in ((errno.EMFILE, False), (errno.ENFILE, False), (errno.ENOENT, True)):
            with mock.patch.object(registry_tests, "load_near", return_value=["one"], create=True), \
                    mock.patch.object(registry_tests, "near", side_effect=OSError(code, "x")):
                ok, notes = self.sup._run_near_tests("a", self.tree, "main")
            self.assertEqual((ok, bool(supervisor._host_fault_of(notes))), (passed, not passed))


if __name__ == "__main__":
    unittest.main()
