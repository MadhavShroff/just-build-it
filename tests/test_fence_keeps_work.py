"""The fence and `gc` save a file before they remove it (split of keep-work, 2026-12-31)."""
from __future__ import annotations

import contextlib
import io
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness as H
from claude_mux_lite.sandbox import is_credential
from jbi import gc, worktrees as wt
from tests.test_claude_mux_lite import NeonFenceRegressions
from tests.test_host_env import write
from tests.test_work_is_kept import Trees


class Fence(Trees):
    def setUp(self):
        super().setUp()
        self.repo = self.repository(self.top, "repo")
        write(self.repo, {"b.txt": "base\n", ".gitignore": "ign/\n*.log\n.env*\n"})
        wt.commit_all(self.repo, "more")
        self.tree = wt.create_worktree(self.repo, "t", "main", self.top / "w")
        write(self.tree, {"ign/known.log": "old\n", "ign/big.log": "old\n"})
        self.guard = H.BashGuard(self.tree, ("src",))

    def refs(self):
        return wt.git(self.repo, "for-each-ref", "--format=%(refname)", f"{wt.SAVED_REFS}/t/fence/").splitlines()

    def saved(self, name):
        for ref in self.refs():
            with contextlib.suppress(wt.GitError):
                return wt.git(self.repo, "show", f"{ref}:{name}")
        return None

    def test_each_kind_of_removed_file_has_a_copy(self):
        write(self.tree, {"a.txt": "edit\n", "new.txt": "new\n", "x.log": "log\n", "ign/known.log": "changed\n", "src/mine.ts": "mine\n",
                          "ign/y.log": "leaf\n", "*.txt": "star\n", "-n.txt": "dash\n", "nl\n.txt": "line\n"})
        (self.tree / "link.txt").symlink_to("a.txt")
        subprocess.run(["git", "-C", str(self.tree), "mv", "b.txt", "moved.txt"], check=True)
        write(self.tree, {"moved.txt": "moved edit\n"})
        reverted, errors = self.guard.reconcile()
        self.assertEqual(errors, [])
        for name, text in {"a.txt": "edit", "new.txt": "new", "x.log": "log", "ign/known.log": "changed", "ign/y.log": "leaf",
                           "*.txt": "star", "-n.txt": "dash", "nl\n.txt": "line", "moved.txt": "moved edit", "link.txt": "a.txt"}.items():
            self.assertIn(name, reverted)
            self.assertEqual(self.saved(name), text, name)
        self.assertEqual((self.tree / "a.txt").read_text(), "base\n")
        self.assertEqual((self.tree / "ign/known.log").read_text(), "old\n")
        self.assertFalse((self.tree / "new.txt").exists())
        self.assertIsNone(self.saved("src/mine.ts"), "only the files that go")
        self.assertEqual(len(self.refs()), 1)
        self.assertEqual(wt.saved_refs(self.tree), [], "the limit of save_work does not count these")

    def test_nothing_to_remove_starts_no_save(self):
        write(self.tree, {"src/mine.ts": "mine\n"})
        with mock.patch.object(wt, "save_files", side_effect=AssertionError):
            self.assertEqual(self.guard.reconcile(), ([], []))
            write(self.tree, {".jest-cache/x.log": "c\n", "p/node_modules/y.log": "m\n"})
            (self.tree / "a.txt").unlink()
            (self.tree / "ign/empty/deep").mkdir(parents=True)
            self.assertEqual(self.guard.reconcile()[1], [])
        self.assertEqual((self.tree / "a.txt").read_text(), "base\n")

    def test_a_name_is_no_pattern_and_the_bytes_stay(self):
        with open(self.repo / ".git/config", "a") as config:
            config.write("[core]\n\tautocrlf = input\n")
        write(self.tree, {"b?txt": "q\n", ":(top)x": "t\n", ":!z": "z\n", "src/mine.ts": "mine\n", ".env": "TOKEN\n"})
        (self.tree / "crlf.txt").write_bytes(b"x\r\ny\r\n")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.guard.reconcile()[1], [])
        (ref,) = self.refs()
        self.assertEqual(sorted(wt.git(self.repo, "ls-tree", "-r", "--name-only", ref).splitlines()), [":!z", ":(top)x", "b?txt", "crlf.txt"])
        self.assertEqual(wt.git(self.repo, "cat-file", "-s", f"{ref}:crlf.txt"), "6")

    def test_an_empty_ignored_folder_needs_no_copy(self):
        write(self.tree, {".git-info": "x\n"})
        self.guard = H.BashGuard(self.tree, ("src", ".gitignore"))
        write(self.tree, {".gitignore": "ign/\nvoid/\n"})
        (self.tree / "void/deep").mkdir(parents=True)
        self.assertEqual(self.guard.reconcile()[1], [])
        self.assertFalse((self.tree / "void").exists())

    def test_a_failed_save_keeps_the_files_and_the_next_command_tries_again(self):
        write(self.tree, {"a.txt": "edit\n", "new.txt": "new\n"})
        with mock.patch.object(wt, "_index_git", side_effect=wt.GitError("disk full")):
            reverted, errors = self.guard.reconcile()
        self.assertEqual(reverted, [])
        self.assertTrue(all("disk full" in e for e in errors if "stays" in e))
        self.assertEqual({e.split()[0] for e in errors}, {"a.txt", "new.txt"})
        self.assertEqual((self.tree / "a.txt").read_text() + (self.tree / "new.txt").read_text(), "edit\nnew\n")
        self.assertEqual(self.guard.reconcile()[1], [])
        self.assertEqual(self.saved("new.txt"), "new")

    def test_an_inner_repository_stays(self):
        self.repository(self.tree, "inner")
        reverted, errors = self.guard.reconcile()
        self.assertEqual(reverted, [])
        self.assertIn("cannot be saved", errors[0])
        self.assertTrue((self.tree / "inner/a.txt").exists())
        with self.assertRaises(wt.SaveError):       # as a submodule names it
            wt.save_files(self.tree, ["inner"], "refs/jbi-saved/x", "s")

    def test_a_credential_file_gets_no_copy_and_one_line(self):
        names = [".env.local", "k/Server.PEM", "id.key", ".aws/config", "sub/.config/gh/hosts.yml"]
        write(self.tree, {**{n: "TOKEN\n" for n in names}, "new.txt": "new\n"})
        with contextlib.redirect_stderr(io.StringIO()) as err:
            reverted, errors = self.guard.reconcile()
        self.assertEqual(errors, [])
        for name in names:
            self.assertFalse((self.tree / name).exists())
            self.assertIn(f"{name} (a credential file: no copy)", reverted)
            self.assertEqual(err.getvalue().count(f"credential file {name}\n"), 1)
            self.assertIsNone(self.saved(name))
        self.assertEqual(self.saved("new.txt"), "new")
        self.assertNotIn("TOKEN", err.getvalue())

    def test_what_is_a_credential(self):
        for name in (".env", "a/.env.prod", ".envrc", "x.pem", "x.key", ".ssh/id", "a/.secrets/z", "certs.pem/x"):
            self.assertTrue(is_credential(name), name)
        for name in ("env.ts", "keyboard.ts", "a.key.ts", "ssh/id", "my.ssh/x", "src/environment.ts"):
            self.assertFalse(is_credential(name), name)

    def test_the_session_limit_in_number(self):
        with mock.patch.object(H, "FENCE_SAVES", 3):
            for n in range(5):
                write(self.tree, {"new.txt": f"{n}\n"})
                self.assertEqual(self.guard.reconcile()[1], [])
                if 0 < n < 4:
                    write(self.tree, {"new.txt": "1\n"})        # used again: it is the newest now
                    self.guard.reconcile()
        self.assertEqual(sorted(wt.git(self.repo, "show", f"{r}:new.txt") for r in self.refs()), ["1", "3", "4"])

    def test_the_session_limit_in_size(self):
        with mock.patch.object(H, "FENCE_SAVE_BYTES", 100):
            for n in range(3):
                write(self.tree, {"new.txt": str(n) * 60})
                self.assertEqual(self.guard.reconcile()[1], [])
            self.assertEqual(len(self.refs()), 1)
            self.assertEqual(self.saved("new.txt"), "2" * 60)
            write(self.tree, {"new.txt": "x" * 101})
            self.assertIn("over the limit", self.guard.reconcile()[1][0])
            self.assertTrue((self.tree / "new.txt").exists())


class Commit(NeonFenceRegressions):
    def test_the_write_rule_stops_the_commit_of_a_file_that_stays(self):
        head = lambda: subprocess.run(["git", "-C", str(self.repo), "rev-parse", "jbi/t1"], capture_output=True, text=True).stdout
        before = head()
        with mock.patch.object(wt, "_index_git", side_effect=wt.GitError("disk full")):
            done = self.shell_owned("printf bad > rogue.txt && git add -A && git commit -qm bad")
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual((self.work / "rogue.txt").read_text(), "bad")
        self.assertEqual(head(), before)


class Sweep(Trees):
    def run_dir(self, state="merged", leased=False):
        self.repo = self.repository(self.top, tempfile.mkdtemp(dir=self.top))
        run = self.top / f"runs-{self.repo.name}" / "r"
        run.mkdir(parents=True)
        db = sqlite3.connect(run / "fleet.db")
        db.executescript("CREATE TABLE tasks(id, state); CREATE TABLE leases(task_id, released_at);")
        db.execute("INSERT INTO tasks VALUES ('t-1', ?)", (state,))
        if leased:
            db.execute("INSERT INTO leases VALUES ('t-1', NULL)")
        db.commit()
        db.close()
        return run

    def entry(self, run, files):
        entry = run / "set-aside/t-1-123"
        entry.mkdir(parents=True)
        write(entry, files)
        return entry

    def gc(self, run, **kw):
        return gc.run_gc(repo=self.repo, runs_dir=run.parent, docker_path="", **kw)

    def show(self, name):
        (ref,) = wt.git(self.repo, "for-each-ref", "--format=%(refname)", f"{wt.SAVED_REFS}/set-aside/").splitlines()
        return wt.git(self.repo, "show", f"{ref}:t-1-123{name}")

    def test_a_folder_is_saved_then_removed_and_the_ref_stays(self):
        run = self.run_dir()
        entry = self.entry(run, {"HEAD": "ref: x\n", "objects/ab/cd": "blob\n", ".gitignore": "*\n"})
        (entry / "objects/ab").chmod(0o555)
        self.assertEqual(self.gc(run, dry_run=True)["set_aside_removed"], [str(entry)])
        self.assertTrue(entry.exists())
        for _again in range(2):
            self.assertEqual(self.gc(run)["errors"], [])
        self.assertFalse(entry.exists())
        self.assertEqual(self.show("/objects/ab/cd"), "blob")

    def test_a_file_a_link_and_an_empty_folder(self):
        for kind in ("file", "link", "folder link", "empty"):
            with self.subTest(kind):
                run = self.run_dir()
                (run / "set-aside").mkdir()
                entry = run / "set-aside/t-1-123"
                entry.write_text("gitdir: /x\n") if kind == "file" else entry.mkdir() if kind == "empty" else entry.symlink_to(
                    "/none" if kind == "link" else self.repo)
                self.assertEqual(self.gc(run)["set_aside_removed"], [str(entry)])
                if kind != "empty":
                    self.assertEqual(self.show(""), {"file": "gitdir: /x", "link": "/none"}.get(kind, str(self.repo)))
                self.assertTrue((self.repo / "a.txt").exists())

    def test_an_entry_that_cannot_be_saved_stays_with_an_error(self):
        for why in ("save fails", "credential", "unreadable", "inner"):
            with self.subTest(why):
                run = self.run_dir()
                entry = self.entry(run, {"HEAD": "x\n", **({"server.key": "K\n"} if why == "credential" else {})})
                if why == "unreadable":
                    write(entry, {"no/x": "x\n"})
                    (entry / "no").chmod(0)
                elif why == "inner":
                    self.repository(entry, "inner")
                with mock.patch.object(wt, "_index_git", side_effect=wt.GitError("disk full")) if why == "save fails" else contextlib.nullcontext():
                    summary = self.gc(run)
                if why == "unreadable":
                    (entry / "no").chmod(0o755)
                self.assertTrue((entry / "HEAD").exists())
                self.assertIn(str(entry), summary["errors"][0])
                self.assertEqual(summary["set_aside_removed"], [])

    def test_only_a_merged_task_without_a_lease(self):
        for state, leased in (("running", False), ("merged", True)):
            run = self.run_dir(state, leased)
            entry = self.entry(run, {"HEAD": "x\n"})
            self.assertEqual(self.gc(run)["set_aside_removed"], [])
            self.assertTrue(entry.exists())


if __name__ == "__main__":
    unittest.main()
