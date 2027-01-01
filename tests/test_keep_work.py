"""A save that could not look at the work stops each deletion (review 2 of the git record, 2026-12-31)."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import guards, registry_tests, resume, rigor, supervisor, worktrees as wt
from tests.test_host_env import write
from tests.test_host_faults import BACKEND, NoFence
from tests.test_work_is_kept import WORK, Trees

PIN = f"{BACKEND}/src/projects/storage/project-store-paths.ts"
FULL = wt.GitError("disk full")


class Look(Trees):
    def pinned(self):
        top, repo, host, tree = self.make()
        wt.pin_git_metadata(tree, repo)
        (tree / ".git").unlink()
        return top, repo, host, tree

    def test_a_pinned_worktree_without_its_entry_is_saved_first(self):
        for name in ("discard", "revert", "remove"):
            with self.subTest(name):
                top, repo, _host, tree = self.pinned()
                if name == "discard":
                    wt.discard_changes(tree)
                elif name == "revert":
                    supervisor.Supervisor._revert_uncommitted_paths(tree, ["a.txt", "new.txt"])
                    self.assertFalse((tree / "new.txt").exists())
                else:
                    self.assertTrue(wt.remove_worktree(repo, tree))
                shutil.rmtree(tree)
                self.assertEqual(self.content(top, tree), WORK)

    def test_could_not_look_is_not_nothing_to_save(self):
        for why in ("no entry", "no head"):
            with self.subTest(why):
                _top, repo, _host, tree = self.make()
                if why == "no entry":
                    (tree / ".git").unlink()
                else:
                    wt.know_repository(repo)
                    (wt.task_git(tree)[0] / "HEAD").write_text("ref: refs/heads/none\n")
                for step in (lambda: wt.save_work(tree, "s"), lambda: wt.discard_changes(tree),
                             lambda: supervisor.Supervisor._revert_uncommitted_paths(tree, ["new.txt"])):
                    self.assertRaises(wt.SaveError, step)
                self.assertEqual((tree / "new.txt").read_text(), "new\n")

    def test_nothing_to_save_is_none(self):
        repo = self.repository(self.top, "clean")
        self.assertIsNone(wt.save_work(repo, "s"))
        (self.top / "empty").mkdir()
        self.assertIsNone(wt.save_work(self.top / "empty", "s"))
        self.assertIsNone(wt.save_work(self.top / "none", "s"))

    def test_each_failure_of_a_save_is_a_save_error(self):
        _top, _repo, _host, tree = self.make()
        for error in (FULL, OSError(28, "no space"), subprocess.TimeoutExpired("git", 1)):
            with mock.patch.object(wt, "_index_git", side_effect=error), self.assertRaises(wt.SaveError):
                wt.save_work(tree, "s")

    def test_the_preflight_refuses_an_entry_that_leads_outside_when_no_record_exists(self):
        for entry in ("outside", "other task", "link"):
            with self.subTest(entry):
                _top, repo, _host, tree = self.make("record gone", entry)
                ok, notes = wt.preflight_worktree(tree, repo, task="t")
                self.assertFalse(ok)
                self.assertIn(wt.NOT_REPAIRED, notes[0])
                self.assertEqual((tree / "new.txt").read_text(), "new\n")

    def test_the_preflight_takes_a_repository_of_its_own(self):
        _top, repo, _host, tree = self.make("own repository")
        self.assertEqual(wt.preflight_worktree(tree, repo, task="t"), (True, []))
        self.assertTrue(wt.preflight_worktree(tree, tree)[0])
        linked = wt.create_worktree(repo, "x", "main", self.top / "linked")
        wt._RUNTIME_GIT.clear()
        wt._REPOSITORIES.clear()
        self.assertTrue(wt.preflight_worktree(linked, linked)[0])

    def test_only_a_submodule_keeps_the_folder(self):
        _top, repo, _host, tree = self.make()
        write(tree, {"160000 commit x": "x\n", "two\n160000 commit y": "y\n"})
        self.assertTrue(wt.remove_worktree(repo, tree))
        _top, repo, _host, tree = self.make()
        self.repository(tree, "inner")
        self.assertFalse(wt.remove_worktree(repo, tree))

    def test_the_limit_pushes_out_no_interrupted_merge(self):
        _top, repo, _host, tree = self.make()
        wt.know_repository(repo)
        merge = wt.save_work(tree, wt.INTERRUPTED_MERGE)
        for n in range(wt.SAVED_KEEP + 3):
            (tree / "new.txt").write_text(f"{n}\n")
            wt.save_work(tree, "s")
        refs = wt.saved_refs(tree)
        self.assertIn(merge, refs)
        self.assertLessEqual(len(refs), wt.SAVED_KEEP + 1)

    def test_the_start_sweep_names_a_folder_that_it_could_not_save(self):
        for result in (False, wt.SaveError("disk full")):
            _top, repo, _host, tree = self.make()
            write(tree.parent.parent, {"control.json": "{}\n"})
            with mock.patch.object(wt, "remove_worktree", side_effect=[result, result]), mock.patch.object(resume, "_not_proven_dead", return_value=None), \
                    mock.patch.object(resume, "_unfinished_run", return_value=False), mock.patch.object(resume, "pid_alive", return_value=False), \
                    mock.patch.object(resume, "reclaim_tmux"):
                report = resume.reclaim_start_orphans(repo, runs_root=tree.parent.parent.parent)
            self.assertEqual([r["unsaved"] for r in report.worktrees_kept if r["path"] == str(tree)], ["jbi/t"])

    def test_the_formatter_saves_first_or_leaves_the_file(self):
        for fails in (False, True):
            with self.subTest(fails=fails):
                top, repo, _host, tree = self.make()
                wt.know_repository(repo)
                write(tree, {"n.ts": "const  a = 1\n", "node_modules/.bin/prettier": "#!/bin/sh\n"})
                (tree / "node_modules/.bin/prettier").chmod(0o755)

                def fix(_argv, root, _pkg, rels, **_kw):
                    (root / rels[0]).write_text("const a = 1;\n")
                    return True
                lines = []
                with mock.patch.object(guards, "_run_fixer", side_effect=fix), \
                        mock.patch.object(wt, "_index_git", **({"side_effect": FULL} if fails else {"wraps": wt._index_git})):
                    done = guards.autofix_worktree_edits(tree, ["n.ts"], ["*"], log=lines.append)
                self.assertEqual(done, [] if fails else ["n.ts"])
                if fails:
                    self.assertEqual((tree / "n.ts").read_text(), "const  a = 1\n")
                    self.assertIn("skipped", lines[0])
                else:
                    self.assertEqual(wt.git(repo, "show", f"{wt.saved_refs(tree)[0]}:n.ts"), "const  a = 1")

    def test_undo_reformatting_saves_first_or_leaves_the_file(self):
        def plain(text):
            return "".join(f"{line.strip()}\n" for line in text.splitlines() if line.strip())
        for fails in (False, True):
            with self.subTest(fails=fails):
                top = Path(tempfile.mkdtemp(dir=self.top))
                repo = self.repository(top, "repo")
                old = "".join(f"  a{n}\n" for n in range(60))
                write(repo, {"o.ts": old})
                wt.commit_all(repo, "old")
                tree = wt.create_worktree(repo, "t", "main", top / "w")
                new = plain(old) + "\n\nb\n"
                write(tree, {"o.ts": new})
                merged = SimpleNamespace(stdout=old + "b\n", returncode=0)
                real = subprocess.run
                with mock.patch.object(guards, "_find_autofix_bin", return_value="p"), \
                        mock.patch.object(guards, "_format_text", side_effect=lambda _p, _k, _n, text, *_a: plain(text)), \
                        mock.patch.object(guards.subprocess, "run", side_effect=lambda argv, **kw: merged if "merge-file" in argv else real(argv, **kw)), \
                        mock.patch.object(wt, "_index_git", **({"side_effect": FULL} if fails else {"wraps": wt._index_git})):
                    done = guards.undo_reformatting(tree, "main", ["*"])
                self.assertEqual(done, [] if fails else ["o.ts"])
                if fails:
                    self.assertEqual((tree / "o.ts").read_text(), new)
                else:
                    self.assertEqual(wt.git(repo, "show", f"{wt.saved_refs(tree)[0]}:o.ts") + "\n", new)


class Faults(NoFence):
    """A failed save in a revert: no attempt, no extra session, no pass."""

    def full(self):
        return mock.patch.object(wt, "_index_git", side_effect=FULL)

    def begin(self, **files):
        self.start({"x.txt": "a\n", PIN: "one\n", **files}, reads=[PIN])
        write(self.tree, {PIN: "two\n"})

    def test_the_registry_tests_give_no_pass(self):
        self.start({"x.txt": "a\n", PIN: "one\n", f"{BACKEND}/src/y.ts": "y\n"}, reads=[PIN], owns=[f"{BACKEND}/src/y.ts", "x.txt"])
        for dirty in (False, True):
            with self.subTest(dirty=dirty):
                if dirty:
                    write(self.tree, {"extra.txt": "e\n"})

                def refresh(tid, tree):
                    write(tree, {PIN: "two\n"})
                    return self.sup._commit_census_pins(tid, tree)
                with self.full(), mock.patch.object(self.sup, "_refresh_p02_snapshot", side_effect=refresh), \
                        mock.patch.object(registry_tests, "check", return_value=(True, "")):
                    try:
                        ok, notes = self.sup._run_registry_tests("a", self.tree, "main")
                    except wt.SaveError:        # the drop of a clean tree fails too: `_run_task` takes it
                        self.assertFalse(dirty)
                    else:
                        self.assertFalse(ok)
                        self.assertTrue(supervisor._host_fault_of(notes))
                self.assertEqual((self.tree / PIN).read_text(), "two\n")
                self.assertEqual(self.doc()["reverts_owed"], [PIN])
                self.sup._finish_reverts("a", self.tree)
                self.assertEqual((self.tree / PIN).read_text(), "one\n")
                self.assertFalse(self.doc().get("reverts_owed"))

    def test_a_refresh_keeps_the_finished_stage_and_owes_the_revert(self):
        self.begin()
        for name in ("_refresh_scheduled_sites", "_sync_ci_tier2_expected_indexes"):
            with self.subTest(name):
                self.sup._task_update("a", reverts_owed=None)
                with self.full(), mock.patch.object(self.sup, name, side_effect=lambda *a: self.sup._revert_uncommitted_paths(self.tree, [PIN])):
                    self.assertEqual(self.sup._maybe_refresh_derived_pins("a", self.tree), [])
                self.assertEqual(self.doc()["reverts_owed"], [PIN])

    def test_the_merge_waits_with_no_attempt(self):
        self.begin()
        self.sup._task_update("a", reverts_owed=[PIN])
        with self.full():
            ok, notes = self.sup._run_host_pre_merge_checks("a", self.tree, "main")
        self.assertFalse(ok)
        self.assertEqual(supervisor._infra_fault("merge", notes[0]), "host check did not run")
        self.assertTrue(self.sup._run_host_pre_merge_checks("a", self.tree, "main")[0])
        self.assertEqual((self.tree / PIN).read_text(), "one\n")

    def test_a_task_with_an_owed_revert_starts_no_session(self):
        self.begin()
        done = "implement"
        self.sup._task_update("a", status="ready", resume_after=done, reverts_owed=[PIN], attempts=2)
        seen = []
        self.sup._run_stage = lambda t, stage, *a: seen.append((stage.name, (self.tree / PIN).read_text())) or (False, "stopped", "m")
        with self.full():
            for n in (1, 2, 3, 4):
                self.sup._run_task("a")
                doc = self.doc()
                self.assertEqual((doc["status"], doc["attempts"], doc["infra_faults"], doc["resume_after"]), ("ready", 2, n, done))
                self.assertEqual(doc["infra_history"][-1]["fault"], "work could not be saved")
        self.assertEqual(seen, [])
        self.sup._run_task("a")
        self.assertEqual(seen[0][1], "one\n")
        self.assertNotEqual(seen[0][0], "implement")

    def test_a_revert_that_the_sync_owes_ends_before_the_next_stage(self):
        self.start({"x.txt": "a\n", PIN: "one\n"}, reads=[PIN])

        def sync(*_a):
            self.assertEqual((self.tree / PIN).read_text(), "one\n")     # the merge of the base finds a clean file
            write(self.tree, {PIN: "two\n"})
            self.sup._task_update("a", reverts_owed=[PIN])
            return True, []
        seen = []
        self.sup._sync_with_origin_base = sync
        self.sup._run_stage = lambda t, stage, *a: seen.append((self.tree / PIN).read_text()) or (False, "stopped", "m")
        write(self.tree, {PIN: "owed\n"})
        self.sup._task_update("a", status="ready", resume_after="implement", reverts_owed=[PIN])
        self.sup._run_task("a")
        self.assertEqual(seen[0], "one\n")

    def test_the_run_log_names_a_kept_folder(self):
        self.start({"x.txt": "a\n"})
        report = resume.OrphanReport()
        report.worktrees_kept += [{"path": "/r/kept", "reason": "its files cannot be saved", "unsaved": "jbi/k"}, {"path": "/r/live", "reason": "live"}]
        lines = []
        with mock.patch.object(resume, "reclaim_start_orphans", return_value=report), mock.patch.object(self.sup, "_preflight_models"), \
                mock.patch.object(self.sup, "_refresh_base_from_origin"), mock.patch.object(self.sup, "_restore_handovers", side_effect=InterruptedError), \
                mock.patch.object(self.sup.store, "read", side_effect=lambda p="/", real=self.sup.store.read: False if p == "/config/dry_run" else real(p)), \
                mock.patch.object(self.sup.store, "log", side_effect=lambda _k, text, **_kw: lines.append(text)):
            self.assertRaises(InterruptedError, self.sup.start_execution)
        kept = [line for line in lines if "/r/" in line]
        self.assertEqual(len(kept), 1)
        self.assertIn("/r/kept", kept[0])
        self.assertIn("jbi/k", kept[0])


if __name__ == "__main__":
    unittest.main()
