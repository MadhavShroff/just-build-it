"""No commit holds a file that waits for its revert, and no copy holds a credential file (review 2 of keep-work, 2027-01-01)."""
from __future__ import annotations

import contextlib
import io
import unittest
from unittest import mock

from claude_mux_lite.sandbox import is_credential
from jbi import guards, supervisor, worktrees as wt
from tests.test_host_env import write
from tests.test_host_faults import BACKEND
from tests.test_save_probe import Probe

FAKE = "INVENTED_VALUE\n"
NAMES = (".env", "conf/server.key", "deep/new/ca.pem", ".ssh/id_x", "odd [1]!.key", "ünï.pem", "a b/.env.local")
SCOPE = f"{BACKEND}/src/projects/storage/project-store-paths.ts"


class Safe(Probe):
    def begin(self, **kw):
        super().begin(**kw)
        wt._named.cache_clear()
        self.sup._task_lease("a", self.tree)
        self.err = io.StringIO()
        catch = contextlib.redirect_stderr(self.err)
        catch.__enter__()
        self.addCleanup(catch.__exit__, None, None, None)

    def held(self, ref):
        return set(wt.git(self.repo, "ls-tree", "-r", "-z", "--name-only", ref).split("\0"))

    def all_refs(self):
        return wt.git(self.repo, "for-each-ref", "--format=%(refname)").split()

    def assert_nowhere(self, names=NAMES):
        for ref in [*self.all_refs(), wt.head(self.tree, "HEAD")]:
            self.assertEqual(self.held(ref) & set(names), set(), ref)
        self.assertEqual([(self.tree / n).read_text() for n in names], [FAKE] * len(names))
        self.assertNotIn("INVENTED", self.err.getvalue())
        for name in names:
            self.assertEqual(self.err.getvalue().count(f"credential file {name} in"), 1, name)

    # F1
    def test_each_function_that_commits_leaves_an_owed_file(self):
        self.begin()
        base = self.sup.run_dir / "worktrees"
        self.assertIn(base.resolve(), wt.OWED)

        def park():
            self.sup._park_awaiting_review("a", self.tree, "acceptance", "review", "no model")
        for name, step in {
            "commit_all": lambda: wt.commit_all(self.tree, "m"),
            "commit_owned": lambda: wt.commit_owned(self.tree, "m", ["x.txt", "y.txt"]),
            "host paths": lambda: self.sup._host_commit_paths(self.tree, wt.task_git(self.tree), ["x.txt"], "m"),
            "park": park,
        }.items():
            for owed in (["x.txt"], ["."]):
                for staged in (False, True):
                    with self.subTest(name, owed=owed, staged=staged):
                        write(self.tree, {"x.txt": "owed\n", "y.txt": f"{name}{owed}{staged}\n"})
                        if name == "park":      # only owned files: the park commits
                            wt.git(self.tree, "checkout", "HEAD", "--", "y.txt")
                        if staged:
                            wt.git(self.tree, "add", "x.txt")
                        self.sup._task_update("a", status="running", reverts_owed=owed)
                        step()
                        self.assertEqual(wt.git(self.tree, "show", "HEAD:x.txt"), "one")
                        self.assertEqual((self.tree / "x.txt").read_text(), "owed\n")
                        if name in ("commit_all", "commit_owned") and owed == ["x.txt"]:
                            self.assertEqual(wt.git(self.tree, "show", "HEAD:y.txt"), (self.tree / "y.txt").read_text().strip())
                        if owed == ["."] and name != "park":
                            self.assertNotEqual(wt.git(self.tree, "show", "HEAD:y.txt", check=False), (self.tree / "y.txt").read_text().strip())

    def test_nothing_but_an_owed_file_gives_no_commit(self):
        self.begin()
        write(self.tree, {"x.txt": "owed\n"})
        self.sup._task_update("a", reverts_owed=["x.txt"])
        self.assertIsNone(wt.commit_all(self.tree, "m"))
        self.assertIsNone(wt.commit_owned(self.tree, "m", ["x.txt"]))

    def test_an_owned_name_that_looks_like_a_pattern_brings_no_owed_file(self):
        self.begin()
        write(self.tree, {"x?.txt": "mine\n", "x1.txt": "one\n"})
        wt.git(self.tree, "add", "x1.txt")
        wt.git(self.tree, "commit", "-qm", "x1")
        write(self.tree, {"x1.txt": "owed\n"})
        self.sup._task_update("a", reverts_owed=["x1.txt"])
        self.assertTrue(wt.commit_owned(self.tree, "m", ["x*.txt"]))
        self.assertEqual([wt.git(self.tree, "show", f"HEAD:{f}") for f in ("x?.txt", "x1.txt")], ["mine", "one"])

    def merge_open(self):
        write(self.repo, {"base.txt": "b\n", "keep.pem": FAKE})
        wt.commit_all(self.repo, "base")
        wt.git(self.repo, "add", "-f", "keep.pem")
        wt.git(self.repo, "commit", "-qm", "a tracked invented certificate")
        wt.git(self.tree, "merge", "-q", "--no-commit", "--no-ff", "main")

    def test_an_open_merge_waits_for_the_revert(self):
        self.begin()
        self.merge_open()
        self.sup._task_update("a", reverts_owed=["base.txt"])
        for step in (lambda: wt.finalize_merge_commit(self.tree, "m"), lambda: wt.finalize_merge_commit(self.tree, "m", paths=["base.txt"]),
                     lambda: wt.commit_all(self.tree, "m")):
            self.assertRaises(wt.SaveError, step)
        self.assertTrue(wt.merge_in_progress(self.tree))
        self.assertIsNone(wt.commit_owned(self.tree, "m", ["base.txt"]))

    def test_a_merge_commit_takes_the_certificate_of_the_base_and_no_new_one(self):
        self.begin()
        self.merge_open()
        write(self.tree, {".env": FAKE, "more.txt": "m\n"})
        wt.git(self.tree, "add", "-f", ".env")
        wt.finalize_merge_commit(self.tree, "m")
        self.assertLessEqual({"base.txt", "keep.pem", "more.txt"}, self.held(wt.head(self.tree, "HEAD")))
        self.assert_nowhere([".env"])

    def test_the_conflict_commit_asks_too(self):
        self.begin()
        for tree, text in ((self.repo, "base\n"), (self.tree, "mine\n")):
            write(tree, {"both.txt": text})
            wt.commit_all(tree, "both")
        self.sup._sync_with_origin_base = supervisor.Supervisor._sync_with_origin_base.__get__(self.sup)
        self.sup._frontier_resolver_available = lambda: False
        self.sup._widen_unleased_or_collect_conflicts = lambda *a, **k: ([], [])
        wt.git(self.repo, "remote", "add", "origin", str(self.repo))
        before = wt.head(self.tree, "HEAD")
        write(self.tree, {"x.txt": "owed\n"})
        self.sup._task_update("a", reverts_owed=["x.txt"])
        with self.assertRaises(wt.SaveError):
            self.sup._sync_with_origin_base("a", self.tree, "main")
        self.assertEqual(wt.head(self.tree, "HEAD"), before)
        self.sup._finish_reverts("a", self.tree)            # the next try
        self.assertEqual((self.tree / "x.txt").read_text(), "one\n")
        self.sup._sync_with_origin_base("a", self.tree, "main")
        self.assertFalse(wt.merge_in_progress(self.tree))
        self.assertEqual(wt.git(self.tree, "show", "HEAD:x.txt"), "one")
        self.assertIn("<<<<<<<", wt.git(self.tree, "show", "HEAD:both.txt"))
        self.assertTrue(wt.is_ancestor(self.tree, wt.head(self.repo, "main"), wt.head(self.tree, "HEAD")))

    def test_a_census_pin_that_is_owed_is_not_committed(self):
        self.begin()
        write(self.tree, {SCOPE: "new\n"})
        self.sup._task_update("a", reverts_owed=[SCOPE], owns=["x.txt", SCOPE])
        with self.assertRaises(wt.SaveError):
            self.sup._commit_census_pins("a", self.tree)
        self.assertNotIn(SCOPE, self.held(wt.head(self.tree, "HEAD")))

    # F2
    def test_no_save_or_commit_holds_a_credential_file(self):
        self.begin()
        for staged in (False, True):
            for name, step in {
                "save": lambda: wt.save_work(self.tree, "s"),
                "format": lambda: guards._kept(self.tree, lambda _line: None),
                "commit": lambda: wt.commit_all(self.tree, "m"),
                "commit owned": lambda: wt.commit_owned(self.tree, "m", ["**"]),
                "discard": lambda: wt.discard_changes(self.tree),
                "revert": lambda: self.sup._revert_uncommitted_paths(self.tree, [*NAMES, work]),
                "interrupted": lambda: wt.abort_merge(self.tree, interrupted=True),
            }.items():
                with self.subTest(name, staged=staged):
                    work = f"{name}{staged}.txt"
                    if name == "interrupted":
                        write(self.repo, {"base.txt": f"{staged}\n"})
                        wt.commit_all(self.repo, "base moves")
                        wt.git(self.tree, "merge", "-q", "--no-commit", "--no-ff", "main")
                    write(self.tree, {**dict.fromkeys(NAMES, FAKE), work: "w\n"})
                    if staged:
                        wt.git(self.tree, "add", "--", *NAMES)
                    step()
                    self.assert_nowhere()
                    if name in ("discard", "revert", "interrupted"):
                        self.assertFalse((self.tree / work).exists())
                    if name != "commit" and "commit" not in name:
                        self.assertTrue(any(work in self.held(ref) for ref in wt.saved_refs(self.tree)))
                    if name in ("discard", "interrupted"):
                        self.assertEqual(wt.dirty_paths(self.tree), [])

    def test_a_tracked_credential_file_is_work_as_before(self):
        self.begin()
        write(self.tree, {"t.pem": FAKE, "a/.env.example": "NAME=\n"})
        wt.git(self.tree, "add", "-f", "t.pem")
        wt.git(self.tree, "commit", "-qm", "invented")
        write(self.tree, {"t.pem": "SECOND\n"})
        self.assertIn("t.pem", wt.dirty_paths(self.tree))
        ref = wt.save_work(self.tree, "s")
        self.assertEqual(wt.git(self.tree, "show", f"{ref}:t.pem"), "SECOND")
        self.assertIn("a/.env.example", self.held(ref))
        wt.commit_all(self.tree, "m")
        self.assertEqual(wt.git(self.tree, "show", "HEAD:t.pem"), "SECOND")
        self.assertEqual(self.err.getvalue(), "")

    def test_a_tracked_file_that_left_only_the_index_is_saved(self):
        self.begin()
        write(self.tree, {"t.pem": FAKE})
        wt.git(self.tree, "add", "-f", "t.pem")
        wt.git(self.tree, "commit", "-qm", "invented")
        write(self.tree, {"t.pem": "SECOND\n"})
        wt.git(self.tree, "rm", "-q", "--cached", "t.pem")
        wt.discard_changes(self.tree)
        self.assertEqual(wt.git(self.tree, "show", f"{wt.saved_refs(self.tree)[0]}:t.pem"), "SECOND")

    def test_a_credential_name_that_looks_like_a_pattern_hides_no_tracked_file(self):
        self.begin()
        write(self.tree, {"t.pem": FAKE})
        wt.git(self.tree, "add", "-f", "t.pem")
        wt.git(self.tree, "commit", "-qm", "invented")
        write(self.tree, {"t.pem": "SECOND\n", "?.pem": FAKE})
        wt.git(self.tree, "add", "-A")
        self.assertEqual(wt.secrets(self.tree), ["?.pem"])
        self.assertEqual(wt.git(self.tree, "diff", "--cached", "--name-only"), "t.pem")
        ref = wt.save_work(self.tree, "s")
        self.assertEqual(wt.git(self.tree, "show", f"{ref}:t.pem"), "SECOND")
        self.assert_nowhere(["?.pem"])

    def test_the_example_names(self):
        for name in (".env.example", "a/.env.SAMPLE", "x.key.template", ".claude/a.template"):
            self.assertFalse(is_credential(name), name)
        for name in (".env.example.local", ".example/.env", "example.pem"):
            self.assertTrue(is_credential(name), name)

    def test_a_credential_file_alone_is_no_edit_and_stops_no_task(self):
        self.begin()
        write(self.tree, {".env": FAKE})
        self.assertEqual(wt.dirty_paths(self.tree), [])
        self.assertIsNone(wt.save_work(self.tree, "s"))
        self.assertIsNone(wt.commit_all(self.tree, "m"))
        seen = []
        self.sup._run_stage = lambda t, stage, *a: seen.append(stage.name) or (False, "stopped", "m")
        self.sup._run_task("a")
        self.assertTrue(seen)
        self.assertNotIn("save_faults", self.doc())
        self.assert_nowhere([".env"])

    def test_a_folder_that_must_go_stays(self):
        for name, ignored in ((".env", False), (".env", True), ("logs/x.key", True)):
            with self.subTest(name, ignored=ignored):
                self.begin()
                if ignored:
                    write(self.tree, {".gitignore": ".env\nlogs/\n"})
                    wt.commit_all(self.tree, "ignore")
                write(self.tree, {name: FAKE})
                self.assertFalse(wt.remove_worktree(self.repo, self.tree))
                self.assert_nowhere([name])
                self.assertIn(f"kept {self.tree}: its files cannot be saved", self.err.getvalue())
                self.doCleanups()

    def test_an_installed_package_keeps_no_folder(self):
        self.begin()
        write(self.tree, {".gitignore": "node_modules/\n.venv/\n"})
        wt.commit_all(self.tree, "ignore")
        write(self.tree, {"node_modules/p/test.key": FAKE, "sub/node_modules/q/.env": FAKE, ".venv/lib/site-packages/c/ca.pem": FAKE})
        self.assertTrue(wt.remove_worktree(self.repo, self.tree))
        self.assertFalse(self.tree.exists())

    def test_a_merged_task_gives_its_lease_back(self):
        self.begin()
        write(self.tree, {".env": FAKE})
        self.sup.tracking.record_commit("a", self.head)
        with mock.patch.object(self.sup.tracking, "_task", side_effect=lambda *a, real=self.sup.tracking._task: {**real(*a), "state": "merged"}):
            self.sup.tracking.release("a", reason="merged", repository=self.repo)
        self.assertEqual([r for r in self.sup.tracking.fleet()["leases"] if r["released_at"] is None], [])
        self.assertTrue((self.tree / ".env").exists())

    def test_a_task_that_is_not_merged_keeps_its_lease(self):
        self.begin()
        write(self.tree, {".env": FAKE})
        with self.assertRaisesRegex(Exception, "has"):
            self.sup.tracking.release("a", reason="abandon", abandon=True, repository=self.repo)
        self.assertEqual(len([r for r in self.sup.tracking.fleet()["leases"] if r["released_at"] is None]), 1)

    def test_the_test_outputs_go_and_a_credential_file_in_them_stays(self):
        self.begin()
        write(self.tree, {"p/.out/a.txt": "a\n", "p/.out/x.key": FAKE, "q/.out/b.txt": "b\n"})
        wt._clean_untracked_test_outputs(self.tree)
        self.assertEqual([(self.tree / p).exists() for p in ("p/.out/a.txt", "p/.out/x.key", "q/.out")], [False, True, False])

    # F3
    def test_a_clean_probe_writes_no_ref_under_a_lock(self):
        self.begin()
        (self.repo / ".git/packed-refs.lock").write_text("")
        for _ in range(3):
            self.assertIsNone(wt.save_work(self.tree, "probe", probe=True))
        self.assertEqual(wt.saved_refs(self.tree), [])

    def test_a_clean_probe_finds_a_ref_that_it_cannot_write(self):
        self.begin()
        folder = self.repo / ".git/refs/jbi-saved"
        folder.mkdir(parents=True)
        folder.chmod(0o555)
        self.addCleanup(folder.chmod, 0o755)
        self.assertRaises(wt.SaveError, wt.save_work, self.tree, "probe", probe=True)

    # F4
    def test_a_revert_reads_no_name_as_a_pattern(self):
        self.begin()
        write(self.tree, {"new1.txt": "one\n"})
        wt.commit_all(self.tree, "tracked")
        write(self.tree, {"new1.txt": "mine\n", "new?.txt": "stray\n"})
        self.sup._revert_uncommitted_paths(self.tree, ["new?.txt"])
        self.assertEqual(((self.tree / "new1.txt").read_text(), (self.tree / "new?.txt").exists()), ("mine\n", False))
        write(self.tree, {"t?.txt": "one\n", "t1.txt": "one\n"})
        wt.commit_all(self.tree, "both tracked")
        write(self.tree, {"t?.txt": "stray\n", "t1.txt": "mine\n"})
        self.sup._revert_uncommitted_paths(self.tree, ["t?.txt"])
        self.assertEqual(((self.tree / "t1.txt").read_text(), (self.tree / "t?.txt").read_text()), ("mine\n", "one\n"))


del Probe
if __name__ == "__main__":
    unittest.main()
