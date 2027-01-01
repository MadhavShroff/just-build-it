"""No commit holds a file that waits for its revert, and no saved copy holds a new credential file (reviews 2 and 3, 2027-01-01)."""
from __future__ import annotations

import contextlib
import io
import unittest
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite.sandbox import is_credential
from jbi import guards, supervisor, worktrees as wt
from jbi.store import Store
from tests.test_host_env import write
from tests.test_host_faults import BACKEND
from tests.test_save_probe import Probe

FAKE = "INVENTED_VALUE\n"
NAMES = (".env", "conf/server.key", "deep/new/ca.pem", ".ssh/id_x", "odd [1]!.key", "ünï.pem", "a b/.env.local", " first.key")
SCOPE = f"{BACKEND}/src/projects/storage/project-store-paths.ts"


class Safe(Probe):
    def begin(self, **kw):
        super().begin(**kw)
        self.sup._task_lease("a", self.tree)
        self.err = io.StringIO()
        catch = contextlib.redirect_stderr(self.err)
        catch.__enter__()
        self.addCleanup(catch.__exit__, None, None, None)

    def held(self, ref):
        return set(wt.git(self.repo, "ls-tree", "-r", "-z", "--name-only", ref).split("\0"))

    def all_refs(self):
        return wt.git(self.repo, "for-each-ref", "--format=%(refname)").split()

    def lost(self):
        return [row["text"] for row in self.store.read("/timeline") if "not saved, removed" in row["text"]]

    def assert_not_saved(self, names=NAMES):
        for ref in self.all_refs():
            if ref.startswith("refs/jbi-saved/"):
                self.assertEqual(self.held(ref) & set(names), set(), ref)
        self.assertNotIn("INVENTED", self.err.getvalue() + str(self.lost()))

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

    def test_an_owed_name_that_looks_like_a_pattern_holds_no_other_file(self):
        self.begin()
        self.sup._task_update("a", reverts_owed=["x?.txt"])
        write(self.tree, {"x?.txt": "owed\n", "x1.txt": "mine\n"})
        self.assertTrue(wt.commit_all(self.tree, "m"))
        self.assertEqual(self.held(wt.head(self.tree, "HEAD")) & {"x?.txt", "x1.txt"}, {"x1.txt"})
        self.sup._task_update("a", reverts_owed=["x1.txt"])
        write(self.tree, {"x1.txt": "owed\n"})
        paths = ["x?.txt"]
        self.assertTrue(self.sup._host_commit_paths(self.tree, wt.task_git(self.tree), paths, "m"))
        self.assertEqual((paths, wt.git(self.tree, "show", "HEAD:x1.txt")), (["x?.txt"], "mine"))

    def test_a_conflict_in_a_name_that_looks_like_a_pattern_adds_no_other_file(self):
        self.begin()
        for tree, text in ((self.repo, "base\n"), (self.tree, "mine\n")):
            write(tree, {"c?.txt": text})
            wt.commit_all(tree, "both")
        write(self.tree, {"c1.txt": "stray\n"})
        self.sup._sync_with_origin_base = supervisor.Supervisor._sync_with_origin_base.__get__(self.sup)
        self.sup._frontier_resolver_available = lambda: False
        self.sup._widen_unleased_or_collect_conflicts = lambda *a, **k: ([], [])
        wt.git(self.repo, "remote", "add", "origin", str(self.repo))
        self.sup._sync_with_origin_base("a", self.tree, "main")
        self.assertEqual(self.held(wt.head(self.tree, "HEAD")) & {"c?.txt", "c1.txt"}, {"c?.txt"})

    def merge_open(self):
        write(self.repo, {"base.txt": "b\n", "keep.pem": FAKE})
        wt.commit_all(self.repo, "base with an invented certificate")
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
        other = f"{BACKEND}/src/platform-direct/native/__tests__/header-census.ts"
        for pins, code in (([SCOPE], None), ([SCOPE, other], None), ([other], "no commit")):
            with self.subTest(pins=pins, code=code):
                self.begin()
                before = wt.head(self.tree, "HEAD")
                write(self.tree, dict.fromkeys(pins, "new\n"))
                self.sup._task_update("a", reverts_owed=None if code else [SCOPE])
                stop = mock.patch.object(self.sup, "_host_commit_paths", return_value=None) if code else contextlib.nullcontext()
                with stop, self.assertRaises(wt.SaveError):
                    self.sup._commit_census_pins("a", self.tree)
                self.assertNotIn(SCOPE, self.held(wt.head(self.tree, "HEAD")))
                self.assertEqual(other in self.held(wt.head(self.tree, "HEAD")), len(pins) == 2)
                self.assertNotIn(SCOPE, self.doc()["owns"])
                logs = " ".join(row["text"] for row in self.store.read("/timeline"))
                self.assertEqual("refreshed deterministic census pins" in logs, len(pins) == 2)
                self.assertNotIn(f"host ({SCOPE}", logs)
                if len(pins) == 1:
                    self.assertEqual(wt.head(self.tree, "HEAD"), before)
                self.doCleanups()

    def test_the_host_commit_takes_the_allowed_paths_and_names_the_refused(self):
        for asked, owed, left in ((["x.txt", "y.txt"], ["x.txt"], ["y.txt"]), (["./x.txt"], ["x.txt"], []), (["d"], ["d/a.txt"], ["d/b.txt"]),
                                  (["d/?.txt"], ["d/a.txt"], ["d/b.txt"]), (["."], ["x.txt"], ["d/a.txt", "d/b.txt", "y.txt"]),
                                  (["y.txt"], ["x.txt"], ["y.txt"]), (["y.txt"], ["."], [])):
            with self.subTest(asked=asked, owed=owed):
                self.begin()
                before = wt.head(self.tree, "HEAD")
                write(self.tree, {"x.txt": "2\n", "y.txt": "2\n", "d/a.txt": "2\n", "d/b.txt": "2\n"})
                self.sup._task_update("a", reverts_owed=owed)
                paths = list(asked)
                done = self.sup._host_commit_paths(self.tree, wt.task_git(self.tree), paths, "m")
                self.assertEqual((paths, bool(done)), (left, bool(left)))
                self.assertEqual(wt.git(self.tree, "diff", "--name-only", before, "HEAD").split(), left)
                self.assertEqual(any("the revert waits" in row["text"] and row.get("task") == "a" for row in self.store.read("/timeline")),
                                 asked != ["y.txt"] or owed == ["."])
                self.doCleanups()

    def test_the_owed_list_is_the_present_record_of_the_open_run(self):
        self.begin()
        write(self.tree, {"sub/in.txt": "1\n", "x.txt": "2\n"})
        self.sup._task_update("a", reverts_owed=["x.txt"])
        self.assertEqual((wt.not_to_commit(self.tree), wt.not_to_commit(self.tree / "sub")), (["x.txt"], ["x.txt"]))
        wt.commit_all(self.tree / "sub", "from a folder")
        self.assertEqual(wt.git(self.tree, "show", "HEAD:x.txt"), "one")
        self.sup._task_update("a", reverts_owed=None)
        self.assertEqual(wt.not_to_commit(self.tree), [])
        self.sup._task_update("a", reverts_owed=["x.txt"])
        other = Store(self.sup.run_dir / "other.db", initial={"run": {"id": "invented-other"}})
        wt.OWED[self.sup.run_dir / "elsewhere"] = other
        mine = (self.sup.run_dir / "worktrees").resolve()
        wt.OWED[mine] = wt.OWED.pop(mine)       # the other run is the first in the list
        self.store.close()
        self.store.close = lambda: None         # the end of the test closes it too
        self.assertEqual(wt.not_to_commit(self.tree), [])
        self.assertEqual([store for store in wt.OWED.values() if store in (self.store, other)], [other])
        other.close()

    # F2
    def test_no_copy_holds_a_credential_file_and_the_deletion_names_it(self):
        for staged in (False, True):
            for name, step, goes in (
                ("save", lambda: wt.save_work(self.tree, "s"), False),
                ("format", lambda: guards._kept(self.tree, lambda _line: None), False),
                ("discard", lambda: wt.discard_changes(self.tree), True),
                ("revert", lambda: self.sup._revert_uncommitted_paths(self.tree, [*NAMES, "w.txt"]), not staged),
                ("interrupted", lambda: wt.abort_merge(self.tree, interrupted=True), True),
                ("abort", lambda: wt.abort_merge(self.tree), staged),
                ("remove", lambda: wt.remove_worktree(self.repo, self.tree), True),
            ):
                with self.subTest(name, staged=staged):
                    self.begin()
                    if name in ("interrupted", "abort"):
                        write(self.repo, {"base.txt": "b\n"})
                        wt.commit_all(self.repo, "base moves")
                        wt.git(self.tree, "merge", "-q", "--no-commit", "--no-ff", "main")
                    write(self.tree, {**dict.fromkeys(NAMES, FAKE), "w.txt": "w\n"})
                    if staged:
                        wt.git(self.tree, "add", "--", *NAMES)
                    step()
                    self.assert_not_saved()
                    self.assertTrue(any("w.txt" in self.held(ref) for ref in self.all_refs() if ref.startswith("refs/jbi-saved/")))
                    self.assertEqual([(self.tree / n).exists() for n in NAMES], [not goes] * len(NAMES))
                    self.assertEqual(self.lost(), [f"a: not saved, removed: credential file {', '.join(sorted(NAMES))}"] if goes else [])
                    self.assertEqual(self.err.getvalue().count("not saved, removed"), int(goes))
                    self.doCleanups()

    def test_a_credential_file_alone_gives_no_copy_and_one_that_is_gone_gives_no_name(self):
        self.begin()
        write(self.tree, {".env": FAKE})
        self.assertIsNone(wt.save_work(self.tree, "s"))
        self.assertEqual(wt.saved_refs(self.tree), [])
        wt.git(self.tree, "add", ".env")
        (self.tree / ".env").unlink()
        wt.discard_changes(self.tree)
        self.assertEqual(self.lost(), [])

    def test_a_staged_file_that_git_ignores_stops_no_save_and_no_commit(self):
        self.begin()
        write(self.tree, {".gitignore": "*.key\n"})
        wt.commit_all(self.tree, "ignore")
        write(self.tree, {"s.key": FAKE, "w.txt": "w\n"})
        wt.git(self.tree, "add", "-f", "s.key")
        ref = wt.save_work(self.tree, "s")
        self.assertIn("w.txt", self.held(ref))
        self.assert_not_saved(["s.key"])
        self.sup._task_update("a", reverts_owed=["s.key"])
        self.assertTrue(wt.commit_all(self.tree, "m"))
        self.assertEqual(self.held(wt.head(self.tree, "HEAD")) & {"s.key", "w.txt"}, {"w.txt"})
        wt.git(self.tree, "add", "-f", "s.key")
        wt.discard_changes(self.tree)
        self.assertEqual(self.lost(), ["a: not saved, removed: credential file s.key"])

    def test_a_failed_save_stops_the_deletion_and_names_nothing(self):
        self.begin()
        write(self.tree, {".env": FAKE, "w.txt": "w\n"})
        with self.full():
            for step in (lambda: wt.discard_changes(self.tree), lambda: self.sup._revert_uncommitted_paths(self.tree, [".env", "w.txt"]),
                         lambda: wt.remove_worktree(self.repo, self.tree)):
                self.assertRaises(wt.SaveError, step)
        self.assertEqual(((self.tree / ".env").exists(), (self.tree / "w.txt").exists(), self.lost()), (True, True, []))

    def test_commits_and_the_lease_are_as_on_live(self):
        self.begin()
        write(self.tree, {".env": FAKE, "c.pem": FAKE})
        self.assertEqual(wt.dirty_paths(self.tree), [".env", "c.pem"])
        self.assertTrue(wt.commit_owned(self.tree, "m", ["c.pem"]))
        with self.assertRaisesRegex(Exception, "dirty or untracked"):
            self.sup.tracking.release("a", reason="abandon", abandon=True, repository=self.repo)
        self.assertTrue(wt.commit_all(self.tree, "m"))
        self.assertLessEqual({".env", "c.pem"}, self.held(wt.head(self.tree, "HEAD")))

    def test_an_ignored_credential_file_goes_with_its_folder_and_a_package_gives_no_name(self):
        self.begin()
        write(self.tree, {".gitignore": ".env\nnode_modules/\n"})
        wt.commit_all(self.tree, "ignore")
        write(self.tree, {".env": FAKE, "node_modules/p/t.key": FAKE, "sub/node_modules/q/.env": FAKE})
        self.assertTrue(wt.remove_worktree(self.repo, self.tree))
        self.assertFalse(self.tree.exists())
        self.assertEqual(self.lost(), ["a: not saved, removed: credential file .env"])
        self.assert_not_saved([".env"])

    def test_a_certificate_of_the_base_is_in_the_copy_of_an_open_merge(self):
        self.begin()
        self.merge_open()
        ref = wt.save_work(self.tree, "s")
        self.assertIn("keep.pem", self.held(ref))
        wt.abort_merge(self.tree)
        self.assertEqual(self.lost(), [])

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
        wt.commit_all(self.tree, "invented")
        write(self.tree, {"t.pem": "SECOND\n", "?.pem": FAKE})
        ref = wt.save_work(self.tree, "s")
        self.assertEqual(wt.git(self.tree, "show", f"{ref}:t.pem"), "SECOND")
        self.assert_not_saved(["?.pem"])

    def test_the_example_names(self):
        for name in (".env.example", "a/.env.SAMPLE", "x.key.template", ".claude/a.template"):
            self.assertFalse(is_credential(name), name)
        for name in (".env.example.local", ".example/.env", "example.pem"):
            self.assertTrue(is_credential(name), name)

    def test_the_test_outputs_go_and_the_log_names_the_credential_file(self):
        self.begin()
        write(self.tree, {".gitignore": "*.key\n", "p/.out/a.txt": "a\n", "p/.out/x.key": FAKE, "q/x.key": FAKE})
        wt._clean_untracked_test_outputs(self.tree)
        self.assertEqual([(self.tree / p).exists() for p in ("p/.out", "q/x.key")], [False, True])
        self.assertEqual(self.lost(), ["a: not saved, removed: credential file p/.out/x.key"])
        self.assert_not_saved(["p/.out/x.key"])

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
