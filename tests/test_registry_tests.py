"""R4: repository-wide tests run after acceptance, before the LLM reviews, and again at merge."""
from __future__ import annotations

import json
import subprocess
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import registry_tests, rigor, supervisor, worktrees as wt
from tests.test_fast_parallel_gates import RunFixture, task

BACKEND = "tangram-backend/nest-backend"
CENSUS = f"{BACKEND}/src/projects/storage/__tests__/p02-source-census.spec.ts"
# A stand-in for jest: `red` in a test file fails it. The census writes its pin only with the variable.
JEST = """#!/bin/sh
rc=0
for t in "$@"; do case "$t" in --*) continue;; esac
  if [ "$P02_WRITE_PATH_SNAPSHOT" = 1 ]; then echo fresh > src/projects/storage/project-store-paths.ts; fi
  if grep -q red "$t"; then echo "FAIL $t"; echo "census mismatch"; rc=1; fi
done
exit $rc
"""


class RegistryTests(RunFixture):
    def start(self, *, census: str = "green", other: str = "green", base_other: str = "green"):
        sup = self.make([task("a")], rigor="high")
        # The live runs hold the real lock for minutes, and a test must not wait for them.
        lock = mock.patch.object(registry_tests, "LOCK_FILE", sup.run_dir / "registry.lock")
        lock.start()
        self.addCleanup(lock.stop)
        repo, back = self.repo, self.repo / BACKEND
        (back / "node_modules/.bin").mkdir(parents=True)
        (back / "node_modules/.bin/jest").write_text(JEST)
        (back / "node_modules/.bin/jest").chmod(0o755)
        (repo / CENSUS).parent.mkdir(parents=True)
        (repo / CENSUS).write_text("green\n")
        (back / "src/projects/storage/project-store-paths.ts").write_text("fresh\n")
        (back / "src/reg.spec.ts").write_text(base_other + "\n")
        (repo / ".jbi").mkdir(exist_ok=True)
        (repo / ".jbi/registry-tests.json").write_text(json.dumps({"groups": [
            {"cwd": BACKEND, "runner": "node_modules/.bin/jest", "when": [BACKEND + "/"],
             "tests": ["src/reg.spec.ts", CENSUS.removeprefix(BACKEND + "/")]}]}))
        subprocess.run(["git", "-C", str(repo), "add", "-f", "-A"], check=True)
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "seed"], check=True)
        tree = wt.create_worktree(repo, "a", "main", sup.run_dir / "worktrees")
        (tree / BACKEND / "src/x.ts").write_text("export const x = 1;\n")
        (tree / CENSUS).write_text(census + "\n")
        (tree / BACKEND / "src/reg.spec.ts").write_text(other + "\n")
        wt.commit_all(tree, "work")
        sup._run_acceptance_command = mock.Mock(return_value=(True, "exit 0"))
        return sup, tree

    def accept(self, sup, tree):
        return sup._run_stage(self.store.read("/plan/tasks/a"), rigor.stage("high", "acceptance"), "high", tree, [])

    def test_a_red_census_fails_acceptance_before_any_review(self):
        ok, detail, _ = self.accept(*self.start(census="red"))
        self.assertFalse(ok)
        self.assertIn("registry tests failed (exit 1): src/projects/storage/__tests__/p02-source-census.spec.ts", detail)
        self.assertIn("census mismatch", detail)

    def test_a_registry_red_after_a_green_acceptance_says_what_passed(self):
        sup, tree = self.start(census="red")
        _ok, detail, _ = self.accept(sup, tree)
        self.assertTrue(detail.startswith("registry tests failed"), detail[:80])
        self.assertIn(f"The acceptance command passed on this commit ({wt.head(tree, 'HEAD')[:10]})", detail)

    def test_a_red_acceptance_shows_the_red_registry_tests_in_the_same_attempt(self):
        # 2026-12-28: D06-B4h learned of a missing census row only in attempt 29, after its browser tests passed.
        sup, tree = self.start(census="red")
        sup._run_acceptance_command = mock.Mock(return_value=(False, "exit 1\nthe page is slow"))
        ok, detail, _ = self.accept(sup, tree)
        self.assertFalse(ok)
        self.assertTrue(detail.startswith("exit 1\nthe page is slow"), detail[:80])
        self.assertIn("p02-source-census.spec.ts", detail)

    def test_a_host_fault_in_acceptance_runs_no_registry_test(self):
        sup, tree = self.start(census="red")
        fault = f"exit 1\n{supervisor.SERVICE_MEMORY_KILL}: ui"
        sup._run_acceptance_command = mock.Mock(return_value=(False, fault))
        self.assertEqual(self.accept(sup, tree)[1], fault)

    def test_a_red_that_the_base_fixed_after_the_branch_started_does_not_block(self):
        sup, tree = self.start(other="red", base_other="red")
        (self.repo / BACKEND / "src/reg.spec.ts").write_text("green\n")
        wt.commit_all(self.repo, "the base gets the fix")
        ok, detail, _ = self.accept(sup, tree)
        self.assertTrue(ok, detail)

    def test_a_fail_line_after_an_open_log_line_names_only_its_test(self):
        noise = "\x1b[32m[Nest] 15  - LOG [IndexAssertions] ok\n" * 400
        output = "[Nest] 15 - (effect_wFAIL unit src/b.spec.ts\n  ● the reason\n" + noise + "Tests: 1 failed, 9 passed\n"
        self.assertEqual(registry_tests._failed(["src/a.spec.ts", "src/b.spec.ts"], output), ["src/b.spec.ts"])
        shown = registry_tests._evidence(output)
        self.assertIn("● the reason", shown)
        self.assertIn("1 failed, 9 passed", shown)
        self.assertNotIn("IndexAssertions", shown)

    def test_the_same_tests_run_at_merge(self):
        sup, tree = self.start(census="red")
        ok, notes = sup._run_host_pre_merge_checks("a", tree, "main")
        self.assertFalse(ok)
        self.assertIn("p02-source-census", notes[0])

    def test_a_test_from_the_data_file_that_is_red_only_here_blocks(self):
        ok, detail, _ = self.accept(*self.start(other="red"))
        self.assertFalse(ok)
        self.assertIn("src/reg.spec.ts", detail)

    def test_a_test_that_is_red_at_the_base_does_not_block_the_task(self):
        sup, tree = self.start(other="red", base_other="red")
        with mock.patch.object(self.store, "log", wraps=self.store.log) as log:
            self.assertTrue(self.accept(sup, tree)[0])
        self.assertIn("red at base", str(log.call_args_list))
        self.assertNotIn("jbi-registry-base", wt.git(self.repo, "worktree", "list"))

    def base_runs(self, *runs):
        """What `_red_at_base` says when the runs at the base give `runs`, and how many runs it used."""
        if not hasattr(self, "repo"):
            self.start()
        left, group = list(runs), registry_tests.Group(BACKEND, "jest", (), ())
        registry_tests._BASE_RED.clear()
        self.addCleanup(registry_tests._BASE_RED.clear)
        with mock.patch.object(registry_tests, "run_fenced", side_effect=lambda *a, **k: left.pop(0)):
            red = registry_tests._red_at_base(self.repo, wt.head(self.repo, "HEAD"), group, ["src/reg.spec.ts"])
        return red, len(runs) - len(left)

    def test_one_red_run_at_the_base_excuses_nothing(self):
        # 2026-12-27: one bad run of a green census at the base excused a real red in S03-B5b and S03-B2c.
        fail = (1, "FAIL unit src/reg.spec.ts\n")
        self.assertEqual(self.base_runs(fail, (0, "")), ([], 2))
        self.assertEqual(self.base_runs(fail, fail), (["src/reg.spec.ts"], 2))

    def test_a_base_run_that_names_no_test_excuses_nothing_and_is_not_kept(self):
        self.assertEqual(self.base_runs((137, "Killed")), ([], 1))
        self.assertEqual(registry_tests._BASE_RED, {})

    def test_a_second_run_that_passes_does_not_block(self):
        # The first run names no test, so every test counts as red; the base explains one of them (S03-B1c).
        sup, tree = self.start()
        runs = [(1, "no name"), (0, "all passed")]
        with mock.patch.object(registry_tests, "run_fenced", side_effect=lambda *a, **k: runs.pop(0)), \
                mock.patch.object(registry_tests, "_red_at_base", return_value=["src/reg.spec.ts"]):
            self.assertEqual(registry_tests.check(self.repo, tree, "main", [BACKEND + "/src/x.ts"]), (True, ""))
        self.assertEqual(runs, [])

    def test_a_stale_pin_is_committed_and_acceptance_runs_again(self):
        sup, tree = self.start()
        (tree / BACKEND / "src/projects/storage/project-store-paths.ts").write_text("stale\n")
        before = wt.commit_all(tree, "stale pin")
        self.assertTrue(self.accept(sup, tree)[0])
        self.assertNotEqual(wt.head(tree, "HEAD"), before)
        self.assertEqual(sup._run_acceptance_command.call_count, 2)

    def test_a_file_that_was_dirty_before_the_run_stays(self):
        sup, tree = self.start()
        (tree / "keep.tmp").write_text("work")
        self.assertTrue(sup._run_registry_tests("a", tree, "main")[0])
        self.assertEqual((tree / "keep.tmp").read_text(), "work")

    def test_a_task_outside_the_prefix_runs_no_registry_test(self):
        sup, tree = self.start()
        with mock.patch.object(registry_tests, "run_fenced", side_effect=AssertionError("ran")):
            self.assertEqual(registry_tests.check(self.repo, tree, "main", ["docs/a.md"]), (True, ""))

    def test_the_same_tree_runs_one_time_and_a_changed_tree_runs_again(self):
        sup, tree = self.start()
        with mock.patch.object(registry_tests, "run_fenced", return_value=(0, "")) as run:
            self.assertTrue(sup._run_registry_tests("a", tree, "main")[0])
            first = run.call_count
            self.assertGreater(first, 0)
            self.assertTrue(sup._run_registry_tests("a", tree, "main")[0])
            self.assertEqual(run.call_count, first)
            (tree / BACKEND / "src/x.ts").write_text("export const x = 2;\n")
            wt.commit_all(tree, "more work")
            self.assertTrue(sup._run_registry_tests("a", tree, "main")[0])
            self.assertGreater(run.call_count, first)

    def test_a_red_run_or_a_run_without_a_result_is_not_kept(self):
        sup, tree = self.start(other="red")
        self.assertFalse(sup._run_registry_tests("a", tree, "main")[0])
        self.assertFalse(sup._run_registry_tests("a", tree, "main")[0])
        with mock.patch.object(registry_tests, "run_fenced", return_value=(None, "")) as run:
            sup._run_registry_tests("a", tree, "main")
            first = run.call_count
            sup._run_registry_tests("a", tree, "main")
            self.assertEqual(run.call_count, 2 * first)


    def test_a_known_red_gives_the_task_the_file_that_repairs_it(self):
        sup, tree = self.start(other="red")
        sup._task_update("a", owns=[BACKEND + "/src/x.ts"])
        path = BACKEND + "/src/stores.ts"
        listing = self.repo / ".jbi/registry-tests.json"
        doc = json.loads(listing.read_text())
        doc["groups"][0]["fixes"] = [{"test": "reg.spec.ts", "file": path, "do": "Add the store."}]
        listing.write_text(json.dumps(doc))
        ok, notes = sup._run_registry_tests("a", tree, "main")
        self.assertFalse(ok)
        self.assertEqual(notes[0], f"Add the store. File: {path} (you own it).")
        self.assertIn("registry tests failed", notes[1])
        self.assertIn(path, self.store.read("/plan/tasks/a/owns"))

def test_the_shipped_list_is_valid_and_names_the_most_frequent_red_test() -> None:
    names = [t for g in registry_tests.load(None) for t in g.tests]
    assert any(t.endswith("r01-t20-scheduler-lease.integration.spec.ts") for t in names)
    assert any(t.endswith("p02-source-census.spec.ts") for t in names)
    assert registry_tests.fixes_for(None, "registry tests failed: src/library-l02-residual-probe.spec.ts")
    assert registry_tests.fixes_for(None, "registry tests failed: src/r01-t20-scheduler-lease.integration.spec.ts")


def test_a_red_executor_line_limit_gives_the_repair() -> None:
    """2026-12-29: C01-B3b and I05-B4c2 passed the limit, and C01-B3b then deleted comments to fit."""
    notes = registry_tests.fixes_for(None, "registry tests failed (exit 1): src/modules/workflow-runtime/__tests__/"
                                           "pipeline-executor-delegation.w02-b2.spec.ts")
    assert [path for path, _do in notes] == [BACKEND + "/src/modules/tp-agent/pipeline-executor.service.ts"]
    assert "companion file" in notes[0][1] and "Delete no comment" in notes[0][1]


def test_a_red_e01_census_names_its_failure_first_and_gives_the_repair() -> None:
    red = 'e01-census: pinned store drifted: {"collection":"bindings","extraFiles":["modules/a.pause.ts"]}'
    rows = [f"second-store     store_{n}   lease   a/b{n}.entity.ts" for n in range(400)]
    said = registry_tests._evidence("\n".join([*rows, "e01-census: WARN TO_MIGRATE store_1 owner=A", red]))
    assert said.splitlines()[0] == red
    notes = registry_tests.fixes_for(None, "registry tests failed (exit 1): scripts/e01-census.mjs")
    assert [path for path, _do in notes] == [BACKEND + "/scripts/e01-census.mjs"]
    assert "pinned store drifted" in notes[0][1]


del RunFixture
