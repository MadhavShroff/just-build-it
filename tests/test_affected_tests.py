"""The suites that directly import a changed file run after the acceptance and before the reviews (2026-12-31).

TPH-B2 and D06-B4i passed every review, and then CI was red for an older suite that imports a file that they changed."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite.sandbox import SandboxError
from jbi import registry_tests as rt, rigor, services as svc, supervisor as sup_mod, worktrees as wt
from tests.test_accelerators_j2 import FakeGate, _make_config
from tests.test_runtime import RunFixture, task

BACKEND = "tangram-backend/nest-backend"
DATA = json.loads((Path(__file__).parent / "fixtures" / "near_imports.json").read_text())
NEEDS = "const uri = requireTestMongoUri();\n"
# A stand-in for jest. A suite with `red` fails, `slow` never ends, and `needs` fails without the variable of Mongo.
JEST = """#!/bin/sh
rc=0
for t in "$@"; do case "$t" in --*) continue;; esac
  if grep -q slow "$t"; then sleep 60; fi
  if grep -q red "$t" || { grep -q requireTestMongoUri "$t" && [ -z "$TANGRAM_MONGODB_URI" ]; }; then
    echo "FAIL unit $t"; echo "  \u25cf the case of $t"; echo "    expected 7"; rc=1
  else echo "PASS unit $t"; fi
done
echo "Test Suites: done"
exit $rc
"""


# ---- the selection, with the import data of the two pull requests ------------------------------

def _tree(root: Path, name: str) -> tuple[rt.Near, list[str]]:
    for rel, text in DATA[name]["files"].items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return rt.load_near(None)[0], DATA[name]["changed"]


@pytest.mark.parametrize("name, suite", [
    ("tph", "tp-turn-project-attribution.spec.ts"),
    ("d06", "d02-k4-lease-stop.integration.spec.ts"),
    ("d06", "p02-native-store-adapters.spec.ts"),
    ("w03", "launch-w03.entities.spec.ts"),         # reads two changed JSON files, and imports neither
])
def test_the_suites_that_ci_found_red_are_selected_and_not_skipped(tmp_path, name, suite) -> None:
    near, changed = _tree(tmp_path, name)
    first, then = rt.near_suites(tmp_path, near, changed)
    found = [s for s in (*first, *then) if s.endswith("/" + suite)]
    assert len(found) == 1
    assert not rt.needs_database(tmp_path, near.cwd, found[0])


@pytest.mark.parametrize("name, suite", [
    ("tph", "tp-turn-recovery.service.integration.spec.ts"),                             # calls the helper itself
    ("tph", "platform-direct-handler.registrar.project-readers.integration.spec.ts"),    # its harness calls it
    ("d06", "launch-d09.output-policy.integration.spec.ts"),                             # its harness throws
    ("d06", "launch-d06.edit.integration.spec.ts"),
])
def test_a_suite_that_stops_without_a_real_database_is_known(tmp_path, name, suite) -> None:
    near, changed = _tree(tmp_path, name)
    found = [s for part in rt.near_suites(tmp_path, near, changed) for s in part if s.endswith("/" + suite)]
    assert len(found) == 1 and rt.needs_database(tmp_path, near.cwd, found[0])


@pytest.mark.parametrize("text, needs", [
    (NEEDS, True),
    ("...testOrmConnection(dbName),", True),
    ("...testOrmConnection(\n  dbName,\n),", True),
    ("if (!uri) throw new Error('TANGRAM_MONGODB_URI is required (never skip)');", True),
    ("const MONGO_URI = process.env.TANGRAM_MONGODB_URI ? requireTestMongoUri() : '';", False),
    ("expect(() => requireTestMongoUri()).toThrow();", False),
    ("...testOrmConnection('probe', { TANGRAM_MONGODB_URI: DISPOSABLE }),", False),
    ("let uri = ''; // set in beforeAll by requireTestMongoUri()", False),
    ("const maybe = process.env.P02_MONGO_URI ? describe : describe.skip;\n" + NEEDS, False),
    ("import { MongoClient } from 'mongodb';\nprovide: ARTIFACT_MONGO, useValue: mongoPair", False),
])
def test_only_a_real_need_for_a_database_counts(tmp_path, text, needs) -> None:
    (tmp_path / "b/src").mkdir(parents=True)
    (tmp_path / "b/src/a.spec.ts").write_text(text)
    assert rt.needs_database(tmp_path, "b", "src/a.spec.ts") is needs


def test_the_selection_takes_direct_value_imports_only(tmp_path) -> None:
    src = tmp_path / "b/src"
    (src / "deep").mkdir(parents=True)
    for name, text in {
        "own.spec.ts": "it();", "direct.spec.ts": "import { x } from './x';", "mock.spec.ts": "jest.requireActual('./x')",
        "deep/up.spec.ts": "await import('../x')", "index.spec.ts": "import { y } from './dir';",
        "gone.spec.ts": "import { z } from './gone';", "type.spec.ts": "import type { X } from './x';",
        "far.spec.ts": "import { m } from './middle';", "middle.ts": "import './x';", "listed.spec.ts": "import './x';",
        "slow.perf.spec.ts": "import './x';",
    }.items():
        (src / name).write_text(text)
    os.symlink(src / "direct.spec.ts", src / "link.spec.ts")
    near = rt.Near("b", "src/", "jest", ignore=(r"\.perf\.spec\.ts$",))
    first, then = rt.near_suites(tmp_path, near, ["b/src/x.ts", "b/src/own.spec.ts", "b/src/dir/index.ts", "b/src/gone.ts"],
                                 ["src/listed.spec.ts"])
    assert first == ["src/own.spec.ts"]
    assert sorted(then) == [f"src/{n}.spec.ts" for n in ("deep/up", "direct", "gone", "index", "mock")]
    assert rt.near_suites(tmp_path, near, ["ui/src/x.ts"]) == ([], [])


@pytest.mark.parametrize("changed, text, selected", [
    ("b/test/w03/cases.json", "readFileSync(join(__dirname, '../../test/w03/cases.json'))", True),
    ("b/test/w03/cases.json", "load('w03/cases.json')", True),                  # the last two parts
    ("b/test/w03/cases.json", "`${ROOT}/b/test/w03/cases.json`", True),
    ("b/test/w03/cases.json", "load('cases.json')", False),                     # the bare name
    ("b/test/w03/cases.json", "readFileSync('../../test/w04/cases.json')", False),
    ("b/test/w03/cases.json", "readFileSync('test/w03/cases.json.bak')", False),
    ("b/package.json", "readFileSync('../package.json')", False),
    ("b/src/dir/index.ts", "readFileSync('./index.ts')", False),
    ("README.md", "readFileSync('../README.md')", False),
    ("docs/rules/ci.md", "// see docs/rules/ci.md.", True),
    ("b/scripts/run.mjs", "spawn('scripts/run.mjs')", True),
    ("deploy/conf/a.yaml", "read('conf/a.yaml')", True),
    ("b/db/up/001.sql", "read(\"db/up/001.sql\")", True),
    ("b/prompts/tp/system.prompt", "read('prompts/tp/system.prompt')", True),
])
def test_a_suite_that_names_a_changed_file_is_selected(tmp_path, changed, text, selected) -> None:
    (tmp_path / "b/src").mkdir(parents=True)
    (tmp_path / "b/src/a.spec.ts").write_text(text)
    (tmp_path / "b/src/z.spec.ts").write_text("import './x';")
    near = rt.Near("b", "src/", "jest")
    assert rt.near_suites(tmp_path, near, [changed]) == ([], ["src/a.spec.ts"] if selected else [])
    # The importers come first.
    assert rt.near_suites(tmp_path, near, [changed, "b/src/x.ts"])[1] == ["src/z.spec.ts", *(["src/a.spec.ts"] if selected else [])]


def test_a_quote_inside_a_path_and_a_linked_folder(tmp_path) -> None:
    (tmp_path / "b/src").mkdir(parents=True)
    (tmp_path / "b/src/a.spec.ts").write_text('import { v } from "./it\'s";\n')
    near = rt.Near("b", "src/", "jest")
    assert rt.near_suites(tmp_path, near, ["b/src/it's.ts"])[1] == ["src/a.spec.ts"]
    (tmp_path / "c").mkdir()
    os.symlink(tmp_path / "b/src", tmp_path / "c/src")
    assert rt.near_suites(tmp_path, rt.Near("c", "src/", "jest"), ["c/src/it's.ts"]) == ([], [])


def test_no_walk_when_no_changed_file_can_match(tmp_path) -> None:
    (tmp_path / "b/src").mkdir(parents=True)
    with mock.patch.object(rt.os, "walk", side_effect=AssertionError("walked")):
        assert rt.near_suites(tmp_path, rt.Near("b", "src/", "jest"), ["README.md", "package.json"]) == ([], [])


def test_the_shipped_entry_uses_two_workers() -> None:
    [near] = rt.load_near(None)
    assert "--maxWorkers=2 " in near.runner and near.runner.endswith("--runTestsByPath") and near.timeout_sec == 300
    assert any(re.search(p, "src/x/launch-d06.create.integration.spec.ts") for p in near.ignore)


def test_a_long_first_block_hides_no_other_red_suite() -> None:
    noise = "".join(f"      at line {n}\n" for n in range(300))
    out = (f"FAIL unit src/a.spec.ts\n  \u25cf case one\n{noise}  \u25cf case two\n{noise}PASS unit src/ok.spec.ts\nfine\n"
           "\x1b[31mFAIL\x1b[0m unit src/b.spec.ts\n  \u25cf case three\n    expected 403\nTest Suites: 2 failed\n")
    shown = rt._near_blocks(["src/a.spec.ts", "src/b.spec.ts"], out)
    for text in ("FAIL src/a.spec.ts", "\u25cf case one", "\u25cf case two", "FAIL src/b.spec.ts", "\u25cf case three", "expected 403"):
        assert text in shown
    assert "fine" not in shown and len(shown.splitlines()) <= 80


# ---- the stage ------------------------------------------------------------------------------------

class NearStage(RunFixture):
    def start(self, suites: dict[str, str], *, base: dict[str, str] | None = None, timeout: float = 60, owns=None,
              services: list[str] | None = None):
        sup = self.make([task("a")], rigor="high")
        for patch in (mock.patch.object(rt, "LOCK_FILE", sup.run_dir / "t.lock"), mock.patch.dict(rt._BASE_RED, clear=True),
                      mock.patch.dict(getattr(rt, "_NEAR_BASE", {}), clear=True)):
            patch.start()
            self.addCleanup(patch.stop)
        back = self.repo / BACKEND
        (back / "node_modules/.bin").mkdir(parents=True)
        (back / "node_modules/.bin/jest").write_text(JEST)
        (back / "node_modules/.bin/jest").chmod(0o755)
        (back / "src").mkdir()
        (back / "src/x.ts").write_text("export const x = 1;\n")
        for name, text in {**{n: "green\n" for n in suites}, **(base or {})}.items():
            (back / f"src/{name}.spec.ts").write_text("import { x } from './x';\n" + text)
        (self.repo / ".jbi").mkdir(exist_ok=True)
        (self.repo / ".jbi/registry-tests.json").write_text(json.dumps({"groups": [], "near": [
            {"cwd": BACKEND, "src": "src/", "runner": "node_modules/.bin/jest", "timeout_sec": timeout}]}))
        subprocess.run(["git", "-C", str(self.repo), "add", "-f", "-A"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "seed"], check=True)
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        (tree / BACKEND / "src/x.ts").write_text("export const x = 2;\n")
        for name, text in suites.items():
            (tree / BACKEND / f"src/{name}.spec.ts").write_text("import { x } from './x';\n" + text)
        wt.commit_all(tree, "work")
        sup._run_acceptance_command = mock.Mock(return_value=(True, "exit 0\nthe output"))
        sup._task_update("a", owns=owns or [f"{BACKEND}/src/x.ts"], **({"services": services} if services else {}))
        return sup, tree

    def accept(self, sup, tree):
        return sup._run_stage(self.store.read("/plan/tasks/a"), rigor.stage("high", "acceptance"), "high", tree, [])

    @contextlib.contextmanager
    def runs(self):
        """The suites of each runner call."""
        seen, real = [], rt._run_near

        def spy(root, group, tests, **kw):
            seen.append([Path(t).name.removesuffix(".spec.ts") for t in tests])
            return real(root, group, tests, **kw)
        with mock.patch.object(rt, "_run_near", spy):
            yield seen

    def test_a_red_importer_stops_the_task_before_the_reviews(self):
        sup, tree = self.start({}, base={"old": "expect(x).toBe(1) // green\n"})
        (tree / BACKEND / "src/x.ts").write_text("export const x = 3;\n")
        (self.repo / BACKEND / "node_modules/.bin/jest").write_text(JEST)
        # The suite itself is unchanged. It is red only with the changed product file.
        jest = JEST.replace("grep -q red \"$t\" ||", "grep -q 'x = 3' src/x.ts ||")
        (tree / BACKEND / "node_modules/.bin/jest").write_text(jest)
        wt.commit_all(tree, "break it")
        ok, detail, _ = self.accept(sup, tree)
        self.assertFalse(ok)
        self.assertEqual(detail.splitlines()[0], "near tests failed (exit 1): src/old.spec.ts")
        self.assertIn("An older test that your change breaks. Repair the code, or, if the expectation or the test double is "
                      "out of date, say so in the receipt; add no branch to product code for a test double.",
                      detail.splitlines())
        self.assertIn("\u25cf the case of src/old.spec.ts", detail)
        self.assertIn("expected 7", detail)
        self.assertIsNone(sup_mod._infra_fault("acceptance", detail))       # a real red counts as an attempt

    def test_a_pass_stays_in_the_record_and_the_same_tree_does_not_run_again(self):
        sup, tree = self.start({"changed": "green 2\n"}, base={"old": "green\n"})
        with self.runs() as seen:
            ok, detail, _ = self.accept(sup, tree)
            self.assertTrue(ok, detail)
            self.assertEqual(seen, [["changed"], ["old"]])                  # the changed suite first
            self.assertEqual(detail.splitlines()[:3], ["exit 0", "near tests: 2 suites passed", "the output"])
            self.assertIn("passed before", self.accept(sup, tree)[1])
            self.assertEqual(len(seen), 2)
            self.assertTrue(sup._run_host_pre_merge_checks("a", tree, "main")[0])       # the merge does not repeat it
            self.assertEqual(len(seen), 2)

    def test_a_timeout_does_not_block_and_is_never_a_pass(self):
        sup, tree = self.start({"changed": "green 2\n"}, base={"old": "slow\n", "other": "green\n"}, timeout=3)
        with self.runs() as seen:
            ok, detail, _ = self.accept(sup, tree)
            self.assertTrue(ok)
            line = detail.splitlines()[1]
            self.assertRegex(line, r"^near tests: not complete: 1 of 3 suites ran; ")
            self.assertNotIn("passed", line)
            before = len(seen)
            self.accept(sup, tree)
            self.assertGreater(len(seen), before)                           # not kept for the tree

    def test_a_red_before_the_timeout_still_blocks(self):
        sup, tree = self.start({"changed": "red\n"}, base={"changed": "green\n", "old": "slow\n"}, timeout=3)
        ok, detail, _ = self.accept(sup, tree)
        self.assertFalse(ok)
        self.assertIn("src/changed.spec.ts", detail.splitlines()[0])

    def test_a_red_of_the_base_never_blocks_and_costs_no_attempt(self):
        sup, tree = self.start({"changed": "red now\n"}, base={"changed": "red\n", "old": "red\n"})
        ok, detail, _ = self.accept(sup, tree)
        self.assertTrue(ok, detail)
        self.assertRegex(detail.splitlines()[1], r"red at base \w+ too, so they do not block: src/changed.spec.ts, src/old.spec.ts")
        self.assertNotIn("jbi-registry-base", wt.git(self.repo, "worktree", "list"))

    def test_only_the_new_red_reaches_the_worker(self):
        sup, tree = self.start({"changed": "red\n"}, base={"changed": "green\n", "old": "red\n"})
        ok, detail, _ = self.accept(sup, tree)
        self.assertFalse(ok)
        self.assertNotIn("old.spec.ts", detail)

    def test_a_red_that_a_second_run_does_not_repeat_never_blocks(self):
        sup, tree = self.start({"changed": "green 2\n"})
        fail = (1, "FAIL unit src/changed.spec.ts\nTest Suites: 1 failed\n")
        left = [fail, (0, "PASS unit src/changed.spec.ts\n")]
        with mock.patch.object(rt, "_run_near", side_effect=lambda *a, **k: left.pop(0)):
            ok, detail, _ = self.accept(sup, tree)
        self.assertTrue(ok, detail)
        self.assertIn("without a proof", detail)
        self.assertEqual(sup._near_passes, set())

    def test_a_run_that_was_killed_after_a_red_of_the_base_is_not_complete(self):
        sup, tree = self.start({"changed": "green 2\n", "second": "green 2\n"})
        killed = (137, "FAIL unit src/changed.spec.ts\nKilled")
        with mock.patch.object(rt, "_run_near", side_effect=lambda *a, **k: killed):
            ok, detail, _ = self.accept(sup, tree)
        self.assertTrue(ok, detail)
        self.assertIn("not complete: 1 of 2 suites ran", detail)
        self.assertEqual(sup._near_passes, set())

    def test_a_base_check_without_a_result_never_blocks(self):
        sup, tree = self.start({"changed": "green 2\n"})
        fail = (1, "FAIL unit src/changed.spec.ts\nTest Suites: 1 failed\n")
        left = [fail, fail, (137, "Killed"), (137, "Killed")]           # one more try at the base
        with mock.patch.object(rt, "_run_near", side_effect=lambda *a, **k: left.pop(0)):
            ok, detail, _ = self.accept(sup, tree)
        self.assertEqual((ok, left), (True, []))
        self.assertIn("1 red suites with no base answer", detail)

    def test_a_fence_that_does_not_start_is_an_infrastructure_fault(self):
        sup, tree = self.start({"changed": "green 2\n"})
        for broken in (mock.patch("claude_mux_lite.sandbox.acceptance_argv", side_effect=SandboxError("no bwrap")),
                       mock.patch("claude_mux_lite.sandbox.acceptance_argv",
                                  return_value=["sh", "-c", "echo 'bwrap: No permissions'; exit 1"])):
            with broken:
                ok, detail, _ = self.accept(sup, tree)
            self.assertFalse(ok)
            self.assertEqual(sup_mod._infra_fault("acceptance", detail), "host check did not run")
            self.assertEqual(sup._near_passes, set())
        self.assertIsNone(sup_mod._infra_fault("acceptance", "exit 1\na check of the host did not run: x"))

    def test_a_suite_that_prints_the_text_of_bwrap_is_a_usual_red(self):
        sup, tree = self.start({"changed": "red\n"}, base={"changed": "green\n"})
        jest = tree / BACKEND / "node_modules/.bin/jest"
        jest.write_text(JEST.replace("rc=0\n", "rc=0; echo 'bwrap: No permissions'\n", 1))
        wt.commit_all(tree, "noise")
        self.assertIn("near tests failed", self.accept(sup, tree)[1])

    def test_an_unowned_red_suite_is_named_but_never_granted_without_a_request(self):
        sup, tree = self.start({"changed": "red\n"}, base={"changed": "green\n"})
        detail = self.accept(sup, tree)[1]
        path, owns = f"{BACKEND}/src/changed.spec.ts", [f"{BACKEND}/src/x.ts"]
        self.assertIn(f"below the folder {BACKEND}: src/changed.spec.ts", detail)
        self.assertIn("OUT_OF_SCOPE", detail)
        self.assertEqual(sup_mod._extract_widenable_paths(detail, tree, owns, repo=self.repo), [])
        self.assertEqual(sup_mod._gap_path_patterns(detail, owns, tree), [])
        self.assertEqual(sup_mod._extract_ownership_gap_findings(detail, owns, tree), [])
        self.assertEqual(self.store.read("/plan/tasks/a/owns"), owns)
        asked = f"OUT_OF_SCOPE [{path}]: the expectation holds the old value"
        self.assertEqual(sup_mod._gap_path_patterns(asked, owns, tree), [path])       # the request of the worker works

    def test_an_owned_red_suite_needs_no_request(self):
        sup, tree = self.start({"changed": "red\n"}, base={"changed": "green\n"}, owns=[f"{BACKEND}/src/**"])
        detail = self.accept(sup, tree)[1]
        self.assertIn("near tests failed", detail)
        self.assertNotIn("OUT_OF_SCOPE", detail)

    def test_one_run_at_a_time_and_no_model_slot_during_the_wait(self):
        sup, tree = self.start({"changed": "green 2\n"})
        slot = mock.Mock()
        sup._reserved_slots["a"] = ("review", None, slot)
        done: list = []
        with open(rt.LOCK_FILE.with_suffix(".near"), "w") as other, self.runs() as seen:
            fcntl.flock(other, fcntl.LOCK_EX)
            thread = threading.Thread(target=lambda: done.append(self.accept(sup, tree)))
            thread.start()
            time.sleep(1.5)
            self.assertEqual((seen, done), ([], []))
            slot.release.assert_called_once()
            self.assertNotIn("a", sup._reserved_slots)
            fcntl.flock(other, fcntl.LOCK_UN)
            thread.join(20)
        self.assertTrue(done and done[0][0])

    def test_the_lock_is_held_for_the_whole_run(self):
        sup, tree = self.start({"changed": "red\n"}, base={"changed": "green\n"})
        free, real = [], rt.run_command

        def spy(*a, **k):
            fd = os.open(rt.LOCK_FILE.with_suffix(".near"), os.O_RDWR | os.O_CREAT)
            free.append(rt._try_lock(fd))
            os.close(fd)
            return real(*a, **k)
        with mock.patch.object(rt, "run_command", spy):
            self.accept(sup, tree)
        self.assertGreaterEqual(len(free), 3)           # the run, its repeat and the base
        self.assertFalse(any(free))

    def test_a_pause_ends_the_wait_without_an_attempt(self):
        sup, tree = self.start({"changed": "green 2\n"})
        with open(rt.LOCK_FILE.with_suffix(".near"), "w") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            threading.Timer(1.0, lambda: sup._task_update("a", status="paused")).start()
            end = threading.Timer(10.0, lambda: fcntl.flock(other, fcntl.LOCK_UN))      # a wait without an end fails here
            end.start()
            ok, detail, _ = self.accept(sup, tree)
            end.cancel()
        self.assertFalse(ok)
        self.assertIn("a", sup._gate_paused)            # `_run_task_body` then counts no attempt
        self.assertNotIn("near tests failed", detail)

    def test_without_a_lease_the_database_suites_do_not_run_and_the_record_says_so(self):
        sup, tree = self.start({"changed": "green 2\n"}, base={"db": NEEDS})
        with self.runs() as seen:
            ok, detail, _ = self.accept(sup, tree)
        self.assertTrue(ok, detail)
        self.assertEqual(seen, [["changed"]])
        self.assertIn("1 suites need a database that this task does not have, and did not run", detail)

    def leased(self, warm: bool):
        sup, tree = self.start({"changed": "green 2\n"}, base={"db": NEEDS}, services=["mongo"])
        sup.services_config, sup.services = _make_config(), mock.Mock()
        sock = sup.run_dir / "sock"
        sock.mkdir()
        lease = mock.Mock(running={"mongo": object()}, sock_dir=sock)
        lease.env.return_value = {"TANGRAM_MONGODB_URI": "mongodb://127.0.0.1:27191/"}
        sup.services.take_back.return_value = lease if warm else None
        return sup, tree, lease

    def test_a_task_with_mongo_runs_its_database_suites_in_its_own_lease(self):
        sup, tree, lease = self.leased(warm=True)
        used = []
        from claude_mux_lite import sandbox
        real = sandbox.acceptance_argv

        def argv(command, root, *, services_dir=None, **kw):
            used.append((services_dir, lease.in_use))
            return real(command, root, **kw)
        with self.runs() as seen, mock.patch.object(sandbox, "acceptance_argv", argv):
            ok, detail, _ = self.accept(sup, tree)
        self.assertTrue(ok, detail)
        self.assertEqual(seen, [["changed"], ["db"]])
        self.assertEqual(set(used), {(lease.sock_dir, True)})
        self.assertFalse(lease.in_use)
        sup.services.release_after_acceptance.assert_called_once()
        sup.services.up.assert_not_called()                                 # no new lease

    def test_a_task_whose_mongo_is_gone_does_not_keep_the_result(self):
        sup, tree, _lease = self.leased(warm=False)
        with self.runs() as seen:
            self.assertTrue(self.accept(sup, tree)[0])
            self.assertTrue(self.accept(sup, tree)[0])
        self.assertEqual(seen, [["changed"], ["changed"]])

    def test_a_red_acceptance_runs_no_near_suite(self):
        sup, tree = self.start({"changed": "red\n"})
        sup._run_acceptance_command = mock.Mock(return_value=(False, "exit 1\nred"))
        with self.runs() as seen:
            self.assertFalse(self.accept(sup, tree)[0])
        self.assertEqual(seen, [])

    # ---- the review of 05393e7 ----

    def scripted(self, sup, tree, *runs):
        """The stage with these results of the runner, in this order. Returns (ok, detail, results left, the log)."""
        left, logged, real = list(runs), [], self.store.log
        with mock.patch.object(rt, "_run_near", side_effect=lambda *a, **k: left.pop(0)), \
                mock.patch.object(self.store, "log", side_effect=lambda k, m, **kw: (logged.append(m), real(k, m, **kw))[1]):
            ok, detail, _ = self.accept(sup, tree)
        return ok, detail, left, "\n".join(logged)

    def body(self, printed: str):
        """The complete loop of a task after a near red that prints `printed`. Returns the task when implement starts."""
        sup, tree = self.start({}, base={"old": "green\n"})
        for name in ("app.module.ts", "secret.ts"):
            (tree / BACKEND / "src" / name).write_text("export {};\n")
        wt.commit_all(tree, "files")
        sup._task_update("a", status="ready", resume_after="implement", commit=wt.head(tree, "HEAD"))
        fail = (1, f"FAIL unit src/old.spec.ts\n  \u25cf a case\n    {printed}\nTest Suites: 1 failed\n")
        left, real, ran = [fail, fail], sup._run_stage, []
        left.insert(1 if "ECONNREFUSED" in printed else 2, (0, "PASS unit src/old.spec.ts\n"))      # the base

        def stage(task, stage, *a):
            ran.append(stage.name)
            if stage.name == "acceptance" and ran.count("acceptance") == 1:
                return real(task, stage, *a)
            sup._stopping = "quit"
            return False, "stopped", None
        with mock.patch.object(rt, "_run_near", side_effect=lambda *a, **k: left.pop(0)), \
                mock.patch.object(sup, "_run_stage", side_effect=stage):
            sup._run_task_body("a")
        self.assertEqual(ran[:2], ["acceptance", "implement"])
        return self.store.read("/plan/tasks/a")

    def test_the_text_of_an_older_suite_never_widens_the_task(self):
        for printed in (f"Missing provider in {BACKEND}/src/app.module.ts", f"OUT_OF_SCOPE [{BACKEND}/src/secret.ts]: x",
                        f"OUT_OF_SCOPE [{BACKEND}/src/app.module.ts]: x", "connect ECONNREFUSED 127.0.0.1:27191"):
            with self.subTest(printed):
                doc = self.body(printed)
                self.assertEqual(doc["owns"], [f"{BACKEND}/src/x.ts"])
                self.assertEqual(doc["attempts"], 1)                        # a usual red, no free round
                self.assertNotIn("env_reason", doc["attempt_history"][-1])
                self.assertEqual(self.store.read("/requests") or {}, {})
                self.doCleanups()

    def test_only_exit_0_with_a_pass_line_for_each_suite_is_a_pass(self):
        sup, tree = self.start({"a": "green 2\n", "b": "green 2\n"})
        both = "PASS unit src/a.spec.ts\nPASS unit src/b.spec.ts\n"
        for run in ((None, both), (137, both + "Killed"), (1, both + "globalTeardown"), (0, "PASS unit src/a.spec.ts\n")):
            ok, detail, _left, _log = self.scripted(sup, tree, run)
            self.assertTrue(ok)
            self.assertIn("near tests: not complete: ", detail)
            self.assertNotIn("suites passed", detail)
            self.assertEqual(sup._near_passes, set())
        self.assertIn("2 suites passed", self.scripted(sup, tree, (0, both))[1])
        self.assertEqual(len(sup._near_passes), 1)

    def test_only_database_suites_and_a_gone_mongo_is_no_pass(self):
        sup, tree, _lease = self.leased(warm=False)
        (tree / BACKEND / "src/changed.spec.ts").write_text(NEEDS)
        wt.commit_all(tree, "all need it")
        ok, detail, _ = self.accept(sup, tree)
        self.assertTrue(ok)
        self.assertIn("not complete: 0 of 0", detail)
        self.assertEqual(sup._near_passes, set())

    def test_a_run_that_ends_early_excuses_no_other_suite(self):
        fail = {n: f"FAIL unit src/{n}.spec.ts\n  \u25cf broken\n" for n in "ab"}
        good = {n: f"PASS unit src/{n}.spec.ts\n" for n in "ab"}
        red = (1, fail["a"] + fail["b"])
        for name, runs in {
            "the repeat": [red, (None, fail["a"]), (1, fail["b"]), (0, good["a"] + good["b"])],
            "the base": [red, red, (None, good["a"]), (0, good["b"])],
        }.items():
            with self.subTest(name):
                ok, detail, left, _log = self.scripted(*self.start({"a": "red\n", "b": "red\n"}), *runs)
                self.assertEqual((ok, left), (False, []))
                self.assertIn("src/a.spec.ts, src/b.spec.ts", detail.splitlines()[0])
                self.doCleanups()

    def test_a_suite_without_an_answer_is_counted_and_named_in_the_log(self):
        fail = {n: f"FAIL unit src/{n}.spec.ts\n" for n in "ab"}
        red, none = (1, fail["a"] + fail["b"]), (None, "")
        sup, tree = self.start({"a": "red\n", "b": "red\n"})
        ok, detail, left, log = self.scripted(sup, tree, red, red, (None, "PASS unit src/a.spec.ts\n"), none)
        self.assertEqual((ok, left), (False, []))                           # a has its proof, b has no answer
        self.assertNotIn("b.spec.ts", detail)
        self.assertIn("1 red suites with no base answer", log)
        self.assertIn("no base answer: src/b.spec.ts", log)
        rt._NEAR_BASE.clear()
        ok, detail, left, log = self.scripted(sup, tree, red, none, none)
        self.assertEqual((ok, left), (True, []))
        self.assertIn("near tests: not complete: ", detail)
        self.assertIn("2 red suites with no repeat answer", detail)
        self.assertIn("no repeat answer: src/a.spec.ts, src/b.spec.ts", log)
        self.assertEqual(sup._near_passes, set())

    def test_one_red_run_of_the_base_excuses_nothing_near(self):
        fail, good = (1, "FAIL unit src/a.spec.ts\n"), (0, "PASS unit src/a.spec.ts\n")
        ok, detail, left, _log = self.scripted(*self.start({"a": "red\n"}), fail, fail, fail, good)
        self.assertEqual((ok, left), (False, []))

    def test_colour_codes_hide_no_result(self):
        fail = (1, "\x1b[0m\x1b[7m\x1b[1m\x1b[31m FAIL \x1b[39m\x1b[22m\x1b[27m\x1b[0m unit \x1b[2msrc/\x1b[22m\x1b[1ma.spec.ts\x1b[22m\n")
        ok, detail, left, _log = self.scripted(*self.start({"a": "red\n"}), fail, fail, (0, "\x1b[32mPASS\x1b[39m unit src/a.spec.ts\n"))
        self.assertEqual((ok, left), (False, []))
        self.assertTrue(detail.startswith("near tests failed (exit 1): src/a.spec.ts\n"))

    def test_many_red_suites_give_a_short_text(self):
        names = [f"s{n:03}" for n in range(60)]
        sup, tree = self.start({n: "red\n" for n in names}, base={n: "green\n" for n in names})
        ok, detail, _ = self.accept(sup, tree)
        self.assertFalse(ok)
        lines = detail.splitlines()
        self.assertLessEqual(len(lines), 200)
        self.assertTrue(lines[0].endswith("src/s009.spec.ts and 50 more"), lines[0])
        self.assertLessEqual(max(line.count(".spec.ts") for line in lines), 10)
        self.assertNotIn("s010", detail)

    def test_a_token_is_removed_and_a_long_path_stays(self):
        name = "a-long-name-of-a-suite-that-looks-like-a-token-to-a-pattern"
        token = "sk-ant-api03-FakeSecretTokenValue1234567890abcdef"
        run = "Zm9vYmFyYmF6cXV4Zm9vYmFyYmF6cXV4Zm9vYmFy"
        fail = (1, f"FAIL unit src/{name}.spec.ts\n  \u25cf case\n    Bearer {token}\n    {run}\n    {'x-' * 150}/y\n    at f ({name}.spec.ts:4:2)\n")
        ok, detail, _left, _log = self.scripted(*self.start({name: "red\n"}), fail, fail, (0, f"PASS unit src/{name}.spec.ts\n"))
        self.assertFalse(ok)
        self.assertNotIn("FakeSecret", detail)
        self.assertNotIn(run, detail)
        self.assertIn(f"\nFAIL src/{name}.spec.ts\n", detail)

    def test_a_suite_that_needs_a_missing_server_is_no_red(self):
        for reason in ("connect ECONNREFUSED 127.0.0.1:6379", "MongoServerSelectionError: x", "no disposable Redis: set both",
                       "S02 storage integration requires TANGRAM_MONGODB_URI"):
            with self.subTest(reason):
                fail = (1, f"FAIL unit src/a.spec.ts\n  \u25cf case\n    {reason}\n")
                sup, tree = self.start({"a": "red\n"})
                ok, detail, left, _log = self.scripted(sup, tree, fail, fail)       # one run at the base, no repeat
                self.assertEqual((ok, left), (True, []))
                self.assertIn("need a server that is not here: src/a.spec.ts", detail)
                self.assertEqual(sup._near_passes, set())
                self.doCleanups()

    def test_a_connection_error_that_the_base_does_not_have_is_a_red(self):
        fail = (1, "FAIL unit src/a.spec.ts\n  \u25cf case\n    connect ECONNREFUSED 127.0.0.1:6379\n")
        ok, _detail, left, _log = self.scripted(*self.start({"a": "red\n"}), fail, (0, "PASS unit src/a.spec.ts\n"), fail)
        self.assertEqual((ok, left), (False, []))

    def test_a_fence_that_hangs_before_its_start_is_an_infrastructure_fault(self):
        sup, tree = self.start({"changed": "green 2\n"}, timeout=2)
        with mock.patch("claude_mux_lite.sandbox.acceptance_argv",
                        return_value=["sh", "-c", "echo 'bwrap: slow'; sleep 30", "x"]):
            ok, detail, _ = self.accept(sup, tree)
        self.assertFalse(ok)
        self.assertEqual(sup_mod._infra_fault("acceptance", detail), "host check did not run")

    def test_mongo_that_comes_through_another_service_counts(self):
        sup, tree, lease = self.leased(warm=True)
        sup._task_update("a", services=["backend"])
        with self.runs() as seen:
            self.accept(sup, tree)
        self.assertEqual(seen[:2], [["changed"], ["db"]])
        self.assertEqual(sorted(sup.services.take_back.call_args.args[1]), ["mongo", "redis"])

    def test_the_importer_of_a_moved_file_runs(self):
        sup, tree = self.start({}, base={"old": "green\n"})
        wt.git(tree, "reset", "-q", "--hard", "main")
        wt.git(tree, "mv", f"{BACKEND}/src/x.ts", f"{BACKEND}/src/y.ts")
        wt.commit_all(tree, "move")
        with self.runs() as seen:
            self.accept(sup, tree)
        self.assertEqual(seen, [["old"]])

    def test_the_answer_of_the_base_without_mongo_is_not_used_with_mongo(self):
        sup, tree, lease = self.leased(warm=False)
        (tree / BACKEND / "src/changed.spec.ts").write_text("red\n")
        wt.commit_all(tree, "red")
        fail, good = (1, "FAIL unit src/changed.spec.ts\n"), (0, "PASS unit src/changed.spec.ts\n")
        self.assertTrue(self.scripted(sup, tree, fail, fail, fail, fail)[0])            # red at the base without Mongo
        sup.services.take_back.return_value = lease
        ok, _detail, left, _log = self.scripted(sup, tree, fail, (0, "PASS unit src/db.spec.ts\n"), fail, good)
        self.assertEqual((ok, left), (False, []))

    def test_a_red_acceptance_after_a_refreshed_pin_runs_no_near_suite(self):
        sup, tree = self.start({"changed": "red\n"})
        sup._run_acceptance_command = mock.Mock(side_effect=[(True, "exit 0"), (False, "exit 1\nred after the pin")])

        def refresh(*_a):
            if sup._run_acceptance_command.call_count == 1:
                (tree / "pin").write_text("new")
                wt.commit_all(tree, "pin")
            return True, []
        with self.runs() as seen, mock.patch.object(sup, "_run_registry_tests", refresh):
            ok, detail, _ = self.accept(sup, tree)
        self.assertEqual((ok, detail, seen), (False, "exit 1\nred after the pin", []))


def test_a_lease_takes_only_a_warm_container_and_asks_gate_for_nothing(tmp_path) -> None:
    gate, cfg = FakeGate(), _make_config()
    with mock.patch("jbi.services._busybox", return_value=Path("/bin/busybox")), mock.patch("jbi.services.Bridge"), \
            mock.patch("jbi.services.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="true\n", stderr="")):
        mgr = svc.ServiceManager(tmp_path / "run", run_id="r", gate=gate, socket_root=tmp_path / "s")
        try:
            lease = mgr.leases["t"] = mgr._new_lease("t")
            assert mgr.take_back("t", ["mongo"], config=cfg) is None and mgr.take_back("other", ["mongo"], config=cfg) is None
            warm = svc.Running(spec=cfg.services["mongo"], gate_id="g", log=tmp_path / "l", socket=tmp_path / "x",
                               uri="u", container="c")
            mgr._warm_pool["mongo"] = [(warm, 0.0)]
            assert mgr.take_back("t", ["mongo", "minio"], config=cfg) is lease
            assert lease.running == {"mongo": warm} and mgr._warm_pool == {} and gate.calls == []
        finally:
            mgr.leases.clear()
            mgr._jobs.clear()
