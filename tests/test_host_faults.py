"""A fence that does not start is a fault of the host, and an agent reaches no host shell (review of the tool fence, 2026-12-31)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import sandbox
from jbi import bootstrap, briefs, guards, lanes, models, registry_tests, rigor, service_hold, shim, supervisor, tool_fence, worktrees as wt
from tests.test_host_env import write
from tests.test_real_place import RealPlace
from tests.test_runtime import RunFixture, task

BACKEND = "tangram-backend/nest-backend"
WHY = "a check of the host did not run: the fence did not start: bwrap: no user namespace"
FAULT = "host check did not run"
LAST = rigor.PIPELINES["high"][-2].name            # each stage before the merge passed


class NoFence(RunFixture):
    def start(self, files, **kw):
        self.sup = self.make([{**task("a", owns=["*"]), **kw}], rigor="high", use_tmux=False)
        lock = mock.patch.object(registry_tests, "LOCK_FILE", self.run_dir / "registry.lock")
        lock.start()
        self.addCleanup(lock.stop)
        self.tree = wt.create_worktree(self.repo, "a", "main", self.run_dir / "worktrees")
        write(self.tree, files)
        self.head = wt.commit_all(self.tree, "reviewed work")
        self.sup._task_update("a", commit=self.head)
        bad = self.tmp / "bin/bwrap"
        write(self.tmp, {"bin/bwrap": "#!/bin/sh\necho 'bwrap: no user namespace' >&2; exit 1\n"})
        bad.chmod(0o755)
        return mock.patch.dict(os.environ, {"PATH": f"{bad.parent}:{os.environ['PATH']}"})

    def registry(self, test="exit 0\n"):
        write(self.repo, {".jbi/registry-tests.json": json.dumps({"groups": [
            {"cwd": BACKEND, "runner": "sh", "when": [BACKEND], "tests": ["t.sh"]}]})})
        return {f"{BACKEND}/t.sh": test}

    def doc(self):
        return self.store.read("/plan/tasks/a")

    def merge(self):
        """Run the task from its merge stage, and record each stage that starts."""
        self.sup._task_update("a", status="ready", resume_after=LAST)
        seen, real = [], self.sup._run_stage
        self.sup._run_stage = lambda t, stage, *a: seen.append(stage.name) or (
            real(t, stage, *a) if stage.role == "merge" else (False, "stopped by the test", "m"))
        self.sup._run_task("a")
        return seen

    def assert_deferred(self, faults=1, attempts=0):
        doc = self.doc()
        self.assertEqual((int(doc.get("attempts") or 0), doc["infra_faults"], doc["resume_after"], doc["commit"]),
                         (attempts, faults, LAST, self.head))
        self.assertGreater(doc["infra_retry_at"], time.time() + 30)
        self.assertEqual(doc["infra_history"][-1]["fault"], FAULT)

    def assert_waits(self, fence):
        with fence:
            self.assertEqual(self.merge(), ["merge"])
        self.assert_deferred()
        self.assertEqual(self.doc()["status"], "ready")
        self.assertIn(WHY, self.doc()["infra_history"][-1]["detail"])

    def test_a_reviewed_task_waits_for_a_script_and_keeps_its_attempt(self):
        self.assert_waits(self.start({f"{BACKEND}/src/a.ts": "a\n", f"{BACKEND}/scripts/e01-census.mjs": "\n"}))

    def test_a_reviewed_task_waits_for_the_registry_tests_and_keeps_its_attempt(self):
        fence = self.start({f"{BACKEND}/t.sh": "exit 0\n"})
        self.registry()
        self.assert_waits(fence)

    def test_the_usual_limit_opens_a_request(self):
        fence = self.start({f"{BACKEND}/src/a.ts": "a\n", f"{BACKEND}/scripts/e01-census.mjs": "\n"})
        self.sup._task_update("a", infra_faults=rigor.INFRA_FAULT_LIMIT - 1, attempts=2)
        with fence:
            self.merge()
        self.assert_deferred(rigor.INFRA_FAULT_LIMIT, 2)
        (request,) = self.store.read("/requests").values()
        self.assertEqual((self.doc()["status"], request["kind"], request["reason"]), ("request", "infrastructure", FAULT))

    def test_a_link_of_the_task_is_no_fault_of_the_host(self):
        self.start({f"{BACKEND}/src/a.ts": "a\n", f"{BACKEND}/scripts/e01-census.mjs": "\n"})
        (self.tree / "tangram-backend").rename(self.tmp / "away")
        (self.tree / "tangram-backend").symlink_to(self.tmp / "away")
        ok, notes = self.sup._run_host_pre_merge_checks("a", self.tree, "main")
        self.assertFalse(ok)
        self.assertIn("a link that leaves the worktree", notes[0])
        self.assertIsNone(supervisor._infra_fault("merge", notes[0]))

    def test_acceptance_does_not_pass_without_the_registry_tests(self):
        fence = self.start({f"{BACKEND}/t.sh": "exit 0\n"})
        self.registry()
        stage = rigor.stage("high", "acceptance")
        for green, want in ((True, WHY), (False, "exit 1\nred")):
            self.sup._run_acceptance_command = lambda *a: (green, "exit 0" if green else "exit 1\nred")
            with fence:
                self.assertEqual(self.sup._run_stage(self.doc(), stage, "high", self.tree, [])[:2], (False, want))
        self.assertEqual(supervisor._infra_fault("acceptance", WHY), FAULT)
        self.assertIsNone(supervisor._infra_fault("acceptance", "exit 1\n" + WHY), "a test printed the words")
        self.assertIsNone(supervisor._infra_fault("implement", WHY), "an agent wrote the words")

    def test_the_acceptance_command_waits_for_the_fence(self):
        real, away = sandbox.shutil.which, lambda n, **k: None if n == "bwrap" else real(n, **k)
        for name in ("broken", "missing"):
            with self.subTest(name):
                fence = self.start({"x.txt": "a\n"}) if name == "broken" else mock.patch.object(sandbox.shutil, "which", away)
                self.sup._task_update("a", acceptance="true", status="ready", resume_after="implement", infra_faults=None)
                seen, run = [], self.sup._run_stage
                with fence, mock.patch.object(self.sup, "_run_stage", lambda t, stage, *a: seen.append(stage.name) or run(t, stage, *a)):
                    self.sup._run_task("a")
                doc = self.doc()
                self.assertEqual((seen, doc["status"], int(doc.get("attempts") or 0), doc["infra_faults"], doc["resume_after"]),
                                 (["acceptance"], "ready", 0, 1, "implement"))
                self.assertEqual(doc["infra_history"][-1]["fault"], FAULT)

    def test_an_acceptance_that_prints_the_words_of_the_fence_is_red(self):
        self.start({"x.txt": "a\n"})
        self.sup._task_update("a", acceptance="echo 'bwrap: no user namespace'; exit 1")
        ok, detail = self.sup._run_acceptance_command(self.doc(), self.tree)
        self.assertEqual((ok, detail.splitlines()[0]), (False, "exit 1"))

    def moved_base(self):
        """The first sync of the merge step brings a commit. Returns the heads that acceptance tested, and the CI adapter."""
        moved, tested, syncs = [], [], []

        def sync(tid, tree, base):
            syncs.append(tid)
            if len(syncs) == 2:                         # the task loop makes the sync before it
                write(tree, {"base.txt": "b\n"})
                moved.append(wt.commit_all(tree, "sync"))
            return True, []
        self.sup._sync_with_origin_base = sync
        self.sup._task_update("a", acceptance="true")
        self.sup._run_acceptance_command = lambda t, tree: tested.append(wt.head(tree, "HEAD")) or self.answers.pop(0)
        self.sup._merge_retry_backoffs = ()
        self.sup.ci_adapter = mock.Mock()
        self.sup.ci_adapter.handover.side_effect = RuntimeError("the test ends here")
        return moved, tested, self.sup.ci_adapter.handover

    def test_a_head_that_the_sync_moved_is_tested_after_the_wait(self):
        fence = self.start({f"{BACKEND}/src/a.ts": "a\n", f"{BACKEND}/scripts/e01-census.mjs": "\n"})
        self.answers = [(False, WHY), (True, "exit 0")]
        moved, tested, handover = self.moved_base()
        with fence:
            self.merge()                                # the pre-merge checks do not run
        self.assertEqual((tested, handover.called, self.doc()["infra_faults"]), ([], False, 1))
        self.merge()                                    # now the fence of acceptance does not start
        self.assertEqual((tested, handover.called, self.doc()["infra_faults"]), (moved, False, 2))
        self.merge()
        self.assertEqual((tested, handover.called), (moved * 2, True))
        self.assertFalse(self.doc().get("acceptance_owed"))

    def test_an_acceptance_fault_after_the_sync_keeps_the_debt(self):
        self.start({"x.txt": "a\n"})
        self.answers = [(False, WHY), (True, "exit 0")]
        moved, tested, handover = self.moved_base()
        self.merge()
        self.assertEqual((tested, handover.called), (moved, False))
        self.merge()
        self.assertEqual((tested, handover.called), (moved * 2, True))

    def test_a_solved_conflict_keeps_its_merge_and_the_debt(self):
        fence = self.start({"x.txt": "ours\n"})
        write(self.repo, {"x.txt": "theirs\n"})
        theirs = wt.commit_all(self.repo, "theirs")
        self.sup._task_update("a", acceptance="true")
        self.sup._task_lease("a", self.tree)
        self.sup._agent_stage = lambda *a, **k: write(self.tree, {"x.txt": "both\n"}) or (True, "", "m")
        wt.start_merge_no_commit(self.tree, theirs)
        with fence:
            ok, notes = self.sup._run_conflict_resolver_subagent("a", self.tree, ["x.txt"], theirs, "merge_conflict")
        self.assertEqual((ok, len(notes), notes[0].startswith(WHY)), (False, 1, True), notes)
        self.assertEqual(wt.git(self.tree, "show", "HEAD:x.txt").strip(), "both")
        self.assertTrue(self.doc()["acceptance_owed"])

    def waits_after_a_solved_conflict(self, why):
        self.start({"x.txt": "ours\n"})
        write(self.repo, {"x.txt": "theirs\n"})
        theirs = wt.commit_all(self.repo, "theirs")
        self.sup._task_update("a", acceptance="true", resume_after="implement", status="ready")
        self.sup._task_lease("a", self.tree)
        self.sup._agent_stage = lambda *a, **k: write(self.tree, {"x.txt": "both\n"}) or (True, "", "m")
        solved, tested = [], []

        def sync(tid, tree, base):
            if solved:
                return True, []
            wt.start_merge_no_commit(tree, theirs)
            solved.append(self.sup._run_conflict_resolver_subagent(tid, tree, ["x.txt"], theirs, "merge_conflict"))
            return solved[0]

        def acceptance(task, tree):
            tested.append(wt.head(tree, "HEAD"))
            self.sup._gate_deferred["a"] = why              # as the real wait for GATE ends
            return False, f"exit 1\nwaiting for GATE capacity: {why}"
        self.sup._sync_with_origin_base, self.sup._run_acceptance_command = sync, acceptance
        seen, real = [], self.sup._run_stage
        self.sup._run_stage = lambda t, stage, *a: seen.append(stage.name) or real(t, stage, *a)
        self.sup._run_task("a")
        doc = self.doc()
        self.assertEqual(solved, [(True, [])])
        self.assertEqual(wt.git(self.repo, "show", doc["commit"] + ":x.txt").strip(), "both")
        self.assertEqual((seen, doc["status"], doc["resume_after"]), (["acceptance"], "ready", "implement"))
        self.assertFalse(doc.get("findings") or doc.get("attempts"))
        self.assertEqual(tested, [doc["commit"]] * 2)
        self.assertEqual(self.sup._gate_deferred, {})

    def test_a_solved_conflict_that_waits_for_gate_gives_no_finding_and_no_second_implement_stage(self):
        self.waits_after_a_solved_conflict("GATE refused: no room")

    def test_a_solved_conflict_that_waits_for_the_end_of_a_hold_does_the_same(self):
        self.waits_after_a_solved_conflict(service_hold.MARK + "12:00: speed test (hold by probe)")

    def test_an_old_mark_of_gate_does_not_drop_the_result_of_the_next_stage(self):
        self.start({"x.txt": "a\n"})
        self.sup._gate_deferred["a"] = "full"
        self.sup._run_acceptance_command = lambda *a: (True, "exit 0")
        ok, _detail, _model = self.sup._run_stage(self.doc(), rigor.stage("high", "acceptance"), "high", self.tree, [])
        self.assertTrue(ok)
        self.assertEqual(self.sup._gate_deferred, {})

    def test_only_a_red_result_with_the_words_of_bwrap_asks_for_a_probe(self):
        probe = mock.Mock(return_value=shim.CompletedResult(1, "bwrap: no"))
        for code, text in ((0, "bwrap: x"), (1, "red"), (1, "red\nbwrap: x")):
            tool_fence.require_start(shim.CompletedResult(code, text), probe)
        probe.assert_not_called()
        with self.assertRaises(tool_fence.FenceError):
            tool_fence.require_start(shim.CompletedResult(1, "bwrap: x"), probe)

    def test_a_sync_with_a_host_fault_waits_and_starts_no_model(self):
        self.start({"x.txt": "a\n"})
        self.sup._sync_with_origin_base = lambda *a: (False, [WHY])
        self.assertEqual(self.merge(), [])
        self.assert_deferred()

    def bwrap(self, text):
        """A `bwrap` that starts nothing."""
        path = self.tmp / "bin/bwrap"
        write(self.tmp, {"bin/bwrap": text})
        path.chmod(0o755)
        return mock.patch.dict(os.environ, {"PATH": f"{path.parent}:{os.environ['PATH']}"})

    def test_the_start_mark_decides_for_each_caller(self):
        self.start({f"{BACKEND}/t.sh": "exit 0\n"})
        self.registry()
        self.sup._task_update("a", acceptance="true")
        for name, text in {"no words": "#!/bin/sh\nexit 1\n", "other words": "#!/bin/sh\necho setup failed; exit 1\n",
                           "green": "#!/bin/sh\nexit 0\n", "OSError": "no program"}.items():
            with self.subTest(name), self.bwrap(text):
                self.assertTrue(self.sup._run_acceptance_command(self.doc(), self.tree)[1].startswith(supervisor.HOST_CHECK_FAULT))
                ok, notes = self.sup._run_registry_tests("a", self.tree, "main")
                self.assertEqual((ok, notes[0].startswith(supervisor.HOST_CHECK_FAULT)), (False, True), notes)
                write(self.tree, {".jbi/commands.json": json.dumps({"build": "true", "lint": "true"})})
                for ok, said in (bootstrap.check(self.tree), (lambda r: (r.ok, r.notes[0]))(lanes.run_checks(("build",), self.tree))):
                    self.assertFalse(ok)
                    self.assertTrue(said.startswith("build did not run: the fence did not start: "), said)

    def test_no_output_of_a_command_looks_like_a_fence_that_did_not_start(self):
        words = "echo 'bash: line 1: x' >&2; echo 'bwrap: x' >&2; exit "
        for code in (126, 127, 143):
            with self.subTest(code):
                self.start({f"{BACKEND}/t.sh": words + f"{code}\n", f"{BACKEND}/src/a.ts": "a\n", f"{BACKEND}/scripts/e01-census.mjs":
                            f"process.stderr.write('bash: line 1: x\\n'); process.exit({code});\n"})
                self.sup._run_registry_tests = lambda *a: (True, [])
                ok, notes = self.sup._run_host_pre_merge_checks("a", self.tree, "main")
                self.assertEqual((ok, supervisor._infra_fault("merge", "\n".join(notes))), (False, None), notes)
                self.assertIn("e01-census.mjs failed", notes[0])
                del self.sup._run_registry_tests
                self.registry()
                notes = self.sup._run_registry_tests("a", self.tree, "main")[1]
                self.assertIn(f"(exit {code})", notes[0])
                self.sup._task_update("a", acceptance=words + str(code))
                self.assertEqual(self.sup._run_acceptance_command(self.doc(), self.tree)[1].splitlines()[0], f"exit {code}")
                seen = tool_fence.run(["bash", "-c", "ls -l /proc/self/fd | grep -c pipe"], self.tree, cwd=self.tree,
                                      env=wt._host_env(), timeout=20)
                self.assertEqual(seen.stdout, "2\n", "the tool sees the pipe of the mark")
                got = tool_fence.run(["bash", "-c", words + str(code)], self.tree, cwd=self.tree, env=wt._host_env(), timeout=20)
                self.assertEqual(got.returncode if code < 128 else 128 - got.returncode, code)
                self.doCleanups()
                self.setUp()

    def test_a_diagnosis_waits_for_the_registry_tests(self):
        fence = self.start({f"{BACKEND}/t.sh": "exit 0\n"})
        self.registry()
        self.sup._agent_stage = mock.Mock(side_effect=AssertionError("a model started"))
        with fence:
            self.sup._diagnose("a", self.doc(), self.tree)
        self.assertEqual((self.doc()["infra_history"][-1]["stage"], self.doc()["infra_history"][-1]["fault"]),
                         (rigor.DIAGNOSIS.name, FAULT))

    def test_a_missing_bwrap_is_the_same_fault(self):
        self.start({f"{BACKEND}/t.sh": "exit 0\n"})
        self.registry()
        real = sandbox.shutil.which
        with mock.patch.object(sandbox.shutil, "which", lambda n, **k: None if n == "bwrap" else real(n, **k)):
            ok, notes = self.sup._run_registry_tests("a", self.tree, "main")
        self.assertEqual((ok, supervisor._infra_fault("merge", notes[0])), (False, FAULT))

    def test_a_test_that_prints_the_words_of_the_fence_is_red(self):
        self.start({f"{BACKEND}/t.sh": "echo 'bwrap: no user namespace'; echo 'FAIL t.sh'; exit 1\n"})
        self.registry()
        ok, notes = self.sup._run_registry_tests("a", self.tree, "main")
        self.assertFalse(ok)
        self.assertTrue(notes[0].startswith("registry tests failed (exit 1)"), notes)


class Bootstrap(RunFixture):
    def test_the_check_gets_the_home_folders_of_the_operator(self):
        sup = self.make([task("a")], use_tmux=False)
        sup.services_config = SimpleNamespace(home_allow=(".tools",))
        sup.run_session = lambda *a, **k: None
        with mock.patch.object(bootstrap, "check", return_value=(True, "ok")) as check, \
             mock.patch.object(models, "select", return_value=models.Choice("simulator", "sim", "S")), \
             mock.patch.object(bootstrap, "render_brief", return_value="x"), \
             mock.patch.object(self.hooks, "bootstrap_finished", create=True):
            sup._bootstrap()
        self.assertEqual(check.call_args.kwargs["home_allow"], (".tools",))


class Implementer(RunFixture):
    def test_the_words_of_an_implementer_are_no_review_state(self):
        sup = self.make([task("a")], use_tmux=False)
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        said, runs = "review not done: the PASS names commit 1234567", []

        def session(tid, stage, *a, **k):
            runs.append(stage)
            path = briefs.receipt_path(sup.run_dir, "a", stage, 0)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"BRIEF a | {wt.head(tree, 'HEAD')} | FAIL\n{said}\n")
            return SimpleNamespace(status={"exit_code": 0}, sid="s")
        sup.run_session = session
        sup._select_with_slot = lambda *a, **k: (models.Choice("glm", "glm-5-4", "S"), mock.Mock())
        ok, detail, _ = sup._agent_stage(self.store.read("/plan/tasks/a"), rigor.Stage("implement", "implement", "i"), tree, [])
        self.assertEqual((ok, detail, runs), (False, said, ["implement"]))
        self.assertIsNone(supervisor._infra_fault("implement", detail))
        self.assertIsNone(supervisor._infra_fault("implement", " " + detail + " (exit 1)"))
        self.assertEqual(supervisor._infra_fault("review", detail), "review outage")


class Commands(unittest.TestCase):
    """`.jbi/commands.json`: the bootstrap agent writes it, and a task can change it."""

    def setUp(self):
        self.top = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.repo, self.host = self.top / "repo", self.top / "host"
        self.host.mkdir()
        write(self.repo, {"a.txt": "a\n"})
        wt.init_repo(self.repo)
        wt.commit_all(self.repo, "base")

    def results(self, line, **kw):
        write(self.repo, {".jbi/commands.json": json.dumps({"build": line, "lint": "true"})})
        ok, detail = bootstrap.check(self.repo, **kw)
        lane = lanes.run_checks(("build",), self.repo)
        return [(ok, detail), (lane.ok, lane.notes[-1])]

    def test_a_command_writes_only_in_the_repository(self):
        self.assertEqual([ok for ok, _ in self.results(f"echo x > built; echo x > {self.host}/ran; true")], [True, True])
        self.assertTrue((self.repo / "built").is_file())
        self.assertEqual(list(self.host.iterdir()), [])

    def test_a_command_does_not_change_the_git_folder(self):
        before = (self.repo / ".git/config").read_text()
        self.assertEqual([ok for ok, _ in self.results("git log -1 && echo '[core]' >> .git/config")], [False, False])
        self.assertEqual((self.repo / ".git/config").read_text(), before)

    def test_a_command_does_not_start_after_the_end_of_jbi(self):
        code = ("import sys, json; from pathlib import Path; from jbi import lanes; print('r', flush=True); "
                "lanes.run_checks(('build',), Path(sys.argv[1]))")
        write(self.repo, {".jbi/commands.json": json.dumps({"build": "echo x >> ran; sleep 3; echo x >> late"})})
        for delay in (0.02, 0.03, 0.04):                # the time in which bwrap makes its mounts
            for _ in range(3):
                jbi = subprocess.Popen([sys.executable, "-c", code, str(self.repo)], stdout=subprocess.PIPE,
                                       cwd=Path(__file__).resolve().parents[1])
                jbi.stdout.readline()
                time.sleep(delay)
                jbi.kill()
                jbi.communicate()
        time.sleep(4)
        self.assertFalse((self.repo / "late").exists(), "a command outlived JBI")

    def test_a_command_sees_nothing_of_the_pipe(self):
        see = "test -z \"$JBI_LIFE_FD\" && test \"$(ls /proc/self/fd | wc -l)\" = \"$(ls /proc/self/fd < /dev/null | wc -l)\" && ls -l /proc/$$/fd | grep -c pipe > pipes"
        self.assertEqual([ok for ok, _ in self.results(see)], [True, True])
        self.assertEqual((self.repo / "pipes").read_text(), "2\n", "stdout and stderr only")

    def test_both_runners_give_the_pipe_and_leave_no_descriptor_open(self):
        for module in (bootstrap, lanes):
            with mock.patch.object(module, "run_command", return_value=shim.CompletedResult(0, "")) as run:
                self.results("true")
            self.assertTrue(run.called and all(c.kwargs["life"] for c in run.call_args_list), module.__name__)
        shim.run_command("true", cwd=self.repo, env=dict(os.environ), timeout=20, life=True)
        before = sorted(os.listdir("/proc/self/fd"))
        self.assertEqual(shim.run_command("true", cwd=self.repo, env=dict(os.environ), timeout=20, life=True).returncode, 0)
        self.assertEqual(shim.run_command(["/no/such"], cwd=self.repo, env={}, timeout=20, life=True).returncode, 127)
        self.assertEqual(sorted(os.listdir("/proc/self/fd")), before)

    def test_a_fence_without_its_pipes_starts_nothing(self):
        argv = tool_fence.shell("echo x > ran", self.repo)
        seen, mark = os.pipe()
        gone, dead = os.pipe()
        os.close(gone)
        self.addCleanup(lambda: [os.close(fd) for fd in (seen, mark, dead)])
        for name, fd, given in (("no name", None, ()), ("closed", mark, ()), ("JBI is gone", dead, (dead,)), ("good", mark, (mark,))):
            with self.subTest(name):
                env = {**wt._host_env(), **({"JBI_LIFE_FD": str(fd)} if fd else {})}
                done = subprocess.run(argv, env=env, pass_fds=given, cwd=self.repo, capture_output=True, timeout=20)
                works = name == "good"
                self.assertEqual((done.returncode == 0, (self.repo / "ran").exists()), (works, works))

    def test_a_process_that_keeps_the_pipe_blocks_nothing(self):
        began = time.monotonic()
        got = shim.run_command("setsid sleep 6 >/dev/null 2>&1 & sleep 0.5", cwd=self.repo, env=dict(os.environ), timeout=20, life=True)
        self.assertEqual((got.returncode, got.started), (0, False))
        self.assertLess(time.monotonic() - began, 4)

    def test_a_red_bootstrap_check_names_the_limits_of_the_fence(self):
        (_, red), _ = self.results("echo why; exit 3")
        self.assertEqual(red, f"build exited 3: why\n{bootstrap.FENCE_LIMITS}")
        for word in ("no network", "HOME", "read-only Git folder"):
            self.assertIn(word, bootstrap.FENCE_LIMITS)
        with mock.patch.object(bootstrap, "CHECK_TIMEOUT", 1):
            self.assertIn(bootstrap.FENCE_LIMITS, self.results("sleep 5")[0][1])
        self.assertNotIn(bootstrap.FENCE_LIMITS, self.results("true")[0][1])

    def test_no_fence_is_no_run_and_a_clear_text(self):
        with mock.patch.object(sandbox.shutil, "which", lambda *_a, **_k: None):
            for ok, detail in self.results("echo x > built"):
                self.assertFalse(ok)
                self.assertIn("build did not run: the fence did not start: bwrap is required", detail)
        self.assertFalse((self.repo / "built").exists())

    def test_the_bootstrap_shows_the_home_folders_that_the_operator_allows(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path.home(), prefix=".jbi-fence-test-")))
        write(home, {"tool.txt": "x"})
        line = f"test -f {home}/tool.txt"
        self.assertEqual([ok for ok, _ in self.results(line, home_allow=[home.name])], [True, False])

    def test_the_conflict_search_runs_no_command_of_a_forged_git_file(self):
        tree = wt.create_worktree(self.repo, "t", "main", self.top / "trees")
        write(tree, {"a.txt": "<<<<<<< a\nx\n=======\ny\n>>>>>>> b\n"})
        wt.commit_all(tree, "conflict")
        forged = tree / ".forged"
        subprocess.run(["git", "init", "-q", "--bare", str(forged)], check=True)
        (forged / "config").write_text(f"[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tfsmonitor = echo x > {self.host}/ran;\n")
        find = supervisor.Supervisor._unresolved_conflict_files
        self.assertEqual(find(tree), ["a.txt"])
        pinned = wt.pin_git_metadata(tree, self.repo)
        self.addCleanup(wt._RUNTIME_GIT.pop, tree, None)
        (tree / ".git").write_text(f"gitdir: {forged}\n")
        self.assertEqual(find(tree), ["a.txt"], "the registered Git folder decides")
        self.assertTrue(pinned)
        wt._RUNTIME_GIT.pop(tree)
        find(tree)
        self.assertEqual(list(self.host.iterdir()), [])


class Places(RealPlace):
    def test_a_folder_that_moves_during_the_reformat_check_opens_no_unowned_file(self):
        old = "".join(f"let a{i} = {i}; let b{i} = {i};\nplain{i}();\n" for i in range(60))
        write(self.tree, {"mine/x/a.ts": old})
        base = wt.commit_all(self.tree, "old")
        for target, rules in (("audit", {}), ("ro", {"reads": ["ro/"]}), ("node_modules", {}), ("mine/z", {})):
            with self.subTest(target):
                write(self.tree, {f"{target}/a.ts": "kept\n", "mine/x/a.ts": old.replace("; ", ";\n") + "let c = 1;\n"})
                write(self.deps, {"node_modules/.bin/prettier": f"""#!/usr/bin/env python3
import os, pathlib, sys
n = pathlib.Path({str(self.tree / 'count')!r}); n.write_text(n.read_text() + "x" if n.exists() else "x")
sys.stdout.write(sys.stdin.read().replace("; ", ";\\n"))
if len(n.read_text()) == 3: os.rename({str(self.tree / 'mine/x')!r}, {str(self.tree / 'mine/y')!r}); os.symlink({str(self.tree / target)!r}, {str(self.tree / 'mine/x')!r})
"""})
                got = guards.undo_reformatting(self.tree, base, ["mine/"], source_root=self.deps, **rules)
                owned = target == "mine/z"
                self.assertEqual((got, (self.tree / target / "a.ts").read_text() == "kept\n"),
                                 (["mine/x/a.ts"], False) if owned else ([], True))
                (self.tree / "mine/x").unlink()
                (self.tree / "mine/y").rename(self.tree / "mine/x")
                (self.tree / "count").unlink()

    def test_no_generated_or_git_folder_is_formatted(self):
        for folder in ("node_modules/p", "pkg/dist", ".git/x"):
            write(self.tree, {f"{folder}/a.ts": "a\n"})
            self.assertEqual(self.fix(f"{folder}/a.ts"), [], folder)
            self.assertEqual((self.tree / folder / "a.ts").read_text(), "a\n")
        (self.tree / "src").symlink_to(self.tree / "pkg/dist")
        self.assertEqual(self.fix("src/a.ts"), [])
        write(self.tree, {"distant/a.ts": "a\n"})
        self.assertEqual(self.fix("distant/a.ts"), ["distant/a.ts"])

    def test_the_given_name_and_the_real_place_must_both_pass(self):
        write(self.tree, {"audit/tracked.ts": "old\n", "scripts/a.ts": "a\n", "mine/new/tracked.ts": "new\n", "mine/new/b.ts": "b\n"})
        wt.git(self.tree, "add", "audit/tracked.ts")
        wt.git(self.tree, "commit", "-qm", "tracked")
        write(self.tree, {"pkg/tsconfig.json": "// a comment, so a check of the JSON does not put the file back\n{}\n"})
        self.assertEqual(self.fix("pkg/tsconfig.json"), [])
        (self.tree / "other").symlink_to("mine/new")
        self.assertEqual(self.fix("other/b.ts", owns=["mine/"]), [], "the name is not owned")
        (self.tree / "audit").rename(self.top / "away")
        (self.tree / "audit").symlink_to("mine/new")
        self.assertEqual(self.fix("audit/tracked.ts"), [], "HEAD has a file with this name")

    def test_a_source_root_that_holds_the_worktree_gives_no_tsc(self):
        write(self.top, {"node_modules/.bin/tsc": "#!/bin/sh\n"})
        (self.top / "node_modules/.bin/tsc").chmod(0o755)
        self.assertIsNone(wt._find_tsc_executable(self.tree, self.tree / "pkg", self.top))

    def test_a_relative_git_record_opens_the_repository(self):
        tree = wt.create_worktree(self.tree, "rel", "main", self.top / "trees")
        own = Path((tree / ".git").read_text().split(":", 1)[1].strip())
        (tree / ".git").write_text(f"gitdir: {os.path.relpath(own, tree)}\n")
        (own / "gitdir").write_text(os.path.relpath(tree / ".git", own) + "\n")
        self.assertEqual(sandbox._registered_git_dirs(tree), [own, self.tree / ".git"])
        got = tool_fence.run(["git", "log", "-1", "--format=%s"], tree, cwd=tree, env=wt._host_env(), timeout=20)
        self.assertEqual(got.stdout, "base\n")


del RealPlace, RunFixture

if __name__ == "__main__":
    sys.exit(unittest.main())
