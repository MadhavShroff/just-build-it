"""Row G (2026-11-30): the agent fence allows the task's OWN acceptance command, verbatim.

Only that exact command skips the interpreter script-file refusal. Every other fence check still runs on it."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import __main__ as lite_main
from claude_mux_lite import harness as H
from claude_mux_lite import mcp_tools
from claude_mux_lite.harness import BashGuard
from tests.test_claude_mux_lite import Base, Script, reply, text

R01 = "node --import tsx --test scripts/v1-launch/r01-check.test.ts"
SCRIPT_REFUSAL = "interpreter script files cannot be checked; use shell commands"


class AcceptanceBase(Base):
    def setUp(self):
        super().setUp()
        (self.repo / "scripts" / "v1-launch").mkdir(parents=True)
        (self.repo / "scripts" / "v1-launch" / "r01-check.test.ts").write_text("export {};\n")
        (self.repo / "scripts" / "v1-launch" / "other.test.ts").write_text("export {};\n")

    def accepting(self, acceptance: str | None = R01) -> BashGuard:
        return self.guard(acceptance=acceptance)


class TheOwnAcceptanceCommandPasses(AcceptanceBase):
    def test_the_r01_b5_command_verbatim_passes_when_it_is_the_acceptance(self):
        self.assertIsNone(self.accepting().check(R01))

    def test_only_outer_spaces_and_tabs_are_stripped(self):
        # Verifier F1 (2026-11-30): the match compares the exact text bash runs; inner whitespace is
        # never collapsed, because bash keeps a CR, VT, FF or Unicode space inside a word.
        guard = self.accepting("  " + R01 + "\t")
        self.assertIsNone(guard.check(R01))
        self.assertIsNone(guard.check(" " + R01 + "  "))
        self.assertEqual(guard.check(R01.replace(" ", "  ", 1)), SCRIPT_REFUSAL)

    def test_a_control_byte_or_unicode_space_never_matches(self):
        # The agent can create `r01-check.test.ts\r`; bash would run it for `<acceptance>\r`.
        (self.repo / "scripts" / "v1-launch" / "r01-check.test.ts\r").write_text("export {};\n")
        guard = self.accepting()
        for text in (R01 + "\r", R01.replace(" ", "\r", 1), R01 + "\x0b", R01 + "\x0c", R01 + "\x00"):
            with self.subTest(text=repr(text)):
                self.assertIsNotNone(guard.check(text))
        # A Unicode space never matches the acceptance. (The guard as a whole lets `node\u00a0--import`
        # through at a0e96ef too, as one unknown command word that bash cannot find; that is not this fix.)
        from claude_mux_lite.harness import normalize_acceptance
        for text in (R01.replace(" ", "\u00a0", 1), R01.replace(" ", "\u2009", 1)):
            with self.subTest(text=repr(text)):
                self.assertNotEqual(normalize_acceptance(text), guard.acceptance)
        self.assertEqual(self.accepting(R01 + "\r").acceptance, "")    # a stored acceptance with CR never matches

    def test_the_same_command_is_refused_with_no_acceptance(self):
        self.assertEqual(self.guard().check(R01), SCRIPT_REFUSAL)
        self.assertEqual(self.accepting(None).check(R01), SCRIPT_REFUSAL)
        self.assertEqual(self.accepting("   ").check(R01), SCRIPT_REFUSAL)

    def test_the_same_command_is_refused_when_the_acceptance_differs(self):
        guard = self.accepting("node --import tsx --test scripts/v1-launch/other.test.ts")
        self.assertEqual(guard.check(R01), SCRIPT_REFUSAL)


class VariantsStayRefused(AcceptanceBase):
    VARIANTS = (
        R01 + " --watch",
        R01 + " scripts/v1-launch/other.test.ts",
        "node --import tsx --test scripts/v1-launch/other.test.ts",
        "node --import ./evil.mjs --test scripts/v1-launch/r01-check.test.ts",
        R01 + "; rm -rf x",
        R01 + " | sh",
        R01 + " && node evil.js",
        "NODE_OPTIONS=--require=./x.js " + R01,
        R01 + " > out.txt",
        R01 + " > src/out.txt",
        "node scripts/v1-launch/r01-check.test.ts",
        "node --test scripts/v1-launch/r01-check.test.ts",
        "python3 scripts/v1-launch/r01-check.test.ts",
        "node --import tsx --test scripts/v1-launch/r01-check.test.ts\nnode evil.js",
        "node --import tsx --test 'scripts/v1-launch/r01-check.test.ts'x",
    )

    def test_every_variant_of_the_acceptance_is_refused(self):
        guard = self.accepting()
        for command in self.VARIANTS:
            self.assertIsNotNone(guard.check(command), command)

    def test_a_nested_shell_string_never_matches(self):
        guard = self.accepting()
        for command in (f"bash -c '{R01}'", f"sh -c \"{R01}\""):
            self.assertIsNotNone(guard.check(command), command)

    def test_a_split_by_newline_does_not_match_a_spaced_acceptance(self):
        # Normalised text is equal; the tokens differ (a newline separates two commands).
        guard = self.accepting("node --test scripts/v1-launch/r01-check.test.ts node evil.js")
        self.assertIsNotNone(guard.check("node --test scripts/v1-launch/r01-check.test.ts\nnode evil.js"))

    def test_other_interpreter_forms_stay_refused(self):
        guard = self.accepting()
        for command in ("node evil.js", "node --test x.test.js", "python3 src/a.py", "node -e 'x'",
                        "python3 -c 'print(1)'", "node -", "NODE_OPTIONS=--require=x node -v",
                        "perl src/a.pl", "ruby src/a.rb"):
            self.assertIsNotNone(guard.check(command), command)


class AChainIsAllowedWholeOrByExactPart(AcceptanceBase):
    """Main, 2026-11-30 (L01-B7): each exact part of a plain `&&`/`||`/`;` acceptance passes alone;
    no part with other text, and no new chain, passes."""
    CHAIN = ("node --import tsx --test scripts/v1-launch/r01-check.test.ts && "
             "node --import tsx --test scripts/v1-launch/other.test.ts")
    L01 = ("yarn --cwd tangram-backend/nest-backend jest --config test/jest-l01.json --runInBand && "
           "node --import tsx scripts/v1-launch/check-l01-library.ts --help")

    def test_the_whole_chain_verbatim_passes(self):
        self.assertIsNone(self.accepting(self.CHAIN).check(self.CHAIN))

    def test_each_exact_part_passes_alone(self):
        guard = self.accepting(self.CHAIN)
        self.assertIsNone(guard.check(R01))
        self.assertIsNone(guard.check("node --import tsx --test scripts/v1-launch/other.test.ts"))

    def test_the_l01_b7_node_part_passes_alone(self):
        (self.repo / "scripts" / "v1-launch" / "check-l01-library.ts").write_text("export {};\n")
        guard = self.accepting(self.L01)
        self.assertIsNone(guard.check("node --import tsx scripts/v1-launch/check-l01-library.ts --help"))
        self.assertEqual(self.accepting(R01).check("node --import tsx scripts/v1-launch/check-l01-library.ts --help"),
                         SCRIPT_REFUSAL)

    def test_a_part_with_other_text_or_a_new_chain_is_refused(self):
        guard = self.accepting(self.CHAIN)
        for command in (R01 + " && node evil.js", "node evil.js && " + R01, R01 + " --watch",
                        self.CHAIN + " && node evil.js", self.CHAIN.replace("&&", ";"),
                        self.CHAIN.replace("&&", "||"), R01 + "\r",
                        "node --import tsx --test scripts/v1-launch/other.test.ts && " + R01):
            with self.subTest(command=command):
                self.assertIsNotNone(guard.check(command))

    def test_a_pipe_or_a_quoted_separator_gives_no_parts(self):
        from claude_mux_lite.harness import acceptance_parts
        self.assertEqual(list(acceptance_parts("node a.ts | node b.ts")), ["node a.ts | node b.ts"])
        self.assertEqual(list(acceptance_parts("echo 'a && b' && node x.ts")), ["echo 'a && b' && node x.ts"])
        self.assertEqual(list(acceptance_parts("(node a.ts) && node b.ts")), ["(node a.ts) && node b.ts"])

    def test_a_chain_with_a_state_change_writer_or_redirect_gives_no_parts(self):
        """Verifier P1: a later part needs the state an earlier part sets, so it never runs alone."""
        from claude_mux_lite.harness import acceptance_parts
        for chain in ("cd sub && node b.ts", "export X=1 && node b.ts", "X=1 && node b.ts",
                      "source env.sh && node b.ts", ". env.sh; node b.ts", "set -e; node b.ts",
                      "cp x.ts b.ts && node b.ts", "node a.ts > out.txt && node b.ts",
                      "node a.ts && cd sub", "pushd sub && node b.ts"):
            with self.subTest(chain=chain):
                self.assertEqual(list(acceptance_parts(chain)), [chain])
                self.assertIsNotNone(self.accepting(chain).check("node b.ts"))

    def test_an_env_prefix_on_a_command_is_not_a_state_change(self):
        from claude_mux_lite.harness import acceptance_parts
        chain = "CI=1 node a.ts && node b.ts"
        self.assertEqual(list(acceptance_parts(chain)), [chain, "CI=1 node a.ts", "node b.ts"])


class AgentWrappersAroundTheAcceptance(AcceptanceBase):
    """Main sb 29526 (R01-B5 attempt 47, ledger 57): agents add `cd <worktree> &&`, `2>&1` and a pipe
    into tail, head or grep. Those wrappers pass; any other wrapper is refused."""
    L01 = AChainIsAllowedWholeOrByExactPart.L01
    NODE = "node --import tsx scripts/v1-launch/check-l01-library.ts --help"

    def test_main_reported_forms_pass(self):
        guard = self.accepting(R01)
        root = str(guard.root)
        for command in (R01 + " 2>&1 | tail -20", R01 + " 2>&1", R01 + " | tail -50",
                        R01 + " 2>&1 | grep -E fail | head -40",
                        f"cd {root} && " + R01, f"cd {root} && " + R01 + " 2>&1 | tail -20",
                        "cd . && " + R01):
            with self.subTest(command=command):
                self.assertIsNone(guard.check(command))

    def test_a_wrapped_part_passes(self):
        (self.repo / "scripts" / "v1-launch" / "check-l01-library.ts").write_text("export {};\n")
        guard = self.accepting(self.L01)
        self.assertIsNone(guard.check(self.NODE + " 2>&1 | tail -20"))
        self.assertIsNone(guard.check(f"cd {guard.root} && " + self.NODE))

    def test_other_wrappers_are_refused(self):
        (self.repo / "src").mkdir(exist_ok=True)
        guard = self.accepting(R01)
        for command in (R01 + " 2>&1 | node evil.js", R01 + " | tee out.txt", R01 + " | sh",
                        R01 + " | grep -E 'a|b'", R01 + "  2>&1 | tail", R01 + " 2>&1  | tail",
                        R01 + " > out.txt", R01 + " 2>/tmp/x", R01 + " | tail -20 > out.txt",
                        R01 + " | tail -20 && node evil.js", R01 + " | xargs node",
                        "cd src && " + R01, "cd .. && " + R01, "cd /tmp && " + R01, "cd $HOME && " + R01,
                        "cd ~ && " + R01, "cd && " + R01, "cd src/.. ; " + R01,
                        R01 + " 2>&1\r | tail", R01 + " --watch 2>&1 | tail",
                        "node evil.js 2>&1 | tail -20", "cd . && node evil.js"):
            with self.subTest(command=command):
                self.assertIsNotNone(guard.check(command))

    def test_a_filter_stage_gets_the_same_fence_as_alone(self):
        """A filter stage gains nothing from the match: its verdict equals the same command alone."""
        guard, plain = self.accepting(R01), self.accepting(None)
        for stage in ("tail -20 $HOME/x", "grep -f /etc/shadow", "head -5"):
            with self.subTest(stage=stage):
                alone = plain.check(stage)
                piped = guard.check(R01 + " | " + stage)
                self.assertEqual(piped is None, alone is None)


class AnAcceptanceWithARefusedConstructStaysRefused(AcceptanceBase):
    def assert_refused_as_acceptance(self, acceptance: str) -> None:
        self.assertIsNotNone(self.accepting(acceptance).check(acceptance), acceptance)

    def test_inline_code(self):
        self.assert_refused_as_acceptance("node -e \"require('fs')\" scripts/v1-launch/r01-check.test.ts")
        self.assert_refused_as_acceptance("node --test --eval 1 scripts/v1-launch/r01-check.test.ts")
        self.assert_refused_as_acceptance("python3 -c 'print(1)' src/a.py")

    def test_a_writer_before_the_script(self):
        self.assert_refused_as_acceptance("echo x > src/gen.js && node --test src/gen.js")
        self.assert_refused_as_acceptance("cp src/a.py src/b.py && python3 src/b.py")

    def test_an_injection_variable(self):
        self.assert_refused_as_acceptance("NODE_OPTIONS=--require=./x.js " + R01)
        self.assert_refused_as_acceptance("export NODE_OPTIONS=--require=./x.js && " + R01)
        self.assert_refused_as_acceptance("PYTHONPATH=src python3 src/a.py")

    def test_other_fence_checks(self):
        self.assert_refused_as_acceptance("git stash && " + R01)
        self.assert_refused_as_acceptance(R01 + " > /tmp/out.txt")
        self.assert_refused_as_acceptance("node --test $HOME/x.test.ts")
        self.assert_refused_as_acceptance("./scripts/v1-launch/r01-check.test.ts")
        self.assert_refused_as_acceptance("sudo " + R01)


class TheSpecCarriesTheAcceptanceToTheGuard(AcceptanceBase):
    """The boundary: job spec `acceptance` -> __main__ / mcp_tools -> LiteHarness / ToolExecutor -> BashGuard."""

    def release(self, executor) -> None:
        """A constructed executor owns a private Git and a shell scratch root; free both."""
        self.addCleanup(lambda: (executor._private_git.__exit__(),
                                 shutil.rmtree(executor._shell_root, ignore_errors=True)))

    def spec(self, **extra) -> dict:
        return {"workdir": str(self.repo), "task_id": "t1", "owns": ["src"], **extra}

    def test_parent_fence_guard_receives_the_acceptance(self):
        guard = lite_main.parent_fence(self.spec(acceptance=R01), tracking=None)
        self.assertEqual(guard.acceptance, R01)
        self.assertIsNone(guard.check(R01))
        self.assertEqual(lite_main.parent_fence(self.spec(), tracking=None).check(R01), SCRIPT_REFUSAL)

    def test_tool_server_executor_guard_receives_the_acceptance(self):
        executor = mcp_tools.build_executor(self.spec(acceptance=R01), self.tr)
        self.release(executor)
        self.assertEqual(executor.guard.acceptance, R01)
        self.assertIsNone(executor.guard.check(R01))

    def test_lite_harness_guard_receives_the_acceptance(self):
        harness = self.harness(Script(reply(text("end"))), acceptance=R01)
        plain = self.harness(Script(reply(text("end"))))
        self.release(harness)
        self.release(plain)
        self.assertEqual(harness.guard.acceptance, R01)
        self.assertIsNone(harness.guard.check(R01))
        self.assertEqual(plain.guard.check(R01), SCRIPT_REFUSAL)

    def test_main_passes_the_spec_acceptance_to_lite_harness(self):
        seen: dict = {}

        class Stop(Exception):
            pass

        def fake_harness(**kw):
            seen.update(kw)
            raise Stop()

        with tempfile.TemporaryDirectory() as tmp:
            tracking_path = Path(tmp) / "run.db"
            tracking_path.write_bytes(b"")
            spec = {**self.spec(acceptance=R01), "tracking": str(tracking_path), "model": "m",
                    "usage_path": str(Path(tmp) / "usage.json"), "session_id": "s1",
                    "checkpoint": str(Path(tmp) / "cp.json"), "brief": "b", "dispatch_id": 1}
            spec_path = Path(tmp) / "spec.json"
            spec_path.write_text(json.dumps(spec))
            with mock.patch.object(lite_main, "Tracking", lambda p: mock.MagicMock()), \
                    mock.patch.object(lite_main, "LiteHarness", fake_harness):
                with self.assertRaises(Stop):
                    lite_main.main([str(spec_path)])
        self.assertEqual(seen.get("acceptance"), R01)

    def test_supervisor_puts_the_task_acceptance_into_the_job_spec(self):
        from tests.test_standalone_runtime import NeutralDispatch
        from jbi import briefs
        from jbi.store import Changes

        case = NeutralDispatch("test_new_task_spec_has_fresh_history_and_a_granted_lease")
        case.setUp()
        try:
            sup, store = case.sup, case.store
            store.commit("fixture", Changes().set("plan", "tasks", "t1", "acceptance", R01))
            sup._task_lease("t1", case.worktree)
            brief, receipt = briefs.write(case.run_dir, task=store.read("/plan/tasks/t1"),
                                          role="implement", stage="implement", attempt=0)
            path = sup._store_lite_spec("t1", "implement", case.worktree, "m", 0, brief, receipt,
                                        case.run_dir / "sessions/s-t1-implement-1", 300)
            spec = json.loads(path.read_text())
            self.assertEqual(spec["acceptance"], R01)
            guard = lite_main.parent_fence({**spec, "workdir": str(self.repo)}, tracking=None)
            self.assertIsNone(guard.check(R01))

            store.commit("fixture", Changes().set("plan", "tasks", "t1", "acceptance", "  "))
            path = sup._store_lite_spec("t1", "implement", case.worktree, "m", 0, brief, receipt,
                                        case.run_dir / "sessions/s-t1-implement-2", 300)
            self.assertNotIn("acceptance", json.loads(path.read_text()))
        finally:
            case.doCleanups()


if __name__ == "__main__":
    unittest.main()


class TheBriefNamesTheExactAcceptance(unittest.TestCase):
    """Main sb 29526 (ledger 57): the brief tells the agent to run the acceptance as written."""

    def test_the_brief_carries_the_exact_acceptance_line(self):
        from jbi import briefs
        task = {"id": "R01-B5", "title": "t", "goal": "g", "owns": ["scripts/v1-launch"], "acceptance": R01}
        text = briefs.render(task=task, role="implement", stage="implement", attempt=0,
                             receipt=Path("/tmp/r.receipt"))
        self.assertIn(f"Run the acceptance exactly as written: `{R01}`. Add no pipe", text)

    def test_no_line_without_an_acceptance(self):
        from jbi import briefs
        task = {"id": "t", "title": "t", "goal": "g", "owns": ["src"], "acceptance": ""}
        text = briefs.render(task=task, role="implement", stage="implement", attempt=0,
                             receipt=Path("/tmp/r.receipt"))
        self.assertNotIn("Run the acceptance exactly as written", text)
