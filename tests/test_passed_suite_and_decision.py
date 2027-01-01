"""A passed suite gives no file to own, and a question of the implementer is not retried (2026-12-26)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi.supervisor import _DECISION_ASKED_RE, _extract_widenable_paths
from tests.test_fast_parallel_gates import RunFixture, task

SPEC, OTHER = "be/src/lib/__tests__/view.spec.ts", "be/src/mem/__tests__/erase.spec.ts"


class PassedSuite(unittest.TestCase):
    def widened(self, detail):
        with tempfile.TemporaryDirectory() as tmp:
            for rel in (SPEC, OTHER):
                (Path(tmp) / rel).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / rel).write_text("x\n")
            return _extract_widenable_paths(
                detail.replace("ROOT", str(Path(tmp).resolve())), Path(tmp), ["be/src/lib/a.ts", "be/src/mem/a.ts"]
            )

    def test_the_stack_trace_of_a_passed_suite_gives_no_file(self):
        trace = f"Error: ECONNREFUSED minio\n    at Object.<anonymous> (ROOT/{SPEC}:2363:17)\n"
        failed = f"FAIL unit src/mem/__tests__/erase.spec.ts (5.1 s)\n    at x (ROOT/{OTHER}:8:2)\n"
        self.assertEqual(self.widened(f"{failed}{trace}PASS unit src/lib/__tests__/view.spec.ts\n"), [OTHER])
        self.assertEqual(self.widened(f"{trace}FAIL unit src/lib/__tests__/view.spec.ts\n"), [SPEC])
        self.assertEqual(self.widened(trace), [SPEC])

    def test_an_explicit_gap_still_counts(self):
        detail = f"PASS unit src/lib/__tests__/view.spec.ts\nOUT_OF_SCOPE [{SPEC}]: the pin is there\n"
        self.assertEqual(self.widened(detail), [SPEC])


class AskedDecision(RunFixture):
    def run_with(self, reply):
        sup = self.make([task("a")], rigor="high")
        calls = []

        def agent_stage(doc, stage, worktree, findings, **kw):
            calls.append(stage.name)
            if len(calls) > 1:
                sup._stopping = "quit"
            return False, reply, "m"
        sup._agent_stage = agent_stage
        sup._frontier_resolver_available = lambda: False
        sup._capability_preflight = lambda tid: True
        sup._run_task("a")
        return calls, self.store.read("/plan/tasks/a")

    def test_a_question_goes_to_a_diagnosis_and_not_to_a_second_attempt(self):
        calls, doc = self.run_with("Acceptance exits 1.\n**Decisions needed**\n1. May I change the test?")
        self.assertEqual(calls, ["implement"])
        self.assertTrue(doc["diagnosis"]["due"])
        self.assertIn("asks for a decision", doc["diagnosis"]["reason"])

    def test_a_plain_failure_is_retried(self):
        calls, doc = self.run_with("Acceptance exits 1.\nDecision needed: none")
        self.assertEqual(calls, ["implement", "implement"])
        self.assertIsNone(doc.get("diagnosis"))


def test_the_forms_of_a_question() -> None:
    for text in ("**Decision needed**", "- PERMISSION NEEDED [`a.ts:1`]", "Decisions needed:\n1. x", "## Decision needed"):
        assert _DECISION_ASKED_RE.search(text), text
    for text in ("no decision needed", "Decisions needed: none", "**Decision needed**: None", "the decision was taken"):
        assert not _DECISION_ASKED_RE.search(text), text
