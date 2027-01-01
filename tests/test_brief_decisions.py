"""The written answer to a request reaches every later brief of the task (2026-12-28: W05-B7)."""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs
from jbi.supervisor import Supervisor

SPLIT = "Split it. W05-B7 adds no limit.\nThe runner may exit 0 with this named partial."


class BriefDecisions(unittest.TestCase):
    def _requests(self) -> dict:
        return {
            "r-W05-B7-6": {"task": "W05-B7", "status": "answered", "answer": SPLIT},
            "r-W05-B7-7": {"task": "W05-B7", "status": "answered", "answer": "retry"},
            "r-W05-B7-8": {"task": "W05-B7", "status": "open"},
            "r-W05-B7-9": {"task": "W05-B7", "status": "answered", "answer": "grant-services: mongo"},
            "r-S01-B1-1": {"task": "S01-B1", "status": "answered", "answer": "Other task."},
        }

    def test_only_written_answers_of_the_task_count(self) -> None:
        self.assertEqual(briefs.conductor_decisions(self._requests(), "W05-B7"), [SPLIT])
        self.assertEqual(briefs.conductor_decisions(None, "W05-B7"), [])

    def test_the_newest_answers_stay(self) -> None:
        many = {f"r-{n}": {"task": "T", "status": "answered", "answer": f"Answer {n}."} for n in range(7)}
        self.assertEqual(briefs.conductor_decisions(many, "T")[-1], "Answer 6.")
        self.assertEqual(len(briefs.conductor_decisions(many, "T")), briefs.MAX_DECISIONS)

    def test_reviewer_and_implementer_read_the_decision(self) -> None:
        task = {"id": "W05-B7", "goal": "Run the evidence", "acceptance": "node verify.mjs"}
        decisions = briefs.conductor_decisions(self._requests(), "W05-B7")
        for role, stage in (("review", "review-cascade"), ("review", "test-audit"), ("implement", "implement")):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as d:
                path, _ = briefs.write(Path(d), task=task, role=role, stage=stage, attempt=3,
                                       findings=["x"] * 900, decisions=decisions)
                text = path.read_text()
                self.assertIn("The runner may exit 0 with this named partial.", text)
                self.assertIn("They excuse no defect", text)
                self.assertNotIn("Other task.", text)

    def test_a_task_with_no_decision_has_no_section(self) -> None:
        text = briefs.render(task={"id": "T"}, role="implement", stage="implement", attempt=0, receipt=Path("/tmp/r"))
        self.assertNotIn(briefs.DECISIONS_HEADING, text)

    def test_the_supervisor_gives_the_decisions_to_the_brief(self) -> None:
        self.assertIn("decisions=briefs.conductor_decisions(", inspect.getsource(Supervisor))


if __name__ == "__main__":
    unittest.main()
