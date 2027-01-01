"""Tests for review-stage acceptance brief discipline and shared-helper deduplication."""

from __future__ import annotations

import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs


class ReviewBriefTests(unittest.TestCase):
    def _task(self) -> dict:
        return {
            "id": "A03-B6",
            "title": "A03 B6",
            "goal": "Implement backend and browser cases",
            "owns": ["test/a03/a.spec.ts"],
            "services": ["mongo", "redis"],
            "acceptance": "yarn --cwd tangram-backend/nest-backend jest --config test/jest-a03.json --runInBand",
        }

    def test_review_and_security_stages_do_not_instruct_rerunning_acceptance(self) -> None:
        task = self._task()
        for role, stage in (
            ("review", "review-cascade"),
            ("review", "review-ds-2"),
            ("review", "review-ds-3"),
            ("review", "test-audit"),
            ("review", "methodology-audit"),
            ("security", "security"),
        ):
            with self.subTest(role=role, stage=stage):
                text = briefs.render(task=task, role=role, stage=stage, attempt=0, receipt=Path("/tmp/r.txt"))
                self.assertIn("Already passed at HEAD in JBI's acceptance stage", text)
                self.assertIn("Do not re-run the acceptance command", text)
                self.assertNotIn("Run the acceptance exactly as written", text)
                self.assertNotIn("## Services", text)

    def test_implement_verify_and_dry_run_keep_acceptance_and_services(self) -> None:
        task = self._task()
        for role, stage in (("implement", "implement"), ("verify", "verify"), ("review", "dry-run")):
            with self.subTest(role=role, stage=stage):
                text = briefs.render(task=task, role=role, stage=stage, attempt=0, receipt=Path("/tmp/r.txt"))
                self.assertIn("Run the acceptance exactly as written", text)
                self.assertIn("## Services", text)

    def test_shared_helpers_rendered_once_not_duplicated(self) -> None:
        task = self._task()
        text = briefs.render(
            task=task, role="implement", stage="implement", attempt=0,
            receipt=Path("/tmp/r.txt"), shared_helpers=["shared/a.ts", "shared/b.ts"],
        )
        self.assertEqual(text.count("shared/a.ts"), 1)
        self.assertEqual(text.count("shared/b.ts"), 1)
        self.assertNotIn("## Shared Helpers (reuse, do not duplicate)", text)

    def test_review_and_security_briefs_use_configured_base_branch(self) -> None:
        task = self._task()
        review_text = briefs.render(
            task=task, role="review", stage="review-ds-1", attempt=0,
            receipt=Path("/tmp/r.txt"), base_branch="develop",
        )
        self.assertIn("Assess the diff against develop", review_text)
        self.assertNotIn("against main", review_text)
        self.assertIn("Diff base: `develop` (`git diff develop...HEAD`).", review_text)

        sec_text = briefs.render(
            task=task, role="security", stage="security", attempt=0,
            receipt=Path("/tmp/r.txt"), base_branch="develop",
        )
        self.assertIn("Assess the diff against develop for", sec_text)
        self.assertIn("Diff base: `develop` (`git diff develop...HEAD`).", sec_text)

        audit_text = briefs.render(
            task=task, role="review", stage="test-audit", attempt=0,
            receipt=Path("/tmp/r.txt"), base_branch="develop",
        )
        self.assertIn("Diff base: `develop` (`git diff develop...HEAD`).", audit_text)


if __name__ == "__main__":
    unittest.main()
