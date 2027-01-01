"""Regression test: Supervisor.answer forwards custom guidance text into task findings on retry."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi.supervisor import Supervisor


class TestAnswerGuidance(unittest.TestCase):
    def test_custom_answer_prepends_operator_guidance_and_retries(self) -> None:
        sup = object.__new__(Supervisor)
        sup.store = MagicMock()
        sup.store.read.side_effect = lambda path: (
            "R01-B7" if path == "/requests/r-R01-B7-5/task" else {"findings": ["prior finding"]}
        )
        sup._task_update = MagicMock()
        sup.control = MagicMock()

        sup.answer("r-R01-B7-5", "Fix line 676 in r01-initialize.test.ts")

        sup._task_update.assert_called_once_with(
            "R01-B7",
            findings=["Operator guidance: Fix line 676 in r01-initialize.test.ts", "prior finding"],
        )
        sup.control.assert_called_once_with("R01-B7", "retry")

    def test_standard_retry_does_not_overwrite_findings(self) -> None:
        sup = object.__new__(Supervisor)
        sup.store = MagicMock()
        sup.store.read.return_value = "R01-B7"
        sup._task_update = MagicMock()
        sup.control = MagicMock()

        sup.answer("r-R01-B7-5", "retry")

        sup._task_update.assert_not_called()
        sup.control.assert_called_once_with("R01-B7", "retry")


if __name__ == "__main__":
    unittest.main()
