"""Regression test: _pause_for_environment preserves the tail crash line when body > 4000 chars."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi.supervisor import Supervisor


class TestPauseForEnvironmentTail(unittest.TestCase):
    def test_long_body_preserves_headline_and_bottom_crash_line(self) -> None:
        sup = object.__new__(Supervisor)
        sup.store = MagicMock()
        sup.store.read.side_effect = lambda path: {"attempts": 5} if path == "/plan/tasks/W02-B5" else {}
        sup._task_update = MagicMock()
        middle = "\n".join(f"LOG line {i:04d} " + ("x" * 60) for i in range(100))
        body = f"A service of the task did not start: backend (rc=1)\n{middle}\nSERVICE_BOOT_FAIL mode=prepare signal=SIGKILL"
        self.assertGreater(len(body), 4000)

        sup._pause_for_environment("W02-B5", "capability missing: backend", body)

        changes = sup.store.commit.call_args.args[1]
        ops = changes.ops if hasattr(changes, "ops") else list(changes)
        stored = next(op["value"]["body"] for op in ops if op["path"] == "/requests/r-W02-B5-env-5")
        self.assertLessEqual(len(stored), 4000)
        self.assertIn("A service of the task did not start: backend", stored)
        self.assertIn("SERVICE_BOOT_FAIL mode=prepare signal=SIGKILL", stored)


if __name__ == "__main__":
    unittest.main()
