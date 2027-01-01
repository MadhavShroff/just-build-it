"""Whole-project type checks and builds share a fixed number of host slots (2026-12-24: 8 at once, 2 GB free)."""

import tempfile
import time
import unittest
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness as H, heavy


class HeavySlots(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patch = mock.patch.object(heavy.tempfile, "gettempdir", return_value=tmp.name)
        patch.start()
        self.addCleanup(patch.stop)

    def test_only_whole_project_commands_are_heavy(self):
        for cmd in ("yarn --cwd x tsc --noEmit", "cd a && npx tsc -p .", "yarn type-check", "nest build", "yarn --cwd tg-ui build"):
            self.assertTrue(heavy.is_heavy(cmd), cmd)
        for cmd in ("yarn jest a.spec.ts", "rg tsc package.json", "git status"):
            self.assertFalse(heavy.is_heavy(cmd), cmd)

    def test_an_agent_type_check_does_not_start_without_a_slot_and_a_test_does(self):
        lite = H.ToolExecutor.__new__(H.ToolExecutor)
        lite.clock = time.monotonic
        ran = []
        lite._bash = lambda cmd, inp, deadline: ran.append(cmd) or "ok"
        with contextlib_all(heavy.SLOTS), mock.patch.object(heavy, "AGENT_WAIT_SEC", 0.1):
            with self.assertRaisesRegex(H.ToolError, "no fault in your code"):
                lite._t_bash({"command": "yarn tsc --noEmit"}, float("inf"))
            lite._t_bash({"command": "yarn jest a"}, float("inf"))
        lite._t_bash({"command": "yarn tsc --noEmit"}, float("inf"))
        self.assertEqual(ran, ["yarn jest a", "yarn tsc --noEmit"])

    def test_a_stop_ends_the_wait_of_an_acceptance_run(self):
        with contextlib_all(heavy.SLOTS), heavy.slot("tsc", stopped=lambda: True) as ready:
            self.assertFalse(ready)


class contextlib_all:
    """Hold `n` slots."""
    def __init__(self, n):
        self.held = [heavy.slot("tsc") for _ in range(n)]

    def __enter__(self):
        assert all([h.__enter__() for h in self.held])

    def __exit__(self, *exc):
        for h in self.held:
            h.__exit__(None, None, None)


if __name__ == "__main__":
    unittest.main()
