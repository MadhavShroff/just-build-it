"""Regression tests: CIAdapter preserves refusal text detail alongside reason."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi.ci_adapter import CIAdapter, CIAdapterError


class TestCIAdapterRefusalDetail(unittest.TestCase):
    def test_refused_reply_preserves_text_alongside_reason(self) -> None:
        reply = {
            "type": "refused",
            "reason": "guard-preflight",
            "text": "#1159 is NOT queued: a guard spec fails.\nFAIL unit src/__tests__/unit-lane-purity.spec.ts",
        }

        def fake_runner(argv, cwd, env=None):
            return subprocess.CompletedProcess(argv, 1, stdout=json.dumps(reply), stderr="")

        adapter = CIAdapter(runner=fake_runner)
        with self.assertRaises(CIAdapterError) as ctx:
            adapter.mark_ready(Path("/tmp"), 1159, "a" * 40)
        msg = str(ctx.exception)
        self.assertTrue(msg.startswith("ci ready refused: guard-preflight"))
        self.assertIn("unit-lane-purity.spec.ts", msg)

    def test_refused_reply_without_distinct_text_keeps_single_line(self) -> None:
        reply = {"type": "refused", "reason": "head-mismatch", "text": "head-mismatch"}

        def fake_runner(argv, cwd, env=None):
            return subprocess.CompletedProcess(argv, 1, stdout=json.dumps(reply), stderr="")

        adapter = CIAdapter(runner=fake_runner)
        with self.assertRaises(CIAdapterError) as ctx:
            adapter.mark_ready(Path("/tmp"), 1159, "b" * 40)
        self.assertEqual(str(ctx.exception), "ci ready refused: head-mismatch")


if __name__ == "__main__":
    unittest.main()
