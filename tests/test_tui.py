"""Tests for the live auto-updating terminal UI (`jbi watch` / `jbi summary --watch`)."""

from __future__ import annotations

import io
import unittest
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, tui
from tests.test_cli_affordances import _sample_envelope


class TuiRenderTests(unittest.TestCase):
    def test_render_main_board_shows_progress_cascade_tasks_and_blockers(self) -> None:
        env = _sample_envelope()
        fleet = {"leases": [{"task_id": "A03-B6", "owns": ["src/b.ts"], "released_at": None}]}
        ui = tui.TuiState()
        frame = tui.render_frame(env, fleet, ui, width=110, height=32, interval=2.0, color=False)
        self.assertIn("JBI WATCH", frame)
        self.assertIn("1/4 (25%)", frame)
        self.assertIn("agy/gemini-4-neon-high", frame)
        self.assertIn("A03-B6", frame)
        self.assertIn("D07-B6", frame)
        self.assertIn("Blockers (3)", frame)
        self.assertIn("R01-B6 waits on A03-B6", frame)
        for line in frame.splitlines():
            self.assertLessEqual(len(line), 110)

    def test_narrow_terminal_never_overflows_width(self) -> None:
        env = _sample_envelope()
        ui = tui.TuiState()
        frame = tui.render_frame(env, None, ui, width=40, height=16, interval=2.0, color=True)
        lines = frame.splitlines()
        self.assertEqual(len(lines), 16)
        for line in lines:
            self.assertLessEqual(len(tui._strip_ansi(line)), 40)

    def test_quota_pause_banner_and_task_inspector_view(self) -> None:
        env = _sample_envelope()
        env["state"]["run"]["quota_pause"] = {
            "paused": True,
            "reason": "All cascade models exhausted; paused until 2026-12-03T00:30:00Z",
            "resume_at": "2026-12-03T00:30:00Z",
        }
        ui = tui.TuiState()
        frame = tui.render_frame(env, None, ui, width=100, height=30, interval=2.0, color=False)
        self.assertIn("QUOTA PAUSE", frame)
        self.assertIn("2026-12-03T00:30:00Z", frame)

        # Switch to inline task inspector
        ui.inspect_task = "A03-B6"
        detail_frame = tui.render_frame(env, None, ui, width=100, height=30, interval=2.0, color=False)
        self.assertIn("Task A03-B6:", detail_frame)
        self.assertIn("Acceptance: yarn test", detail_frame)
        self.assertIn("[Esc/b] back", detail_frame)

    def test_reconnect_view_when_dashboard_unavailable(self) -> None:
        ui = tui.TuiState()
        ui.error = "OSError: connection refused"
        frame = tui.render_frame(None, None, ui, width=80, height=20, interval=2.0, color=False)
        self.assertIn("Waiting for dashboard", frame)
        self.assertIn("connection refused", frame)

    def test_cli_watch_once_renders_frame_and_exits_zero(self) -> None:
        fake = mock.MagicMock()
        fake.state.return_value = _sample_envelope()
        fake.fleet.return_value = {"leases": []}
        buf = io.StringIO()
        with mock.patch.object(cli, "run_client", return_value=fake), mock.patch("sys.stdout", buf):
            rc = cli.main(["watch", "--once", "--no-color"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("JBI WATCH", out)
        self.assertIn("A03-B6", out)


if __name__ == "__main__":
    unittest.main()
