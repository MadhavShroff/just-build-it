"""Tests for pull-based JBI CLI affordances (`summary`, `blockers`, `task`, `pause`,
`unpause`, `retry`, `skip`, `answer`) and the `task.skip` protocol command."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jbi import cli, inspect_cli, models, protocol
from jbi.engine import Engine
from jbi.store import Changes, Store


def _sample_envelope(run_dir: Path | None = None) -> dict:
    cd = models.ProviderCooldowns()
    cd.mark("claude/claude-opus-5-5", 3600.0, exhausted=True, reason="weekly limit", scope="provider")
    cd.mark("claude", 3600.0, exhausted=True, reason="weekly limit", scope="provider")
    return {
        "state": {
            "run": {
                "id": "r-test",
                "name": "tangram-v1-wave5",
                "phase": "execute",
                "quota_pause": None,
            },
            "config": {
                "profile": "balanced",
                "provider_cascade": [
                    {"provider": "claude", "model": "claude-opus-5-5"},
                    {"provider": "agy", "model": "gemini-4-neon-high"},
                ],
                "cooldowns": cd.snapshot(),
            },
            "accounts": {
                "claude": {"enabled": True, "status": "ok"},
                "agy": {"enabled": True, "status": "ok"},
            },
            "plan": {
                "tasks": {
                    "A03-B5": {"id": "A03-B5", "title": "Merged task", "status": "merged", "wave": 1, "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
                    "A03-B6": {
                        "id": "A03-B6", "title": "Active task", "status": "running", "wave": 2,
                        "stage": "implement", "attempts": 1, "deps": ["A03-B5"],
                        "owns": ["src/b.ts"], "services": ["mongo"], "acceptance": "yarn test",
                        "stages": {"implement": {"status": "running", "model": "gemini-4-neon-high"}},
                        "findings": ["first check failed"],
                    },
                    "D07-B6": {
                        "id": "D07-B6", "title": "Paused task", "status": "paused", "wave": 2,
                        "paused_by": "user", "stage": "implement", "attempts": 5, "deps": [],
                        "owns": ["src/d.ts"], "acceptance": "node verify.mjs",
                        "findings": ["needs live services"],
                    },
                    "R01-B6": {
                        "id": "R01-B6", "title": "Waiting on lease", "status": "ready", "wave": 2,
                        "attempts": 0, "deps": [], "owns": ["src/b.ts"], "acceptance": "true",
                    },
                }
            },
            "sessions": {
                "s-A03-B6-implement-2": {
                    "task": "A03-B6", "role": "implement", "status": "running",
                    "provider": "agy", "model": "gemini-4-neon-high", "started": "2026-12-01T06:00:00Z",
                }
            },
            "requests": {
                # Stale open request on an already-merged task -> must NOT show as active blocker!
                "r-A03-B5-1": {"task": "A03-B5", "title": "Old", "body": "old", "status": "open", "options": ["retry"]},
                # Answered request -> must NOT show as active blocker!
                "r-A03-B6-1": {"task": "A03-B6", "title": "Answered", "body": "done", "status": "answered", "answer": "retry"},
                # Real open request on paused task
                "r-D07-B6-5": {"task": "D07-B6", "title": "D07-B6 failed 5 times", "body": "no services", "status": "open", "options": ["retry", "pause", "skip"]},
            },
        },
        "info": {"run_dir": str(run_dir) if run_dir else None, "cooldowns": {}},
    }


class CliAffordancesTests(unittest.TestCase):
    def test_summary_human_and_json_filters_stale_requests_and_shows_cascade(self) -> None:
        env = _sample_envelope()
        fake = mock.MagicMock()
        fake.state.return_value = env

        buf_txt = io.StringIO()
        with mock.patch.object(cli, "run_client", return_value=fake), mock.patch("sys.stdout", buf_txt):
            rc = cli.main(["summary"])
        self.assertEqual(rc, 0)
        text = buf_txt.getvalue()
        self.assertIn("1/4 (25%)", text)
        self.assertIn("A03-B6 (implement, gemini-4-neon-high)", text)
        self.assertIn("D07-B6 [paused_by=user] [1 open req]", text)
        self.assertIn("[active: agy/gemini-4-neon-high]", text)

        buf_json = io.StringIO()
        with mock.patch.object(cli, "run_client", return_value=fake), mock.patch("sys.stdout", buf_json):
            rc = cli.main(["summary", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf_json.getvalue())
        self.assertEqual(data["progress"], {"merged": 1, "total": 4, "percent": 25})
        self.assertEqual(data["open_requests"], 1)
        self.assertEqual(data["cascade"]["active_model"], {"provider": "agy", "model": "gemini-4-neon-high"})

    def test_blockers_lists_open_requests_pauses_cooldowns_and_lease_conflicts(self) -> None:
        env = _sample_envelope()
        fleet = {"leases": [{"task_id": "A03-B6", "owns": ["src/b.ts"], "released_at": None}]}
        fake = mock.MagicMock()
        fake.state.return_value = env
        fake.fleet.return_value = fleet

        buf = io.StringIO()
        with mock.patch.object(cli, "run_client", return_value=fake), mock.patch("sys.stdout", buf):
            rc = cli.main(["blockers", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual([r["id"] for r in data["open_requests"]], ["r-D07-B6-5"])
        self.assertEqual([t["id"] for t in data["paused_tasks"]], ["D07-B6"])
        self.assertEqual(data["lease_conflicts"], [{"task": "R01-B6", "blocked_by": "A03-B6", "paths": ["src/b.ts"]}])
        self.assertIn("claude/claude-opus-5-5", data["exhausted_lanes"])
        self.assertEqual(data["blocker_count"], 3)

        # Human rendering works cleanly too
        human = inspect_cli.format_blockers(data)
        self.assertIn("r-D07-B6-5", human)
        self.assertIn("R01-B6 waits on A03-B6", human)

    def test_task_detail_includes_log_tail_and_errors_on_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            sess_dir = run_dir / "sessions"
            sess_dir.mkdir()
            (sess_dir / "s-A03-B6-implement-2.log").write_text("line1\nline2\nline3\n", encoding="utf-8")

            fake = mock.MagicMock()
            fake.state.return_value = _sample_envelope(run_dir)
            buf = io.StringIO()
            with mock.patch.object(cli, "run_client", return_value=fake), mock.patch("sys.stdout", buf):
                rc = cli.main(["task", "A03-B6", "--tail", "2", "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["id"], "A03-B6")
            self.assertEqual(data["log_tail"], ["line2", "line3"])
            self.assertEqual(data["deps"], [{"id": "A03-B5", "status": "merged"}])

            err = io.StringIO()
            with mock.patch.object(cli, "run_client", return_value=fake), mock.patch("sys.stderr", err):
                rc_bad = cli.main(["task", "NO-SUCH"])
            self.assertEqual(rc_bad, 1)
            self.assertIn("not_found", err.getvalue())

    def test_control_commands_send_exact_protocol_payloads(self) -> None:
        cases = [
            (["pause", "D07-B6"], "task.pause", {"task": "D07-B6"}),
            (["unpause", "D07-B6"], "task.resume", {"task": "D07-B6"}),
            (["unpause", "D07-B6", "--resume-after", "implement"], "task.resume", {"task": "D07-B6", "resume_after": "implement"}),
            (["retry", "A03-B6"], "task.retry", {"task": "A03-B6"}),
            (["skip", "D07-B6"], "task.skip", {"task": "D07-B6"}),
            (["answer", "r-D07-B6-5", "retry"], "request.answer", {"request": "r-D07-B6-5", "answer": "retry"}),
        ]
        for argv, expected_type, expected_payload in cases:
            with self.subTest(argv=argv):
                fake = mock.MagicMock()
                fake.send.return_value = {"protocol": 1, "accepted": True, "id": "cli-1", "seq": 42}
                fake.state.return_value = _sample_envelope()
                buf = io.StringIO()
                with mock.patch.object(cli, "run_client", return_value=fake), mock.patch("sys.stdout", buf):
                    rc = cli.main(argv)
                self.assertEqual(rc, 0)
                fake.send.assert_called_once_with(expected_type, expected_payload)

    def test_task_skip_protocol_command_routes_to_runtime_control(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = protocol.initial_state("r-skip", "2026-12-01T00:00:00Z", name="x", mode="existing",
                                           target=tmp, max_sessions=2, lanes=1, tmux="")
            state["plan"]["tasks"]["T1"] = {"id": "T1", "title": "t", "status": "ready"}
            store = Store(Path(tmp) / "run.db", state)
            store.commit("run.phase", Changes().replace("run", "phase", "execute"))
            runtime = mock.MagicMock()
            engine = Engine(store, lambda *a, **k: "", runtime=runtime)
            res = engine.submit({"id": "cmd-skip-1", "type": "task.skip", "payload": {"task": "T1"}})
            self.assertTrue(res["accepted"])
            runtime.control.assert_called_once_with("T1", "skip")
            store.close()


if __name__ == "__main__":
    unittest.main()
