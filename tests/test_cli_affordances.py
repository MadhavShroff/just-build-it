"""Tests for pull-based JBI CLI affordances (`summary`, `blockers`, `task`, `pause`,
`unpause`, `retry`, `skip`, `answer`) and the `task.skip` protocol command."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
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

    def test_status_defaults_to_human_readable_and_supports_json(self) -> None:
        env1 = _sample_envelope(Path("/tmp/r-wave6"))
        env2 = _sample_envelope(Path("/tmp/r-wave7"))
        env2["state"]["run"] = {
            "id": "r-wave7", "name": "tangram-v1-wave7", "phase": "execute",
            "operator_pause": {"paused": True, "since": "2026-12-12T18:00:00Z", "paused_tasks": ["A03-B6"]},
        }
        c1, c2 = mock.MagicMock(), mock.MagicMock()
        c1.state.return_value = env1
        c2.state.return_value = env2
        ctrl1 = mock.MagicMock(url="http://127.0.0.1:8128/jbi/wave6")
        ctrl2 = mock.MagicMock(url="http://127.0.0.1:8130/jbi/wave7")
        live = [(Path("/tmp/r-wave6"), ctrl1, c1), (Path("/tmp/r-wave7"), ctrl2, c2)]

        buf_txt = io.StringIO()
        with mock.patch.object(cli, "discover_live_runs", return_value=live), mock.patch("sys.stdout", buf_txt):
            rc = cli.main(["status"])
        self.assertEqual(rc, 0)
        txt = buf_txt.getvalue()
        self.assertIn("JBI Status — 2 instance(s) (1 paused, 1 active)", txt)
        self.assertIn("=== tangram-v1-wave5 (r-test) [ACTIVE]", txt)
        self.assertIn("=== tangram-v1-wave7 (r-wave7) [PAUSED]", txt)
        self.assertIn("OPERATOR PAUSE: paused since 2026-12-12T18:00:00Z", txt)
        self.assertFalse(txt.lstrip().startswith("{"))

        buf_json = io.StringIO()
        with mock.patch.object(cli, "discover_live_runs", return_value=live), mock.patch("sys.stdout", buf_json):
            rc_j = cli.main(["status", "--json"])
        self.assertEqual(rc_j, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertEqual(parsed["instances"], 2)
        self.assertEqual(len(parsed["runs"]), 2)

        # Single-run --json returns the exact raw state document envelope
        buf_single = io.StringIO()
        with mock.patch.object(cli, "run_client", return_value=c1), mock.patch("sys.stdout", buf_single):
            rc_s = cli.main(["status", "/tmp/r-wave6", "--json"])
        self.assertEqual(rc_s, 0)
        self.assertEqual(json.loads(buf_single.getvalue())["state"]["run"]["id"], "r-test")

    def test_pause_all_and_resume_all_across_multiple_live_instances(self) -> None:
        paused_env = _sample_envelope(Path("/tmp/r-w6"))
        paused_env["state"]["run"]["operator_pause"] = {
            "paused": True, "since": "2026-12-12T18:00:00Z", "paused_tasks": ["A03-B6"],
        }
        resumed_env = _sample_envelope(Path("/tmp/r-w6"))
        resumed_env["state"]["run"]["operator_pause"] = None

        c1, c2 = mock.MagicMock(), mock.MagicMock()
        c1.send.return_value = {"protocol": 1, "accepted": True, "seq": 10}
        c2.send.return_value = {"protocol": 1, "accepted": True, "seq": 20}
        c1.state.return_value = paused_env
        c2.state.return_value = paused_env
        live = [(Path("/tmp/r-w6"), mock.MagicMock(), c1), (Path("/tmp/r-w7"), mock.MagicMock(), c2)]

        buf_p = io.StringIO()
        with mock.patch.object(cli, "discover_live_runs", return_value=live), mock.patch("sys.stdout", buf_p):
            rc_p = cli.main(["pause", "all"])
        self.assertEqual(rc_p, 0)
        c1.send.assert_called_once_with("run.pause", {})
        c2.send.assert_called_once_with("run.pause", {})
        self.assertIn("PAUSED immediately", buf_p.getvalue())

        c1.send.reset_mock()
        c2.send.reset_mock()
        c1.state.return_value = resumed_env
        c2.state.return_value = resumed_env
        buf_r = io.StringIO()
        with mock.patch.object(cli, "discover_live_runs", return_value=live), mock.patch("sys.stdout", buf_r):
            rc_r = cli.main(["resume", "all"])
        self.assertEqual(rc_r, 0)
        c1.send.assert_called_once_with("run.resume", {})
        c2.send.assert_called_once_with("run.resume", {})
        self.assertIn("RESUMED immediately", buf_r.getvalue())

    def test_supervisor_pause_all_interrupts_immediately_and_resume_all_preserves_user_and_hold_pauses(self) -> None:
        import subprocess
        import time
        from jbi.supervisor import Supervisor, Hooks
        from jbi import worktrees as wt

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            wt.git(repo, "init", "-b", "main")
            wt.git(repo, "config", "user.email", "t@example.com")
            wt.git(repo, "config", "user.name", "T")
            (repo / "a.txt").write_text("base\n", encoding="utf-8")
            wt.git(repo, "add", "a.txt")
            wt.git(repo, "commit", "-m", "init")

            run_dir = root / "run"
            run_dir.mkdir()
            state = protocol.initial_state("r-pause-live", "2026-12-12T00:00:00Z", name="pause-test",
                                           mode="existing", target=str(repo), max_sessions=2, lanes=1, tmux="")
            state["config"]["rigor"] = "vibe"
            state["accounts"]["simulator"]["enabled"] = True
            state["accounts"]["simulator"]["status"] = "ok"
            state["plan"]["tasks"] = {
                "T_RUN": {"id": "T_RUN", "title": "Running", "status": "ready", "wave": 1, "deps": [], "owns": ["a.txt"], "acceptance": "true"},
                "T_USER": {"id": "T_USER", "title": "User paused", "status": "paused", "paused_by": "user", "wave": 1, "deps": [], "owns": ["u.txt"], "acceptance": "true"},
                "T_HOLD": {"id": "T_HOLD", "title": "Hold paused", "status": "paused", "paused_by": "hold", "wave": 1, "deps": [], "owns": ["h.txt"], "acceptance": "true"},
            }
            state["plan"]["order"] = ["T_RUN", "T_USER", "T_HOLD"]
            state["plan"]["waves"] = [["T_RUN", "T_USER", "T_HOLD"]]
            store = Store(run_dir / "run.db", state)
            store.commit("run.phase", Changes().replace("run", "phase", "execute"))

            sup = Supervisor(store, mock.MagicMock(), run_dir, repo, use_tmux=False)
            # Slow simulator command (sleeps 30s unless interrupted immediately by pause_all)
            orig_cmd = sup.run_session
            started_ev = mock.MagicMock()

            def slow_first_session(task, role, cmd, cwd, provider, model, attempt, **kw):
                if not started_ev.called:
                    started_ev()
                    (cwd / "a.txt").write_text("wip-edit-before-pause\n", encoding="utf-8")
                    cmd = ["python3", "-c", "import time; time.sleep(30)"]
                return orig_cmd(task, role, cmd, cwd, provider, model, attempt, **kw)

            with mock.patch.object(sup, "run_session", side_effect=slow_first_session):
                sup.start_execution()
                deadline = time.monotonic() + 5.0
                while not started_ev.called and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(started_ev.called)
                time.sleep(0.2)

                t0 = time.monotonic()
                paused = sup.pause_all(force=True)
                dt = time.monotonic() - t0
                # Immediate interruption: well under 30s!
                self.assertLess(dt, 8.0)
                self.assertIn("T_RUN", paused)
                self.assertEqual(store.read("/plan/tasks/T_RUN/status"), "paused")
                self.assertEqual(store.read("/plan/tasks/T_RUN/paused_by"), "run_pause")
                self.assertTrue((store.read("/run/operator_pause") or {}).get("paused"))
                # Checkpoint saved and attempt count was NOT burned
                self.assertEqual(int(store.read("/plan/tasks/T_RUN/attempts") or 0), 0)
                self.assertTrue((run_dir / "checkpoints" / "T_RUN.json").is_file())

                # Resume all: T_RUN resumes immediately, while T_USER and T_HOLD stay paused!
                resumed = sup.resume_all()
                self.assertEqual(resumed, ["T_RUN"])
                self.assertIsNone(store.read("/run/operator_pause"))
                self.assertEqual(store.read("/plan/tasks/T_USER/status"), "paused")
                self.assertEqual(store.read("/plan/tasks/T_HOLD/status"), "paused")

                sup.stop("quit")
            store.close()


if __name__ == "__main__":
    unittest.main()
