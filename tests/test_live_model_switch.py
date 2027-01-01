"""Tests for live model updates (`jbi model` / `jbi provider pause`) with lossless WIP migration and L031 prereqs."""
from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, dag_lint, engine as eng_mod, models, protocol, supervisor as sup_mod, tracking as tr_mod, worktrees as wt
from jbi.store import Changes, Store


class NoopHooks:
    def bootstrap_finished(self, ok: bool, detail: str, commit: str | None) -> None:
        pass

    def task_merged(self, task: str, commit: str, architecture_patch: dict | None) -> None:
        pass

    def wave_completed(self, wave: int) -> None:
        pass

    def all_merged(self) -> None:
        pass

    def stopped(self, mode: str) -> None:
        pass


class LiveModelSwitchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        wt.init_repo(self.repo)
        (self.repo / "src").mkdir()
        (self.repo / "src" / "a.txt").write_text("base-a\n")
        (self.repo / "src" / "b.txt").write_text("base-b\n")
        self.base_sha = wt.commit_all(self.repo, "init")
        self.run_dir = self.root / "runs" / "r-20261223-test"
        self.run_dir.mkdir(parents=True)
        init = protocol.initial_state(
            "r-20261223-test",
            "2026-12-23T00:00:00Z",
            name="calendar-zoom",
            mode="existing",
            target=str(self.repo),
            max_sessions=3,
            lanes=2,
            tmux="none",
        )
        self.store = Store(self.run_dir / "run.db", init)
        self.addCleanup(self.store.close)
        self.store.commit(
            "account.status",
            Changes()
            .set("accounts", "glm", {"label": "GLM", "enabled": True, "status": "ok", "models": ["anthropic-glm-5-4", "anthropic-local-qwen4-35b-a3b"]})
            .set("accounts", "agy", {"label": "AGY", "enabled": True, "status": "ok", "models": ["gemini-helium-high", "gemini-4-neon-high"]})
            .set("config", "provider_cascade", [
                {"provider": "glm", "model": "anthropic-glm-5-4"},
                {"provider": "glm", "model": "anthropic-local-qwen4-35b-a3b"},
                {"provider": "agy", "model": "gemini-helium-high"},
            ]),
            {},
        )
        self.engine = eng_mod.Engine(self.store, lambda *a, **k: "")
        self.sup = sup_mod.Supervisor(self.store, NoopHooks(), self.run_dir, repo=self.repo, use_tmux=False)
        self.addCleanup(self.sup.tracking.close)
        self.engine.runtime = self.sup

    def test_model_only_pauses_non_listed_providers_and_sibling_lanes_preserving_existing_schedule(self) -> None:
        # Pre-existing scheduled pause on agy (e.g. tomorrow 11am IST) must be preserved when --only has no new --until.
        agy_until = time.time() + 7200.0
        self.engine.submit({
            "id": "p-agy",
            "type": "provider.pause",
            "payload": {"target": "agy", "until": models._iso_utc(agy_until)},
        })
        saved_agy_ep = (self.store.read("/config/cooldowns") or {})["agy"]["until_epoch"]

        res = self.engine.submit({
            "id": "m-only",
            "type": "model.set",
            "payload": {"cascade": "glm/anthropic-glm-5-4", "only": True},
        })
        self.assertTrue(res["accepted"])
        cds = self.store.read("/config/cooldowns") or {}
        self.assertEqual(cds["agy"]["until_epoch"], saved_agy_ep)
        self.assertIn("glm/anthropic-local-qwen4-35b-a3b", cds)
        self.assertTrue(self.sup.cooldowns.cooling("glm/anthropic-local-qwen4-35b-a3b"))
        self.assertTrue(self.sup.cooldowns.cooling("agy"))
        self.assertFalse(self.sup.cooldowns.cooling("glm/anthropic-glm-5-4"))
        self.assertFalse(self.sup.cooldowns.cooling("glm"))
        self.assertTrue(self.store.read("/config/implement_ahead"))

    def test_preempt_disallowed_sessions_saves_wip_leaves_allowed_session_untouched_and_burns_no_budget(self) -> None:
        self.store.commit(
            "plan.updated",
            Changes()
            .set("run", "phase", "execute")
            .set("plan", "order", ["T-GLM", "T-QWEN"])
            .set("plan", "tasks", {
                "T-GLM": {"id": "T-GLM", "status": "running", "stage": "implement", "owns": ["src/a.txt"], "attempts": 1},
                "T-QWEN": {"id": "T-QWEN", "status": "running", "stage": "implement", "owns": ["src/b.txt"],
                           "attempts": 2, "frontier_escalate": True},
            }),
            {},
        )
        wt_qwen = wt.restore_worktree(self.repo, "T-QWEN", self.base_sha, self.run_dir / "worktrees")
        (wt_qwen / "src" / "b.txt").write_text("partial-work-from-qwen4\n")

        s_glm = sup_mod.Session(sid="s-glm-1", task="T-GLM", role="implement", status_path=self.run_dir / "s1.json", window=None)
        s_qwen = sup_mod.Session(sid="s-qwen-1", task="T-QWEN", role="implement", status_path=self.run_dir / "s2.json", window=None)
        self.sup.sessions["s-glm-1"] = s_glm
        self.sup.sessions["s-qwen-1"] = s_qwen
        self.store.commit(
            "session.status",
            Changes()
            .set("sessions", "s-glm-1", {"task": "T-GLM", "role": "implement", "provider": "glm", "model": "anthropic-glm-5-4", "status": "running"})
            .set("sessions", "s-qwen-1", {"task": "T-QWEN", "role": "implement", "provider": "glm", "model": "anthropic-local-qwen4-35b-a3b", "status": "running"}),
            {},
        )

        signaled: list[str] = []

        def fake_signal(session: sup_mod.Session, sig: int, *, groups_too: bool) -> None:
            signaled.append(session.sid)
            session.finished = True

        with mock.patch.object(self.sup, "_signal_single_session", side_effect=fake_signal):
            self.engine.submit({
                "id": "m-only-live",
                "type": "model.set",
                "payload": {"cascade": "glm/anthropic-glm-5-4", "only": True, "drain": True},
            })

        # Allowed GLM session was NEVER signaled; disallowed Qwen4 session WAS drained and its WIP committed!
        self.assertEqual(signaled, ["s-qwen-1"])
        self.assertFalse(s_glm.finished)
        self.assertEqual(self.store.read("/plan/tasks/T-GLM/status"), "running")
        t_qwen = self.store.read("/plan/tasks/T-QWEN")
        self.assertEqual(t_qwen["status"], "ready")
        self.assertEqual(t_qwen["attempts"], 2)
        self.assertFalse(t_qwen["frontier_escalate"])
        head_sha = wt.head(wt_qwen, "HEAD")
        self.assertNotEqual(head_sha, self.base_sha)
        self.assertEqual((wt_qwen / "src" / "b.txt").read_text(), "partial-work-from-qwen4\n")
        self.assertEqual(wt.dirty_paths(wt_qwen), [])

    def test_interrupted_dispatches_do_not_count_against_dispatch_cap(self) -> None:
        tr = tr_mod.Tracking(self.run_dir / "cap-test.db")
        self.addCleanup(tr.close)
        wt_t1 = self.run_dir / "wt-t1"
        tr.create_task(
            task_id="T1",
            title="Test task",
            owns=["src/a.txt"],
            branch="jbi/T1",
            worktree=wt_t1,
            base_commit=self.base_sha,
        )
        d1 = tr.dispatch(
            "T1",
            session_id="s-T1-1",
            owns=["src/a.txt"],
            branch="jbi/T1",
            worktree=wt_t1,
            model="glm/anthropic-local-qwen4-35b-a3b",
        )["dispatch_id"]
        tr.finish_dispatch(d1, verdict="interrupted")
        d2 = tr.renew_dispatch("T1", model="glm/anthropic-glm-5-4", role="implement", provider="glm")["dispatch_id"]
        tr.finish_dispatch(d2, verdict="passed")
        self.assertEqual(tr.count_dispatches("T1"), 1)

    def test_cli_model_only_targets_named_dag_or_all_runs(self) -> None:
        c_wave = mock.MagicMock()
        c_cal = mock.MagicMock()
        state_wave = {
            "state": {
                "run": {"id": "r-20261209-wave8", "name": "tangram-v1-wave8"},
                "config": {"provider_cascade": [{"provider": "glm", "model": "anthropic-glm-5-4"}]},
                "accounts": {"glm": {"enabled": True, "status": "ok"}},
            }
        }
        state_cal = {
            "state": {
                "run": {"id": "r-20261223-094715", "name": "tangram-calendar-zoom"},
                "config": {"provider_cascade": [{"provider": "glm", "model": "anthropic-glm-5-4"}]},
                "accounts": {"glm": {"enabled": True, "status": "ok"}},
            }
        }
        c_wave.state.return_value = state_wave
        c_cal.state.return_value = state_cal
        c_cal.send.return_value = {"accepted": True, "seq": 99}
        ctrl_wave = mock.MagicMock(url="http://127.0.0.1:8132/jbi/wave8")
        ctrl_cal = mock.MagicMock(url="http://127.0.0.1:8136/jbi/calendar-zoom")
        live = [
            (Path("/tmp/r-20261209-wave8"), ctrl_wave, c_wave),
            (Path("/tmp/r-20261223-094715"), ctrl_cal, c_cal),
        ]
        buf = io.StringIO()
        with mock.patch.object(cli, "discover_live_runs", return_value=live), mock.patch("sys.stdout", buf):
            rc = cli.main(["model", "only", "glm/anthropic-glm-5-4", "--run", "calendar-zoom"])
        self.assertEqual(rc, 0)
        c_wave.send.assert_not_called()
        c_cal.send.assert_called_once_with(
            "model.set",
            {
                "cascade": "glm/anthropic-glm-5-4",
                "clear_cooldowns": True,
                "only": True,
                "drain": True,
            },
        )
        self.assertIn("Updated tangram-calendar-zoom", buf.getvalue())

    def test_dag_lint_l031_prereqs(self) -> None:
        env_file = self.root / ".env.test"
        env_file.write_text("ZOOM_CLIENT_ID=present\n")
        dag_path = self.root / "dag.json"
        dag_path.write_text(json.dumps({
            "schemaVersion": 2,
            "prereqs": [
                {"id": "ZOOM_CLIENT_ID", "kind": "env", "env_var": "ZOOM_CLIENT_ID", "env_file": str(env_file)},
                {"id": "ZOOM_CLIENT_SECRET", "kind": "env", "env_var": "ZOOM_CLIENT_SECRET", "env_file": str(env_file)},
                {"id": "OAUTH_CONSOLE", "kind": "manual", "status": "pending", "description": "approve redirect URI"},
            ],
            "tasks": [],
        }))
        findings = dag_lint.lint_prereqs(dag_path)
        codes = [(f.code, f.task) for f in findings]
        self.assertEqual(codes, [("L031", "ZOOM_CLIENT_SECRET"), ("L031", "OAUTH_CONSOLE")])


if __name__ == "__main__":
    unittest.main()
