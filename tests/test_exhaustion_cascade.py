"""Tests for subscription-usage exhaustion detection, cascade failover, runtime cascade config,
and automatic pause/resume until limits refresh."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, exhaustion, models, protocol, providers, supervisor as sup_mod, worktrees as wt
from jbi.engine import Engine
from jbi.store import Changes, Store


class NoopHooks:
    def bootstrap_done(self, ok: bool, detail: str, commit: str | None) -> None: ...
    def task_merged(self, task: str, commit: str, patch: dict | None) -> None: ...
    def wave_completed(self, wave: int) -> None: ...
    def all_merged(self) -> None: ...
    def stopped(self, mode: str) -> None: ...


class FakeClock:
    def __init__(self, mono: float = 1000.0, wall: float = 1796100000.0) -> None:
        self.mono = mono
        self.wall = wall

    def monotonic(self) -> float:
        return self.mono

    def time(self) -> float:
        return self.wall

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self.wall += seconds


class ExhaustionDetectorTests(unittest.TestCase):
    def test_detects_claude_weekly_limit_with_resets_in(self) -> None:
        detail = (
            "ERROR: HTTP 429: You've hit your weekly limit · resets Dec 3, 12:30am (Asia/Kolkata) "
            "resets in 170043s (exit 1)"
        )
        ev = exhaustion.detect_exhaustion(detail, provider="claude", model="claude-opus-5-5", exit_code=1)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.scope, "provider")
        self.assertEqual(ev.reset_seconds, 170043.0)
        self.assertEqual(ev.cooldown_seconds, 170043.0 + exhaustion.QUOTA_RESET_MARGIN_S)
        self.assertFalse(ev.reset_estimated)

    def test_detects_claude_calendar_reset_without_resets_in(self) -> None:
        # 2026-12-01 06:00:00 UTC = 2026-12-01 11:30:00 Asia/Kolkata.
        # Dec 3, 12:30am Asia/Kolkata = 2026-12-02 19:00:00 UTC = +37 hours (133200s).
        now = datetime(2026, 12, 1, 6, 0, 0, tzinfo=timezone.utc)
        detail = "ERROR: HTTP 429: You've hit your weekly limit · resets Dec 3, 12:30am (Asia/Kolkata) (exit 1)"
        ev = exhaustion.detect_exhaustion(detail, provider="claude", model="claude-opus-5-5", exit_code=1, now=now)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.scope, "provider")
        self.assertEqual(ev.reset_seconds, 37 * 3600.0)
        self.assertFalse(ev.reset_estimated)

    def test_model_scoped_opus_limit_cools_only_lane(self) -> None:
        detail = "ERROR: HTTP 429: You've hit your opus limit · resets in 3600s (exit 1)"
        ev = exhaustion.detect_exhaustion(detail, provider="claude", model="claude-opus-5-5", exit_code=1)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.scope, "lane")
        self.assertEqual(ev.reset_seconds, 3600.0)

    def test_bare_hit_limit_without_parseable_reset_uses_fallback_cooldown(self) -> None:
        detail = "ERROR: HTTP 429: You've hit your weekly limit · resets 3pm (exit 1)"
        # quota_reset_seconds must still return None (no timezone guessed)
        self.assertIsNone(exhaustion.quota_reset_seconds(detail))
        # detect_exhaustion still catches subscription exhaustion with estimated cooldown
        ev = exhaustion.detect_exhaustion(detail, provider="claude", model="claude-opus-5-5", exit_code=1)
        self.assertIsNotNone(ev)
        self.assertTrue(ev.reset_estimated)
        self.assertEqual(ev.cooldown_seconds, exhaustion.QUOTA_FALLBACK_COOLDOWN_S)
        self.assertEqual(ev.scope, "provider")

    def test_detects_zai_1310_even_when_wrapped_by_transient_prefix(self) -> None:
        now = datetime(2026, 12, 1, 5, 22, 38, tzinfo=timezone.utc)  # 13:22:38 UTC+8 -> 14:52:38 is +5400s
        detail = (
            "ERROR: HTTP 429: API Error: Server is temporarily limiting requests (not your usage limit) · "
            "[1310][Weekly/Monthly Limit Exhausted. Your limit will reset at 2026-12-01 14:52:38][req] (exit 1)"
        )
        ev = exhaustion.detect_exhaustion(detail, provider="glm", model="anthropic-glm-5-4", exit_code=1, now=now)
        self.assertIsNotNone(ev)
        # Lane-scoped so local glm/anthropic-local-inkling-2-mini stays available when Z.ai quota is spent.
        self.assertEqual(ev.scope, "lane")
        self.assertEqual(ev.reset_seconds, 5400.0)

    def test_agy_third_party_limit_is_lane_scoped(self) -> None:
        detail = (
            "ERROR: ProtocolError: agy error: 5-hour third-party usage limit reached. "
            "Switch to Gemini models or wait for your limit to reset. Resets in 1h10m0s. (exit 1)"
        )
        ev = exhaustion.detect_exhaustion(detail, provider="agy", model="claude-opus-5-5-high", exit_code=1)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.scope, "lane")

    def test_detects_codex_json_usage_limit(self) -> None:
        detail = 'ERROR: HTTP 429: {"error":{"type":"usage_limit_reached","resets_in_seconds":7200}} (exit 1)'
        ev = exhaustion.detect_exhaustion(detail, provider="codex", model="gpt-6.1-sol", exit_code=1)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.reset_seconds, 7200.0)
        self.assertEqual(ev.scope, "provider")

    def test_detects_parallel_review_prefixed_exhaustion(self) -> None:
        detail = "review-cascade: ERROR: HTTP 429: You've hit your weekly limit resets in 1800s (exit 1)"
        ev = exhaustion.detect_exhaustion(detail, provider="claude", model="claude-opus-5-5", exit_code=1)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.reset_seconds, 1800.0)

    def test_ignores_transient_limits_plain_429_and_agent_text(self) -> None:
        for detail in (
            "ERROR: HTTP 429: Server is temporarily limiting requests (not your usage limit) (exit 1)",
            'ERROR: HTTP 429: {"type":"rate_limit_error"} (exit 1)',
            "ERROR: max_turns 200 reached\nLast agent text:\nERROR: HTTP 429: You've hit your weekly limit resets in 90h (exit 2)",
            "ERROR: before_run refused: dirty worktree (exit 1)",
            "ERROR: HTTP 429: You've hit your weekly limit resets in 100s (exit 0)",
        ):
            with self.subTest(detail=detail):
                self.assertIsNone(
                    exhaustion.detect_exhaustion(detail, provider="claude", model="claude-opus-5-5")
                )

    def test_review_findings_about_sign_in_are_not_a_provider_outage(self) -> None:
        """R02-B2a, 2026-12-26: "unauthenticated" in a finding gave five free review rounds on one commit."""
        for detail in (
            "review-cascade: HIGH: the route answers an unauthenticated caller with 200",
            "security: HIGH: no test covers a login required redirect\ntest-audit: the page says please sign in",
        ):
            with self.subTest(detail=detail):
                self.assertIsNone(exhaustion.detect_exhaustion(detail))
                self.assertFalse(sup_mod._is_session_outage(detail))

    def test_a_failed_process_that_asks_for_sign_in_is_an_outage(self) -> None:
        for detail, code in (
            ("Please sign in to Google Antigravity (exit 1)", None),
            ("Please sign in to Google Antigravity", 1),
            ("review-cascade: Please sign in to continue (exit 1)\nsecurity: HIGH: a finding", None),
        ):
            with self.subTest(detail=detail):
                ev = exhaustion.detect_exhaustion(detail, provider="agy", exit_code=code)
                self.assertIsNotNone(ev)
                self.assertTrue(ev.auth_reprobe)


class PersistentCooldownAndCascadeStatusTests(unittest.TestCase):
    def test_snapshot_and_restore_survives_restart_and_drops_expired(self) -> None:
        clock = FakeClock()
        cd1 = models.ProviderCooldowns(clock=clock.monotonic, wall_clock=clock.time)
        cd1.mark("claude/claude-opus-5-5", 3600.0, exhausted=True, reason="weekly limit", scope="provider")
        cd1.mark("agy/gemini-4-neon-high", 60.0, exhausted=True, reason="quota", scope="lane")
        snap = cd1.snapshot()

        clock.advance(120.0)  # agy expired, claude still has ~3480s
        cd2 = models.ProviderCooldowns(clock=clock.monotonic, wall_clock=clock.time)
        restored = cd2.restore(snap)
        self.assertEqual(restored, 1)
        self.assertTrue(cd2.cooling("claude/claude-opus-5-5"))
        self.assertFalse(cd2.cooling("agy/gemini-4-neon-high"))
        self.assertAlmostEqual(cd2.remaining("claude/claude-opus-5-5"), 3480.0, delta=1.0)

    def test_cascade_status_and_blocked_when_all_exhausted(self) -> None:
        clock = FakeClock()
        cd = models.ProviderCooldowns(clock=clock.monotonic, wall_clock=clock.time)
        state = {
            "config": {
                "profile": "balanced",
                "provider_cascade": [
                    {"provider": "claude", "model": "claude-opus-5-5"},
                    {"provider": "agy", "model": "gemini-4-neon-high"},
                    {"provider": "agy", "model": "gemini-4-hydrogen-high"},
                ],
            },
            "accounts": {
                "claude": {"enabled": True, "status": "ok"},
                "agy": {"enabled": True, "status": "ok"},
                "glm": {"enabled": True, "status": "ok"},
            },
        }
        # Initially rung 1 is active
        cs0 = models.cascade_status(state, cd)
        self.assertFalse(cs0.all_exhausted)
        self.assertEqual((cs0.active.provider, cs0.active.model), ("claude", "claude-opus-5-5"))

        # Exhaust rung 1 -> rung 2 active
        cd.mark("claude/claude-opus-5-5", 7200.0, exhausted=True, reason="weekly", scope="provider")
        cd.mark("claude", 7200.0, exhausted=True, reason="weekly", scope="provider")
        cs1 = models.cascade_status(state, cd)
        self.assertFalse(cs1.all_exhausted)
        self.assertEqual((cs1.active.provider, cs1.active.model), ("agy", "gemini-4-neon-high"))

        # Exhaust rung 2 (lane-only) -> rung 3 active
        cd.mark("agy/gemini-4-neon-high", 1800.0, exhausted=True, reason="neon quota", scope="lane")
        cs2 = models.cascade_status(state, cd)
        self.assertFalse(cs2.all_exhausted)
        self.assertEqual((cs2.active.provider, cs2.active.model), ("agy", "gemini-4-hydrogen-high"))

        # Exhaust rung 3 -> ALL exhausted; earliest refresh is 1800s (agy/gemini-4-neon-high)
        cd.mark("agy/gemini-4-hydrogen-high", 3600.0, exhausted=True, reason="hydrogen quota", scope="lane")
        cs3 = models.cascade_status(state, cd)
        self.assertTrue(cs3.all_exhausted)
        self.assertIsNone(cs3.active)
        self.assertAlmostEqual(cs3.earliest_reset_s, 1800.0, delta=1.0)
        # Never jumps off cascade onto unconfigured glm
        picked = models.select(state, "implement", cooldowns=cd)
        self.assertEqual((picked.provider, picked.model), ("agy", "gemini-4-neon-high"))
        # blocked() reports pause with refresh time
        reason = models.blocked(state, cooldowns=cd)
        self.assertIsNotNone(reason)
        self.assertIn("all cascade models exhausted", reason)

        # Advance past 1800s -> agy/gemini-4-neon-high refreshes, no longer blocked!
        clock.advance(1805.0)
        self.assertIsNone(models.blocked(state, cooldowns=cd))
        cs4 = models.cascade_status(state, cd)
        self.assertFalse(cs4.all_exhausted)
        self.assertEqual((cs4.active.provider, cs4.active.model), ("agy", "gemini-4-neon-high"))

    def test_cascade_providers_accepts_shorthand(self) -> None:
        self.assertEqual(
            cli.cascade_providers("claude/claude-opus-5-5,agy/gemini-4-neon-high,glm:anthropic-glm-5-3"),
            {"claude", "agy", "glm"},
        )


class SupervisorCascadePauseAndResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-exhaust-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = self.tmp / "repo"
        wt.init_repo(self.repo)
        (self.repo / "README.md").write_text("hi\n", encoding="utf-8")
        wt.commit_all(self.repo, "init")
        self.run_dir = self.tmp / "run"
        self.run_dir.mkdir()
        initial = protocol.initial_state(
            "r-ex", "2026-12-01T00:00:00Z", name="ex", mode="existing",
            target=str(self.repo), max_sessions=2, lanes=1, tmux="tmux",
        )
        initial["run"]["phase"] = "execute"
        initial["config"]["rigor"] = "vibe"
        initial["config"]["provider_cascade"] = [
            {"provider": "claude", "model": "claude-opus-5-5"},
            {"provider": "agy", "model": "gemini-4-neon-high"},
        ]
        initial["accounts"] = {
            "claude": {"label": "Claude", "enabled": True, "status": "ok", "detail": "", "checked": None, "models": []},
            "agy": {"label": "Agy", "enabled": True, "status": "ok", "detail": "", "checked": None, "models": []},
            "glm": {"label": "GLM", "enabled": True, "status": "ok", "detail": "", "checked": None, "models": []},
        }
        initial["plan"] = {
            "revision": 1, "rough_prd": "", "prd": {},
            "tasks": {
                "T1": {
                    "id": "T1", "title": "Task 1", "goal": "Do work",
                    "deps": [], "acceptance": "true", "owns": ["README.md"],
                    "components": [], "wave": 1, "status": "ready",
                    "stage": None, "attempts": 0, "override": {},
                    "branch": "jbi/T1", "commit": None, "receipt": None,
                }
            },
            "order": ["T1"], "waves": [["T1"]],
        }
        self.store = Store(self.run_dir / "run.db", initial)
        self.addCleanup(self.store.close)
        self.clock = FakeClock()
        self.sup = sup_mod.Supervisor(self.store, NoopHooks(), self.run_dir, repo=self.repo, use_tmux=False)
        self.sup.cooldowns = models.ProviderCooldowns(clock=self.clock.monotonic, wall_clock=self.clock.time)
        self.engine = Engine(self.store, lambda *a, **k: "", runtime=self.sup)

    def _fake_stage_runner(self, outcomes: list[tuple[str, str, bool, str]]):
        """Return a fake `_run_stage` that asserts selected (provider, model), simulates `_maybe_cool_lane`,
        and records every dispatched (provider, model)."""
        seen: list[tuple[str, str]] = []
        idx = {"i": 0}

        def fake_run_stage(task, stage, level, worktree, findings):
            state = self.store.snapshot()[1]
            choice = models.select(state, stage.role, task=task, attempts=task.get("attempts", 0),
                                   cooldowns=self.sup.cooldowns)
            seen.append((choice.provider, choice.model))
            if stage.role == "merge":
                self.sup._task_update(task["id"], status="merged", commit=wt.head(worktree, "HEAD") or "abc")
                return True, "merged", None
            if stage.role != "implement":
                return True, "ok", choice.model
            i = idx["i"]
            idx["i"] += 1
            exp_p, exp_m, ok, detail = outcomes[i]
            self.assertEqual((choice.provider, choice.model), (exp_p, exp_m))
            if not ok:
                sess = sup_mod.Session(
                    sid=f"s-T1-implement-{i}", task="T1", role="implement",
                    status_path=Path("/dev/null"), window=None,
                    status={"exit_code": 1, "turns": 0},
                )
                self.sup._maybe_cool_lane("T1", choice, sess, detail)
            return ok, detail, choice.model

        return seen, fake_run_stage

    def test_auto_switches_to_next_cascade_model_without_burning_attempts(self) -> None:
        seen, fake_stage = self._fake_stage_runner([
            ("claude", "claude-opus-5-5", False,
             "ERROR: HTTP 429: You've hit your weekly limit resets in 7200s (exit 1)"),
            ("agy", "gemini-4-neon-high", True, "BRIEF T1 | uncommitted | PASS"),
        ])
        with mock.patch.object(self.sup, "_run_stage", side_effect=fake_stage), \
             mock.patch.object(self.sup, "_sync_with_origin_base", return_value=(True, [])):
            self.sup._run_task_body("T1")

        task = self.store.read("/plan/tasks/T1")
        self.assertEqual(task["status"], "merged")
        self.assertEqual(task["attempts"], 0)
        self.assertEqual(seen[:2], [("claude", "claude-opus-5-5"), ("agy", "gemini-4-neon-high")])
        self.assertEqual(self.store.read("/requests"), {})
        self.assertIsNone(self.store.read("/run/quota_pause"))
        # Cooldown was persisted in the store
        saved_cd = self.store.read("/config/cooldowns")
        self.assertIn("claude/claude-opus-5-5", saved_cd)
        self.assertTrue(saved_cd["claude/claude-opus-5-5"]["exhausted"])

    def test_all_cascade_models_exhausted_pauses_then_resumes_on_refresh(self) -> None:
        seen, fake_stage = self._fake_stage_runner([
            ("claude", "claude-opus-5-5", False,
             "ERROR: HTTP 429: You've hit your weekly limit resets in 7200s (exit 1)"),
            ("agy", "gemini-4-neon-high", False,
             "ERROR: HTTP 429: Individual quota reached. Resets in 600s (exit 1)"),
        ])
        with mock.patch.object(self.sup, "_run_stage", side_effect=fake_stage), \
             mock.patch.object(self.sup, "_sync_with_origin_base", return_value=(True, [])):
            self.sup._run_task_body("T1")

        task = self.store.read("/plan/tasks/T1")
        self.assertEqual(task["status"], "waiting-model")
        self.assertEqual(task["attempts"], 0)
        self.assertEqual(self.store.read("/requests"), {})
        qp = self.store.read("/run/quota_pause")
        self.assertIsInstance(qp, dict)
        self.assertTrue(qp["paused"])
        self.assertIsNotNone(qp["resume_at"])
        # While paused, _reconcile_quota_pause returns True and _admit starts nothing
        self.assertTrue(self.sup._reconcile_quota_pause())
        self.sup._admit()
        self.assertNotIn("T1", self.sup._running)

        # Advance past agy's reset (600 + 300 margin = 900s) -> pause clears automatically!
        self.clock.advance(905.0)
        self.assertFalse(self.sup._reconcile_quota_pause())
        self.assertIsNone(self.store.read("/run/quota_pause"))
        self.assertFalse(self.sup.cooldowns.cooling("agy/gemini-4-neon-high"))
        self.assertTrue(self.sup.cooldowns.cooling("claude/claude-opus-5-5"))

    def test_runtime_cascade_update_unpauses_while_keeping_existing_exhaustion(self) -> None:
        # Exhaust both startup cascade models
        self.sup.cooldowns.mark("claude/claude-opus-5-5", 7200.0, exhausted=True, reason="weekly", scope="provider")
        self.sup.cooldowns.mark("claude", 7200.0, exhausted=True, reason="weekly", scope="provider")
        self.sup.cooldowns.mark("agy/gemini-4-neon-high", 3600.0, exhausted=True, reason="quota", scope="provider")
        self.sup.cooldowns.mark("agy", 3600.0, exhausted=True, reason="quota", scope="provider")
        self.sup._persist_cooldowns()
        self.assertTrue(self.sup._reconcile_quota_pause())
        self.assertTrue((self.store.read("/run/quota_pause") or {}).get("paused"))

        # Operator updates cascade at runtime keeping known cooldowns, adding glm/anthropic-glm-5-3
        res = self.engine.submit({
            "id": "cmd-rt-1",
            "type": "model.set",
            "payload": {
                "cascade": "claude/claude-opus-5-5,agy/gemini-4-neon-high,glm/anthropic-glm-5-3",
                "clear_cooldowns": False,
            },
        })
        self.assertTrue(res["accepted"])
        # Claude & Agy stay exhausted, quota_pause cleared, glm is active!
        self.assertTrue(self.sup.cooldowns.cooling("claude/claude-opus-5-5"))
        self.assertTrue(self.sup.cooldowns.cooling("agy/gemini-4-neon-high"))
        self.assertIsNone(self.store.read("/run/quota_pause"))
        cs = models.cascade_status(self.store.snapshot()[1], self.sup.cooldowns)
        self.assertFalse(cs.all_exhausted)
        self.assertEqual((cs.active.provider, cs.active.model), ("glm", "anthropic-glm-5-3"))

    def test_runtime_cascade_update_reprobes_failed_provider(self) -> None:
        # Simulate boot race where glm failed initial probe
        self.store.commit(
            "account.status",
            Changes().set("accounts", "glm", {
                "label": "GLM", "enabled": True, "status": "failed",
                "detail": "URLError", "checked": None, "models": [],
            }),
            {"provider": "glm"},
        )
        ok_probe = providers.ProbeResult("ok", "4 GLM models", ["anthropic-glm-5-3"])
        with mock.patch.object(providers, "probe", return_value=ok_probe) as mocked_probe:
            res = self.engine.submit({
                "id": "cmd-rt-probe",
                "type": "model.set",
                "payload": {"cascade": "glm/anthropic-glm-5-3", "clear_cooldowns": False},
            })
        self.assertTrue(res["accepted"])
        mocked_probe.assert_called_once_with("glm")
        self.assertEqual(self.store.read("/accounts/glm/status"), "ok")

    def test_persisted_cooldowns_survive_new_supervisor_restart(self) -> None:
        # Persist cooldowns with real wall-clock timestamps in the future
        real_cd = models.ProviderCooldowns()
        real_cd.mark("claude/claude-opus-5-5", 3600.0, exhausted=True, reason="weekly", scope="provider")
        real_cd.mark("claude", 3600.0, exhausted=True, reason="weekly", scope="provider")
        real_cd.mark("agy/gemini-4-neon-high", 1800.0, exhausted=True, reason="quota", scope="provider")
        real_cd.mark("agy", 1800.0, exhausted=True, reason="quota", scope="provider")
        self.store.commit("run.config", Changes().set("config", "cooldowns", real_cd.snapshot()), {})

        # Fresh supervisor simulates process restart
        sup2 = sup_mod.Supervisor(self.store, NoopHooks(), self.run_dir, repo=self.repo, use_tmux=False)
        self.assertTrue(sup2.cooldowns.cooling("claude/claude-opus-5-5"))
        self.assertTrue(sup2.cooldowns.cooling("agy/gemini-4-neon-high"))
        self.assertTrue(sup2._reconcile_quota_pause())
        self.assertTrue((self.store.read("/run/quota_pause") or {}).get("paused"))

    def test_four_rung_cascade_traverses_past_three_exhausted_models(self) -> None:
        self.engine.submit({
            "id": "cmd-4rung",
            "type": "model.set",
            "payload": {
                "cascade": (
                    "claude/claude-opus-5-5,claude/claude-sonnet-5-5,"
                    "agy/gemini-4-neon-high,glm/anthropic-glm-5-3"
                ),
            },
        })
        seen, fake_stage = self._fake_stage_runner([
            # Rung 1: model-scoped opus limit -> falls to rung 2 (claude-sonnet-5-5)!
            ("claude", "claude-opus-5-5", False,
             "ERROR: HTTP 429: You've hit your opus limit resets in 7200s (exit 1)"),
            # Rung 2: weekly limit -> cools claude provider, falls to rung 3 (agy/neon)!
            ("claude", "claude-sonnet-5-5", False,
             "ERROR: HTTP 429: You've hit your weekly limit resets in 7200s (exit 1)"),
            # Rung 3: agy quota -> falls to rung 4 (glm/anthropic-glm-5-3)!
            ("agy", "gemini-4-neon-high", False,
             "ERROR: HTTP 429: Individual quota reached. Resets in 3600s (exit 1)"),
            # Rung 4 succeeds!
            ("glm", "anthropic-glm-5-3", True, "BRIEF T1 | uncommitted | PASS"),
        ])
        with mock.patch.object(self.sup, "_run_stage", side_effect=fake_stage), \
             mock.patch.object(self.sup, "_sync_with_origin_base", return_value=(True, [])):
            self.sup._run_task_body("T1")

        task = self.store.read("/plan/tasks/T1")
        self.assertEqual(task["status"], "merged")
        self.assertEqual(task["attempts"], 0)
        self.assertEqual(
            seen[:4],
            [
                ("claude", "claude-opus-5-5"),
                ("claude", "claude-sonnet-5-5"),
                ("agy", "gemini-4-neon-high"),
                ("glm", "anthropic-glm-5-3"),
            ],
        )

    def test_cli_model_show_reports_exhaustion_and_quota_pause(self) -> None:
        real_cd = models.ProviderCooldowns()
        real_cd.mark("claude/claude-opus-5-5", 3600.0, exhausted=True, reason="weekly", scope="provider")
        real_cd.mark("claude", 3600.0, exhausted=True, reason="weekly", scope="provider")
        fake_client = mock.MagicMock()
        fake_client.state.return_value = {
            "state": {
                "config": {
                    "profile": "balanced",
                    "provider_cascade": [
                        {"provider": "claude", "model": "claude-opus-5-5"},
                        {"provider": "agy", "model": "gemini-4-neon-high"},
                    ],
                    "cooldowns": real_cd.snapshot(),
                },
                "accounts": {
                    "claude": {"enabled": True, "status": "ok"},
                    "agy": {"enabled": True, "status": "ok"},
                },
                "run": {"quota_pause": None},
            }
        }
        import io
        buf = io.StringIO()
        with mock.patch.object(cli, "run_client", return_value=fake_client), \
             mock.patch("sys.stdout", buf):
            rc = cli.main(["model", "--show"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["active_model"], {"provider": "agy", "model": "gemini-4-neon-high"})
        self.assertFalse(data["all_exhausted"])
        self.assertIn("claude/claude-opus-5-5", data["cooldowns"])
        self.assertEqual(data["rungs"][0]["state"], "exhausted")
        self.assertEqual(data["rungs"][1]["state"], "ready")


if __name__ == "__main__":
    unittest.main()
