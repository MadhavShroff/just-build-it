"""The glm provider (the fleet gateway) and the quota-reset cooldown.

Founder order 2026-11-28: wave-5 moves to smaller implementer models while the
Gemini quota is spent (reset in about 113 hours) and the raw-HTTP Claude lane
answers 429. GLM reaches the run only through the fleet gateway, whose token lives
in ~/.secrets/glm-proxy.env. These tests pin the credential rules and the cooldown.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from claude_mux_lite import credentials
from claude_mux_lite import sandbox
from jbi import cli, models, providers, supervisor as sup_mod
from jbi.store import Store
from jbi.supervisor import Session


def _env_file(folder: Path, text: str, mode: int = 0o600) -> Path:
    path = folder / "glm-proxy.env"
    path.write_text(text, encoding="utf-8")
    os.chmod(path, mode)
    return path


GOOD = "GLM_PROXY_TOKEN=tok-abc\nGLM_PROXY_BIND=127.0.0.9\nGLM_PROXY_PORT=8945\n"


class GatewayCredentialTests(unittest.TestCase):
    def test_reads_base_and_token_from_the_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _env_file(Path(tmp), "# comment\nexport " + GOOD)
            base, token = credentials.glm_gateway({credentials.GLM_ENV_FILE_VAR: str(path)})
        self.assertEqual(base, "http://127.0.0.9:8945")
        self.assertEqual(token, "tok-abc")

    def test_refuses_a_file_open_to_group_or_other(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _env_file(Path(tmp), GOOD, mode=0o644)
            with self.assertRaises(credentials.BrokerError):
                credentials.glm_gateway({credentials.GLM_ENV_FILE_VAR: str(path)})

    def test_refuses_a_missing_file_and_missing_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(credentials.BrokerError):
                credentials.glm_gateway({credentials.GLM_ENV_FILE_VAR: str(Path(tmp) / "absent")})
            path = _env_file(Path(tmp), "GLM_PROXY_TOKEN=x\nGLM_PROXY_BIND=h\n")
            with self.assertRaises(credentials.BrokerError):
                credentials.glm_gateway({credentials.GLM_ENV_FILE_VAR: str(path)})
            path = _env_file(Path(tmp), "GLM_PROXY_TOKEN=x\nGLM_PROXY_BIND=h\nGLM_PROXY_PORT=80;x\n")
            with self.assertRaises(credentials.BrokerError):
                credentials.glm_gateway({credentials.GLM_ENV_FILE_VAR: str(path)})

    def test_broker_sends_the_token_header_and_never_a_claude_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _env_file(Path(tmp), GOOD)
            env = {credentials.PROVIDER_ENV_VAR: "glm", credentials.GLM_ENV_FILE_VAR: str(path),
                   "CLAUDE_MUX_API_KEY": "sk-ant-should-not-travel",
                   "ANTHROPIC_BASE_URL": "https://api.anthropic.com"}
            key, headers, upstream = credentials.take_from_environment(env)
        self.assertEqual(key, "")
        self.assertEqual(headers, {credentials.GLM_TOKEN_HEADER: "tok-abc"})
        self.assertEqual(upstream, "http://127.0.0.9:8945")

    def test_an_inherited_base_url_cannot_redirect_a_glm_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _env_file(Path(tmp), GOOD)
            env = {credentials.PROVIDER_ENV_VAR: "glm", credentials.GLM_ENV_FILE_VAR: str(path),
                   "CLAUDE_MUX_BASE_URL": "https://elsewhere.example", "CLAUDE_MUX_API_KEY": "sk-ant-x"}
            with self.assertRaises(credentials.BrokerError):
                credentials.take_from_environment(env)

    def test_the_bash_sandbox_hides_the_secrets_directory(self) -> None:
        self.assertIn(".secrets", sandbox.MASKED_HOME_DIRS)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / ".secrets").mkdir()
            args = sandbox.secret_mask_args(Path(tmp))
        self.assertIn(str(Path(tmp) / ".secrets"), args)

    def test_glm_is_an_agent_provider_with_tiers(self) -> None:
        self.assertIn("glm", models.AGENT_PROVIDERS)
        tiers = models.catalog()["providers"]["glm"]["models"]
        self.assertEqual(tiers["S"], "anthropic-glm-5-3")
        self.assertEqual(tiers["L"], "anthropic-glm-5-4")


class GatewayProbeTests(unittest.TestCase):
    def _probe(self, payload: dict) -> providers.ProbeResult:
        body = json.dumps(payload).encode()

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self, *_):
                return body

        with tempfile.TemporaryDirectory() as tmp:
            path = _env_file(Path(tmp), GOOD)
            seen = {}

            def fake_open(request, timeout=None):
                seen["url"] = request.full_url
                seen["header"] = request.get_header(credentials.GLM_TOKEN_HEADER.capitalize())
                return Response()

            with mock.patch.dict(os.environ, {credentials.GLM_ENV_FILE_VAR: str(path)}), \
                    mock.patch.object(providers.urllib.request, "urlopen", fake_open):
                result = providers.probe("glm")
        self.assertEqual(seen["url"], "http://127.0.0.9:8945/v1/models")
        self.assertEqual(seen["header"], "tok-abc")
        return result

    def test_probe_lists_only_glm_models(self) -> None:
        result = self._probe({"data": [{"id": "anthropic-glm-5-3"}, {"id": "anthropic-morph-kimik31"}]})
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.models, ["anthropic-glm-5-3"])
        self.assertNotIn("tok-abc", result.detail)

    def test_probe_fails_when_the_gateway_lists_no_glm(self) -> None:
        self.assertEqual(self._probe({"data": [{"id": "anthropic-morph-kimik31"}]}).status, "failed")

    def test_probe_is_missing_without_the_env_file(self) -> None:
        with mock.patch.dict(os.environ, {credentials.GLM_ENV_FILE_VAR: "/nonexistent/glm.env"}):
            self.assertEqual(providers.probe("glm").status, "missing")


AGY_QUOTA = ('ERROR: HTTP 429: error: Individual quota reached. Please upgrade your subscription '
             'to increase your limits. Resets in 113h33m28s.\nAGY_ERROR: {"status":"RESOURCE_EXHAUSTED"}')


ZAI_QUOTA = ('ERROR: HTTP 429: {"type":"error","error":{"type":"rate_limit_error","code":"1308","message":'
             '"[1308][Usage limit reached for 5 hour. Your limit will reset at 2026-11-29 02:45:22]'
             '[2026112902302987093d6fcdb444dd]"},"request_id":"2026112902302987093d6fcdb444dd"}')


class QuotaResetTests(unittest.TestCase):
    def test_parses_the_stated_reset(self) -> None:
        self.assertEqual(sup_mod._quota_reset_seconds(AGY_QUOTA), 113 * 3600 + 33 * 60 + 28)
        self.assertEqual(sup_mod._quota_reset_seconds("ERROR: HTTP 429: quota. Resets in 2d 4h"), 2 * 86400 + 4 * 3600)

    def test_ignores_text_that_is_not_the_harness_429_line(self) -> None:
        for text in ("the cache resets in 5m after a test run",
                     "ERROR: HTTP 429: rate_limit_error",
                     "error at line 1429: counter resets in 2h",
                     "disk quota test: cache resets in 3d",
                     "ERROR: HTTP 503: overloaded. Resets in 2h",
                     "FAIL suite: expected 429, got 200. Retry resets in 1h"):
            self.assertIsNone(sup_mod._quota_reset_seconds(text), text)

    def test_reads_the_zai_clock_time_as_utc_plus_8(self) -> None:
        now = datetime(2026, 11, 28, 18, 30, 29, tzinfo=timezone.utc)
        self.assertEqual(sup_mod._quota_reset_seconds(ZAI_QUOTA, now=now), 893.0)

    def test_a_passed_zai_reset_returns_none(self) -> None:
        now = datetime(2026, 11, 28, 18, 46, 0, tzinfo=timezone.utc)
        self.assertIsNone(sup_mod._quota_reset_seconds(ZAI_QUOTA, now=now))

    def test_reset_at_outside_the_harness_429_line_returns_none(self) -> None:
        now = datetime(2026, 11, 28, 18, 30, 29, tzinfo=timezone.utc)
        text = ZAI_QUOTA.replace("ERROR: HTTP 429: ", "task output: ")
        self.assertIsNone(sup_mod._quota_reset_seconds(text, now=now))

    def test_a_garbled_reset_at_stamp_returns_none(self) -> None:
        # Opus verify F1, 2026-11-29: fromisoformat raised, and the uncaught error failed the task for good.
        now = datetime(2026, 11, 28, 18, 30, 29, tzinfo=timezone.utc)
        for stamp in ("2026-13-45 02:45:22", "2026-11-29 24:00:00", "2026-02-30 01:00:00", "0001-01-01 00:00:00"):
            text = f"ERROR: HTTP 429: Your limit will reset at {stamp}"
            self.assertIsNone(sup_mod._quota_reset_seconds(text, now=now), stamp)

    def test_resets_in_wins_over_reset_at(self) -> None:
        now = datetime(2026, 11, 28, 18, 30, 29, tzinfo=timezone.utc)
        text = "ERROR: HTTP 429: quota. Resets in 2h. Your limit will reset at 2026-11-29 02:45:22"
        self.assertEqual(sup_mod._quota_reset_seconds(text, now=now), 7200.0)

    def test_reads_milliseconds_as_milliseconds(self) -> None:
        self.assertEqual(sup_mod._quota_reset_seconds("ERROR: HTTP 429: quota. Resets in 500ms"), 0.5)

    def test_caps_a_garbled_reset(self) -> None:
        self.assertEqual(sup_mod._quota_reset_seconds("ERROR: HTTP 429: quota. Resets in 9999h"),
                         sup_mod.QUOTA_RESET_CEILING_S)

    def _cool(self, detail: str) -> models.ProviderCooldowns:
        fake = mock.Mock()
        fake.cooldowns = models.ProviderCooldowns()
        session = Session(sid="s", task="T", role="implement", status_path=Path("/dev/null"), window=None,
                          status={"exit_code": 1, "turns": 0})
        sup_mod.Supervisor._maybe_cool_lane(fake, "T", models.Choice("agy", "gemini-4-neon-medium", "S"),
                                            session, detail)
        return fake.cooldowns

    def test_a_quota_failure_cools_the_agy_model_lane_without_blocking_sibling_models(self) -> None:
        cooldowns = self._cool(AGY_QUOTA)
        self.assertFalse(cooldowns.cooling("agy"))
        self.assertTrue(cooldowns.cooling("agy/gemini-4-neon-medium"))
        self.assertGreater(cooldowns.remaining("agy/gemini-4-neon-medium"), 113 * 3600)
        self.assertFalse(math.isinf(cooldowns.remaining("agy/gemini-4-neon-medium")))
        self.assertFalse(cooldowns.cooling("agy/gemini-4-hydrogen-high"))

    def test_a_plain_429_still_cools_only_the_lane_for_two_minutes(self) -> None:
        cooldowns = self._cool('ERROR: HTTP 429: {"type":"rate_limit_error"}')
        self.assertFalse(cooldowns.cooling("agy"))
        self.assertTrue(cooldowns.cooling("agy/gemini-4-neon-medium"))
        self.assertLessEqual(cooldowns.remaining("agy/gemini-4-neon-medium"), 120.0)

    def _cool_turns(self, detail: str, turns: int) -> models.ProviderCooldowns:
        fake = mock.Mock()
        fake.cooldowns = models.ProviderCooldowns()
        session = Session(sid="s", task="T", role="implement", status_path=Path("/dev/null"), window=None,
                          status={"exit_code": 2, "turns": turns})
        sup_mod.Supervisor._maybe_cool_lane(fake, "T", models.Choice("claude", "claude-sonnet-5-5", "S"),
                                            session, detail)
        return fake.cooldowns

    def test_agent_text_after_the_marker_never_cools_a_lane(self) -> None:
        # Verify2 M1 and #43 F6: the agent block is task output. Neither its quota line nor a token cools a lane.
        for detail in ("ERROR: max_turns 200 reached\nLast agent text:\nERROR: HTTP 429: x resets in 150h\n"
                       "429 quota (exit 2)",
                       "ERROR: timeout\nLast agent text:\n> the 429 quota test passes (exit 124)"):
            with self.subTest(detail=detail):
                cooldowns = self._cool_turns(detail, turns=12)
                self.assertEqual(cooldowns.lanes(), {})
                self.assertFalse(cooldowns.cooling("claude"))
                self.assertFalse(cooldowns.cooling("claude/claude-sonnet-5-5"))

    def test_the_real_zai_line_before_an_agent_block_still_cools_until_the_reset(self) -> None:
        fake_now = datetime(2026, 11, 28, 18, 30, 29, tzinfo=timezone.utc)

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return fake_now
        detail = ZAI_QUOTA + "\nLast agent text:\n> I was reading src/a.py (exit 1)"
        with mock.patch.object(sup_mod, "datetime", Clock):
            cooldowns = self._cool_turns(detail, turns=3)
        until = 893.0 + sup_mod.QUOTA_RESET_MARGIN_S
        self.assertTrue(cooldowns.cooling("claude"))
        self.assertAlmostEqual(cooldowns.remaining("claude"), until, delta=5)
        self.assertAlmostEqual(cooldowns.remaining("claude/claude-sonnet-5-5"), until, delta=5)


class Fix3PermanentAndLaneTests(unittest.TestCase):
    """fix3 F2, F3 and LOW-2 (verify3-A MEDIUM-2, LOW-3; verify3-B LOW-2)."""

    def _cool(self, detail: str, code: int) -> dict:
        fake = mock.Mock()
        fake.cooldowns = models.ProviderCooldowns()
        session = Session(sid="s", task="T", role="implement", status_path=Path("/dev/null"), window=None,
                          status={"exit_code": code, "turns": 4})
        sup_mod.Supervisor._maybe_cool_lane(fake, "T", models.Choice("claude", "claude-sonnet-5-5", "S"),
                                            session, detail)
        return fake.cooldowns.lanes()

    def test_f2_agent_text_naming_invalid_model_retires_nothing(self):
        for detail, code in (("ERROR: timeout\nLast agent text:\n> I fixed the handler for an invalid_model "
                              "reply (exit 124)", 124),
                             ("The provider returns model not recognized for old ids. (exit 0)", 0),
                             ("no valid receipt (exit 1); fixed invalid_model handling in src/llm.py", 1)):
            with self.subTest(detail=detail):
                self.assertFalse(sup_mod._permanent_model_error(detail), detail)
                self.assertEqual(self._cool(detail, code), {}, detail)

    def test_f2_a_real_cli_model_error_still_retires_the_lane(self):
        detail = ("ERROR: There's an issue with the selected model (claude-sonnet-5-5). It may not exist: "
                  "model not recognized (exit 1)")
        self.assertTrue(sup_mod._permanent_model_error(detail))
        self.assertEqual(self._cool(detail, 1), {"claude/claude-sonnet-5-5": math.inf})

    def test_f2_an_agent_invalid_model_text_burns_the_attempt(self):
        self._burn("ERROR: timeout\nLast agent text:\n> I fixed the handler for an invalid_model reply (exit 124)",
                   guard=False)

    def test_low1_a_guard_error_with_an_agent_file_name_burns_the_attempt(self):
        """verify4-B LOW-1: the real _agent_stage guard path, with an unowned file "ERROR: invalid_model.txt"."""
        self._burn(None, guard=True)

    def _burn(self, text, *, guard: bool):
        import shutil
        import subprocess
        from jbi import protocol, waves
        from jbi import worktrees as wt
        tmp = Path(tempfile.mkdtemp(prefix="jbi-fix3-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        repo = tmp / "repo"
        repo.mkdir()
        for args in (["init", "-q", "-b", "main"], ["commit", "-q", "--allow-empty", "-m", "base"]):
            subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True)
        base = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                              text=True).stdout.strip()
        state = protocol.initial_state("r-f2", "now", name="d", mode="existing", target=str(repo),
                                       max_sessions=1, lanes=1, tmux="")
        state["plan"] = waves.compile_plan([{"id": "T1", "title": "A", "goal": "g", "deps": [],
                                             "owns": ["src/a.txt"], "acceptance": "true"}], 1)
        run_dir = tmp / "run"
        run_dir.mkdir()
        store = Store(run_dir / "s.db", state)
        self.addCleanup(store.close)
        from tests.test_wave4_blockers import _NoopHooks
        sup = sup_mod.Supervisor(store, _NoopHooks(), run_dir, repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)
        worktree = wt.create_worktree(repo, "T1", base, run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        calls: list[str] = []

        real_agent_stage = sup._agent_stage

        def fake_agent_session(*args, **kwargs):
            (worktree / "ERROR: invalid_model.txt").write_text("x\n")
            return Session(sid="s", task="T1", role="implement", status_path=Path("/dev/null"), window=None,
                           status={"exit_code": 0, "turns": 3})

        def fake_run_stage(task, stage, level, worktree, findings):
            calls.append(stage.name)
            if len(calls) == 1:
                if guard:
                    with mock.patch.object(sup, "run_session", fake_agent_session), \
                            mock.patch.object(sup, "_task_lease", lambda *a, **k: None), \
                            mock.patch.object(sup, "_store_lite_spec", lambda *a, **k: Path("/dev/null")), \
                            mock.patch.object(models, "select",
                                              lambda *a, **k: models.Choice("claude", "claude-sonnet-5-5", "S")):
                        got = real_agent_stage(task, stage, worktree, findings)
                    self.assertIn("ERROR: invalid_model", got[1])
                    return got
                return False, text, "m"
            return True, "ok", "m"
        with mock.patch.object(sup, "_run_stage", fake_run_stage), \
                mock.patch.object(sup, "_merge", lambda *a, **k: True):
            sup._run_task_body("T1")
        task = store.read("/plan/tasks/T1")
        if guard:
            self.assertEqual(task.get("attempts", 0), 1, "agent text made a free permanent reroute")
        else:
            # Changed 2026-12-24 (audit R5): a session that ends with no receipt is an infrastructure
            # fault. It counts there, waits, and still gets no free reroute.
            self.assertEqual((task.get("attempts", 0), task.get("infra_faults"), len(calls)), (0, 1, 1),
                             "agent text made a free permanent reroute")

    def test_f3_a_provider_only_entry_skips_its_cooled_tier_lane(self):
        state = {"config": {"profile": "balanced",
                            "provider_cascade": [{"provider": "glm"}, {"provider": "claude"}]},
                 "accounts": {"glm": {"enabled": True, "status": "ok"},
                              "claude": {"enabled": True, "status": "ok"}}}
        first = models.select(state, "implement", cooldowns=models.ProviderCooldowns())
        self.assertEqual(first.provider, "glm")
        for seconds in (120.0, math.inf):
            with self.subTest(seconds=seconds):
                cooldowns = models.ProviderCooldowns()
                cooldowns.mark(f"glm/{first.model}", seconds)
                chosen = models.select(state, "implement", cooldowns=cooldowns)
                self.assertFalse(cooldowns.cooling(f"{chosen.provider}/{chosen.model}"), chosen)
                self.assertEqual(chosen.provider, "claude")

    def test_low2_a_quoted_ok_line_never_widens_the_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            worktree = Path(tmp)
            (worktree / "src").mkdir()
            (worktree / "src" / "x.test.ts").write_text("x\n")
            for detail in ("ERROR: timeout\nLast agent text:\n> ok 1 - src/x.test.ts passes",
                           "ok 1 - src/x.test.ts passes"):
                with self.subTest(detail=detail):
                    self.assertEqual(sup_mod._extract_widenable_paths(detail, worktree, ["src/a.ts"]), [])


class ReviewerSeedingTests(unittest.TestCase):
    """A default agy run must enable every provider the reviewer map names (2026-11-28 review)."""

    def _store(self, tmp: str) -> Store:
        store = Store(Path(tmp) / "s.db", {"run": {"id": "r"}, "accounts": {}, "timeline": [],
                                           "config": {}, "plan": {"tasks": {}}, "sessions": {}})
        self.addCleanup(store.close)
        return store

    def test_a_fresh_default_run_enables_the_reviewer_providers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_obj = cli.Run.__new__(cli.Run)
            run_obj.store = self._store(tmp)
            run_obj._seed_accounts(offline=False, agent_provider="agy", cascade=None)
            for provider, _model in models.reviewer_overrides().values():
                self.assertTrue(run_obj.store.read(f"/accounts/{provider}/enabled"), provider)

    def test_a_resumed_run_enables_the_reviewer_providers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = self._store(tmp)
            cli.prepare_resume(store)
            for provider, _model in models.reviewer_overrides().values():
                self.assertTrue(store.read(f"/accounts/{provider}/enabled"), provider)

    def test_an_offline_run_still_enables_only_the_simulator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_obj = cli.Run.__new__(cli.Run)
            run_obj.store = self._store(tmp)
            run_obj._seed_accounts(offline=True, agent_provider="agy", cascade=None)
            self.assertFalse(run_obj.store.read("/accounts/glm/enabled"))
            self.assertTrue(run_obj.store.read("/accounts/simulator/enabled"))


class ReviewerMapTests(unittest.TestCase):
    def test_reviewer_models_are_distinct_from_each_other_and_the_cascade_reviewer(self) -> None:
        reviewers = models.reviewer_overrides()
        chosen = [reviewers[name] for name in ("review-ds-1", "review-ds-2", "review-ds-3")]
        self.assertEqual(len(set(chosen)), 3)
        cascade_reviewer = ("glm", models.catalog()["providers"]["glm"]["models"]["L"])
        self.assertNotIn(cascade_reviewer, chosen)
        for provider, model in chosen:
            self.assertIn(model, models.catalog()["providers"][provider]["models"].values()
                          if provider != "glm" else
                          ("anthropic-glm-5-3", "anthropic-glm-5-turbo", "anthropic-glm-5-3-flash"))


class DefaultRunReviewFanoutTests(unittest.TestCase):
    """The review step of a default agy run reads on four distinct models (2026-11-28 review, Q4)."""

    def test_four_distinct_reviewer_models_after_default_seeding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "s.db", {"run": {"id": "r"}, "accounts": {}, "timeline": [],
                                               "config": {"profile": "balanced"}, "plan": {"tasks": {}},
                                               "sessions": {}})
            self.addCleanup(store.close)
            run_obj = cli.Run.__new__(cli.Run)
            run_obj.store = store
            run_obj._seed_accounts(offline=False, agent_provider="agy", cascade=None)
            state = store.snapshot()[1]
            for name in state["accounts"]:
                state["accounts"][name]["status"] = "ok"
            cooldowns = models.ProviderCooldowns()
            reviewers = models.reviewer_overrides()
            picks = {}
            for stage in ("review-cascade", "review-ds-1", "review-ds-2", "review-ds-3"):
                choice = models.select(state, "review", cooldowns=cooldowns)
                override = reviewers.get(stage)
                if override is not None and override[0] in models.usable(state):
                    choice = models.Choice(override[0], override[1], choice.tier)
                picks[stage] = (choice.provider, choice.model)
        self.assertEqual(len(set(picks.values())), 4, picks)


if __name__ == "__main__":
    unittest.main()
