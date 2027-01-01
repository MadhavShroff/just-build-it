"""The start preflight and the model list: a known model runs, and an old mark goes when it is wrong."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import models, protocol, providers
from jbi.store import Changes, Store
from jbi.supervisor import Supervisor

REASON = "not in provider live model list"
SONNET = "claude/claude-sonnet-5-6"
OPUS = "claude/claude-opus-5-6"          # in the list of each version
GONE = "claude/claude-gone-1-0"


class _NoopHooks:
    def bootstrap_finished(self, *args):
        pass

    task_merged = wave_completed = all_merged = stopped = bootstrap_finished


def _mark(reason: str = REASON, **extra) -> dict:
    return {"remaining_s": None, "until_epoch": None, "reset_at": None, "exhausted": False, "retired": True,
            "scheduled": False, "reason": reason, "scope": "lane", "reprobe": False, **extra}


def _claude_cli(argv, *args, **kwargs):
    """Answer `claude auth status`. No other command may run."""
    assert argv == ["claude", "auth", "status"], argv
    return subprocess.CompletedProcess(argv, 0, json.dumps({"loggedIn": True, "authMethod": "claude.ai"}), "")


class PreflightModelListTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="jbi-preflight-")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for patch in (mock.patch.object(providers, "_run", _claude_cli),
                      mock.patch.object(providers.shutil, "which", lambda cli: f"/bin/{cli}"),
                      mock.patch.object(models, "reviewer_overrides", lambda: {}),
                      mock.patch.dict("os.environ", {"JBI_HOME": str(self.tmp)})):
            patch.start()
            self.addCleanup(patch.stop)

    def _start(self, *named: str, stored: dict | None = None, enabled: bool = True) -> Supervisor:
        """A supervisor with an invented run id that has loaded `stored` and done the preflight."""
        run_dir = self.tmp / "runs" / "r-invented-preflight"
        run_dir.mkdir(parents=True)
        state = protocol.initial_state("r-invented-preflight", "now", name="demo", mode="existing",
                                       target=str(self.tmp), max_sessions=2, lanes=1, tmux="")
        state["config"]["role_cascades"] = {
            "implement": [dict(zip(("provider", "model"), lane.split("/"))) for lane in named]}
        state["config"]["cooldowns"] = stored or {}
        state["accounts"] = {"claude": {**providers.blank_account("claude"), "enabled": enabled, "status": "ok"}}
        self.store = Store(run_dir / "run.db", state)
        self.addCleanup(self.store.close)
        sup = Supervisor(self.store, _NoopHooks(), run_dir, self.tmp, use_tmux=False)
        sup._preflight_models()
        return sup

    def _stored(self) -> dict:
        return self.store.read("/config/cooldowns") or {}

    def test_sonnet_5_6_is_usable_after_a_start(self) -> None:
        sup = self._start(SONNET, OPUS)
        self.assertFalse(sup.cooldowns.cooling(SONNET))
        self.assertEqual(self._stored(), {})
        active = models.cascade_status(self.store.snapshot()[1], sup.cooldowns, role="implement").active
        self.assertEqual((active.provider, active.model), ("claude", "claude-sonnet-5-6"))

    def test_a_known_model_is_in_no_tier(self) -> None:
        self.assertIn("claude-sonnet-5-6", providers.probe("claude").models)
        self.assertEqual(models.catalog()["providers"]["claude"]["models"], {
            "XL": "claude-opus-5-6", "L": "claude-opus-5-5", "S": "claude-sonnet-5-5", "XS": "claude-haiku-5-5"})

    def test_a_stored_mark_goes_when_the_model_is_in_the_list(self) -> None:
        sup = self._start(OPUS, stored={OPUS: _mark()})
        self.assertFalse(sup.cooldowns.cooling(OPUS))
        self.assertNotIn(OPUS, self._stored())

    def test_a_stored_mark_goes_also_when_no_cascade_names_the_model(self) -> None:
        lane = "claude/claude-opus-5-5"
        sup = self._start(OPUS, stored={lane: _mark()})
        self.assertFalse(sup.cooldowns.cooling(lane))
        self.assertNotIn(lane, self._stored())

    # Each test below holds one mark that must stay and one wrong mark that must go.

    def test_a_disabled_account_is_not_probed_for_a_stored_mark(self) -> None:
        with mock.patch.object(providers, "probe", side_effect=AssertionError("probe")):
            sup = self._start(stored={OPUS: _mark()}, enabled=False)
        self.assertTrue(sup.cooldowns.cooling(OPUS))
        account = self.store.read("/accounts/claude")
        self.store.commit("account.status", Changes().set("accounts", "claude", {**account, "enabled": True}), {})
        sup._preflight_models()
        self.assertFalse(sup.cooldowns.cooling(OPUS))

    def test_a_mark_with_another_reason_stays(self) -> None:
        other = "claude/claude-opus-5-5"
        sup = self._start(OPUS, other, stored={OPUS: _mark(), other: _mark("retired by provider")})
        self.assertEqual(self._stored(), {other: _mark("retired by provider")})
        # Such a mark alone also starts no probe.
        self.store.commit("run.config", Changes().set("config", "role_cascades", {}), {})
        with mock.patch.object(providers, "probe", side_effect=AssertionError("probe")):
            sup._preflight_models()

    def test_an_absent_model_keeps_the_first_reason_of_its_mark(self) -> None:
        # With the reason of the preflight, a later start would free a model that the provider retired.
        self._start(GONE, stored={GONE: _mark("retired by provider")})
        self.assertEqual(self._stored()[GONE]["reason"], "retired by provider")

    def test_an_operator_pause_stays_and_no_line_says_that_it_went(self) -> None:
        other = "claude/claude-opus-5-5"
        with mock.patch.object(Store, "log", autospec=True, side_effect=Store.log) as log:
            self._start(OPUS, other, stored={OPUS: _mark(), other: _mark(scheduled=True)})
        self.assertEqual(set(self._stored()), {other})
        lines = [call.args[2] for call in log.call_args_list if "the stored mark is removed" in call.args[2]]
        self.assertEqual(len(lines), 1)
        self.assertIn(OPUS, lines[0])

    def test_an_absent_model_is_cooled_and_its_stored_mark_stays(self) -> None:
        old = "claude/claude-old-1-0"
        sup = self._start(GONE, old, OPUS, stored={old: _mark(), OPUS: _mark()})
        self.assertEqual(sup.cooldowns.lanes(), {GONE: math.inf, old: math.inf})
        self.assertEqual(self._stored(), {GONE: _mark(), old: _mark()})

    def test_an_empty_list_changes_no_mark(self) -> None:
        with mock.patch.object(providers, "probe", lambda name: providers.ProbeResult("ok", "", [])):
            sup = self._start("claude/claude-opus-5-5", stored={OPUS: _mark()})
        self.assertEqual(set(sup.cooldowns.lanes()), {OPUS})
        sup._preflight_models()
        self.assertEqual(sup.cooldowns.lanes(), {})


if __name__ == "__main__":
    unittest.main()
