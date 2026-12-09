"""Unit tests for lossless model switchover in JBI."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from jbi import exhaustion, models, rigor, supervisor, worktrees as wt


class LosslessSwitchoverTests(unittest.TestCase):
    def test_claude_subscription_billing_error_is_provider_exhaustion(self) -> None:
        detail = (
            "ERROR: Claude Code can't use your Claude subscription, usually because a payment is past due "
            "· Pay or renew at https://claude.ai/settings/billing (exit 1)"
        )
        ev = exhaustion.detect_exhaustion(
            detail, provider="claude", model="claude-opus-5-5", exit_code=1,
            now=datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc),
        )
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.scope, "provider")

    def test_zero_work_error_detects_zero_token_exit_without_turns_field(self) -> None:
        choice = models.Choice(provider="claude", model="claude-opus-5-5", tier="high")
        sess = SimpleNamespace(status={
            "exit_code": 1,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        })
        self.assertTrue(supervisor.Supervisor._is_zero_work_error(choice, sess, "some cli error"))
        # Productive turn with tokens consumed is NOT a zero-work crash
        sess_prod = SimpleNamespace(status={
            "exit_code": 1,
            "usage": {"input_tokens": 1200, "output_tokens": 300},
        })
        self.assertFalse(supervisor.Supervisor._is_zero_work_error(choice, sess_prod, "some error"))
        # Environment before_run refusal never cools provider
        self.assertFalse(supervisor.Supervisor._is_zero_work_error(choice, sess, "before_run refused: dirty"))

    def test_provider_exhaustion_preserves_raw_error_and_writes_handoff_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            wt.init_repo(repo)
            (repo / "a.txt").write_text("base\n", encoding="utf-8")
            wt.commit_all(repo, "init")

            run_dir = root / "run"
            (run_dir / "receipts").mkdir(parents=True)
            (run_dir / "briefs").mkdir(parents=True)

            sup = object.__new__(supervisor.Supervisor)
            sup.run_dir = run_dir
            sup.branch = "main"
            sup.base_branch = "main"
            sup.provider_pool = None
            sup.cooldowns = models.ProviderCooldowns()
            sup._guard_failed = set()
            sup._zero_work_reroute = set()
            sup.tracking = SimpleNamespace(record_commit=lambda tid, sha: None)
            sup._task_update = lambda tid, **kw: None
            sup._task_lease = lambda tid, w: None
            sup._store_lite_spec = lambda *a, **kw: None
            sup._persist_cooldowns = lambda: None
            sup._stopping = None
            sup.services_config = None
            sup.store = SimpleNamespace(
                snapshot=lambda: (1, {
                    "config": {
                        "rigor": "standard",
                        "provider_cascade": [
                            {"provider": "claude", "model": "claude-opus-5-5"},
                            {"provider": "agy", "model": "gemini-4-neon-high"},
                        ],
                    }
                }),
                read=lambda path: "main" if "branch" in path else None,
                log=lambda *a, **kw: None,
            )

            # Simulate an implement session that edited a.txt, then hit Claude quota limit
            def fake_run_session(*a, **kw):
                (repo / "a.txt").write_text("base\nwip edit from opus\n", encoding="utf-8")
                return SimpleNamespace(status={
                    "exit_code": 1,
                    "final_text": "ERROR: You've hit your 5-hour limit · resets Dec 3, 10:00pm (Asia/Kolkata)",
                    "usage": {"input_tokens": 500, "output_tokens": 200},
                })

            sup.run_session = fake_run_session
            task = {"id": "T1", "title": "Test", "attempts": 2, "owns": ["a.txt"]}
            stage = rigor.Stage("implement", "implement", "Implement")
            prior_findings = ["Fix failing assertion in a.txt"]

            with mock.patch.object(supervisor.agents, "command", return_value=["true"]):
                ok, detail, model_used = sup._agent_stage(
                    task, stage, repo, prior_findings, discard=False,
                    forced_choice=models.Choice("claude", "claude-opus-5-5", "high"),
                )

            self.assertFalse(ok)
            self.assertEqual(model_used, "claude-opus-5-5")
            # Raw exhaustion error MUST survive (not overwritten by prior_findings)
            self.assertIn("5-hour limit", detail)
            self.assertIsNotNone(exhaustion.detect_exhaustion(detail, now=datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)))
            # WIP edit MUST be committed in git
            self.assertIn("wip edit from opus", (repo / "a.txt").read_text(encoding="utf-8"))
            self.assertEqual(wt.dirty_paths(repo), [])
            # Handoff checkpoint MUST exist and NOT have been unlinked
            ckpt = run_dir / "checkpoints" / "T1.json"
            self.assertTrue(ckpt.is_file())
            data = json.loads(ckpt.read_text(encoding="utf-8"))
            self.assertEqual(data["reason"], "quota-switchover")
            self.assertEqual(data["provider"], "claude")
            self.assertEqual(data["model"], "claude-opus-5-5")
            self.assertIn("a.txt", data["files"])
            self.assertTrue(data["commit"])


if __name__ == "__main__":
    unittest.main()
