"""Unit tests for per-role model cascades (e.g. Opus 5.5 implementer + Fable 5.2 reviewer/verifier)."""
from __future__ import annotations

import unittest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import models


class RoleCascadeTests(unittest.TestCase):
    def test_role_cascade_selects_fable_for_review_and_opus_for_implement(self) -> None:
        state = {
            "config": {
                "profile": "balanced",
                "provider_cascade": [
                    {"provider": "claude", "model": "claude-opus-5-5"},
                    {"provider": "agy", "model": "gemini-4-neon-high"},
                ],
                "role_cascades": {
                    "review": [
                        {"provider": "claude", "model": "claude-fable-5-2"},
                        {"provider": "claude", "model": "claude-opus-5-5"},
                    ],
                    "security": [
                        {"provider": "claude", "model": "claude-fable-5-2"},
                        {"provider": "claude", "model": "claude-opus-5-5"},
                    ],
                },
            },
            "accounts": {
                "claude": {"enabled": True, "status": "ok"},
                "agy": {"enabled": True, "status": "ok"},
            },
        }
        impl = models.select(state, "implement")
        self.assertEqual((impl.provider, impl.model), ("claude", "claude-opus-5-5"))

        rev = models.select(state, "review")
        self.assertEqual((rev.provider, rev.model), ("claude", "claude-fable-5-2"))

        sec = models.select(state, "security")
        self.assertEqual((sec.provider, sec.model), ("claude", "claude-fable-5-2"))

        # If Fable 5.2 cools down, review falls back to Opus 5.5 automatically.
        cd = models.ProviderCooldowns()
        cd.mark("claude/claude-fable-5-2", 300.0, exhausted=True)
        rev_fb = models.select(state, "review", cooldowns=cd)
        self.assertEqual((rev_fb.provider, rev_fb.model), ("claude", "claude-opus-5-5"))


if __name__ == "__main__":
    unittest.main()
