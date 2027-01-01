"""The muse-local provider (brief muse-wire, 2026-12-20).

Muse Glimmer 1.5 serves the OpenAI wire on 127.0.0.1:8940/v1 and has no
/v1/messages route, while the lite harness posts Anthropic-shaped turns to
`{base}/v1/messages`. The provider therefore resolves to the loopback
Anthropic-to-OpenAI adapter on 127.0.0.1:8942, carries a constant placeholder
key that never reaches Muse, and reads no real credential. These tests pin the
provider rules and prove that no other provider changed.
"""

from __future__ import annotations

import unittest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import credentials


class MuseLocalProviderTests(unittest.TestCase):
    def test_default_base_is_the_loopback_adapter(self) -> None:
        key, headers, upstream = credentials.take_from_environment(
            {credentials.PROVIDER_ENV_VAR: "muse-local"})
        self.assertEqual(upstream, "http://127.0.0.1:8942")
        self.assertEqual(key, credentials.MUSE_LOCAL_DUMMY_KEY)
        self.assertEqual(headers, {})

    def test_the_env_override_path_matches_openai_compatible(self) -> None:
        key, _headers, upstream = credentials.take_from_environment(
            {credentials.PROVIDER_ENV_VAR: "muse-local", "JBI_OPENAI_BASE_URL": "http://127.0.0.1:8942"})
        self.assertEqual(upstream, "http://127.0.0.1:8942")
        _key, _headers, upstream = credentials.take_from_environment(
            {credentials.PROVIDER_ENV_VAR: "muse-local", "OPENAI_BASE_URL": "http://127.0.0.1:8999"})
        self.assertEqual(upstream, "http://127.0.0.1:8999")
        _key, _headers, upstream = credentials.take_from_environment(
            {credentials.PROVIDER_ENV_VAR: "muse-local", "JBI_OPENAI_BASE_URL": "http://127.0.0.1:8942",
             "OPENAI_BASE_URL": "http://127.0.0.1:8999"})
        self.assertEqual(upstream, "http://127.0.0.1:8942")

    def test_no_real_credential_is_read(self) -> None:
        env = {credentials.PROVIDER_ENV_VAR: "muse-local",
               "OPENAI_API_KEY": "sk-real-openai-credential",
               "CLAUDE_MUX_API_KEY": "sk-real-mux-credential"}
        key, _headers, _upstream = credentials.take_from_environment(env)
        self.assertEqual(key, credentials.MUSE_LOCAL_DUMMY_KEY)
        self.assertNotIn("sk-real", key)

    def test_the_placeholder_key_is_a_constant_not_a_secret(self) -> None:
        self.assertEqual(credentials.MUSE_LOCAL_DUMMY_KEY, "sk-muse-local-placeholder")

    def test_the_neutral_child_never_carries_the_provider_choice(self) -> None:
        self.assertIn(credentials.PROVIDER_ENV_VAR, credentials.STRIPPED)

    def test_the_case_of_the_provider_name_is_normalized(self) -> None:
        _key, _headers, upstream = credentials.take_from_environment(
            {credentials.PROVIDER_ENV_VAR: "  Muse-Local "})
        self.assertEqual(upstream, "http://127.0.0.1:8942")


class NoOtherProviderChangedTests(unittest.TestCase):
    def test_the_default_provider_is_unchanged(self) -> None:
        key, headers, upstream = credentials.take_from_environment({})
        self.assertEqual(upstream, credentials.DEFAULT_BASE_URL)
        self.assertEqual(key, "")
        self.assertEqual(headers, {})

    def test_openai_compatible_keeps_its_own_default(self) -> None:
        _key, _headers, upstream = credentials.take_from_environment(
            {credentials.PROVIDER_ENV_VAR: "openai-compatible"})
        self.assertEqual(upstream, credentials.DEFAULT_BASE_URL)

    def test_claude_still_refuses_the_broker(self) -> None:
        with self.assertRaises(credentials.BrokerError):
            credentials.take_from_environment({credentials.PROVIDER_ENV_VAR: "claude"})

    def test_codex_still_refuses_the_broker(self) -> None:
        with self.assertRaises(credentials.BrokerError):
            credentials.take_from_environment({credentials.PROVIDER_ENV_VAR: "codex"})


if __name__ == "__main__":
    unittest.main()
