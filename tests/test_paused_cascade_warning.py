"""A model update must report a cascade model that an operator pause keeps out."""
from types import SimpleNamespace

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli

QWEN = "glm/anthropic-local-qwen4-35b-a3b"
PAUSE = {"scheduled": True, "until_epoch": 2113372471.0, "exhausted": True, "reset_at": "2036-12-20T07:54:31Z", "reason": "operator pause"}


def _state(cooldowns: dict) -> dict:
    cascade = [{"provider": "glm", "model": "anthropic-glm-5-4"},
               {"provider": "glm", "model": "anthropic-local-qwen4-35b-a3b"}]
    return {"run": {"id": "r-1", "name": "demo"}, "accounts": {},
            "config": {"provider_cascade": cascade, "role_cascades": {"implement": cascade}, "cooldowns": cooldowns}}


def _run(monkeypatch, capsys, cooldowns: dict, tokens: list[str]) -> str:
    client = SimpleNamespace(state=lambda: {"state": _state(cooldowns)}, send=lambda *_a: {"accepted": True})
    monkeypatch.setattr(cli, "_resolve_live_targets", lambda **_k: [(None, client)])
    args = SimpleNamespace(cascade=tokens, show=not tokens, all_runs=True, run_spec=None, run_dir=None, json=False)
    assert cli._model_command(args) == 0
    return capsys.readouterr().out


def test_update_reports_a_paused_model(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, {QWEN: PAUSE}, ["glm/anthropic-glm-5-4", QWEN])
    assert f"WARNING: {QWEN} is in a cascade but PAUSED until 2036-12-20T07:54:31Z (operator pause)" in out
    assert f"jbi provider resume {QWEN}" in out


def test_show_reports_a_paused_model(monkeypatch, capsys):
    assert f"WARNING: {QWEN}" in _run(monkeypatch, capsys, {QWEN: PAUSE}, [])


def test_a_quota_limit_or_an_unused_pause_gives_no_warning(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, {QWEN: {**PAUSE, "scheduled": False}, "codex": PAUSE}, [QWEN])
    assert "WARNING" not in out
