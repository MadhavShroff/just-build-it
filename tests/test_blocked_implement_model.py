"""The operator blocks a frontier model for implementation: no resolver turn and no escalation runs on it.

2026-12-26: the order was 0 Opus implement streams. The conflict resolver still started Opus, and each live model
switch then stopped that session, so D06-B4h lost its merge three times.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import rigor, worktrees as wt
from tests.test_autonomous_recovery import _advance_origin, _git, _make_repo_with_origin, _make_supervisor

BLOCK = [f"implement:{p}/{m}" for p, m in rigor.FRONTIER_ESCALATION_MODELS]


@pytest.fixture
def caps(tmp_path: Path, monkeypatch):
    path = tmp_path / "caps.json"
    monkeypatch.setenv("JBI_MODEL_CAPS_FILE", str(path))
    monkeypatch.setenv("JBI_MODEL_SLOTS_DIR", str(tmp_path / "slots"))
    return lambda blocked: path.write_text(json.dumps({"glm-5-4": 4, "blocked": blocked}))


def _run(tmp_path: Path):
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    return repo, *_make_supervisor(
        tmp_path, repo, [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="vibe", name="blocked", base_branch="develop", enable_agy=True)


@pytest.mark.parametrize("blocked, forced", [(BLOCK, False), ([], True)])
def test_the_resolver_uses_the_implement_cascade_when_the_model_is_blocked(tmp_path, caps, blocked, forced) -> None:
    caps(blocked)
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / "src").mkdir(exist_ok=True)
    (repo / "src/t1.ts").write_text("base\n")
    base = wt.commit_all(repo, "seed")
    _git(repo, "push", "-q", "origin", "develop:develop")
    sup, store = _make_supervisor(
        tmp_path, repo, [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="fast", name="blocked", base_branch="develop", enable_agy=True)
    try:
        worktree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        (worktree / "src/t1.ts").write_text("task\n")
        head = wt.commit_all(worktree, "T1")
        sup._task_lease("T1", worktree)
        sup._task_update("T1", commit=head)
        sup.tracking.record_commit("T1", head)
        _advance_origin(tmp_path, origin, "src/t1.ts", "upstream\n", branch="develop")
        used = []

        def turn(task, stage, path, findings, *, state, choice, **_kw):
            used.append(f"{choice.provider}/{choice.model}")
            (path / "src/t1.ts").write_text("both\n")
            return True, "resolved", choice.model

        sup._agent_stage_with_choice = turn
        sup._run_acceptance_command = MagicMock(return_value=(True, "exit 0"))
        synced, _ = sup._sync_with_origin_base("T1", worktree, "develop")
        assert synced and len(used) == 1
        assert (used[0] != "glm/glm-5-4") is forced
    finally:
        store.close()
        sup.tracking.close()


def test_a_blocked_model_gets_no_escalation_but_the_cascade_can_order_it(tmp_path, caps) -> None:
    caps(BLOCK)
    _repo, sup, store = _run(tmp_path)
    try:
        assert not sup._frontier_escalation_available()
        assert sup._frontier_resolver_available()          # the resolver still runs, on the cascade
        used = []

        def turn(task, stage, path, findings, *, state, choice, **_kw):
            used.append(choice.model)
            return (False, f"distinct failure {'abc'[len(used)]}", choice.model) if len(used) < 3 else (True, "ok", choice.model)

        sup._agent_stage_with_choice = turn
        sup._merge = MagicMock(return_value=True)
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))
        sup._run_task_body("T1")
        assert used and not any(m in {x for _p, x in rigor.FRONTIER_ESCALATION_MODELS} for m in used)
        p, m = rigor.FRONTIER_ESCALATION_MODELS[0]
        store.state["config"]["role_cascades"]["implement"].append({"provider": p, "model": m})
        assert sup._frontier_models() == [(p, m)]
    finally:
        store.close()
        sup.tracking.close()
