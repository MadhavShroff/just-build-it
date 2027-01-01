"""An acceptance run that reaches its time limit says so, and the next run gets more time (2026-12-28)."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import rigor, worktrees as wt
from tests.test_services_round2b import _make_repo_with_origin, _make_supervisor

CUT = {"stage": "acceptance", "failure_sig": "exit timeout"}


@pytest.mark.parametrize("effort, history, limit", [
    ("M", [], 900.0),
    ("M", [{"stage": "acceptance", "failure_sig": "exit <n>"}, {"stage": "implement", "failure_sig": "exit timeout"}], 900.0),
    ("M", [CUT], 1500.0),
    ("M", [CUT, {"stage": "acceptance", "failure_sig": "exit <n>"}, CUT], 1800.0),
    ("M", [CUT] * 5, 1800.0),
    ("XL", [CUT], 1800.0),
])
def test_a_run_that_was_cut_gets_the_next_limit(tmp_path: Path, effort: str, history: list, limit: float) -> None:
    _origin, repo, base = _make_repo_with_origin(tmp_path)
    sup, store = _make_supervisor(tmp_path, repo, [
        {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"}],
        rigor_level="vibe", name="limit")
    try:
        tree = wt.restore_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(tree, repo)
        task = {**store.read("/plan/tasks/A"), "effort": effort, "attempt_history": history}
        with mock.patch("jbi.supervisor.run_command",
                        return_value=mock.MagicMock(returncode=None, output="a harmless warning")) as run, \
             mock.patch("claude_mux_lite.sandbox.acceptance_argv", return_value=["true"]):
            ok, detail = sup._run_acceptance_command(task, tree)
        assert run.call_args.kwargs["timeout"] == limit
        assert not ok and detail.splitlines()[0] == "exit timeout"
        assert f"limit of {limit:g} s" in detail and "a harmless warning" in detail
    finally:
        store.close()
        sup.tracking.close()
