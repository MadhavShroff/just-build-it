"""A pause during a base sync starts no agent, and a conflict resolver gets fresh package builds (2026-12-25)."""

from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import worktrees as wt
from tests.test_autonomous_recovery import _advance_origin, _git, _make_repo_with_origin, _make_supervisor

SRC = "src/t1.ts"
TASK = {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": [SRC], "acceptance": "true"}


def test_a_pause_during_the_sync_starts_no_agent(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], rigor_level="vibe", name="pause-sync")
    try:
        def sync(tid, worktree, base):
            sup._task_update(tid, status="paused")
            return False, ["conflict resolver interrupted; its finished files are saved"]

        sup._sync_with_origin_base = sync
        sup._run_stage = mock.Mock(return_value=(True, "", None))
        sup._run_task_body("T1")
        sup._run_stage.assert_not_called()
        assert store.read("/plan/tasks/T1/status") == "paused"
    finally:
        store.close()
        sup.tracking.close()


def test_packages_are_built_before_the_resolver_starts(tmp_path: Path) -> None:
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / SRC).parent.mkdir(parents=True, exist_ok=True)
    (repo / SRC).write_text("export const x = 0;\n")
    base = wt.commit_all(repo, "seed")
    _git(repo, "push", "-q", "origin", "develop:develop")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], name="resolver-build")
    try:
        tree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(tree, repo)
        (tree / SRC).write_text("export const x = 'task';\n")
        head = wt.commit_all(tree, "task")
        sup._task_lease("T1", tree)
        sup.tracking.record_commit("T1", head)
        _advance_origin(tmp_path, origin, SRC, "export const x = 'origin';\n", branch="develop")
        order: list[str] = []

        def agent(task, stage, path, findings, **kw):
            order.append("agent")
            (path / SRC).write_text("export const x = 'merged';\n")
            return True, "resolved", "claude-opus-5-6"

        def build(path, **kw):
            order.append("build" if "tg-contracts" in (kw.get("only_packages") or ()) else "other")
            return []

        sup._agent_stage = agent
        sup._run_acceptance_command = mock.Mock(return_value=(True, "exit 0"))
        with mock.patch.object(wt, "refresh_linked_workspace_dists", side_effect=build):
            ok, findings = sup._sync_with_origin_base("T1", tree, "develop")
        assert ok, findings
        assert order[:2] == ["build", "agent"]
    finally:
        store.close()
        sup.tracking.close()


def _fail_with_git_error(tmp_path: Path, name: str, status: str) -> dict:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], name=name)
    try:
        def body(tid):
            sup._task_update(tid, status=status, findings=["a review finding"])
            raise wt.GitError("index.lock: File exists")

        sup._run_task_body = body
        sup._run_task("T1")
        return store.read("/plan/tasks/T1")
    finally:
        store.close()
        sup.tracking.close()


def test_a_git_error_does_not_cancel_a_pause(tmp_path: Path) -> None:
    task = _fail_with_git_error(tmp_path, "pause-git-error", "paused")
    assert (task["status"], task["findings"]) == ("paused", ["a review finding"])


def test_a_git_error_keeps_the_review_findings(tmp_path: Path) -> None:
    task = _fail_with_git_error(tmp_path, "git-error", "running")
    assert task["status"] == "ready"
    assert task["findings"][1:] == ["a review finding"]
