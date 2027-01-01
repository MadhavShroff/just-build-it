"""A conflict resolver that reports a red acceptance keeps its merge (2026-12-25: S03-B1b, S01-B5b)."""
from __future__ import annotations

from pathlib import Path

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import worktrees as wt
from tests.test_autonomous_recovery import _advance_origin, _git, _make_repo_with_origin, _make_supervisor

BLOCKER = "the suite needs a production build"
GONE = "src/gone.ts"


def _setup(tmp_path: Path):
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / "src").mkdir(exist_ok=True)
    (repo / "src/a.ts").write_text("export const a = 0;\n")
    (repo / GONE).write_text("export const g = 0;\n")
    base = wt.commit_all(repo, "seed")
    _git(repo, "push", "-q", "origin", "develop:develop")
    task = {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/**"], "acceptance": f"test ! -e {GONE} && false"}
    sup, store = _make_supervisor(tmp_path, repo, [task], name="solved", base_branch="develop", enable_agy=True)
    tree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")
    wt.pin_git_metadata(tree, repo)
    (tree / "src/a.ts").write_text("export const a = 1;\n")
    sup._task_lease("T1", tree)
    sup.tracking.record_commit("T1", wt.commit_all(tree, "task"))
    tip = _advance_origin(tmp_path, origin, "src/a.ts", "export const a = 2;\n", branch="develop")
    sup._run_acceptance_command = lambda task, tree: (False, "exit 1\nacceptance is red")
    return sup, store, tree, tip


@pytest.mark.parametrize("receipt, solve, kept", [
    (f"BRIEF T1 | uncommitted | FAIL\n{BLOCKER}\n", True, True),
    (f"BRIEF T1 | uncommitted | FAIL\n{BLOCKER}\n", False, False),      # conflict markers stay
    (None, True, False),                                               # a dead session proves nothing
])
def test_only_a_solved_merge_with_a_report_is_kept(tmp_path: Path, receipt: str | None, solve: bool, kept: bool) -> None:
    sup, store, tree, tip = _setup(tmp_path)
    try:
        before = wt.head(tree, "HEAD")
        old = tmp_path / "old.md"                       # the report of an earlier stage
        old.write_text("BRIEF T1 | uncommitted | PASS\nfine\n")
        sup._task_update("T1", receipt=str(old))

        def agent(task, stage, path, findings, **_kw):
            if solve:
                (tree / "src/a.ts").write_text("export const a = 3;\n")
            (tree / GONE).unlink()
            if receipt is not None:
                file = tmp_path / "receipt.md"
                file.write_text(receipt)
                sup._task_update("T1", receipt=str(file))
            return False, BLOCKER, "m"

        sup._agent_stage = agent
        places = []
        sup.model_slots.return_to_line = lambda run, task: places.append((run, task))
        ok, findings = sup._sync_with_origin_base("T1", tree, "develop")
        assert not ok
        assert places == ([(store.read("/run/id"), "T1")] if kept else [])
        assert not wt.merge_in_progress(tree)
        assert findings
        if kept:
            assert BLOCKER in "\n".join(findings) and "acceptance is red" in "\n".join(findings)
            assert wt.dirty_paths(tree) == []
            assert wt.is_ancestor(tree, tip, "HEAD")
            assert "a = 3" in (tree / "src/a.ts").read_text()
            assert GONE not in wt.git(tree, "ls-files").splitlines()
        else:
            assert wt.head(tree, "HEAD") == before
    finally:
        store.close()
        sup.tracking.close()


def test_an_abort_always_closes_the_merge(tmp_path: Path) -> None:
    """Git refuses `merge --abort` when a file that the merge brought was changed again."""
    sup, store, tree, tip = _setup(tmp_path)
    try:
        _git(tree, "fetch", "-q", "origin")
        clean, conflicted = wt.start_merge_no_commit(tree, tip)
        assert not clean and conflicted
        (tree / GONE).write_text("staged\n")
        _git(tree, "add", GONE)
        (tree / GONE).write_text("and changed again\n")
        wt.abort_merge(tree)
        assert not wt.merge_in_progress(tree)
        assert wt.dirty_paths(tree) == []
    finally:
        store.close()
        sup.tracking.close()


def test_the_next_resolver_gets_the_finished_files_of_a_failed_session(tmp_path: Path) -> None:
    """2026-12-26: S04-B3b solved a merge in 95 minutes and ended at the turn limit. The next session began again."""
    sup, store, tree, _tip = _setup(tmp_path)
    try:
        seen = []

        def agent(task, stage, path, findings, **_kw):
            seen.append((tree / "src/a.ts").read_text())
            (tree / "src/a.ts").write_text("export const a = 3;\n")
            return False, "unproductive read-only spin", "m"

        sup._agent_stage = agent
        for _ in range(2):
            ok, _findings = sup._sync_with_origin_base("T1", tree, "develop")
            assert not ok and not wt.merge_in_progress(tree)
        assert "<<<<<<<" in seen[0]
        assert seen[1] == "export const a = 3;\n"
    finally:
        store.close()
        sup.tracking.close()
