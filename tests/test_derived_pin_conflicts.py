"""A conflict in computed hash lines needs no agent (2026-12-25: 27 of 37 resolver runs had only this file)."""

import json
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import worktrees as wt
from tests.test_autonomous_recovery import _advance_origin, _git, _make_repo_with_origin, _make_supervisor

PIN = "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json"
TASK = {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}


def _doc(char: str, version: int = 1) -> str:
    return json.dumps({"manifest": {"version": version, "storeRegistryHash": char * 64,
                                    # The real file has these lines between the two hashes, so git makes two conflicts.
                                    "secretVersionRefs": [{"name": n, "versionRef": f"vault/{n}"} for n in "xyz"]},
                       "manifestDigest": char * 64}, indent=2) + "\n"


def _sync(tmp_path: Path, ours: str, theirs: str, name: str):
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / PIN).parent.mkdir(parents=True, exist_ok=True)
    (repo / PIN).write_text(_doc("a"))
    base = wt.commit_all(repo, "seed")
    _git(repo, "push", "-q", "origin", "develop:develop")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], name=name)
    try:
        tree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(tree, repo)
        (tree / PIN).write_text(ours)
        head = wt.commit_all(tree, "task")
        sup._task_lease("T1", tree)
        sup.tracking.record_commit("T1", head)
        tip = _advance_origin(tmp_path, origin, PIN, theirs, branch="develop")
        sup._additive_paths = lambda: ("src/list.ts",)
        sup._agent_stage = mock.Mock(return_value=(False, "not resolved", None))
        sup._maybe_refresh_derived_pins = mock.Mock(return_value=[])
        ok, _findings = sup._sync_with_origin_base("T1", tree, "develop")
        merged = wt.is_ancestor(tree, tip, "HEAD")
        return ok, merged, sup._agent_stage.called, sup._maybe_refresh_derived_pins.called, (tree / PIN).read_text()
    finally:
        store.close()
        sup.tracking.close()


def test_a_hash_conflict_merges_without_an_agent_and_runs_the_refresh(tmp_path: Path) -> None:
    ok, merged, agent, refreshed, text = _sync(tmp_path, _doc("b"), _doc("c"), "pin")
    assert (ok, merged, agent, refreshed) == (True, True, False, True)
    assert json.loads(text) == json.loads(_doc("c"))


def test_a_conflict_in_another_value_still_goes_to_the_agent(tmp_path: Path) -> None:
    ok, _merged, agent, _refreshed, _text = _sync(tmp_path, _doc("b", 2), _doc("c", 3), "pin-other")
    assert not ok and agent
