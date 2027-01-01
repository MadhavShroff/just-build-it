"""A stop keeps the position of an approved task, and moved timers need no agent (2026-12-25)."""
from __future__ import annotations

import threading
from pathlib import Path
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import rigor, site_census, worktrees as wt
from jbi.store import Changes
from tests.test_autonomous_recovery import _git, _make_repo_with_origin, _make_supervisor

TASK = {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["tangram-backend/**"], "acceptance": "true"}
FILE = site_census.BACKEND + "modules/a.service.ts"
TIMER = "  start() {\n    setInterval(() => this.tick(), 5);\n  }\n"


@pytest.mark.parametrize("stop_in, resume", [("implement", None), ("review-1", "implement"), ("merge", "implement")])
def test_a_stop_keeps_the_stage_position(tmp_path: Path, stop_in: str, resume: str | None) -> None:
    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], rigor_level="fast", name="position")
    try:
        names = [s.name for s in rigor.pipeline("fast")]
        if stop_in not in names:
            pytest.skip(f"{stop_in} is not in {names}")

        def run_stage(task, stage, *a):
            if stage.name == stop_in:
                sup._stopping = "standdown"
                return False, "stopped", None
            return True, "ok", None

        sup._run_stage = run_stage
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)
        sup._run_task_body("T1")
        assert sup._stopping == "standdown"
        sup._stand_down_task("T1")
        assert store.read("/plan/tasks/T1/status") == "paused"
        assert store.read("/plan/tasks/T1/resume_after") == resume
    finally:
        store.close()
        sup.tracking.close()


@pytest.mark.parametrize("refused_by", ["acceptance", "merge"])
def test_a_restart_after_a_refused_commit_runs_the_fix(tmp_path: Path, refused_by: str) -> None:
    from jbi import cli
    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], rigor_level="fast", name="refused")
    ran: list[str] = []
    try:
        def run_stage(task, stage, level, worktree, findings):
            if stage.name == "implement" and refused_by in ran:
                sup._stopping = "standdown"             # the stop comes before the fix starts
                return False, "stopped", None
            ran.append(stage.name)
            store.commit("t", Changes().set("plan", "tasks", "T1", "stage", stage.name))
            if stage.name == refused_by:
                store.commit("t", Changes().set("plan", "tasks", "T1", "commit", wt.head(worktree, "HEAD")))
                return False, "FAIL refused", None
            return True, "ok", None

        sup._run_stage = run_stage
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)
        sup._run_task_body("T1")
        sup._stand_down_task("T1")
        assert ran[-1] == refused_by
        store.commit("t", Changes().set("plan", "tasks", "T1", "stage", refused_by))
        cli.prepare_resume(store, offline=True)
        assert store.read("/plan/tasks/T1/status") == "ready"
        assert store.read("/plan/tasks/T1/resume_after") is None
    finally:
        store.close()
        sup.tracking.close()


def test_a_restart_after_a_retry_with_guidance_runs_the_implementer(tmp_path: Path) -> None:
    # 2026-12-27: W05-B7 got a diagnosis, the wave restarted, and acceptance ran again on the same code.
    from jbi import cli
    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], rigor_level="fast", name="guided")
    try:
        store.commit("t", Changes().set("plan", "tasks", "T1", "commit", "b" * 40)       # moved by a base merge
                     .set("plan", "tasks", "T1", "stage", "acceptance").set("plan", "tasks", "T1", "stages", {
                         "implement": {"status": "passed", "reviewed_commit": "a" * 40},
                         "acceptance": {"status": "failed", "reviewed_commit": "a" * 40}}))
        sup.control("T1", "retry")
        store.commit("t", Changes().set("plan", "tasks", "T1", "findings", ["Diagnosis GUIDANCE: change a.txt"])
                     .set("plan", "tasks", "T1", "status", "paused"))                    # the stop of the wave
        cli.prepare_resume(store, offline=True)
        assert store.read("/plan/tasks/T1/status") == "ready"
        assert store.read("/plan/tasks/T1/resume_after") is None
    finally:
        store.close()
        sup.tracking.close()


@pytest.mark.parametrize("stopped, tries", [(True, 0), (False, 1)])
def test_a_stop_gives_the_resolver_try_back(tmp_path: Path, stopped: bool, tries: int) -> None:
    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / "tangram-backend").mkdir()
    (repo / "tangram-backend/a.txt").write_text("base\n")
    base = wt.commit_all(repo, "seed")
    (repo / "tangram-backend/a.txt").write_text("theirs\n")
    theirs = wt.commit_all(repo, "theirs")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], name="cut")
    tree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")
    try:
        (tree / "tangram-backend/a.txt").write_text("ours\n")
        wt.commit_all(tree, "ours")
        sup._task_lease("T1", tree)

        class Cut(Exception):
            pass

        def agent(*a, **k):
            if stopped:
                sup._stopping = "standdown"
                raise Cut                       # the process ends here: no code after the agent runs
            return False, "not solved", "m"

        sup._agent_stage = agent
        wt.start_merge_no_commit(tree, theirs)
        try:
            sup._run_conflict_resolver_subagent("T1", tree, ["tangram-backend/a.txt"], theirs, "merge_conflict")
        except Cut:
            pass
        sup._stand_down_task("T1")
        assert (store.read("/plan/tasks/T1/conflict_resolver_attempts") or {}).get(theirs, 0) == tries
    finally:
        store.close()
        sup.tracking.close()


@pytest.mark.parametrize("text, transient", [
    ("ci job returned no JSON (exit -15): ", True), ("ci job returned no JSON (exit 1): bad", False),
    ("ci job returned no JSON (exit -15): \nFAIL src/a.spec.ts", False)])
def test_a_signal_that_ends_the_ci_command_is_no_failed_merge(text: str, transient: bool) -> None:
    from jbi import supervisor
    assert supervisor._is_transient_merge_infra_error(text) is transient


def _census_tree(tmp_path: Path, change: str):
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / FILE).parent.mkdir(parents=True, exist_ok=True)
    (repo / FILE).write_text("class A {\n" + TIMER + "}\n")
    (repo / site_census.CENSUS).parent.mkdir(parents=True, exist_ok=True)
    (repo / site_census.CENSUS).write_text("export const C = [\n  { site: 'modules/a.service.ts:3', kind: 'setInterval' },\n];\n")
    base = wt.commit_all(repo, "seed")
    _git(repo, "push", "-q", "origin", "develop:develop")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], name="census")
    tree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")
    wt.pin_git_metadata(tree, repo)
    (tree / FILE).write_text(change)
    sup._task_lease("T1", tree)
    sup.tracking.record_commit("T1", wt.commit_all(tree, "task"))
    return sup, store, tree


@pytest.mark.parametrize("change, line", [
    ("class A {\n  // new\n  // lines\n" + TIMER + "}\n", 5),                       # moved: the host corrects it
    ("class A {\n  // new\n" + TIMER + TIMER + "}\n", 3),                           # a new timer: a person decides
    ("class A {\n  // new\n" + TIMER.replace("tick", "other") + "}\n", 3),          # a changed timer: also
])
def test_only_moved_timers_are_refreshed(tmp_path: Path, change: str, line: int) -> None:
    sup, store, tree = _census_tree(tmp_path, change)
    try:
        sup._maybe_refresh_derived_pins("T1", tree)
        assert f"a.service.ts:{line}'" in (tree / site_census.CENSUS).read_text()
        assert wt.dirty_paths(tree) == []
    finally:
        store.close()
        sup.tracking.close()
