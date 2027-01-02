"""A pull request that a command took out of CI stays out, and a pause of a merging task stays (2027-01-02: I04-FX1, W05-FX5)."""
from __future__ import annotations

import json
import time
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import host_paths, rigor, supervisor, worktrees as wt
from tests.test_base_moves import _git, world  # noqa: F401  (a fixture)
from tests.test_restart_reads_ci import GONE, leases, pr, restart  # noqa: F401  (a fixture)
from tests.test_stop_keeps_ci import RED, ci, data  # noqa: F401  (a fixture)

NO_ENTRY = data("No lane and no queue entry names #7.")
WITHDRAWN = data("prs: #7@{head}, #8@1111111\nstarted a  finished b\nverdict VOID  failed gates: none  not-ready\nmerge: nothing")
TRUE_VOID = data("prs: #7@{head}\nstarted a  finished b\nverdict VOID  failed gates: none  bounded record")
LAST = rigor.pipeline("fast")[-2].name


@pytest.fixture
def live(ci, tmp_path, monkeypatch):  # noqa: F811
    """The merge step of T1 runs for real. CI, GitHub and the evidence folder are stubs, and no agent can start."""
    def no_session(*a, **k):
        raise AssertionError("no agent session may start here")
    monkeypatch.setattr(supervisor.Supervisor, "run_session", no_session)
    monkeypatch.setattr(supervisor.Supervisor, "_agent_stage", no_session)
    evidence = tmp_path / "evidence"
    monkeypatch.setattr(host_paths, "ci_evidence_root", lambda: evidence, raising=False)
    sup, ci.stop = ci.sup, False
    sup.ci_adapter.settle_s = 0.0
    sup._work_was_checked = mock.Mock(return_value=True)
    sup._run_host_pre_merge_checks = mock.Mock(return_value=(True, []))
    sup._accept_unless_parked = mock.Mock(return_value=(True, ""))
    sup._task_update("T1", status="ready", resume_after=LAST, acceptance_head=ci.head)
    ci.answers = {"status": NO_ENTRY, "job": WITHDRAWN, "gh": pr(ci, "OPEN")}
    ci.task = lambda: ci.world.store.read("/plan/tasks/T1")
    ci.requests = lambda: [r for r in (ci.world.store.read("/requests") or {}).values() if r["status"] == "open"]

    def red_run(name: str, verdict: str = "red", head: str | None = None, group: str = "B") -> None:
        folder = evidence / f"ci-conductor-{name}"
        folder.mkdir(parents=True)
        (folder / "result.json").write_text(json.dumps({
            "verdict": verdict, "split_group": group, "failed_gates": ["backend-core"], "train_id": name,
            "prs": [{"number": 7, "head_sha": head or ci.head}, {"number": 8, "head_sha": "1" * 40}]}))
        (folder / "run.log").write_text("FAIL src/a.spec.ts\n")
    ci.red_run = red_run
    return ci


def pause_at(live, command: str, nth: int = 1) -> None:
    """Pause T1 while the adapter runs its `nth` command of this name."""
    run, seen = live.sup.ci_adapter.runner, {"n": 0}

    def runner(argv, cwd):
        done = run(argv, cwd)
        seen["n"] += live.calls[-1] == command
        if seen["n"] == nth and live.calls[-1] == command:
            live.sup.control("T1", "pause", sender="main")
        return done
    live.sup.ci_adapter.runner = runner


# ---- findings A, B and C of the review of 2005bdd ---------------------------------


@pytest.mark.parametrize("fetched", [True, False])
def test_a_squash_that_is_not_on_the_base_is_no_merge(live, fetched) -> None:
    repo = live.world.repo
    _git(repo, "checkout", "-q", "-b", "other")
    (repo / "other.txt").write_text("elsewhere\n")
    orphan = wt.commit_all(repo, "merged into another base")
    _git(repo, "checkout", "-q", "develop")
    live.answers = {"status": NO_ENTRY, "rev-parse": (0, orphan), "gh": pr(live, "MERGED", mergeCommit={"oid": orphan}), "job": GONE}
    with mock.patch.object(wt, "fetch_branch", wt.fetch_branch if fetched else lambda *a, **k: None):
        live.sup._run_task("T1")
    assert live.task()["status"] == "ready" and live.states() == ["submitted"]
    assert (live.task().get("attempts") or 0, live.task()["infra_faults"]) == (0, 1)


def test_a_restart_keeps_the_files_while_a_lane_tests_the_pull_request(live) -> None:
    sup = live.sup
    live.answers["status"] = data("#7 in L0")
    sup._task_update("T1", resume_after=None)
    sup._restore_handovers()
    sup._run_stage = lambda task, st, *a: sup._task_update("T1", status="request") or sup._refuse_start("T1") and (False, "x", None)
    sup._run_task("T1")
    assert live.task()["status"] == "request" and len(leases(live)) == 1
    sup._drop_ended_lane_keys()
    assert len(leases(live)) == 1
    live.answers["status"] = NO_ENTRY           # the lane ended
    sup._lane_keys_read = 0.0
    sup._drop_ended_lane_keys()
    assert "T1" not in sup._handovers and leases(live) == []


def test_a_merge_at_another_head_is_not_the_merge_of_this_task(live) -> None:
    squash = live.world.move("other.txt")
    live.answers = {"status": NO_ENTRY, "rev-parse": (0, squash), "job": data("#7@0000000\nverdict GREEN\nmerge: #7->" + squash),
                    "gh": (0, json.dumps({"state": "MERGED", "headRefOid": "0" * 40, "mergeCommit": {"oid": squash}}))}
    assert live.sup._still_in_ci("T1", {"resume_after": LAST}, live.world.tree, "develop") is False
