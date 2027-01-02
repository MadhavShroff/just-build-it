"""What a restart finds in CI: a merge, a closed pull request or a red result (2027-01-02, review of the stop repair)."""
from __future__ import annotations

import json
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import rigor, supervisor, worktrees as wt
from tests.test_base_moves import world  # noqa: F401  (a fixture)
from tests.test_stop_keeps_ci import KILLED, RED, ci, data  # noqa: F401  (a fixture)

GONE = (0, json.dumps({"type": "failed", "error": "no-such-job"}))


def pr(ci, state: str, **more) -> tuple[int, str]:  # noqa: F811
    return 0, json.dumps({"state": state, "headRefOid": ci.head, **more})


def leases(ci) -> list:  # noqa: F811
    return [r for r in ci.sup.tracking.fleet()["leases"] if r["released_at"] is None]


@pytest.fixture
def restart(ci, monkeypatch):  # noqa: F811
    """Stop the run during a job query, then start the task again. No stage but the merge is real, and no agent starts."""
    sup, seen = ci.sup, []

    def no_session(*a, **k):
        raise AssertionError("no agent session may start here")
    monkeypatch.setattr(supervisor.Supervisor, "run_session", no_session)
    monkeypatch.setattr(supervisor.Supervisor, "_agent_stage", no_session)

    def go() -> list[str]:
        answers, ci.answers = ci.answers, {"job": KILLED}
        assert ci.merge() is False
        sup._stage_position["T1"] = ("fast", rigor.pipeline("fast")[-2].name)
        sup._stand_down_task("T1")
        sup._stopping, ci.stop, ci.answers = None, False, answers
        sup._task_update("T1", status="ready", acceptance_head=ci.head)
        sup._restore_handovers()
        assert "T1" in sup._handovers
        real = sup._run_stage

        def stage(task, st, *a):
            seen.append(st.name)
            if st.role == "implement":
                sup._stopping = "quit"
                return False, "stop", None
            if st.role != "merge":
                red = sup._ci_refused_head("T1", ci.world.tree)
                return real(task, st, *a) if red and not isinstance(sup._ci_refused_head, mock.Mock) else (not red, red or "ok", "m")
            return real(task, st, *a)
        sup._run_stage = stage
        sup._work_was_checked = mock.Mock(return_value=True)
        sup._run_task("T1")
        return seen
    return go


@pytest.mark.parametrize("record", ["job", "no job"])
@pytest.mark.parametrize("moved", [False, True])
def test_a_restart_records_a_merge_that_came_while_the_run_was_down(ci, restart, moved, record) -> None:
    squash = ci.world.move("src/a.txt", "ours\n")
    if moved:
        ci.world.move("other.txt")
    ci.answers = {"status": data("No lane and no queue entry names #7."), "rev-parse": (0, squash),
                  "gh": pr(ci, "MERGED", mergeCommit={"oid": squash}),
                  "job": data("#7@{head}\nverdict GREEN\nmerge: #7->" + squash) if record == "job" else GONE}
    assert restart() == ["merge"]
    task = ci.world.store.read("/plan/tasks/T1")
    assert (task["status"], task["commit"], task.get("attempts") or 0) == ("merged", squash, 0)
    assert "push" not in ci.calls and set(ci.states()) == {"green"}


@pytest.mark.parametrize("restarted", [True, False])
def test_a_closed_pull_request_ends_the_wait_with_a_clear_finding(ci, restart, restarted) -> None:
    ci.answers = {"status": data("No lane and no queue entry names #7."), "job": GONE, "gh": pr(ci, "CLOSED")}
    polls = {"n": 0}
    real = ci.sup.ci_adapter.pending

    def pending(*a):
        polls["n"] += 1
        if polls["n"] > 5:
            ci.sup._stopping = "quit"           # the wait had no end
        return real(*a)
    ci.sup.ci_adapter.pending = pending
    if restarted:
        assert restart()[-2:] == ["merge", "implement"]
        assert ci.world.store.read("/plan/tasks/T1/attempts") == 1
        findings = ci.world.store.read("/plan/tasks/T1/findings")
    else:
        ci.stop = False
        assert ci.merge() is False
        findings = ci.sup._merge_notes["T1"]
    assert any("PR #7 was closed without a merge" in f for f in findings)
    assert set(ci.states()) == {"failed"} and "T1" not in ci.sup._handovers


@pytest.mark.parametrize("job", ["#7@{head}\nverdict GREEN\nmerge: #7->abcdef1", "#7@0000000\nverdict GREEN\nmerge: #7->abcdef1", None])
@pytest.mark.parametrize("by", ["merge step", "notice"])
def test_a_killed_fetch_of_the_merge_closes_no_record(ci, by, job) -> None:
    ci.stop = False                             # the run does not know of the stop yet
    ci.answers = {"job": data(job) if job else GONE, "rev-parse": (128, ""), "gh": pr(ci, "MERGED", mergeCommit={"oid": "abcdef1"})}
    with mock.patch.object(wt, "fetch_branch", return_value=None):
        if by == "notice":
            ci.sup.ci_notice("T1", {"verdict": "merged", "job": "pr-7", "pr_number": 7})
            assert ci.failed() == []
        else:
            assert ci.merge() is False
            assert supervisor._infra_fault("merge", "\n".join(ci.sup._merge_notes["T1"]))      # so no attempt counts
    assert ci.states() == ["submitted"]


@pytest.mark.parametrize("moved", [False, True])
def test_a_red_result_found_after_a_restart_leaves_no_handover(ci, restart, moved) -> None:
    if moved:
        ci.world.move("other.txt")              # the sync makes a new head, so nobody asks for the red of the old one
    ci.answers = {"status": data("No lane and no queue entry names #7."), "job": data(RED), "gh": pr(ci, "OPEN")}
    if moved:
        ci.sup._ci_refused_head = mock.Mock(return_value="FAIL acceptance")
    assert restart()[-1] == "implement"
    assert "T1" not in ci.sup._handovers
    if not moved:
        assert set(ci.states()) == {"failed"}   # else the next restart makes the key again
    ci.sup._stopping = None
    ci.sup._running.clear()
    if not leases(ci):
        ci.sup._task_lease("T1", ci.world.tree)
    ci.sup._task_update("T1", status="request")
    assert ci.sup._release_paused_lease("T1") is True and leases(ci) == []


def test_a_cut_notice_writes_no_text_for_a_due_diagnosis(ci) -> None:
    ci.answers["job"] = KILLED
    ci.sup._task_update("T1", status="paused", diagnosis={"due": True}, findings=["old"])
    ci.sup.ci_notice("T1", {"verdict": "green", "job": "pr-7", "pr_number": 7})
    assert ci.world.store.read("/plan/tasks/T1/findings") == ["old"]


def test_a_conflict_in_plain_words_during_a_stop_is_recorded(ci) -> None:
    ci.answers["job"] = (0, json.dumps({"type": "failed", "reason": "blocked", "text": "#7 conflicts with develop"}))
    assert ci.merge() is False
    assert ci.states() == ["failed", "failed"] and ci.failed()
