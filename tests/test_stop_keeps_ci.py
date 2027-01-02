"""A stop during a CI query is no CI result: the record stays, and the restart waits for the same head (2027-01-02)."""
from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import ci_adapter as ci_mod, rigor, supervisor, worktrees as wt
from tests.test_base_moves import own_work, world  # noqa: F401  (a fixture)

KILLED = (-15, "")
RED = "#7@{head}\nverdict RED  failed gates: unit\nFAIL src/a.spec.ts"
VOID = "#7@{head}\nverdict VOID  failed gates: none  record not complete"
CONFLICT = {"type": "failed", "reason": "merge-blocked", "text": "#7 conflicts with develop"}


def data(text: str) -> tuple[int, str]:
    return 0, json.dumps({"type": "data", "text": text})


@pytest.fixture
def ci(world):  # noqa: F811
    """A task in `merging` with an open CI record, and a stub for each command of the CI adapter."""
    sup = world.sup
    head = own_work(world)
    sup._task_lease("T1", world.tree)
    sup.tracking.record_commit("T1", head)
    sup._task_update("T1", status="merging", commit=head, pr_number=7, full_review_passed=True)
    reply = {"type": "queued", "job": "pr-7", "bound": {"task": "T1", "base": "develop", "pr_number": 7, "head_sha": head}}
    sup.tracking.record_ci("T1", pr_number=7, head_sha=head, base_commit=world.base, service_reply=reply)
    sup._merge_retry_backoffs = (0.0,)
    c = SimpleNamespace(world=world, sup=sup, head=head, calls=[], stop=True, answers={})

    def runner(argv, cwd):
        name = "gh" if argv[0] == "gh" else next((a for a in argv if a in ("push", "rev-parse", "fetch")), argv[1])
        c.calls.append(name)
        code, out = c.answers.get(name, (0, ""))
        if c.stop:
            sup._stopping = "standdown"         # the signal reached the command and the run at the same time
        return subprocess.CompletedProcess(argv, code, out.replace("{head}", head[:9]), "")

    sup.ci_adapter = ci_mod.CIAdapter(runner=runner)
    c.states = lambda: [r["state"] for r in sup.tracking.fleet()["ci_submissions"]]
    c.merge = lambda: sup._merge("T1", "fast", world.tree)
    c.failed = lambda: [e["text"] for e in world.store.read("/timeline") if "failed in a lane" in e.get("text", "")]
    return c


def test_a_stop_during_the_job_query_keeps_the_record_and_the_restart_waits(ci) -> None:
    ci.answers["job"] = KILLED
    assert ci.merge() is False
    assert ci.states() == ["submitted"] and ci.failed() == []
    assert "T1" not in ci.sup._handovers
    ci.sup._stage_position["T1"] = ("fast", rigor.pipeline("fast")[-2].name)
    ci.sup._stand_down_task("T1")
    task = ci.world.store.read("/plan/tasks/T1")
    assert (task["status"], task.get("findings") or [], task.get("attempts") or 0) == ("paused", [], 0)
    assert not any(r["released_at"] is None for r in ci.sup.tracking.fleet()["leases"])
    ci.sup._stopping = None                     # the restart
    wt.restore_worktree(ci.world.repo, "T1", ci.world.base, ci.sup.run_dir / "worktrees", expected_head=task["commit"])
    ci.sup.ci_adapter.place = lambda repo, number: "lane"
    assert ci.sup._still_in_ci("T1", task, ci.world.tree, "develop") is True
    assert wt.head(ci.world.tree, "HEAD") == ci.head


@pytest.mark.parametrize("reply", [(0, json.dumps({"type": "failed", "reason": "gh: signal: terminated"})),
                                   (1, "Traceback"), data("#7@{head}\nverdict GREEN")])
def test_an_answer_with_no_verdict_during_a_stop_keeps_the_record(ci, reply) -> None:
    ci.answers.update(job=reply, gh=(1, ""))
    assert ci.merge() is False
    assert ci.states() == ["submitted"] and ci.failed() == []


@pytest.mark.parametrize("reply", [data(RED), data(VOID), (0, json.dumps(CONFLICT))])
def test_a_true_result_during_a_stop_is_recorded(ci, reply) -> None:
    ci.answers.update(job=reply, gh=(0, json.dumps({"state": "OPEN"})))
    assert ci.merge() is False
    assert "submitted" not in ci.states() and "failed" in ci.states() and ci.failed()


@pytest.mark.parametrize("stop", [True, False])         # False: the signal came before the run knew of the stop
@pytest.mark.parametrize("text", [RED, "#7@{head}\nverdict GREEN"])
def test_a_killed_github_query_does_not_make_the_job_text_the_result(ci, text, stop) -> None:
    ci.stop = stop
    ci.answers.update(job=data(text), gh=KILLED)
    assert ci.merge() is False
    assert ci.states() == ["submitted"] and (ci.failed() == [] or not stop)


def test_a_signal_before_the_run_knows_of_the_stop_closes_no_record(ci) -> None:
    ci.stop, ci.answers["job"] = False, KILLED
    assert ci.merge() is False
    assert ci.calls.count("job") == 2           # the try and its one retry
    assert ci.states() == ["submitted"]
    assert supervisor._infra_fault("merge", "\n".join(ci.sup._merge_notes["T1"]))       # so no attempt counts


@pytest.mark.parametrize("at_once", [True, False])      # the stop is known at the kill, or only in the retry delay
@pytest.mark.parametrize("killed", ["push", "gh", "ready"])
def test_a_stop_during_the_handover_is_no_result_and_no_second_handover(ci, killed, at_once) -> None:
    sup = ci.sup
    sup.tracking.pending_ci = lambda tid: []
    sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
    sup._run_host_pre_merge_checks = mock.Mock(return_value=(True, []))
    sup._accept_unless_parked = mock.Mock(return_value=(True, ""))
    sup._work_was_checked = mock.Mock(return_value=True)
    sup._ci_refused_head = mock.Mock(return_value=None)
    sup._task_update("T1", pr_number=None)
    sup._merge_retry_backoffs, run = (0.5,), sup.ci_adapter.runner
    ci.stop = False

    def runner(argv, cwd):
        done = run(argv, cwd)
        if at_once and done.returncode < 0:
            sup._stopping = "standdown"
        return done

    sup.ci_adapter = ci_mod.CIAdapter(runner=runner)
    ci.answers.update({"gh": (0, json.dumps([{"number": 7, "baseRefName": "develop"}])), killed: KILLED})
    with mock.patch.object(supervisor.time, "sleep", lambda s: setattr(sup, "_stopping", "standdown")):
        assert ci.merge() is False
    assert ci.calls.count(killed) == 1 and ci.failed() == [] and ci.states() == ["submitted"]
    assert "T1" not in sup._handovers


@pytest.mark.parametrize("verdict, reply, states", [
    ("green", KILLED, ["submitted"]), ("merged", KILLED, ["submitted"]),
    ("red", KILLED, ["failed", "failed"]), ("void", KILLED, ["failed", "failed"]),
    ("green", data(RED), ["failed", "failed"])])
def test_a_notice_during_a_stop(ci, verdict, reply, states) -> None:
    ci.answers.update(job=reply, gh=(0, json.dumps({"state": "OPEN"})))
    ci.sup._task_update("T1", status="paused", paused_from="merging")
    ci.sup.ci_notice("T1", {"verdict": verdict, "job": "pr-7", "pr_number": 7})
    assert ci.states() == states and bool(ci.failed()) is (states != ["submitted"])
    assert "T1" not in ci.sup._handovers        # it must not hold the files of a stopped task (2026-12-29)
    assert not any(r["released_at"] is None for r in ci.sup.tracking.fleet()["leases"])


def test_a_git_error_during_a_stop_makes_no_finding(ci) -> None:
    def body(tid):
        ci.sup._stopping = "standdown"
        raise wt.GitError("git merge-base: ")
    ci.sup._run_task_body = body
    ci.sup._run_task("T1")
    task = ci.world.store.read("/plan/tasks/T1")
    assert (task["status"], task.get("findings") or []) == ("merging", [])


def test_a_ci_log_that_names_a_killed_command_is_still_a_result() -> None:
    log = "job 9 has no green verdict\nverdict RED  failed gates: unit\ngit fetch failed (exit -15): "
    assert ci_mod.ended_by_signal(log) is False
    assert ci_mod.ended_by_signal("git -c user.name=x failed (exit -15): ") is True
    assert ci_mod.ended_by_signal("git -c user.name=x failed (exit 128): no") is False


def test_a_stop_in_the_delay_after_a_void_notice_makes_no_second_handover(ci) -> None:
    sup, ci.stop = ci.sup, False
    sup._merge_retry_backoffs = (0.5,)

    def pending(repo, handover):                # the notice answers while the merge step waits
        sup._record_ci_failure(handover, "CI void (job 1)")
        sup._merge_failed(supervisor.MergeJob("T1", "jbi/T1", "fast", ci.world.tree), ["CI void (job 1)"])
        return True

    sup.ci_adapter.pending = pending
    sup._take_turn = mock.Mock(return_value=True)
    real = supervisor.time.sleep
    with mock.patch.object(supervisor.time, "sleep",
                           lambda s: setattr(sup, "_stopping", "standdown") if s == 0.5 else real(s)):
        assert ci.merge() is False
    assert sup._take_turn.call_count == 1 and ci.calls == [] and ci.states() == ["failed", "failed"]
