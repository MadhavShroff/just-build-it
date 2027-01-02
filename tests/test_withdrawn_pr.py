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


# ---- 1. a pause stays ------------------------------------------------------------


@pytest.mark.parametrize("job", [WITHDRAWN, TRUE_VOID, data("#7@{head}\nverdict GREEN"), (1, "Text file busy"),
                                 data("#7 conflicts with develop\nverdict VOID")])
def test_a_pause_during_the_merge_wait_stays(live, job) -> None:
    live.answers.update(job=job, status=NO_ENTRY if job is WITHDRAWN else data("#7 queued"))
    pause_at(live, "job")
    live.sup._run_task("T1")
    task = live.task()
    assert (task["status"], task["paused_by"], task["resume_after"]) == ("paused", "user", LAST)
    assert (task.get("infra_faults") or 0, task.get("attempts") or 0) == (0, 0)
    assert "push" not in live.calls and "ready" not in live.calls and "T1" not in live.sup._handovers


def test_a_pause_in_the_retry_delay_stays(live) -> None:
    live.answers.update(job=TRUE_VOID, status=data("#7 queued"))
    live.sup._merge_retry_backoffs = (0.5,)
    real = time.sleep
    with mock.patch.object(supervisor.time, "sleep", lambda s: live.sup.control("T1", "pause") if s == 0.5 else real(s)):
        live.sup._run_task("T1")
    assert live.task()["status"] == "paused" and "push" not in live.calls
    live.sup._run_host_pre_merge_checks.assert_not_called()     # a stopped task starts no new try


def test_a_merge_step_of_a_paused_task_starts_no_check(live) -> None:
    live.answers["status"] = data("#7 queued")
    live.sup._record_ci_failure(supervisor.ci_mod.HandoverResult("T1", "jbi/T1", 7, live.head, {"job": "pr-7"}, live.world.base), "CI void (job 1)")
    live.sup.control("T1", "pause")
    assert live.merge() is False
    live.sup._run_host_pre_merge_checks.assert_not_called()


def test_a_pause_before_the_handover_stops_it(live) -> None:
    live.answers["status"] = data("#7 queued")
    live.sup._record_ci_failure(live.sup._handovers.get("T1") or supervisor.ci_mod.HandoverResult(
        "T1", "jbi/T1", 7, live.head, {"job": "pr-7"}, live.world.base), "CI void (job 1)")
    live.sup._run_host_pre_merge_checks = mock.Mock(side_effect=lambda *a: live.sup.control("T1", "pause") or (True, []))
    live.sup.ci_adapter.handover = mock.Mock(side_effect=AssertionError("a pull request"))
    live.sup._run_task("T1")
    assert live.task()["status"] == "paused"
    live.sup.ci_adapter.handover.assert_not_called()


@pytest.mark.parametrize("write", ["merging", "ready", "request"])
def test_no_late_write_of_a_task_thread_removes_an_ordered_pause(live, write) -> None:
    live.sup.control("T1", "pause")
    if write == "request":
        live.sup._post_request("T1", "r-1", "t", "b", kind="defect", reason="r", options=["retry"])
        assert live.requests() == []
    else:
        live.sup._task_update("T1", status=write, pr_number=9)
        assert live.task()["pr_number"] == 9
    live.sup._defer_infra_fault("T1", LAST, "merge", "CI gave no verdict", "x")
    assert (live.task()["status"], live.task()["paused_by"]) == ("paused", "user")
    live.sup.control("T1", "resume")
    assert live.task()["status"] == "ready"


# ---- 2. a withdrawn pull request stays out ---------------------------------------


@pytest.mark.parametrize("job", [WITHDRAWN, data("#7@{head}\nverdict GREEN"), data("#7@0000000\nverdict RED"), GONE])
def test_a_withdrawn_pull_request_waits_for_a_person(live, job) -> None:
    live.answers["job"] = job
    polls = {"n": 0}
    real = live.sup.ci_adapter.pending

    def pending(*a):
        polls["n"] += 1
        if polls["n"] > 5:
            live.sup._stopping = "quit"         # the wait had no end
        return real(*a)
    live.sup.ci_adapter.pending = pending
    live.sup._run_task("T1")
    task = live.task()
    assert (task["status"], task["resume_after"], task.get("attempts") or 0, task.get("infra_faults") or 0) == ("request", LAST, 0, 0)
    assert len(live.requests()) == 1 and "PR #7 left the CI queue by a command" in live.requests()[0]["title"]
    assert "push" not in live.calls and "ready" not in live.calls
    assert set(live.states()) == {"failed"} and leases(live) == []


@pytest.mark.parametrize("status, out", [(NO_ENTRY, True), (data("refusal #7 (grant at 1234): old\n  detail #7"), True),
                                         (data("refusal #7 (grant at 1234): x\n#7 grant-missing"), False), (data(""), False)])
def test_an_old_refusal_does_not_hide_a_withdrawal(live, status, out) -> None:
    live.answers["status"] = status
    assert live.sup.ci_adapter.withdrawn(live.world.repo, 7) is out


def test_an_order_in_the_inbox_of_ci_is_no_withdrawal(live) -> None:
    live.answers["job"] = data("gate queued")
    assert live.sup.ci_adapter.withdrawn(live.world.repo, 7) is False


@pytest.mark.parametrize("status", [data("#7 queued"), data("#7 RED-alone"), data("#7 head-moved"), (1, "")])
def test_a_true_void_goes_to_ci_again(live, status) -> None:
    live.answers.update(job=TRUE_VOID, status=status)
    live.sup._run_task("T1")
    assert live.task()["status"] == "ready" and live.task()["infra_faults"] == 1 and live.requests() == []


def test_one_empty_answer_of_ci_is_no_withdrawal(live) -> None:
    run = live.sup.ci_adapter.runner

    def runner(argv, cwd):
        done = run(argv, cwd)
        if live.calls[-1] == "status" and live.calls.count("job"):      # the first read after the void
            live.answers["status"] = data("#7 queued")      # CI was between its inbox and its ready set
        return done
    live.sup.ci_adapter.runner = runner
    live.sup._run_task("T1")
    assert live.requests() == [] and live.task()["status"] == "ready"


def handed(live) -> None:
    """Let CI take the pull request again, and stop at the first poll after it."""
    run, found = live.sup.ci_adapter.runner, (0, json.dumps([{"number": 7, "baseRefName": "develop"}]))

    def runner(argv, cwd):                      # `gh pr list` gives a list, and `gh pr view` gives one pull request
        live.answers["gh"] = found if argv[:3] == ["gh", "pr", "list"] else pr(live, "OPEN")
        return run(argv, cwd)
    live.sup.ci_adapter.runner = runner
    live.answers.update(ready=(0, json.dumps({"type": "queued", "job": "pr-7", "text": f"#7 at {live.head[:9]} is queued"})))
    live.sup.ci_adapter.pending = lambda *a: setattr(live.sup, "_stopping", "quit") or True


def test_only_an_order_for_this_task_sends_the_same_head_again(live) -> None:
    live.sup._run_task("T1")
    live.sup._task_update("T1", status="ready")             # an automatic start, for example after a pause of the run
    live.sup._run_task("T1")
    assert live.task()["status"] == "request" and "push" not in live.calls and len(live.requests()) == 1
    live.sup.control("T1", "resume")
    assert live.task()["status"] == "ready" and live.requests() == []
    handed(live)
    live.sup._run_task("T1")
    assert "ready" in live.calls and wt.head(live.world.tree, "HEAD") == live.head


def test_the_resume_of_the_run_is_no_order_for_a_withdrawn_pull_request(live) -> None:
    live.sup._run_task("T1")
    live.sup._task_update("T1", status="paused", paused_by="run_pause", paused_from="request")
    assert live.sup.resume_all() == ["T1"]
    live.sup._run_task("T1")
    assert live.task()["status"] == "request" and "push" not in live.calls


@pytest.mark.parametrize("verdict, after", [("red", None), ("void", LAST), ("merge-blocked", LAST)])
@pytest.mark.parametrize("paused", [False, True])
def test_a_notice_releases_the_wait_but_no_pause(live, verdict, after, paused) -> None:
    live.sup._run_task("T1")
    if paused:
        live.sup.control("T1", "pause")
    live.answers["job"] = data(RED) if verdict == "red" else TRUE_VOID
    live.sup.ci_notice("T1", {"verdict": verdict, "job": "20270102-1", "pr_number": 7, "head_sha": live.head,
                              "first_failure_excerpt": "FAIL src/a.spec.ts" if verdict == "red" else ""})
    if paused:
        assert live.task()["status"] == "paused"
        live.sup.control("T1", "retry" if verdict == "red" else "resume")
    assert (live.task()["status"], live.task()["resume_after"]) == ("ready", after)
    assert live.requests() == [] and any("FAIL src/a.spec.ts" in f for f in live.task().get("findings") or []) is (verdict == "red")


# ---- 3. a retry after a red --------------------------------------------------------


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("case", ["red", "other head", "green later", "no run"])
def test_a_retry_goes_to_the_implementer_only_after_a_red_on_this_head(live, case, paused) -> None:
    if case != "no run":
        live.red_run("20990102-164339-l1-gB", head="2" * 40 if case == "other head" else None)
    if case == "green later":
        live.red_run("20990102-174339-l1-gB", verdict="green")
    if paused:
        pause_at(live, "job")
    live.sup._run_task("T1")
    evicted: list = []
    live.sup._task_cache.evict_commit = lambda tid, commit: evicted.append(commit) or []
    live.sup.control("T1", "retry")
    task, red = live.task(), case == "red"
    assert (task["status"], task["resume_after"]) == ("ready", None)
    assert any("FAIL src/a.spec.ts" in f for f in task.get("findings") or []) is red
    assert evicted == ([live.head] if red else [])          # a cached implement gave the same commit back (I04-FX1)
    if red:                                     # an implementer that changes nothing does not send the red head again
        live.sup._task_update("T1", resume_after=LAST)
        live.sup._run_task("T1")
        assert live.task()["status"] == "request" and "push" not in live.calls


@pytest.mark.parametrize("status, red", [(NO_ENTRY, True), (data("#7 queued"), False)])
def test_a_retry_before_the_merge_step_saw_the_withdrawal(live, status, red) -> None:
    live.red_run("20990102-164339-l1-gB")
    live.answers["status"] = status
    evicted: list = []
    live.sup._task_cache.evict_commit = lambda tid, commit: evicted.append(commit) or []
    live.sup.control("T1", "pause")
    live.sup.control("T1", "retry")
    assert evicted == ([live.head] if red else []) and bool(live.task().get("findings")) is red
    assert (live.task().get("ci_withdrawn") or {}).get("head") == (live.head if red else None)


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


# ---- the review of 7f9ca99 ----------------------------------------------------------


def merged_by_hand(live, head: str | None = None) -> str:
    """A person put the pull request back, and it merged: the base moves and holds the squash."""
    squash = live.world.move("src/a.txt", "ours\n")
    at = pr(live, "MERGED", mergeCommit={"oid": squash}) if head is None else (0, json.dumps(
        {"state": "MERGED", "headRefOid": head, "mergeCommit": {"oid": squash}}))
    live.answers.update({"rev-parse": (0, squash), "gh": at, "status": NO_ENTRY,
                         "job": data("prs: #7@{head}\nverdict GREEN\nmerge: #7->" + squash)})
    return squash


def checked_out(live) -> None:
    """The worktree and the lease of T1 again, as at the start of a task thread."""
    wt.restore_worktree(live.world.repo, "T1", live.world.base, live.sup.run_dir / "worktrees", expected_head=live.head)
    live.sup._task_lease("T1", live.world.tree)


def sends(live) -> list[str]:
    """Record the head of each handover in place of a push."""
    sent: list[str] = []

    def handover(repo, task, **k):
        sent.append(wt.head(live.world.tree, "HEAD"))
        raise supervisor.ci_mod.CIAdapterError("the test ends here")
    live.sup.ci_adapter.handover = handover
    return sent


def work(live, title: str, text: str = "second\n") -> str:
    (live.world.tree / "src/a.txt").write_text(text)
    head = wt.commit_all(live.world.tree, title)
    live.sup._task_update("T1", commit=head)
    return head


def failed_row(live, head: str | None = None, text: str = "CI void (job 1)") -> None:
    live.sup.tracking.record_ci("T1", pr_number=7, head_sha=head or live.head, base_commit=live.world.base, state="failed",
                                service_reply={"type": "data", "job": "pr-7", "text": text})


def deferred(live) -> None:
    """A true void ended the merge step, and the automatic retry is due."""
    live.answers.update(job=TRUE_VOID, status=data("#7 queued"))
    live.sup._merge_retry_backoffs = ()
    live.sup._run_task("T1")
    assert live.task()["status"] == "ready"
    live.answers.update(job=WITHDRAWN, status=NO_ENTRY)


@pytest.mark.parametrize("with_head", [True, False])
@pytest.mark.parametrize("paused", [False, True])
def test_a_merged_notice_of_a_withdrawn_pull_request_records_the_merge(live, paused, with_head) -> None:
    live.sup._run_task("T1")
    if paused:
        live.sup.control("T1", "pause")
    squash, sent = merged_by_hand(live), sends(live)
    live.sup.ci_notice("T1", {"verdict": "merged", "job": "pr-7", "pr_number": 7, "merge_sha": squash,
                              **({"head_sha": live.head} if with_head else {})})
    assert (live.task()["status"], live.task()["commit"]) == ("merged", squash) and live.requests() == [] and sent == []


def test_a_green_that_merged_nothing_is_no_order(live) -> None:
    live.sup._run_task("T1")
    live.answers["job"] = data("prs: #7@{head}\nverdict GREEN")
    live.sup.ci_notice("T1", {"verdict": "green", "job": "j9", "pr_number": 7, "head_sha": live.head})
    assert live.task()["status"] == "request" and not live.task().get("ci_resubmit")


@pytest.mark.parametrize("how", ["resume", "watch", "watch, job of another head", "watch while paused", "start"])
def test_a_merge_by_hand_is_recorded_and_opens_no_second_pull_request(live, how) -> None:
    live.sup._run_task("T1")
    if how == "watch while paused":
        live.sup.control("T1", "pause")
    squash, sent = merged_by_hand(live), sends(live)
    if how.startswith("watch"):
        # The last CI job is still an old one. GitHub is the proof.
        live.answers["job"] = data("prs: #7@0000000\nverdict RED") if "another" in how else WITHDRAWN
        live.sup._watch_withdrawn()
    else:
        live.sup.control("T1", "resume") if how == "resume" else live.sup._task_update("T1", status="ready")
        live.sup._run_task("T1")
    assert (live.task()["status"], live.task()["commit"]) == ("merged", squash) and sent == []


def test_no_handover_while_github_cannot_say_if_the_pull_request_merged(live) -> None:
    live.sup._run_task("T1")
    live.sup.control("T1", "resume")
    sent, live.answers["gh"] = sends(live), (1, "")
    live.sup._run_task("T1")
    assert sent == [] and (live.task()["status"], live.task()["infra_faults"]) == ("ready", 1)


def test_an_unreadable_github_does_not_stop_a_task_that_no_command_took_out(live) -> None:
    deferred(live)
    live.answers["status"] = data("#7 queued")
    sent, live.answers["gh"] = sends(live), (1, "")
    live.sup._run_task("T1")
    assert sent == [live.head]


def test_a_close_by_hand_ends_the_wait(live) -> None:
    live.sup._run_task("T1")
    live.sup._watch_withdrawn()
    assert live.task()["status"] == "request"           # GitHub says OPEN
    live.answers["gh"] = pr(live, "CLOSED")
    live.sup._watch_withdrawn()
    assert live.task()["status"] == "request"           # the next question is not due
    live.sup._withdrawn_read = 0.0
    live.sup._watch_withdrawn()
    assert live.task()["status"] == "ready" and live.requests() == []
    sent = sends(live)
    live.sup._run_task("T1")
    assert sent == [live.head]


def test_an_unready_during_the_host_checks_counts(live) -> None:
    deferred(live)
    live.answers["status"] = data("#7 queued")
    live.sup._run_host_pre_merge_checks = mock.Mock(side_effect=lambda *a: live.answers.update(status=NO_ENTRY) or (True, []))
    sent = sends(live)
    live.sup._run_task("T1")
    assert sent == [] and live.task()["status"] == "request" and not live.sup._handover_lock.locked()


@pytest.mark.parametrize("moved", [False, True])
def test_an_unready_in_the_delay_of_a_retry_counts(live, moved) -> None:
    deferred(live)
    if moved:
        live.world.move("other.txt")
    sent = sends(live)
    live.sup._run_task("T1")
    assert sent == [] and live.task()["status"] == "request" and live.task()["ci_withdrawn"]["head"] == live.head


def test_a_sync_of_the_base_keeps_the_withdrawal_also_after_a_restart(live) -> None:
    live.sup._run_task("T1")
    checked_out(live)
    live.world.move("other.txt")
    assert live.sup._sync_with_origin_base("T1", live.world.tree, "develop")[0]
    synced = wt.head(live.world.tree, "HEAD")
    assert synced != live.head
    live.sup._task_update("T1", commit=synced, status="ready")
    live.sup._handovers.clear()                         # the restart holds only the records on disk
    live.sup._restore_handovers()
    sent = sends(live)
    live.sup._run_task("T1")
    assert sent == [] and live.task()["status"] == "request" and live.task()["ci_withdrawn"]["head"] == live.head
    live.sup.control("T1", "resume")
    live.sup._run_task("T1")
    assert sent == [synced]


@pytest.mark.parametrize("title, goes", [("T1: implement attempt 2", True), ("chore(jbi): refresh derived pin", False)])
def test_only_new_work_of_an_implementer_ends_a_withdrawal(live, title, goes) -> None:
    live.sup._run_task("T1")
    checked_out(live)
    head = work(live, title)
    live.sup._task_update("T1", status="ready", acceptance_head=head)
    sent = sends(live)
    live.sup._run_task("T1")
    assert sent == ([head] if goes else []) and live.task()["status"] == ("request" if not goes else live.task()["status"])


@pytest.mark.parametrize("action", ["retry", "resume"])
def test_an_old_withdrawal_does_not_hide_the_present_head(live, action) -> None:
    live.red_run("20990102-164339-l1-gB")
    live.sup._run_task("T1")
    live.sup.control("T1", "retry")
    checked_out(live)
    new = work(live, "T1: implement attempt 2")
    live.sup._task_update("T1", findings=[], resume_after=LAST)
    failed_row(live, new)
    live.red_run("20990103-164339-l1-gC", head=new, group="C")
    evicted: list = []
    live.sup._task_cache.evict_commit = lambda tid, commit: evicted.append(commit) or []
    live.sup.control("T1", "pause")
    live.sup.control("T1", action)
    if action == "retry":
        assert evicted[0] == new and new[:12] in live.task()["findings"][0] and live.task()["ci_withdrawn"]["head"] == new
    else:
        assert live.task()["ci_resubmit"] == new and live.task()["ci_withdrawn"] is None


def test_a_retry_after_a_sync_drops_the_cached_work_below_the_sync(live) -> None:
    live.red_run("20990102-164339-l1-gB")
    live.sup._run_task("T1")
    checked_out(live)
    live.world.move("other.txt")
    live.sup._sync_with_origin_base("T1", live.world.tree, "develop")
    live.sup._task_update("T1", commit=wt.head(live.world.tree, "HEAD"))
    evicted: list = []
    live.sup._task_cache.evict_commit = lambda tid, commit: evicted.append(commit) or []
    live.sup.control("T1", "retry")
    assert live.head in evicted and live.task()["commit"] in evicted and live.head[:12] in live.task()["findings"][0]


@pytest.mark.parametrize("red", [True, False])
def test_the_request_names_a_hidden_red(live, red) -> None:
    if red:
        live.red_run("20990102-164339-l1-gB")
    live.sup._run_task("T1")
    body = live.requests()[0]["body"]
    assert ("CI red (job 20990102-164339-l1-gB" in body and "failed_gates: backend-core" in body) is red


@pytest.mark.parametrize("line", ["LAUNCH HOLD by main until 2027-01-02T20:00:00Z: #7 is red", "ONLY #7 runs (set by main)"])
def test_a_hold_that_names_the_pull_request_does_not_hide_a_withdrawal(live, line) -> None:
    live.answers["status"] = data(line)
    assert live.sup.ci_adapter.withdrawn(live.world.repo, 7) is True


def test_two_pauses_in_a_merge_keep_the_files(live) -> None:
    live.answers.update(job=(1, "Text file busy"), status=data("#7 in L0"))
    live.sup._task_update("T1", status="merging")
    live.sup.control("T1", "pause")
    live.sup.control("T1", "pause", reason="again")
    assert live.task()["paused_from"] == "merging"
    live.sup._run_task("T1")
    live.sup._release_paused_lease("T1")
    assert len(leases(live)) == 1
    live.sup.control("T1", "resume")
    live.sup.control("T1", "pause")
    assert live.task()["paused_from"] == "ready"        # a new pause starts again


# ---- lines that no test held ----------------------------------------------------------


@pytest.mark.parametrize("end", ["done", "refused"])
def test_the_own_withdrawal_of_jbi_is_no_order_of_a_person(live, end) -> None:
    live.answers.update(status=data("#7 queued"), unready=(0, json.dumps({"type": "data", "text": "ok"})) if end == "done" else (1, ""))
    live.sup._leave_queue("T1")
    assert live.states() == (["failed", "failed"] if end == "done" else ["submitted"])
    if end == "refused":
        return                                          # nothing left the queue, so a later command must count
    live.answers["status"] = NO_ENTRY
    live.sup._handovers.clear()
    sent = sends(live)
    live.sup._run_task("T1")
    assert sent == [live.head] and live.requests() == []


def test_a_refused_own_withdrawal_leaves_no_order(live) -> None:
    live.answers.update(status=data("#7 queued"), unready=(1, ""))
    live.sup._leave_queue("T1")
    assert not live.task().get("ci_resubmit")


def test_one_order_sends_one_time(live) -> None:
    live.sup._run_task("T1")
    live.sup.control("T1", "resume")
    handed(live)
    live.sup._run_task("T1")
    assert live.calls.count("ready") == 1 and not live.task().get("ci_resubmit") and not live.task().get("ci_withdrawn")
    live.sup._stopping = None
    del live.sup.ci_adapter.pending                     # the operator takes it out again
    live.answers.update(gh=pr(live, "OPEN"))
    live.sup._task_update("T1", status="ready", resume_after=LAST)
    live.sup._run_task("T1")
    assert live.task()["status"] == "request" and live.calls.count("ready") == 1


def test_the_merge_step_takes_the_key_that_stayed_for_a_lane(live) -> None:
    sup = live.sup
    sup._restore_handovers()
    sup._lane_keys.add("T1")
    sup._stopping = "quit"
    live.merge()
    assert "T1" not in sup._lane_keys


def test_a_pause_with_stop_ends_the_session_of_a_task_with_a_lane_key(live) -> None:
    sup = live.sup
    sup._restore_handovers()
    sup.tracking.mark_task_state("T1", "running")
    sup._task_update("T1", status="running")
    sup._running["T1"] = mock.Mock(is_alive=lambda: True)
    sup.control("T1", "pause", stop=True)
    assert "T1" not in sup._pause_stops                 # the key of a merge step: nothing stops
    sup._task_update("T1", status="running", paused_by=None)
    sup._lane_keys.add("T1")
    sup.control("T1", "pause", stop=True)
    assert "T1" in sup._pause_stops


def test_a_stopped_merge_frees_the_files_when_ci_holds_nothing(live) -> None:
    live.answers.update(job=TRUE_VOID, status=data("#7 queued"))
    live.sup._task_update("T1", status="merging")
    pause_at(live, "job")
    live.sup._merge("T1", "fast", live.world.tree)
    assert live.task()["status"] == "paused" and live.task()["paused_from"] is None
    live.sup._release_paused_lease("T1")
    assert leases(live) == []


def test_a_red_result_goes_to_the_implementer_also_when_the_pull_request_left(live) -> None:
    live.answers["job"] = data(RED)
    live.merge()
    assert live.requests() == [] and not live.task().get("ci_withdrawn") and live.failed()


@pytest.mark.parametrize("since, found", [("2027-01-02T16:43:39.000Z", True), ("2027-01-02T16:43:40.000Z", False)])
def test_a_red_before_the_first_handover_does_not_count(live, since, found) -> None:
    live.red_run("20270102-164339-l1-gB")
    assert bool(live.sup.ci_adapter.red_run(7, live.head, since)) is found


# ---- the second review: a pull request that left CI before it ever ran -----------------


def stages(live) -> list[str]:
    """Record each stage that starts. A start of an implementer ends the run, and so does a wait with no end."""
    seen, real, pending, polls = [], live.sup._run_stage, live.sup.ci_adapter.pending, []

    def stage(task, st, *a):
        seen.append(st.name)
        if st.role == "implement":
            live.sup._stopping = "quit"
            return False, "stop", None
        return real(task, st, *a)

    def bounded(*a):
        polls.append(1)
        if len(polls) > 40:
            live.sup._stopping = "quit"
        return pending(*a)
    live.sup._run_stage, live.sup.ci_adapter.pending = stage, bounded
    return seen


def no_attempt(live, seen: list[str]) -> None:
    assert "implement" not in seen and not live.task().get("attempts") and not live.task().get("findings")
    assert live.sup._stopping is None


def test_a_resume_after_a_restart_sends_work_that_never_ran(live) -> None:
    live.answers.update(status=data("#7 queued"), job=data("gate queued"))
    live.sup._task_update("T1", status="merging")
    live.sup.control("T1", "pause", sender="main")
    live.sup._handovers.clear()                         # the restart holds only the records on disk
    live.sup._restore_handovers()
    live.answers.update(status=NO_ENTRY, job=GONE)
    live.sup.control("T1", "resume")
    sent, seen = sends(live), stages(live)
    handover = live.sup.ci_adapter.handover

    def last(*args, **k):                               # the handover ends the test, so its error is no result
        live.sup._stopping = "quit"
        return handover(*args, **k)
    live.sup.ci_adapter.handover = last
    live.sup._run_task("T1")
    if not sent:
        assert live.task()["status"] == "ready"         # the delay of an infrastructure fault
        live.sup._run_task("T1")
    assert sent == [live.head] and "implement" not in seen and not live.task().get("attempts")


def test_a_resume_before_the_next_poll_starts_no_implementer(live) -> None:
    live.answers["job"] = GONE
    live.sup._task_update("T1", status="merging")
    run, first = live.sup.ci_adapter.runner, []

    def runner(argv, cwd):
        done = run(argv, cwd)
        if live.calls[-1] == "job" and not first:
            first.append(1)
            live.sup.control("T1", "pause")
            live.sup.control("T1", "resume")
        return done
    live.sup.ci_adapter.runner = runner
    sends(live)
    seen = stages(live)
    live.sup._run_task("T1")
    no_attempt(live, seen)


@pytest.mark.parametrize("fault", ["gh", "status"])
def test_a_fault_in_the_second_question_starts_no_implementer(live, fault) -> None:
    live.answers["job"] = GONE
    live.sup._task_update("T1", status="merging")
    real, asked = live.sup.ci_adapter.withdrawn, []

    def withdrawn(repo, number):
        asked.append(1)
        if len(asked) != 2:
            return real(repo, number)
        with mock.patch.dict(live.answers, {fault: (1, "")}):
            return real(repo, number)
    live.sup.ci_adapter.withdrawn = withdrawn
    sent, seen = sends(live), stages(live)
    live.sup._run_task("T1")
    no_attempt(live, seen)
    assert sent == [] and len(asked) > 2 and live.task()["status"] == "request"
