"""The base branch moves: each task reacts by its state (founder, 2026-12-25)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import ci_adapter as ci_mod, rigor, worktrees as wt
from tests.test_autonomous_recovery import _git, _make_repo_with_origin, _make_supervisor

TASK = {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/**"], "acceptance": "true"}


@pytest.fixture
def world(tmp_path: Path):
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / "src").mkdir()
    (repo / "src/a.txt").write_text("base\n")
    (repo / "other.txt").write_text("base\n")
    base = wt.commit_all(repo, "seed")
    _git(repo, "push", "-q", "origin", "HEAD:develop")
    _git(repo, "fetch", "-q", "origin", "+refs/heads/develop:refs/remotes/origin/develop")
    sup, store = _make_supervisor(tmp_path, repo, [TASK], rigor_level="fast", name="moves")
    sup._review_blocked = mock.Mock(return_value=None)
    tree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")

    def move(path: str, text: str = "theirs\n") -> str:
        (repo / path).write_text(text)
        tip = wt.commit_all(repo, f"land {path}")
        _git(repo, "push", "-q", "origin", "HEAD:develop")
        _git(repo, "fetch", "-q", "origin", "+refs/heads/develop:refs/remotes/origin/develop")
        return tip

    yield SimpleNamespace(sup=sup, store=store, repo=repo, tree=tree, base=base, move=move)
    sup._stopping = "quit"
    store.close()
    sup.tracking.close()


def own_work(w, text: str = "ours\n") -> str:
    (w.tree / "src/a.txt").write_text(text)
    return wt.commit_all(w.tree, "T1: work")


def test_only_a_shared_file_or_a_conflict_asks_for_a_merge(world) -> None:
    ref = "origin/develop"
    assert wt.base_change_matters(world.tree, ref, TASK["owns"]) is None
    world.move("other.txt")
    assert wt.base_change_matters(world.tree, ref, TASK["owns"]) is None
    assert "it conflicts" not in str(wt.base_change_matters(world.tree, ref, TASK["owns"]))
    own_work(world)
    world.move("src/a.txt")
    assert "src/a.txt" in wt.base_change_matters(world.tree, ref, TASK["owns"])
    assert wt.base_change_matters(world.tree, ref, ["docs/**"]) == "it conflicts with the branch"
    assert (world.tree / "src/a.txt").read_text() == "ours\n" and not wt.dirty_paths(world.tree)


def run(world, moved: str) -> list[str]:
    """Move the base one time, while acceptance runs. Return the order of stages and merges."""
    seen: list[str] = []
    real = world.sup._sync_with_origin_base

    def sync(*a):
        seen.append("sync")
        return real(*a)

    def stage(task, st, level, tree, findings):
        seen.append(st.name)
        if st.name == "implement":
            (tree / "src/b.txt").write_text("mine\n")
            wt.commit_all(tree, "T1: work")
        if st.name == "acceptance" and seen.count("acceptance") == 1:
            world.move(moved)
        if st.role == "merge":
            world.sup._stopping = "standdown"
        return True, "ok", "m"

    world.sup._run_stage, world.sup._sync_with_origin_base = stage, sync
    world.sup._run_task_body("T1")
    return seen


def test_a_move_between_two_stages_is_merged_and_tested_again(world) -> None:
    world.sup._task_update("T1", rigor="high")
    level, _ = rigor.effective(world.store.read("/plan/tasks/T1"), world.store.read("/config"))
    assert rigor.next_stage(level, "acceptance").role != "merge"
    seen = run(world, "src/c.txt")
    assert seen[:5] == ["sync", "implement", "acceptance", "sync", "acceptance"], seen
    assert seen.count("sync") == 2 and (world.tree / "src/c.txt").exists()


def test_a_queued_conflict_is_merged_tested_and_queued_again(world) -> None:
    sup, seen = world.sup, []

    def stage(task, st, level, tree, findings):
        seen.append(st.name)
        if st.name == "implement":
            (tree / "src/b.txt").write_text("mine\n")
            wt.commit_all(tree, "T1: work")
        if st.role == "merge" and seen.count("merge") == 1:
            sup._base_conflict.add("T1")
            return False, "left the queue", None
        if st.role == "merge":
            sup._stopping = "standdown"
        return True, "ok", "m"

    sup._run_stage = stage
    sup._run_task_body("T1")
    assert seen.count("implement") == 1 and seen.count("merge") == 2 and seen.count("acceptance") == 2, seen
    assert not world.store.read("/plan/tasks/T1/attempts")


def test_an_unrelated_move_changes_nothing(world) -> None:
    assert run(world, "other.txt").count("sync") == 1


def test_a_running_implementer_is_told_about_its_files_only(world) -> None:
    sup = world.sup
    sup._task_lease("T1", world.tree)
    live = SimpleNamespace(task="T1", role="implement")
    sup._live_sessions = lambda: [live]
    lease = next(r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "T1")
    assert sup._base_moved("develop", world.base, world.move("other.txt")) == []
    old = wt.head(world.repo, "HEAD")
    assert sup._base_moved("develop", old, world.move("src/a.txt")) == ["T1"]
    (message,) = sup.tracking.pending_messages(lease["session_id"])
    assert "src/a.txt" in message["text"] and "land src/a.txt" in message["text"]
    live.role = "review-cascade"
    assert sup._base_moved("develop", old, wt.head(world.repo, "HEAD")) == []


@pytest.mark.parametrize("place, conflict, stays", [("lane", True, True), ("queue", False, True),
                                                    ("queue", True, False), (None, False, False)])
def test_a_restart_keeps_the_head_that_ci_holds(world, place, conflict, stays) -> None:
    mine = own_work(world)
    if conflict:
        world.move("src/a.txt")
    world.sup.tracking.pending_ci = lambda tid: [{"head_sha": mine, "pr_number": 7}]
    world.sup.ci_adapter.place = lambda repo, number: place
    task = {"resume_after": "implement"}
    assert world.sup._still_in_ci("T1", task, world.tree, "develop") is stays
    assert world.sup._still_in_ci("T1", {"resume_after": None}, world.tree, "develop") is False


@pytest.mark.parametrize("place", ["queue", "lane"])
def test_a_queued_conflict_leaves_ci_and_a_running_test_stays(world, place) -> None:
    sup = world.sup
    mine = own_work(world)
    sup._task_lease("T1", world.tree)
    sup._task_update("T1", commit=mine)
    world.move("src/a.txt")
    sup.ci_poll_interval = 0.01
    sup._handovers["T1"] = ci_mod.HandoverResult("T1", "jbi/T1", 7, mine, {"job": "pr-7"}, world.base)
    out: list[int] = []
    polls = {"n": 0}

    def pending(repo, handover):
        polls["n"] += 1
        if polls["n"] > 4:
            sup._stopping = "quit"
        return True
    sup.ci_adapter = SimpleNamespace(pending=pending, place=lambda r, n: place, withdraw=lambda r, n: out.append(n))
    assert sup._merge("T1", "fast", world.tree) is False
    assert (out, "T1" in sup._base_conflict) == (([7], True) if place == "queue" else ([], False))
    assert wt.head(world.tree, "HEAD") == mine


@pytest.mark.parametrize("by", ["resolver", "implement"])
@pytest.mark.parametrize("place, out", [("queue", [7]), ("lane", []), (None, [])])
def test_an_agent_that_changes_the_code_takes_the_pr_out_of_the_queue(world, by, place, out) -> None:
    sup, left = world.sup, []
    own_work(world)
    sup._task_lease("T1", world.tree)
    sup._task_update("T1", pr_number=7)
    sup.ci_adapter = SimpleNamespace(place=lambda r, n: place, withdraw=lambda r, n: left.append(n))
    sup._agent_stage = lambda *a, **k: (False, "not solved", "m")
    if by == "resolver":
        theirs = world.move("src/a.txt")
        wt.start_merge_no_commit(world.tree, theirs)
        sup._run_conflict_resolver_subagent("T1", world.tree, ["src/a.txt"], theirs, "merge_conflict")
    else:
        stage = next(s for s in rigor.pipeline("fast") if s.role == "implement")
        sup._run_stage({**world.store.read("/plan/tasks/T1"), "id": "T1"}, stage, "fast", world.tree, [])
    assert left == out


@pytest.mark.parametrize("text, want", [("#7 queued", "queue"), ("#7 held", "queue"), ("#7 in L1+L2", "lane"),
                                        ("No lane and no queue entry names #7.", None), ("#77 queued", None)])
def test_the_place_comes_from_the_service_text(tmp_path: Path, text: str, want: str | None) -> None:
    adapter = ci_mod.CIAdapter()
    adapter._service = lambda repo, verb, args: {"type": "data", "text": text}
    assert adapter.place(tmp_path, 7) == want


def test_a_message_reaches_the_lease_of_a_live_agent_or_is_refused(world) -> None:
    """2026-12-26: the name that `jbi status` shows is not the name of the lease, so each message failed."""
    sup = world.sup
    sup._task_lease("T1", world.tree)
    lease = next(r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "T1")
    sup._live_sessions = lambda: []
    with pytest.raises(ValueError, match="no live agent for T1"):
        sup.send_message("T1", "x")
    assert sup.tell_implementer("T1", "x") is False
    live = SimpleNamespace(task="T1", role="implement", sid="s-T1-implement-1")
    sup._live_sessions = lambda: [live]
    for target in ("s-T1-implement-1", "T1", "all"):
        sup.send_message(target, f"to {target}")
    assert sup.tell_implementer("T1", "the spec changed") is True
    pending = sup.tracking.pending_messages(lease["session_id"])
    assert {m["sender"] for m in pending} == {"operator"}       # a command is not the word of the founder
    texts = [m["text"] for m in pending]
    assert texts == ["to s-T1-implement-1", "to T1", "to all", "the spec changed"]
    live.role = "review-cascade"
    assert sup.tell_implementer("T1", "x") is False
