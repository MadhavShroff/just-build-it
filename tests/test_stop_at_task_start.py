"""A stop at the start of a task must not record the base commit as its work (2026-12-25: I05-B1d)."""
from __future__ import annotations

import threading

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import worktrees as wt
from tests.test_base_moves import own_work, world  # noqa: F401  (a fixture)


def park(world) -> str:
    """Give T1 work, release it to a parked branch, and lease it again with the worktree still at the base."""
    sup = world.sup
    sup._task_lease("T1", world.tree)
    mine = own_work(world)
    sup.tracking.record_commit("T1", mine)
    sup.tracking.release("T1", reason="abandon", abandon=True, repository=sup.repo)
    sup._task_update("T1", status="paused", commit=mine)
    sup._task_lease("T1", world.tree)
    assert wt.current_branch_or_none(world.tree) is None
    return mine


def test_a_detached_worktree_does_not_change_the_recorded_work(world) -> None:
    mine = park(world)
    world.sup._running["T1"] = threading.current_thread()
    world.sup._release_paused_lease("T1")
    assert world.sup.tracking.get_task("T1")["head_commit"] == mine


def test_a_record_of_the_base_does_not_hide_the_parked_work(world) -> None:
    mine = park(world)
    sup, seen = world.sup, []
    sup.tracking.record_commit("T1", sup.tracking.get_task("T1")["base_commit"])
    sup._task_update("T1", status="ready")

    def stage(task, st, level, tree, findings):
        seen.append(wt.is_ancestor(tree, mine, "HEAD"))
        sup._stopping = "standdown"
        return False, "stop", None

    sup._run_stage = stage
    sup._run_task_body("T1")
    assert seen == [True]
