"""One approved task at a time lands a change of a file that gives out the next number (2026-12-25)."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import worktrees as wt
from tests.test_base_moves import own_work, world  # noqa: F401  (a fixture)


def setup(world, path="src/a.txt"):
    cfg = world.repo / ".jbi"
    cfg.mkdir(exist_ok=True)
    (cfg / "additive-paths.json").write_text(json.dumps({"paths": [], "one_at_a_time": [path]}))
    own_work(world)
    world.sup.sibling_lease_poll_interval = 0.02


def other_run(world):
    """The same methods on a second supervisor object, as another wave has them."""
    sup = world.sup
    peer = SimpleNamespace(_turns={}, repo=sup.repo, run_dir=sup.run_dir, _peer_monitor=sup._peer_monitor,
                           _stopping=None, store=sup.store, sibling_lease_poll_interval=0.02,
                           _release_services_for_wait=lambda tid: None)
    return peer, type(sup)


def test_the_second_task_waits_until_the_first_one_ends(world) -> None:
    setup(world)
    peer, cls = other_run(world)
    world.sup._take_turn("T1", world.tree, "develop")
    assert "T1" in world.sup._turns
    waiter = threading.Thread(target=cls._take_turn, args=(peer, "T2", world.tree, "develop"), daemon=True)
    waiter.start()
    time.sleep(0.3)
    assert waiter.is_alive() and not peer._turns
    assert any("T2: waits for its landing turn; T1" in e["text"] for e in world.store.read("/timeline"))
    world.sup._drop_turn("T1")
    waiter.join(5)
    assert "T2" in peer._turns
    cls._drop_turn(peer, "T2")


def test_a_task_that_leaves_the_file_alone_takes_no_turn(world) -> None:
    setup(world, "src/version.ts")
    world.sup._take_turn("T1", world.tree, "develop")
    assert not world.sup._turns


def test_a_stop_ends_the_wait_and_a_queued_head_never_waits(world) -> None:
    setup(world)
    peer, cls = other_run(world)
    world.sup._take_turn("T1", world.tree, "develop")
    assert cls._take_turn(peer, "T2", world.tree, "develop", wait=False) is True
    peer._stopping = "standdown"
    assert cls._take_turn(peer, "T2", world.tree, "develop") is False
    assert not peer._turns
    world.sup._drop_turn("T1")


@pytest.mark.parametrize("approved", [True, False])
def test_the_pipeline_takes_the_turn_for_approved_code_and_gives_it_back(world, approved) -> None:
    setup(world, "src/b.txt")
    world.sup._task_update("T1", full_review_passed=approved)
    sup, held = world.sup, []

    def stage(task, st, level, tree, findings):
        held.append((st.name, "T1" in sup._turns))
        if st.name == "implement":
            (tree / "src/b.txt").write_text("mine\n")
            wt.commit_all(tree, "T1: work")
        if st.role == "merge" and len([h for h in held if h[0] == st.name]) == 1:
            sup._task_update("T1", full_review_passed=approved)
            sup._base_conflict.add("T1")
            return False, "left the queue", None
        if st.role == "merge":
            sup._stopping = "standdown"
        return True, "ok", "m"

    sup._run_stage = stage
    sup._run_task("T1")
    assert held[0] == ("implement", False) and held[-1][1] is approved, held
    assert not sup._turns


def test_a_wait_for_a_file_gives_the_turn_back(world) -> None:
    setup(world)
    world.sup._take_turn("T1", world.tree, "develop")
    world.sup._stopping = "standdown"
    world.sup._wait_for_sibling_leases("T1", [("src/x.txt", "T9")])
    assert not world.sup._turns


@pytest.mark.parametrize("findings, turn", [([], True), (["BLOCKER: repair this"], False)])
def test_a_merge_that_a_stop_cut_takes_the_turn_again(world, findings, turn) -> None:
    setup(world)
    sup, held = world.sup, []
    sup._task_update("T1", full_review_passed=True, findings=findings, resume_after=None)

    def sync(*a):
        held.append("T1" in sup._turns)
        sup._stopping = "standdown"
        return True, []

    sup._sync_with_origin_base = sync
    sup._run_stage = lambda *a, **k: (False, "stopped", None)
    sup._run_task("T1")
    assert held[0] is turn
