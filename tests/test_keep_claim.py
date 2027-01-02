"""A task whose work was in the merge stage keeps its files for a limited time while it waits for GATE.

2027-01-02: a reviewed task came back from a red CI run, waited for GATE and gave its files back. One second later
another task took a companion of one file, and the reviewed task waited for more than an hour."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import peer_coordination as pc, services, supervisor as sup_mod, worktrees as wt
from tests.test_fleet_order import _pass, _reason, _task, fleet  # noqa: F401  (a fixture)
from tests.test_retry_lease import _held, _peer_sees, _run

FILE, COMPANION = "src/runtime.service.ts", "src/runtime.service.tick.ts"
GATE = "waiting for GATE capacity"
FULL = "GATE refused api: exceeds free budget"
CONFIG = services.parse_config({"version": 1, "services": {
    "api": {"kind": "process", "start": "true", "port": 18080, "memory_gb": 4, "cpus": 2}}})


def _gate(sup, room):
    """`room` holds the free memory and CPUs of a stub GATE."""
    sup._reload_services_config = lambda: None
    sup.services_config = CONFIG
    sup.services = SimpleNamespace(gate=SimpleNamespace(free=lambda: tuple(room)), _warm_pool={},
                                   end_task=lambda *a, **k: [], running=lambda: {})


def _wait(sup, tid, stage="merge"):
    """`tid` ran, its last stage was `stage`, and GATE refused its services for too long."""
    tree = _run(sup, tid)
    sup._task_update(tid, stage=stage)
    sup._defer_for_gate_capacity(tid, None, FULL, tree)
    sup._release_paused_lease(tid)                      # as `_run_task` does at the end of its thread
    return tree


def _lines(sup, tid):
    return [e["text"] for e in sup.store.read("/timeline") or [] if e.get("task") == tid]


def _later(monkeypatch, seconds):
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + seconds)


@pytest.fixture
def pair(fleet):  # noqa: F811
    room = [0.0, 0.0]
    sup = fleet("t-one", [_task("MERGE", owns=[FILE], services=["api"]), _task("OTHER", owns=[FILE, COMPANION])])
    _gate(sup, room)
    return sup, room


def test_a_merge_task_keeps_its_files_until_gate_has_room(pair, fleet) -> None:  # noqa: F811
    sup, room = pair
    peer = fleet("t-two", [_task("PEER", owns=[FILE])])
    _wait(sup, "MERGE")
    for _ in range(2):
        assert _pass(sup) == [] and _held(sup, "MERGE")
        assert _reason(sup, "MERGE") == GATE and "MERGE holds" in _reason(sup, "OTHER")
        assert _pass(peer) == [] and _reason(peer, "PEER") == f"t-one:MERGE holds {FILE}"
    room[:] = [8.0, 4.0]
    assert _pass(sup) == ["MERGE"] and _held(sup, "MERGE")
    assert _peer_sees(peer) == ["MERGE"]                # also between the start and the status `running`


def test_after_the_limit_the_files_are_free_and_a_second_wait_gets_no_new_limit(pair, monkeypatch) -> None:
    sup, room = pair
    tree = _wait(sup, "MERGE")
    until = sup.store.read("/plan/tasks/MERGE/gate_keeps_files")
    assert until == pytest.approx(time.time() + pc.GATE_KEEPS_FILES_S, abs=30)
    sup._task_update("MERGE", status="running")         # it started, and GATE refused it again
    sup._defer_for_gate_capacity("MERGE", None, FULL, tree)
    assert sup.store.read("/plan/tasks/MERGE/gate_keeps_files") == until and _held(sup, "MERGE")
    _later(monkeypatch, pc.GATE_KEEPS_FILES_S + 1)
    _pass(sup)
    assert not _held(sup, "MERGE")
    assert _pass(sup) == ["OTHER"]
    sup.started.clear()
    sup._running.clear()
    wt.git(tree, "checkout", "-q", "-B", "jbi/MERGE")
    sup._task_lease("MERGE", tree)
    sup._task_update("MERGE", status="ready")           # a status change gives no new limit
    sup._task_update("MERGE", status="running")
    sup._defer_for_gate_capacity("MERGE", None, FULL, tree)
    assert not _held(sup, "MERGE")


def test_a_start_of_the_services_ends_the_count(pair) -> None:
    sup, _room = pair
    _wait(sup, "MERGE")
    sup._task_update("MERGE", status="running")
    sup._services_started("MERGE")
    assert sup.store.read("/plan/tasks/MERGE/gate_keeps_files") is None


def test_an_open_pull_request_counts_when_a_slot_wait_wrote_another_stage(pair) -> None:
    sup, _room = pair
    sup._task_update("MERGE", pr_number=7)
    _wait(sup, "MERGE", "implement")
    assert _held(sup, "MERGE")


@pytest.mark.parametrize("stage", ["implement", "review-1", None])
def test_a_task_in_another_stage_gives_its_files_back_as_before(pair, stage) -> None:
    sup, _room = pair
    _wait(sup, "MERGE", stage)
    assert not _held(sup, "MERGE")
    assert any("lease released" in line for line in _lines(sup, "MERGE"))


@pytest.mark.parametrize("end", ["pause", "pause-all", "finish", "quit", "request", "waiting-model", "failed", "skipped"])
def test_a_paused_or_stopped_task_frees_its_files_at_once(pair, fleet, end) -> None:  # noqa: F811
    sup, _room = pair
    peer = fleet("t-two", [_task("PEER", owns=[FILE])])
    _wait(sup, "MERGE")
    assert _peer_sees(peer) == ["MERGE"]
    sup.hooks.stopped = lambda mode: None
    if end == "pause":
        sup.control("MERGE", "pause")
    elif end == "pause-all":
        sup.pause_all()
    elif end in ("finish", "quit"):
        sup._stopping = end
        sup._stop(end)
    else:
        sup._task_update("MERGE", status=end)
    assert not _held(sup, "MERGE") and _peer_sees(peer) == []
    sup._stopping, sup._operator_paused = None, False
    assert not pc.keeps_files({**sup.store.read("/plan/tasks/MERGE"), "status": "ready"})


@pytest.mark.parametrize("field,value", [("_stopping", "finish"), ("_operator_paused", True)])
def test_a_wait_that_starts_during_a_stop_keeps_nothing(pair, field, value) -> None:
    sup, _room = pair
    setattr(sup, field, value)
    _wait(sup, "MERGE")
    assert not _held(sup, "MERGE")
    assert not sup.store.read("/plan/tasks/MERGE/gate_keeps_files")      # a peer run reads this record


def test_a_pause_during_the_end_of_the_services_wins(pair) -> None:
    sup, _room = pair
    tree = _run(sup, "MERGE")
    sup._task_update("MERGE", stage="merge")
    sup._end_task_services = lambda tid: sup._task_update(tid, status="paused")
    sup._defer_for_gate_capacity("MERGE", None, FULL, tree)
    sup._release_paused_lease("MERGE")
    assert sup.store.read("/plan/tasks/MERGE/status") == "paused" and not _held(sup, "MERGE")


def test_two_tasks_that_wait_for_gate_never_block_each_other(fleet) -> None:  # noqa: F811
    room = [0.0, 0.0]
    runs = []
    for name, tid, mine in (("t-one", "A", "src/a.ts"), ("t-two", "B", "src/b.ts")):
        sup = fleet(name, [_task(tid, owns=[mine], services=["api"])])
        _gate(sup, room)
        _wait(sup, tid)
        runs.append(sup)
    for sup, tid in zip(runs, "AB"):                    # an amendment gives each one the file of the other
        sup.store.commit("t", sup_mod.Changes().set("plan", "tasks", tid, "owns", ["src/a.ts", "src/b.ts"]), {})
    for sup in runs:
        _pass(sup)
    assert [_held(sup, tid) for sup, tid in zip(runs, "AB")] == [False, True]
    room[:] = [8.0, 4.0]
    assert _pass(runs[1]) == ["B"]


def test_a_clock_step_makes_no_longer_claim(pair, monkeypatch) -> None:
    sup, _room = pair
    _wait(sup, "MERGE")
    _later(monkeypatch, -3600)
    assert sup._release_paused_lease("MERGE")
    monkeypatch.undo()
    assert not pc.keeps_files(sup.store.read("/plan/tasks/MERGE"))


def test_the_shown_reason_is_the_file_and_it_is_logged_one_time(pair) -> None:
    sup, room = pair
    _wait(sup, "MERGE", "implement")                    # this one gives its files back
    _pass(sup)
    assert _held(sup, "MERGE") is False
    _run(sup, "OTHER")
    before = len(_lines(sup, "MERGE"))
    sup.store.commit("t", sup_mod.Changes().set("plan", "tasks", "MERGE", "not_started", None), {})
    block = threading.Event()
    for _ in range(4):
        sup.started.clear()
        sup._running = {"OTHER": (th := threading.Thread(target=block.wait, daemon=True))}
        th.start()
        sup._admit()
    new = _lines(sup, "MERGE")[before:]
    block.set()
    assert "OTHER holds" in _reason(sup, "MERGE")
    assert len(new) == 1 and "OTHER holds" in new[0] and GATE not in new[0]


def test_a_reason_that_comes_and_goes_writes_no_line_for_each_change(pair) -> None:
    sup, _room = pair
    _wait(sup, "MERGE", "implement")
    before = len(_lines(sup, "MERGE"))
    for _ in range(5):
        for reason in ("OTHER holds src/x.ts", GATE):
            sup._record_not_started(sup.store.read("/plan"), {"MERGE": reason})
    assert len(_lines(sup, "MERGE")) == before + 1


def test_the_last_line_is_true_after_each_new_gate_line(pair) -> None:
    sup, _room = pair
    _wait(sup, "MERGE", "implement")
    for _ in range(2):
        sup._record_not_started(sup.store.read("/plan"), {"MERGE": GATE})
        sup._log_gate_wait("MERGE", "full", periodic_only=True)
        sup._record_not_started(sup.store.read("/plan"), {"MERGE": "OTHER holds src/x.ts"})
        assert _lines(sup, "MERGE")[-1].endswith("OTHER holds src/x.ts")
        sup._gate_log_interval = 0.0


def test_a_task_that_does_not_wait_for_gate_gets_no_line(pair) -> None:
    sup, _room = pair
    sup._record_not_started(sup.store.read("/plan"), {"OTHER": "MERGE holds src/x.ts"})
    assert _lines(sup, "OTHER") == []
