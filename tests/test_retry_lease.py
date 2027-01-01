"""A task keeps its files in a short retry wait, and a window that somebody closed is no fault of the model.

2026-12-31: the tmux server of a live run ended. C01-B3b waited 60 s for its retry, and W05-B7c of a peer run took
its file. The runs here have invented ids and temp folders."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import peer_coordination as pc, rigor, supervisor as sup_mod, worktrees as wt
from jbi.supervisor import Tmux
from tests.test_fleet_order import FILE, _chain, _pass, _reason, _task, fleet  # noqa: F401  (a fixture)


def _run(sup, tid):
    """Give `tid` a real worktree and lease and the status `running`."""
    tree = wt.create_worktree(sup.repo, tid, wt.head(sup.repo, "main"), sup.run_dir / "worktrees")
    wt.pin_git_metadata(tree, sup.repo)
    sup._task_lease(tid, tree)
    sup._task_update(tid, status="running")
    return tree


def _fault(sup, tid, faults=0, stage="implement"):
    tree = _run(sup, tid)
    sup._task_update(tid, infra_faults=faults)
    sup._defer_infra_fault(tid, None, stage, sup_mod.WINDOW_CLOSED, "x")
    sup._release_paused_lease(tid)                      # as `_run_task` does at the end of its thread
    return tree


def _held(sup, tid):
    return any(r["task_id"] == tid and r["released_at"] is None for r in sup.tracking.fleet()["leases"])


def _session(sup, tid, tree, reason, stage=rigor.pipeline("vibe")[0], findings=("fix this",)):
    """Run `_agent_stage` with a session that ended with exit -15 and `reason`, with half of the work done."""
    def session(*_args, **_kwargs):
        (tree / FILE).parent.mkdir(exist_ok=True)
        (tree / FILE).write_text("half\n")
        out = sup_mod.Session("s", tid, stage.role, sup.run_dir / "none", None)
        out.status, out.finished = {"exit_code": -15, "reason": reason, "turns": 0,
                                    "stderr_excerpt": "ERROR: HTTP 503"}, True
        return out
    sup.run_session = session
    sup.store.commit("t", sup_mod.Changes().set("accounts", "claude", {"enabled": True, "status": "ok"}), {})
    sup._task_update(tid, override={"pin": {"provider": "claude", "model": "neutral"}})
    return sup._agent_stage(sup.store.read(f"/plan/tasks/{tid}"), stage, tree, list(findings))


def test_the_event_of_31_dec_with_the_fleet_order(fleet, monkeypatch) -> None:  # noqa: F811
    low = fleet("t-low", [_task("LOW", owns=[FILE]), *_chain("LOW", 1)])
    high = fleet("t-high", [_task("HIGH", owns=[FILE]), *_chain("HIGH", 17)])
    tree = _run(high, "HIGH")
    ok, detail, _model = _session(high, "HIGH", tree, "sighup")
    fault = sup_mod._infra_fault("implement", detail)
    assert (ok, fault) == (False, sup_mod.WINDOW_CLOSED)
    high._defer_infra_fault("HIGH", None, "implement", fault, detail)
    high._release_paused_lease("HIGH")
    monkeypatch.setattr(sup_mod.models, "blocked", lambda *a, **k: None)
    for _ in range(2):
        assert _pass(high) == [] and _held(high, "HIGH")
        assert _pass(low) == [] and _reason(low, "LOW") == f"t-high:HIGH holds {FILE}"
        assert not low._take_lease("LOW", low.run_dir / "none")
    high._task_update("HIGH", infra_retry_at=(at := time.time() - 1), retry_keeps_files=at)     # the wait is over
    assert _pass(low) == [] and _pass(high) == ["HIGH"] and _held(high, "HIGH")
    assert (tree / FILE).read_text() == "half\n" and high.store.read("/plan/tasks/HIGH/infra_faults") == 1
    high._task_update("HIGH", status="paused")
    high._release_paused_lease("HIGH")
    assert _pass(low) == ["LOW"]


def test_a_wait_of_120_s_keeps_the_files_and_a_longer_one_never_does(fleet) -> None:  # noqa: F811
    assert [rigor.infra_retry_delay(n) for n in (2, 3)] == [120.0, 240.0]
    for name, faults, kept in (("t-two", 1, True), ("t-three", 2, False)):
        sup = fleet(name, [_task(name, owns=[FILE])])
        _fault(sup, name, faults)
        assert _held(sup, name) is kept
    sup._task_update("t-three", infra_retry_at=time.time() + 60)        # 60 s are left of a long wait
    assert pc.keeps_files_until(sup.store.read("/plan/tasks/t-three")) == 0.0


def test_a_merge_keeps_no_files_for_a_retry(fleet) -> None:  # noqa: F811
    sup = fleet("t-merge", [_task("A"), _task("B")])
    _fault(sup, "A", stage="merge")
    assert not _held(sup, "A")
    tree = _run(sup, "B")
    head = wt.head(tree, "HEAD")
    (tree / ".git").is_file() and wt.git(tree, "update-ref", "MERGE_HEAD", head)
    assert wt.merge_in_progress(tree)
    sup._defer_infra_fault("B", None, "implement", "x", "x")
    assert not sup.store.read("/plan/tasks/B/retry_keeps_files")


def test_a_retry_that_does_not_start_gives_the_files_away(fleet) -> None:  # noqa: F811
    one, two = fleet("t-one", [_task("A", owns=[FILE])]), fleet("t-two", [_task("B", owns=[FILE])])
    _fault(one, "A")
    assert two._peer_monitor.snapshot(force=True).active_leases
    late = time.time() - pc.RETRY_START_S - 1
    one._task_update("A", infra_retry_at=late, retry_keeps_files=late)
    assert not two._peer_monitor.snapshot(force=True).active_leases
    assert one._release_paused_lease("A")


@pytest.mark.parametrize("end", ["pause", "pause-all", "finish", "quit", "request", "waiting-model", "blocked",
                                 "ready", "failed", "gate", "skipped"])
def test_each_other_status_ends_the_claim(fleet, end) -> None:  # noqa: F811
    sup = fleet("t-end", [_task("ROOT"), _task("A", owns=[FILE])])
    tree = _fault(sup, "A")
    assert _held(sup, "A")
    sup.hooks.stopped = lambda mode: None
    if end == "pause":
        sup.control("A", "pause")
    elif end == "pause-all":
        sup.pause_all()
    elif end in ("finish", "quit"):
        sup._stopping = end
        sup._stop(end)
    elif end == "blocked":
        sup.store.commit("t", sup_mod.Changes().set("plan", "tasks", "A", "deps", ["ROOT"]), {})
        sup._block_dependents("ROOT")
    elif end == "gate":
        sup._defer_for_gate_capacity("A", None, "full", tree)
    else:
        sup._task_update("A", status=end)
    assert not _held(sup, "A")
    assert not sup.store.read("/plan/tasks/A/retry_keeps_files")
    if end == "ready":
        assert not sup._release_paused_lease("A")


def test_a_fault_after_a_stop_or_a_pause_of_the_run_keeps_nothing(fleet) -> None:  # noqa: F811
    for name, field, value in (("t-stop", "_stopping", "finish"), ("t-pause", "_operator_paused", True)):
        sup = fleet(name, [_task(name, owns=[FILE])])
        setattr(sup, field, value)
        _fault(sup, name)
        assert not _held(sup, name)


def test_only_a_ready_task_with_the_same_retry_time_keeps_its_files(fleet) -> None:  # noqa: F811
    task = {"status": "ready", "infra_retry_at": 50.0, "retry_keeps_files": 50.0}
    assert pc.keeps_files_until(task) == 50.0 + pc.RETRY_START_S
    for change in ({"status": "paused"}, {"infra_retry_at": None}, {"infra_retry_at": 60.0}, {"retry_keeps_files": None}):
        assert pc.keeps_files_until({**task, **change}) == 0.0


def _peer_sees(peer):
    return [x.task_id for x in peer._peer_monitor.snapshot(force=True).active_leases]


def test_a_clock_that_steps_back_ends_the_claim_for_the_owner_and_the_peer(fleet, monkeypatch) -> None:  # noqa: F811
    one, two = fleet("t-one", [_task("A", owns=[FILE])]), fleet("t-two", [_task("B", owns=[FILE])])
    tree = _fault(one, "A", 1)
    (tree / "edit.txt").write_text("not committed\n")           # the owner cannot release, so the peer must decide
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() - 5)       # a small correction of the clock ends nothing
    assert _peer_sees(two) == ["A"] and not one._release_paused_lease("A") and _peer_sees(two) == ["A"]
    monkeypatch.setattr(time, "time", lambda: real() - 3600)
    assert _peer_sees(two) == []
    assert not one._release_paused_lease("A") and _held(one, "A")
    monkeypatch.setattr(time, "time", real)
    assert _peer_sees(two) == [], "the claim came back"
    (tree / "edit.txt").unlink()
    assert one._release_paused_lease("A")


def test_a_clean_task_gives_its_lease_away_when_the_clock_steps_back(fleet, monkeypatch) -> None:  # noqa: F811
    sup = fleet("t-one", [_task("A", owns=[FILE])])
    _fault(sup, "A", 1)
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() - 3600)
    assert sup._release_paused_lease("A") and not _held(sup, "A")


@pytest.mark.parametrize("field,value", [("_stopping", "finish"), ("_operator_paused", True)])
def test_a_dirty_fault_after_a_stop_or_a_pause_blocks_no_peer(fleet, field, value) -> None:  # noqa: F811
    one, two = fleet("t-one", [_task("A", owns=[FILE])]), fleet("t-two", [_task("B", owns=[FILE])])
    tree = _run(one, "A")
    (tree / "edit.txt").write_text("not committed\n")
    setattr(one, field, value)
    one._defer_infra_fault("A", None, "implement", sup_mod.WINDOW_CLOSED, "x")
    assert not one.store.read("/plan/tasks/A/retry_keeps_files") and _peer_sees(two) == []
    assert not one._release_paused_lease("A") and _held(one, "A")       # the edits stay under the lease, as before


@pytest.mark.parametrize("end", ["pause", "stop"])
def test_a_stop_or_a_pause_during_a_fault_leaves_no_claim(fleet, monkeypatch, end) -> None:  # noqa: F811
    """The fault read "no stop" and writes its claim while the stop already ends the claims."""
    sup = fleet("t-one", [_task("A", owns=[FILE])])
    _run(sup, "A")
    sup.hooks.stopped = lambda mode: None
    real, threads = sup._task_update, []

    def update(tid, *args, **values):
        if values.get("retry_keeps_files"):
            sup._stopping = "finish" if end == "stop" else None
            threads.append(threading.Thread(target=sup.pause_all if end == "pause" else sup._stop,
                                            args=() if end == "pause" else ("finish",)))
            threads[0].start()
            threads[0].join(0.5)
        return real(tid, *args, **values)
    monkeypatch.setattr(sup, "_task_update", update)
    sup._defer_infra_fault("A", None, "implement", "x", "x")
    threads[0].join(20)
    assert not sup.store.read("/plan/tasks/A/retry_keeps_files")


@pytest.mark.parametrize("detail,fault", [(f"{sup_mod.WINDOW_CLOSED} (exit -15, sighup)", sup_mod.WINDOW_CLOSED),
                                          ("HTTP 503 (exit 1)", "review outage"), ("", "review outage")])
def test_a_closed_window_of_a_diagnosis_or_a_method_review_has_the_clear_text(fleet, monkeypatch, detail, fault) -> None:  # noqa: F811,E501
    sup = fleet("t-diag", [_task("A", owns=[FILE])])
    tree = _run(sup, "A")
    monkeypatch.setattr(sup, "_agent_stage", lambda *a, **k: (False, detail, "m"))
    monkeypatch.setattr(sup, "_run_registry_tests", lambda *a, **k: (True, []))
    sup._review_method("A", sup.store.read("/plan/tasks/A"), tree, None)
    sup._task_update("A", status="running")
    sup._diagnose("A", {**sup.store.read("/plan/tasks/A"), "diagnosis": {"due": True}}, tree)
    task = sup.store.read("/plan/tasks/A")
    assert [h["fault"] for h in task["infra_history"]] == [fault, fault] and task["infra_faults"] == 2


def test_a_dead_run_keeps_nothing(fleet) -> None:  # noqa: F811
    one, two = fleet("t-one", [_task("A", owns=[FILE])]), fleet("t-two", [_task("B", owns=[FILE])])
    _fault(one, "A")
    (one.run_dir / "control.json").write_text(json.dumps({"pid": 2 ** 22 + 1}))
    assert not two._peer_monitor.snapshot(force=True).active_leases


@pytest.mark.parametrize("reason,closed", [("sighup", True), ("sigterm", False)])
def test_a_closed_window_cools_no_lane(fleet, monkeypatch, reason, closed) -> None:  # noqa: F811
    sup = fleet("t-win", [_task("A", owns=[FILE])])
    tree, failures = _run(sup, "A"), []
    monkeypatch.setattr(sup.cooldowns, "record_failure", lambda *a: failures.append(a))
    _ok, detail, _model = _session(sup, "A", tree, reason)
    assert detail.startswith(sup_mod.WINDOW_CLOSED) is closed
    assert (bool(sup.cooldowns.lanes()), bool(failures), "A" in sup._zero_work_reroute) == (not closed,) * 3
    if closed:
        assert not sup_mod._transient_provider_error(detail)
        assert sup_mod._infra_fault("review", detail, {"a": (False, detail)}) == sup_mod.WINDOW_CLOSED
        assert sup_mod._infra_fault("review", detail, {"a": (False, detail), "b": (False, "HTTP 503")}) == "review outage"
        assert sup_mod._infra_fault("implement", f"HTTP 503 {detail}") == "provider error or no receipt"


def test_a_window_that_closes_each_time_opens_a_request_at_the_limit(fleet) -> None:  # noqa: F811
    sup = fleet("t-loop", [_task("A", owns=[FILE])])
    _fault(sup, "A", rigor.INFRA_FAULT_LIMIT - 1)
    assert sup.store.read("/plan/tasks/A/status") == "request" and not _held(sup, "A")
    assert [r["reason"] for r in sup.store.read("/requests").values()] == [sup_mod.WINDOW_CLOSED]


def test_the_shim_calls_an_ended_server_sighup(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TMUX_TMPDIR", str(tmp_path))
    monkeypatch.delenv("TMUX", raising=False)
    socket, status = f"jbi-t-{uuid.uuid4().hex[:8]}", tmp_path / "status.json"
    (tmp_path / "spec.json").write_text(json.dumps({
        "cmd": ["sleep", "600"], "cwd": str(tmp_path), "provider": "simulator", "env": {}, "parent_pid": os.getpid(),
        "status": str(status), "log": str(tmp_path / "log")}))
    server = Tmux(socket, tmp_path)

    def ended():
        try:
            return json.loads(status.read_text()).get("ended")
        except (OSError, ValueError):
            return None
    try:
        assert server.open("w", [sys.executable, "-m", "jbi.shim", str(tmp_path / "spec.json")])
        for check in (status.exists, ended):
            end = time.monotonic() + 15
            while not check() and time.monotonic() < end:
                time.sleep(0.05)
            subprocess.run(["tmux", "-L", socket, "kill-server"], capture_output=True)
        assert json.loads(status.read_text())["reason"] == "sighup"
    finally:
        server.kill_server()
