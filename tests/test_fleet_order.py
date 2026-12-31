"""One order of work for all runs: the user's order, then the number of dependent tasks (founder, 2026-12-31)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from jbi import cli, fleet_priority as fp, model_slots, peer_coordination as pc, protocol, supervisor as sup_mod, waves
from jbi import worktrees as wt
from jbi.store import Changes, Store, now
from tests.test_base_moves import world  # noqa: F401  (a fixture)
from tests.test_landing_turn import other_run, setup

FILE = "src/tp-turn-driver.service.ts"
Q = [("glm", "qwen")]
TPH = "r-tph"


def _task(tid, deps=(), owns=None, **extra):
    return {"id": tid, "title": tid, "goal": f"Change {tid}", "deps": list(deps),
            "owns": [f"src/{tid}.ts"] if owns is None else list(owns), "acceptance": "true", **extra}


def _chain(root, count):
    return [_task(f"{root}-d{i}", [root if i == 0 else f"{root}-d{i - 1}"]) for i in range(count)]


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    """Build runs of one repository. Each run has a real store, tracking store and `_admit`."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    wt.commit_all(repo, "init")
    runs, opened = tmp_path / "runs", []
    monkeypatch.setenv("JBI_MODEL_SLOTS_DIR", str(tmp_path / "slots"))
    monkeypatch.setattr(cli, "HOME", tmp_path)

    def make(name, tasks, *, pid=None, places=4):
        run_dir = runs / name
        run_dir.mkdir(parents=True)
        state = protocol.initial_state(name, now(), name=name, mode="feature", target=str(repo),
                                       max_sessions=places, lanes=1, tmux="")
        state["config"].update(rigor="vibe", dry_run=False)
        store = Store(run_dir / "run.db", state)
        store.commit("plan.updated", Changes().replace("plan", waves.compile_plan(tasks, 1)).replace("run", "phase", "execute")
                     .set("bootstrap", "branch", "main").set("bootstrap", "base_branch", "main"), {})
        (run_dir / "control.json").write_text(json.dumps({"pid": pid or os.getpid(), "token": "SECRET-KEY", "url": "http://x"}))
        sup = sup_mod.Supervisor(store, SimpleNamespace(), run_dir, repo=repo, use_tmux=False)
        sup._reconcile_quota_pause = lambda: False
        sup._peer_monitor = pc.PeerFleetMonitor(runs, run_dir, repo, ttl_s=0.0)
        sup.started = []
        sup._run_task = sup.started.append
        opened.append(sup)
        return sup

    make.home = tmp_path
    yield make
    for sup in opened:
        sup.tracking.close()
        sup.store.close()


def _pass(sup):
    """Run one admission pass and return the tasks that it started."""
    sup.started.clear()
    sup._running.clear()
    sup._admit()
    for thread in list(sup._running.values()):
        thread.join(5)
    return list(sup.started)


def _hold(sup, tid):
    """Give `tid` a live lease and a running status, as `_take_lease` does."""
    owns, tree = sup.store.read(f"/plan/tasks/{tid}/owns"), sup.run_dir / "worktrees" / tid
    tree.mkdir(parents=True, exist_ok=True)
    sup.tracking.create_task(task_id=tid, title=tid, owns=owns, branch=f"jbi/{tid}", worktree=tree,
                             base_commit="0" * 40, node="t")
    sup.tracking.dispatch(tid, session_id=f"s-{tid}", owns=owns, branch=f"jbi/{tid}", worktree=tree)
    sup._task_update(tid, status="running")


def _reason(sup, tid):
    return (sup.store.read(f"/plan/tasks/{tid}/not_started") or {}).get("reason") or ""


def _put(fleet, *nodes, top=False):
    fp.add(fleet.home, list(nodes), reason="demo", by="founder", top=top)


def _view(name, **tasks):
    return pc.RunView(name, {tid: {"status": "blocked", **doc} for tid, doc in tasks.items()})


def _low_and_high(fleet, **peer):
    return (fleet("r-low", [_task("LOW", owns=[FILE])]),
            fleet("r-high", [_task("HIGH", owns=[FILE, "src/second.ts"]), *_chain("HIGH", 3)], **peer))


# ---- (1) the rank

def test_the_rank_counts_each_open_task_once_over_all_runs() -> None:
    views = [_view("a", R={}, L={"deps": ["R"]}, M={"deps": ["R"]}, N={"deps": ["L", "M"]}, SAME={}),
             _view("b", X={"hold": "waits for N to merge"}, Y={"upstream_deps": ["X", "N"], "deps": ["X"]}, SAME={},
                   DONE={"status": "merged", "deps": ["SAME"]}, AFTER={"deps": ["DONE"]}, ENV={"hold": "N"})]
    ranks = pc.fleet_ranks(views)
    assert (ranks[("a", "R")], ranks[("a", "N")], ranks[("b", "X")]) == (5, 2, 1)
    assert ranks[("a", "SAME")] == ranks[("b", "SAME")] == 0        # nothing waits through a merged task
    assert pc.fleet_ranks(views, [("dead", frozenset({"N"}))])[("a", "R")] == 3


def test_the_order_changes_after_a_merge_in_a_peer_run(fleet) -> None:
    own = fleet("r-own", [_task("A"), _task("B"), *_chain("B", 1)], places=1)
    peer = fleet("r-peer", [_task(n) for n in "XY"])
    for n in "XY":
        peer._task_update(n, status="paused", hold="waits for A to merge")
    assert _pass(own) == ["A"]
    for n in "XY":
        peer._task_update(n, status="merged")
    assert _pass(own) == ["B"]


def test_equal_scores_keep_the_live_order_and_a_merge_goes_first(fleet) -> None:
    sup = fleet("r-own", [_task(n) for n in ("OLD", "REVIEW", "NEW", "MERGE")])
    sup._review_blocked = lambda *a, **k: None
    sup._task_update("REVIEW", status="awaiting_review")
    sup._task_update("NEW", ready_since="2026-12-01T00:00:00Z")
    assert _pass(sup) == ["REVIEW", "NEW", "OLD", "MERGE"]
    sup._task_update("MERGE", stage="merge", resume_after="implement")
    assert _pass(sup) == ["MERGE", "REVIEW", "NEW", "OLD"]


def test_a_running_task_has_no_merge_place_from_its_old_stage() -> None:
    task = {"resume_after": "implement", "status": "ready"}
    assert waves.merge_ready(task, {"rigor": "vibe"}) and not waves.merge_ready({**task, "status": "running"}, {"rigor": "vibe"})


# ---- (3) who gets a free file

def test_c01_b3b_gets_the_file_before_w05_b7c(fleet) -> None:
    """2026-12-31: C01-B3b (17 dependents) waited because W05-B7c (1 dependent) asked first."""
    wave8 = fleet("r-wave8", [_task("W05-B7c", owns=[FILE]), *_chain("W05-B7c", 1)])
    wave9 = fleet("r-wave9", [_task("C01-B3b", owns=[FILE]), *_chain("C01-B3b", 17)])
    assert _pass(wave8) == [] and _reason(wave8, "W05-B7c").startswith(f"yields {FILE} to r-wave9:C01-B3b")
    assert _pass(wave9) == ["C01-B3b"]
    _hold(wave9, "C01-B3b")
    assert _pass(wave8) == [] and _reason(wave8, "W05-B7c") == f"r-wave9:C01-B3b holds {FILE}"
    wave9._task_update("C01-B3b", status="paused")
    assert _pass(wave8) == ["W05-B7c"]
    _hold(wave8, "W05-B7c")                            # a running task keeps its file, and the higher task waits
    wave9._task_update("C01-B3b", status="ready")
    assert _pass(wave9) == [] and wave8.store.read("/plan/tasks/W05-B7c/status") == "running"


@pytest.mark.parametrize("case", ["paused", "request", "retry", "places", "own-holder", "other-path", "run-paused",
                                  "stopping", "model-wait", "note", "dependency", "merged"])
def test_a_task_yields_only_to_a_task_that_can_start(fleet, case) -> None:
    low, peer = _low_and_high(fleet)
    assert _pass(low) == []                            # the control: HIGH can start, so LOW yields
    put = lambda *path_value: peer.store.commit("test", Changes().set(*path_value), {})
    values = {"paused": {"status": "paused", "paused_by": "user"}, "retry": {"infra_retry_at": time.time() + 900},
              "places": {"not_started": {"reason": "all 4 session places are in use"}},
              "own-holder": {"not_started": {"reason": "X holds a path that this task owns"}},
              "note": {"not_started": {"reason": "waiting for GATE capacity"}}, "dependency": {"deps": ["HIGH-d2"]},
              "model-wait": {"status": "waiting-model", "waiting_reason": "paused until 2099-01-01T00:00:00Z"},
              "merged": {"status": "merged"}}
    if case in values:
        peer._task_update("HIGH", **values[case])
    elif case == "request":
        put("requests", {"q1": {"id": "q1", "task": "HIGH", "status": "open"}})
    elif case == "other-path":
        _hold(fleet("r-busy", [_task("BUSY", owns=["src/second.ts"])]), "BUSY")
    else:
        put("run", *(("operator_pause", {"paused": True}) if case == "run-paused" else ("stopping", {"mode": "finish"})))
    assert _pass(low) == ["LOW"]


def test_a_dead_or_stopped_peer_blocks_nobody(fleet) -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        low, peer = _low_and_high(fleet, pid=child.pid)
        assert _pass(low) == []
        child.send_signal(19)                          # SIGSTOP: the process answers signal 0 and schedules nothing
        for _ in range(200):
            if not pc._pid_schedules(peer.run_dir):
                break
            time.sleep(0.02)
        assert _pass(low) == ["LOW"]
        child.kill()                                   # a zombie until `wait`
        for _ in range(200):
            if Path(f"/proc/{child.pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z":
                break
            time.sleep(0.02)
        assert _pass(low) == ["LOW"]
        child.wait(5)
        assert _pass(low) == ["LOW"]
        (peer.run_dir / "control.json").write_text(json.dumps({"pid": os.getpid()}))
        assert _pass(low) == []
        os.utime(peer.run_dir / "control.json", (1e9, 1e9))        # the process number belongs to a newer process
        assert _pass(low) == ["LOW"]
    finally:
        child.kill()
        child.wait(5)


def test_one_wait_has_one_yield_total_and_a_long_gap_counts_as_one_minute(fleet, monkeypatch) -> None:
    low, _peer = _low_and_high(fleet)
    clock = [1000.0]
    monkeypatch.setattr(sup_mod.time, "monotonic", lambda: clock[0])
    waited = 0
    while _pass(low) == []:
        clock[0] += 3000 if waited == 0 else 30
        waited += 60 if waited == 0 else 30
        assert waited <= sup_mod.YIELD_MAX_S
    assert waited == sup_mod.YIELD_MAX_S
    assert _pass(low) == ["LOW"]                       # a start that ends before the lease gives no new yield
    low._initial_lease_conflicts = lambda *a: []
    low._task_lease = lambda *a: None
    assert low._take_lease("LOW", low.run_dir)
    low._task_update("LOW", status="ready")
    assert _pass(low) == []


def test_crossed_files_always_start_a_task_and_a_yielding_task_stops_nobody(fleet) -> None:
    a, b, c = (fleet(f"r-{n}", [_task(n, owns=owns), *_chain(n, depth)]) for n, owns, depth in (
        ("A", ["src/x.ts"], 1), ("B", ["src/x.ts", "src/y.ts"], 2), ("C", ["src/y.ts"], 3)))
    assert (_pass(b), _pass(a), _pass(c)) == ([], ["A"], ["C"])     # B yields to C, so A does not wait for B
    one, two = (fleet(f"r-{n}", [_task(n, owns=["src/z.ts"])]) for n in ("one", "two"))
    assert (_pass(one), _pass(two)) == (["one"], ["two"])           # equal: `_take_lease` lets only one have the file


def test_a_file_holder_gets_the_rank_of_the_task_that_waits(fleet) -> None:
    low = fleet("r-low", [_task("MID"), *_chain("MID", 2), _task("LOW", owns=[FILE])], places=1)
    high = fleet("r-high", [_task("HIGH", owns=[FILE]), *_chain("HIGH", 5)])
    _hold(low, "LOW")
    low._review_blocked = lambda *a, **k: None
    low._task_update("LOW", status="awaiting_review")
    assert _pass(low) == ["LOW"] and low._score_of("LOW") == 5
    high._task_update("HIGH", status="paused", paused_by="user")
    assert _pass(low) == ["MID"] and low._score_of("LOW") == 0


def test_a_task_of_the_same_run_that_has_no_model_keeps_no_file(fleet, monkeypatch) -> None:
    sup = fleet("r-own", [_task("HIGH", owns=[FILE]), *_chain("HIGH", 3), _task("LOW", owns=[FILE])])
    fleet("r-peer", [_task("OTHER")])
    monkeypatch.setattr(sup_mod.models, "blocked", lambda _s, task, **_k: "no model" if task["id"] == "HIGH" else None)
    assert _pass(sup) == ["LOW"]


def test_a_yield_is_no_wait_for_a_lease() -> None:
    task = {"status": "ready", "owns": ["src/release.ts"], "not_started": {"reason": "yields src/release.ts to r:HIGH, which goes first"}}
    assert pc.extract_lease_wait(task, {}) is None


# ---- (3) the slot line and the landing turn

def _pool(path):
    return model_slots.ModelSlotPool(slots_dir=path / "slots", caps_override={"qwen": 1})


def _ask(pool, task, run, score=0):
    got = pool.try_acquire_priority(Q, task_id=task, run_id=run, role="implement", score=score)
    return got[1] if got else None


def test_the_slot_line_serves_the_highest_score_then_the_longest_wait(tmp_path) -> None:
    one, two = _pool(tmp_path), _pool(tmp_path)
    held = _ask(one, "HOLDER", "r1")
    for task, run, score in (("EARLY", "r1", 0), ("LATE", "r2", 0), ("BIG", "r2", 17)):
        assert _ask(one, task, run, score) is None
        time.sleep(0.01)
    assert two.waits_of("r2", "BIG") == ["qwen"] and two.waits_of("r1", "HOLDER") == []
    held.release()
    assert _ask(two, "LATE", "r2") is None and _ask(two, "EARLY", "r1") is None
    held = _ask(two, "BIG", "r2", 17)
    assert held
    two.return_to_line("r2", "BIG")                # a session that only prepared the work
    held.release()
    assert _ask(one, "EARLY", "r1") is None
    assert _ask(one, "EARLY", "r1", 18)                # the present score counts at once
    assert _ask(two, "LATE", "r2") is None


def test_a_new_score_reaches_the_other_run_and_the_wait_stays(tmp_path) -> None:
    pool = _pool(tmp_path)
    held = _ask(pool, "HOLDER", "r")
    _ask(pool, "A", "r", 1), _ask(pool, "B", "r", 2)
    path = next((tmp_path / "slots").glob("waiting/*/r__a.json"))
    since = json.loads(path.read_text())["since"]
    _ask(pool, "A", "r", 3)
    assert json.loads(path.read_text()) == {"since": since, "run": "r", "task": "A", "score": 3}
    held.release()
    assert _ask(pool, "B", "r", 2) is None and _ask(pool, "A", "r", 3)


@pytest.mark.parametrize("extra", [{}, {"score": "x"}, {"score": None}, {"score": True}, {"score": [1]}])
def test_a_record_of_older_code_or_a_damaged_score_counts_as_zero(tmp_path, extra) -> None:
    pool = _pool(tmp_path)
    held = _ask(pool, "HOLDER", "r")
    path = tmp_path / "slots" / "waiting" / "qwen" / "r__old.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"since": time.time() - 60, "run": "r", "task": "OLD", **extra}))
    assert _ask(pool, "NEW", "r") is None
    held.release()
    assert _ask(pool, "NEW", "r") is None and _ask(pool, "HIGH", "r", 1)


def test_each_slot_request_carries_the_score(fleet) -> None:
    sup = fleet("r-own", [_task("A"), *_chain("A", 4)])
    _pass(sup)
    seen = []
    sup.model_slots = SimpleNamespace(
        blocked=lambda: frozenset(),
        try_acquire_priority=lambda c, **k: seen.append(k["score"]) or (0, "lease"),
        try_acquire=lambda *a, **k: seen.append(k["score"]) or (_ for _ in ()).throw(KeyboardInterrupt))
    task, state = sup.store.read("/plan/tasks/A"), sup.store.snapshot()[1]
    choice = SimpleNamespace(provider="claude", model="m")
    stage = SimpleNamespace(role="implement", name="implement")
    sup_mod.models.ordered_candidates, real = (lambda *a, **k: [choice]), sup_mod.models.ordered_candidates
    try:
        sup._select_with_slot(state, "implement", stage="implement", task=task)
        sup._select_frontier_with_slot(state, task=task, preferred=choice)
        with pytest.raises(KeyboardInterrupt):
            sup._agent_stage(task, stage, sup.run_dir, [], forced_choice=choice)
        sup.services_config, sup._task_services = {}, lambda _t: ["redis"]
        sup._reserve_model_slot("A", stage)
    finally:
        sup_mod.models.ordered_candidates = real
    assert seen == [4, 4, 4, 4]


def _landing(world, score):
    setup(world)
    peer, cls = other_run(world)
    peer._landing_line = model_slots.ModelSlotPool(slots_dir=world.sup.run_dir.parent / "line", caps_override={})
    peer._scores = {"LOW": score}
    name = hashlib.sha256(peer._peer_monitor.repo_id.encode()).hexdigest()[:12]
    waiter = threading.Thread(target=cls._take_turn, args=(peer, "LOW", world.tree, "develop"), daemon=True)
    return peer, cls, name, waiter, lambda: list((world.sup.run_dir.parent / "line").glob("waiting/*/*low.json"))


def test_the_score_decides_who_lands_next(world) -> None:
    peer, cls, name, waiter, mine = _landing(world, 3 + waves.MERGE_FIRST)      # its slot place does not count here
    assert peer._landing_line.may_go(name, TPH, "TPH-B2", fp._PLACE)
    waiter.start()
    time.sleep(0.5)
    assert waiter.is_alive() and not peer._turns and mine()                    # the turn is free, but not for LOW
    peer._landing_line.leave(name, TPH, "TPH-B2")
    waiter.join(5)
    assert "LOW" in peer._turns and not mine()
    cls._drop_turn(peer, "LOW")


def test_a_stop_in_the_landing_line_leaves_no_record_and_a_queued_head_never_waits(world) -> None:
    peer, cls, name, waiter, mine = _landing(world, 0)
    assert peer._landing_line.may_go(name, TPH, "TPH-B2", 5)
    assert cls._take_turn(peer, "LOW", world.tree, "develop", wait=False) and "LOW" in peer._turns
    cls._drop_turn(peer, "LOW")
    waiter.start()
    for _ in range(200):
        if mine():
            break
        time.sleep(0.02)
    peer._stopping = "quit"
    waiter.join(5)
    assert not waiter.is_alive() and not mine() and not peer._turns


# ---- (2) the user's order

def test_the_user_goes_before_a_rank_of_17_in_each_run_and_a_merge_before_the_user(fleet) -> None:
    tph = fleet(TPH, [_task("TPH-B2", owns=[FILE]), _task("DONE")], places=1)
    wave9 = fleet("r-wave9", [_task("C01-B3b", owns=[FILE]), *_chain("C01-B3b", 17)])
    assert "TPH-B2" not in _pass(tph)
    _put(fleet, (TPH, "TPH-B2"))
    assert _pass(wave9) == [] and _reason(wave9, "C01-B3b").startswith(f"yields {FILE} to {TPH}:TPH-B2")
    assert _pass(tph) == ["TPH-B2"]
    tph._task_update("DONE", stage="merge", resume_after="implement")
    assert _pass(tph) == ["DONE"]
    tph._task_update("TPH-B2", stage="merge", resume_after="implement")
    assert _pass(tph) == ["TPH-B2"]                    # between two merges the user decides


def test_a_chosen_task_pulls_up_what_it_waits_for_in_each_run(fleet) -> None:
    base = fleet("r-base", [_task("P1"), _task("P2", ["P1"]), _task("BIG"), *_chain("BIG", 9), _task("HOLDER", owns=[FILE])],
                 places=1)
    tph = fleet(TPH, [_task("TPH-B2", owns=[FILE])])
    tph._task_update("TPH-B2", status="paused", hold="waits for P2 to merge")
    _hold(base, "HOLDER")
    _put(fleet, (TPH, "TPH-B2"))
    assert _pass(base) == ["P1"]
    _pass(tph)
    assert base._score_of("HOLDER") > fp._PLACE > base._score_of("BIG") and tph._score_of("TPH-B2") == 0      # it is paused
    assert base.store.read("/plan/tasks/HOLDER/status") == "running"
    rows = {r["task"]: r for r in pc.fleet_rank_rows(fleet.home / "runs", entries=fp.Reader(fleet.home).entries())}
    assert (rows["P1"]["priority"], rows["P1"]["needed_by"]) == ("needed by TPH-B2", f"{TPH}:TPH-B2")
    assert rows["TPH-B2"]["priority"] == "user" and rows["BIG"]["priority"] is None
    base._task_update("HOLDER", status="paused", paused_by="user")      # it blocks no peer run now
    rows = {r["task"]: r for r in pc.fleet_rank_rows(fleet.home / "runs", entries=fp.Reader(fleet.home).entries())}
    assert rows["HOLDER"]["priority"] is None


def test_the_order_of_the_entries_a_whole_run_and_the_end_of_an_entry(fleet) -> None:
    sup = fleet("r-own", [_task("BIG"), *_chain("BIG", 5), _task("SMALL"), _task("LAST")], places=1)
    _put(fleet, ("r-own", "LAST"), ("r-own", "SMALL"))
    assert _pass(sup) == ["LAST"]
    _put(fleet, ("r-own", "SMALL"), top=True)
    assert _pass(sup) == ["SMALL"]
    sup._task_update("SMALL", status="merged")
    sup._task_update("LAST", status="skipped")
    _pass(sup)
    assert fp.Reader(fleet.home).entries() == []
    views = [_view("r-own", OLD={"status": "merged"}, NEW={}), _view("r-x", TOP={}, D={"deps": ["TOP"]})]
    entry = fp.Entry("r-own", "", "demo", "founder", "x")
    scores, _ranks, marks = pc.work_order(views, (), (), [entry])
    assert max(scores, key=scores.get) == ("r-own", "NEW") and set(marks) == {("r-own", "NEW")}


def test_two_chosen_tasks_that_hold_the_files_of_each_other_end() -> None:
    views = [_view("r1", A={"owns": ["x", "y"], "status": "running"}), _view("r2", B={"owns": ["x", "y"], "status": "running"})]
    leases = [pc.PeerLease("r1", "A", ("x",)), pc.PeerLease("r2", "B", ("y",))]
    entries = [fp.Entry("r1", "A", "d", "f", "x"), fp.Entry("r2", "B", "d", "f", "x")]
    scores, _ranks, marks = pc.work_order(views, (), leases, entries)
    assert len(scores) == 2 and {(m.place, m.label) for m in marks.values()} == {(0, "user")}


def test_a_chosen_task_that_cannot_start_blocks_nobody(fleet) -> None:
    low = fleet("r-low", [_task("LOW", owns=[FILE])])
    tph = fleet(TPH, [_task("FIRST"), _task("TPH-B2", ["FIRST"], owns=[FILE])])
    _put(fleet, (TPH, "TPH-B2"))
    tph._task_update("FIRST", status="request")
    assert _pass(tph) == [] and _pass(low) == ["LOW"]


def test_a_run_that_finishes_gets_a_new_order_and_starts_no_task(fleet) -> None:
    sup = fleet("r-own", [_task("T1"), _task("NEW")])
    _hold(sup, "T1")
    sup._stopping = "finish"
    _put(fleet, ("r-own", "T1"))
    assert _pass(sup) == [] and sup._score_of("T1") > fp._PLACE


def _order_lines(sup):
    return [e["text"] for e in sup.store.read("/timeline") if e["kind"] == "order"]


def test_a_damaged_record_gives_the_default_order_and_one_line(fleet, capsys) -> None:
    sup = fleet("r-own", [_task("BIG"), *_chain("BIG", 3), _task("SMALL")], places=1)
    record = fleet.home / fp.RECORD
    three = lambda: [_pass(sup) for _ in range(3)] == [["BIG"]] * 3
    assert three() and len(_order_lines(sup)) == 1 and "no record" in _order_lines(sup)[0]
    for bad in ('{"entries": [', '{"entries": [{"run": 5}]}', "[]", '{"entries": {}}', '{"entries": null}', '{"entries": [5]}',
                "[" * 100_000, '{"entries": [{"run": "\\ud800", "task": "", "reason": "", "by": "", "at": ""}]}'):
        before = len(_order_lines(sup))
        record.write_text(bad)
        assert three() and len(_order_lines(sup)) == before + 1 and "damaged" in _order_lines(sup)[-1]
        assert cli.main(["fleet", "prioritize", "SMALL", "--reason", "x"]) == 1
        assert record.read_text() == bad               # a command never writes over what it cannot read
    fp.remove(fleet.home, None)
    _put(fleet, ("r-own", "SMALL"))
    assert _pass(sup) == ["SMALL"]
    record.chmod(0)
    try:
        assert three() and cli.main(["fleet", "prioritize", "BIG", "--reason", "x"]) == 1
        assert "PermissionError" in capsys.readouterr().err
    finally:
        record.chmod(0o600)
    assert _pass(sup) == ["SMALL"]


def test_a_read_that_fails_one_time_is_tried_again(fleet, monkeypatch) -> None:
    _put(fleet, ("r-own", "A"))
    reader, lines = fp.Reader(fleet.home), []
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", lambda *_a, **_k: (_ for _ in ()).throw(OSError(5, "Input/output error")))
        assert reader.entries(lines.append) == reader.entries(lines.append) == [] and len(lines) == 1
    assert [e.task for e in reader.entries(lines.append)] == ["A"]      # the file itself did not change


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_a_full_disk_changes_nothing_and_a_stuck_writer_stops_no_pass(fleet, monkeypatch, capsys, step) -> None:
    sup = fleet("r-own", [_task("A"), _task("B")])
    _put(fleet, ("r-own", "A"))
    before = (fleet.home / fp.RECORD).read_text()

    def full(*_a):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(fp.os, step, full)
        assert cli.main(["fleet", "prioritize", "B", "--reason", "x"]) == cli.main(["fleet", "unprioritize", "--all"]) == 1
        assert "No space left on device" in capsys.readouterr().err
    assert (fleet.home / fp.RECORD).read_text() == before and not list(fleet.home.glob("*.tmp*"))
    sup._task_update("A", status="merged")
    with fp._locked(fleet.home):
        worker = threading.Thread(target=_pass, args=(sup,), daemon=True)
        worker.start()
        worker.join(10)
        assert not worker.is_alive()
    monkeypatch.setattr(fp, "_save", full)
    assert [_pass(sup) for _ in range(3)] == [["B"]] * 3
    assert len(_order_lines(sup)) == 1 and "keeps an ended task" in _order_lines(sup)[0]


def test_two_writers_at_one_time_lose_no_entry(tmp_path) -> None:
    code = ("import sys; from pathlib import Path; from jbi import fleet_priority as f\n"
            "for i in range(25): f.add(Path(sys.argv[1]), [('r', sys.argv[2] + str(i))], reason='x', by='t')")
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), n], cwd=Path(__file__).parents[1]) for n in "AB"]
    assert [p.wait(60) for p in procs] == [0, 0] and len(fp.Reader(tmp_path).entries()) == 50


# ---- (4) the commands

def test_the_commands(fleet, capsys) -> None:
    fleet("r-one", [_task("TPH-B1"), _task("SAME")])
    two = fleet("r-two", [_task("BIG"), *_chain("BIG", 4), _task("SAME"), _task("LOW", owns=["src/BIG.ts"])])
    two._task_update("BIG", pr_number=1500)

    def run(*argv):
        code = cli.main(["fleet", *argv])
        got = capsys.readouterr()
        return code, got.out, got.err

    code, _out, err = run("prioritize", "SAME", "--reason", "x")
    assert code == 1 and "ambiguous" in err and "r-one:SAME" in err and "r-two:SAME" in err
    assert "r-one:TPH-B1" in run("prioritize", "tph", "--reason", "x")[2]
    assert run("prioritize", "TPH-B1")[0] == 1 and not (fleet.home / fp.RECORD).exists()           # no reason
    assert run("prioritize", "TPH-B1", "r-two:SAME", "--reason", "demo first", "--by", "founder")[0] == 0
    out = run("rank", "--json")[1]
    rows = json.loads(out)
    assert [(r["place"], r["task"], r["priority"], r["reason"]) for r in rows[:2]] == [
        (1, "TPH-B1", "user", "demo first"), (2, "SAME", "user", "demo first")]
    assert (rows[2]["task"], rows[2]["rank"], rows[2]["pr_number"], rows[2]["why"]) == ("BIG", 4, 1500, "it can start now")
    why = {r["task"]: r["why"] for r in rows}
    assert why["BIG-d0"] == "waits for BIG" and why["LOW"] == "yields src/BIG.ts to r-two:BIG"
    assert "user (demo first)" in run("rank")[1] and "SECRET-KEY" not in out
    assert run("prioritize", "r-two", "--reason", "all", "--top")[0] == 0
    assert [e.target for e in fp.Reader(fleet.home).entries()] == ["r-two", "r-one:TPH-B1", "r-two:SAME"]
    assert run("unprioritize", "TPH-B1", "r-two")[0] == 0 and run("unprioritize", "NOPE")[0] == 1
    assert run("unprioritize", "--all")[0] == 0 and json.loads(run("rank", "--json")[1])[0]["task"] == "BIG"


def test_the_rank_names_the_slot_line_a_holder_and_an_unreadable_run(fleet) -> None:
    sup = fleet("r-own", [_task("A", owns=[FILE])])
    fleet("r-peer", [_task("B", owns=[FILE])])
    _hold(sup, "A")
    bad = fleet.home / "runs" / "r-bad"
    bad.mkdir()
    (bad / "control.json").write_text(json.dumps({"pid": os.getpid()}))
    (bad / "run.db").write_text("no database")
    rows = pc.fleet_rank_rows(fleet.home / "runs", slot_lines=lambda run, task: ["qwen"] if task == "A" else [])
    assert {r["task"]: r["why"] for r in rows} == {"A": "waits for a slot of qwen", "B": f"r-own:A holds {FILE}",
                                                 "": "the database of this run cannot be read"}
    assert "r-bad" in pc.format_fleet_rank(rows)


# ---- with the lease of a short retry wait (session-kill)

def test_c01_b3b_keeps_its_file_when_its_session_is_killed(fleet) -> None:
    """2026-12-31, 13:37: the session of C01-B3b ended, and W05-B7c took its files in the retry wait of 60 seconds."""
    wave8 = fleet("r-wave8", [_task("W05-B7c", owns=[FILE]), *_chain("W05-B7c", 1)])
    wave9 = fleet("r-wave9", [_task("C01-B3b", ["FIRST"], owns=[FILE]), *_chain("C01-B3b", 17), _task("FIRST")])
    wave8._peer_monitor.ttl_s = 15.0
    wave8._peer_monitor.snapshot()                     # this copy is old in the next passes: it shows no lease
    wave9._task_update("FIRST", status="merged")
    _hold(wave9, "C01-B3b")
    wave9._defer_infra_fault("C01-B3b", None, "implement", "closed window", "exit -9, sighup")
    assert _pass(wave9) == [] and wave9.store.read("/plan/tasks/C01-B3b/status") == "ready"
    assert _pass(wave8) == ["W05-B7c"] and not wave8._take_lease("W05-B7c", wave8.run_dir)
    wave8._peer_monitor.ttl_s = 0.0
    assert _pass(wave8) == [] and _reason(wave8, "W05-B7c") == f"r-wave9:C01-B3b holds {FILE}"
    wave9._task_update("C01-B3b", infra_retry_at=time.time() - 1)       # the retry is due
    assert _pass(wave8) == [] and _pass(wave9) == ["C01-B3b"]
    wave9._task_update("C01-B3b", infra_retry_at=time.time() - 60)      # it did not start in time: the rank decides
    assert _pass(wave8) == [] and _reason(wave8, "W05-B7c").startswith(f"yields {FILE} to r-wave9:C01-B3b")


@pytest.mark.parametrize("who", [None, "user", "needs-input", "run_pause", "founder", "a-new-value", 5])
def test_a_paused_task_holds_no_file_and_no_place_whoever_paused_it(fleet, who) -> None:
    low, high = _low_and_high(fleet)
    _put(fleet, ("r-high", "HIGH"))
    _hold(high, "HIGH")
    assert _pass(low) == [] and _pass(high) == [] and high._score_of("HIGH") > fp._PLACE
    high._task_update("HIGH", status="paused", paused_by=who, hold="needs input: KEY", resume_after="implement",
                      needs_env=["FO_TEST_NO_SUCH_KEY"])
    assert _pass(low) == ["LOW"]
    _pass(high)
    assert high._score_of("HIGH") == 0


# ---- review of 2026-12-31

def test_a_merge_that_runs_now_only_needs_its_merge() -> None:
    assert all(waves.merge_ready({"status": s}, {"rigor": "vibe"}) for s in ("merging", "queued"))
    assert not waves.merge_ready({"status": "ready"}, {"rigor": "vibe"})


def test_a_path_that_a_running_task_waits_for_gives_its_holder_the_rank(fleet) -> None:
    sup = fleet("r-own", [_task("HOLDER", owns=[FILE]), _task("BIG"), *_chain("BIG", 5)])
    _hold(sup, "HOLDER"), _hold(sup, "BIG")
    sup._lease_waits = {"BIG": {FILE: "HOLDER"}}       # BIG does not own the file yet
    _pass(sup)
    assert sup._score_of("HOLDER") == 5


def test_a_chosen_task_pulls_nothing_through_a_merged_or_skipped_task() -> None:
    views = [_view("r", TOP={}, DONE={"status": "merged", "deps": ["TOP"]}, OUT={"status": "skipped", "deps": ["TOP"]},
                   CHOSEN={"deps": ["DONE", "OUT"]})]
    marks = pc.work_order(views, (), (), [fp.Entry("r", "CHOSEN", "d", "f", "x")])[2]
    assert set(marks) == {("r", "CHOSEN")}
    views = [_view("r", NEED={}, CHOSEN={"deps": ["NEED"]}, BIG={}, **{f"D{i}": {"deps": ["CHOSEN"]} for i in range(5)})]
    scores = pc.work_order(views, (), (), [fp.Entry("r", "CHOSEN", "d", "f", "x")])[0]
    assert scores[("r", "NEED")] > scores[("r", "CHOSEN")] > fp._PLACE > scores[("r", "BIG")]
    leases = [pc.PeerLease("r", "HOLDER", ("x",))]     # a holder with a lower rank also goes first
    views = [_view("r", HOLDER={"status": "running"}, CHOSEN={"owns": ["x"]}, D={"deps": ["CHOSEN"]})]
    scores = pc.work_order(views, (), leases, [fp.Entry("r", "CHOSEN", "d", "f", "x")])[0]
    assert scores[("r", "HOLDER")] > scores[("r", "CHOSEN")]


def test_the_title_of_a_run_works_in_both_commands(fleet) -> None:
    sup = fleet("r-20261231", [_task("A"), _task("B")])
    sup.store.commit("test", Changes().set("run", "name", "wave-nine"), {})
    targets = lambda: [e.target for e in fp.Reader(fleet.home).entries()]
    assert cli.main(["fleet", "prioritize", "wave-nine", "wave-nine:A", "--reason", "x"]) == 0
    assert targets() == ["r-20261231", "r-20261231:A"]
    assert cli.main(["fleet", "unprioritize", "wave-nine:A"]) == 0 and targets() == ["r-20261231"]
    assert cli.main(["fleet", "unprioritize", "wave-nine"]) == 0 and targets() == []


def test_a_secret_in_the_reason_is_not_stored_and_not_printed(fleet, capsys) -> None:
    fleet("r-own", [_task("A"), _task("B")])
    secret = "sk-" + "invented" * 3
    record = fleet.home / fp.RECORD
    old = os.umask(0)
    try:
        assert cli.main(["fleet", "prioritize", "A", "--reason", f"fix with {secret}", "--by", secret]) == 0
    finally:
        os.umask(old)
    assert secret not in record.read_text() and record.stat().st_mode & 0o777 == 0o600
    record.write_text(record.read_text().replace("fix with sk-<redacted>", f"by hand {secret}"))
    for argv in (["rank"], ["rank", "--json"], ["prioritize", "B", "--reason", "y"], ["unprioritize", "B", "--json"]):
        assert cli.main(["fleet", *argv]) == 0
    out, err = capsys.readouterr()
    assert "by hand sk-<redacted>" in out and secret not in out + err and secret not in record.read_text()


def test_the_rank_says_that_a_dead_run_does_not_run(fleet) -> None:
    fleet("r-live", [_task("A")])
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        dead = fleet("r-dead", [_task("T"), *_chain("T", 1)], pid=child.pid)
        dead._task_update("T", status="running")
        rows = lambda: {(r["run"], r["task"]): (r["state"], r["why"]) for r in pc.fleet_rank_rows(fleet.home / "runs")}
        assert rows()[("r-dead", "T")] == ("running", "")
        child.kill()
        for _ in range(200):
            if not pc._pid_schedules(dead.run_dir):
                break
            time.sleep(0.02)
        why = "no process of this run works; 2 open tasks wait for its start"
        assert rows()[("r-dead", "T")] == ("not running", why)         # a zombie
        child.wait(5)
        assert rows() == {("r-live", "A"): ("ready", "it can start now"), ("r-dead", ""): ("not running", why)}
        os.utime(dead.run_dir / "run.db", (1e9, 1e9))
        assert set(rows()) == {("r-live", "A")}
    finally:
        child.kill()
        child.wait(5)


def test_the_slots_belong_to_the_jbi_home(fleet, monkeypatch, capsys) -> None:
    sup = fleet("r-own", [_task("A")])
    _hold(sup, "A")
    monkeypatch.delenv("JBI_MODEL_SLOTS_DIR")
    monkeypatch.setenv("JBI_HOME", str(fleet.home))
    pool = model_slots.ModelSlotPool(caps_override={"qwen": 1})
    held = _ask(pool, "OTHER", "r-x")
    assert _ask(pool, "A", "r-own") is None and list((fleet.home / "model-slots").glob("waiting/*/*.json"))
    assert cli.main(["fleet", "rank", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["why"] == "waits for a slot of qwen"
    held.release()


# ---- review of the first branch, round 2

@pytest.mark.parametrize("why", ["turn-held", "higher-waiter"])
def test_a_merge_of_a_run_that_finishes_waits_for_its_turn(world, why) -> None:
    peer, cls, name, _waiter, mine = _landing(world, 0)
    if why == "turn-held":
        assert world.sup._take_turn("T1", world.tree, "develop")
    else:
        assert peer._landing_line.may_go(name, TPH, "TPH-B2", 5)
    peer._stopping, got = "finish", []
    waiter = threading.Thread(target=lambda: got.append(cls._take_turn(peer, "LOW", world.tree, "develop")), daemon=True)
    waiter.start()
    time.sleep(0.5)
    assert waiter.is_alive() and mine() and got == []
    world.sup._drop_turn("T1")
    peer._landing_line.leave(name, TPH, "TPH-B2")
    waiter.join(5)
    assert got == [True] and "LOW" in peer._turns
    cls._drop_turn(peer, "LOW")


def test_a_chosen_run_puts_a_file_holder_before_the_task_that_waits_for_it(fleet) -> None:
    sup = fleet(TPH, [_task("TPH-B", owns=[FILE]), _task("TPH-H", owns=[FILE]), _task("OTHER")])
    _hold(sup, "TPH-H")
    _put(fleet, (TPH, ""))
    rows = pc.fleet_rank_rows(fleet.home / "runs", entries=fp.Reader(fleet.home).entries())
    assert [(r["task"], r["priority"]) for r in rows] == [("TPH-H", "user"), ("TPH-B", "user"), ("OTHER", "user")]


def test_of_two_merges_with_one_file_the_chosen_one_goes_first(fleet) -> None:
    other = fleet("r-oth", [_task("OTH-M", owns=[FILE])])
    tph = fleet(TPH, [_task("TPH-B1", owns=[FILE])])
    for sup, tid in ((other, "OTH-M"), (tph, "TPH-B1")):
        sup._task_update(tid, stage="merge", resume_after="implement")
    assert _pass(other) == ["OTH-M"]                   # equal scores: no task waits
    _put(fleet, (TPH, "TPH-B1"))
    assert _pass(other) == [] and _reason(other, "OTH-M").startswith(f"yields {FILE} to {TPH}:TPH-B1")
    assert _pass(tph) == ["TPH-B1"]


def test_a_changed_record_with_the_old_size_and_time_is_read_again(fleet) -> None:
    _put(fleet, ("r-own", "A"))
    record, reader = fleet.home / fp.RECORD, fp.Reader(fleet.home)
    assert [e.task for e in reader.entries()] == ["A"]
    stat, text = record.stat(), record.read_text()
    time.sleep(0.02)
    record.write_text(text.replace('"task": "A"', '"task": "B"'))
    os.utime(record, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert (record.stat().st_size, record.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
    assert [e.task for e in reader.entries()] == ["B"]


def test_a_busy_record_is_no_fault(fleet) -> None:
    _put(fleet, ("r-own", "A"))
    with fp._locked(fleet.home):
        assert fp.drop_ended(fleet.home, {("r-own", "A")}) == ""
    assert fp.drop_ended(fleet.home, {("r-own", "A")}) == "" and fp.Reader(fleet.home).entries() == []
