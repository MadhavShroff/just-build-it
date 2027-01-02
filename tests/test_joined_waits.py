"""A wait for a file, a question for a person, a pause with stop and a hold on service starts, two or more at one time."""
from __future__ import annotations

import threading
import time
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, model_slots, models, service_hold, supervisor as sup_mod, waves, worktrees as wt
from jbi.engine import Engine
from jbi.protocol import ProtocolError
from tests.test_fleet_order import _reason, _task, fleet  # noqa: F401  (a fixture)
from tests.test_supervisor_services import _build_supervisor, _live_leases
from tests.test_wait_after_diagnosis import (  # noqa: F401  (a fixture)
    A, B, _due, _files, _free, _free_models, _go, _held, _log, _ready, _reply, _tree, _until)

KEY, OTHER = "ACME_API_KEY", "ACME_REFRESH_TOKEN"


def _doc(sup, tid="A"):
    return sup.store.read(f"/plan/tasks/{tid}")


def _open(sup, tid="A"):
    return {r: q for r, q in (sup.store.read("/requests") or {}).items() if q["status"] == "open" and q.get("task") == tid}


def _send(sup, kind, **payload):
    sup.sent = getattr(sup, "sent", 0) + 1
    return Engine(sup.store, None, sup).submit({"id": f"cli-{sup.sent}", "type": kind, "payload": payload})


def _answer(sup, tid="A"):
    (rid,) = [r for r, q in _open(sup, tid).items() if q["kind"] == "needs-input"]
    _send(sup, "request.answer", request=rid, answer="done", confirmed_by="main", card="card-1")


def _restart(sup):
    """The record after a stop and a new start. No thread and no mark of the old process is left."""
    sup._running.clear()
    for name in ("_pause_stops", "_in_merge", "_gate_paused", "_gate_deferred"):
        getattr(sup, name).clear()
    cli.prepare_resume(sup.store, offline=True)
    start, sup._schedule = threading.Thread.start, lambda: None
    with mock.patch.object(threading.Thread, "start", lambda th: None if th.name.startswith("jbi-") else start(th)):
        sup.start_execution()


def _stays_parked(sup, *names):
    task = _doc(sup)
    assert (task["status"], task["paused_by"]) == ("paused", "needs-input"), _log(sup)
    assert [n for n, _ in sup._open_input(task)] == list(names)
    assert [q["kind"] for q in _open(sup).values()] == ["needs-input"] and not _held(sup, "A")
    for command in ("task.retry", "task.resume"):
        with pytest.raises(ProtocolError):
            _send(sup, command, task="A")


# ---- a diagnosis that waits for a file and for a person

@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("how", ["park", "amend", "line"])
def test_a_diagnosed_task_waits_for_the_person_first_and_then_for_the_file(fleet, how, restart) -> None:  # noqa: F811
    """The input comes in a park or an amendment during the diagnosis, or in the reply of the diagnosis itself."""
    sup, peer = fleet("t-run", [_task("A", spec_details=[f"It reads {KEY}."])]), fleet("t-peer", [_task("B")])
    _files(sup, A, B)

    def during():
        if how == "park":
            sup._park_for_input("A", asked=[KEY])
        elif how == "amend":
            _send(sup, "task.amend", task="A", reason="r", needs_env=[KEY])
        return _reply(B) + (f"\nNEEDS_HUMAN [{KEY}]: create a key" if how == "line" else "")
    seen = _ready(sup, {"A": during})
    real = sup._agent_stage
    sup._agent_stage = lambda *a, **k: (how != "line", *real(*a, **k)[1:])      # the line counts in a FAIL receipt
    _tree(peer, "B")
    _due(sup, "A")
    assert _go(sup, "A"), "the thread waits with its lease"
    _stays_parked(sup, KEY)
    assert _doc(sup)["attempts"] == 3 and not _doc(sup)["diagnosis"]["due"]
    if how != "line":                           # a reply with the line is a question, and its OWNS lines stay text
        assert B in _doc(sup)["owns"] and _doc(sup)["findings"][0] == "Diagnosis GUIDANCE: update the pin"
    if restart:
        _restart(sup)
        _stays_parked(sup, KEY)
    sup._running.clear()
    sup._admit()
    assert "A" not in sup._running
    _answer(sup)
    assert _doc(sup)["status"] == "ready" and not _doc(sup).get("needs_input")
    if how != "line":
        sup._admit()
        assert _reason(sup, "A") == f"t-peer:B holds {B}" and not _held(sup, "A")
        if restart:
            _restart(sup)
            assert _doc(sup)["status"] == "ready" and B in _doc(sup)["owns"]
    _free(peer, "B")
    sup._running.clear()
    sup._admit()
    sup._running["A"].join(10)
    assert _doc(sup)["status"] == "merged" and [s[1] for s in seen if s[0] == "A"].count("diagnosis") == 1, _log(sup)


def test_a_process_death_after_each_write_keeps_the_open_input(fleet) -> None:  # noqa: F811
    """An amendment names the input during the diagnosis. The task is `running`, so nothing parked it yet."""
    for n in range(1, 30):
        sup = fleet(f"t-run-{n}", [_task("A"), _task("B")])
        _files(sup, A, B) if n == 1 else None
        replied = []
        _ready(sup, {"A": lambda: (_send(sup, "task.amend", task="A", reason="r", needs_env=[KEY]), replied.append(1), _reply(B))[-1]})
        _tree(sup, "B")
        _due(sup, "A")
        tree, real, writes = _tree(sup, "A"), sup.store.commit, []

        def commit(*a, **k):
            out = real(*a, **k)
            if replied:
                writes.append(1)
                if len(writes) == n:
                    raise SystemExit
            return out
        sup.store.commit = commit
        try:
            sup._diagnose("A", _doc(sup), tree)
            died = False
        except SystemExit:
            died = True
        sup.store.commit = real
        _restart(sup)
        sup.started = []
        sup._run_task = sup.started.append
        sup._admit()
        task = _doc(sup)
        assert (task["status"], task["paused_by"]) == ("paused", "needs-input") and "A" not in sup.started, f"write {n}"
        assert [q["kind"] for q in _open(sup).values()] == ["needs-input"], f"write {n}"
        assert task["diagnosis"]["due"] or B in task["owns"], f"write {n}"
        if not died:
            assert n > 1
            return
        for tid in "AB":
            wt.git(sup.repo, "worktree", "remove", "--force", str(sup.run_dir / "worktrees" / tid), check=False)
            wt.git(sup.repo, "branch", "-D", f"jbi/{tid}", check=False)
    raise AssertionError("the diagnosis never ended")


def test_a_question_of_a_diagnosis_frees_the_files_and_survives_a_restart(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A"), _task("B")])
    _files(sup, A, B)
    _ready(sup, {"A": "ACTION: ask\nQUESTION [scope]: keep it?\nCHOICE [yes]: keep\nCHOICE [no]: drop"})
    _tree(sup, "B")
    _due(sup, "A")
    assert _go(sup, "A") and not _held(sup, "A")
    (rid,) = _open(sup)
    _restart(sup)
    assert _doc(sup)["status"] == "request" and list(_open(sup)) == [rid]
    _send(sup, "request.answer", request=rid, answer="The owner chose yes: keep")
    assert _doc(sup)["status"] == "ready" and "keep" in _doc(sup)["findings"][0]


def test_an_input_ends_a_wait_in_a_live_thread_and_its_note(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A"), _task("B")])
    _files(sup, A, B)
    sup.sibling_lease_poll_interval = 0.02
    _tree(sup, "A"), _tree(sup, "B")
    got = {}
    waiter = threading.Thread(target=lambda: got.update(ok=sup._wait_for_sibling_leases("A", [(B, "B")])), daemon=True)
    sup._running["A"] = waiter
    waiter.start()
    assert _until(lambda: _doc(sup).get("lease_wait") == {B: "B"})
    _send(sup, "task.amend", task="A", reason="r", needs_env=[KEY])
    waiter.join(5)
    assert got == {"ok": False} and not _doc(sup).get("lease_wait")
    _stays_parked(sup, KEY)


# ---- a pause with stop and a person

@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("resume_first", [False, True])
def test_a_stop_of_a_task_that_got_an_input_keeps_both(fleet, resume_first, restart) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _files(sup, A)
    _ready(sup, {})

    def stage(*_args):
        sup._park_for_input("A", asked=[KEY])
        _send(sup, "task.pause", task="A", stop=True, sender="agent6", reason="later")
        assert sup._is_task_interrupted_by_pause("A")
        if resume_first:
            with pytest.raises(ProtocolError):
                _send(sup, "task.resume", task="A")
        return False, "interrupted by pause", "m"
    sup._run_stage = stage
    assert _go(sup, "A") and not _held(sup, "A") and "A" not in sup._pause_stops
    if restart:
        _restart(sup)
    task = _doc(sup)
    assert (task["status"], task["paused_by"], task["pause_record"]["sender"]) == ("paused", "user", "agent6")
    assert [n for n, _ in sup._open_input(task)] == [KEY] and not task.get("attempts")
    _answer(sup)
    assert _doc(sup)["status"] == "paused" and not _open(sup), "the ordered pause ended with the answer"
    _send(sup, "task.resume", task="A")
    assert _doc(sup)["status"] == "ready"


def test_a_stop_with_a_sender_writes_one_pause_record_and_the_status_before_it(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _ready(sup, {})

    def stage(*_args):
        sup._task_update("A", status="running")
        _send(sup, "task.pause", task="A", sender="agent6", reason="first")
        _send(sup, "task.pause", task="A", stop=True, sender="agent7", reason="second")
        return False, "interrupted by pause", "m"
    sup._run_stage = stage
    assert _go(sup, "A")
    task = _doc(sup)
    assert (task["status"], task["paused_from"], task["pause_record"]["sender"], task["pause_record"]["reason"]) == (
        "paused", "running", "agent7", "second")


@pytest.mark.parametrize("resume", [False, True])
def test_a_stop_during_the_wait_for_a_model_starts_no_session(fleet, resume) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _files(sup, A)
    _ready(sup, {})
    sup._slot_poll_interval = 0.02
    choice = models.Choice("glm", "glm-5-4", "S")
    sup._run_stage = lambda *a: sup_mod.Supervisor._run_stage(sup, *a)
    sup._agent_stage = lambda *a, **k: sup_mod.Supervisor._agent_stage(sup, *a, **k)
    waits = threading.Event()
    sup.model_slots = mock.Mock(spec=model_slots.ModelSlots if hasattr(model_slots, "ModelSlots") else None)
    sup.model_slots.try_acquire_priority.side_effect = lambda *a, **k: waits.set()
    sup.model_slots.try_acquire.return_value = None
    sent = []

    def server():
        assert waits.wait(10)
        with sup._lock:
            sup.control("A", "pause", stop=True)
            if resume:
                sup.control("A", "resume")
        sent.append(1)
    thread = threading.Thread(target=server, daemon=True)
    thread.start()
    real, shims = sup_mod.subprocess.Popen, []

    def popen(argv, *a, **k):
        if "jbi.shim" in argv:
            shims.append(argv)
        return real(argv, *a, **k)
    with mock.patch.object(models, "ordered_candidates", lambda *a, **k: [choice]), \
         mock.patch.object(sup_mod.subprocess, "Popen", popen):
        assert _go(sup, "A"), _log(sup)
    thread.join(5)
    task = _doc(sup)
    assert sent and task["status"] == ("ready" if resume else "paused") and not task.get("attempts"), _log(sup)
    assert not shims and not _held(sup, "A")


# ---- a hold on service starts and a task that waits for a person or a pause

@pytest.fixture
def held(tmp_path, monkeypatch):
    """One task with a service, and a hold that the test sets and ends."""
    monkeypatch.setenv("JBI_HOME", str(tmp_path / "home"))
    sup, store, repo, base = _build_supervisor(tmp_path, rigor_level="vibe")
    store.commit("x", [{"op": "replace", "path": "/run/phase", "value": "execute"}], {})
    sup._sync_with_origin_base = lambda *a, **k: (True, [])
    sup._review_blocked = lambda *a, **k: None
    sup.services.gate.run = mock.Mock(side_effect=AssertionError("GATE gets no start"))
    sup.services.gate.free = lambda: (8.0, 4.0)
    sup.hold = lambda: service_hold.place(tmp_path / "home", reason="speed test", by="probe", until=time.time() + 1200)
    sup.free = lambda: service_hold.clear(tmp_path / "home")
    yield sup
    sup._stopping = "quit"
    store.close()
    sup.tracking.close()


@pytest.mark.parametrize("restart", [False, True])
def test_a_parked_task_stays_parked_during_a_hold_and_after_it(held, restart) -> None:
    sup = held
    sup._task_update("T1", needs_env=[KEY])
    sup.hold()
    with mock.patch.object(sup, "_run_task") as start:
        sup._admit()
        task = _doc(sup, "T1")
        assert (task["status"], task["paused_by"]) == ("paused", "needs-input") and len(_open(sup, "T1")) == 1
        if restart:
            _restart(sup)
        sup.free()
        sup._admit()
        assert not start.called and _doc(sup, "T1")["status"] == "paused"
        hold = sup.hold()
        _answer(sup, "T1")
        seq = None
        for _ in range(3):
            sup._admit()
            assert seq in (None, sup.store.seq), "each pass writes"
            seq = sup.store.seq
        assert not start.called and _doc(sup, "T1")["status"] == "ready" and _reason(sup, "T1") == hold.text
        if restart:
            _restart(sup)
            sup._admit()
            assert not start.called and _reason(sup, "T1") == hold.text
        sup.free()
        sup._admit()
        assert start.called and not _doc(sup, "T1").get("attempts")


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("what", ["pause", "stop", "skip", "input"])
@pytest.mark.parametrize("stage", ["implement", "acceptance"])
def test_a_command_that_comes_while_a_hold_releases_the_task_stays(held, stage, what, restart) -> None:
    """The release stops services first, and that can take seconds. The command comes in this time."""
    sup = held
    sup.store.commit("x", sup_mod.Changes().set("config", "rigor", "fast"), {})
    if stage == "acceptance":
        sup._task_update("T1", resume_after="implement")
    sup._agent_stage = mock.Mock(side_effect=AssertionError("no agent runs"))
    sup.hold()
    real, sent = sup._defer_for_gate_capacity, []

    def defer(tid, *a):
        end = sup._end_task_services

        def slow(t):
            sup._end_task_services = end
            end(t)
            if what == "input":
                _send(sup, "task.amend", task=tid, reason="r", needs_env=[KEY])
                sup._park_for_input(tid)
            elif what == "skip":
                _send(sup, "task.skip", task=tid)
            else:
                _send(sup, "task.pause", task=tid, **({"stop": True} if what == "stop" else {}))
            sent.append(1)
        sup._end_task_services = slow
        return real(tid, *a)
    sup._defer_for_gate_capacity = defer
    assert _go(sup, "T1") and sent, _log(sup)
    if restart:
        _restart(sup)
    task = _doc(sup, "T1")
    want = {"skip": ("skipped", None), "input": ("paused", "needs-input")}.get(what, ("paused", "user"))
    assert (task["status"], task.get("paused_by")) == want, _log(sup)
    assert _live_leases(sup) == [] and not task.get("attempts") and not task.get("infra_faults")
    assert task["resume_after"] == ("implement" if stage == "acceptance" else None)
    assert sup._gate_deferred == {} and not sup._pause_stops


@pytest.mark.parametrize("first", ["hold", "input"])
def test_the_acceptance_after_a_resolver_with_a_hold_and_an_input(held, first) -> None:
    """The input stops the acceptance. With a hold first, the work stays, and the task owes its acceptance."""
    sup = held
    tree = wt.create_worktree(sup.repo, "T1", wt.head(sup.repo, "develop"), sup.run_dir / "worktrees")
    sup._task_lease("T1", tree)
    sup._task_update("T1", status="running")
    sup.hold()
    if first == "input":
        sup._task_update("T1", needs_env=[KEY])
    ok, detail = sup._accept_unless_parked(_doc(sup, "T1"), tree)
    assert not ok
    if first == "hold":
        sup._park_for_input("T1", asked=[KEY])
        assert "speed test" in detail and sup._acceptance_waits("T1") and _doc(sup, "T1")["acceptance_owed"] is True
    else:
        assert not sup._acceptance_waits("T1") and not _doc(sup, "T1").get("acceptance_owed")
        assert "T1" in sup._gate_paused and sup._leave_refused("T1", "implement")
    assert _doc(sup, "T1")["status"] == "paused" and sup._gate_deferred == {}
    _answer(sup, "T1")
    assert _doc(sup, "T1")["status"] == "ready" and not _doc(sup, "T1").get("findings")


@pytest.mark.parametrize("kind", ["merge_conflict", "out_of_scope_shared_registry"])
@pytest.mark.parametrize("what", ["hold", "input", "both"])
def test_a_resolver_runs_its_acceptance_only_with_no_open_input(held, what, kind) -> None:
    """The real resolver. During its session a hold begins, an amendment names an input, or both come."""
    sup, path = held, "src/t1.ts"
    _files(sup, path)
    tree = wt.create_worktree(sup.repo, "T1", wt.head(sup.repo, "develop"), sup.run_dir / "worktrees")
    sup._task_lease("T1", tree)
    sup._task_update("T1", status="running")
    (tree / path).write_text("ours\n")
    sup.tracking.record_commit("T1", wt.commit_all(tree, "ours"))
    (sup.repo / path).write_text("theirs\n")
    theirs = wt.commit_all(sup.repo, "theirs")
    if kind == "merge_conflict":
        wt.start_merge_no_commit(tree, theirs)

    def agent(*_a, **_k):
        (tree / path).write_text("both\n")
        if kind != "merge_conflict":            # the real stage commits the edits of a scope gap
            sup.tracking.record_commit("T1", wt.commit_all(tree, "both"))
        if what != "input":
            sup.hold()
        if what != "hold":
            _send(sup, "task.amend", task="T1", reason="r", needs_env=[KEY])
        return True, "", "m"
    sup._agent_stage, commands = agent, []
    real = sup._run_acceptance_command
    sup._run_acceptance_command = lambda *a: commands.append(1) or real(*a)
    ok, findings = sup._run_conflict_resolver_subagent("T1", tree, [path], theirs, kind)
    task = _doc(sup, "T1")
    assert wt.git(tree, "show", f"{sup.tracking.get_task('T1')['head_commit']}:{path}") == "both" and sup._gate_deferred == {}, _log(sup)
    if what == "hold":
        assert (ok, findings, commands, task["acceptance_owed"]) == (True, [], [1], True)
    else:
        assert not ok and not commands, "the acceptance started for a task that waits for a person"
        assert (task["status"], task["paused_by"]) == ("paused", "needs-input") and not task.get("acceptance_owed")


@pytest.mark.parametrize("restart", [False, True])
def test_a_diagnosed_task_waits_for_the_file_and_then_for_the_hold(held, restart) -> None:
    sup = held
    sup.store.commit("x", sup_mod.Changes().set("plan", "tasks", "T2", {**_task("T2"), "status": "running", "wave": 1}), {})
    _files(sup, "src/t1.ts", "src/T2.ts")
    _ready(sup, {"T1": _reply("src/T2.ts")})
    sup._start_task_services = lambda *a, **k: None
    sup._task_lease("T2", wt.create_worktree(sup.repo, "T2", wt.head(sup.repo, "develop"), sup.run_dir / "worktrees"))
    _due(sup, "T1")
    assert _go(sup, "T1") and not _held(sup, "T1"), _log(sup)
    hold = sup.hold()
    if restart:
        _restart(sup)
    sup._running.clear()
    with mock.patch.object(sup, "_run_task") as start:
        sup._admit()
        assert _reason(sup, "T1") == "T2 holds src/T2.ts"
        _free(sup, "T2")
        sup._admit()
        assert not start.called and _reason(sup, "T1") == hold.text
        assert "T1" in waves.ready_tasks(sup.store.read("/plan"))
        sup.free()
        sup._admit()
        assert start.called
