"""A task does not hold its files while it waits for the file of another task, and a pause can end a live session.

2027-01-02: a diagnosis named two files that other tasks held. The task kept 31 files for 86 minutes, its record
said `running`, and no field named the wait. The runs here have invented ids and temp folders."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import inspect_cli, models, rigor, supervisor as sup_mod, worktrees as wt
from jbi.engine import Engine
from tests.test_fleet_order import _pass, _reason, _task, fleet  # noqa: F401  (a fixture)

A, B, C = "src/A.ts", "src/B.ts", "src/C.ts"


def _reply(*paths):
    return "\n".join(["ACTION: fix", *(f"OWNS [{p}]: the pin is there" for p in paths), "GUIDANCE: update the pin"])


def _ready(sup, diagnoses, seen=None):
    """Use the real task thread. `diagnoses` gives the reply for each task. Every other stage passes."""
    seen = [] if seen is None else seen

    def agent(doc, stage, tree, findings, **_kw):
        seen.append((doc["id"], stage.name))
        during = diagnoses[doc["id"]]
        return True, during() if callable(during) else during, "m"

    def stage(task, st, level, tree, findings):
        seen.append((task["id"], st.name, tuple(findings), tuple(task["owns"])))
        if st.role == "merge":
            sup._task_update(task["id"], status="merged")
            sup.tracking.release(task["id"], reason="abandon", abandon=True, repository=sup.repo)
        return True, "ok", "m"
    sup._agent_stage, sup._run_stage, sup.hooks = agent, stage, mock.Mock()
    sup._run_registry_tests = lambda *a, **k: (True, [])
    sup._sync_with_origin_base = lambda *a, **k: (True, [])
    sup._capability_preflight = lambda tid: True
    sup._review_blocked = lambda *a, **k: None
    sup._work_was_checked = lambda *a, **k: True
    sup.sibling_lease_poll_interval = 0.02
    sup._run_task = lambda tid: sup_mod.Supervisor._run_task(sup, tid)
    return seen


@pytest.fixture(autouse=True)
def _free_models(monkeypatch):
    monkeypatch.setattr(sup_mod.models, "blocked", lambda *a, **k: None)


def _files(sup, *paths):
    for path in paths:
        (sup.repo / path).parent.mkdir(exist_ok=True)
        (sup.repo / path).write_text("x\n")
    wt.commit_all(sup.repo, "files")


def _tree(sup, tid):
    tree = wt.create_worktree(sup.repo, tid, wt.head(sup.repo, "main"), sup.run_dir / "worktrees")
    wt.pin_git_metadata(tree, sup.repo)
    sup._task_lease(tid, tree)
    sup._task_update(tid, status="running")
    return tree


def _free(sup, tid):
    sup._task_update(tid, status="merged")
    sup.tracking.release(tid, reason="abandon", abandon=True, repository=sup.repo)


def _held(sup, tid):
    return any(r["task_id"] == tid and r["released_at"] is None for r in sup.tracking.fleet()["leases"])


def _due(sup, *tids):
    for tid in tids:
        sup._task_update(tid, attempts=3)
        sup._open_request(tid, 3, [f"test {tid} failed"])


def _until(check, seconds=8.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


def _go(sup, tid):
    """Run one task thread. A thread that waits is stopped after some seconds, and the result is False."""
    thread = threading.Thread(target=sup._run_task, args=(tid,), daemon=True)
    sup._running[tid] = thread
    thread.start()
    thread.join(6)
    ended = not thread.is_alive()
    if not ended:
        sup._stopping = "quit"
        thread.join(10)
    return ended


def _log(sup):
    return "\n".join(e.get("text", "") for e in sup.store.read("/timeline") or [])


# ---- (1) after a diagnosis

def test_a_held_file_after_a_diagnosis_frees_the_lease(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A"), _task("B"), _task("D", owns=["src/D.ts"])])
    _files(sup, A, B, C)
    seen = _ready(sup, {"A": _reply(B, C)})
    _tree(sup, "B")
    _due(sup, "A")
    assert _go(sup, "A"), "the thread waits with its lease"
    task = sup.store.read("/plan/tasks/A")
    assert task["status"] == "ready" and not _held(sup, "A") and task["attempts"] == 3
    assert {A, B, C} <= set(task["owns"]) and task["diagnosis"]["due"] is False
    sup._running.clear()
    sup._admit()
    assert _reason(sup, "A") == f"B holds {B}"
    text = inspect_cli.format_summary(inspect_cli.build_summary({"state": sup.store.snapshot()[1]}))
    assert f"A [not started: B holds {B}]" in text
    _free(sup, "B")
    sup._running.pop("A", None)
    sup._admit()
    sup._running["A"].join(10)
    assert sup.store.read("/plan/tasks/A/status") == "merged" and not _reason(sup, "A"), _log(sup)
    assert [s for s in seen if s[:2] == ("A", "diagnosis")] == [("A", "diagnosis")], "the diagnosis ran again"
    brief = next(s for s in seen if s[:2] == ("A", "implement"))
    assert brief[2][0] == "Diagnosis GUIDANCE: update the pin" and {A, B, C} <= set(brief[3])


def test_a_file_of_a_peer_run_frees_the_lease_too(fleet) -> None:  # noqa: F811
    own, peer = fleet("t-own", [_task("A")]), fleet("t-peer", [_task("B")])
    _files(own, A, B)
    _ready(own, {"A": _reply(B)})
    _tree(peer, "B")
    _due(own, "A")
    assert _go(own, "A") and not _held(own, "A")
    own._running.clear()
    own._admit()
    assert _reason(own, "A") == f"t-peer:B holds {B}"


@pytest.mark.parametrize("action", [None, "pause", "skip"])
def test_a_process_death_after_each_write_loses_no_result_and_no_pause(fleet, action) -> None:  # noqa: F811
    """The process can end after each write that follows the reply of the diagnosis."""
    for n in range(1, 30):
        sup = fleet(f"t-run-{n}", [_task("A"), _task("B")])
        _files(sup, A, B) if n == 1 else None
        replied = []
        _ready(sup, {"A": lambda: (action and sup.control("A", action), replied.append(1), _reply(B))[-1]})
        _tree(sup, "B")
        _due(sup, "A")
        wt.git(sup.repo, "branch", "-D", "jbi/A", check=False)
        tree, real, writes = _tree(sup, "A"), sup.store.commit, []

        def commit(*a, **k):
            out = real(*a, **k)
            if replied:
                writes.append(1)
                if len(writes) == n:
                    raise SystemExit
            return out
        sup.store.commit = commit
        guard = threading.Timer(5, lambda: setattr(sup, "_stopping", "quit"))      # the old code waits here for ever
        guard.start()
        try:
            sup._diagnose("A", sup.store.read("/plan/tasks/A"), tree)
            died = False
        except SystemExit:
            died = True
        guard.cancel()
        sup.store.commit = real
        task = sup.store.read("/plan/tasks/A")
        if action:
            assert task["status"] == {"pause": "paused", "skip": "skipped"}[action], f"write {n}"
            assert action == "skip" or task["paused_by"] == "user", f"write {n}"
        if not task["diagnosis"]["due"]:
            assert B in task["owns"] and "Diagnosis GUIDANCE" in task["findings"][0], f"write {n}"
        if not died:
            assert not task["diagnosis"]["due"] and n > 1
            return
        for tid in "AB":                        # the next round uses the same repository
            wt.git(sup.repo, "worktree", "remove", "--force", str(sup.run_dir / "worktrees" / tid), check=False)
            wt.git(sup.repo, "branch", "-D", f"jbi/{tid}", check=False)
    raise AssertionError("the diagnosis never ended")


@pytest.mark.parametrize("path", [B, C])
@pytest.mark.parametrize("action,status", [("pause", "paused"), ("skip", "skipped")])
def test_a_stop_during_the_diagnosis_stays(fleet, path, action, status) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A"), _task("B")])
    _files(sup, A, B, C)
    _ready(sup, {"A": lambda: sup.control("A", action) or _reply(path)})
    _tree(sup, "B")
    _due(sup, "A")
    assert _go(sup, "A")
    task = sup.store.read("/plan/tasks/A")
    assert task["status"] == status and not _held(sup, "A") and path in task["owns"]
    assert action == "skip" or task["paused_by"] == "user"


# ---- (4) no circle and no endless wait

@pytest.mark.parametrize("names", ["AB", "ABC"])
def test_tasks_that_need_the_files_of_each_other_all_end(fleet, names) -> None:  # noqa: F811
    """All hold their own file when the diagnoses end, and each needs the file of the next one."""
    sup = fleet("t-run", [_task(n) for n in names])
    _files(sup, A, B, C)
    together = threading.Barrier(len(names))

    def reply(path):
        together.wait(10)
        return _reply(path)
    seen = _ready(sup, {n: lambda p=f"src/{names[(i + 1) % len(names)]}.ts": reply(p) for i, n in enumerate(names)})
    _due(sup, *names)
    sup._scheduler = threading.Thread(target=sup._schedule, daemon=True)
    sup._scheduler.start()
    try:
        assert _until(lambda: {sup.store.read(f"/plan/tasks/{t}/status") for t in names} == {"merged"}, 20), _log(sup)
    finally:
        sup._stopping = "quit"
        sup._scheduler.join(5)
    assert sum(s[1] == "diagnosis" for s in seen) == len(names)
    assert not (sup.run_dir / "shared-files.json").exists()


def test_a_task_that_waits_in_its_thread_gets_the_file_of_the_diagnosed_task(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A"), _task("B")])
    _files(sup, A, B)
    _ready(sup, {"A": _reply(B)})
    _tree(sup, "B")
    _due(sup, "A")
    got = {}
    sup._take_lease("A", wt.create_worktree(sup.repo, "A", wt.head(sup.repo, "main"), sup.run_dir / "worktrees"))
    waiter = threading.Thread(target=lambda: got.update(ok=sup._wait_for_sibling_leases("B", [(A, "A")])), daemon=True)
    waiter.start()
    assert _until(lambda: "B" in sup._lease_waits)
    assert _go(sup, "A")
    waiter.join(5)
    assert got == {"ok": True} and not (sup.run_dir / "shared-files.json").exists()


# ---- (2) a wait inside a live thread

def _shown(sup, tid):
    state = {"state": sup.store.snapshot()[1]}
    return (inspect_cli.format_summary(inspect_cli.build_summary(state)),
            inspect_cli.format_task_detail(inspect_cli.build_task_detail(state, tid)))


def test_a_wait_in_a_live_thread_is_in_the_record_and_goes_away(fleet) -> None:  # noqa: F811
    sup, peer = fleet("t-run", [_task("A"), _task("B")]), fleet("t-peer", [_task("C")])
    _files(sup, A, B, C)
    sup.sibling_lease_poll_interval = 0.02
    _tree(sup, "A"), _tree(sup, "B"), _tree(peer, "C")
    waiter = threading.Thread(target=sup._wait_for_sibling_leases, args=("A", [(B, "B"), (C, "t-peer:C")]), daemon=True)
    waiter.start()
    assert _until(lambda: sup.store.read("/plan/tasks/A/lease_wait") == {B: "B", C: "t-peer:C"})
    for text in _shown(sup, "A"):
        assert f"waits for {B} (B holds it), {C} (t-peer:C holds it)" in text
    _free(sup, "B")
    assert _until(lambda: sup.store.read("/plan/tasks/A/lease_wait") == {C: "t-peer:C"})
    sup._task_update("A", status="paused")
    waiter.join(5)
    assert not waiter.is_alive() and not sup.store.read("/plan/tasks/A/lease_wait")


def test_a_wait_for_the_first_lease_is_in_the_record(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A", owns=[B]), _task("B")])
    _files(sup, B)
    sup.sibling_lease_poll_interval = 0.02
    _tree(sup, "B")
    tree, got = wt.create_worktree(sup.repo, "A", wt.head(sup.repo, "main"), sup.run_dir / "worktrees"), {}
    waiter = threading.Thread(target=lambda: got.update(ok=sup._acquire_task_lease_or_wait("A", tree)), daemon=True)
    waiter.start()
    assert _until(lambda: sup.store.read("/plan/tasks/A/lease_wait") == {B: "B"})
    _free(sup, "B")
    waiter.join(5)
    assert got == {"ok": True} and not sup.store.read("/plan/tasks/A/lease_wait")


def test_a_start_removes_the_wait_of_a_dead_process(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    sup.store.commit("t", sup_mod.Changes().set("config", "dry_run", True), {})
    sup._task_update("A", status="paused", lease_wait={B: "B"})
    sup.start_execution()
    sup._stopping = "quit"
    sup._scheduler.join(5)
    assert not sup.store.read("/plan/tasks/A/lease_wait")


# ---- (3) task.pause with stop

class _Live:
    """The real agent stage with a neutral process that writes files and then sleeps."""
    def __init__(self, sup, tmp_path, monkeypatch, files):
        self.sup, self.ready = sup, tmp_path / "ready"
        code = ("import pathlib,sys,time\n"
                f"for p in {list(files)!r}:\n    f = pathlib.Path(p); f.parent.mkdir(exist_ok=True); f.write_text('half\\n')\n"
                f"pathlib.Path({str(self.ready)!r}).write_text('x')\ntime.sleep(60)\n")
        sup.store.commit("t", sup_mod.Changes().set("accounts", "glm", {"enabled": True, "status": "ok"}), {})
        sup._capability_preflight = lambda tid: True
        sup._review_blocked = lambda *a, **k: None
        sup._sync_with_origin_base = lambda *a, **k: (True, [])
        sup._run_registry_tests = lambda *a, **k: (True, [])
        sup._select_with_slot = lambda *a, **k: (models.Choice("glm", "glm-5-4", "S"), mock.Mock())
        sup._run_task = lambda tid: sup_mod.Supervisor._run_task(sup, tid)
        real = subprocess.Popen

        def popen(argv, *a, **kw):
            if "jbi.shim" in argv:
                path = Path(argv[-1])
                path.write_text(json.dumps({**json.loads(path.read_text()), "cmd": [sys.executable, "-c", code]}))
            return real(argv, *a, **kw)
        monkeypatch.setattr(sup_mod.subprocess, "Popen", popen)
        self.engine, self.n = Engine(sup.store, completer=None, runtime=sup), 0

    def start(self, tid="A"):
        self.thread = threading.Thread(target=self.sup._run_task, args=(tid,), daemon=True)
        self.sup._running[tid] = self.thread
        self.thread.start()
        assert _until(self.ready.exists, 20), _log(self.sup)

    def send(self, kind, **payload):
        self.n += 1
        return self.engine.submit({"id": f"c{self.n}", "type": kind, "payload": {"task": "A", **payload}})

    def end(self):
        self.sup._stopping = "quit"
        self.thread.join(20)


@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("extra", [(), ("notes.txt",)])
def test_a_pause_with_stop_ends_the_session_and_keeps_the_work(fleet, tmp_path, monkeypatch, extra, first) -> None:  # noqa: F811,E501
    sup = fleet("t-run", [_task("A")])
    _files(sup, A)
    live = _Live(sup, tmp_path, monkeypatch, [A, *extra])
    live.start()
    try:
        if first:
            live.send("task.pause")             # a pause without the field came before
        live.send("task.pause", stop=True)
        live.thread.join(20)
        assert not live.thread.is_alive() and not sup._live_sessions()
        task = sup.store.read("/plan/tasks/A")
        assert (task["status"], task["paused_by"], task.get("attempts") or 0) == ("paused", "user", 0)
        assert task["paused_from"] == "running"
        assert not _held(sup, "A"), _log(sup)
        assert wt.git(sup.repo, "show", f"{task['commit']}:{A}") == "half"
        names = wt.git(sup.repo, "ls-tree", "-r", "--name-only", task["commit"]).splitlines()
        assert "notes.txt" not in names
        saved = wt.git(sup.repo, "for-each-ref", "--format=%(refname)", "refs/jbi-saved/").splitlines()
        assert not extra or any(wt.git(sup.repo, "show", f"{ref}:notes.txt", check=False) == "half" for ref in saved)
        live.ready.unlink()
        live.send("task.resume")
        live.start()                            # the stop is over: the next session lives
        time.sleep(0.5)
        assert sup._live_sessions() and (sup.run_dir / "worktrees/A" / A).read_text() == "half\n"
    finally:
        live.end()


def test_a_pause_without_stop_leaves_the_session(fleet, tmp_path, monkeypatch) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _files(sup, A)
    live = _Live(sup, tmp_path, monkeypatch, [A])
    live.start()
    try:
        live.send("task.pause")
        live.send("task.pause", stop=False)
        time.sleep(0.6)
        assert live.thread.is_alive() and sup._live_sessions() and _held(sup, "A")
    finally:
        live.end()


def test_the_edits_of_a_stopped_diagnosis_are_no_work(fleet, tmp_path, monkeypatch) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _files(sup, A)
    live = _Live(sup, tmp_path, monkeypatch, [A])
    _due(sup, "A")
    live.start()
    try:
        live.send("task.pause", stop=True)
        live.thread.join(20)
        task = sup.store.read("/plan/tasks/A")
        assert task["status"] == "paused" and task["diagnosis"]["due"] and not _held(sup, "A")
        head = sup.tracking.get_task("A")["head_commit"]
        assert wt.git(sup.repo, "show", f"{head}:{A}") == "x"
    finally:
        live.end()


@pytest.mark.parametrize("status,handover,again", [
    ("merging", "", False), ("merging", "", True), ("queued", "", False), ("queued", "", True),
    ("verifying", "handover", False), ("verifying", "handover", True), ("verifying", "row", False)])
def test_a_merge_or_a_handover_is_not_stopped(fleet, status, handover, again) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _tree(sup, "A")
    sup._task_update("A", status=status)
    if handover == "handover":
        sup._handovers["A"] = SimpleNamespace(task="A")
    if handover == "row":                       # CI has the head, and this process has no handover yet
        sup.tracking.mark_task_state("A", "merging")
        sup.tracking.pending_ci = lambda tid: [{"head_sha": "x"}]
    done = threading.Event()
    sup._running["A"] = threading.Thread(target=done.wait, args=(10,), daemon=True)
    sup._running["A"].start()
    if again:
        sup.control("A", "pause")
    sup.control("A", "pause", stop=True)
    assert not sup._is_task_interrupted_by_pause("A") and _held(sup, "A")
    assert sup.store.read("/plan/tasks/A/paused_from") == status
    done.set()
    sup._running["A"].join(5)
    if status == "merging" or handover == "handover":
        assert not sup._release_paused_lease("A") and _held(sup, "A")


def test_a_late_stop_does_not_end_the_next_session(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _tree(sup, "A")
    sup.control("A", "pause", stop=True)                # no thread lives
    assert not sup._is_task_interrupted_by_pause("A") and not _held(sup, "A")


def test_a_stop_that_came_while_the_last_thread_ended_does_not_end_the_next_session(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _ready(sup, {})
    real, seen, sent = sup._release_paused_lease, [], []

    def release(tid, **kw):                             # the last step of the thread
        sup._release_paused_lease = real                # `control` calls it too
        sup._task_update("A", status="running")
        sup.control("A", "pause", stop=True)
        sent.append("A" in sup._pause_stops)
        return real(tid, **kw)
    sup._capability_preflight = lambda tid: False
    sup._release_paused_lease = release
    assert _go(sup, "A") and sent == [True], "the stop did not arrive"
    sup.control("A", "resume")
    sup._capability_preflight = lambda tid: bool(seen.append(sup._is_task_interrupted_by_pause("A")))
    assert _go(sup, "A") and seen == [False]


def test_a_resume_before_the_stopped_thread_ends_leaves_a_task_that_can_start(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _ready(sup, {})

    def stage(*_args):
        sup.control("A", "pause", stop=True)
        sup.control("A", "resume")
        sup._task_update("A", status="running")         # the next stage of the old thread writes its status
        return False, "interrupted", "m"
    sup._run_stage = stage
    assert _go(sup, "A")
    assert sup.store.read("/plan/tasks/A/status") == "ready" and not _held(sup, "A")
    assert not sup.store.read("/plan/tasks/A/attempts")


def test_a_stop_in_an_open_merge_saves_the_merge_and_frees_the_lease(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _files(sup, A)
    tree = _tree(sup, "A")
    (tree / A).write_text("ours\n")
    sup.tracking.record_commit("A", wt.commit_all(tree, "ours"))
    (sup.repo / A).write_text("theirs\n")
    wt.commit_all(sup.repo, "theirs")
    wt.git(tree, "merge", "main", check=False)
    assert wt.merge_in_progress(tree)
    (tree / A).write_text("both\n")
    sup._pause_stops.add("A")
    sup._task_update("A", status="paused")
    sup._end_pause_stop("A")
    assert sup._release_paused_lease("A") and not _held(sup, "A")
    refs = wt.git(sup.repo, "for-each-ref", "--format=%(refname)", "refs/jbi-saved/").splitlines()
    assert any(wt.git(sup.repo, "show", f"{ref}:{A}", check=False) == "both" for ref in refs)
    assert wt.git(sup.repo, "show", f"{sup.tracking.get_task('A')['head_commit']}:{A}") == "ours"
    wt.git(tree, "checkout", "-q", sup.tracking.get_task("A")["head_commit"])
    wt.git(tree, "merge", "main", check=False)
    assert wt.restore_interrupted_merge(tree) == [A] and (tree / A).read_text() == "both\n"


def _approved(sup, outcome):
    """A is ready for its merge. The real `_run_stage` runs a merge that fails in CI or passes."""
    _files(sup, A)
    seen = _ready(sup, {})
    passed = rigor.pipeline("vibe")[-2].name
    sup._task_update("A", resume_after=passed)
    merges, stub = [], sup._run_stage

    def merge(tid, _level, _tree_):
        merges.append(tid)
        sup._task_update(tid, status="merging")
        during = merge.during.pop(0) if merge.during else None
        if during:
            during()
        if outcome == "fails" and len(merges) == 1:
            sup._merge_notes[tid] = ["CI red"]
            return False
        sup._task_update(tid, status="merged")
        sup.tracking.release(tid, reason="abandon", abandon=True, repository=sup.repo)
        return True
    merge.during = []
    sup._merge = merge
    sup._run_stage = lambda task, st, *a: (sup_mod.Supervisor._run_stage(sup, task, st, *a) if st.role == "merge"
                                          else stub(task, st, *a))
    return seen, merges, merge, passed


def _stop_and_resume(sup, stop=True):
    """The commands come from the thread of the server, never from the thread of the task."""
    with ThreadPoolExecutor(1) as server:               # `result` raises the error of a command here
        server.submit(sup.control, "A", "pause", **({"stop": True} if stop else {})).result(10)
        server.submit(sup.control, "A", "resume").result(10)


@pytest.mark.parametrize("stop", [True, False])
@pytest.mark.parametrize("outcome", ["fails", "passes"])
@pytest.mark.parametrize("where", ["_sync_with_origin_base", "_work_was_checked"])
def test_a_stop_and_a_resume_before_the_merge_leave_no_dead_task(fleet, where, outcome, stop) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    seen, merges, _merge, _passed = _approved(sup, outcome)
    real, sent = getattr(sup, where), []

    def late(*a, **k):
        if not sent:
            sent.append(1)
            _stop_and_resume(sup, stop)
        return real(*a, **k)
    setattr(sup, where, late)
    for _ in range(4):                                  # as the scheduler does
        if sup_mod.waves.ready_tasks(sup.store.read("/plan")) == ["A"]:
            assert _go(sup, "A")
    task = sup.store.read("/plan/tasks/A")
    assert sent and task["status"] == "merged" and not _held(sup, "A"), _log(sup)
    assert task["stages"]["merge"]["status"] == "passed" and sup.hooks.all_merged.called
    assert len(merges) == (2 if outcome == "fails" else 1)
    assert outcome == "fails" or not any(s[1] == "implement" for s in seen), "approved work went to an implementer"


def test_a_stop_and_a_resume_during_the_resolver_of_the_sync_keep_the_approval(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    seen, merges, _merge, passed = _approved(sup, "passes")
    sent = []

    def sync(*_a, **_k):
        if sent:
            return True, []
        sent.append(1)
        _stop_and_resume(sup)
        return False, ["conflict resolver interrupted; its finished files are saved"]
    sup._sync_with_origin_base = sync
    assert _go(sup, "A")
    task = sup.store.read("/plan/tasks/A")
    assert (task["status"], task["resume_after"], merges) == ("ready", passed, []) and not task.get("findings")
    assert _go(sup, "A") and merges == ["A"] and not any(s[1] == "implement" for s in seen)


@pytest.mark.parametrize("outcome", ["fails", "passes"])
def test_a_second_stop_during_a_merge_does_not_touch_it(fleet, outcome) -> None:  # noqa: F811
    """A resume in a merge sets `ready`, so the status no longer tells that a merge runs."""
    sup = fleet("t-run", [_task("A")])
    _seen, _merges, merge, _passed = _approved(sup, outcome)
    marks = []

    def twice():
        for _ in range(2):
            _stop_and_resume(sup)
            marks.append(sup._is_task_interrupted_by_pause("A"))
    merge.during = [twice]
    for _ in range(3):
        if sup_mod.waves.ready_tasks(sup.store.read("/plan")) == ["A"]:
            assert _go(sup, "A")
    assert marks == [False, False] and sup.store.read("/plan/tasks/A/status") == "merged" and sup.hooks.all_merged.called


@pytest.mark.parametrize("stage", ["implement", "acceptance"])
def test_a_stop_and_a_resume_before_another_stage_end_in_a_new_start(fleet, stage) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A")])
    _files(sup, A)
    _ready(sup, {})
    sup._run_stage, sent = lambda *a: sup_mod.Supervisor._run_stage(sup, *a), []
    sup._agent_stage = lambda *a, **k: sup_mod.Supervisor._agent_stage(sup, *a, **k)
    sup._ci_refused_head = lambda *a: None
    commands = []
    sup._run_acceptance_command = lambda *a: commands.append(1) or (True, "ok")
    sup.store.commit("t", sup_mod.Changes().set("config", "rigor", "fast"), {})
    if stage == "acceptance":
        sup._task_update("A", resume_after="implement")
    sup._finish_reverts = lambda *a: sent.append(1) or len(sent) == 2 and _stop_and_resume(sup)     # after the sync check
    assert _go(sup, "A")
    task = sup.store.read("/plan/tasks/A")
    assert len(sent) >= 2 and task["status"] == "ready" and not _held(sup, "A"), _log(sup)
    assert not task.get("attempts") and not sup._is_task_interrupted_by_pause("A")
    assert not commands, "the stage started after the stop"


def test_a_blocked_candidate_reads_the_fleet_record_no_more_than_before(fleet) -> None:  # noqa: F811
    sup = fleet("t-run", [_task("A"), *(_task(f"W{n}", owns=[A]) for n in range(6))])
    _files(sup, A)
    _tree(sup, "A")
    done = threading.Event()
    sup._running["A"] = threading.Thread(target=done.wait, args=(10,), daemon=True)
    sup._running["A"].start()
    real, reads = sup.tracking.fleet, []
    sup.tracking.fleet = lambda: reads.append(1) or real()
    sup._admit()
    done.set()
    assert {_reason(sup, f"W{n}") for n in range(6)} == {f"A holds {A}"}
    assert len(reads) < 6, "each blocked candidate reads the whole fleet record"


def test_a_stopped_task_with_no_thread_never_says_that_it_merges(fleet) -> None:  # noqa: F811
    for n, (status, handover, want) in enumerate((("merging", False, "ready"), ("queued", False, "ready"),
                                                  ("merging", True, "merging"), ("paused", False, "paused"))):
        sup = fleet(f"t-run-{n}", [_task("A")])
        sup._task_update("A", status=status)
        if handover:
            sup._handovers["A"] = SimpleNamespace(task="A")
        sup._pause_stops.add("A")
        sup._end_pause_stop("A")
        assert sup.store.read("/plan/tasks/A/status") == want and "A" not in sup._pause_stops


def test_a_stop_works_again_after_a_failed_merge(fleet) -> None:  # noqa: F811
    """The thread goes on with an implementer, or it ends. The mark of the merge ends with the merge."""
    sup = fleet("t-run", [_task("A")])
    _seen, merges, _merge, _passed = _approved(sup, "fails")
    stage, marks = sup._run_stage, []

    def after(task, st, *a):
        if st.role == "implement":
            sup._task_update("A", status="running")     # as the real stage does
            sup.control("A", "pause", stop=True)
            marks.append(sup._is_task_interrupted_by_pause("A"))
            return False, "interrupted", "m"
        return stage(task, st, *a)
    sup._run_stage = after
    assert _go(sup, "A") and merges == ["A"]
    if not marks:                                       # the implementer starts in a new thread
        assert _go(sup, "A")
    assert marks == [True] and sup.store.read("/plan/tasks/A/status") == "paused" and not _held(sup, "A")
    sup.control("A", "resume")
    sup._task_update("A", resume_after="implement")
    sup._merge = lambda *a: (_ for _ in ()).throw(RuntimeError("the merge step broke"))
    assert _go(sup, "A") and not sup._in_merge
