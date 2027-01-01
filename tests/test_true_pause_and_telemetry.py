"""Tests for true non-destructive pause (SIGSTOP/SIGCONT), --force/--hard stand-down,
and partial token-usage telemetry on killed/interrupted/failed dispatches.
"""
from __future__ import annotations

import json
import signal
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, engine as engine_mod, protocol
from jbi.store import Changes, Store
from jbi.supervisor import Session, Supervisor
from jbi.tracking import Tracking


def _make_store_and_supervisor(tmp_path: Path) -> tuple[Store, Supervisor, Tracking]:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    state = protocol.initial_state(
        "r-test", str(repo),
        name="test-run", mode="feature", target=str(repo),
        max_sessions=2, lanes=1, tmux=None,
    )
    store = Store(run_dir / "run.db", state)
    store.commit("run.phase", Changes().replace("run", "phase", "execute"), {})
    store.commit(
        "plan.updated",
        Changes().set("plan", "tasks", "t-1", {
            "id": "t-1",
            "title": "Test task",
            "status": "running",
            "deps": [],
            "owns": ["src/"],
        }),
        {},
    )
    sup = Supervisor(store, repo, run_dir)
    return store, sup, sup.tracking


def test_pause_all_soft_sends_sigstop_and_resume_sends_sigcont(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, sup, _tr = _make_store_and_supervisor(tmp_path)
    try:
        sid = "s-t-1-implement-1"
        status_file = tmp_path / "run" / "sessions" / f"{sid}.status.json"
        status_file.parent.mkdir(parents=True, exist_ok=True)
        sess = Session(sid, "t-1", "implement", status_file, None, None)
        sess.status = {"pid": 42424, "shim_pid": 42423}
        sup.sessions[sid] = sess
        sup.identities[sid] = {42424: "start-42424", 42423: "start-42423"}

        signals_sent: list[tuple[int, str, int, bool]] = []
        monkeypatch.setattr(
            sup, "_verified_signal",
            lambda pid, start, sig, group: signals_sent.append((pid, start, sig, group)),
        )
        monkeypatch.setattr(sup, "_record", lambda s: None)

        paused = sup.pause_all()
        assert paused == ["t-1"]
        assert sup._operator_paused is True
        # SIGSTOP sent to child group and shim; NO SIGINT or SIGTERM
        assert (42424, "start-42424", signal.SIGSTOP, True) in signals_sent
        assert (42423, "start-42423", signal.SIGSTOP, False) in signals_sent
        assert all(sig == signal.SIGSTOP for _, _, sig, _ in signals_sent)

        op_pause = store.read("/run/operator_pause")
        assert isinstance(op_pause, dict)
        assert op_pause["paused"] is True
        assert op_pause["mode"] == "soft"
        assert 42424 in op_pause["suspended_pgids"]
        assert 42423 in op_pause["suspended_pids"]
        # Task stays running (not torn down / paused)
        assert store.read("/plan/tasks/t-1/status") == "running"

        signals_sent.clear()
        sup.resume_all()
        assert sup._operator_paused is False
        assert store.read("/run/operator_pause") is None
        assert (42424, "start-42424", signal.SIGCONT, True) in signals_sent
        assert (42423, "start-42423", signal.SIGCONT, False) in signals_sent
    finally:
        sup.tracking.close()
        store.close()


def test_pause_all_force_performs_hard_standdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, sup, _tr = _make_store_and_supervisor(tmp_path)
    try:
        sid = "s-t-1-implement-1"
        status_file = tmp_path / "run" / "sessions" / f"{sid}.status.json"
        status_file.parent.mkdir(parents=True, exist_ok=True)
        sess = Session(sid, "t-1", "implement", status_file, None, None)
        sess.status = {"pid": 52525, "shim_pid": 52524}
        sup.sessions[sid] = sess
        sup.identities[sid] = {52525: "start-52525", 52524: "start-52524"}

        signals_sent: list[tuple[int, bool]] = []
        monkeypatch.setattr(
            sup, "_signal_sessions",
            lambda sig, groups_too: signals_sent.append((sig, groups_too)),
        )
        monkeypatch.setattr(sup, "_wait_sessions", lambda timeout: None)
        monkeypatch.setattr(sup, "_live_sessions", lambda: [])

        paused = sup.pause_all(force=True)
        assert paused == ["t-1"]
        assert sup._operator_paused is True
        assert (signal.SIGINT, False) in signals_sent

        op_pause = store.read("/run/operator_pause")
        assert isinstance(op_pause, dict)
        assert op_pause["paused"] is True
        assert op_pause["mode"] == "hard"
        assert store.read("/plan/tasks/t-1/status") == "paused"
        assert store.read("/plan/tasks/t-1/paused_by") == "run_pause"
    finally:
        sup.tracking.close()
        store.close()


def test_cli_and_engine_pass_force_flag(tmp_path: Path) -> None:
    ns_default = cli.parse_args(["pause", "all"])
    assert ns_default.force is False
    ns_force = cli.parse_args(["pause", "all", "--force"])
    assert ns_force.force is True
    ns_hard = cli.parse_args(["pause", "all", "--hard"])
    assert ns_hard.force is True

    store = Store(tmp_path / "run.db", protocol.initial_state(
        "r-eng", str(tmp_path),
        name="eng", mode="feature", target=str(tmp_path),
        max_sessions=2, lanes=1, tmux=None,
    ))
    store.commit("run.phase", Changes().replace("run", "phase", "execute"), {})
    rt = MagicMock()
    rt.pause_all.return_value = ["t-1"]
    eng = engine_mod.Engine(store, MagicMock(), runtime=rt)
    try:
        eng._run_pause("run.pause", {})
        rt.pause_all.assert_called_with(force=False)
        eng._run_pause("run.pause", {"force": True})
        rt.pause_all.assert_called_with(force=True)
    finally:
        store.close()


def test_partial_token_usage_recorded_on_interrupted_dispatch(tmp_path: Path) -> None:
    store, sup, tr = _make_store_and_supervisor(tmp_path)
    try:
        tr.ensure_task(
            task_id="t-1", title="Test task", owns=["src/"], branch="jbi/t-1",
            worktree=tmp_path / "wt", base_commit="a" * 40,
        )
        disp_info = tr.dispatch(
            "t-1", session_id="sess-1", owns=["src/"], branch="jbi/t-1",
            worktree=tmp_path / "wt", model="sonnet-4",
        )
        did = disp_info["dispatch_id"]

        sid = "s-t-1-implement-1"
        base = sup.run_dir / "sessions" / sid
        base.parent.mkdir(parents=True, exist_ok=True)
        # No usage.json written (simulates killed/interrupted process), only partial JSONL in .log
        log_path = Path(f"{base}.log")
        log_path.write_text(
            "\n".join([
                "not json line",
                json.dumps({"type": "assistant", "message": {"usage": {
                    "input_tokens": 1200,
                    "output_tokens": 350,
                    "cache_read_input_tokens": 400,
                    "cache_creation_input_tokens": 100,
                }}}),
            ]),
            encoding="utf-8",
        )
        sess = Session(sid, "t-1", "implement", Path(f"{base}.status.json"), None, None)
        sess.status = {"exit_code": -9}
        sup.active_dispatch[sid] = did
        sup._paused_interrupting.add("t-1")

        sup._record_lite_usage(sid, sess)

        row = tr._one(
            "SELECT input_tokens, output_tokens, cache_read, cache_write FROM costs WHERE dispatch_id=?",
            (did,),
        )
        assert row is not None
        assert dict(row) == {
            "input_tokens": 1200,
            "output_tokens": 350,
            "cache_read": 400,
            "cache_write": 100,
        }
        disp = tr._one("SELECT verdict FROM dispatches WHERE id=?", (did,))
        assert disp["verdict"] == "interrupted"
    finally:
        sup.tracking.close()
        store.close()


def test_partial_token_usage_recorded_when_run_session_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, sup, tr = _make_store_and_supervisor(tmp_path)
    try:
        tr.ensure_task(
            task_id="t-1", title="Test task", owns=["src/"], branch="jbi/t-1",
            worktree=tmp_path / "wt", base_commit="a" * 40,
        )
        disp_info = tr.dispatch(
            "t-1", session_id="sess-2", owns=["src/"], branch="jbi/t-1",
            worktree=tmp_path / "wt", model="sim",
        )
        did = disp_info["dispatch_id"]

        sid = "s-t-1-implement-1"
        base = sup.run_dir / "sessions" / sid
        base.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{base}.log").write_text(
            json.dumps({"type": "result", "usage": {"input_tokens": 500, "output_tokens": 125}}) + "\n",
            encoding="utf-8",
        )
        sup.active_dispatch[sid] = did

        class _FakeProc:
            pid = 999999
            def poll(self):
                return 1
            def wait(self, timeout=None):
                return 1
            def kill(self):
                pass

        monkeypatch.setattr(sup.tmux, "open", lambda name, argv: None)
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _FakeProc())

        def _boom(session: Session) -> None:
            raise RuntimeError("simulated mid-session failure")

        monkeypatch.setattr(sup, "_record", _boom)

        with pytest.raises(RuntimeError, match="simulated mid-session failure"):
            sup.run_session("t-1", "implement", ["echo", "hi"], tmp_path, "simulator", "sim", 0)

        row = tr._one(
            "SELECT input_tokens, output_tokens FROM costs WHERE dispatch_id=?",
            (did,),
        )
        assert row is not None
        assert dict(row) == {"input_tokens": 500, "output_tokens": 125}
    finally:
        sup.tracking.close()
        store.close()
