"""A host-wide hold on new service starts has a reason and an end time. It delays work and never fails it."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, service_hold as sh, services as S, supervisor as sup_mod, worktrees as wt
from tests.test_agent_services import HAS_BWRAP, Base, LocalGate, free_port, make_repo, stub_services
from tests.test_supervisor_services import _FakeClock, _build_supervisor, _live_leases

T0 = 1_800_000_000.0


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / "home"
    monkeypatch.setenv("JBI_HOME", str(path))
    monkeypatch.setattr(cli, "HOME", path)
    return path


def _hold(home: Path, seconds: float = 1200.0, by: str = "probe") -> sh.Hold:
    return sh.place(home, reason="speed test", by=by, until=time.time() + seconds)


def test_the_hold_ends_at_its_end_time_when_nobody_removes_it(home):
    sh.place(home, reason="speed test", by="probe", until=T0 + 1200, now=T0)
    assert sh.active(home, now=T0).reason == "speed test"
    assert sh.active(home, now=T0 + 1199.9) is not None
    assert sh.active(home, now=T0 + 1200) is None
    assert (home / sh.RECORD).exists()                  # nobody removed the record
    assert sh.active(home, now=T0 - 3600) is None       # a clock that went back does not make the hold longer


@pytest.mark.parametrize("text", [
    "", "{", "[]", "null", '{"reason": "x"}', '{"reason":"x","by":"b","at":1800000000,"until":1e400}',
    '{"reason":"x","by":"b","at":"a","until":null}', '{"reason":"x","by":"b","at":1800000000,"until":1900000000}', "[" * 99999,
])
def test_a_damaged_or_endless_record_holds_nothing(home, text):
    home.mkdir()
    (home / sh.RECORD).write_text(text)
    assert sh.active(home, now=T0 + 1) is None


def test_the_command_needs_a_reason_and_a_near_end_and_respects_the_owner(home, capsys):
    assert cli.main(["service-hold", "set", "--until", "20m"]) == 1
    assert cli.main(["service-hold", "set", "--reason", "x"]) == 1
    assert cli.main(["service-hold", "set", "--reason", "x", "--until", "3h"]) == 1
    assert cli.main(["service-hold", "show"]) == 0
    assert "No hold" in capsys.readouterr().out
    assert cli.main(["service-hold", "set", "--reason", "speed test", "--until", "20m", "--by", "a", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["by"] == "a" and 1100 < doc["until"] - time.time() <= 1200
    assert cli.main(["service-hold", "set", "--reason", "y", "--until", "5m", "--by", "b"]) == 1
    assert cli.main(["service-hold", "clear", "--by", "b"]) == 1
    assert sh.active(home).by == "a"
    assert cli.main(["service-hold", "clear", "--by", "a"]) == 0
    assert sh.active(home) is None


def test_another_process_reads_the_same_hold(home):
    _hold(home)
    code = "from jbi import service_hold as s; print(s.active().text)"
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(cli.__file__).parents[1], text=True, capture_output=True,
                         env={**os.environ, "JBI_HOME": str(home)}, timeout=60)
    assert "speed test (hold by probe)" in out.stdout, out.stderr


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required")
class TestManager(Base):
    def setUp(self):
        super().setUp()
        self.home = self.tmp / "home"
        env = mock.patch.dict(os.environ, {"JBI_HOME": str(self.home), "JBI_SERVICE_STARTS_DIR": str(self.tmp / "starts")})
        env.start()
        self.addCleanup(env.stop)
        ports = free_port(), free_port()
        doc = stub_services(ports[0], extra={"other": {"kind": "process", "start": "python3 -I server.py", "port": ports[1]}})
        self.repo = make_repo(self.tmp, doc)
        self.config = S.load_config(self.repo)
        self.mgr, self.gate, _ = self.manager()

    def start(self, *names):
        with self.mgr.room("t1", names, config=self.config):
            return self.mgr.up("t1", names, "worktree", config=self.config, worktree=self.repo)

    def test_a_running_service_continues_and_a_new_one_waits_until_the_end(self):
        self.start("api")
        hold = _hold(self.home)
        before = list(self.gate.calls)
        with self.assertRaises(S.ServiceError) as caught:
            self.start("api", "other")
        self.assertEqual(str(caught.exception), hold.text)
        self.assertTrue(S.gate_is_full(hold.text))      # each caller waits, as for a GATE with no room
        self.start("api")                               # it runs already, so nothing new starts
        self.assertEqual(self.gate.calls, before)
        self.assertEqual(len(self.gate.live_pids()), 1)
        self.assertEqual(list((self.tmp / "starts").glob("*")), [])
        with mock.patch.object(sh.time, "time", return_value=hold.until):       # nobody removed the record
            self.start("api", "other")
        self.assertEqual(len(self.gate.live_pids()), 2)

    def test_a_start_outside_room_is_held_at_gate_too(self):
        _hold(self.home)
        with self.assertRaises(S.ServiceError):
            self.mgr.up("t1", ["api"], "worktree", config=self.config, worktree=self.repo)
        self.assertEqual(self.gate.calls, [])

    def test_a_rebuild_is_refused_before_it_stops_a_server(self):
        self.start("api")
        _hold(self.home)
        with self.assertRaises(S.ServiceError):
            with self.mgr.room("t1", ["api"], config=self.config, rebuild=True):
                self.fail("the caller stops its servers here")
        self.assertEqual(len(self.gate.live_pids()), 1)

    def test_the_call_of_an_agent_waits_for_the_end_of_the_hold(self):
        _hold(self.home)
        channel = S.ControlServer(self.mgr, "t1", self.sockets / "c.sock", config=self.config, worktree=self.repo, allowed=["api"])
        channel.gate_retry_s = 0.05
        self.addCleanup(channel.close)
        beats = []

        def beat(message):
            beats.append(message)
            if len(beats) == 2:
                sh.clear(self.home)
        result = S.call_control(channel.path, {"action": "up", "names": ["api"], "gate_wait_s": 60}, on_beat=beat)
        self.assertIn("api", result["endpoints"])
        self.assertIn("speed test", beats[0])
        self.assertNotIn("GATE capacity", beats[0])

    def test_a_call_that_ends_before_the_hold_gives_a_clear_answer_and_no_error(self):
        hold = _hold(self.home)
        channel = S.ControlServer(self.mgr, "t1", self.sockets / "c.sock", config=self.config, worktree=self.repo, allowed=["api"])
        channel.gate_retry_s = 0.05
        self.addCleanup(channel.close)
        for wait in ({"gate_wait_s": 0.2}, {}):             # a short call waits not at all
            result = S.call_control(channel.path, {"action": "up", "names": ["api"], **wait})
            self.assertEqual(result["started"], False)
            self.assertEqual(result["reason"], hold.text)
            self.assertAlmostEqual(result["call_again_in_s"], hold.until - time.time(), delta=5)
            self.assertIn("call `up` again", result["next"])
        self.assertEqual(self.gate.calls, [])

    def test_a_hold_that_used_the_wait_makes_no_error_of_a_full_gate(self):
        _hold(self.home)
        channel = S.ControlServer(self.mgr, "t1", self.sockets / "c.sock", config=self.config, worktree=self.repo, allowed=["api"])
        channel.gate_retry_s = 0.05
        self.addCleanup(channel.close)
        full = "GATE refused: not enough memory"
        self.assertTrue(S.gate_is_full(full))

        def beat(_message):
            sh.clear(self.home)
            self.mgr.up = mock.MagicMock(side_effect=S.ServiceError(full))
        request = {"action": "up", "names": ["api"], "gate_wait_s": 0.3}
        result = S.call_control(channel.path, request, on_beat=beat)
        self.assertEqual((result["started"], result["reason"], result["call_again_in_s"]), (False, full, 0))
        with self.assertRaises(S.ServiceError):             # no hold in this call: the refusal of GATE stays an error
            S.call_control(channel.path, request)

    def test_idle_pooled_containers_stop_during_a_hold(self):
        class Quiet(LocalGate):
            def ci_waits(self):
                return False
        self.mgr.gate = Quiet()
        _hold(self.home)
        self.mgr._warm_pool["db"] = [(mock.MagicMock(), self.mgr.clock())]
        ticks = iter([False])
        self.mgr._stopping = mock.MagicMock(wait=lambda _s: next(ticks, True), is_set=lambda: False)     # one pass
        with mock.patch.object(self.mgr, "_stop_one") as stop:
            self.mgr._ensure_reaper(120)                # the reaper looks each 30 s; the age alone ends nothing for 120 s
            deadline = time.monotonic() + 10
            while not stop.called and time.monotonic() < deadline:
                time.sleep(0.02)
        self.assertTrue(stop.called)


def _close(sup, store):
    sup._stopping = "quit"
    store.close()
    sup.tracking.close()


def test_the_scheduler_keeps_a_task_that_needs_a_service_and_shows_the_reason(tmp_path, home):
    sup, store, _repo, _base = _build_supervisor(tmp_path, rigor_level="vibe")
    try:
        store.commit("run.phase", [{"op": "replace", "path": "/run/phase", "value": "execute"}], {})
        sup.services.gate.free = lambda: (8.0, 4.0)
        hold = _hold(home)
        with mock.patch.object(sup, "_run_task") as start:
            sup._admit()
            seq = store.seq
            for _ in range(3):
                sup._admit()
            assert not start.called
            assert store.seq == seq                     # the reason does not change, so no pass wakes the next one
            task = store.read("/plan/tasks/T1")
            assert task["not_started"]["reason"] == hold.text
            assert task["status"] == "ready" and not task.get("attempts") and _live_leases(sup) == []
            with mock.patch.object(sh.time, "time", return_value=hold.until):
                sup._admit()
            assert start.called
    finally:
        _close(sup, store)


def test_a_task_without_a_service_starts_during_a_hold(tmp_path, home):
    sup, store, _repo, _base = _build_supervisor(tmp_path, rigor_level="vibe")
    try:
        store.commit("x", [{"op": "replace", "path": "/run/phase", "value": "execute"},
                           {"op": "replace", "path": "/plan/tasks/T1/services", "value": []}], {})
        _hold(home)
        with mock.patch.object(sup, "_run_task") as start:
            sup._admit()
        assert start.called
    finally:
        _close(sup, store)


@pytest.mark.parametrize("stage", ["implement", "acceptance"])
def test_a_hold_that_begins_in_a_task_releases_its_files_at_once_and_counts_nothing(tmp_path, home, stage):
    sup, store, repo, base = _build_supervisor(tmp_path)
    clock = _FakeClock()
    try:
        tree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")
        (tree / "src").mkdir(exist_ok=True)
        (tree / "src" / "t1.ts").write_text("export const v = 1;\n", encoding="utf-8")
        kept = wt.commit_all(tree, "T1: work")
        if stage == "acceptance":
            store.commit("x", [{"op": "add", "path": "/plan/tasks/T1/resume_after", "value": "implement"}], {})
        sup._sync_with_origin_base = mock.MagicMock(return_value=(True, []))
        sup._agent_stage = mock.MagicMock(side_effect=AssertionError("no agent runs"))
        sup._sleep_gate_backoff = mock.MagicMock(side_effect=AssertionError("the files go back at once, not after two minutes"))
        sup.services.gate.run = mock.MagicMock(side_effect=AssertionError("GATE gets no start"))
        sup.services.gate.free = lambda: (8.0, 4.0)
        hold = _hold(home)
        with mock.patch.object(sup_mod.time, "monotonic", side_effect=clock.monotonic), \
             mock.patch.object(sup_mod.time, "sleep", side_effect=clock.sleep):
            sup._run_task("T1")
        task = store.read("/plan/tasks/T1")
        assert task["status"] == "ready" and task["commit"] == kept
        assert not task.get("attempts") and not task.get("infra_faults")
        assert _live_leases(sup) == [] and sup._reserved_slots == {}
        texts = [e["text"] for e in store.read("/timeline") or [] if e.get("task") == "T1"]
        assert any("speed test" in t for t in texts) and len(texts) <= 3, texts
        assert hold.reason == "speed test"
    finally:
        _close(sup, store)
