"""Row I: JBI starts the services of a task before its first agent stage and stops them when
the task leaves the running state (brief jbi-capability-services, 2026-11-30).

Each test uses a temporary repository, a stub service on an ephemeral port and the stub GATE of
tests/test_agent_services.py. No test reaches a production service."""
from __future__ import annotations

import json
import socket
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import protocol, supervisor, waves
from jbi import services as S
from jbi.store import Changes, Store

from tests.test_agent_services import HAS_BWRAP, Base, LocalGate, free_port, group_alive, make_repo, stub_services


class Hooks:
    def __getattr__(self, _name):
        return lambda *a, **k: None


def lines(store) -> list[str]:
    return [e.get("text", "") for e in store.read("/timeline") or []]


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class TaskServicesBase(Base):
    def build(self, tasks=None, *, rigor_level="fast"):
        self.port = free_port()
        doc = stub_services(self.port)
        doc["services"]["api"]["export"] = {"A01_MONGO_URI": "{uri}/suite"}
        repo = make_repo(self.tmp, doc)
        run_dir = self.tmp / "run"
        run_dir.mkdir()
        tasks = tasks or [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src"],
                           "acceptance": "true", "services": ["api"]}]
        state = protocol.initial_state("r-ts", "now", name="demo", mode="existing", target=str(repo),
                                       max_sessions=1, lanes=1, tmux="")
        state["config"]["rigor"] = rigor_level
        state["plan"] = waves.compile_plan(tasks, 1)
        store = Store(run_dir / "run.db", state)
        self.addCleanup(store.close)
        sup = supervisor.Supervisor(store, Hooks(), run_dir, repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)
        self.gate = LocalGate()
        sup.services.gate = self.gate
        sup.services.socket_root = self.sockets
        self.addCleanup(sup.services.stop_all)
        sup.branch = sup.base_branch = "main"
        sup.load_services_config()
        return sup, store

    def reach(self, sup) -> bytes:
        """Call the service through its lease socket (the host side of the bridge)."""
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5)
        try:
            s.connect(str(sup.services.sock_dir("T1") / "api.sock"))
            s.sendall(b"GET / HTTP/1.0\r\n\r\n")
            return s.recv(200)
        finally:
            s.close()


class StartBeforeTheFirstStage(TaskServicesBase):
    def test_services_start_before_the_first_agent_stage_with_the_lease_env(self):
        sup, store = self.build()
        seen = {}

        def fake_stage(task, stage, level, worktree, findings):
            if stage.name == "implement":
                seen["env"] = sup.services.env_for("T1")
                seen["running"] = sup.services.running().get("T1")
                spec = json.loads(sup._store_lite_spec(
                    "T1", "implement", worktree, "m", 0, self._brief(worktree), worktree / "r.receipt",
                    self.tmp / "sess", 60).read_text())
                manifest = json.loads((Path(spec["services_dir"]) / "manifest.json").read_text())
                seen["manifest_env"] = manifest["env"]
                seen["sock_dir"] = spec["services_dir"]
            if stage.role == "merge":
                store.commit("task.merged", Changes().set("plan", "tasks", "T1", "status", "merged"), {"task": "T1"})
                return True, "merged", None
            return True, "ok", "sim"

        sup._run_stage = fake_stage
        sup._run_task("T1")
        self.assertEqual(seen.get("running"), ["api"])
        self.assertEqual(seen["env"]["A01_MONGO_URI"], f"tcp://127.0.0.1:{self.port}/suite")
        self.assertEqual(seen["env"]["JBI_SVC_API_PORT"], str(self.port))
        self.assertEqual(seen["manifest_env"], seen["env"])
        self.assertIn("T1: services up: api", lines(store))

    def _brief(self, worktree: Path) -> Path:
        brief = self.tmp / "brief.md"
        brief.write_text("brief")
        return brief

    def test_the_agent_bash_fence_sees_the_started_service_with_no_tool_call(self):
        from claude_mux_lite import sandbox
        from tests.test_agent_services import run_fenced
        sup, store = self.build()
        got = {}

        def fake_stage(task, stage, level, worktree, findings):
            if stage.name == "implement":
                sock_dir = sup.services.sock_dir("T1")
                (worktree / "probe.py").write_text(
                    "import os, socket\nport = int(os.environ['JBI_SVC_API_PORT'])\n"
                    "print('URI', os.environ.get('A01_MONGO_URI', 'MISSING'))\n"
                    "s = socket.create_connection(('127.0.0.1', port), 5); s.sendall(b'GET / HTTP/1.0\\r\\n\\r\\n')\n"
                    "print(s.recv(200))\n")
                with sandbox.LinuxSandbox(worktree, services_dir=sock_dir) as fence:
                    got["out"] = run_fenced(fence.argv("python3 -I probe.py")).stdout
            return False, "stop here", "sim"

        sup._run_stage = fake_stage
        store.commit("cfg", Changes().set("plan", "tasks", "T1", "attempts", 24), {})
        sup._run_task("T1")
        self.assertIn(f"URI tcp://127.0.0.1:{self.port}/suite", got.get("out", ""))
        self.assertIn("api-ok", got.get("out", ""))


class StopWhenTheTaskLeavesRunning(TaskServicesBase):
    def started(self, sup, store, outcome):
        pids: dict = {"reached_stages": [], "review_stopped": []}

        def fake_stage(task, stage, level, worktree, findings):
            if stage.role == "merge":
                pids["merge_live"] = self.gate.live_pids()
                store.commit("task.merged", Changes().set("plan", "tasks", "T1", "status", "merged"), {"task": "T1"})
                return True, "merged", None
            # Commit b290567 (following f48a8a0) stops task services before diff-only review/security stages.
            if stage.role in ("review", "security") and stage.name != "dry-run":
                self.assertEqual(self.gate.live_pids(), [])
                self.assertIsNone(sup.services.sock_dir("T1"))
                self.assertFalse(pids["sock_path"].exists())
                pids["review_stopped"].append(stage.name)
                return outcome(task, stage)
            pids.setdefault("pids", self.gate.live_pids())
            pids.setdefault("sock_path", sup.services.sock_dir("T1") / "api.sock")
            seen = self.reach(sup)
            self.assertIn(b"api-ok", seen)
            pids["reach"] = seen
            pids["reached_stages"].append(stage.name)
            return outcome(task, stage)

        sup._run_stage = fake_stage
        return pids

    def assert_down(self, store, pids):
        self.assertTrue(pids.get("pids"))
        if "reach" in pids:
            self.assertIn(b"api-ok", pids["reach"])
        self.assertFalse(any(group_alive(p) for p in pids["pids"]))
        self.assertEqual(self.gate.live_pids(), [])
        self.assertIn("T1: services down: api", lines(store))

    def test_a_merged_task_stops_its_services_before_the_merge(self):
        sup, store = self.build()
        pids = self.started(sup, store, lambda task, stage: (True, "ok", "sim"))
        sup._run_task("T1")
        self.assertEqual(store.read("/plan/tasks/T1/status"), "merged")
        self.assertEqual(pids["reached_stages"], ["implement", "acceptance"])
        self.assertEqual(pids["review_stopped"], ["review-1"])
        self.assertEqual(pids["merge_live"], [])
        self.assert_down(store, pids)

    def test_a_failed_task_stops_its_services(self):
        sup, store = self.build()

        def boom(task, stage):
            raise RuntimeError("stage crashed")
        pids = self.started(sup, store, boom)
        sup._run_task("T1")
        self.assertEqual(store.read("/plan/tasks/T1/status"), "failed")
        self.assertIn("stage crashed", store.read("/plan/tasks/T1/findings")[0])
        self.assert_down(store, pids)

    def test_a_task_paused_by_a_request_stops_its_services(self):
        sup, store = self.build()
        store.commit("cfg", Changes().set("plan", "tasks", "T1", "attempts", 24), {})
        sup._task_update("T1", diagnosis={"count": 99})        # the diagnoses are used up
        pids = self.started(sup, store, lambda task, stage: (False, "red", "sim"))
        sup._run_task("T1")
        self.assertEqual(store.read("/plan/tasks/T1/status"), "request")
        self.assert_down(store, pids)

    def test_a_user_pause_or_skip_of_an_idle_task_stops_its_services(self):
        for action in ("pause", "skip"):
            with self.subTest(action=action):
                sup, store = self.build() if action == "pause" else self.rebuild()
                worktree = self.tmp / "run" / "worktrees" / "T1"
                from jbi import worktrees as wt
                worktree = wt.create_worktree(sup.repo, "T1", "main", self.tmp / "run" / "worktrees")
                sup._start_task_services("T1", worktree)
                pids = {"pids": self.gate.live_pids()}
                sup.control("T1", action)
                self.assert_down(store, pids)

    def rebuild(self):
        import shutil
        for path in self.tmp.iterdir():
            shutil.rmtree(path, ignore_errors=True)
        return self.build()

    def test_a_run_stop_stops_every_task_service_and_logs_it(self):
        sup, store = self.build()
        from jbi import worktrees as wt
        worktree = wt.create_worktree(sup.repo, "T1", "main", self.tmp / "run" / "worktrees")
        sup._start_task_services("T1", worktree)
        pids = {"pids": self.gate.live_pids()}
        sup._stop("quit")
        self.assert_down(store, pids)


if __name__ == "__main__":
    unittest.main()
