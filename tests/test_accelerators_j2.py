from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness
from jbi import guards, services as svc, tracking, waves, worktrees as wt


class FakeGate:
    def __init__(self, fail_first_n: int = 0) -> None:
        self.calls: list[tuple[str, str, float, float]] = []
        self.stopped: list[str] = []
        self._counter = 0
        self.fail_first_n = fail_first_n

    def run(self, name: str, command: str, cap_gb: float, cpus: float) -> str:
        self.calls.append((name, command, cap_gb, cpus))
        if self.fail_first_n > 0:
            self.fail_first_n -= 1
            raise svc.ServiceError(f"GATE refused {name}: capacity full")
        self._counter += 1
        return f"gate-{self._counter}"

    def stop(self, job: str) -> tuple[bool, str]:
        self.stopped.append(str(job))
        return True, "stopped"


def _make_config(idle_ttl_s: float = 60.0) -> svc.ServicesConfig:
    return svc.parse_config(
        {
            "version": 1,
            "idle_ttl_s": idle_ttl_s,
            "services": {
                "mongo": {
                    "kind": "container",
                    "image": "mongo:7",
                    "port": 27017,
                    "memory_gb": 1,
                },
                "redis": {
                    "kind": "container",
                    "image": "redis:7",
                    "port": 6379,
                    "memory_gb": 1,
                },
                "minio": {
                    "kind": "container",
                    "image": "minio/minio:latest",
                    "port": 9000,
                    "memory_gb": 1,
                },
                "backend": {
                    "kind": "process",
                    "build": ["echo build-shared"],
                    "start": "python3 -m http.server {{port}}",
                    "port": 4000,
                    "depends_on": ["mongo", "redis"],
                },
                "ui": {
                    "kind": "process",
                    "build": ["echo build-shared"],
                    "start": "python3 -m http.server {{port}}",
                    "port": 3000,
                    "depends_on": ["backend"],
                },
            },
        }
    )


class TestWarmPoolAndBuildDedup(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-accel2-"))
        self.run_dir = self.tmp / "run"
        self.sock_root = self.tmp / "sock"
        self.wt_dir = self.tmp / "wt"
        self.wt_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[list[dict]] = []
        self.now = [100.0]

    def tearDown(self) -> None:
        svc.rmtree_force(self.tmp)

    def _manager(self, gate: FakeGate | None = None) -> svc.ServiceManager:
        return svc.ServiceManager(
            self.run_dir,
            run_id="run-j2",
            gate=gate or FakeGate(),
            record=self.records.append,
            clock=lambda: self.now[0],
            docker="docker",
            socket_root=self.sock_root,
        )

    def test_is_poolable_predicate(self) -> None:
        cfg = _make_config()
        self.assertTrue(svc._is_poolable(cfg.services["mongo"]))
        self.assertTrue(svc._is_poolable(cfg.services["redis"]))
        self.assertFalse(svc._is_poolable(cfg.services["minio"]))
        self.assertFalse(svc._is_poolable(cfg.services["backend"]))

        dep_mongo = svc.ServiceSpec(name="mongo", kind="container", port=27017, image="mongo:7", depends_on=("redis",))
        self.assertFalse(svc._is_poolable(dep_mongo))

        ctx_redis = svc.ServiceSpec(name="redis", kind="container", port=6379, build_context="redis")
        self.assertFalse(svc._is_poolable(ctx_redis))

    def test_pool_log_path_and_checkout_wipe_flow(self) -> None:
        cfg = _make_config()
        gate = FakeGate()
        mgr = self._manager(gate)

        def fake_run(cmd, *args, **kwargs):
            if cmd[:2] == ["docker", "inspect"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="true\n", stderr="")
            if cmd[:2] == ["docker", "exec"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        exec_cmds: list[list[str]] = []

        def tracking_run(cmd, *args, **kwargs):
            if cmd[:2] == ["docker", "exec"]:
                exec_cmds.append(list(cmd))
            return fake_run(cmd, *args, **kwargs)

        with mock.patch("jbi.services._busybox", return_value=Path("/bin/busybox")), \
             mock.patch("jbi.services.Bridge") as mock_bridge, \
             mock.patch("jbi.services._connect", return_value=b""), \
             mock.patch("jbi.services.subprocess.run", side_effect=tracking_run):
            lease1 = mgr.up("task-1", ["mongo", "redis"], "worktree", config=cfg, worktree=self.wt_dir)
            self.assertEqual(len(gate.calls), 2)
            mongo_r = lease1.running["mongo"]
            redis_r = lease1.running["redis"]
            self.assertEqual(mongo_r.log, self.run_dir / "services" / "_pool" / f"{mongo_r.container}.log")
            self.assertEqual(redis_r.log, self.run_dir / "services" / "_pool" / f"{redis_r.container}.log")
            self.assertTrue(mongo_r.log.is_file())
            self.assertTrue(redis_r.log.is_file())

            # Recycle on end_task
            mgr.end_task("task-1")
            self.assertEqual(gate.stopped, [])
            self.assertEqual(len(mgr._warm_pool["mongo"]), 1)
            self.assertEqual(len(mgr._warm_pool["redis"]), 1)
            self.assertFalse(lease1.root.exists())
            self.assertTrue(mongo_r.log.is_file())
            self.assertTrue(redis_r.log.is_file())
            jobs_by_id = {j["id"]: j for j in mgr.jobs()}
            self.assertEqual(jobs_by_id[mongo_r.gate_id]["task"], "_pool")
            self.assertEqual(jobs_by_id[redis_r.gate_id]["task"], "_pool")

            # Checkout by task-2 with zero GATE calls + wipe commands executed
            exec_cmds.clear()
            lease2 = mgr.up("task-2", ["mongo", "redis"], "worktree", config=cfg, worktree=self.wt_dir)
            self.assertEqual(len(gate.calls), 2)
            self.assertEqual(mgr._warm_pool, {})
            self.assertIs(lease2.running["mongo"], mongo_r)
            self.assertIs(lease2.running["redis"], redis_r)
            self.assertEqual(mongo_r.socket, lease2.sock_dir / "mongo.sock")
            self.assertEqual(redis_r.socket, lease2.sock_dir / "redis.sock")
            self.assertTrue(any("FLUSHALL" in c for c in exec_cmds))
            self.assertTrue(any("mongosh" in c and "dropDatabase()" in " ".join(c) for c in exec_cmds))
            jobs_by_id = {j["id"]: j for j in mgr.jobs()}
            self.assertEqual(jobs_by_id[mongo_r.gate_id]["task"], "task-2")
            self.assertEqual(jobs_by_id[redis_r.gate_id]["task"], "task-2")

            # Same-task commit:<sha> wipes already-running poolable containers
            exec_cmds.clear()
            mgr.up("task-2", ["mongo", "redis"], "commit:deadbeef", config=cfg, worktree=self.wt_dir)
            self.assertEqual(len(gate.calls), 2)
            self.assertTrue(any("FLUSHALL" in c for c in exec_cmds))
            self.assertTrue(any("mongosh" in c for c in exec_cmds))
            self.assertGreaterEqual(mock_bridge.call_count, 4)

    def test_wipe_failure_stops_and_restarts_fresh(self) -> None:
        cfg = _make_config()
        gate = FakeGate()
        mgr = self._manager(gate)
        r_bad = svc.Running(
            spec=cfg.services["redis"],
            gate_id="gate-old",
            log=self.tmp / "old.log",
            socket=self.tmp / "old.sock",
            uri="tcp://127.0.0.1:6379",
            container="c-dead",
        )
        mgr._jobs["gate-old"] = {"task": "_pool", "service": "redis", "lease": "l0", "container": "c-dead"}
        mgr._warm_pool["redis"] = [(r_bad, self.now[0])]

        def fake_run(cmd, *args, **kwargs):
            if cmd[:2] == ["docker", "inspect"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=("false\n" if "c-dead" in cmd else "true\n"), stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch("jbi.services._busybox", return_value=Path("/bin/busybox")), \
             mock.patch("jbi.services.Bridge"), \
             mock.patch("jbi.services._connect", return_value=b""), \
             mock.patch("jbi.services.subprocess.run", side_effect=fake_run):
            lease = mgr.up("task-x", ["redis"], "worktree", config=cfg, worktree=self.wt_dir)
            self.assertIn("gate-old", gate.stopped)
            self.assertEqual(len(gate.calls), 1)
            self.assertNotEqual(lease.running["redis"].container, "c-dead")

            # Also test commit:<sha> wipe failure on already-running container
            old_r = lease.running["redis"]
            with mock.patch.object(mgr, "_wipe_pooled_container", return_value=False):
                mgr.up("task-x", ["redis"], "commit:abcdef1", config=cfg, worktree=self.wt_dir)
            self.assertIn(old_r.gate_id, gate.stopped)
            self.assertEqual(len(gate.calls), 2)

    def test_release_after_acceptance_and_stop_all(self) -> None:
        cfg = _make_config()
        gate = FakeGate()
        mgr = self._manager(gate)
        lease = mgr._new_lease("task-r")
        mgr.leases["task-r"] = lease

        mock_bridge_redis = mock.MagicMock()
        mock_bridge_proc = mock.MagicMock()
        r_redis = svc.Running(
            spec=cfg.services["redis"],
            gate_id="gate-redis",
            log=self.run_dir / "services" / "_pool" / "c-r.log",
            socket=lease.sock_dir / "redis.sock",
            uri="tcp://127.0.0.1:6379",
            container="c-r",
            bridges=[mock_bridge_redis],
        )
        r_proc = svc.Running(
            spec=cfg.services["backend"],
            gate_id="gate-proc",
            log=lease.root / "backend.log",
            socket=lease.sock_dir / "backend.sock",
            uri="tcp://127.0.0.1:4000",
            bridges=[mock_bridge_proc],
        )
        lease.running["redis"] = r_redis
        lease.running["backend"] = r_proc
        mgr._jobs["gate-redis"] = {"task": "task-r", "service": "redis", "lease": lease.lease_id, "container": "c-r"}
        mgr._jobs["gate-proc"] = {"task": "task-r", "service": "backend", "lease": lease.lease_id, "container": None}

        with mock.patch("jbi.services.subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
            released = mgr.release_after_acceptance("task-r", config=cfg)

        self.assertEqual(set(released), {"backend", "redis"})
        self.assertIn("gate-proc", gate.stopped)
        self.assertNotIn("gate-redis", gate.stopped)
        mock_bridge_redis.close.assert_called_once()
        self.assertEqual(r_redis.bridges, [])
        self.assertEqual(lease.running, {})
        self.assertEqual(mgr._jobs["gate-redis"]["task"], "_pool")
        self.assertEqual(len(mgr._warm_pool["redis"]), 1)
        manifest = json.loads((lease.sock_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["services"], {})

        with mock.patch("jbi.services.subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
            mgr.stop_all()
        self.assertIn("gate-redis", gate.stopped)
        self.assertEqual(mgr._warm_pool, {})

    def test_gate_refusal_evicts_warm_pool_and_retries_once(self) -> None:
        cfg = _make_config()
        gate = FakeGate(fail_first_n=1)
        mgr = self._manager(gate)
        pooled_r = svc.Running(
            spec=cfg.services["mongo"],
            gate_id="gate-idle-mongo",
            log=self.tmp / "m.log",
            socket=self.tmp / "m.sock",
            uri="tcp://127.0.0.1:27017",
            container="c-idle",
        )
        mgr._jobs["gate-idle-mongo"] = {
            "task": "_pool", "service": "mongo", "lease": "l0", "container": "c-idle"
        }
        mgr._warm_pool["mongo"] = [(pooled_r, self.now[0])]

        with mock.patch("jbi.services.subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
            gid = mgr._gate_run("jbi-job", "echo hi", 2.0, 1.0)
        self.assertEqual(gid, "gate-1")
        self.assertIn("gate-idle-mongo", gate.stopped)
        self.assertEqual(mgr._warm_pool, {})
        self.assertEqual(len(gate.calls), 2)

        # Without warm pool entries, refusal is raised without retry
        gate2 = FakeGate(fail_first_n=1)
        mgr2 = self._manager(gate2)
        with self.assertRaises(svc.ServiceError):
            mgr2._gate_run("jbi-job", "echo hi", 2.0, 1.0)
        self.assertEqual(len(gate2.calls), 1)

    def test_idle_reaper_reaps_warm_pool_entries(self) -> None:
        cfg = _make_config(idle_ttl_s=1.0)
        gate = FakeGate()
        mgr = self._manager(gate)
        pooled_r = svc.Running(
            spec=cfg.services["redis"],
            gate_id="gate-reap",
            log=self.tmp / "r.log",
            socket=self.tmp / "r.sock",
            uri="tcp://127.0.0.1:6379",
            container="c-reap",
        )
        mgr._jobs["gate-reap"] = {"task": "_pool", "service": "redis", "lease": "l0", "container": "c-reap"}
        mgr._warm_pool["redis"] = [(pooled_r, 100.0)]

        with mock.patch("jbi.services.subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
            mgr._ensure_reaper(0.2)
            self.now[0] = 105.0
            deadline = time.monotonic() + 3.0
            while "gate-reap" not in gate.stopped and time.monotonic() < deadline:
                time.sleep(0.05)
            mgr.stop_all()
        self.assertIn("gate-reap", gate.stopped)
        self.assertEqual(mgr._warm_pool, {})

    def test_idle_pooled_services_stop_when_ci_waits(self) -> None:
        for waits in (True, False):
            cfg, gate = _make_config(idle_ttl_s=1000.0), FakeGate()
            gate.ci_waits = lambda waits=waits: waits
            mgr = self._manager(gate)
            pooled = svc.Running(spec=cfg.services["redis"], gate_id="gate-ci", log=self.tmp / "r.log",
                                 socket=self.tmp / "r.sock", uri="tcp://127.0.0.1:6379", container="c-ci")
            mgr._warm_pool["redis"] = [(pooled, self.now[0])]
            with mock.patch("jbi.services.subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
                mgr._ensure_reaper(0.8)                 # the time limit of the pool has not passed
                deadline = time.monotonic() + (3.0 if waits else 0.8)
                while "gate-ci" not in gate.stopped and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertEqual("gate-ci" in gate.stopped, waits)
                mgr.stop_all()

    def test_ci_waits_reads_the_waiting_list_of_gate(self) -> None:
        for text, want in (('{"waiting": [{"name": "ci-train-1"}]}', True), ('{"waiting": {"a": {"name": "jbi-svc-x"}}}', False),
                           ('{"waiting": []}', False), ("ID  NAME", False)):
            with mock.patch("jbi.services.subprocess.run", return_value=subprocess.CompletedProcess([], 0, text, "")):
                self.assertIs(svc.Gate("gatectl").ci_waits(), want, text)

    def test_process_build_dedup_stamp_in_run_sh(self) -> None:
        cfg = _make_config()
        gate = FakeGate()
        mgr = self._manager(gate)
        lease = mgr._new_lease("task-build")
        snapshot = lease.root / "snap"
        snapshot.mkdir(parents=True)
        work = lease.root / "backend"
        work.mkdir(parents=True)

        counter_file = snapshot / "build-count.txt"
        cmd_str = f"printf x >> {counter_file}"
        expected_hash = hashlib.sha256(cmd_str.encode()).hexdigest()[:16]
        spec = svc.ServiceSpec(
            name="backend",
            kind="process",
            port=4000,
            build=(cmd_str,),
            start="sleep 0",
        )

        # Capture generated run.sh via mock gate.run that fails fast right after script write
        with mock.patch.object(mgr.gate, "run", side_effect=svc.ServiceError("stop")), \
             mock.patch("claude_mux_lite.sandbox.runtime_fence_args", return_value=[]), \
             mock.patch("claude_mux_lite.sandbox.home_fence_args", return_value=[]), \
             mock.patch("claude_mux_lite.sandbox.home_allow_list", return_value=[]), \
             mock.patch("claude_mux_lite.sandbox.dependency_bind_args", return_value=[]), \
             mock.patch("claude_mux_lite.sandbox.socket_mask_args", return_value=[]), \
             mock.patch("claude_mux_lite.sandbox._bound_paths", return_value=[]):
            with self.assertRaises(svc.ServiceError):
                mgr._start_process(
                    lease, spec, {}, {"host": "127.0.0.1", "port": "4000", "name": "backend", "data": str(work / "data")},
                    snapshot, work, work / "service.log", lease.sock_dir / "backend.sock", "tcp://127.0.0.1:4000",
                    "job-b", lambda _m: None,
                )

        run_sh = (work / "run.sh").read_text(encoding="utf-8")
        stamp_abs = str(snapshot / f".jbi-build-stamp-{expected_hash}")
        self.assertIn(f"if [ ! -f {shlex.quote(stamp_abs)} ]; then", run_sh)
        self.assertIn(f"  ( cd {shlex.quote(str(snapshot))} && set -e\n    {cmd_str}\n  )", run_sh)
        self.assertIn(f"  touch {shlex.quote(stamp_abs)}\nfi", run_sh)
        self.assertNotIn("&& touch ", run_sh)

        # Extract the if..fi block and run it twice in snapshot; command executes only once.
        start = run_sh.index(f"if [ ! -f {shlex.quote(stamp_abs)} ]; then")
        end = run_sh.index("\nfi", start) + len("\nfi")
        block = run_sh[start:end]
        subprocess.run(["bash", "-ce", block], check=True)
        subprocess.run(["bash", "-ce", block], check=True)
        self.assertTrue(Path(stamp_abs).is_file())
        self.assertEqual(counter_file.read_text(encoding="utf-8"), "x")

        # Compound for-loop build failure must abort under set -e without touching stamp.
        bad_log = snapshot / "bad-after.txt"
        bad_cmd = f"for i in 1 2; do false; echo $i >> {bad_log}; done"
        bad_hash = hashlib.sha256(bad_cmd.encode()).hexdigest()[:16]
        bad_stamp = snapshot / f".jbi-build-stamp-{bad_hash}"
        bad_spec = svc.ServiceSpec(name="backend", kind="process", port=4000, build=(bad_cmd,), start="sleep 0")
        work2 = lease.root / "backend2"
        work2.mkdir(parents=True)
        with mock.patch.object(mgr.gate, "run", side_effect=svc.ServiceError("stop")), \
             mock.patch("claude_mux_lite.sandbox.runtime_fence_args", return_value=[]), \
             mock.patch("claude_mux_lite.sandbox.home_fence_args", return_value=[]), \
             mock.patch("claude_mux_lite.sandbox.home_allow_list", return_value=[]), \
             mock.patch("claude_mux_lite.sandbox.dependency_bind_args", return_value=[]), \
             mock.patch("claude_mux_lite.sandbox.socket_mask_args", return_value=[]), \
             mock.patch("claude_mux_lite.sandbox._bound_paths", return_value=[]):
            with self.assertRaises(svc.ServiceError):
                mgr._start_process(
                    lease, bad_spec, {}, {"host": "127.0.0.1", "port": "4000", "name": "backend", "data": str(work2 / "data")},
                    snapshot, work2, work2 / "service.log", lease.sock_dir / "backend.sock", "tcp://127.0.0.1:4000",
                    "job-b2", lambda _m: None,
                )
        bad_run_sh = (work2 / "run.sh").read_text(encoding="utf-8")
        bad_start = bad_run_sh.index(f"if [ ! -f {shlex.quote(str(bad_stamp))} ]; then")
        bad_end = bad_run_sh.index("\nfi", bad_start) + len("\nfi")
        proc = subprocess.run(["bash", "-ce", bad_run_sh[bad_start:bad_end]], capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(bad_log.exists())
        self.assertFalse(bad_stamp.exists())

    def test_end_task_stops_non_poolable_before_recycling_and_respects_recycle_false(self) -> None:
        cfg = _make_config()
        gate = FakeGate()
        mgr = self._manager(gate)
        lease = mgr._new_lease("task-order")
        mgr.leases["task-order"] = lease

        r_mongo = svc.Running(
            spec=cfg.services["mongo"], gate_id="gate-mongo",
            log=self.tmp / "m.log", socket=lease.sock_dir / "mongo.sock",
            uri="tcp://127.0.0.1:27017", container="c-m",
        )
        r_backend = svc.Running(
            spec=cfg.services["backend"], gate_id="gate-backend",
            log=self.tmp / "b.log", socket=lease.sock_dir / "backend.sock",
            uri="tcp://127.0.0.1:4000",
        )
        lease.running["mongo"] = r_mongo
        lease.running["backend"] = r_backend
        mgr._jobs["gate-mongo"] = {"task": "task-order", "service": "mongo", "lease": lease.lease_id, "container": "c-m"}
        mgr._jobs["gate-backend"] = {"task": "task-order", "service": "backend", "lease": lease.lease_id, "container": None}

        events: list[str] = []

        def track_stop(r: svc.Running) -> None:
            events.append(f"stop:{r.spec.name}")

        orig_recycle = mgr._recycle_poolables

        def track_recycle(l: svc.Lease, **kw):
            events.append("recycle")
            return orig_recycle(l, **kw)

        with mock.patch.object(mgr, "_stop_one", side_effect=track_stop), \
             mock.patch.object(mgr, "_recycle_poolables", side_effect=track_recycle):
            mgr.end_task("task-order", recycle=True)

        self.assertEqual(events, ["stop:backend", "recycle"])
        self.assertEqual(len(mgr._warm_pool["mongo"]), 1)

        # recycle=False must stop poolable containers without returning them to _warm_pool.
        lease2 = mgr._new_lease("task-norecycle")
        mgr.leases["task-norecycle"] = lease2
        r_redis = svc.Running(
            spec=cfg.services["redis"], gate_id="gate-redis",
            log=self.tmp / "r.log", socket=lease2.sock_dir / "redis.sock",
            uri="tcp://127.0.0.1:6379", container="c-r",
        )
        lease2.running["redis"] = r_redis
        mgr._jobs["gate-redis"] = {"task": "task-norecycle", "service": "redis", "lease": lease2.lease_id, "container": "c-r"}
        events.clear()
        with mock.patch.object(mgr, "_stop_one", side_effect=track_stop):
            mgr.end_task("task-norecycle", recycle=False)
        self.assertEqual(events, ["stop:redis"])
        self.assertNotIn("redis", mgr._warm_pool)

    def test_checkout_and_recycle_guard_concurrent_stop_all(self) -> None:
        cfg = _make_config()
        gate = FakeGate()
        mgr = self._manager(gate)
        lease = mgr._new_lease("task-race")
        mgr.leases["task-race"] = lease
        r_redis = svc.Running(
            spec=cfg.services["redis"], gate_id="gate-race",
            log=self.tmp / "r.log", socket=self.tmp / "r.sock",
            uri="tcp://127.0.0.1:6379", container="c-race",
        )
        mgr._jobs["gate-race"] = {"task": "_pool", "service": "redis", "lease": "l0", "container": "c-race"}
        mgr._warm_pool["redis"] = [(r_redis, self.now[0])]

        stopped: list[str] = []

        def wipe_and_stop(_r: svc.Running) -> bool:
            mgr._stopping.set()
            return True

        with mock.patch.object(mgr, "_wipe_pooled_container", side_effect=wipe_and_stop), \
             mock.patch.object(mgr, "_stop_one", side_effect=lambda r: stopped.append(r.gate_id)), \
             mock.patch("jbi.services.Bridge") as mock_bridge:
            with self.assertRaisesRegex(svc.ServiceError, "the run is stopping"):
                mgr._checkout_pooled(lease, cfg.services["redis"])
            mock_bridge.assert_not_called()
        self.assertEqual(stopped, ["gate-race"])
        self.assertEqual(mgr._warm_pool, {})

        # _recycle_poolables must stop instead of re-pooling when _stopping is set.
        stopped.clear()
        lease2 = mgr._new_lease("task-recycle-race")
        mgr.leases["task-recycle-race"] = lease2
        r_mongo = svc.Running(
            spec=cfg.services["mongo"], gate_id="gate-m-race",
            log=self.tmp / "m.log", socket=lease2.sock_dir / "mongo.sock",
            uri="tcp://127.0.0.1:27017", container="c-m-race",
        )
        lease2.running["mongo"] = r_mongo
        mgr._jobs["gate-m-race"] = {"task": "task-recycle-race", "service": "mongo", "lease": lease2.lease_id, "container": "c-m-race"}
        with mock.patch.object(mgr, "_stop_one", side_effect=lambda r: stopped.append(r.gate_id)):
            recycled = mgr._recycle_poolables(lease2, config=cfg)
        self.assertEqual(recycled, [])
        self.assertEqual(stopped, ["gate-m-race"])
        self.assertEqual(mgr._warm_pool, {})

        # release_after_acceptance must stop poolables when _stopping is set.
        stopped.clear()
        lease2.running["mongo"] = r_mongo
        with mock.patch.object(mgr, "_stop_one", side_effect=lambda r: stopped.append(r.gate_id)):
            released = mgr.release_after_acceptance("task-recycle-race", config=cfg)
        self.assertEqual(released, [])
        self.assertEqual(stopped, ["gate-m-race"])
        self.assertEqual(mgr._warm_pool, {})


class TestCompanionOwnership(unittest.TestCase):
    def test_companion_sibling_helpers_and_exclusions(self) -> None:
        owns_svc = ["src/foo/foo.service.ts"]
        for allowed in (
            "src/foo/foo.service.ts",
            "src/foo/foo.service.helpers.ts",
            "src/foo/foo.service.types.ts",
            "src/foo/foo.service.policy.ts",
            "src/foo/foo.service.spec.ts",
            "src/foo/__tests__/foo.service.spec.ts",
            "src/foo/__tests__/foo.service.helpers.test.ts",
        ):
            self.assertTrue(wt.path_owned(allowed, owns_svc), f"expected allowed: {allowed}")

        for rejected in (
            "src/foo/foo.controller.ts",
            "src/foo/foo.module.ts",
            "src/foo/foo.service.controller.ts",
            "src/foo/foo.service.module.ts",
            "src/foo/foo.service.service.ts",
            "src/foo/sub/foo.service.helpers.ts",
            "src/bar/foo.service.helpers.ts",
            "src/foo/../bar/foo.service.helpers.ts",
            "src/foo/__tests__/sub/foo.service.spec.ts",
            "src/foo/__tests__/other.spec.ts",
        ):
            self.assertFalse(wt.path_owned(rejected, owns_svc), f"expected rejected: {rejected}")

        owns_asm = ["src/export/export-assembler.ts"]
        for allowed in (
            "src/export/export-assembler.helpers.ts",
            "src/export/export-assembler.byom.ts",
            "src/export/__tests__/export-assembler.spec.ts",
            "src/export/__tests__/export-assembler-edge.test.ts",
        ):
            self.assertTrue(wt.path_owned(allowed, owns_asm), f"expected allowed: {allowed}")

        for rejected in (
            "src/export/export-assembler.service.ts",
            "src/export/export-assembler.module.ts",
            "src/export/export-assembler.entity.ts",
            "src/export/export-assembler.adapter.ts",
            "src/export/export-assembler.resolver.ts",
            "src/export/export-assembler.gateway.ts",
            "src/export/export-assembler.byom.service.ts",
        ):
            self.assertFalse(wt.path_owned(rejected, owns_asm), f"expected rejected: {rejected}")

        # Stem length, index/main, extension and non-glob constraints
        self.assertFalse(wt.path_owned("src/ab.helpers.ts", ["src/ab.ts"]))
        self.assertFalse(wt.path_owned("src/index.helpers.ts", ["src/index.ts"]))
        self.assertFalse(wt.path_owned("src/main.helpers.py", ["src/main.py"]))
        self.assertFalse(wt.path_owned("src/foo.helpers.json", ["src/foo.json"]))
        self.assertFalse(wt.path_owned("src/foo.helpers.ts", ["src/foo.ts/"]))
        self.assertFalse(wt.path_owned("src/sub/__tests__/foo.spec.ts", ["src/sub/foo*.ts"]))
        self.assertTrue(wt.path_owned("src/foo.helpers.mts", ["src/foo.mts"]))
        self.assertFalse(wt.path_owned("src/foo.m.helpers.ts", ["src/foo.mts"]))
        self.assertTrue(wt.path_owned("foo.helpers.py", ["foo.py"]))
        self.assertTrue(wt.path_owned("__tests__/foo.test.py", ["foo.py"]))

    def test_guards_accept_companion_helpers_and_reject_sibling_roles(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-guard-6b-"))
        try:
            repo = tmp / "repo"
            wt.init_repo(repo)
            mod_dir = repo / "src" / "export"
            mod_dir.mkdir(parents=True)
            (mod_dir / "export-assembler.ts").write_text("export const x = 1;\n", encoding="utf-8")
            wt.commit_all(repo, "init")

            # Valid companion helper + __tests__ spec
            (mod_dir / "export-assembler.helpers.ts").write_text("export const h = 2;\n", encoding="utf-8")
            tests_dir = mod_dir / "__tests__"
            tests_dir.mkdir()
            (tests_dir / "export-assembler.spec.ts").write_text("it('ok', () => {});\n", encoding="utf-8")

            errs = guards.validate_worktree_edits(repo, owns=["src/export/export-assembler.ts"])
            self.assertEqual(errs, [])

            wt.commit_all(repo, "add companion helper")
            findings = guards.check_mechanical_methodology(
                repo,
                {"owns": ["src/export/export-assembler.ts"]},
                base_branch="HEAD~1",
            )
            self.assertEqual(findings, [])

            # Forbidden sibling role must still be rejected by guards
            (mod_dir / "export-assembler.service.ts").write_text("export class S {}\n", encoding="utf-8")
            errs_bad = guards.validate_worktree_edits(repo, owns=["src/export/export-assembler.ts"])
            self.assertTrue(any("modified unowned path" in e for e in errs_bad))
        finally:
            svc.rmtree_force(tmp)

    def test_companion_ownership_live_leases_case_folding_and_overlaps(self) -> None:
        owns_svc = ["src/foo/foo.service.ts"]
        for allowed in (
            "src/foo/foo.service.helpers.ts",
            "src/foo/__tests__/foo.service.spec.ts",
        ):
            self.assertTrue(wt.path_owned(allowed, owns_svc))
            self.assertTrue(tracking.path_matches(allowed, owns_svc))
            self.assertTrue(harness.path_matches(allowed, owns_svc))

        for rejected in (
            "src/foo/foo.service.Controller.ts",
            "src/foo/foo.service.Service.ts",
            "src/foo/foo.service.HELPERS.Service.ts",
            "src/foo/foo.service.MODULE.ts",
        ):
            self.assertFalse(wt.path_owned(rejected, owns_svc), f"wt allowed {rejected}")
            self.assertFalse(tracking.path_matches(rejected, owns_svc), f"tracking allowed {rejected}")
            self.assertFalse(harness.path_matches(rejected, owns_svc), f"harness allowed {rejected}")

        # Parallel conflict checks across waves._paths_overlap and tracking.paths_conflict.
        self.assertTrue(waves._paths_overlap("dir/foo.service.ts", "dir/foo.service.helpers.ts"))
        self.assertTrue(waves._paths_overlap("dir/foo.service.helpers.ts", "dir/foo.service.ts"))
        self.assertTrue(waves._paths_overlap("dir/foo.service.ts", "dir/__tests__/foo.service.spec.ts"))
        self.assertFalse(waves._paths_overlap("dir/foo.service.ts", "dir/foo.controller.ts"))
        self.assertFalse(waves._paths_overlap("dir/foo.service.ts", "dir/foo.service.Controller.ts"))

        self.assertTrue(tracking.paths_conflict("dir/foo.service.ts", "dir/foo.service.helpers.ts"))
        self.assertTrue(tracking.paths_conflict("dir/foo.service.helpers.ts", "dir/foo.service.ts"))
        self.assertTrue(tracking.paths_conflict("dir/foo.service.ts", "dir/__tests__/foo.service.spec.ts"))
        self.assertFalse(tracking.paths_conflict("dir/foo.service.ts", "dir/foo.controller.ts"))
        self.assertFalse(tracking.paths_conflict("dir/foo.service.ts", "dir/foo.service.Controller.ts"))

        # Live Tracking lease authorizes companion writes and rejects forbidden role casing.
        tmp = Path(tempfile.mkdtemp(prefix="jbi-live-comp-"))
        fleet = None
        try:
            repo = tmp / "repo"
            wt.init_repo(repo)
            (repo / "src" / "foo").mkdir(parents=True)
            (repo / "src" / "foo" / "foo.service.ts").write_text("export class FooService {}\n", encoding="utf-8")
            base = wt.commit_all(repo, "init")
            assert base
            fleet = tracking.Tracking(tmp / "fleet.db")
            fleet.create_task(
                task_id="T1", title="T1", owns=owns_svc,
                branch="jbi/T1", worktree=repo, base_commit=base,
            )
            fleet.dispatch("T1", session_id="s1", owns=owns_svc, branch="jbi/T1", worktree=repo)
            self.assertEqual(fleet.authorize_write("T1", "src/foo/foo.service.helpers.ts"),
                             "src/foo/foo.service.helpers.ts")
            self.assertEqual(fleet.authorize_write("T1", "src/foo/__tests__/foo.service.spec.ts"),
                             "src/foo/__tests__/foo.service.spec.ts")
            with self.assertRaises(tracking.LeaseError):
                fleet.authorize_write("T1", "src/foo/foo.service.Controller.ts")
        finally:
            if fleet is not None:
                fleet.close()
            svc.rmtree_force(tmp)


if __name__ == "__main__":
    unittest.main()
