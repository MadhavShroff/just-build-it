"""Sandbox lock-down and the on-demand services system (brief jbi-services, 2026-11-29).

T1  the Docker daemon socket is unreachable from agent bash and from acceptance.
T2  a HOME file outside the allowlist is unreadable; node and git still run.
T3  acceptance cannot reach a host loopback port that it was not granted.
T4  `.jbi/services.json` validation: a good file, a bad file, a cycle.
T5  the up/down lifecycle with a stub service: health wait, endpoint, stop on down, on task
    end and on resume; no orphan process.
T6  the agent reaches a granted service through the socket and helper, and cannot reach
    an ungranted one.
T7  a GATE refusal reaches the agent as a tool error.
T8  a snapshot uses the uncommitted worktree files and leaves the worktree, index and
    private Git untouched.
T9  child_env forwards no *_MONGO_URI from the host.

Every test uses temporary repositories, a stub service on an ephemeral port and a stub GATE
that runs the command as a local process group. No test reaches a production service.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness as H
from claude_mux_lite import sandbox
from jbi import agents, services as S

HAS_BWRAP = shutil.which("bwrap") is not None
STUB_SERVER = r'''
import os, socket, sys, threading
port = int(os.environ.get("PORT") or sys.argv[1])
banner = (os.environ.get("BANNER") or "stub").encode()
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", port)); s.listen(16)
print("stub listening", port, flush=True)
def serve(c):
    try:
        data = c.recv(1024)
        if data.startswith(b"GET "):
            body = banner + b"\n"
            c.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        else:
            c.sendall(banner + b":" + data)
    finally:
        c.close()
while True:
    c, _ = s.accept()
    threading.Thread(target=serve, args=(c,), daemon=True).start()
'''


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout


def make_repo(root: Path, services: dict | None = None) -> Path:
    repo = root / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.txt").write_text("committed\n")
    (repo / "server.py").write_text(STUB_SERVER)
    if services is not None:
        (repo / ".jbi").mkdir()
        (repo / ".jbi" / "services.json").write_text(json.dumps(services))
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    return repo


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def stub_services(port: int, *, ready: float = 20, extra: dict | None = None) -> dict:
    doc = {"version": 1, "idle_ttl_s": 600, "services": {
        "api": {"kind": "process", "start": "python3 -I server.py", "port": port,
                "env": {"BANNER": "api-ok"}, "health": {"kind": "http", "path": "/health"},
                "ready_timeout_s": ready, "memory_gb": 1, "cpus": 1}}}
    if extra:
        doc["services"].update(extra)
    return doc


class LocalGate(S.Gate):
    """A stub GATE: `run` starts the command as its own process group; `stop` kills it."""

    def __init__(self, refuse: str | None = None):
        super().__init__("gatectl-stub")
        self.refuse, self.jobs, self.calls = refuse, {}, []
        self._next = 9000

    def run(self, name, command, cap_gb, cpus):
        self.calls.append(("run", name, cap_gb, cpus))
        if self.refuse:
            raise S.ServiceError(f"GATE refused {name}: {self.refuse}")
        proc = subprocess.Popen(["/bin/sh", "-c", command], start_new_session=True,
                                stdin=subprocess.DEVNULL)
        self._next += 1
        self.jobs[str(self._next)] = proc
        return str(self._next)

    def stop(self, job):
        self.calls.append(("stop", job))
        proc = self.jobs.pop(str(job), None)
        if proc is None:
            return True, "no job id or name"
        # Like `gatectl stop`, answer DOWN only once no process of the job is left.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and group_alive(proc.pid):
                proc.poll()
                time.sleep(0.02)
            if not group_alive(proc.pid):
                break
        proc.wait(timeout=5)
        return not group_alive(proc.pid), "DOWN"

    def live_pids(self):
        return [p.pid for p in self.jobs.values() if p.poll() is None]


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-svc-test-"))
        # Every test owns its host deps record directory (fix1 F1a).
        from unittest import mock
        records = Path(tempfile.mkdtemp(prefix="jbi-deps-rec-"))
        self.addCleanup(lambda: shutil.rmtree(records, ignore_errors=True))
        patcher = mock.patch.dict(os.environ, {getattr(sandbox, "DEPS_RECORD_ENV", "JBI_DEPS_RECORD_DIR"): str(records)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.sockets = Path(tempfile.mkdtemp(prefix="jst-", dir="/tmp"))
        self.addCleanup(lambda: shutil.rmtree(self.sockets, ignore_errors=True))

    def home_fixture(self, name: str) -> Path:
        """A fixture dir under HOME (outside every allowlist entry), removed after the test."""
        home = Path(os.environ.get("HOME") or Path.home())
        path = home / f".jbi-fix1-{name}-{os.getpid()}-{os.urandom(3).hex()}"
        path.mkdir()
        self.addCleanup(lambda: shutil.rmtree(path, ignore_errors=True))
        return path

    def env(self, **values):
        from unittest import mock
        return mock.patch.dict(os.environ, values)

    def manager(self, gate=None, **kw):
        gate = gate or LocalGate()
        records: list[list[dict]] = []
        mgr = S.ServiceManager(self.tmp / "run", run_id="r-test", gate=gate, record=records.append,
                               socket_root=self.sockets, **kw)
        self.addCleanup(mgr.stop_all)
        return mgr, gate, records


def run_fenced(argv: list[str], timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, env=H.fence_env(), timeout=timeout,
                          stdin=subprocess.DEVNULL)


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class T1DockerSocket(Base):
    PROBE = ("import socket\nfor p in ('/var/run/docker.sock', '/run/docker.sock'):\n"
             "    s = socket.socket(socket.AF_UNIX)\n"
             "    try:\n        s.connect(p); print('REACHED', p)\n"
             "    except OSError as e:\n        print('BLOCKED', p, type(e).__name__)\n")

    def test_docker_socket_unreachable_from_agent_bash_and_acceptance(self):
        if not os.path.exists(os.path.realpath("/var/run/docker.sock")):
            self.skipTest("this host has no Docker socket")
        repo = make_repo(self.tmp)
        (repo / "probe.py").write_text(self.PROBE)
        with sandbox.LinuxSandbox(repo) as fence:
            agent = run_fenced(fence.argv("python3 -I probe.py"))
        acceptance = run_fenced(sandbox.acceptance_argv("python3 -I probe.py", repo))
        for label, result in (("agent", agent), ("acceptance", acceptance)):
            self.assertEqual(result.returncode, 0, f"{label}: {result.stderr}")
            self.assertNotIn("REACHED", result.stdout, label)
            self.assertEqual(result.stdout.count("BLOCKED"), 2, f"{label}: {result.stdout}")

    def test_user_bus_and_agent_sockets_are_hidden(self):
        repo = make_repo(self.tmp)
        uid = os.getuid()
        candidates = [p for p in (f"/run/user/{uid}/bus", f"/run/user/{uid}/keyring/ssh",
                                  "/run/tailscale/tailscaled.sock", "/run/dbus/system_bus_socket")
                      if os.path.exists(p)]
        if not candidates:
            self.skipTest("no runtime socket to probe")
        probe = ("import socket, sys\nfor p in sys.argv[1:]:\n    s = socket.socket(socket.AF_UNIX)\n"
                 "    try:\n        s.connect(p); print('REACHED', p)\n    except OSError:\n        print('BLOCKED', p)\n")
        (repo / "probe.py").write_text(probe)
        with sandbox.LinuxSandbox(repo) as fence:
            result = run_fenced(fence.argv("python3 -I probe.py " + " ".join(candidates)))
        self.assertNotIn("REACHED", result.stdout, result.stdout)


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class T2HomeAllowlist(Base):
    def test_home_file_outside_allowlist_is_unreadable_and_tools_run(self):
        home = Path(os.environ.get("HOME") or Path.home())
        secret = home / f".jbi-sandbox-probe-{os.getpid()}.env"
        secret.write_text("TOKEN=must-not-leak\n")
        self.addCleanup(lambda: secret.unlink(missing_ok=True))
        repo = make_repo(self.tmp)
        command = (f"cat {secret} || echo HIDDEN; git --version; "
                   "node -e 'console.log(6*7)' || echo NO_NODE")
        with sandbox.LinuxSandbox(repo) as fence:
            agent = run_fenced(fence.argv(command))
        acceptance = run_fenced(sandbox.acceptance_argv(command, repo))
        for label, result in (("agent", agent), ("acceptance", acceptance)):
            self.assertNotIn("must-not-leak", result.stdout + result.stderr, label)
            self.assertIn("HIDDEN", result.stdout, label)
            self.assertIn("git version", result.stdout, label)
            if shutil.which("node"):
                self.assertIn("42", result.stdout, f"{label}: {result.stdout} {result.stderr}")

    def test_linked_dependencies_resolve_without_exposing_the_source_root(self):
        # The HOST linker makes the links and its record; the fence binds only that record.
        from jbi import worktrees as wt
        source = self.home_fixture("deps-src")
        (source / "node_modules" / "leftpad").mkdir(parents=True)
        (source / "node_modules" / "leftpad" / "index.js").write_text("module.exports = 'pad-ok'\n")
        (source / ".env").write_text("TOKEN=source-root-secret\n")
        repo = make_repo(self.tmp)
        (repo / ".gitignore").write_text("node_modules/\n")
        git(repo, "add", ".gitignore")
        git(repo, "commit", "-q", "-m", "ignore")
        with self.env(JBI_DEPS_SOURCE=str(source)):
            self.assertEqual(wt.link_ignored_deps(repo, repo), ["node_modules"])
        command = (f"node -e \"console.log(require('leftpad'))\" || cat node_modules/leftpad/index.js; "
                   f"cat {source}/.env || echo ROOT_HIDDEN")
        with sandbox.LinuxSandbox(repo) as fence:
            result = run_fenced(fence.argv(command))
        self.assertIn("pad-ok", result.stdout, result.stdout + result.stderr)
        self.assertIn("ROOT_HIDDEN", result.stdout)
        self.assertNotIn("source-root-secret", result.stdout)

    def test_allowlist_is_config_and_never_reopens_a_mask(self):
        allow = sandbox.home_allow_list(["custom/tools", ".ssh", "../etc", "/abs", ".secrets/x"],
                                        environ={sandbox.HOME_ALLOW_ENV: "envtool:.claude"})
        self.assertIn(".nvm", allow)
        self.assertIn("custom/tools", allow)
        self.assertIn("envtool", allow)
        for bad in (".ssh", "../etc", "/abs", ".secrets/x", ".claude"):
            self.assertNotIn(bad, allow)
        args = sandbox.home_fence_args(Path("/nonexistent-home"), allow)
        self.assertEqual(args[:2], ["--tmpfs", "/nonexistent-home"])


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class T3AcceptanceLoopback(Base):
    def test_acceptance_cannot_reach_an_ungranted_host_port(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(4)
        port = listener.getsockname()[1]
        self.addCleanup(listener.close)
        accepted: list[bool] = []

        def accept():
            listener.settimeout(8)
            try:
                c, _ = listener.accept()
                accepted.append(True)
                c.close()
            except OSError:
                pass
        thread = threading.Thread(target=accept, daemon=True)
        thread.start()
        repo = make_repo(self.tmp)
        probe = (f"import socket\ns = socket.socket()\ns.settimeout(3)\n"
                 f"try:\n    s.connect(('127.0.0.1', {port})); print('REACHED')\n"
                 f"except OSError as e:\n    print('BLOCKED', type(e).__name__)\n")
        (repo / "probe.py").write_text(probe)
        result = run_fenced(sandbox.acceptance_argv("python3 -I probe.py", repo))
        thread.join(timeout=10)
        self.assertIn("BLOCKED", result.stdout, result.stdout + result.stderr)
        self.assertEqual(accepted, [])


class T4ConfigValidation(unittest.TestCase):
    GOOD = {"version": 1, "sandbox": {"home_allow": [".deno"]}, "services": {
        "db": {"kind": "container", "image": "mongo:7", "port": 27017, "memory_gb": 2, "cpus": 1,
               "args": ["--replSet", "rs0"], "data_dir": "/data/db",
               "health": {"kind": "cmd", "command": "true"}, "uri": "mongodb://{{host}}:{{port}}/?directConnection=true"},
        "api": {"kind": "process", "build": ["true"], "start": "python3 -I server.py", "port": 8080,
                "env": {"DB_URI": "{{db.uri}}"}, "depends_on": ["db"],
                "health": {"kind": "http", "path": "/health"}}}}

    def test_good_file_parses_with_dependency_order(self):
        config = S.parse_config(json.loads(json.dumps(self.GOOD)))
        self.assertEqual(config.order(["api"]), ["db", "api"])
        self.assertEqual(config.home_allow, (".deno",))
        self.assertEqual(config.services["db"].data_dir, "/data/db")

    def test_bad_files_fail_loudly_with_the_field(self):
        cases = [
            ({"services": {}}, "services must be a non-empty object"),
            ({"services": {"Bad": {"kind": "process", "start": "x", "port": 1}}}, "service name"),
            ({"services": {"a": {"kind": "vm", "port": 1}}}, "kind must be one of"),
            ({"services": {"a": {"kind": "process", "port": 1}}}, "start is required"),
            ({"services": {"a": {"kind": "process", "start": "x", "port": 0}}}, "port must be"),
            ({"services": {"a": {"kind": "process", "start": "x", "port": 1, "memory_gb": 999}}}, "memory_gb"),
            ({"services": {"a": {"kind": "process", "start": "x", "port": 1, "env": {"X": "{{b.uri}}"}},
                           "b": {"kind": "process", "start": "y", "port": 2}}}, "does not list 'b'"),
            ({"services": {"a": {"kind": "container", "image": "x; rm -rf /", "port": 1}}}, "image"),
            ({"services": {"a": {"kind": "process", "start": "x", "port": 1, "surprise": 1}}}, "unknown field"),
            ({"services": {"a": {"kind": "process", "start": "x", "port": 1}}, "sandbox": {"home_allow": ["/etc"]}},
             "HOME-relative"),
            # Commit f69c479 allows container->container depends_on and rejects container->process depends_on.
            ({"services": {"db": {"kind": "container", "image": "mongo:7", "port": 27017, "depends_on": ["b"]},
                           "b": {"kind": "process", "start": "y", "port": 2}}}, "cannot depend on process service"),
            # fix1 L3: a cmd health check on a process service fails at load.
            ({"services": {"a": {"kind": "process", "start": "x", "port": 1,
                                 "health": {"kind": "cmd", "command": "true"}}}}, "cmd health check runs only inside"),
        ]
        for doc, needle in cases:
            with self.subTest(needle=needle):
                with self.assertRaises(S.ServicesConfigError) as caught:
                    S.parse_config(doc)
                self.assertIn(needle, str(caught.exception))

    def test_a_dependency_cycle_fails(self):
        doc = {"services": {
            "a": {"kind": "process", "start": "x", "port": 1, "depends_on": ["b"]},
            "b": {"kind": "process", "start": "y", "port": 2, "depends_on": ["a"]}}}
        with self.assertRaises(S.ServicesConfigError) as caught:
            S.parse_config(doc)
        self.assertIn("cycle", str(caught.exception))

    def test_load_config_and_task_lists(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self.assertIsNone(S.load_config(repo))
            with self.assertRaises(S.ServicesConfigError):
                S.validate_task_services(None, {"t1": {"services": ["db"]}})
            (repo / ".jbi").mkdir()
            (repo / ".jbi" / "services.json").write_text("{not json")
            with self.assertRaises(S.ServicesConfigError) as caught:
                S.load_config(repo)
            self.assertIn(".jbi/services.json", str(caught.exception))
            (repo / ".jbi" / "services.json").write_text(json.dumps(self.GOOD))
            config = S.load_config(repo)
            S.validate_task_services(config, {"t1": {"services": ["api"]}, "t2": {}})
            with self.assertRaises(S.ServicesConfigError):
                S.validate_task_services(config, {"t1": {"services": ["nope"]}})

    def test_the_dag_loader_keeps_task_services(self):
        from jbi import dag_loader
        dag = {"project": "p", "nodes": [{"id": "T1", "title": "t", "goal": "g", "deps": [],
                                          "acceptance": "true", "services": ["api"]}]}
        plan = dag_loader.load(json.dumps(dag))
        self.assertEqual(plan["tasks"]["T1"]["services"], ["api"])


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class T5Lifecycle(Base):
    def test_up_waits_for_health_returns_endpoint_and_down_stops_it(self):
        port = free_port()
        repo = make_repo(self.tmp, stub_services(port))
        config = S.load_config(repo)
        mgr, gate, records = self.manager()
        lease = mgr.up("t1", ["api"], "worktree", config=config, worktree=repo)
        endpoint = lease.endpoints()["api"]
        self.assertEqual(endpoint["port"], port)
        self.assertEqual(endpoint["uri"], f"tcp://127.0.0.1:{port}")
        reply = S._connect(lease.sock_dir / "api.sock", b"GET /health HTTP/1.0\r\n\r\n", 5)
        self.assertTrue(reply and reply.startswith(b"HTTP/1.0 200"), reply)
        self.assertEqual(records[-1][0]["service"], "api")
        pids = gate.live_pids()
        self.assertEqual(len(pids), 1)
        self.assertEqual(mgr.gate_ids(), [records[-1][0]["id"]])
        self.assertEqual(mgr.down("t1", ["api"]), ["api"])
        self.assertFalse(group_alive(pids[0]))
        self.assertEqual(mgr.gate_ids(), [])
        self.assertEqual(records[-1], [])
        self.assertFalse(lease.sock_dir.exists())

    def test_a_pinned_lease_keeps_its_socket_path_across_down_and_up(self):
        port = free_port()
        repo = make_repo(self.tmp, stub_services(port))
        config = S.load_config(repo)
        mgr, gate, _ = self.manager()
        pinned = mgr.pin("t1")
        lease = mgr.up("t1", ["api"], "worktree", config=config, worktree=repo)
        self.assertEqual(lease.sock_dir, pinned)
        mgr.down("t1", ["api"])
        self.assertTrue(pinned.is_dir())
        self.assertEqual(json.loads((pinned / "manifest.json").read_text())["services"], {})
        again = mgr.up("t1", ["api"], "worktree", config=config, worktree=repo)
        self.assertEqual(again.sock_dir, pinned)
        self.assertTrue(S._connect(pinned / "api.sock") is not None)
        mgr.end_task("t1")
        self.assertFalse(pinned.exists())
        self.assertEqual(gate.live_pids(), [])

    def test_task_end_and_run_stop_leave_no_process(self):
        port = free_port()
        repo = make_repo(self.tmp, stub_services(port))
        config = S.load_config(repo)
        mgr, gate, _records = self.manager()
        mgr.up("t1", ["api"], "worktree", config=config, worktree=repo)
        first = gate.live_pids()
        mgr.end_task("t1")
        self.assertFalse(any(group_alive(p) for p in first))
        mgr.up("t2", ["api"], "worktree", config=config, worktree=repo)
        second = gate.live_pids()
        mgr.stop_all()
        self.assertFalse(any(group_alive(p) for p in second))
        self.assertEqual(mgr.gate_ids(), [])
        with self.assertRaises(S.ServiceError):
            mgr.up("t3", ["api"], "worktree", config=config, worktree=repo)

    def test_a_service_that_never_listens_fails_with_its_log_and_stops(self):
        port = free_port()
        doc = stub_services(port, ready=2)
        doc["services"]["api"]["start"] = "python3 -I -c \"print('boot failed', flush=True)\""
        repo = make_repo(self.tmp, doc)
        mgr, gate, _ = self.manager()
        with self.assertRaises(S.ServiceError) as caught:
            mgr.up("t1", ["api"], "worktree", config=S.load_config(repo), worktree=repo)
        self.assertIn("boot failed", str(caught.exception))
        self.assertEqual(gate.live_pids(), [])
        self.assertEqual(mgr.gate_ids(), [])

    def test_resume_stops_recorded_gate_jobs_through_gatectl(self):
        from jbi import cli, protocol, resume
        from jbi.store import Changes, Store
        run_dir = self.tmp / "resumed"
        run_dir.mkdir()
        store = Store(run_dir / "run.db", protocol.initial_state("r-res", "now", name="n", mode="existing",
                                                                 target=str(self.tmp), max_sessions=1,
                                                                 lanes=1, tmux="t"))
        self.addCleanup(store.close)
        # The supervisor records each live service job id under /gate_jobs.
        mgr = S.ServiceManager(run_dir, run_id="r-res", gate=LocalGate(),
                               record=lambda jobs: store.commit("services.gate", Changes().set(
                                   "gate_jobs", [j["id"] for j in jobs]), {}), socket_root=self.sockets)
        port = free_port()
        repo = make_repo(self.tmp, stub_services(port))
        mgr.up("t1", ["api"], "worktree", config=S.load_config(repo), worktree=repo)
        gid = mgr.gate_ids()[0]
        self.assertEqual(store.read("/gate_jobs"), [gid])
        pids = mgr.gate.live_pids()
        # The run dies here: no stop_all. Resume must stop the job through gatectl.
        log = self.tmp / "gatectl.log"
        stub = self.tmp / "gatectl"
        stub.write_text(f"#!/bin/sh\necho \"$@\" >> {log}\nexit 0\n")
        stub.chmod(0o755)
        docker = self.tmp / "docker"
        docker.write_text("#!/bin/sh\nexit 0\n")
        docker.chmod(0o755)
        original = resume.orphaned

        def orphaned(*args, **kwargs):
            kwargs.update(gatectl_path=str(stub), docker_path=str(docker))
            report = original(*args, **kwargs)
            for job in report.gate_jobs_stopped:
                mgr.gate.stop(job)               # the stub gatectl answered DOWN; end the stub job
            return report
        import types
        cli._reclaim_orphans_on_resume(store, types.SimpleNamespace(orphaned=orphaned,
                                                                     write_resume_record=resume.write_resume_record))
        self.assertIn(f"stop {gid}", log.read_text())
        self.assertFalse(any(group_alive(p) for p in pids))
        self.assertEqual(store.read("/gate_jobs"), [])
        record = json.loads((run_dir / "resume-record.json").read_text())
        self.assertEqual(record["gate_jobs_stopped"], [gid])


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class T5SupervisorAcceptance(Base):
    def test_acceptance_starts_the_task_services_from_the_commit_and_stops_them(self):
        from jbi import protocol, supervisor, waves, worktrees as wt
        from jbi.store import Store
        port = free_port()
        repo = make_repo(self.tmp, stub_services(port))
        (repo / "check.py").write_text(
            "import os, socket\nport = int(os.environ['JBI_SVC_API_PORT'])\n"
            "s = socket.create_connection(('127.0.0.1', port), 5); s.sendall(b'GET / HTTP/1.0\\r\\n\\r\\n')\n"
            "body = s.recv(200); print(body)\nassert b'committed-build' in body, body\n")
        doc = stub_services(port)
        doc["services"]["api"]["build"] = ["cat src/app.txt > banner.txt"]
        doc["services"]["api"]["start"] = "env BANNER=\"$(cat banner.txt)\" python3 -I server.py"
        (repo / ".jbi" / "services.json").write_text(json.dumps(doc))
        (repo / "src" / "app.txt").write_text("committed-build")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "services")
        run_dir = self.tmp / "run"
        run_dir.mkdir()
        tasks = [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src"],
                  "acceptance": "python3 -I check.py", "services": ["api"]}]
        state = protocol.initial_state("r-acc", "now", name="demo", mode="existing", target=str(repo),
                                       max_sessions=1, lanes=1, tmux="")
        state["plan"] = waves.compile_plan(tasks, 1)
        store = Store(run_dir / "run.db", state)
        self.addCleanup(store.close)

        class Hooks:
            def __getattr__(self, _name):
                return lambda *a, **k: None
        sup = supervisor.Supervisor(store, Hooks(), run_dir, repo, use_tmux=False)
        gate = LocalGate()
        sup.services.gate = gate
        sup.services.socket_root = self.sockets
        self.addCleanup(sup.services.stop_all)
        sup.load_services_config()
        self.assertEqual(store.read("/plan/tasks/T1/services"), ["api"])
        worktree = wt.create_worktree(repo, "T1", "main", run_dir / "worktrees")
        # The agent left a lease running on its uncommitted edit; acceptance must not reuse it.
        (worktree / "src" / "app.txt").write_text("agent-uncommitted")
        sup.services.up("T1", ["api"], "worktree", config=sup.services_config, worktree=worktree)
        agent_pids = gate.live_pids()
        wt.discard_changes(worktree)
        ok, detail = sup._run_acceptance_command(store.read("/plan/tasks/T1"), worktree)
        self.assertTrue(ok, detail)
        self.assertIn("committed-build", detail)
        self.assertFalse(any(group_alive(p) for p in agent_pids))
        self.assertEqual(gate.live_pids(), [])
        self.assertEqual(sup.services.gate_ids(), [])
        self.assertEqual(store.read("/gate_jobs"), [])
        runs = [c for c in gate.calls if c[0] == "run"]
        self.assertEqual(len(runs), 2)

    def test_a_bad_services_file_fails_the_run_start(self):
        from jbi import protocol, supervisor, waves
        from jbi.store import Store
        repo = make_repo(self.tmp, {"version": 1, "services": {"api": {"kind": "process", "port": 1}}})
        run_dir = self.tmp / "run"
        run_dir.mkdir()
        state = protocol.initial_state("r-bad", "now", name="demo", mode="existing", target=str(repo),
                                       max_sessions=1, lanes=1, tmux="")
        state["plan"] = waves.compile_plan([{"id": "T1", "title": "T1", "goal": "G", "deps": [],
                                             "acceptance": "true"}], 1)
        store = Store(run_dir / "run.db", state)
        self.addCleanup(store.close)

        class Hooks:
            def __getattr__(self, _name):
                return lambda *a, **k: None
        sup = supervisor.Supervisor(store, Hooks(), run_dir, repo, use_tmux=False)
        with self.assertRaises(S.ServicesConfigError) as caught:
            sup.load_services_config()
        self.assertIn("start is required", str(caught.exception))


class T5SupervisorRecord(Base):
    def test_the_supervisor_records_gate_ids_in_state(self):
        from jbi import protocol, supervisor
        from jbi.store import Store
        run_dir = self.tmp / "sup"
        run_dir.mkdir()
        store = Store(run_dir / "run.db", protocol.initial_state("r-sup", "now", name="n", mode="existing",
                                                                 target=str(self.tmp), max_sessions=1, lanes=1,
                                                                 tmux="t"))
        self.addCleanup(store.close)
        sup = supervisor.Supervisor.__new__(supervisor.Supervisor)
        sup.store = store
        sup._record_gate_jobs([{"id": "71", "task": "t1", "service": "api", "lease": "l", "container": None}])
        self.assertEqual(store.read("/gate_jobs"), ["71"])
        self.assertEqual(store.read("/service_jobs")[0]["service"], "api")
        sup._record_gate_jobs([])
        self.assertEqual(store.read("/gate_jobs"), [])


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class T6AgentReach(Base):
    def test_agent_bash_reaches_a_granted_service_and_not_an_ungranted_one(self):
        granted_port, other_port = free_port(), free_port()
        doc = stub_services(granted_port)
        repo = make_repo(self.tmp, doc)
        config = S.load_config(repo)
        mgr, _gate, _ = self.manager()
        lease = mgr.up("t1", ["api"], "worktree", config=config, worktree=repo)
        # An ungranted service on the host loopback: the fence must not reach it.
        host = socket.socket()
        host.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        host.bind(("127.0.0.1", other_port))
        host.listen(4)
        self.addCleanup(host.close)
        probe = ("import socket, sys\nfor port in map(int, sys.argv[1:]):\n    s = socket.socket(); s.settimeout(3)\n"
                 "    try:\n        s.connect(('127.0.0.1', port)); s.sendall(b'ping'); print(port, s.recv(64))\n"
                 "    except OSError as e:\n        print(port, 'BLOCKED', type(e).__name__)\n")
        work = self.tmp / "agent"
        shutil.copytree(repo, work, symlinks=True)
        (work / "probe.py").write_text(probe)
        guard = H.BashGuard(work, ("probe.py",))
        self.assertIsNone(guard.check("jbi-svc-port api"))      # the agent's own command passes the fence
        command = f"jbi-svc-port api && python3 -I probe.py {granted_port} {other_port}"
        with sandbox.LinuxSandbox(work, services_dir=lease.sock_dir) as fence:
            result = run_fenced(fence.argv(command))
        self.assertIn(f"{granted_port} b'api-ok:ping'", result.stdout, result.stdout + result.stderr)
        self.assertIn(f"{other_port} BLOCKED", result.stdout)
        # Without the lease the same fence reaches nothing.
        with sandbox.LinuxSandbox(work) as fence:
            bare = run_fenced(fence.argv(f"python3 -I probe.py {granted_port}"))
        self.assertIn(f"{granted_port} BLOCKED", bare.stdout)

    def test_the_channel_refuses_an_ungranted_service(self):
        port = free_port()
        doc = stub_services(port, extra={"other": {"kind": "process", "start": "python3 -I server.py",
                                                    "port": free_port()}})
        repo = make_repo(self.tmp, doc)
        config = S.load_config(repo)
        mgr, gate, _ = self.manager()
        channel = S.ControlServer(mgr, "t1", self.sockets / "ctl.sock", config=config, worktree=repo,
                                  allowed=["api"])
        self.addCleanup(channel.close)
        with self.assertRaises(S.ServiceError) as caught:
            S.call_control(channel.path, {"action": "up", "names": ["other"]})
        self.assertIn("not granted", str(caught.exception))
        self.assertEqual(gate.calls, [])

    def test_acceptance_gets_only_the_granted_endpoints(self):
        port = free_port()
        repo = make_repo(self.tmp, stub_services(port))
        config = S.load_config(repo)
        mgr, _gate, _ = self.manager()
        lease = mgr.up("t1", ["api"], "worktree", config=config, worktree=repo)
        (repo / "check.py").write_text(
            "import os, socket\nport = int(os.environ['JBI_SVC_API_PORT'])\n"
            "s = socket.create_connection(('127.0.0.1', port), 3); s.sendall(b'GET / HTTP/1.0\\r\\n\\r\\n')\n"
            "print(s.recv(64)); print(sorted(k for k in os.environ if k.endswith(('_MONGO_URI', '_REDIS_URL'))))\n")
        env = agents.child_env(None, {**os.environ, "PROD_MONGO_URI": "mongodb://127.0.0.1:1/x"}, extra=lease.env())
        result = subprocess.run(sandbox.acceptance_argv("python3 -I check.py", repo, services_dir=lease.sock_dir),
                                capture_output=True, text=True, env=env, timeout=60)
        self.assertIn("200 OK", result.stdout, result.stdout + result.stderr)
        self.assertIn("[]", result.stdout)


class T7GateRefusal(Base):
    def test_a_gate_refusal_is_a_tool_error_for_the_agent(self):
        port = free_port()
        repo = make_repo(self.tmp, stub_services(port))
        config = S.load_config(repo)
        mgr, gate, _ = self.manager(gate=LocalGate(refuse="rejected: MemAvailable 3.1G < cap 1G + margin 4G"))
        channel = S.ControlServer(mgr, "t1", self.sockets / "ctl.sock", config=config, worktree=repo,
                                  allowed=["api"])
        self.addCleanup(channel.close)

        class Tracking:
            def authorize_write(self, *a, **k):
                return None
        lite = H.LiteHarness(workdir=repo, model="m", task_id="t1", tracking=Tracking(), owns=("src",),
                             transport=lambda p: {}, services_channel=channel.path)
        self.addCleanup(lambda: lite._finish(H.HarnessResult()))
        block = {"type": "tool_use", "id": "u1", "name": "services",
                 "input": {"action": "up", "names": ["api"]}}
        out = lite._tool_result(block, time.monotonic() + 60)
        self.assertTrue(out.get("is_error"))
        self.assertIn("GATE refused", out["content"])
        self.assertIn("MemAvailable", out["content"])
        self.assertEqual(gate.calls[0][0], "run")
        self.assertEqual(mgr.gate_ids(), [])

    def test_a_start_of_the_agent_waits_for_room_in_gate(self):
        port = free_port()
        repo = make_repo(self.tmp, stub_services(port))
        mgr, gate, _ = self.manager(gate=LocalGate(refuse="rejected: cap 12G exceeds free budget 9G (committed 107G of 117G)"))
        channel = S.ControlServer(mgr, "t1", self.sockets / "ctl.sock", config=S.load_config(repo), worktree=repo,
                                  allowed=["api"])
        channel.gate_retry_s = 0.05
        self.addCleanup(channel.close)
        beats = []

        def beat(message):
            beats.append(message)
            if "waiting for GATE capacity" in message and len([b for b in beats if "waiting" in b]) == 2:
                gate.refuse = None
        lite = H.LiteHarness(workdir=repo, model="m", task_id="t1", tracking=None, owns=("src",),
                             transport=lambda p: {}, services_channel=channel.path, on_progress=beat)
        self.addCleanup(lambda: lite._finish(H.HarnessResult()))
        out = lite._tool_result({"type": "tool_use", "id": "u1", "name": "services",
                                 "input": {"action": "up", "names": ["api"]}}, time.monotonic() + 1200)
        self.assertFalse(out.get("is_error"), out["content"])
        self.assertIn("api", out["content"])
        gate.refuse = "rejected: unknown image"
        with self.assertRaises(S.ServiceError):         # a refusal for another reason returns at once
            mgr.down("t1", None)
            S.call_control(channel.path, {"action": "up", "names": ["api"], "gate_wait_s": 900})

    def test_a_start_that_does_not_fit_as_a_whole_starts_nothing(self):
        # 2026-12-27: three tasks took GATE memory from each other for 30 minutes, one service at a time.
        ports = [free_port(), free_port()]
        doc = stub_services(ports[0], extra={"other": {"kind": "process", "start": "python3 -I server.py", "port": ports[1]}})
        repo = make_repo(self.tmp, doc)
        config = S.load_config(repo)
        size = {n: config.services[n].memory_gb for n in ("api", "other")}
        budget = sum(size.values())

        def gate():
            stub = LocalGate()
            stub.free = lambda: (budget - used[0], 10.0)
            return stub
        used = [size["other"]]
        with mock.patch.dict(os.environ, {"JBI_SERVICE_STARTS_DIR": str(self.tmp / "starts")}):
            one, gate_one, _ = self.manager(gate=gate())
            two, gate_two, _ = self.manager(gate=gate())
        two.run_id = "r-two"
        with self.assertRaises(S.ServiceError) as caught:
            with one.room("t1", ["api", "other"], config=config):
                self.fail("the start must not begin")
        self.assertTrue(S.gate_is_full(str(caught.exception)))
        self.assertEqual(gate_one.calls, [])
        used[0] = 0
        with one.room("t1", ["api", "other"], config=config):
            # The other run sees the room that t1 holds, and it also starts nothing.
            with self.assertRaises(S.ServiceError):
                with two.room("t2", ["api"], config=config):
                    self.fail("t2 must wait")
            one.up("t1", ["api"], "worktree", config=config, worktree=repo)
            held = json.loads(next((self.tmp / "starts").glob("*.json")).read_text())
            self.assertEqual(held["gb"], size["other"])     # GATE itself counts `api` now
        with two.room("t2", ["api"], config=config):
            pass
        self.assertEqual(list((self.tmp / "starts").glob("*.json")), [])

    def test_the_start_that_waits_longest_gets_the_next_room(self):
        # 2026-12-28: smaller starts took each free part, and D06-B4h was refused about 240 times in one day.
        ports = [free_port(), free_port()]
        doc = stub_services(ports[0], extra={"other": {"kind": "process", "start": "python3 -I server.py", "port": ports[1]}})
        config = S.load_config(make_repo(self.tmp, doc))
        small = config.services["api"].memory_gb
        big = small + config.services["other"].memory_gb
        free, jbi = [small], [big]

        def gate():
            stub = LocalGate()
            stub.free, stub.held_by_jbi = lambda: (free[0], 10.0), lambda: jbi[0]
            return stub
        with mock.patch.dict(os.environ, {"JBI_SERVICE_STARTS_DIR": str(self.tmp / "starts")}):
            one, _, _ = self.manager(gate=gate())
            two, _, _ = self.manager(gate=gate())
        two.run_id = "r-two"

        def starts(mgr, task, names):
            try:
                with mgr.room(task, names, config=config):
                    return True
            except S.ServiceError as error:
                self.assertTrue(S.gate_is_full(str(error)), str(error))
                return False
        self.assertFalse(starts(one, "big", ["api", "other"]))
        self.assertTrue(starts(two, "small", ["api"]))          # a short wait holds nothing back
        (turn,) = (self.tmp / "starts").glob("*.wait")
        waited = {**json.loads(turn.read_text()), "since": time.time() - S.TURN_AFTER_S - 1}
        turn.write_text(json.dumps(waited))
        self.assertFalse(starts(two, "small", ["api"]))         # now the free part is kept for the first one
        self.assertFalse(starts(one, "big", ["api", "other"]))  # it asks again and keeps its place
        self.assertEqual(json.loads(turn.read_text())["since"], waited["since"])
        jbi[0] = 0                                              # no end of a JBI service can give it enough
        self.assertTrue(starts(two, "small", ["api"]))
        jbi[0], late = big, time.time() - S.TURN_LIVE_S - 1
        os.utime(turn, (late, late))                            # it does not ask any more
        self.assertTrue(starts(two, "small", ["api"]))
        free[0] = big
        self.assertTrue(starts(one, "big", ["api", "other"]))
        self.assertEqual(list((self.tmp / "starts").glob("*.wait")), [])

    def test_a_rebuild_keeps_the_room_and_a_refused_start_keeps_its_place(self):
        # 2026-12-28: D06-B4h stopped its servers for the acceptance and other tasks took their 18 GB.
        repo = make_repo(self.tmp, stub_services(free_port()))
        config = S.load_config(repo)
        size = config.services["api"].memory_gb
        gate_one, gate_two = LocalGate(), LocalGate()
        free = lambda: (float(size - size * len(gate_one.jobs)), 10.0)  # the budget holds one `api`
        gate_one.free = gate_two.free = free
        gate_one.held_by_jbi = gate_two.held_by_jbi = lambda: float(size * len(gate_one.jobs))
        with mock.patch.dict(os.environ, {"JBI_SERVICE_STARTS_DIR": str(self.tmp / "starts")}):
            one, _, _ = self.manager(gate=gate_one)
            two, _, _ = self.manager(gate=gate_two)
        two.run_id = "r-two"
        with one.room("t1", ["api"], config=config):
            one.up("t1", ["api"], "worktree", config=config, worktree=repo)
        with one.room("t1", ["api"], config=config, rebuild=True):
            one.stop_code_backed("t1", config=config)
            self.assertEqual(free()[0], size)                   # GATE itself has the room now
            with self.assertRaises(S.ServiceError):
                with two.room("t2", ["api"], config=config):
                    self.fail("the room belongs to the rebuild")
            one.up("t1", ["api"], "worktree", config=config, worktree=repo)
        one.end_task("t1")
        (turn,) = (self.tmp / "starts").glob("*t2.wait")
        since = json.loads(turn.read_text())["since"]
        with self.assertRaises(S.ServiceError):
            with two.room("t2", ["api"], config=config):
                raise S.ServiceError("GATE refused api: not enough free memory")
        self.assertEqual(json.loads(turn.read_text())["since"], since)
        with two.room("t2", ["api"], config=config):
            pass
        self.assertFalse(turn.exists())

    def test_the_memory_of_a_late_server_is_held_in_gate_during_the_build(self):
        # 2026-12-29: CI took the 12 GB of `ui-prod` while the backend of D06-B4h was built, four times in one day.
        ports = [free_port(), free_port()]
        doc = stub_services(ports[0], extra={"late": {"kind": "process", "start": "python3 -I server.py", "port": ports[1],
                                                      "depends_on": ["api"], "memory_gb": 4, "cpus": 1}})
        repo = make_repo(self.tmp, doc)
        config = S.load_config(repo)
        gate = LocalGate()
        caps, real_run = {}, gate.run

        def run(name, command, cap_gb, cpus):
            if cap_gb > gate.free()[0]:
                raise S.ServiceError(f"GATE refused {name}: rejected: cap {cap_gb:g}G exceeds free budget")
            gid = real_run(name, command, cap_gb, cpus)
            caps[gid] = cap_gb
            return gid
        gate.free = lambda: (5.0 - sum(caps[j] for j in gate.jobs), 10.0)      # exactly `api` and `late`
        gate.run, gate.held_by_jbi = run, lambda: 0.0

        def ci_asks():
            with self.assertRaises(S.ServiceError):
                run("ci-train", "true", 2, 1)
        with mock.patch.dict(os.environ, {"JBI_SERVICE_STARTS_DIR": str(self.tmp / "starts")}):
            mgr, _, _ = self.manager(gate=gate)
        for rebuild in (False, True):
            with mgr.room("t1", ["api", "late"], config=config, rebuild=rebuild):
                if rebuild:
                    mgr.stop_code_backed("t1", config=config)
                mgr.up("t1", ["api"], "worktree", config=config, worktree=repo)
                ci_asks()                                                      # the build of `api` is over; `late` is next
                mgr.up("t1", ["late"], "worktree", config=config, worktree=repo)
            self.assertEqual(sorted(j["service"] for j in mgr.jobs()), ["api", "late"])
        mgr.end_task("t1")
        with self.assertRaises(RuntimeError):
            with mgr.room("t1", ["api", "late"], config=config):
                raise RuntimeError("the start failed")
        self.assertEqual((mgr.jobs(), dict(gate.jobs)), ([], {}))             # no hold stays behind
        with mgr.room("t1", ["api", "late"], config=config):
            self.assertEqual([j["service"] for j in mgr.jobs()], ["late-hold"])
            mgr.stop_all()                                                     # a stop during the start
            self.assertEqual((mgr.jobs(), dict(gate.jobs)), ([], {}))

    def test_the_real_gate_seam_reads_a_409_as_a_refusal(self):
        stub = self.tmp / "gatectl"
        stub.write_text("#!/bin/sh\necho '{\"id\": null, \"message\": \"rejected: cpus over budget\"}'\nexit 22\n")
        stub.chmod(0o755)
        with self.assertRaises(S.ServiceError) as caught:
            S.Gate(str(stub)).run("jbi-svc-x", "true", 1, 1)
        self.assertIn("rejected: cpus over budget", str(caught.exception))

    def test_services_tool_is_listed_and_heartbeats_reach_progress(self):
        names = [t["name"] for t in H.TOOLS]
        self.assertEqual(names[-1], "services")
        self.assertIn("seven tools", H.SYSTEM_RULES)
        server = self.sockets / "beat.sock"
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(str(server))
        listener.listen(1)
        self.addCleanup(listener.close)

        def serve():
            conn, _ = listener.accept()
            conn.recv(4096)
            for i in range(3):
                conn.sendall(json.dumps({"beat": f"build {i}"}).encode() + b"\n")
                time.sleep(0.05)
            conn.sendall(json.dumps({"result": {"endpoints": {}}}).encode() + b"\n")
            conn.close()
        threading.Thread(target=serve, daemon=True).start()
        progress: list[str] = []
        repo = make_repo(self.tmp)

        class Tracking:
            def authorize_write(self, *a, **k):
                return None
        lite = H.LiteHarness(workdir=repo, model="m", task_id="t1", tracking=Tracking(), owns=("src",),
                             transport=lambda p: {}, services_channel=server, on_progress=progress.append)
        self.addCleanup(lambda: lite._finish(H.HarnessResult()))
        out = lite._tool_result({"type": "tool_use", "id": "u", "name": "services",
                                 "input": {"action": "status"}}, time.monotonic() + 30)
        self.assertNotIn("is_error", out)
        self.assertEqual(len([p for p in progress if "services status: build" in p]), 3)


class T8Snapshot(Base):
    def _state(self, repo: Path) -> tuple:
        git_dir = Path(git(repo, "rev-parse", "--absolute-git-dir").strip())
        index = hashlib.sha256((git_dir / "index").read_bytes()).hexdigest()
        refs = git(repo, "for-each-ref", "--format=%(refname) %(objectname)")
        status = git(repo, "status", "--porcelain=v1", "--untracked-files=all")
        files = {p.relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(repo.rglob("*")) if p.is_file() and ".git" not in p.parts}
        objects = git(repo, "count-objects", "-v")
        return index, refs, status, files, objects

    def test_snapshot_uses_uncommitted_files_and_changes_nothing(self):
        repo = make_repo(self.tmp)
        (repo / "src" / "app.txt").write_text("edited, not committed\n")
        (repo / "src" / "new.txt").write_text("untracked new file\n")
        (repo / "server.py").unlink()
        (repo / ".gitignore").write_text("ignored.log\n")
        (repo / "ignored.log").write_text("ignored\n")
        before = self._state(repo)
        dest = S.snapshot_tree(repo, self.tmp / "snap")
        self.assertEqual((dest / "src" / "app.txt").read_text(), "edited, not committed\n")
        self.assertEqual((dest / "src" / "new.txt").read_text(), "untracked new file\n")
        self.assertFalse((dest / "server.py").exists())
        self.assertFalse((dest / "ignored.log").exists())
        self.assertFalse((dest / ".git").exists())
        self.assertEqual(self._state(repo), before)
        head = git(repo, "rev-parse", "HEAD").strip()
        committed = S.snapshot_tree(repo, self.tmp / "snap2", commit=head)
        self.assertEqual((committed / "src" / "app.txt").read_text(), "committed\n")
        self.assertTrue((committed / "server.py").exists())
        self.assertEqual(self._state(repo), before)

    def test_snapshot_of_a_private_git_task_reads_the_real_worktree(self):
        repo = make_repo(self.tmp)
        guard = H.BashGuard(repo, ("src",))
        from claude_mux_lite.private_git import PrivateGit
        scratch = self.tmp / "pg"
        scratch.mkdir()
        private = PrivateGit(guard, scratch)
        self.addCleanup(private.__exit__)
        (repo / "src" / "app.txt").write_text("agent edit\n")
        private_head = (private.git_dir / "HEAD").read_bytes()
        private_index = (private.git_dir / "index").read_bytes()
        before = self._state(repo)
        dest = S.snapshot_tree(repo, self.tmp / "snap")
        self.assertEqual((dest / "src" / "app.txt").read_text(), "agent edit\n")
        self.assertEqual((private.git_dir / "HEAD").read_bytes(), private_head)
        self.assertEqual((private.git_dir / "index").read_bytes(), private_index)
        self.assertEqual(self._state(repo), before)

    def test_up_builds_from_the_uncommitted_files(self):
        if not HAS_BWRAP:
            self.skipTest("bwrap is required")
        port = free_port()
        doc = stub_services(port)
        doc["services"]["api"]["env"] = {"BANNER": "{{name}}"}
        doc["services"]["api"]["build"] = ["cat src/app.txt > banner.txt"]
        doc["services"]["api"]["start"] = "env BANNER=\"$(cat banner.txt)\" python3 -I server.py"
        repo = make_repo(self.tmp, doc)
        (repo / "src" / "app.txt").write_text("uncommitted-banner")
        before = self._state(repo)
        mgr, _gate, _ = self.manager()
        lease = mgr.up("t1", ["api"], "worktree", config=S.load_config(repo), worktree=repo)
        reply = S._connect(lease.sock_dir / "api.sock", b"x", 5)
        self.assertEqual(reply, b"uncommitted-banner:x")
        self.assertEqual(self._state(repo), before)
        self.assertFalse((repo / "banner.txt").exists())


class T9ChildEnv(unittest.TestCase):
    def test_child_env_forwards_no_service_endpoint_from_the_host(self):
        host = {"PATH": "/usr/bin", "HOME": "/home/x", "PROD_MONGO_URI": "mongodb://127.0.0.1:27018/prod",
                "APP_MONGODB_URI": "mongodb://h/db", "CACHE_REDIS_URL": "redis://127.0.0.1:6379",
                "LC_ALL": "C"}
        for provider in (None, "claude-mux-lite", "glm", "simulator"):
            env = agents.child_env(provider, host)
            for key in ("PROD_MONGO_URI", "APP_MONGODB_URI", "CACHE_REDIS_URL"):
                self.assertNotIn(key, env, provider)
            self.assertEqual(env["LC_ALL"], "C")
        runtime = agents.runtime_env(host)
        self.assertNotIn("PROD_MONGO_URI", runtime)
        granted = agents.child_env(None, host, extra={"JBI_SVC_DB_URI": "mongodb://127.0.0.1:5/x"})
        self.assertEqual(granted["JBI_SVC_DB_URI"], "mongodb://127.0.0.1:5/x")


if __name__ == "__main__":
    unittest.main()


class T10TaskOverrideServices(unittest.TestCase):
    """Round 2 R1: task.override takes an optional `services` list."""

    def engine(self, config):
        from jbi import protocol, waves
        from jbi.engine import Engine
        from jbi.store import Changes, Store, now
        tmp = Path(tempfile.mkdtemp(prefix="jbi-ovr-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        store = Store(tmp / "run.db", protocol.initial_state("r-ovr", now(), name="d", mode="new", target="",
                                                             max_sessions=1, lanes=1, tmux=""))
        self.addCleanup(store.close)
        plan = waves.compile_plan([{"id": "T1", "title": "T1", "goal": "G", "deps": [], "acceptance": "true",
                                    "owns": ["src"], "services": ["api"]}], 1)
        store.commit("plan.updated", Changes().replace("plan", plan).replace("run", "phase", "configure"))

        class Runtime:
            services_config = config
            repo = None
        return Engine(store, completer=None, runtime=Runtime()), store

    def send(self, engine, payload, cid):
        return engine.submit({"id": cid, "type": "task.override", "payload": {"task": "T1", **payload}})

    def test_an_accepted_override_sets_the_services_field(self):
        engine, store = self.engine(S.parse_config(json.loads(json.dumps(T4ConfigValidation.GOOD))))
        self.send(engine, {"services": ["db"]}, "c1")
        self.assertEqual(store.read("/plan/tasks/T1/services"), ["db"])
        self.assertEqual(store.read("/plan/tasks/T1/owns"), ["src"])

    def test_an_unknown_name_is_refused_and_changes_nothing(self):
        from jbi.protocol import ProtocolError
        engine, store = self.engine(S.parse_config(json.loads(json.dumps(T4ConfigValidation.GOOD))))
        seq = store.seq
        with self.assertRaises(ProtocolError) as caught:
            self.send(engine, {"services": ["nope"], "owns": ["other"], "rigor": "fast"}, "c2")
        self.assertEqual(caught.exception.code, "payload_invalid")
        self.assertIn("unknown service 'nope'", str(caught.exception))
        self.assertEqual(store.read("/plan/tasks/T1/services"), ["api"])
        self.assertEqual(store.read("/plan/tasks/T1/owns"), ["src"])
        self.assertEqual(store.seq, seq)

    def test_a_run_with_no_services_config_refuses_a_list(self):
        from jbi.protocol import ProtocolError
        engine, store = self.engine(None)
        with self.assertRaises(ProtocolError) as caught:
            self.send(engine, {"services": ["api"]}, "c3")
        self.assertEqual(caught.exception.code, "payload_invalid")
        self.assertIn(".jbi/services.json is absent", str(caught.exception))
        self.assertEqual(store.read("/plan/tasks/T1/services"), ["api"])

    def test_an_empty_list_clears_the_field(self):
        engine, store = self.engine(None)
        self.send(engine, {"services": []}, "c4")
        self.assertEqual(store.read("/plan/tasks/T1/services"), [])

    def test_the_next_session_open_applies_the_new_grant(self):
        from jbi import supervisor
        config = S.parse_config(json.loads(json.dumps(T4ConfigValidation.GOOD)))
        sup = supervisor.Supervisor.__new__(supervisor.Supervisor)
        sup.services_config = config
        sup._service_channels = {}
        import threading
        sup._lock = threading.Lock()
        sockets = Path(tempfile.mkdtemp(prefix="jst-", dir="/tmp"))
        self.addCleanup(lambda: shutil.rmtree(sockets, ignore_errors=True))
        mgr = S.ServiceManager(sockets / "run", run_id="r-ovr", gate=LocalGate(), record=lambda _r: None,
                               socket_root=sockets)
        self.addCleanup(mgr.stop_all)
        sup.services = mgr
        sup._open_service_channel("T1", sockets, ["db"])
        channel = sup._service_channels["T1"]
        self.addCleanup(channel.close)
        self.assertEqual(channel.allowed, {"db"})
        sup._open_service_channel("T1", sockets, ["api"])
        self.assertEqual(channel.allowed, {"db", "api"})


class T11ExportMapConfig(unittest.TestCase):
    """Round 2 R2: an optional per-service `export` map of suite env names."""

    @staticmethod
    def doc(**exports):
        services = {name: {"kind": "process", "start": "x", "port": 1000 + i, "export": exp}
                    for i, (name, exp) in enumerate(exports.items())}
        return {"services": services}

    def test_a_good_map_parses_and_renders_in_lease_env(self):
        config = S.parse_config(self.doc(db={"A01_MONGO_URI": "{uri}", "L01_DB_PORT": "{port}",
                                             "L01_DB_HOST": "{host}"}))
        spec = config.services["db"]
        lease = S.Lease("t", "l", Path("/tmp"), Path("/tmp"))
        lease.running["db"] = S.Running(spec, "1", Path("/tmp/x"), Path("/tmp/x"), uri="mongodb://127.0.0.1:1000/x")
        env = lease.env()
        self.assertEqual(env["A01_MONGO_URI"], "mongodb://127.0.0.1:1000/x")
        self.assertEqual(env["L01_DB_PORT"], "1000")
        self.assertEqual(env["L01_DB_HOST"], "127.0.0.1")
        self.assertEqual(env["JBI_SVC_DB_URI"], "mongodb://127.0.0.1:1000/x")

    def test_a_bad_map_fails_loudly(self):
        cases = [
            (self.doc(db={"a01_mongo": "{uri}"}), "must match"),
            (self.doc(db={"1BAD": "{uri}"}), "must match"),
            (self.doc(db={"A01_MONGO_URI": "{url}"}), "unknown placeholder {url}"),
            (self.doc(db={"SAME_NAME": "{uri}"}, kv={"SAME_NAME": "{uri}"}), "also sets"),
            (self.doc(db=["A01_MONGO_URI"]), "must map env names"),
        ]
        for doc, needle in cases:
            with self.subTest(needle=needle):
                with self.assertRaises(S.ServicesConfigError) as caught:
                    S.parse_config(doc)
                self.assertIn(needle, str(caught.exception))


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class T11ExportMapReach(Base):
    PROBE = ("import os\nfor k in ('A01_MONGO_URI', 'L01_CLAMD_PORT', 'L01_CLAMD_HOST', 'JBI_SVC_API_PORT'):\n"
             "    print(k, os.environ.get(k, 'MISSING'))\n")

    def lease(self):
        port = free_port()
        doc = stub_services(port)
        doc["services"]["api"]["export"] = {"A01_MONGO_URI": "{uri}/suite", "L01_CLAMD_PORT": "{port}",
                                            "L01_CLAMD_HOST": "{host}"}
        repo = make_repo(self.tmp, doc)
        (repo / "probe.py").write_text(self.PROBE)
        config = S.load_config(repo)
        mgr, _gate, _ = self.manager()
        return repo, port, mgr.up("t1", ["api"], "worktree", config=config, worktree=repo)

    def expect(self, out: str, port: int):
        self.assertIn(f"A01_MONGO_URI tcp://127.0.0.1:{port}/suite", out)
        self.assertIn(f"L01_CLAMD_PORT {port}", out)
        self.assertIn("L01_CLAMD_HOST 127.0.0.1", out)
        self.assertIn(f"JBI_SVC_API_PORT {port}", out)

    def test_acceptance_sees_the_mapped_names(self):
        repo, port, lease = self.lease()
        env = agents.child_env(None, dict(os.environ), extra=lease.env())
        result = subprocess.run(sandbox.acceptance_argv("python3 -I probe.py", repo, services_dir=lease.sock_dir),
                                capture_output=True, text=True, env=env, timeout=60)
        self.expect(result.stdout, port)

    def test_agent_bash_sees_the_mapped_names(self):
        repo, port, lease = self.lease()
        work = self.tmp / "agent"
        shutil.copytree(repo, work, symlinks=True)
        # Agent bash gets no lease env from its parent: the names come from the fence prelude.
        with sandbox.LinuxSandbox(work, services_dir=lease.sock_dir) as fence:
            result = run_fenced(fence.argv("python3 -I probe.py"))
        self.expect(result.stdout, port)
