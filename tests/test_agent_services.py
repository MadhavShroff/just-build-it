"""Sandbox lock-down and the on-demand services system (brief jbi-services, 2026-11-29).

This first part holds the lock-down tests (T1, T2, T3, T9). The services tests follow.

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
from pathlib import Path

from claude_mux_lite import harness as H
from claude_mux_lite import sandbox
from jbi import agents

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
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))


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
        home = Path(os.environ.get("HOME") or Path.home())
        source = home / f".jbi-deps-probe-{os.getpid()}"
        (source / "node_modules" / "leftpad").mkdir(parents=True)
        (source / "node_modules" / "leftpad" / "index.js").write_text("module.exports = 'pad-ok'\n")
        (source / ".env").write_text("TOKEN=source-root-secret\n")
        self.addCleanup(lambda: shutil.rmtree(source, ignore_errors=True))
        repo = make_repo(self.tmp)
        (repo / ".gitignore").write_text("node_modules/\n")
        (repo / "node_modules").mkdir()
        (repo / "node_modules" / ".jbi-linked-deps").write_text("")
        os.symlink(source / "node_modules" / "leftpad", repo / "node_modules" / "leftpad")
        command = (f"cat node_modules/leftpad/index.js; cat {source}/.env || echo ROOT_HIDDEN")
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
