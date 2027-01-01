"""A run does not stop at 1024 open files, and a service bridge survives a full descriptor table.

2026-12-31: `base watch: OSError: [Errno 24] Too many open files`. One run had 184 live connections to its service
containers, with three descriptors each. Nothing here starts docker: a stub runs the relay on the host."""
from __future__ import annotations

import contextlib
import json
import os
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import services as S
from tests.test_fleet_order import FILE, _task, fleet  # noqa: F401  (a fixture)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def limit():
    old = resource.getrlimit(resource.RLIMIT_NOFILE)
    yield lambda soft: resource.setrlimit(resource.RLIMIT_NOFILE, (soft, old[1]))
    resource.setrlimit(resource.RLIMIT_NOFILE, old)


@pytest.fixture
def short():
    path = Path(tempfile.mkdtemp(prefix="jo-", dir="/tmp"))      # a unix socket path has a limit of 107 bytes
    yield path
    shutil.rmtree(path, ignore_errors=True)


@contextlib.contextmanager
def _server(handle):
    """A TCP server. `handle(conn)` runs in a thread for each connection."""
    listener = socket.create_server(("127.0.0.1", 0), backlog=64)

    def serve():
        with contextlib.suppress(OSError):
            while True:
                threading.Thread(target=handle, args=(listener.accept()[0],), daemon=True).start()
    threading.Thread(target=serve, daemon=True).start()
    try:
        yield listener.getsockname()[1]
    finally:
        listener.close()


def _echo(conn):
    with contextlib.suppress(OSError), conn:
        while data := conn.recv(4096):
            conn.sendall(data)


@contextlib.contextmanager
def _bridge(short, port, *, relay=True):
    """The bridge of a container service through a stub `docker`, or a plain socket bridge."""
    if relay:
        binary = S.tcp_relay()
        if binary is None:
            pytest.skip("a static C compiler is required")
        docker = short / "docker"
        docker.write_text('#!/bin/sh\nshift 3\nexec "$@"\n')
        docker.chmod(0o755)
        dial = S.exec_dialer("c", port, str(docker), (str(binary),))
    else:
        def dial():
            return socket.create_connection(("127.0.0.1", port))
    bridge = S.Bridge(short / "p.sock", dial, "db")
    try:
        yield bridge
    finally:
        bridge.close()


def _client(short, timeout=5.0):
    c = socket.socket(socket.AF_UNIX)
    c.settimeout(timeout)
    c.connect(str(short / "p.sock"))
    return c


def _ask(short, text=b"hi"):
    with _client(short) as c:
        try:
            c.sendall(text)
            return c.recv(99)
        except OSError as error:
            return type(error).__name__


def _children():
    found = []
    for task in Path("/proc/self/task").iterdir():
        with contextlib.suppress(OSError):
            found += (task / "children").read_text().split()
    return found


def _until(check, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.05)
    return False


def _fill(held):
    with contextlib.suppress(OSError):
        while True:
            held.append(os.open("/dev/null", os.O_RDONLY))


def test_a_full_descriptor_table_does_not_end_a_bridge(short, limit, capfd):
    held = []
    with _server(_echo) as port, _bridge(short, port, relay=False):
        files = len(os.listdir("/proc/self/fd"))
        assert _ask(short) == b"hi"
        assert _until(lambda: len(os.listdir("/proc/self/fd")) <= files)    # a late close frees a place in the table
        with socket.socket(socket.AF_UNIX) as waiting:
            limit(len(os.listdir("/proc/self/fd")) + 10)
            try:
                _fill(held)
                waiting.connect(str(short / "p.sock"))
                time.sleep(1.0)
            finally:
                for fd in held:
                    os.close(fd)
            limit(1024)
            waiting.settimeout(5)
            waiting.sendall(b"late")
            assert waiting.recv(9) == b"late"           # the client that waited gets its connection
        assert _ask(short) == b"hi"
    assert capfd.readouterr().err.count("cannot accept a connection") == 1


@pytest.mark.parametrize("relay", [False, True])
def test_a_descriptor_over_1023_works(short, limit, relay):
    limit(4096)
    held = [os.open("/dev/null", os.O_RDONLY) for _ in range(1100)]
    try:
        with _server(_echo) as port, _bridge(short, port, relay=relay):
            assert _ask(short) == b"hi"
    finally:
        for fd in held:
            os.close(fd)


@pytest.mark.parametrize("sent", [0, 2_000_000])       # the second fills each buffer up to the server
def test_a_client_that_is_gone_leaves_no_relay(short, monkeypatch, sent):
    monkeypatch.setattr(S, "CLIENT_GONE_S", 0.3, raising=False)
    kept, before, files = [], set(_children()), len(os.listdir("/proc/self/fd"))
    with _server(kept.append) as port, _bridge(short, port):       # the server never reads and never closes
        for _ in range(5):
            with _client(short, 0.3) as c, contextlib.suppress(OSError):
                c.sendall(b"x" * sent)
        assert _until(lambda: len(kept) == 5)
        assert _until(lambda: not set(_children()) - before)
        for conn in kept:
            conn.close()
    assert _until(lambda: len(os.listdir("/proc/self/fd")) <= files)


def test_the_last_bytes_of_a_client_arrive(short):
    got = []

    def slow(conn):
        time.sleep(0.5)
        with conn:
            while data := conn.recv(4096):
                got.append(data)
    with _server(slow) as port, _bridge(short, port):
        with _client(short) as c:
            c.sendall(b"x" * 100_000)
        assert _until(lambda: sum(map(len, got)) == 100_000)


def test_a_client_that_only_ended_its_input_still_gets_the_answer(short, monkeypatch):
    monkeypatch.setattr(S, "CLIENT_GONE_S", 0.1, raising=False)

    def slow(conn):
        with conn:
            while conn.recv(99):
                pass
            time.sleep(2.5)
            conn.sendall(b"answer")
    with _server(slow) as port, _bridge(short, port), _client(short) as c:
        c.sendall(b"question")
        c.shutdown(socket.SHUT_WR)
        assert c.recv(99) == b"answer"


def test_the_client_sees_that_the_server_closed(short):
    def bye(conn):
        with conn:
            conn.recv(9)
            conn.sendall(b"bye")
    with _server(bye) as port, _bridge(short, port), _client(short) as c:
        c.sendall(b"x")
        assert (c.recv(9), c.recv(9)) == (b"bye", b"")


def test_the_close_of_a_bridge_ends_its_relays(short):
    before = set(_children())
    with _server(_echo) as port, _bridge(short, port) as bridge, _client(short) as c:
        c.sendall(b"x")
        assert c.recv(9) == b"x" and set(_children()) - before
        bridge.close()
        assert _until(lambda: not set(_children()) - before)


def test_a_runaway_client_meets_the_cap_and_one_log_line(short, monkeypatch, capfd):
    monkeypatch.setattr(S, "MAX_CONNECTIONS", 3, raising=False)
    with _server(_echo) as port, _bridge(short, port, relay=False):
        clients = [_client(short) for _ in range(3)]
        for c in clients:
            c.sendall(b"a")
            assert c.recv(9) == b"a"
        assert _ask(short) != b"hi" and _ask(short) != b"hi"
        clients.pop().close()
        assert _until(lambda: _ask(short) == b"hi")         # an ended connection makes room
        for c in clients:
            c.close()
    assert capfd.readouterr().err.count("3 connections are open") == 1


def test_a_refused_dial_is_in_the_log(short, capfd):
    with _bridge(short, 1, relay=False):                    # nothing listens on port 1
        assert _ask(short) != b"hi"
    assert "db (" + short.name + "): a connection is refused: ConnectionRefusedError" in capfd.readouterr().err


CHILD = """
import json, resource, sys
resource.setrlimit(resource.RLIMIT_NOFILE, (int(sys.argv[1]), int(sys.argv[2])))
from pathlib import Path
from jbi import cli, open_files, shim, worktrees as wt
class Stop(Exception): pass
def run(*a, **k): raise Stop
cli.Run = run
try: cli.serve(None)
except Stop: pass
tmp = Path(sys.argv[3])
out = {"self": resource.getrlimit(resource.RLIMIT_NOFILE), "before": open_files.before(),
       "command": shim.run_command("ulimit -Sn", cwd=tmp, env={"PATH": "/usr/bin:/bin"}, timeout=20).output.strip()}
wt.prepare_worktree(tmp, setup_commands=["ulimit -Sn > setup"])
out["setup"] = (tmp / "setup").read_text().strip()
print(json.dumps(out))
"""


@pytest.mark.parametrize("soft, hard, new, child", [(256, 4096, 4096, 256), (1024, 100000, 65536, 1024),
                                                  (3000, 3000, 3000, 3000), (70000, 100000, 70000, 70000)])
def test_a_run_raises_its_limit_and_its_commands_keep_the_old_one(tmp_path, soft, hard, new, child):
    if resource.getrlimit(resource.RLIMIT_NOFILE)[1] < hard:
        pytest.skip("the hard limit of this machine is too low")
    done = subprocess.run([sys.executable, "-c", CHILD, str(soft), str(hard), str(tmp_path)], cwd=ROOT,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.splitlines()[-1])
    assert out == {"self": [new, hard], "before": None if new == soft else soft, "command": str(child),
                   "setup": str(child)}


def test_an_agent_gets_the_old_limit(fleet, tmp_path, limit, monkeypatch):  # noqa: F811
    from jbi import open_files
    sup = fleet("t-open", [_task("A", owns=[FILE])])
    limit(2048)
    monkeypatch.setattr(open_files, "_before", 777)
    out = tmp_path / "limit"
    sup.run_session("A", "implement", ["/bin/sh", "-c", f"ulimit -Sn > {out}"], tmp_path, "simulator", "m", 0)
    assert out.read_text().strip() == "777"
