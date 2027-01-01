"""The path to a service container adds no delay to a message over 1 KB (2026-12-26, D06-B4h)."""
from __future__ import annotations

import socket
import statistics
import subprocess
import threading
import time
import unittest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import services as S


def echo_server(test: unittest.TestCase) -> int:
    """Answer `ok` after each message: 8 digits of length, then the body."""
    server = socket.create_server(("127.0.0.1", 0))
    test.addCleanup(server.close)

    def read(conn, size):
        data = b""
        while len(data) < size and (part := conn.recv(size - len(data))):
            data += part
        return data

    def serve():
        conn, _ = server.accept()
        with conn:
            while head := read(conn, 8):
                read(conn, int(head))
                conn.sendall(b"ok")
            conn.sendall(b"end")
    threading.Thread(target=serve, daemon=True).start()
    return server.getsockname()[1]


class TcpRelay(unittest.TestCase):
    def setUp(self):
        self.relay = S.tcp_relay()
        if self.relay is None:
            self.skipTest("a static C compiler is required")

    def test_a_large_message_is_as_fast_as_a_small_one(self):
        proc = subprocess.Popen([str(self.relay), "127.0.0.1", str(echo_server(self))],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.addCleanup(proc.stdout.close)
        for size in (100, 1500, 6000, 200_000):
            times = []
            for _ in range(15):
                t0 = time.perf_counter()
                proc.stdin.write(b"%08d" % size + b"x" * size)
                proc.stdin.flush()
                self.assertEqual(proc.stdout.read(2), b"ok")
                times.append(time.perf_counter() - t0)
            self.assertLess(statistics.median(times), 0.02, f"{size} bytes")
        proc.stdin.close()                                  # the answer after the end of the input still comes
        self.assertEqual((proc.stdout.read(), proc.wait(5)), (b"end", 0))

    def test_a_closed_port_is_an_error(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            port = server.getsockname()[1]
        self.assertEqual(subprocess.run([str(self.relay), "127.0.0.1", str(port)], input=b"").returncode, 1)

    def test_the_bridge_runs_the_relay_of_the_container(self):
        seen = []
        original, S.subprocess.Popen = S.subprocess.Popen, lambda argv, **kw: seen.append(argv)
        self.addCleanup(setattr, S.subprocess, "Popen", original)
        S.exec_dialer("c", 9000, "docker", (S.RELAY_MOUNT,))()
        self.assertEqual(seen, [["docker", "exec", "-i", "c", "/jbi/tcp-relay", "127.0.0.1", "9000"]])
