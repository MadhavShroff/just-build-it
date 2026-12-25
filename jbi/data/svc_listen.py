"""Inside a process-service fence: expose 127.0.0.1:<port> as a unix socket.

Usage: python3 -I svc_listen.py <port> <socket path>

The service listens on TCP inside its own empty network namespace. This bridge accepts
on the unix socket (which the host manager reaches through a bind mount) and connects
each client to 127.0.0.1:<port>. It creates the socket only when the port answers, so the
socket's presence means "the process listens". Standard library only.
"""
from __future__ import annotations

import os
import select
import socket
import sys
import threading
import time


def pipe(a: socket.socket, b: socket.socket) -> None:
    try:
        while True:
            ready, _, _ = select.select([a, b], [], [], 600)
            if not ready:
                return
            for src in ready:
                data = src.recv(65536)
                if not data:
                    return
                (b if src is a else a).sendall(data)
    except OSError:
        return
    finally:
        for s in (a, b):
            try:
                s.close()
            except OSError:
                pass


def answers(port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def main(argv: list[str]) -> int:
    port, path = int(argv[0]), argv[1]
    while not answers(port):
        time.sleep(0.2)
    tmp = path + ".tmp"
    try:
        os.unlink(tmp)
    except FileNotFoundError:
        pass
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(tmp)
    os.chmod(tmp, 0o600)
    listener.listen(64)
    os.replace(tmp, path)
    while True:
        client, _ = listener.accept()
        upstream = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            upstream.connect(("127.0.0.1", port))
            upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            client.close()
            upstream.close()
            continue
        threading.Thread(target=pipe, args=(client, upstream), daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
