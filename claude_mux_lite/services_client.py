"""The agent side of the services channel. Standard library only.

The run process serves one unix socket per task (jbi.services.ControlServer). The agent
child sends one JSON request line and reads heartbeat lines and one result line back.
The child holds no Docker or GATE access: the run process enforces GATE and the grant.
"""
from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Callable


class ServiceCallError(RuntimeError):
    """The run refused the request, or the channel failed. The message goes to the model."""


def call_control(path: Path | str, request: dict, *, on_beat: Callable[[str], None] | None = None,
                 timeout: float = 1800.0) -> dict:
    """Send one request. Return the result object, or raise ServiceCallError."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(min(timeout, 30.0))
    try:
        s.connect(str(path))
    except OSError as error:
        s.close()
        raise ServiceCallError(f"the run's service channel is unreachable: {error}") from None
    deadline = time.monotonic() + timeout
    buffer = b""
    try:
        s.sendall((json.dumps(request) + "\n").encode())
        while time.monotonic() < deadline:
            try:
                chunk = s.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                try:
                    doc = json.loads(line.decode() or "{}")
                except ValueError:
                    raise ServiceCallError("the service channel sent an invalid line") from None
                if "beat" in doc:
                    if on_beat is not None:
                        on_beat(str(doc["beat"]))
                    continue
                if "error" in doc:
                    raise ServiceCallError(str(doc["error"]))
                result = doc.get("result")
                return dict(result) if isinstance(result, dict) else {}
        raise ServiceCallError("the service channel closed without a result")
    finally:
        s.close()
