"""A host-wide limit on whole-project type checks and builds, for the agents and acceptance runs of every wave.

One type check of the backend holds about 5.5 GB. Eight at once left 2 GB on the host (2026-12-24).
The kernel releases a slot when its process ends, so a crash leaves nothing to clean."""

from __future__ import annotations

import contextlib
import fcntl
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterator

SLOTS = 4
# A silent agent session is stopped after 240 to 600 seconds, so an agent waits for less than that.
AGENT_WAIT_SEC = 150.0
_HEAVY = re.compile(r"\btsc\b|\btype-?check\b|\b(?:nest|next)\s+build\b|\byarn\b[^|;&]*\sbuild\b")
_SEARCH = re.compile(r"^\s*(?:rg|grep|git|cat|ls|sed|find|head|tail)\b[^;&|]*$")


def is_heavy(command: str) -> bool:
    return bool(_HEAVY.search(command)) and not _SEARCH.match(command)


def _take() -> int | None:
    for n in range(SLOTS):
        path = Path(tempfile.gettempdir()) / f"jbi-heavy-{os.getuid()}-{n}.lock"
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            os.close(fd)
    return None


@contextlib.contextmanager
def slot(command: str, *, wait: float | None = None, stopped: Callable[[], bool] = lambda: False) -> Iterator[bool]:
    """Hold one slot while a heavy command runs. Yields False when `wait` ends or `stopped` is true first."""
    if not is_heavy(command):
        yield True
        return
    end = None if wait is None else time.monotonic() + wait
    fd = _take()
    while fd is None and not stopped() and (end is None or time.monotonic() < end):
        time.sleep(0.5)
        fd = _take()
    try:
        yield fd is not None
    finally:
        if fd is not None:
            os.close(fd)
