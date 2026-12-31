"""The limit of open files of a run, and the old limit for the commands of its tasks.

2026-12-31: systemd gives a run a soft limit of 1024. Each connection to a service container uses three
descriptors, and 184 connections of one run were live at one time. At the limit no git command, no session and
no lease can start. The kernel hard limit is 500000, so a run raises its own soft limit."""
from __future__ import annotations

import contextlib
import fcntl
import os
import resource

SOFT = 65536
_before: int | None = None          # the soft limit that this process had before `raise_limit`


def raise_limit() -> None:
    """Raise the soft limit of this process. A process that already has more keeps it."""
    global _before
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = SOFT if hard == resource.RLIM_INFINITY else min(SOFT, hard)
    if soft == resource.RLIM_INFINITY or soft >= want:
        return
    with contextlib.suppress(OSError, ValueError):      # a kernel that refuses must not stop the start of a run
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        _before = soft


def before() -> int | None:
    """The soft limit for a child that runs a tool of a task. None when this process changed nothing."""
    return _before


def restore(soft: int | None = None) -> None:
    """Give this process the old soft limit again: in a new child, or in the shim of a session."""
    soft = _before if soft is None else soft
    if soft is not None:
        hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft if hard == resource.RLIM_INFINITY else min(soft, hard), hard))


def pipe() -> tuple[int, int]:
    """`os.pipe()` with both ends above 2. A child gets its own 0, 1 and 2, and they replace a pipe end there."""
    low, high = os.pipe(), []
    try:
        for fd in low:
            high.append(fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3))
        return high[0], high[1]
    except OSError:
        for fd in high:
            os.close(fd)
        raise
    finally:
        for fd in low:
            os.close(fd)
