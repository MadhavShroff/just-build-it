"""One host-wide hold on new service starts, with a reason and an end time.

A measurement needs a quiet machine for some minutes. While the hold is in force, no run starts a service. Running
services and agents continue. The record lies below the JBI home, so each run of this host reads the same one.

The end time decides, not a cleanup: a record past its end has no effect, also when nobody removes it. A record that is
absent, damaged, longer than MAX_S or from the future has no effect either. A hold can only delay work, so a bad record
must never stop it.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from .providers import redact

RECORD = "service-hold.json"
MAX_S = 2 * 3600.0          # a longer hold is a mistake in the command or in the record
CLOCK_SLACK_S = 60.0
MARK = "no service starts until "


class HoldError(ValueError):
    """A command that the record refuses."""


@dataclass(frozen=True)
class Hold:
    reason: str
    by: str
    at: float
    until: float

    @property
    def text(self) -> str:
        """The reason that a waiting task shows. It holds no value that changes by itself."""
        end = time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(self.until))
        return f"{MARK}{end}: {self.reason} (hold by {self.by})"


def home_dir() -> Path:
    return Path(os.environ.get("JBI_HOME", Path.home() / ".just-build-it"))


def active(home: Path | None = None, *, now: float | None = None) -> Hold | None:
    """Return the hold that is in force at this time, or None. Never raises."""
    try:
        doc = json.loads((Path(home or home_dir()) / RECORD).read_text(encoding="utf-8"))
        hold = Hold(_line(doc["reason"]), _line(doc["by"]), float(doc["at"]), float(doc["until"]))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
        return None
    moment = time.time() if now is None else now
    if not (math.isfinite(hold.at) and math.isfinite(hold.until) and hold.until - hold.at <= MAX_S):
        return None
    return hold if hold.at - CLOCK_SLACK_S <= moment < hold.until else None


def is_hold(detail: str) -> bool:
    """True when a refused service start names the hold."""
    return MARK in str(detail or "")


def place(home: Path, *, reason: str, by: str, until: float, now: float | None = None) -> Hold:
    """Set the hold. A hold of another owner that is in force stays, and this call is refused."""
    moment = time.time() if now is None else now
    hold = Hold(_line(reason), _line(by), round(moment, 3), round(float(until), 3))
    if not hold.reason or not hold.by:
        raise HoldError("Give a reason and an owner.")
    if not moment < hold.until <= moment + MAX_S:
        raise HoldError(f"The end must be in the future and at most {MAX_S / 3600:g} hours away.")
    with _locked(home):
        present = active(home, now=moment)
        if present is not None and present.by != hold.by:
            raise HoldError(f"Another hold is in force: {present.text}")
        path = home / RECORD
        tmp = path.with_name(f"{RECORD}.tmp{os.getpid()}-{threading.get_ident()}")
        try:
            with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(hold)) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return hold


def clear(home: Path, *, by: str | None = None) -> bool:
    """Remove the hold. With `by`, leave a hold of another owner. Return True when no such hold is left in force."""
    with _locked(home):
        present = active(home)
        if present is not None and by is not None and present.by != _line(by):
            return False
        (home / RECORD).unlink(missing_ok=True)
    return True


def _line(text: str) -> str:
    return redact(" ".join(str(text).split()))[:200]


@contextlib.contextmanager
def _locked(home: Path) -> Iterator[None]:
    home.mkdir(parents=True, exist_ok=True)
    with open(home / f".{RECORD}.lock", "a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield
