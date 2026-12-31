"""Cross-wave, crash-safe per-model concurrency pool backed by OS fcntl.flock lockfiles.

Each capped model (for example local Inkling capped at 4 slots, or GLM 5.4 capped at 6 slots)
uses N numbered lockfiles under `~/.just-build-it/model-slots/`. Because Linux `fcntl.flock`
locks per open file description, mutual exclusion holds across both threads in one JBI process
and separate `jbi-waveN.service` processes, and the kernel releases every lock immediately if
a process crashes or receives SIGKILL.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from . import policy_files

DEFAULT_CAPS_FILE = Path.home() / ".just-build-it" / "model-caps.json"
DEFAULT_MODEL_CAPS: dict[str, int] = {
    "anthropic-local-inkling-2-mini": 4,
    "anthropic-glm-5-4": 6,
    "anthropic-glm-5-3": 6,
    "anthropic-glm-5-3-flash": 6,
}

WAIT_LIVE_SEC = 30.0        # a waiter that did not ask for this long no longer holds its place
WAIT_KEEP_SEC = 3600.0      # a waiter that comes back in this time, for example after a restart, keeps its place

_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def default_slots_dir() -> Path:
    """The slots of all runs of one JBI home. A scheduler and `jbi fleet rank` must read the same directory."""
    return Path(os.environ.get("JBI_HOME", Path.home() / ".just-build-it")) / "model-slots"


def _safe_key(name: str) -> str:
    return _SAFE_RE.sub("_", str(name or "").strip().lower()).strip("_") or "model"


def _parse_caps_doc(text: str) -> dict:
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("model-caps.json must contain a JSON object")
    return raw


def _read_caps_file(caps_file: Path | None = None, *, warn: Callable[[str], None] | None = None) -> dict | None:
    path = caps_file or Path(os.environ.get("JBI_MODEL_CAPS_FILE") or DEFAULT_CAPS_FILE)
    return policy_files.DEFAULT.load(path, _parse_caps_doc, None, key="model-caps", warn=warn)


def load_model_caps(caps_file: Path | None = None, *, warn: Callable[[str], None] | None = None) -> dict[str, int]:
    """Load per-model concurrency caps from JBI_MODEL_CAPS env, model-caps.json, or defaults.

    Reloads model-caps.json when its modification time or size changes and keeps the last
    valid file on parse failure with one warning."""
    caps = dict(DEFAULT_MODEL_CAPS)
    raw = _read_caps_file(caps_file, warn=warn)
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool):
                if v <= 0:
                    caps.pop(k.strip().lower(), None)
                else:
                    caps[k.strip().lower()] = v
    env_raw = (os.environ.get("JBI_MODEL_CAPS") or "").strip()
    if env_raw:
        try:
            raw = json.loads(env_raw)
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool):
                        if v <= 0:
                            caps.pop(k.strip().lower(), None)
                        else:
                            caps[k.strip().lower()] = v
        except ValueError:
            pass
    return caps


def load_blocked(caps_file: Path | None = None, *, warn: Callable[[str], None] | None = None) -> frozenset[str]:
    """The `role:provider/model` lanes in the `blocked` list of model-caps.json. A cap of 0 means "no limit"."""
    doc = _read_caps_file(caps_file, warn=warn)
    raw = doc.get("blocked") if isinstance(doc, dict) else None
    return frozenset(k.strip().lower() for k in raw if isinstance(k, str)) if isinstance(raw, list) else frozenset()


def role_group(role: str) -> str:
    """The cap group of a stage role: `implement`, `reviews` for each other role, or "" for none."""
    text = str(role or "").strip().lower()
    return text if text in ("", "implement") else "reviews"


def split_caps(spec: str) -> tuple[str, dict[str, int]]:
    """Split `provider/model@N` entries into the plain cascade and a `{provider/model: N}` map."""
    entries, caps = [], {}
    for part in (p.strip() for p in str(spec or "").split(",") if p.strip()):
        lane, mark, count = part.rpartition("@")
        if mark:
            if not count.isdigit() or int(count) < 1 or "/" not in lane:
                raise ValueError(f"entry {part!r} must read provider/model@N with N of 1 or more")
            caps[lane.strip().lower()] = int(count)
            part = lane.strip()
        entries.append(part)
    return ",".join(entries), caps


def save_model_caps(caps: dict[str, int], caps_file: Path | None = None) -> Path:
    """Merge `caps` into the caps file with one atomic rename. Every run reads it at each dispatch."""
    path = caps_file or Path(os.environ.get("JBI_MODEL_CAPS_FILE") or DEFAULT_CAPS_FILE)
    current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if not isinstance(current, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps({**current, **caps}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


@dataclass
class ModelSlotLease:
    """Active concurrency slot lease. Call `release()` (or use `with lease:`) when the stage ends."""
    provider: str
    model: str
    slot: int | None = None
    fd: int | None = None
    path: Path | None = None

    def release(self) -> None:
        fd = self.fd
        if fd is None:
            return
        self.fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    def __enter__(self) -> "ModelSlotLease":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()


class ModelSlotPool:
    """Non-blocking cross-wave concurrency pool for capped models."""

    def __init__(self, slots_dir: Path | None = None, caps_file: Path | None = None,
                 caps_override: dict[str, int] | None = None):
        env_dir = (os.environ.get("JBI_MODEL_SLOTS_DIR") or "").strip()
        self.slots_dir = Path(slots_dir) if slots_dir is not None else (Path(env_dir) if env_dir else default_slots_dir())
        self._last_places: dict[tuple[str, str], dict[str, float]] = {}
        self._last_scores: dict[tuple[str, str], int] = {}
        self.caps_file = Path(caps_file) if caps_file is not None else None
        self.caps_override = {k.strip().lower(): int(v) for k, v in caps_override.items()} if caps_override is not None else None

    def caps(self, *, warn: Callable[[str], None] | None = None) -> dict[str, int]:
        if self.caps_override is not None:
            return dict(self.caps_override)
        return load_model_caps(self.caps_file, warn=warn)

    def blocked(self, *, warn: Callable[[str], None] | None = None) -> frozenset[str]:
        return load_blocked(self.caps_file, warn=warn)

    def reload(self, *, warn: Callable[[str], None] | None = None) -> None:
        """Refresh `model-caps.json` through the reload cache so warnings emit once per broken edit."""
        if self.caps_override is None:
            load_model_caps(self.caps_file, warn=warn)

    def cap_for(self, provider: str, model: str, role: str = "") -> tuple[str, int] | None:
        """Return (canonical_key, cap) when `provider`/`model` is capped, else None.

        A cap with a role prefix (`implement:claude/x` or `reviews:claude/x`) has its own slots and
        wins over the plain cap, so reviews and implementation of one model never share slots."""
        caps = self.caps()
        p = str(provider or "").strip().lower()
        m = str(model or "").strip().lower()
        group = role_group(role)
        named = (f"{group}:{p}/{m}",) if group else ()
        for key in (*named, f"{p}/{m}", m, p):
            if key and key in caps and caps[key] > 0:
                return key, int(caps[key])
        return None

    def try_acquire(self, provider: str, model: str, *, task_id: str = "", run_id: str = "",
                    role: str = "", score: int = 0) -> ModelSlotLease | None:
        """Acquire one non-blocking slot for `provider`/`model`, or return None when all slots are held."""
        entry = self.cap_for(provider, model, role)
        if entry is None:
            return ModelSlotLease(provider=provider, model=model, slot=None, fd=None, path=None)
        canon_key, cap = entry
        ahead = self._waiters_ahead(canon_key, run_id, task_id, score)
        if ahead and self._free_slots(canon_key, cap) <= ahead:
            return None                     # each free slot belongs to a task with a higher score or a longer wait
        try:
            self.slots_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return ModelSlotLease(provider=provider, model=model, slot=None, fd=None, path=None)
        prefix = _safe_key(canon_key)
        for idx in range(cap):
            lock_path = self.slots_dir / f"{prefix}-{idx}.lock"
            fd: int | None = None
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                continue
            except OSError:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                continue
            meta = json.dumps({
                "pid": os.getpid(),
                "run": run_id,
                "task": task_id,
                "provider": provider,
                "model": model,
                "slot": idx,
                "cap": cap,
                "ts": round(time.time(), 3),
            }).encode("utf-8")
            try:
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, meta)
            except OSError:
                pass
            return ModelSlotLease(provider=provider, model=model, slot=idx, fd=fd, path=lock_path)
        return None

    def try_acquire_priority(
        self,
        candidates: Iterable[tuple[str, str]],
        *,
        task_id: str = "",
        run_id: str = "",
        role: str = "",
        score: int = 0,
    ) -> tuple[int, ModelSlotLease] | None:
        """Atomically acquire a slot on the first available `(provider, model)` in priority order.

        Each candidate is tested and acquired in one OS `fcntl.flock(LOCK_EX | LOCK_NB)` call
        (no check-then-acquire TOCTOU race). Returns `(index, lease)` for the first candidate
        with a free slot (or no cap), or `None` when every candidate is currently at cap.
        """
        candidates = list(candidates)
        self._last_scores[(run_id, task_id)] = score
        for idx, (provider, model) in enumerate(candidates):
            lease = self.try_acquire(provider, model, task_id=task_id, run_id=run_id, role=role, score=score)
            if lease is not None:
                self._leave_line(run_id, task_id, self.cap_for(provider, model, role))
                return idx, lease
        for key in {e[0] for p, m in candidates if (e := self.cap_for(p, m, role)) is not None}:
            self._join_line(key, run_id, task_id, score)
        return None

    # The waiting line. Without it each waiter polled for a free slot and the winner was chance: S04-B3b waited
    # for four hours while later tasks took the one Qwen slot twice (2026-12-27).
    # The score of the task (`Supervisor._order_of_work`) goes before the wait (founder, 2026-12-31). A record of
    # older code has no score and counts as 0. Older code reads `since` only.
    def _line_dir(self, key: str) -> Path:
        return self.slots_dir / "waiting" / _safe_key(key)

    @staticmethod
    def _ticket_name(run_id: str, task_id: str) -> str:
        return f"{_safe_key(run_id)}__{_safe_key(task_id)}.json"

    @staticmethod
    def _ticket(path: Path) -> tuple[float, float] | None:
        """Return (start of the wait, age of the last request) or None for a missing or damaged wait record."""
        try:
            return float(json.loads(path.read_text(encoding="utf-8"))["since"]), time.time() - path.stat().st_mtime
        except (OSError, ValueError, KeyError, TypeError):
            return None

    @staticmethod
    def _score(path: Path) -> int:
        try:
            score = json.loads(path.read_text(encoding="utf-8")).get("score")
        except (OSError, ValueError, AttributeError):
            return 0
        return score if type(score) is int else 0

    def _join_line(self, key: str, run_id: str, task_id: str, score: int = 0) -> None:
        if not task_id:
            return
        path = self._line_dir(key) / self._ticket_name(run_id, task_id)
        old = self._ticket(path)
        try:
            kept = old is not None and old[1] < WAIT_KEEP_SEC
            if kept and self._score(path) == score:
                os.utime(path)
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.tmp{os.getpid()}-{threading.get_ident()}")
            tmp.write_text(json.dumps({"since": old[0] if kept else time.time(), "run": run_id, "task": task_id,
                                       "score": score}), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass

    def _leave_line(self, run_id: str, task_id: str, served: tuple[str, int] | None) -> None:
        if not task_id:
            return
        places = {self._line_dir(served[0]).name: time.time()} if served is not None else {}
        for path in (self.slots_dir / "waiting").glob(f"*/{self._ticket_name(run_id, task_id)}"):
            old = self._ticket(path)
            if old is not None and old[1] < WAIT_KEEP_SEC:
                places[path.parent.name] = old[0]
            path.unlink(missing_ok=True)
        self._last_places[(run_id, task_id)] = places

    def return_to_line(self, run_id: str, task_id: str) -> None:
        """Give a task the place it had before its last slot, for a session that only prepared its work.

        A merge of the base took the place of S04-B3b, and the real work went behind six tasks (2026-12-27)."""
        for name, since in self._last_places.pop((run_id, task_id), {}).items():
            path = self.slots_dir / "waiting" / name / self._ticket_name(run_id, task_id)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f"{path.name}.tmp{os.getpid()}-{threading.get_ident()}")
                tmp.write_text(json.dumps({"since": since, "run": run_id, "task": task_id,
                                           "score": self._last_scores.get((run_id, task_id), 0)}), encoding="utf-8")
                os.replace(tmp, path)
            except OSError:
                pass

    def _waiters_ahead(self, key: str, run_id: str, task_id: str, score: int = 0) -> int:
        if not task_id:
            return 0
        own_path = self._line_dir(key) / self._ticket_name(run_id, task_id)
        own = self._ticket(own_path)
        mine = (-score, own[0] if own is not None and own[1] < WAIT_KEEP_SEC else time.time(), own_path.name)
        ahead = 0
        for path in self._line_dir(key).glob("*.json"):
            other = self._ticket(path) if path.name != own_path.name else None
            ahead += other is not None and other[1] < WAIT_LIVE_SEC and (-self._score(path), other[0], path.name) < mine
        return ahead

    def waits_of(self, run_id: str, task_id: str) -> list[str]:
        """The lines in which a task waits now. It writes nothing."""
        found = (self.slots_dir / "waiting").glob(f"*/{self._ticket_name(run_id, task_id)}")
        return sorted(p.parent.name for p in found if (t := self._ticket(p)) is not None and t[1] < WAIT_LIVE_SEC)

    # A line for a lock that is not a model slot. The caller owns the lock and asks at least every 30 seconds.
    def may_go(self, key: str, run_id: str, task_id: str, score: int) -> bool:
        """Take or keep a place in the line `key`. True when no other live request comes first."""
        self._join_line(key, run_id, task_id, score)
        return self._waiters_ahead(key, run_id, task_id, score) == 0

    def leave(self, key: str, run_id: str, task_id: str) -> None:
        try:
            (self._line_dir(key) / self._ticket_name(run_id, task_id)).unlink(missing_ok=True)
        except OSError:
            pass

    def _free_slots(self, key: str, cap: int) -> int:
        free = 0
        for idx in range(cap):
            try:
                fd = os.open(str(self.slots_dir / f"{_safe_key(key)}-{idx}.lock"), os.O_RDWR)
            except OSError:
                free += 1                   # no lock file: nobody took this slot yet
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)      # shared: two probes do not disturb each other
                free += 1
            except OSError:
                pass
            finally:
                os.close(fd)
        return free

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Probe lockfiles non-blockingly and return {key: {cap, held, holders}}."""
        out: dict[str, dict[str, Any]] = {}
        for key, cap in sorted(self.caps().items()):
            prefix = _safe_key(key)
            held = 0
            holders: list[dict[str, Any]] = []
            for idx in range(cap):
                lock_path = self.slots_dir / f"{prefix}-{idx}.lock"
                if not lock_path.is_file():
                    continue
                fd: int | None = None
                try:
                    fd = os.open(str(lock_path), os.O_RDWR)
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except BlockingIOError:
                    held += 1
                    try:
                        raw = lock_path.read_text(encoding="utf-8", errors="replace").strip()
                        if raw:
                            holders.append(json.loads(raw))
                    except (OSError, ValueError):
                        holders.append({"slot": idx})
                except OSError:
                    pass
                finally:
                    if fd is not None:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
            out[key] = {"cap": cap, "held": held, "holders": holders}
        return out
