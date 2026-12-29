"""Reloadable policy file loader keyed by path, modification time, and size.

Each policy reader asks this loader instead of caching a file once at start.
When a file changes, the loader reads and parses it again. When a file fails to
parse, the loader keeps the last valid value and emits one warning per broken
change. When a file does not exist, the loader returns the caller's default.
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")


@dataclass
class _Entry:
    sig: tuple[int, int, int] | None = None    # (st_mtime_ns, st_size, st_ino) of last valid read
    value: Any = None
    has_value: bool = False
    warned_sig: tuple[int, int, int] | None = None


def _default_warn(message: str) -> None:
    print(f"[jbi.policy] {message}", file=sys.stderr, flush=True)


def _resolve_default(default: T | Callable[[], T]) -> T:
    return default() if callable(default) else default


class PolicyLoader:
    """Thread-safe mtime+size cache for policy files with last-valid fallback."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, str], _Entry] = {}

    def load(
        self,
        path: Path | str,
        parse: Callable[[str], T],
        default: T | Callable[[], T],
        *,
        key: str = "",
        warn: Callable[[str], None] | None = None,
    ) -> T:
        """Return the parsed value for `path`, reloading when `(mtime_ns, size, ino)` changes.

        A missing file clears its cached entry and returns `default`. A parse or read error
        keeps the last valid value (or `default` if none was loaded) and emits one warning
        for each distinct broken `(mtime_ns, size, ino)` signature.
        """
        file_path = Path(path)
        cache_key = (os.path.abspath(file_path), key)
        try:
            st = file_path.stat()
        except FileNotFoundError:
            with self._lock:
                self._entries.pop(cache_key, None)
            return _resolve_default(default)
        except OSError as error:
            err_sig = (-1, -1, -1)
            with self._lock:
                entry = self._entries.setdefault(cache_key, _Entry())
                has_prev = entry.has_value
                fallback = entry.value if has_prev else _resolve_default(default)
                should_warn = entry.warned_sig != err_sig
                if should_warn:
                    entry.warned_sig = err_sig
            if should_warn:
                kept = "keeping last valid value" if has_prev else "using default"
                (warn or _default_warn)(f"policy file {file_path} could not be read ({kept}): {error}")
            return fallback

        sig = (st.st_mtime_ns, st.st_size, st.st_ino)
        with self._lock:
            entry = self._entries.get(cache_key)
            if entry is not None:
                if entry.has_value and entry.sig == sig:
                    entry.warned_sig = None
                    return entry.value
                if entry.warned_sig == sig:
                    return entry.value if entry.has_value else _resolve_default(default)

        try:
            text = file_path.read_text(encoding="utf-8")
            parsed = parse(text)
        except Exception as error:
            with self._lock:
                entry = self._entries.setdefault(cache_key, _Entry())
                should_warn = entry.warned_sig != sig
                if should_warn:
                    entry.warned_sig = sig
                has_prev = entry.has_value
                fallback = entry.value if has_prev else _resolve_default(default)
            if should_warn:
                kept = "keeping last valid value" if has_prev else "using default"
                (warn or _default_warn)(f"policy file {file_path} failed to parse ({kept}): {error}")
            return fallback

        with self._lock:
            self._entries[cache_key] = _Entry(sig=sig, value=parsed, has_value=True, warned_sig=None)
        return parsed

    def seed(self, path: Path | str, value: Any, *, key: str = "") -> None:
        """Record a valid parsed value under the current `(mtime_ns, size, ino)` of `path`."""
        file_path = Path(path)
        try:
            st = file_path.stat()
        except OSError:
            return
        sig = (st.st_mtime_ns, st.st_size, st.st_ino)
        with self._lock:
            self._entries[(os.path.abspath(file_path), key)] = _Entry(
                sig=sig, value=value, has_value=True, warned_sig=None
            )

    def clear(self, path: Path | str | None = None) -> None:
        """Drop all cached entries, or every entry for `path`."""
        with self._lock:
            if path is None:
                self._entries.clear()
                return
            target = os.path.abspath(Path(path))
            for k in [k for k in self._entries if k[0] == target]:
                self._entries.pop(k, None)


DEFAULT = PolicyLoader()
