"""claude-mux-lite: a minimal, provider-neutral coding harness. Standard library only.

This module derives selectively from the harness of the MIT-licensed rswarm project
(Copyright (c) 2026 Madhav Shroff). The full license text is in licenses/RSWARM-MIT.txt.
It imports no rswarm module and copies no research method or research tool.

The harness speaks the raw HTTP protocol: POST {CLAUDE_MUX_BASE_URL}/v1/messages with API
version 2023-06-01 and bearer auth from CLAUDE_MUX_API_KEY. It exposes six fenced tools and
one services tool. Every write needs a lease through the injected tracking object.
"""

from __future__ import annotations

import contextlib
import copy
import fnmatch
import hashlib
import importlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

API_VERSION = "2023-06-01"
DEFAULT_BASE_URL = "http://127.0.0.1:8788"
EPHEMERAL = {"type": "ephemeral"}
MAX_EXPLICIT_MARKS = 4
READ_MAX_LINES = 400
READ_MAX_CHARS = 24000
BASH_OUT_MAX = 16000
RECEIPT_MAX = 40000         # 8000 cut the last steps of 11 handovers; the longest had 36066 (2026-12-27)
DEFAULT_MAX_OUTPUT_TOKENS = 65536
MAX_TOKEN_STEPDOWN_LADDER: tuple[int, ...] = (32768, 16384, 8192, 4096)
MAX_TRUNCATION_CONTINUATIONS = 12
MAX_COMPACTIONS = 0
MIN_CHECKPOINT_CHARS = 600      # a shorter summary gets the structural record of the folded turns too
RETRYABLE_HTTP = frozenset({429, 500, 502, 503, 504, 529})
GATEWAY_RETRYABLE_HTTP = frozenset({502, 503, 504})
CLOUD_COMPACT_THRESHOLD = 200_000
LOCAL_COMPACT_THRESHOLD = 65_536
SHARED_PREFIX_END_MARKER = "<!-- JBI-SHARED-PREFIX-END -->"
EPHEMERAL_CACHE_DIRS: tuple[str, ...] = (
    ".jest-cache",
    ".turbo",
    ".next/cache",
    "__pycache__",
    ".pytest_cache",
)
EPHEMERAL_CACHE_FILES: tuple[str, ...] = (
    ".yarn/install-state.gz",
)
FENCE_DETAIL_MAX_CHARS = 1000
FENCE_DETAIL_MAX_PATHS = 10
RECEIPT_LINE = re.compile(r"^BRIEF\s+\S+\s*\|\s*(?:[0-9a-f]{7,64}|uncommitted)\s*\|\s*(?:PASS|FAIL)\s*$")
PASS_LINE = re.compile(r"^BRIEF\s+\S+\s*\|[^|]*\|\s*PASS\s*$")
# W04-FX3 spent three sessions of 80 turns with no edit, and each one read the same code again (2026-12-26).
FINAL_ORDER = "Final turn reached"
SPIN_HANDOVER = (" If the work is not finished, report FAIL. The next session sees only this receipt, so state the facts "
                 "that you proved, and for each open finding the file, the line and the exact edit to make first.")
EDIT_NUDGE_TURNS = (30, 60)  # a local model fills its context near turn 40, and the compaction drops what it read
# W04-FX3 sent FAIL at turn 10 with no edit and "the session ended". Nothing had ended it (2026-12-27).
EARLY_FAIL_ORDER = ("Your receipt says FAIL, but nothing ended this session: you still have turns and tools. Make the first open "
                    "edit now with edit_file or write_file, then continue until the acceptance command passes. If a fact outside "
                    "your files blocks the work, name that fact and send the complete receipt again; line 1 is ")
QUALITY_ROUNDS = 2          # times that the host rules send an implementer back to work in one session
INLINE_QUALITY_EDIT_TOOLS = frozenset({"write_file", "edit_file"})
INLINE_QUALITY_SUFFIXES = frozenset({".ts", ".tsx", ".py"})
INLINE_QUALITY_MAX_LINES = 4000
INLINE_QUALITY_MAX_CHECKS = 40
INLINE_QUALITY_MAX_FINDING_LINES = 8
INLINE_QUALITY_MAX_FINDING_CHARS = 1200
INLINE_QUALITY_MAX_ERROR_LINES = 3
COMPACT_PROMPT = (
    "Create a factual technical checkpoint of the work completed in the turns above so execution can continue "
    "cleanly after context compaction without re-reading unchanged files.\n"
    "Do not call any tools in this reply. Write plain text with these five sections in order:\n"
    "1. Progress & Current State\n"
    "2. Technical Decisions & Invariants Verified\n"
    "3. Files Read or Modified (exact workspace paths and current state)\n"
    "4. Commands & Test Results (exact commands, exit codes, and remaining failures)\n"
    "5. Concrete Next Step"
)


def context_window_for(model: str) -> int:
    """Return the configured context window for `model` matching context-policy.json."""
    m = str(model or "").strip().lower()
    if "inkling-2-mini" in m:
        return 262_144
    if "glm-5-turbo" in m:
        return 204_800
    if m.startswith("claude-haiku-"):
        return 200_000
    if m.startswith(("anthropic-glm-5-", "anthropic-morph-", "anthropic-local-flash-next")):
        return 1_048_576
    return 1_000_000


def compact_threshold_for(model: str) -> int:
    """Autocompact at 65,536 for local models, and at most 200,000 for cloud models."""
    m = str(model or "").strip().lower()
    if "inkling-2-mini" in m or m.startswith("anthropic-local-"):
        return LOCAL_COMPACT_THRESHOLD
    return min(context_window_for(model) // 2, CLOUD_COMPACT_THRESHOLD)


def _is_ephemeral_cache_path(path: str) -> bool:
    """True when `path` is a known ephemeral build/test cache file or directory."""
    norm = str(path or "").replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.strip("/")
    if not norm:
        return False
    for rel_file in EPHEMERAL_CACHE_FILES:
        if norm == rel_file or norm.endswith("/" + rel_file):
            return True
    for rel_dir in EPHEMERAL_CACHE_DIRS:
        if (
            norm == rel_dir
            or norm.startswith(rel_dir + "/")
            or ("/" + rel_dir + "/") in norm
            or norm.endswith("/" + rel_dir)
        ):
            return True
    return False


def _format_fence_detail(
    reverted: list[str],
    errors: list[str],
    *,
    max_paths: int = FENCE_DETAIL_MAX_PATHS,
    max_chars: int = FENCE_DETAIL_MAX_CHARS,
) -> str:
    """Format a bounded lease-fence error detail string (<= max_chars, <= max_paths listed)."""
    parts: list[str] = []
    if reverted:
        shown = reverted[:max_paths]
        extra = len(reverted) - len(shown)
        reverted_str = ", ".join(shown)
        if extra > 0:
            reverted_str += f" (+{extra} more)"
        parts.append(f"reverted {reverted_str}")
    parts.extend(errors)
    detail = "; ".join(parts)
    if len(detail) > max_chars:
        suffix = "...[truncated]"
        detail = detail[: max(0, max_chars - len(suffix))] + suffix
    return detail


def _bound_inline_quality_block(note: str, max_lines: int, max_chars: int) -> str:
    """Cap a formatted inline quality block at `max_lines` lines and `max_chars` characters."""
    if not note or max_lines <= 0 or max_chars <= 0:
        return ""
    kept: list[str] = []
    used = 0
    for line in note.splitlines():
        if len(kept) >= max_lines:
            break
        sep = 1 if kept else 0
        if used + sep + len(line) > max_chars:
            if kept:
                break
            line = line[:max_chars]
        kept.append(line)
        used += sep + len(line)
    return "\n".join(kept)


def _value_chars(obj: Any) -> int:
    if isinstance(obj, str):
        return len(obj)
    if isinstance(obj, list):
        return sum(_value_chars(x) for x in obj)
    if isinstance(obj, dict):
        return sum(len(str(k)) + _value_chars(v) for k, v in obj.items() if k != "cache_control")
    return 0


def estimate_context_tokens(system: list[dict], messages: list[dict]) -> int:
    """Conservative UTF-8 token estimate (~4 chars/token) across system and message blocks."""
    return (_value_chars(system) + _value_chars(messages)) // 4


def _deterministic_checkpoint(messages: list[dict]) -> str:
    """Loss-minimizing structural fallback summary when an LLM summary turn is unavailable."""
    notes: list[str] = []
    files: list[str] = []
    cmds: list[str] = []
    results_tail: list[str] = []
    for msg in messages:
        content = msg.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]
        for b in blocks:
            if not isinstance(b, dict):
                continue
            btype = b.get("type")
            if btype == "text":
                txt = str(b.get("text") or "").strip()
                if txt:
                    notes.append(txt[:400])
            elif btype == "tool_use":
                name = str(b.get("name") or "?")
                inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                if name in ("read_file", "write_file", "edit_file", "list_dir", "grep_files"):
                    p = str(inp.get("path") or inp.get("pattern") or ".")
                    entry = f"{name}({p})"
                    if entry not in files:
                        files.append(entry)
                elif name == "bash":
                    cmds.append(str(inp.get("command") or "")[:240])
                else:
                    cmds.append(f"{name}({inp.get('action', '')})")
            elif btype == "tool_result":
                raw = str(b.get("content") or "").strip()
                if raw:
                    lines = raw.splitlines()
                    head = " | ".join(lines[:3])[:240]
                    tail = (" ... " + " | ".join(lines[-2:])[:200]) if len(lines) > 3 else ""
                    results_tail.append(head + tail)
    return "\n".join([
        "1. Progress & Current State",
        *(f"- {n}" for n in (notes[-8:] or ["Completed earlier exploration and edits."])),
        "2. Technical Decisions & Invariants Verified",
        "- Preserved original brief, owned-path lease boundaries, and recent verbatim turns.",
        "3. Files Read or Modified",
        *(f"- {f}" for f in (files[-25:] or ["(none recorded)"])),
        "4. Commands & Test Results",
        *(f"- cmd: {c}" for c in cmds[-12:]),
        *(f"- out: {r}" for r in results_tail[-10:]),
        "5. Concrete Next Step",
        "- Continue from the verbatim recent turns below until acceptance and receipt succeed.",
    ])


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None


@dataclass
class HarnessResult:
    final_text: str = ""
    exit_code: int = 0
    timed_out: bool = False
    turns: int = 0
    usage: Usage = field(default_factory=Usage)
    rewrite_usage: dict = field(default_factory=dict)      # the model and the tokens of the small receipt call


# ---- errors and redaction ----------------------------------------------------------------


class HttpError(Exception):
    """The endpoint answered with an error status."""

    def __init__(self, status: int, body: str = "", retry_after: float | None = None):
        super().__init__(f"HTTP {status}: {body}")
        self.status, self.body, self.retry_after = status, body, retry_after


class ProtocolError(Exception):
    """The endpoint answer was not valid JSON or not an object."""


class ToolError(Exception):
    """A tool refused its input. The message goes back to the model."""


def redact(text: str, secrets: Iterable[str]) -> str:
    """Replace every secret of 4 characters or more with a marker."""
    for secret in secrets:
        if isinstance(secret, str) and len(secret) >= 4:
            text = text.replace(secret, "[redacted]")
    return text


def _secrets(env: dict[str, str]) -> list[str]:
    out = [env.get("CLAUDE_MUX_API_KEY", "")]
    try:
        extra = json.loads(env.get("CLAUDE_MUX_HEADERS") or "{}")
    except ValueError:
        extra = {}
    if isinstance(extra, dict):
        out += [v for v in extra.values() if isinstance(v, str)]
    return [s for s in out if s]


class HttpTransport:
    """Raw HTTP transport. It reads the endpoint from the environment and never logs a key."""

    def __init__(self, timeout: float = 1200.0, env: dict[str, str] | None = None):
        env = dict(os.environ if env is None else env)
        self.base = (env.get("CLAUDE_MUX_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self._secrets = _secrets(env)
        self.broker = env.get("CLAUDE_MUX_BROKER") or None
        self.headers = {"Content-Type": "application/json", "anthropic-version": API_VERSION}
        raw = env.get("CLAUDE_MUX_HEADERS")
        if raw:
            try:
                extra = json.loads(raw)
            except ValueError:
                raise ValueError("CLAUDE_MUX_HEADERS is not valid JSON") from None
            if not isinstance(extra, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                      for k, v in extra.items()):
                raise ValueError("CLAUDE_MUX_HEADERS must be a JSON object of strings")
            self.headers.update(extra)
        if env.get("CLAUDE_MUX_API_KEY"):
            self.headers["Authorization"] = f"Bearer {env['CLAUDE_MUX_API_KEY']}"

    def _via_broker(self, payload: dict) -> str:
        """Send through the private credential broker. The child holds only a random token."""
        from . import credentials
        try:
            status, headers, raw = credentials.post(self.broker, self.headers["Authorization"].split(" ", 1)[1],
                                                    payload, {"Content-Type": "application/json",
                                                              "anthropic-version": API_VERSION}, self.timeout)
        except (TimeoutError, OSError, ValueError) as exc:
            if isinstance(exc, TimeoutError):
                raise TimeoutError("request timed out") from None
            raise ProtocolError(redact(f"transport failure: {exc}", self._secrets)) from None
        text = raw.decode("utf-8", errors="replace")
        if headers.get(credentials.TIMEOUT_HEADER):
            raise TimeoutError("request timed out")
        if headers.get(credentials.TRANSPORT_HEADER):
            raise ProtocolError(redact(headers[credentials.TRANSPORT_HEADER], self._secrets))
        if status >= 400:
            retry = None
            try:
                retry = float(headers.get("Retry-After")) if headers.get("Retry-After") else None
            except (TypeError, ValueError):
                pass
            raise HttpError(status, redact(text[:500], self._secrets), retry)
        return text

    def __call__(self, payload: dict) -> dict:
        if self.broker:
            body = self._via_broker(payload)
            try:
                doc = json.loads(body)
            except ValueError:
                raise ProtocolError("endpoint returned invalid JSON") from None
            if not isinstance(doc, dict):
                raise ProtocolError("endpoint returned a non-object answer")
            return doc
        req = urllib.request.Request(f"{self.base}/v1/messages", data=json.dumps(payload).encode("utf-8"),
                                     headers=self.headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            text = redact(exc.read().decode("utf-8", errors="replace")[:500], self._secrets)
            retry = None
            try:
                retry = float(exc.headers.get("Retry-After")) if exc.headers else None
            except (TypeError, ValueError):
                pass
            raise HttpError(exc.code, text, retry) from None
        except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as exc:
            if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
                raise TimeoutError("request timed out") from None
            raise ProtocolError(redact(f"transport failure: {exc}", self._secrets)) from None
        try:
            doc = json.loads(body)
        except ValueError:
            raise ProtocolError("endpoint returned invalid JSON") from None
        if not isinstance(doc, dict):
            raise ProtocolError("endpoint returned a non-object answer")
        return doc


# ---- usage -------------------------------------------------------------------------------


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def parse_usage(raw: Any) -> Usage:
    """Map one response usage object. An absent or invalid field stays None, never zero."""
    if not isinstance(raw, dict):
        return Usage()
    return Usage(_count(raw.get("input_tokens")), _count(raw.get("output_tokens")),
                 _count(raw.get("cache_read_input_tokens")), _count(raw.get("cache_creation_input_tokens")))


def _add(a: int | None, b: int | None) -> int | None:
    return None if a is None and b is None else (a or 0) + (b or 0)


def add_usage(a: Usage, b: Usage) -> Usage:
    return Usage(_add(a.input_tokens, b.input_tokens), _add(a.output_tokens, b.output_tokens),
                 _add(a.cache_read, b.cache_read), _add(a.cache_write, b.cache_write))


# ---- tools and request building ----------------------------------------------------------


def _tool(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": props, "required": required}}


_S = {"type": "string"}
_I = {"type": "integer"}
TOOLS: list[dict] = [
    _tool("bash", "Run one bash command in the workspace. Writes outside leased paths are reverted.",
          {"command": _S, "timeout_sec": _I}, ["command"]),
    _tool("read_file", "Read numbered lines of a workspace file. Limit 400 lines.",
          {"path": _S, "start_line": _I, "end_line": _I}, ["path"]),
    _tool("write_file", "Create or overwrite a leased workspace file.", {"path": _S, "content": _S},
          ["path", "content"]),
    _tool("edit_file", "Replace one exact unique text in a leased workspace file.",
          {"path": _S, "old_text": _S, "new_text": _S}, ["path", "old_text", "new_text"]),
    _tool("list_dir", "List one workspace directory.", {"path": _S}, []),
    _tool("grep_files", "Search workspace files with a regex.", {"pattern": _S, "path": _S}, ["pattern"]),
    _tool("services", "Start, inspect or stop the services (servers, databases) that the brief grants. "
          "up {names, source: worktree or commit:<sha>} blocks until ready and returns endpoints. "
          "status, logs {name, tail} and down {names} act on the running services. In bash, run "
          "jbi-svc-port <name> to print the 127.0.0.1 port of a running service.",
          {"action": {"type": "string", "enum": ["up", "status", "logs", "down"]},
           "names": {"type": "array", "items": _S}, "source": _S, "name": _S, "tail": _I},
          ["action"]),
]
TOOL_NAMES = tuple(t["name"] for t in TOOLS)

SYSTEM_RULES = (
    "You work in one workspace through exactly seven tools, in this order: bash, read_file, write_file, "
    "edit_file, list_dir, grep_files, services.\n"
    "A lease limits every write. A write outside the leased paths fails or reverts.\n"
    "Never run git stash. Never write outside the workspace.\n"
    "The bash sandbox has no network and no host home directory. Start a server or a database only "
    "through the services tool; a granted service is reachable at 127.0.0.1 inside bash.\n"
    "Follow the brief exactly. When done, make the first line of your final answer: "
    "BRIEF <task> | <sha-or-uncommitted> | PASS or FAIL."
)
STABLE_BRIEF_CONTEXT = "The brief follows in the next block. Treat it as the only task."


# A brief with a lost section gave 54 empty Gemini receipts (audit R1). Each transport checks the text it sends.
BRIEF_SECTIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Goal", re.compile(r"^## Goal\s*$", re.M)),
    ("Step", re.compile(r"^Step \d+\. \S", re.M)),
    ("Acceptance", re.compile(r"^## Acceptance\s*$", re.M)),
    ("Receipt", re.compile(r"^## Receipt\s*$", re.M)),
)


def missing_sections(text: str) -> list[str]:
    """The names of the brief sections that `text` does not hold."""
    return [name for name, pattern in BRIEF_SECTIONS if not pattern.search(text)]


def section_refusal(missing: list[str]) -> str:
    return f"brief refused: the prompt to the model has no {', '.join(missing)} section"


def message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "\n".join(str(b.get("text") or "") for b in content or () if isinstance(b, dict))


def build_system(repo_context: str = "", frozen_contracts: str = "") -> list[dict]:
    """One system block: invariant rules, then repo context, then frozen contracts. No volatile text."""
    parts = [SYSTEM_RULES] + [p for p in (repo_context, frozen_contracts) if p and p.strip()]
    return [{"type": "text", "text": "\n\n".join(parts), "cache_control": dict(EPHEMERAL)}]


def build_user_content(brief: str, first: bool) -> list[dict]:
    """The first message holds the stable prefix block (cache-marked), then the volatile task block."""
    if first:
        if SHARED_PREFIX_END_MARKER in brief:
            stable_part, volatile_part = brief.split(SHARED_PREFIX_END_MARKER, 1)
            stable_text = stable_part.strip()
            volatile_text = volatile_part.lstrip("\r\n")
            prefix_block = f"{STABLE_BRIEF_CONTEXT}\n\n{stable_text}" if stable_text else STABLE_BRIEF_CONTEXT
            task = "Brief:\n" + (volatile_text if volatile_text.strip() else "(empty)")
            return [{"type": "text", "text": prefix_block, "cache_control": dict(EPHEMERAL)},
                    {"type": "text", "text": task}]
        task = "Brief:\n" + (brief if brief.strip() else "(empty)")
        return [{"type": "text", "text": STABLE_BRIEF_CONTEXT, "cache_control": dict(EPHEMERAL)},
                {"type": "text", "text": task}]
    cleaned = brief.replace(SHARED_PREFIX_END_MARKER, "")
    task = "Brief:\n" + (cleaned if cleaned.strip() else "(empty)")
    return [{"type": "text", "text": task}]


def strip_marks(messages: list[dict]) -> list[dict]:
    """Deep copy of `messages` without any cache_control key."""
    out = copy.deepcopy(messages)
    for msg in out:
        if isinstance(msg.get("content"), list):
            for block in msg["content"]:
                if isinstance(block, dict):
                    block.pop("cache_control", None)
    return out


def _markable(block: Any) -> bool:
    if not isinstance(block, dict):
        return False
    if block.get("type") == "text":
        return bool(str(block.get("text") or "").strip())
    if block.get("type") == "tool_result":
        return bool(block.get("content"))
    return False


def apply_cache_marks(messages: list[dict]) -> list[dict]:
    """Deep copy with two marks: the end of the shared stable prefix in message 0, and the last block.

    A mark never lands on tool_use, thinking, or empty content."""
    out = strip_marks(messages)
    if not out:
        return out
    first = out[0].get("content")
    if isinstance(first, list) and first:
        # Place the prefix breakpoint at the end of the shared stable prefix block,
        # not wasted on a tiny 13-token constant when a larger shared prefix block follows.
        prefix_idx = 0
        if (
            len(first) >= 3
            and isinstance(first[0], dict)
            and str(first[0].get("text") or "").strip() == STABLE_BRIEF_CONTEXT
            and _markable(first[1])
        ):
            prefix_idx = 1
        if _markable(first[prefix_idx]):
            first[prefix_idx]["cache_control"] = dict(EPHEMERAL)
    last = out[-1].get("content")
    if isinstance(last, list):
        for block in reversed(last):
            if _markable(block):
                block["cache_control"] = dict(EPHEMERAL)
                break
    return out


def build_payload(*, model: str, max_tokens: int, effort: str, system: list[dict],
                  messages: list[dict], tools: list[dict] | None = None) -> dict:
    payload = {"model": model, "max_tokens": max_tokens, "output_config": {"effort": effort},
               "system": system, "messages": apply_cache_marks(messages),
               "cache_control": dict(EPHEMERAL)}
    resolved_tools = TOOLS if tools is None else tools
    if resolved_tools:
        payload["tools"] = resolved_tools
    return payload


def count_marks(payload: dict) -> int:
    """Count explicit cache_control marks in system and messages, plus the top-level one."""
    total = 1 if "cache_control" in payload else 0
    for block in payload.get("system", []):
        total += 1 if isinstance(block, dict) and "cache_control" in block else 0
    for msg in payload.get("messages", []):
        for block in msg.get("content", []) if isinstance(msg.get("content"), list) else []:
            total += 1 if isinstance(block, dict) and "cache_control" in block else 0
    return total


# ---- paths and the bash fence ------------------------------------------------------------


_COMPANION_EXTS = frozenset({".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".py"})
_COMPANION_FORBIDDEN_SUBPARTS = frozenset({
    "controller", "module", "service", "entity", "adapter", "resolver", "gateway",
})


def _companion_owned(normalized: str, owns: Iterable[str]) -> bool:
    """Allow companion helper/test modules in the same parent dir as an explicitly owned file."""
    text = normalized.strip()
    if len(text) > 1 and text[0] == text[-1] == '"':
        text = text[1:-1]
    normalized = text[2:] if text.startswith("./") else text
    if not normalized or normalized.startswith("/") or ".." in normalized.split("/"):
        return False
    cand_parent, _, cand_name = normalized.rpartition("/")
    for raw in owns:
        raw_text = raw.strip()
        if len(raw_text) > 1 and raw_text[0] == raw_text[-1] == '"':
            raw_text = raw_text[1:-1]
        cleaned = raw_text[2:] if raw_text.startswith("./") else raw_text
        if not cleaned or cleaned.endswith("/"):
            continue
        pattern = cleaned.rstrip("/")
        if any(ch in pattern for ch in "*?[") or ".." in pattern.split("/"):
            continue
        own_parent, _, own_name = pattern.rpartition("/")
        stem, ext = os.path.splitext(own_name)
        if ext not in _COMPANION_EXTS or len(stem) < 3 or stem in {"index", "main"}:
            continue
        if cand_parent == own_parent:
            cand_stem, cand_ext = os.path.splitext(cand_name)
            if cand_ext == ext and cand_stem.startswith(stem + "."):
                subpart = cand_stem[len(stem) + 1:]
                parts = subpart.split(".")
                if subpart and all(parts) and not any(part.lower() in _COMPANION_FORBIDDEN_SUBPARTS for part in parts):
                    return True
        test_parent = f"{own_parent}/__tests__" if own_parent else "__tests__"
        if cand_parent == test_parent:
            for suffix in (f".spec{ext}", f".test{ext}"):
                if cand_name.startswith(stem) and cand_name.endswith(suffix) and len(cand_name) >= len(stem) + len(suffix):
                    return True
    return False


def _strip_dot_slash(text: str) -> str:
    """Strip only leading `./` prefixes without removing leading dots from dot-directories."""
    while text.startswith("./"):
        text = text.removeprefix("./")
    return text


def _path_declared(path: str, patterns: Iterable[str]) -> bool:
    """True when `path` directly matches an entry, directory prefix, or glob in `patterns`."""
    clean = _strip_dot_slash(str(path or "").strip().replace("\\", "/"))
    if not clean:
        return False
    for raw in patterns:
        pat = _strip_dot_slash(str(raw or "").strip().replace("\\", "/")).rstrip("/")
        if not pat:
            continue
        if clean == pat or clean.startswith(pat + "/"):
            return True
        if pat.endswith("/**"):
            prefix = pat[:-3].rstrip("/")
            if not prefix or clean == prefix or clean.startswith(prefix + "/"):
                return True
        if any(ch in pat for ch in "*?[") and fnmatch.fnmatchcase(clean, pat):
            return True
    return False


def path_matches(path: str, owns: Iterable[str]) -> bool:
    """True when `path` equals an owns entry, sits under it, matches its glob, or is a companion."""
    owns_list = list(owns)
    for pattern in owns_list:
        if path == pattern or path.startswith(pattern + "/"):
            return True
        if any(ch in pattern for ch in "*?[") and fnmatch.fnmatchcase(path, pattern):
            return True
    return _companion_owned(path, owns_list)


def inside(root: Path, target: Path) -> bool:
    try:
        target.relative_to(root)
    except ValueError:
        return False
    return True


WRITERS = frozenset({"sed", "cp", "mv", "mkdir", "touch", "rm", "rmdir", "ln", "install", "chmod", "chown",
                     "chgrp", "dd", "truncate", "rsync", "find", "tee", "patch", "unlink", "shred", "cd",
                     "pushd", "git", "tar", "unzip", "curl", "wget", "sort", "uniq", "iconv"})
WRAPPERS = frozenset({"env", "nohup", "nice", "time", "timeout", "exec", "command", "builtin", "xargs",
                      "stdbuf", "setsid", "taskset", "ionice", "chrt", "schedtool", "numactl", "setpriv",
                      "strace", "ltrace", "watch", "script", "parallel",
                      "prlimit", "setarch", "linux64", "flock", "choom", "capsh",
                      "unshare", "aa-exec", "nsenter", "eatmydata", "fakeroot", "dbus-run-session",
                      "ssh-agent", "systemd-cat"})
# Interpreter modules whose own arguments are code or code paths.
EXEC_MODULES = frozenset({"timeit", "runpy", "trace", "profile", "cProfile", "pdb", "doctest",
                          "code", "ensurepip", "pydoc"})
# Assignments that inject unchecked code or loaders into the interpreter.
INJECTION_VARS = frozenset({"BASH_ENV", "ENV", "PYTHONSTARTUP", "PYTHONHOME", "PERLLIB", "PERL5LIB",
                            "PERL5OPT", "NODE_OPTIONS", "NODE_PATH", "RUBYOPT", "RUBYLIB", "LD_PRELOAD",
                            "LD_LIBRARY_PATH", "ZDOTDIR"})
SYSTEM_BIN_PREFIXES = ("/bin/", "/usr/bin/", "/usr/sbin/", "/sbin/", "/usr/games/", "/snap/bin/")
# A session that sleeps keeps its model slot. On 2026-12-26 the only local implementer asked for 69 minutes of
# sleep to wait for a quiet host. Short sleeps, such as a poll for a server, do not count.
SLEEP_BUDGET_SEC = 900
SLEEP_COUNT_MIN_SEC = 20
_SLEEP_RE = re.compile(r"(?:^|[;&|(\n]|\bdo\b|\bthen\b)\s*sleep\s+(\d+(?:\.\d+)?)([smh]?)(?=\s|[;&|)]|$)")


def sleep_seconds(cmd: str) -> float:
    """The seconds that the `sleep` commands of one shell command ask for. A loop counts one time."""
    return sum(float(n) * {"": 1, "s": 1, "m": 60, "h": 3600}[u] for n, u in _SLEEP_RE.findall(cmd))


SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ash", "ksh", "mksh", "yash", "csh", "tcsh", "fish",
                    "rbash"})
# Writers whose execution can put content into a file the same command later runs.
EXEC_WRITERS = WRITERS - {"git"}


def _segment_writer(words: list[str]) -> bool:
    """True when the segment runs a worktree-writing program. A busybox prefix
    counts: `busybox tee x` writes just like `tee x`."""
    first = _first_command(words)
    if first == "busybox":
        rest = [w for w in words[_first_command_index(words) + 1:] if w != "--"]
        first = os.path.basename(rest[0]) if rest else ""
    return first in EXEC_WRITERS


def _first_command_index(words: list[str]) -> int:
    i = 0
    while i < len(words) and "=" in words[i] and not words[i].startswith("-"):
        i += 1
    return min(i, len(words))


SCRIPT_REFUSAL = "interpreter script files cannot be checked; use shell commands"
INTERPRETERS = frozenset({"node", "perl", "ruby", "bash", "sh", "zsh", "php", "lua", "awk"})
KNOWN_COMMANDS = WRITERS | WRAPPERS | INTERPRETERS | SHELLS | {
    "git", "find", "tee", "mkdir", "rmdir", "busybox", ".", "source",
    "sudo", "su", "doas", "eval"}
SAFE_DEV = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr"})
SEPARATORS = frozenset({";", "&&", "||", "|", "&", "(", ")", "|&"})
REDIRECTS = frozenset({">", ">>", ">|", "&>", "&>>", ">&", "<>"})
ABS_IN_CODE = re.compile(r"(?<![\w.:/])/(?!dev/(?:null|stdout|stderr)\b)[A-Za-z0-9_.~-]+")
DOTDOT_IN_CODE = re.compile(r"(?:^|[\s'\"=(,\[])\.\.(?:/|$|[\s'\")\],])")
STASH = re.compile(r"\bgit\b[^\n;&|]*\bstash\b")
FIND_TERM = ""  # stands in for the escaped or quoted `;` find terminator
FIND_PLACE = ""  # stands in for a `{}` argument inside a find exec payload


def _first_command(words: list[str]) -> str:
    """The basename of the first word that is not an assignment or a flag."""
    i = 0
    while i < len(words) and "=" in words[i] and not words[i].startswith("-"):
        i += 1
    if i >= len(words):
        return ""
    return os.path.basename(words[i])


def _writes_inside(root: Path, command: str) -> bool:
    """True when the command string writes into the worktree: redirects,
    executing writers, or nested shell -c strings that write. It detects the
    writes an outer script or module read must not trust."""
    try:
        lex = shlex.shlex(_token_text(command), posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return True
    for j, tok in enumerate(tokens):
        if tok in REDIRECTS and j + 1 < len(tokens):
            target = tokens[j + 1]
            if (tok == ">&" and (target.isdigit() or target == "-")) or target in SAFE_DEV:
                continue
            stripped = target.replace("${TMPDIR}", "").replace("$TMPDIR", "")
            if not stripped:
                continue
            probe = Path(stripped if stripped.startswith("/") else root / stripped)
            if inside(root, Path(os.path.realpath(probe))):
                return True
    for words in _split_segments(tokens):
        if _segment_writer(words):
            return True
        inner = _inner_command_string(words)
        if inner is not None and _writes_inside(root, inner):
            return True
    return False


def _inner_command_string(words: list[str]) -> str | None:
    """The command string a shell segment carries with -c, if any."""
    for k, word in enumerate(words):
        if word == "-c" or re.fullmatch(r"-[A-Za-z0-9]*c", word):
            if k + 1 < len(words) and not words[k + 1].startswith("-"):
                return words[k + 1]
    return None


def _split_segments(tokens: list[str]) -> list[list[str]]:
    segment: list[str] = []
    segments: list[list[str]] = []
    for tok in tokens:
        if tok in SEPARATORS:
            segments.append(segment)
            segment = []
        elif not set(tok) <= set("<>&|;()"):
            segment.append(tok)
    segments.append(segment)
    return segments


def _token_text(command: str) -> str:
    text = _plain_newlines(command)
    for pattern in ("\\;", "';'", '";"'):
        text = text.replace(pattern, FIND_TERM)
    return text


SAFE_GIT = ("-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "diff.external=")
DISCOVERY_GIT = ("--no-optional-locks", "-c", "protocol.file.allow=never")
_GIT_GLOBAL_VALUE_FLAGS = frozenset({
    "-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env", "--attr-source",
})


def _safe_diff_args(args: tuple[str, ...]) -> tuple[str, ...]:
    """Give each `git diff` the flags `--no-ext-diff` and `--no-textconv`.

    `SAFE_GIT` sets `-c diff.external=`. Without `--no-ext-diff` on `diff`, Git tries to run an
    empty external diff tool and exits 128 on patch diffs. `--no-textconv` disables textconv
    filters (including `.git/info/attributes`). Only options before `--` are inspected."""
    idx = 0
    while idx < len(args) and args[idx].startswith("-") and args[idx] != "--":
        idx += 2 if args[idx] in _GIT_GLOBAL_VALUE_FLAGS else 1
    if idx >= len(args) or args[idx] != "diff":
        return args
    tail = args[idx + 1:]
    opts = tail[:tail.index("--")] if "--" in tail else tail
    extra = tuple(f for f in ("--no-ext-diff", "--no-textconv") if f not in opts)
    if not extra:
        return args
    return (*args[:idx + 1], *extra, *tail)


def host_git_argv(*args: str, work_tree: Path | str | None = None, git_dir: Path | str | None = None,
                  discovery: bool = True) -> list[str]:
    """Build a Git argument list for fixed host code.

    Adds `--no-ext-diff` and `--no-textconv` to `diff` calls because `SAFE_GIT` sets `-c diff.external=`.
    The caller must authorize writes and pin storage before an agent can edit the worktree."""
    argv = ["git", *SAFE_GIT,
            "--attr-source=4b825dc642cb6eb9a060e54bf8d69288fbee4904",
            "-c", "core.attributesFile=/dev/null", "-c", "core.untrackedCache=false",
            "-c", "commit.gpgSign=false", "-c", "gpg.program=true", "-c", "core.pager=cat"]
    if discovery:
        argv += list(DISCOVERY_GIT)
    if git_dir is not None:
        argv += [f"--git-dir={git_dir}"]
        if work_tree is not None:
            argv += [f"--work-tree={work_tree}"]
    elif work_tree is not None:
        argv += ["-C", str(work_tree)]
    return argv + list(_safe_diff_args(args))


def _augment_user_path(raw_path: str, home: str) -> str:
    """Include standard user tool directories (local bin, cargo, nvm node) when present."""
    if not home:
        return raw_path
    parts = [p for p in raw_path.split(":") if p]
    seen = set(parts)
    extra: list[str] = []
    home_path = Path(home)
    nvm_dir = home_path / ".nvm" / "versions" / "node"
    if nvm_dir.is_dir():
        try:
            versions = sorted((p / "bin" for p in nvm_dir.iterdir() if (p / "bin").is_dir()), reverse=True)
            if versions:
                extra.append(str(versions[0]))
        except OSError:
            pass
    for rel in (".local/bin", ".cargo/bin"):
        cand = home_path / rel
        if cand.is_dir():
            extra.append(str(cand))
    prepend = [p for p in extra if p not in seen]
    return ":".join(prepend + parts) if prepend else raw_path


def fence_env() -> dict[str, str]:
    """The environment of a fenced shell. It holds no credential."""
    env = {k: os.environ[k] for k in CHILD_ENV if k in os.environ}
    env["PATH"] = _augment_user_path(env.get("PATH", "/usr/bin:/bin"), env.get("HOME", ""))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def host_git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in CHILD_ENV or k.startswith("LC_")}
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"})
    return env


class GuardError(Exception):
    """The fence cannot parse or cannot safely repair a state."""


def _plain_newlines(cmd: str) -> str:
    """Replace unquoted newlines with ';'. Quotes and backslashes keep their
    meaning. A '#' outside quotes comments to end of line, and the newline
    after it still separates commands."""
    out, quote, i = [], "", 0
    while i < len(cmd):
        ch = cmd[i]
        if ch == "\\" and quote != "'" and i + 1 < len(cmd):
            out.append(cmd[i:i + 2])
            i += 2
            continue
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "#":
            while i < len(cmd) and cmd[i] != "\n":
                i += 1
            continue
        elif ch == "\n":
            ch = " ; "
        out.append(ch)
        i += 1
    return "".join(out)


def _lex(command: str) -> list[str]:
    """The fence's shell tokens of one command. It raises ValueError when the command is unparseable."""
    text = _plain_newlines(command)
    for pattern in ("\\;", "';'", '";"'):
        text = text.replace(pattern, FIND_TERM)
    lex = shlex.shlex(text, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    return list(lex)


_ACCEPTANCE_SAFE = re.compile(r"[ -~\t]*")       # printable ASCII and tab only


def normalize_acceptance(command: str | None) -> str:
    """The acceptance command as the exact text bash will run, or "" when it cannot match safely.

    Only leading and trailing spaces and tabs are stripped. Nothing inside is changed: bash splits
    words only on space, tab and newline, so a CR, VT, FF or a Unicode space is part of a word.
    Verifier F1 (2026-11-30): collapsing whitespace with str.split() let `<acceptance>\r` match while
    bash ran the file `...test.ts\r`, which the agent can create. A command with any byte outside
    printable ASCII and tab (a newline included) never matches."""
    text = str(command or "").strip(" \t")
    return text if _ACCEPTANCE_SAFE.fullmatch(text) else ""


_SEQUENCE_SEPARATORS = ("&&", "||", ";")
# Wrappers an agent may put around its own acceptance (main sb 29526). Exact text, ASCII only.
_CD_PREFIX = re.compile(r"cd ([A-Za-z0-9_./-]+) && ")
_FILTER_SUFFIX = re.compile(r"(?: \| (?:tail|head|grep)(?: [A-Za-z0-9_./,:=+-]+)*)+$")
_STDERR_SUFFIX = re.compile(r" 2>&1$")

# Builtins whose effect lasts past their own part: the directory, the environment, options, functions.
_STATE_BUILTINS = frozenset({"cd", "pushd", "popd", "export", "unset", "set", "shopt", "source", ".",
                             "alias", "unalias", "declare", "typeset", "local", "readonly", "umask",
                             "eval", "exec", "trap", "hash", "enable", "builtin", "command", "ulimit"})


def _changes_shell_state(tokens: list[str]) -> bool:
    """True when the part can change state that a later part reads: a state builtin, or a bare
    `NAME=value` assignment with no command after it."""
    i = _first_command_index(tokens)
    if i >= len(tokens):
        return bool(tokens)                         # assignments only: they set shell variables
    return os.path.basename(tokens[i]) in _STATE_BUILTINS


def acceptance_parts(acceptance: str) -> dict[str, list[str]]:
    """Exact text -> tokens for the whole acceptance and, when it is a plain sequence, each part.

    Main, 2026-11-30 (L01-B7): an agent must be able to run one part of its task's own acceptance
    chain, for example only `node --import tsx scripts/v1-launch/check-l01-library.ts --help`.
    A part is the author's exact text between two top-level `&&`, `||` or `;` (outer spaces and
    tabs stripped). A part is kept only when it lexes to exactly its own tokens and holds no
    separator. An acceptance with a pipe, `&`, a subshell or `|&` gives only the whole command,
    because those parts are not separate commands. Every other fence check still runs on a match."""
    if not acceptance:
        return {}
    try:
        whole = _lex(acceptance)
    except ValueError:
        return {}
    out: dict[str, list[str]] = {acceptance: whole}
    if not any(t in _SEQUENCE_SEPARATORS for t in whole):
        return out
    if any(t in SEPARATORS and t not in _SEQUENCE_SEPARATORS for t in whole):
        return out
    # Split the raw text at each top-level separator: walk the text and the tokens together. A token
    # that is a separator lexes from the same characters, so find it after the previous part.
    expected: list[list[str]] = [[]]
    for t in whole:
        if t in _SEQUENCE_SEPARATORS:
            expected.append([])
        else:
            expected[-1].append(t)
    pattern = re.compile(r"\s*(?:&&|\|\||;)\s*")
    pieces = pattern.split(acceptance)
    if len(pieces) != len(expected):
        return out                                  # a separator inside quotes: no parts, whole only
    # Verifier P1 (2026-11-30): a later part depends on the state an earlier part sets. `node b.ts` from
    # `cd sub && node b.ts` runs ./b.ts at the root, and from `cp x b.ts && node b.ts` it loses the
    # writer taint the whole command gets. So a chain with a state change, a writer or a redirect
    # gives only the whole command.
    if any(_changes_shell_state(tokens) or _segment_writer(tokens) or any(t in REDIRECTS for t in tokens)
           for tokens in expected):
        return out
    for text, tokens in zip(pieces, expected):
        part = text.strip(" \t")
        try:
            if part and normalize_acceptance(part) == part and _lex(part) == tokens and tokens:
                out[part] = tokens
        except ValueError:
            continue
    return out


def _strip_heredocs(cmd: str) -> str:
    lines, out, end = cmd.split("\n"), [], None
    for line in lines:
        if end is not None:
            if line.strip() == end:
                end = None
            continue
        out.append(line)
        m = re.search(r"<<-?\s*['\"]?(\w+)['\"]?", line)
        if m:
            end = m.group(1)
    return "\n".join(out)


def parse_status(raw: bytes) -> list[tuple[str, str, str | None]]:
    """Exact parser for `git status --porcelain=v1 -z`. Returns (xy, path, original path or None)."""
    parts = raw.split(b"\0")
    out: list[tuple[str, str, str | None]] = []
    i = 0
    while i < len(parts):
        entry = parts[i]
        i += 1
        if not entry:
            continue
        if len(entry) < 4 or entry[2:3] != b" ":
            raise GuardError("unparseable git status entry")
        xy, path = entry[:2].decode("ascii", "replace"), entry[3:].decode("utf-8", "surrogateescape")
        orig = None
        if "R" in xy or "C" in xy:
            if i >= len(parts) or not parts[i]:
                raise GuardError("rename entry lacks its origin path")
            orig = parts[i].decode("utf-8", "surrogateescape")
            i += 1
        out.append((xy, path, orig))
    return out


# Jest writes this folder again when it is absent. The guard keeps a copy of each ignored file in memory and
# reads each one after every command (2026-12-28: a cache of 5.9 GB took 5.5 GB and 60 s for each command).
CACHE_DIRS = (".jest-cache",)
CACHE_LIMIT_BYTES = 400_000_000
# The copies of removed files that one session keeps. The oldest goes first, so a session never stops at this limit.
FENCE_SAVES = 20                    # one removal over the size limit gets no copy, and its files stay
FENCE_SAVE_BYTES = 200_000_000


def _tree_bytes(top: Path, limit: int) -> int:
    """The size of the files under `top`. The count stops when it is over `limit`."""
    total = 0
    for base, _dirs, names in os.walk(top, followlinks=False):
        for name in names:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(base, name)).st_size
        if total > limit:
            break
    return total


RECORD_DIR = ".out"                 # a test run writes its record here, and git ignores the folder
TEST_RUNNERS = frozenset({"jest", "vitest", "playwright", "pytest"})
# Programs that write no file by themselves. `rm` can only remove a record. A redirect is checked apart.
_RUN_FILTERS = frozenset({"cd", "tail", "head", "grep", "rg", "wc", "echo", "true", "cat", "ls", "export", "set", "rm"})


def is_record_path(path: str) -> bool:
    """True for the name of a file or folder in an `.out/` folder that holds no dependency, secret or JBI state."""
    from .sandbox import is_credential
    parts = str(path or "").strip("/").split("/")
    return (RECORD_DIR in parts and not {"..", ".git", ".jbi", "node_modules"} & {*parts} and not is_credential(path))


def _is_test_run(words: list[str]) -> bool:
    """True when the words of one shell segment start a test runner, direct or through a package manager."""
    words = words[_first_command_index(words):]
    if words[:1] and re.fullmatch(r"python[\d.]*", words[0]) and words[1:2] == ["-m"]:
        words = words[2:]
    elif words[:1] and words[0] in ("yarn", "npm", "npx", "pnpm"):
        words = words[1:]
        while words and (words[0].startswith("-") or words[0] in ("run", "exec", "workspace")):
            words = words[2 if words[0] in ("--cwd", "-C", "--prefix", "workspace") else 1:]
        if words and re.fullmatch(r"test(?::[\w:-]+)?", words[0]):
            return True
    return bool(words) and os.path.basename(words[0]) in TEST_RUNNERS


class BashGuard:
    """Conservative fence for shell commands: a parsed pre-check and a git-based post-check."""

    def __init__(self, workdir: Path, owns: Iterable[str], authorize: Callable[[str], bool] | None = None,
                 allow_commits: bool = False, acceptance: str | None = None,
                 reads: Iterable[str] = ()):
        self.root = Path(os.path.realpath(workdir))
        # The task's own acceptance command (written by the DAG author, not the agent). Only this exact
        # command skips the interpreter script-file refusal; every other check still runs on it.
        self.acceptance = normalize_acceptance(acceptance)
        # The whole acceptance and, for a plain `&&`/`||`/`;` sequence, each exact part (L01-B7).
        self._acceptance_parts: dict[str, list[str]] = acceptance_parts(self.acceptance)
        self._acceptance_tokens: list[str] | None = self._acceptance_parts.get(self.acceptance)
        self.owns = tuple(owns)
        self.reads = tuple(str(p).strip() for p in reads if isinstance(p, str) and str(p).strip())
        self._ignored_backup: dict[str, tuple[str, os.stat_result | None, bytes | None, str | None]] = {}
        self.records: dict[str, str] = {}           # a record of a test run that stays -> its signature
        self._saves: dict[str, int] = {}            # ref of a copy -> its size, oldest first
        self.authorize = authorize
        self.allow_commits = allow_commits
        from .sandbox import discover_git
        self.git_dir, self.common_dir = discover_git(self.root)
        self.head = self._rev()
        self.branch = self._git("symbolic-ref", "-q", "HEAD")[1].decode().strip()
        self._drop_large_caches()
        self.baseline: dict[str, tuple[str, str]] = {}
        self.baseline = self.snapshot()

    def _drop_large_caches(self) -> None:
        """Remove an ignored test cache that is over the limit. The next test run writes a new one."""
        rc, raw = self._git("ls-files", "-o", "-i", "--exclude-standard", "--directory", "-z")
        for item in raw.split(b"\0") if rc == 0 else ():
            rel = item.decode("utf-8", "surrogateescape")
            if not rel.endswith("/") or rel.rstrip("/").rsplit("/", 1)[-1] not in CACHE_DIRS:
                continue
            top = self._safe(rel.rstrip("/"))
            if top and top.is_dir() and not top.is_symlink() and _tree_bytes(top, CACHE_LIMIT_BYTES) > CACHE_LIMIT_BYTES:
                shutil.rmtree(top, ignore_errors=True)

    # -- git helpers --
    def _git(self, *args: str) -> tuple[int, bytes]:
        """A read-only Git call on the host. It uses safe config and the pinned Git folder."""
        proc = subprocess.run(host_git_argv(*args, work_tree=self.root, git_dir=self.git_dir),
                              capture_output=True, stdin=subprocess.DEVNULL, timeout=120, env=host_git_env())
        return proc.returncode, proc.stdout

    def _git_fenced(self, *args: str) -> int:
        """Only fixed reconciliation operations use host Git with pinned storage."""
        if not args or args[0] not in ("checkout", "reset", "rm", "read-tree", "update-ref"):
            return 1
        proc = subprocess.run(host_git_argv(*args, work_tree=self.root, git_dir=self.git_dir),
                              capture_output=True, stdin=subprocess.DEVNULL, timeout=120,
                              env=host_git_env())
        return proc.returncode

    def _rev(self) -> str:
        rc, out = self._git("rev-parse", "--verify", "-q", "HEAD")
        return out.decode().strip() if rc == 0 else ""

    def _status(self, expand_ignored: bool = True) -> list[tuple[str, str, str | None]]:
        # Ignored dependency trees remain compact at their first matched directory.
        rc, out = self._git("status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching")
        if rc != 0:
            raise GuardError("git status failed")
        ignored_rc, ignored_raw = self._git(
            "ls-files", "-o", "-i", "--exclude-standard", "--directory", "-z")
        if ignored_rc != 0:
            raise GuardError("Git ignored-file discovery failed")
        ignored = [("!!", item.decode("utf-8", "surrogateescape"), None)
                   for item in ignored_raw.split(b"\0") if item]
        entries = parse_status(out) + ignored
        # Reconcile needs every ignored leaf. The snapshot expansion reads the
        # compact aggregates itself, because it also backs the leaves up.
        return self._ignored_entries(entries) if expand_ignored else entries

    def _ignored_entries(self, entries: list[tuple[str, str, str | None]]) -> list[tuple[str, str, str | None]]:
        """Replace every non-empty ignored directory with its leaves.

        Reconcile judges the leaves alone. A leftover aggregate would let
        reconcile delete owned leaves under a glob own, or double-revert the
        directory after its leaves are judged."""
        current = {rel: (xy, rel, orig) for xy, rel, orig in entries}
        for xy, rel, original in entries:
            if xy != "!!" or not rel.endswith("/"):
                continue
            if rel == "node_modules/" or rel.endswith("/node_modules/"):
                continue
            rc, raw = self._git("ls-files", "-o", "-i", "--exclude-standard", "-z", "--", rel)
            if rc != 0:
                raise GuardError("ignored baseline discovery failed")
            children = [item.decode("utf-8", "surrogateescape") for item in raw.split(b"\0") if item]
            for child in children:
                if child != rel:
                    current[child] = ("!!", child, None)
            if children:
                current.pop(rel, None)
        return list(current.values())

    def _signature(self, path: str) -> str:
        full = self.root / path
        try:
            st = os.lstat(full)
        except OSError:
            return "gone"
        if os.path.islink(full):
            return "link:" + os.readlink(full)
        if st.st_size <= 4_000_000:
            try:
                return "sha:" + hashlib.sha1(full.read_bytes()).hexdigest()
            except OSError:
                pass
        return f"stat:{st.st_size}:{st.st_mtime_ns}"

    def snapshot(self) -> dict[str, tuple[str, str]]:
        """Map each dirty path to (status, content signature)."""
        snap: dict[str, tuple[str, str]] = {}
        entries = self._status(expand_ignored=False)
        for xy, path, orig in entries:
            for p in (path, orig):
                if p:
                    snap[p] = (xy, self._signature(p))
        directories = [path for xy, path, _ in entries
                       if xy == "!!" and path.endswith("/")
                       and path != "node_modules/" and not path.endswith("/node_modules/")]
        for directory in directories:
            # Enumerate real ignored leaves, not the aggregate directory status.
            rc, raw = self._git("ls-files", "-o", "-i", "--exclude-standard", "-z", "--", directory)
            if rc != 0:
                raise GuardError("ignored baseline discovery failed")
            for item in raw.split(b"\0"):
                if item:
                    child = item.decode("utf-8", "surrogateescape")
                    snap[child] = ("!!", self._signature(child))
                    if child not in self._ignored_backup:
                        file = self._safe(child)
                        try:
                            if file and not file.is_symlink() and file.is_file() and file.stat().st_size <= 4_000_000:
                                self._ignored_backup[child] = ("file", file.stat(), file.read_bytes(), None)
                            elif file and file.is_symlink():
                                self._ignored_backup[child] = ("link", None, None, os.readlink(file))
                        except OSError:
                            continue
        return snap

    def is_read_only(self, path: str) -> bool:
        """True when `path` is declared in `reads` and not explicitly in `owns`."""
        clean = _strip_dot_slash(path)
        return bool(self.reads and _path_declared(clean, self.reads) and not _path_declared(clean, self.owns))

    def owned(self, path: str) -> bool:
        clean = _strip_dot_slash(path)
        if self.is_read_only(clean):
            return False
        if not path_matches(clean, self.owns):
            return False
        if self.authorize is None:
            return True
        try:
            return bool(self.authorize(clean))
        except Exception:
            return False

    # -- pre-check --
    def _bad_path(self, arg: str) -> str | None:
        unresolved = arg.replace("${TMPDIR}", "").replace("$TMPDIR", "")
        if "$" in unresolved or "`" in arg or arg.startswith("~"):
            return f"unresolved expansion in {arg!r}"
        if any(part == ".." for part in arg.split("/")):
            return f"parent traversal in {arg!r}"
        if arg in SAFE_DEV or arg == "$TMPDIR" or arg.startswith(("$TMPDIR/", "${TMPDIR}/")):
            return None
        target = Path(os.path.realpath(arg if arg.startswith("/") else self.root / arg))
        if not inside(self.root, target):
            return f"{arg!r} is outside the workspace"
        return None

    def _path_taints(self, words: list[str]) -> bool:
        """True when the segment puts the command search path under the worktree
        or into an expansion: PATH= assignments and export-style PATH statements."""
        for word in words:
            if word.startswith("PATH="):
                value = word.split("=", 1)[1]
                if "$" in value:
                    return True
                for part in value.split(":"):
                    if part and inside(self.root, Path(os.path.realpath(self.root / part))):
                        return True
        for k, word in enumerate(words):
            # printf -v PATH and read PATH set the search variable without an
            # assignment word, and the shell honours it either way.
            if word in ("-v", "-p", "-r", "-a") and k + 1 < len(words) and words[k + 1] == "PATH":
                return True
        return False

    def _env_taints(self, words: list[str]) -> bool:
        """True when the segment points the module search into agent-writable
        space: a PYTHONPATH assignment with an expansion or a worktree path,
        or an export-style statement naming PYTHONPATH without a value."""
        for word in words:
            if word.startswith("PYTHONPATH=") and self._pythonpath_taints(word):
                return True
        if _first_command(words) in ("export", "declare", "readonly", "local", "setenv", "typeset"):
            for word in words[1:]:
                if word == "PYTHONPATH" or word.startswith("PYTHONPATH="):
                    return True
                if word.startswith("PATH="):
                    value = word.split("=", 1)[1]
                    if "$" in value:
                        return True
                    for part in value.split(":"):
                        if part and inside(self.root, Path(os.path.realpath(self.root / part))):
                            return True
        if _first_command(words) == "set" and (any(re.fullmatch(r"-[A-Za-z]*a", a) for a in words[1:])
                                               or "allexport" in words[1:]):
            return True
        return False

    def _pythonpath_taints(self, word: str) -> bool:
        """True when a PYTHONPATH assignment points the module search into
        agent-writable space: any expansion, or a directory inside the worktree."""
        if not word.startswith("PYTHONPATH="):
            return False
        value = word.split("=", 1)[1]
        if "$" in value:
            return True
        for part in value.split(":"):
            if part and inside(self.root, Path(os.path.realpath(self.root / part))):
                return True
        return False

    def _segment(self, words: list[str], script_ok: bool = True,
                 env_hostile: bool = False, path_hostile: bool = False,
                 acceptance: bool = False) -> str | None:
        for word in words:
            if any(ch in word for ch in "`~"):
                return "expanded shell commands and command options are refused"
            safe = re.sub(r'(?<!\\)\$\{?TMPDIR\}?(?:/[\w.-]+)*', "", word)
            # Shell positional and status parameters carry no path.
            safe = re.sub(r'\$\{[0-9@*#?\-]\}|\$[0-9@*#?\-]', "", safe)
            if "$" in safe:
                return "expanded shell commands and command options are refused"
        i = 0
        while i < len(words) and "=" in words[i] and not words[i].startswith("-"):
            i += 1
        # Assignment-only segments still set the environment later segments run with.
        for k in range(i):
            name = words[k].split("=", 1)[0]
            if name in INJECTION_VARS:
                return f"{name} injection is refused"
        if i >= len(words):
            return None
        cmd, args = os.path.basename(words[i]), words[i + 1:]
        if cmd == FIND_PLACE:
            return "a find exec section cannot run the found path as code"
        if cmd in ("alias", "unalias", "shopt", "fc"):
            return "shell aliases and history re-execution are refused"
        if cmd == "make" and any(a in ("-f", "--file", "--makefile") or a.startswith("--file=")
                                 for a in args):
            return "make files run unchecked recipes"
        if cmd == "tar" and any("checkpoint-action" in a for a in args):
            return "tar checkpoint actions run commands"
        if cmd in ("export", "declare", "readonly", "typeset", "local", "setenv"):
            for arg in args:
                name = arg.split("=", 1)[0].lstrip("-")
                if name in INJECTION_VARS:
                    return f"{name} injection is refused"
        if os.path.basename(words[i]) in WRAPPERS:
            return "command wrappers are refused"
        if any(ch in words[i] for ch in "*?[{"):
            return "the command word may glob or expand into another program"
        if "$" in words[i] or "`" in words[i]:
            return "the command word may expand into an unchecked path"
        if cmd.startswith("ld-linux") or cmd.startswith("ld-musl") or cmd == "ld.so":
            return "the dynamic loader is refused"
        if cmd in ("sudo", "su", "doas", "eval"):
            return "privilege escalation is refused"
        if cmd in (".", "source"):
            return "shell sourcing is refused"
        if cmd in ("trap", "mapfile", "readarray", "coproc"):
            return "shell callbacks are refused"
        if path_hostile and "/" not in words[i]:
            return "the command search path is tainted"
        if cmd == "set" and (any(re.fullmatch(r"-[A-Za-z]*a", a) for a in args)
                             or "allexport" in args):
            return "shell allexport is refused"
        if cmd == "cmake" and "-E" in args:
            return "cmake -E command runners are refused"
        for j in range(i):
            name_value = words[j].split("=", 1)
            if name_value[0] in INJECTION_VARS:
                return f"{name_value[0]} injection is refused"
            if name_value[0] == "PATH":
                value = name_value[1]
                if "$" in value:
                    return "the command search path may not expand"
                for part in value.split(":"):
                    if part and inside(self.root, Path(os.path.realpath(self.root / part))):
                        return "the command search path may not point into the workspace"
        resolved = Path(os.path.realpath(self.root / words[i]))
        if "/" in words[i] and inside(self.root, resolved):
            return "direct execution of a workspace path is unchecked; run the interpreter"
        if "/" in words[i] and cmd not in KNOWN_COMMANDS and resolved.exists() \
                and not str(resolved).startswith(SYSTEM_BIN_PREFIXES):
            return "direct script execution is unchecked; run the interpreter"
        if cmd in ("mkdir", "rmdir"):
            for arg in (a for a in args if not a.startswith("-")):
                bad = self._bad_path(arg)
                rel = os.path.relpath(os.path.realpath(self.root / arg), self.root) if not bad else ""
                scratch = arg.startswith(("$TMPDIR", "${TMPDIR}"))
                if bad or (not scratch and not self.owned(rel)):
                    return f"{cmd} target refused: {bad or arg + ' is not leased'}"
        if cmd == "tee":
            for arg in (a for a in args if not a.startswith("-")):
                bad = self._bad_path(arg)
                if bad:
                    return f"tee target refused: {bad}"
        if cmd == "git":
            if any(any(ch in a for ch in "$`~") for a in args):
                return "expanded Git options and verbs are refused"
            if any(argument in ("-c", "--config-env") or argument.startswith(("-c", "--config-env="))
                   for argument in args):
                return "Git configuration is reserved for the runtime"
            forbidden = ("--exec-path", "--work-tree", "--git-dir", "-C",
                         "--exec-path=", "--work-tree=", "--git-dir=")
            if any(arg in ("--namespace", "--super-prefix") or arg.startswith(("--namespace=", "--super-prefix="))
                   for arg in args):
                return "Git repository selection is reserved for the runtime"
            if not args or any(a == flag or (flag.endswith("=") and a.startswith(flag))
                               for flag in forbidden for a in args):
                return "Git directory and execution options are reserved for the runtime"
            verb = 0
            while verb < len(args) and args[verb].startswith("-"):
                if args[verb] not in ("--no-pager", "-p"):
                    return "Git global options are confined to the runtime"
                verb += 1
            if verb >= len(args):
                return "a Git subcommand is required"
            subcommand = args[verb] if verb is not None else ""
            gargs = [a for a in args[verb:] if not a.startswith("-")]
            if any(a == "--output" or a.startswith("--output=") for a in args):
                return "git output redirection is refused"
            read_commands = {"add", "commit", "diff", "log", "show", "status", "ls-files", "rev-list",
                             "rev-parse", "cat-file", "checkout", "grep", "rm", "blame",
                             "describe", "shortlog", "show-ref", "for-each-ref", "branch", "reset", "clean"}
            if subcommand == "clean":
                return "git clean is refused because deletion is not recoverable by the task transaction"
            if subcommand not in read_commands:
                return f"git {subcommand or '<unspecified>'} is confined to the private task index"
            if subcommand == "branch" and (not gargs or len(gargs) > 1 or any(a.startswith("-") for a in args[verb + 1:])):
                return "git branch mutations are confined to the runtime"
            if subcommand in ("commit", "rm") and not self.allow_commits:
                return "this task does not allow shell Git mutations"
            if subcommand == "reset" and "--" not in args:
                return "a shell reset may name only paths"
            if subcommand == "checkout" and (any(a in ("-b", "-B", "-c", "-C", "--orphan", "--detach", "-f", "--force")
                                                for a in args) or "--" not in args):
                return "a shell checkout may restore only files from the pinned HEAD"
            if subcommand in ("checkout", "switch") and any(a in ("-b", "-B", "-c", "-C", "--orphan", "--detach") for a in args):
                return "a shell cannot create or detach a leased branch"
            if any(a in ("--global", "--system", "--file", "-f") for a in args if subcommand == "config"):
                return "only local leased config is permitted"
            if subcommand == "reset" and any(a not in ("HEAD", "--") for a in args[verb + 1:]):
                return "a shell reset may restore only HEAD paths"
            if subcommand == "checkout" and any(
                    (a.startswith("-") or re.fullmatch(r"[0-9a-fA-F]{4,64}", a))
                    and a not in ("HEAD", "--") for a in args[verb + 1:]):
                return "a shell checkout may restore only current HEAD paths"
            if subcommand in ("add", "rm", "checkout", "reset") and "--" in args:
                for path in args[args.index("--") + 1:]:
                    if path.startswith("("):
                        return "Git pathspec expressions are refused"
                    if not self.owned(path):
                        # Metadata and parent symlink changes cannot become leased source.
                        return f"staged path is outside the task lease: {path}"
            for j, arg in enumerate(args):
                value = arg.split("=", 1)[1] if arg.startswith("--") and "=" in arg else None
                if arg in ("-C", "--git-dir", "--work-tree") and j + 1 < len(args):
                    value = args[j + 1]
                bad = self._bad_path(value) if value else None
                if bad:
                    return f"git target refused: {bad}"
        elif cmd == "find":
            if any(a in ("-delete", "-fprint", "-fprintf", "-fls", "-fprint0") for a in args):
                return "find deletion and file writes are refused"
            index = 0
            while index < len(args):
                if args[index] in ("-exec", "-execdir", "-ok", "-okdir"):
                    payload: list[str] = []
                    cursor = index + 1
                    closed = False
                    while cursor < len(args):
                        if args[cursor] in (";", "+", FIND_TERM):
                            closed = True
                            cursor += 1
                            break
                        payload.append(FIND_PLACE if args[cursor] == "{}" else args[cursor])
                        cursor += 1
                    if not closed:
                        return "a find exec section needs a closing ; or +"
                    if not payload or payload[0] == FIND_PLACE:
                        return "a find exec section needs a command to run"
                    reason = self._segment(payload, script_ok=script_ok, env_hostile=env_hostile,
                                           path_hostile=path_hostile)
                    if reason:
                        return f"find exec is refused: {reason}"
                    index = cursor
                    continue
                index += 1
            for arg in (a for a in args if not a.startswith("-") and a not in ("(", ")", "!", "{}")):
                if "/" in arg or arg == "..":
                    bad = self._bad_path(arg)
                    if bad:
                        return f"find target refused: {bad}"
        elif cmd == "sed" or cmd in WRITERS:
            if cmd == "sed":
                scripts = [a for a in args if not a.startswith("-")]
                scripts += [a[2:] for a in args if a.startswith("-e") and len(a) > 2]
                for script in scripts:
                    if FIND_PLACE in script:
                        return "a find exec section cannot feed the found path to sed"
                    if re.search(r"(?:^|;)\s*(?:[0-9$~,]*|/[^/\n]*/)[!]*[0-9]*e(?=[\s;]|$)", script) \
                            or re.search(r"s(.)[^=\n]*\1[^=\n]*\1[^;\n]*e(?=[^a-z]|$)", script):
                        return "sed e executes a command and is refused"
                flag = next((a for a in args if a in ("-f", "--file")), None)
                if flag is not None:
                    file_arg = args[args.index(flag) + 1] if args.index(flag) + 1 < len(args) else ""
                    if file_arg == FIND_PLACE or file_arg.startswith(("$TMPDIR", "${TMPDIR}")) \
                            or (file_arg and not file_arg.startswith("-")
                                and not inside(self.root, Path(os.path.realpath(
                                    self.root / file_arg)))):
                        return "sed script files may not come from outside the workspace"
            skip_script = cmd == "sed" and not any(a in ("-e", "-f") or a.startswith("--expression")
                                                   for a in args)
            for arg in args:
                if arg.startswith("-"):
                    value = arg.split("=", 1)[1] if "=" in arg else ""
                    bad = self._bad_path(value) if value.startswith(("/", "..", "~")) else None
                elif skip_script:
                    skip_script = False
                    continue
                else:
                    bad = self._bad_path(arg)
                if bad:
                    return f"{cmd} argument refused: {bad}"
        if cmd == "busybox" and args:
            # The multi-call binary reaches every applet, including shells.
            rest = args[1:] if args[0] == "--" else args
            if rest and rest[0] == FIND_PLACE:
                return "a find exec section needs a command to run"
            return self._segment(rest, script_ok=script_ok, env_hostile=env_hostile,
                                 path_hostile=path_hostile)
        if cmd in SHELLS:
            positionals = [a for a in args if not a.startswith("-")]
            command_flag = next((a for a in args if a == "-c" or re.fullmatch(r"-[A-Za-z0-9_]*c", a)), None)
            if command_flag is not None:
                head = args[:args.index(command_flag)]
                if any(re.fullmatch(r"-[A-Za-z0-9_]*s[A-Za-z0-9_]*", a) for a in head):
                    return "a shell may read commands from standard input"
                if any(a == "-o" or a.startswith("--") for a in head):
                    return "shell options are refused"
                if any(not a.startswith("-") for a in head):
                    return "a shell may not run a script before its command string"
                after = args[args.index(command_flag) + 1:]
                # Words after the string become $0 and positional data; the
                # string alone is the code the shell runs.
                if not after or after[0].startswith("-"):
                    return "a shell command string needs exactly one checked word"
                return self.check(after[0], _script_ok=script_ok, _env_hostile=env_hostile,
                                  _path_hostile=path_hostile)
            if any(re.fullmatch(r"-[A-Za-z0-9_]*s[A-Za-z0-9_]*", a) for a in args):
                return "a shell may read commands from standard input"
            if any(a == "-o" for a in args):
                return "shell option flags are refused"
            if any(a.startswith("--") for a in args):
                return "shell long options are refused"
            if not script_ok:
                return "a shell script may not follow a writing segment"
            if not positionals:
                return "a bare shell interpreter may read unchecked input"
            if len(positionals) > 1:
                return "a shell script may take no positional arguments"
            script = self._safe(positionals[0])
            if script is None or not script.is_file():
                return "shell script cannot be read safely"
            if acceptance:
                rel_script = os.path.relpath(os.path.realpath(script), self.root).replace("\\", "/")
                if not self.owned(rel_script):
                    # Exact acceptance command running an unowned repo-tracked shell test
                    # script: allow without choking on heredocs inside the script file.
                    return None
                # Also allow an owned acceptance script if it is tracked and completely
                # unmodified in the working tree and against HEAD (e.g. auto-widened test script).
                st_rc, st_out = self._git("status", "--porcelain", "--", rel_script)
                tr_rc, tr_out = self._git("ls-files", "--", rel_script)
                if st_rc == 0 and not st_out.strip() and tr_rc == 0 and tr_out.strip():
                    return None
            return self.check(script.read_text(encoding="utf-8", errors="replace"),
                              _script_ok=script_ok, _env_hostile=env_hostile,
                              _path_hostile=path_hostile)
        if cmd.startswith("python") or cmd in INTERPRETERS:
            # Attached forms (`-c"code"`) tokenize as one word, so the prefix
            # carries the check. A bare interpreter executes piped input, and a
            # script argument is unchecked content. The module name after `-m`
            # is the only non-flag word a module form may carry.
            module_flag = next((a for a in args if a == "-m"), None)
            head = args[:args.index(module_flag)] if module_flag is not None else args
            script_file = any(not a.startswith("-") for a in head)
            if script_file and not acceptance:
                return SCRIPT_REFUSAL
            inline_prefixes = ("-c", "-e", "-p", "-r", "-f", "--eval", "--print", "--source",
                               "--file", "--exec", "--include")
            scan_args = head if module_flag is not None else args
            if any(a == "-" or a.startswith(inline_prefixes) for a in scan_args):
                return "interpreter inline code cannot be checked"
            if any((m := re.match(r"-([A-Za-z]+)", a)) and set(m.group(1)) & set("cepr") for a in scan_args):
                return "interpreter inline code cannot be checked"
            if not script_ok:
                return "an interpreter module may not follow a writing segment"
            if env_hostile:
                return "an interpreter module path may not point into agent-writable space"
            if module_flag is not None:
                after = args[args.index(module_flag) + 1:]
                if not after or not re.fullmatch(r"[A-Za-z_][\w.]*", after[0]):
                    return "an interpreter module must be one plain identifier"
                if after[0] in EXEC_MODULES:
                    return "that interpreter module executes code strings"
                for word in after[1:]:
                    if any(ch in word for ch in "()[]{};'\"$"):
                        return "interpreter module arguments cannot carry code or expansions"
                    if word.startswith("/"):
                        return "interpreter module arguments may not name absolute paths"
                    if not word.startswith("-"):
                        stem = self.root / word.replace(".", "/")
                        if word.endswith(".py") and (self.root / word).exists():
                            return "an interpreter module argument may not name a workspace file"
                        if "." in word and re.fullmatch(r"[A-Za-z_][\w.]*", word) \
                                and (stem.with_suffix(".py").exists()
                                     or (stem / "__init__.py").exists()):
                            return "an interpreter module argument may not name a workspace module"
                stem = self.root / after[0].replace(".", "/")
                if stem.with_suffix(".py").exists() or (stem / "__init__.py").exists() \
                        or (stem / "__main__.py").exists():
                    return "an interpreter module must not resolve inside the workspace"
                return None
            if script_file:
                # Only the task's own acceptance command reaches this line; every check above ran on it.
                return None
            return "an interpreter without a script or module may read unchecked input"
        return None

    def _acceptance_match(self, command: str, tokens: list[str]) -> bool:
        """True when the command runs the task's own acceptance, whole or one exact part.

        Main, 2026-11-30 (sb 29526, R01-B5 attempt 47): agents add `cd <worktree> && `, ` 2>&1` and
        ` | tail|head|grep ...`. Only those wrappers are removed, as exact text. The `cd` must name
        the worktree root itself (no state change, verifier P1). The core text that remains must
        equal the acceptance or one part exactly, and lex to the same tokens (verifier F1: no inner
        normalising; a CR or a Unicode space never matches). Filter stages carry no separator,
        redirect or quote, and still get every other fence check."""
        text = normalize_acceptance(command)
        if not self._acceptance_parts or not text:
            return False
        m = _CD_PREFIX.match(text)
        if m:
            if not self._is_root(m.group(1)):
                return False
            text = text[m.end():]
        m = _FILTER_SUFFIX.search(text)
        if m:
            text = text[:m.start()]
        m = _STDERR_SUFFIX.search(text)
        if m:
            text = text[:m.start()]
        if text not in self._acceptance_parts:
            return False
        try:
            return _lex(text) == self._acceptance_parts[text]
        except ValueError:
            return False

    def _is_root(self, word: str) -> bool:
        """True when a literal `cd` target names the worktree root itself."""
        if not word or any(ch in word for ch in "$`~*?[{\\"):
            return False
        target = Path(word) if word.startswith("/") else self.root / word
        return os.path.realpath(target) == str(self.root)

    def check(self, command: str, _script_ok: bool | None = None,
              _env_hostile: bool | None = None, _path_hostile: bool | None = None) -> str | None:
        """Return None when the command passes the fence, else the refusal reason."""
        if STASH.search(command):
            return "git stash is refused"
        try:
            if re.search(r"<<-?\s*['\"]?", command):
                return "shell heredocs are refused"
            tokens = _lex(command)
        except ValueError:
            return "command is unparseable"
        # The whole top-level command must equal the acceptance command, text and tokens. A nested
        # string (shell -c, a read script) never matches.
        acceptance = (_script_ok is None and _env_hostile is None and _path_hostile is None
                      and self._acceptance_match(command, tokens))
        segment: list[str] = []
        segments: list[list[str]] = []
        redirect_seen = False
        skip_target = False
        for i, tok in enumerate(tokens):
            if skip_target:
                skip_target = False
                continue
            if tok in REDIRECTS and i + 1 < len(tokens):
                target = tokens[i + 1]
                skip_target = True
                if segment and segment[-1].isdigit():
                    segment.pop()
                if not (tok == ">&" and (target.isdigit() or target == "-")):
                    if target not in SAFE_DEV:
                        stripped = target.replace("${TMPDIR}", "").replace("$TMPDIR", "")
                        if stripped:
                            probe = Path(stripped if stripped.startswith("/") else self.root / stripped)
                            redirect_seen = redirect_seen or inside(self.root,
                                                                    Path(os.path.realpath(probe)))
                    bad = self._bad_path(target)
                    if bad:
                        return f"redirect refused: {bad}"
                continue
            if tok in SEPARATORS:
                segments.append(segment)
                segment = []
            elif set(tok) <= set("<>&|;()"):
                # Coalesced punctuation such as `);` or `)>` never splits or
                # checks, so it cannot pass as a word.
                if tok not in REDIRECTS:
                    return "command is unparseable"
            else:
                segment.append(tok)
        segments.append(segment)
        # A script or module read is only safe when nothing in the same command
        # can rewrite the worktree between the read here and the run. A write
        # hidden inside a nested shell -c string counts, and so does a write
        # by a redirected segment. /dev/null, fd dups, and scratch targets do
        # not taint.
        nested_writes = False
        for words in segments:
            inner = _inner_command_string(words)
            if inner is not None and _writes_inside(self.root, inner):
                nested_writes = True
        # A matched acceptance may start with `cd <root>`: a no-op on the tree, never a writer.
        writer_segments = segments[1:] if (acceptance and segments and len(segments[0]) == 2
                                           and segments[0][0] == "cd" and self._is_root(segments[0][1])) \
            else segments
        writes = redirect_seen or nested_writes \
            or any(_segment_writer(w) for w in writer_segments)
        script_ok = (_script_ok if _script_ok is not None else True) and not writes
        env_hostile = _env_hostile or any(self._env_taints(words) for words in segments)
        path_hostile = _path_hostile or any(self._path_taints(words) for words in segments)
        for words in segments:
            reason = self._segment(words, script_ok=script_ok, env_hostile=env_hostile,
                                   path_hostile=path_hostile, acceptance=acceptance)
            if reason:
                return reason
        return None

    # -- post-check --
    def _safe(self, rel: str) -> Path | None:
        if not rel or rel.startswith("/") or "\0" in rel or any(p == ".." for p in rel.split("/")):
            return None
        full = self.root / rel
        if not inside(self.root, Path(os.path.realpath(full.parent))):
            return None
        return full

    def _revert(self, xy: str, rel: str, is_orig: bool) -> bool:
        full = self._safe(rel)
        if full is None or "U" in xy or xy in ("DD", "AA"):
            return False
        if xy in ("??", "!!"):
            restored = self._ignored_backup.get(rel)
            if restored:
                kind, metadata, content, target = restored
                try:
                    if kind == "link" and target is not None:
                        if full.is_dir() and not full.is_symlink():
                            shutil.rmtree(full)
                        else:
                            full.unlink(missing_ok=True)
                        full.parent.mkdir(parents=True, exist_ok=True)
                        full.symlink_to(target)
                        return True
                    if content is not None:
                        if full.is_dir() and not full.is_symlink():
                            shutil.rmtree(full)
                        full.parent.mkdir(parents=True, exist_ok=True)
                        full.write_bytes(content)
                        if metadata is not None:
                            os.chmod(full, metadata.st_mode & 0o777)
                        return True
                    return False
                except OSError:
                    return False
            try:
                if os.path.islink(full) or full.is_file():
                    full.unlink()
                    return True
                if rel.endswith("/") and full.is_dir():
                    base = rel.rstrip("/")
                    protected = any(pattern == base or pattern.startswith(base + "/")
                                    for pattern in self.owns)
                    if protected:
                        return False
                    if self.baseline and any(name.startswith(rel) for name in self.baseline):
                        for child in full.iterdir():
                            rel_child = child.relative_to(self.root).as_posix()
                            reserved = any(name == rel_child or name.startswith(rel_child + "/")
                                           for name in self.baseline)
                            leased = (self.owned(rel_child)
                                      or any(pattern == rel_child or pattern.startswith(rel_child + "/")
                                             for pattern in self.owns))
                            if not leased and not reserved:
                                if child.is_dir() and not child.is_symlink():
                                    shutil.rmtree(child)
                                else:
                                    child.unlink()
                        return True
                    shutil.rmtree(full)
                    return True
            except OSError:
                pass
            return False
        if not is_orig and (xy[0] in "AC" or (xy[0] == "R")):
            self._git_fenced("rm", "-f", "--cached", "-q", "--", rel)
            try:
                if os.path.lexists(full):
                    full.unlink()
            except OSError:
                return False
            return True
        return self._git_fenced("checkout", "HEAD", "--", rel) == 0

    def _save_first(self, paths: list[str]) -> tuple[str, list[str]]:
        """Save each file that `_revert` removes or overwrites. Return (why it is not safe, credential files without a copy)."""
        from .sandbox import is_credential
        there = [rel for rel in dict.fromkeys(paths) if self._safe(rel) and os.path.lexists(self.root / rel)
                 and not _is_ephemeral_cache_path(rel) and "node_modules" not in rel.split("/")
                 and not (rel.endswith("/") and not any(files for _at, _dirs, files in os.walk(self.root / rel)))]
        secret = [rel for rel in there if is_credential(rel)]
        for rel in secret:
            print(f"[jbi.fence] no copy of the credential file {rel}", file=sys.stderr, flush=True)
        if not (files := [rel for rel in there if rel not in secret]):
            return "", secret
        wt = importlib.import_module("jbi.worktrees")
        try:
            size = sum(os.lstat(self.root / rel).st_size for rel in files)
            if size > FENCE_SAVE_BYTES:
                return f"{size} bytes are over the limit of a saved copy", secret
            ref = wt.save_files(self.root, files, f"{wt.SAVED_REFS}/{self.root.name}/fence", "files that the fence removed")
        except (OSError, wt.GitError) as exc:
            return str(exc), secret
        self._saves.pop(ref, None)
        self._saves[ref] = size
        while len(self._saves) > FENCE_SAVES or sum(self._saves.values()) > FENCE_SAVE_BYTES:
            self._saves.pop(old := next(iter(self._saves)))
            wt.git(self.root, "update-ref", "-d", old, check=False)
        return "", secret

    def _leaves_records(self, command: str | None) -> bool:
        """True when `command` is the acceptance or a plain test run, with no shell write into the worktree."""
        if not command or not self.owns:
            return False
        try:
            tokens = _lex(command)
        except ValueError:
            return False
        if self._acceptance_match(command, tokens):
            return True
        scratch = ("$TMPDIR/", "${TMPDIR}/")
        for i, tok in enumerate(tokens):
            target = tokens[i + 1] if i + 1 < len(tokens) else ""
            if tok in REDIRECTS and not (target in SAFE_DEV or target.startswith(scratch)
                                         or tok == ">&" and (target.isdigit() or target == "-")):
                return False
        ran = False
        for words in filter(None, _split_segments(tokens)):
            if _is_test_run(words):
                ran = True
            elif words[0] == "tee":
                if not all(w.startswith((*scratch, "-")) for w in words[1:]):
                    return False
            elif words[0] not in _RUN_FILTERS:
                return False
        return ran

    def _keep_record(self, rel: str, ran: bool) -> bool:
        """Accept an ignored `.out/` file that a test run wrote: it is the new baseline. Else return False.

        2027-01-01: W03-B8b ran its suite five times. Each time the fence wrote the failed record of an older run
        back, and each review failed on that record."""
        full = self._safe(rel)
        if full is None or rel.endswith("/") or not is_record_path(rel) or full.is_symlink() or not full.is_file():
            return False
        signature = self._signature(rel)
        if not ran and self.records.get(rel) != signature:
            return False
        self.records[rel] = signature
        self.baseline[rel] = ("!!", signature)
        self._ignored_backup.pop(rel, None)
        with contextlib.suppress(OSError):
            if full.stat().st_size <= 4_000_000:
                self._ignored_backup[rel] = ("file", full.stat(), full.read_bytes(), None)
        return True

    def reconcile(self, command: str | None = None) -> tuple[list[str], list[str]]:
        """Compare with the baseline. Revert new unowned changes. Return (reverted, errors).

        `command` is the shell command that just ended. The record of a test run stays (`_keep_record`)."""
        reverted: list[str] = []
        errors: list[str] = []
        now = self._rev()
        if now != self.head:
            if self.allow_commits:
                rc, out = self._git("diff", "-z", "--name-only", self.head, now)
                names = [n.decode("utf-8", "surrogateescape") for n in out.split(b"\0") if n]
                bad = [n for n in names if not self.owned(n)]
                if rc != 0 or bad:
                    errors.append("commit touches unowned path(s): " + ", ".join(bad or ["unknown"]))
                self.head = now
            else:
                branch = self._git("symbolic-ref", "-q", "HEAD")[1].decode().strip()
                rc = self._git_fenced("reset", "--soft", self.head) if branch == self.branch else 1
                if rc == 0:
                    reverted.append("HEAD")
                else:
                    errors.append("HEAD moved and could not be restored")
        try:
            entries = self._status()
        except GuardError as exc:
            return reverted, errors + [f"{exc}. Left for the dispatcher lease check"]
        todo: list[tuple[str, str, bool]] = []
        ran = self._leaves_records(command)
        for xy, path, orig in entries:
            for rel, is_orig in ((path, False), (orig, True)):
                if not rel or self.owned(rel):
                    continue
                if rel.endswith("/") and (any(name.startswith(rel) for name in self.baseline)
                                          or any(p == rel.rstrip("/") or p.startswith(rel.rstrip("/") + "/")
                                                 for p in self.owns)):
                    # An aggregate ignored-directory entry changes signature when any
                    # leaf appears. Its leaves and owned descendants are judged alone.
                    continue
                if self.baseline.get(rel) != (xy, self._signature(rel)):
                    if xy == "!!" and self._keep_record(rel, ran):
                        continue
                    todo.append((xy, rel, is_orig))
        unsaved, secret = self._save_first([rel for _xy, rel, _orig in todo])
        for xy, rel, is_orig in todo:
            if unsaved:
                errors.append(f"{rel} stays: {unsaved}")
            elif self._revert(xy, rel, is_orig):
                reverted.append(f"{rel} (a credential file: no copy)" if rel in secret else rel)
            else:
                errors.append(f"{rel} " + ("changed from its baseline and cannot be restored" if rel in self.baseline
                                           else "could not be reverted safely"))
        try:
            for xy, path, orig in self._status():
                for rel in (path, orig):
                    # A directory aggregate is judged through its enumerated leaves.
                    if rel and not rel.endswith("/") and not self.owned(rel) and rel not in self.baseline:
                        msg = f"{rel} is still dirty after revert"
                        if msg not in errors and not any(e.startswith(rel + " ") for e in errors):
                            errors.append(msg)
        except GuardError:
            pass
        return reverted, errors


# ---- checkpoint and session helpers -------------------------------------------------------


def save_checkpoint(path: Path, messages: list[dict], turns: int, final_text: str,
                    secrets: Iterable[str] = ()) -> None:
    """Write one JSON checkpoint atomically. It holds history only. It holds no header and no key."""
    doc = {"messages": strip_marks(messages), "completed_turns": turns, "final_text": final_text,
           "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    text = redact(json.dumps(doc), secrets)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".ckpt.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def load_checkpoint(path: Path) -> list[dict]:
    """Return the saved messages, or an empty list when the file is missing or invalid."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    msgs = doc.get("messages") if isinstance(doc, dict) else None
    return msgs if isinstance(msgs, list) else []


def _tool_text(value: str) -> str:
    return value if value else "(no output)"


def agent_text_block(text: str) -> str:
    """The "Last agent text:" block of a failure text, or "" when the agent wrote no text.

    Each agent line starts with "> ". Agent text is task output, so no agent line can start with
    "ERROR: " and pass as the harness's own failure line (an "ERROR: HTTP 429:" line cools a lane)."""
    lines = str(text or "").splitlines()
    if not any(line.strip() for line in lines):
        return ""
    return "\nLast agent text:\n" + "\n".join("> " + line for line in lines)


def write_receipt(tracking: Any, task_id: str, receipt: Path | None, final_text: str,
                  secrets: Iterable[str]) -> None:
    """Write the receipt when the first line has the conventional shape. Never create a parent."""
    if receipt is None:
        return
    first = final_text.strip().splitlines()[0] if final_text.strip() else ""
    if not RECEIPT_LINE.match(first):
        return
    path = Path(receipt)
    if not path.is_absolute() or path.parent.is_symlink() or not path.parent.is_dir() or path.is_symlink():
        return
    try:
        tracking.authorize_write(task_id, f"receipts/{path.name}", tool_write=False)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(redact(final_text.strip()[:RECEIPT_MAX], secrets) + "\n")
    except Exception:
        return


# ---- the harness ---------------------------------------------------------------------------

CHILD_ENV = ("PATH", "HOME", "USER", "LANG", "TERM", "TZ", "TMPDIR")


def authorize_lease_write(tracking: Any, task_id: str, rel: str) -> bool:
    """True when the live lease of `task_id` owns `rel`. The bash guard of every transport uses this check."""
    try:
        tracking.authorize_write(task_id, rel)
    except Exception:
        return False
    return True


def private_shell_parent(path: Path) -> Path:
    """Accept the shell scratch parent that the lite parent made: a real directory of this user, closed to others."""
    root = Path(path)
    try:
        st = os.lstat(root)
    except OSError as exc:
        raise ValueError(f"the shell scratch parent is missing: {exc}") from None
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise ValueError("the shell scratch parent must be a private directory of this user")
    return root


class ToolExecutor:
    """The six fenced tools, the services tool, the lease, the bash guard, the fence and the private git checkpoint.

    LiteHarness and the MCP server share this one object. It holds no model loop.
    The shell scratch root is a new temp directory. With `shell_parent` it is made inside that directory,
    which the caller made and removes, so a killed executor leaves no scratch directory behind."""

    def __init__(self, *, workdir: Path, task_id: str, tracking: Any, owns: tuple[str, ...],
                 receipt: Path | None = None, bash_max_sec: int = 0, allowed_commits: bool = False,
                 clock: Callable[[], float] = time.monotonic, shell_parent: Path | None = None,
                 services_channel: Path | None = None, services_dir: Path | None = None,
                 home_allow: tuple[str, ...] = (), on_progress: Callable[[str], None] | None = None,
                 acceptance: str | None = None, reads: Iterable[str] = ()):
        self.workdir = Path(workdir)
        # The run's `sandbox.home_allow` (fix1 F5): agent bash binds these HOME paths too.
        self.home_allow = tuple(home_allow)
        # The run's service channel (jbi.services.ControlServer) and the lease socket
        # directory. Both are None when the task has no services.
        self.services_channel = Path(services_channel) if services_channel else None
        self.services_dir = Path(services_dir) if services_dir else None
        self.on_progress = on_progress
        self.root = Path(os.path.realpath(workdir))
        self.task_id, self.tracking, self.owns = task_id, tracking, tuple(owns)
        self.reads = tuple(str(p).strip() for p in reads if isinstance(p, str) and str(p).strip())
        self.bash_max_sec = bash_max_sec
        self.receipt = Path(receipt) if receipt else None
        self.clock = clock
        self._secrets = _secrets(dict(os.environ))
        self.guard = BashGuard(self.root, self.owns, self._authorized, allowed_commits,
                               acceptance=acceptance, reads=self.reads)
        parent = private_shell_parent(shell_parent) if shell_parent is not None else None
        self._shell_root = Path(tempfile.mkdtemp(prefix="jbi-lite-shell-", dir=parent))
        try:
            from .private_git import PrivateGit
            self._private_git = PrivateGit(self.guard, self._shell_root)
        except Exception:
            shutil.rmtree(self._shell_root, ignore_errors=True)
            raise
        self._finalized = False
        self._shell_rejected: list[str] = []
        self._slept_sec = 0.0
        self._quality_lock = threading.RLock()
        self._quality_checks = 0
        self._quality_checked: dict[str, bytes] = {}
        self._quality_errors = 0
        self._quality_skipped = 0
        self._quality_last_error = ""
        self._quality_summary_emitted = False

    def _finish(self, result: HarnessResult) -> HarnessResult:
        """Accept only valid owned private commits. Destroy all other private Git operations."""
        if self._finalized:
            return result
        error = None
        try:
            self._private_git.publish()
        except Exception as exc:
            error = f"ERROR: private Git publication refused: {redact(str(exc), self._secrets)}"
        finally:
            self._emit_quality_error_summary()
            self._private_git.__exit__()
            self._finalized = True
            shutil.rmtree(self._shell_root, ignore_errors=True)
        if error:
            if result.exit_code:
                result.final_text += "\n" + error
            else:
                result.exit_code, result.final_text = 1, error
        return result

    def _authorized(self, rel: str) -> bool:
        return authorize_lease_write(self.tracking, self.task_id, rel)

    def _get_quality_lock(self) -> Any:
        """Return the per-executor re-entrant lock guarding inline quality edits, reads, digests, claims, and checks."""
        lock = self.__dict__.get("_quality_lock")
        if lock is None:
            lock = self.__dict__.setdefault("_quality_lock", threading.RLock())
        return lock

    def _emit_quality_diagnostic(self, line: str) -> None:
        """Send one inline-quality diagnostic line to `on_progress`, or `sys.stderr` when unset."""
        progress = getattr(self, "on_progress", None)
        try:
            if progress is not None:
                progress(line)
            else:
                print(line, file=sys.stderr, flush=True)
        except Exception:
            pass

    def _report_quality_error(self, raw_path: Any, exc: Exception) -> None:
        """Count inline quality errors and emit at most `INLINE_QUALITY_MAX_ERROR_LINES` lines to progress or stderr."""
        err_name = type(exc).__name__
        with self._get_quality_lock():
            count = getattr(self, "_quality_errors", 0) + 1
            self._quality_errors = count
            self._quality_last_error = err_name
            if count > INLINE_QUALITY_MAX_ERROR_LINES:
                return
        secrets = getattr(self, "_secrets", ())
        task_raw = str(getattr(self, "task_id", "") or "?")
        file_raw = str(raw_path if raw_path is not None else "?")
        clean_task = " ".join(re.sub(r"[\x00-\x1f\x7f\x85\u2028\u2029]+", " ", redact(task_raw, secrets)).split()) or "?"
        clean_file = " ".join(re.sub(r"[\x00-\x1f\x7f\x85\u2028\u2029]+", " ", redact(file_raw, secrets)).split()) or "?"
        clean_err = " ".join(re.sub(r"[\x00-\x1f\x7f\x85\u2028\u2029]+", " ", redact(err_name, secrets)).split()) or "Exception"
        line = f"[jbi.lite] task={clean_task} inline_quality error={clean_err[:80]} file={clean_file[:200]}"
        self._emit_quality_diagnostic(line)

    def _emit_quality_error_summary(self) -> None:
        """Emit one redacted session-end summary line when inline quality stopped checking edits."""
        if (
            getattr(self, "_quality_skipped", 0) <= 0
            and getattr(self, "_quality_errors", 0) <= INLINE_QUALITY_MAX_ERROR_LINES
        ):
            return
        with self._get_quality_lock():
            count = getattr(self, "_quality_errors", 0)
            skipped = getattr(self, "_quality_skipped", 0)
            if (
                (skipped <= 0 and count <= INLINE_QUALITY_MAX_ERROR_LINES)
                or getattr(self, "_quality_summary_emitted", False)
            ):
                return
            self._quality_summary_emitted = True
            last_error = str(getattr(self, "_quality_last_error", "") or "Exception")
        secrets = getattr(self, "_secrets", ())
        task_raw = str(getattr(self, "task_id", "") or "?")
        clean_task = " ".join(re.sub(r"[\x00-\x1f\x7f\x85\u2028\u2029]+", " ", redact(task_raw, secrets)).split()) or "?"
        clean_err = " ".join(re.sub(r"[\x00-\x1f\x7f\x85\u2028\u2029]+", " ", redact(last_error, secrets)).split()) or "Exception"
        unchecked = skipped + max(0, count - INLINE_QUALITY_MAX_ERROR_LINES)
        line = (
            f"[jbi.lite] task={clean_task} inline_quality "
            f"errors={count} unchecked={unchecked} last_error={clean_err[:80]}"
        )
        self._emit_quality_diagnostic(line)

    def _tool_result(self, block: dict, deadline: float) -> dict:
        """Run one tool call and append bounded inline quality findings after owned source edits."""
        name, inp = block.get("name"), block.get("input")
        is_edit = name in INLINE_QUALITY_EDIT_TOOLS and isinstance(inp, dict)
        edit_lock = self._get_quality_lock() if is_edit else contextlib.nullcontext()
        with edit_lock:
            if not isinstance(inp, dict):
                text = f"ERROR: tool input for {name!r} must be an object"
            elif name not in TOOL_NAMES:
                text = f"ERROR: unknown tool {name!r}. Use only: {', '.join(TOOL_NAMES)}"
            else:
                try:
                    text = getattr(self, f"_t_{name}")(inp, deadline)
                except ToolError as exc:
                    text = f"ERROR: {exc}"
                except Exception as exc:
                    text = f"ERROR: {name} failed: {redact(f'{type(exc).__name__}: {exc}', self._secrets)}"
            out = {"type": "tool_result", "tool_use_id": block["id"], "content": _tool_text(text)}
            if text.startswith("ERROR"):
                out["is_error"] = True
            elif is_edit:
                try:
                    note = self._inline_quality_note(inp.get("path"))
                    if note:
                        out["content"] = f"{out['content']}\n\n{note}"
                except Exception as exc:
                    self._report_quality_error(inp.get("path"), exc)
            return out

    def _quality_target(self, raw_path: Any) -> tuple[Path, str] | None:
        """Return (target, rel) for an owned non-test source file using `jbi.guards._is_test_source`, or None."""
        owns = getattr(self, "owns", ())
        if not owns or not hasattr(self, "root"):
            return None
        target = self._resolve(raw_path)
        if (self.root / Path(raw_path)).is_symlink() or not target.is_file():
            return None
        if target.suffix.lower() not in INLINE_QUALITY_SUFFIXES:
            return None
        rel = _strip_dot_slash(target.relative_to(self.root).as_posix())
        if rel.split("/", 1)[0] in ("", ".", ".git"):
            return None
        guard = getattr(self, "guard", None)
        if guard is not None and guard.is_read_only(rel):
            return None
        if not (_path_declared(rel, owns) or path_matches(rel, owns)):
            return None
        if rel in self.__dict__.setdefault("_quality_checked", {}):
            return (target, rel)
        try:
            if importlib.import_module("jbi.guards")._is_test_source(rel):
                return None
        except Exception:
            return (target, rel)
        return (target, rel)

    def _store_quality_digest(self, target: Path, rel: str, digest: bytes, checked: dict[str, bytes]) -> None:
        """Record `digest` for `rel` only when the file on disk still matches `digest`."""
        try:
            after_digest = hashlib.sha256(target.read_text(encoding="utf-8").encode("utf-8")).digest()
        except (OSError, UnicodeDecodeError):
            after_digest = b""
        if after_digest == digest:
            checked[rel] = digest
        else:
            checked.pop(rel, None)

    def _run_inline_quality_check(self, target: Path, rel: str) -> str:
        """Read, hash, check, verify the post-check digest, and claim the quality slot under `_quality_lock`."""
        text = target.read_text(encoding="utf-8")
        checked = self.__dict__.setdefault("_quality_checked", {})
        if len(text.splitlines()) > INLINE_QUALITY_MAX_LINES:
            checked.pop(rel, None)
            return ""
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        if checked.get(rel) == digest:
            return ""
        try:
            guards = importlib.import_module("jbi.guards")
            if guards._is_test_source(rel):
                return ""
            secrets = getattr(self, "_secrets", ())
            used_redact = False

            def _redact(value: str) -> str:
                nonlocal used_redact
                used_redact = True
                return redact(value, secrets)

            note = guards.check_file_quality_block(
                self.root,
                rel,
                max_lines=INLINE_QUALITY_MAX_FINDING_LINES,
                max_chars=INLINE_QUALITY_MAX_FINDING_CHARS,
                redact_fn=_redact if secrets else None,
            )
            if note and secrets and not used_redact:
                note = redact(note, secrets)
            bound = _bound_inline_quality_block(
                note,
                INLINE_QUALITY_MAX_FINDING_LINES,
                INLINE_QUALITY_MAX_FINDING_CHARS,
            ) if note else ""
        except Exception:
            self._store_quality_digest(target, rel, digest, checked)
            raise
        self._store_quality_digest(target, rel, digest, checked)
        self._quality_checks = getattr(self, "_quality_checks", 0) + 1
        return bound

    def _inline_quality_note(self, raw_path: Any) -> str:
        """Run bounded, locked inline quality checks; stop checks for the session after 3 errors."""
        error_path: Any = raw_path
        try:
            with self._get_quality_lock():
                if getattr(self, "_quality_checks", 0) >= INLINE_QUALITY_MAX_CHECKS:
                    return ""
                if getattr(self, "_quality_errors", 0) >= INLINE_QUALITY_MAX_ERROR_LINES:
                    if isinstance(raw_path, (str, os.PathLike)) and Path(raw_path).suffix.lower() in INLINE_QUALITY_SUFFIXES:
                        self._quality_skipped = getattr(self, "_quality_skipped", 0) + 1
                    return ""
                resolved = self._quality_target(raw_path)
                if resolved is None:
                    return ""
                error_path = resolved[1]
                return self._run_inline_quality_check(resolved[0], resolved[1])
        except Exception as exc:
            self._report_quality_error(error_path, exc)
            return ""

    def _resolve(self, raw: Any) -> Path:
        if not isinstance(raw, str) or not raw.strip() or "\0" in raw:
            raise ToolError("bad path")
        p = Path(raw)
        target = Path(os.path.realpath(p if p.is_absolute() else self.root / p))
        if not inside(self.root, target):
            raise ToolError("path is outside the workspace")
        return target

    def _write_target(self, raw: Any) -> tuple[Path, str]:
        if not self.owns:
            raise ToolError("write refused: this stage is read-only and has no write lease")
        target = self._resolve(raw)
        rel = target.relative_to(self.root).as_posix()
        if rel == "." or rel == ".git" or rel.startswith(".git/"):
            raise ToolError("this path is not writable")
        if self.guard.is_read_only(rel):
            raise ToolError(f"write refused: {rel!r} is declared in reads (read-only, not leased)")
        try:
            self.tracking.authorize_write(self.task_id, rel)
        except Exception as exc:
            raise ToolError(f"write refused: {redact(str(exc), self._secrets)}") from None
        return target, rel

    def _put(self, target: Path, content: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not inside(self.root, Path(os.path.realpath(target.parent))):
            raise ToolError("path is outside the workspace")
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)

    def _t_bash(self, inp: dict, deadline: float) -> str:
        cmd = inp.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            raise ToolError("empty command")
        from . import heavy
        with heavy.slot(cmd, wait=min(heavy.AGENT_WAIT_SEC, deadline - self.clock())) as ready:
            if not ready:
                raise ToolError("the command did not run: other tasks use all type-check and build slots of this "
                                "machine. This is no fault in your code. Continue with other work, then run it again")
            return self._bash(cmd, inp, deadline)

    def _bash(self, cmd: str, inp: dict, deadline: float) -> str:
        try:
            self.tracking.authorize_write(self.task_id, self.owns[0] if self.owns else "source", tool_write=False)
        except Exception as exc:
            raise ToolError(f"bash refused: {redact(str(exc), self._secrets)}") from None
        reason = self.guard.check(cmd)
        if reason:
            if reason == SCRIPT_REFUSAL and self.guard.acceptance:
                # 2026-12-27: W05-B7 ran a short form of its acceptance and reported the acceptance as blocked.
                reason += ("; your acceptance command is allowed as this exact text from the workspace root, whole or "
                           f"one part, with nothing after it except ` 2>&1 | tail -50`: {self.guard.acceptance}")
            raise ToolError(f"command refused by the fence: {reason}")
        asked = sleep_seconds(cmd)
        if asked >= SLEEP_COUNT_MIN_SEC:
            if self._slept_sec + asked > SLEEP_BUDGET_SEC:
                raise ToolError(
                    f"the command did not run: this session used {self._slept_sec:.0f} of its {SLEEP_BUDGET_SEC} seconds "
                    "of sleep, and it holds a model slot that other tasks need. Do not wait for a quiet machine. "
                    "Run the check now, or end with your receipt and state what stops you")
            self._slept_sec += asked
        wanted = inp.get("timeout_sec")
        wanted = wanted if isinstance(wanted, int) and not isinstance(wanted, bool) and wanted > 0 else 180
        caps = [float(wanted), deadline - self.clock()]
        if self.bash_max_sec and self.bash_max_sec > 0:
            caps.append(float(self.bash_max_sec))
        limit = max(1.0, min(caps))
        env = fence_env()
        from .sandbox import fenced_argv
        live = self.services_dir if self.services_dir and (self.services_dir / "manifest.json").is_file() else None
        argv, new_fence = fenced_argv(self.guard, cmd, self._private_git, self._shell_root, services_dir=live,
                                     home_allow=self.home_allow)
        with new_fence as fence:
            proc = subprocess.Popen(fence.argv(cmd), cwd=str(self.root), env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                raw, _ = proc.communicate(timeout=limit)
                note = f"[exit_code={proc.returncode}]"
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                raw, _ = proc.communicate()
                note = f"[timed out after {limit:.0f}s]"
        out = raw.decode("utf-8", errors="replace")
        self._private_git.checkpoint()
        if proc.returncode != 0:
            self._shell_rejected.append("command failed after writing")
        if len(out) > BASH_OUT_MAX:
            out = out[:BASH_OUT_MAX // 2] + "\n...[truncated]...\n" + out[-BASH_OUT_MAX // 2:]
        reverted, errors = self.guard.reconcile(cmd)
        reverted = [r for r in reverted if not _is_ephemeral_cache_path(r)]
        body = f"{note}\n{out}"
        if reverted or errors:
            detail = _format_fence_detail(reverted, errors)
            return f"ERROR: fence acted after the command: {detail}\n{body}"
        return body

    def _t_read_file(self, inp: dict, deadline: float) -> str:
        target = self._resolve(inp.get("path"))
        if not target.is_file():
            raise ToolError("file not found")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = inp.get("start_line")
        start = start if isinstance(start, int) and not isinstance(start, bool) and start >= 1 else 1
        end = inp.get("end_line")
        end = end if isinstance(end, int) and not isinstance(end, bool) else start + READ_MAX_LINES - 1
        end = min(end, len(lines), start + READ_MAX_LINES - 1)
        text = "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, end + 1))
        return text[:READ_MAX_CHARS] if text else "(empty range)"

    def _t_write_file(self, inp: dict, deadline: float) -> str:
        content = inp.get("content")
        if not isinstance(content, str) or len(content) > 2_000_000:
            raise ToolError("content must be text of 2 MB or less")
        target, rel = self._write_target(inp.get("path"))
        self._put(target, content)
        return f"OK: wrote {len(content)} chars to {rel}"

    def _t_edit_file(self, inp: dict, deadline: float) -> str:
        target, rel = self._write_target(inp.get("path"))
        old, new = inp.get("old_text"), inp.get("new_text")
        if not isinstance(old, str) or not old or not isinstance(new, str):
            raise ToolError("old_text must be non-empty text and new_text must be text")
        if not target.is_file():
            raise ToolError("file not found")
        src = target.read_text(encoding="utf-8")
        count = src.count(old)
        if count != 1:
            raise ToolError(f"old_text matched {count} times in {rel}. It must match exactly once")
        self._put(target, src.replace(old, new, 1))
        return f"OK: edited {rel}"

    def _t_list_dir(self, inp: dict, deadline: float) -> str:
        target = self._resolve(inp.get("path") or ".")
        if not target.is_dir():
            raise ToolError("directory not found")
        names = [p for p in target.iterdir() if p.name != ".git" and not p.name.startswith(".ckpt")]
        names.sort(key=lambda p: (not p.is_dir(), p.name))
        lines = [f"{p.name}/" if p.is_dir() else f"{p.name} ({p.stat().st_size} B)" for p in names[:200]]
        return "\n".join(lines) or "(empty directory)"

    def _t_grep_files(self, inp: dict, deadline: float) -> str:
        pattern = inp.get("pattern")
        if not isinstance(pattern, str) or not pattern or len(pattern) > 500:
            raise ToolError("pattern must be text of 1 to 500 characters")
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"bad pattern: {exc}") from None
        target = self._resolve(inp.get("path") or ".")
        files: list[Path] = []
        if target.is_file():
            files = [target]
        else:
            for base, dirs, names in os.walk(target, followlinks=False):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                files += [Path(base) / n for n in sorted(names) if not n.startswith(".")]
                if len(files) > 2000:
                    break
        hits: list[str] = []
        for fp in files[:2000]:
            real = Path(os.path.realpath(fp))
            try:
                if not inside(self.root, real) or real.stat().st_size > 512_000:
                    continue
                data = real.read_bytes()
            except OSError:
                continue
            if b"\0" in data[:1024]:
                continue
            for n, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{fp.relative_to(self.root).as_posix()}:{n}: {line[:220]}")
                    if len(hits) >= 60:
                        return "\n".join(hits)
        return "\n".join(hits) or "(no matches)"

    def _t_services(self, inp: dict, deadline: float) -> str:
        """Forward one services request to the run process. It blocks until a result.

        Each heartbeat from the run prints one progress line, so the shim idle timer sees
        output during a long build. The run process enforces GATE and the task grant."""
        if self.services_channel is None:
            raise ToolError("this task has no services; the brief grants none")
        action = inp.get("action")
        if action not in ("up", "status", "logs", "down"):
            raise ToolError("action must be up, status, logs or down")
        request = {"action": action}
        for key in ("names", "source", "name", "tail"):
            if key in inp:
                request[key] = inp[key]
        if action == "logs" and "tail" in request and request["tail"] is not None:
            try:
                request["tail"] = max(1, min(int(request["tail"]), 400))
            except (TypeError, ValueError):
                request["tail"] = 200
        from .services_client import ServiceCallError, call_control

        def beat(message: str) -> None:
            if self.on_progress is not None:
                self.on_progress(f"[jbi.lite] task={self.task_id} services {action}: {message}")
        # A start can wait for room in GATE, and it still has ten minutes to build after that wait.
        timeout = max(5.0, min(1500.0 if action == "up" else 600.0, deadline - self.clock()))
        if action == "up" and timeout > 600.0:
            request["gate_wait_s"] = timeout - 600.0
        try:
            result = call_control(self.services_channel, request, on_beat=beat, timeout=timeout)
        except ServiceCallError as exc:
            raise ToolError(redact(str(exc), self._secrets)) from None
        return json.dumps(result, indent=1, sort_keys=True)[:BASH_OUT_MAX]

    # -- receipt --
    def _write_receipt(self, final_text: str) -> None:
        write_receipt(self.tracking, self.task_id, self.receipt, final_text, self._secrets)


def quality_message(findings: list[str], reply: str, task_id: str) -> str:
    """The next user turn for a PASS that breaks the host rules, or '' when the reply claims no PASS."""
    lines = reply.strip().splitlines()
    if not findings or not lines or not PASS_LINE.match(lines[0]):
        return ""
    return ("Your receipt says PASS, but the host rules refuse this code. Fix each finding now with your tools. "
            "Run the acceptance command again. Then send the complete receipt again; line 1 is "
            f"BRIEF {task_id} | <sha-or-uncommitted> | PASS or FAIL.\n" + "\n".join(findings[:40]))


class LiteHarness(ToolExecutor):
    """One agent loop over the raw messages endpoint with six fenced tools and a services tool."""

    def __init__(self, *, workdir: Path, model: str, task_id: str, tracking: Any, owns: tuple[str, ...],
                 transport: Callable | None = None, session: list[dict] | None = None,
                 max_turns: int = 0, max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS, effort: str = "high",
                 timeout_sec: float = 0.0, bash_max_sec: int = 0, receipt: Path | None = None,
                 repo_context: str = "", frozen_contracts: str = "",
                 before_run: Callable[[], None] | None = None, before_turn: Callable[[], str] | None = None,
                 on_progress: Callable[[str], None] | None = None,
                 checkpoint: Path | None = None,
                 wrap_up_final_turn: bool = False,
                 require_receipt_line: bool = False,
                 compact_threshold: int | None = None,
                 allowed_commits: bool = False, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 services_channel: Path | None = None, services_dir: Path | None = None,
                 home_allow: tuple[str, ...] = (), acceptance: str | None = None,
                 reads: Iterable[str] = (),
                 check_sections: bool = False,
                 receipt_check: Callable[[], list[str]] | None = None):
        # Order of 6c037ad: the transport and the checkpoint check come first, so a bad CLAUDE_MUX_HEADERS
        # or checkpoint leaks no shell temp dir.
        http_timeout = float(timeout_sec) if (timeout_sec is not None and float(timeout_sec) > 0) else 3600.0
        self.transport = transport or HttpTransport(timeout=http_timeout)
        checkpoint_path = Path(checkpoint) if checkpoint else None
        if checkpoint_path is not None and inside(Path(os.path.realpath(workdir)),
                                                  Path(os.path.realpath(checkpoint_path))):
            raise ValueError("checkpoint path must be outside the workspace")
        super().__init__(workdir=workdir, task_id=task_id, tracking=tracking, owns=owns, receipt=receipt,
                         bash_max_sec=bash_max_sec, allowed_commits=allowed_commits, clock=clock,
                         services_channel=services_channel, services_dir=services_dir, home_allow=home_allow,
                         acceptance=acceptance, reads=reads)
        self.model = model
        self.max_turns, self.max_output_tokens, self.effort = max_turns, max_output_tokens, effort
        self.wrap_up_final_turn = wrap_up_final_turn
        self.require_receipt_line = require_receipt_line
        self.check_sections = check_sections
        self.receipt_check = receipt_check
        self.compact_threshold = compact_threshold_for(model) if compact_threshold is None else int(compact_threshold)
        self.compactions = 0
        self.timeout_sec = timeout_sec
        self.system = build_system(repo_context, frozen_contracts)
        self.before_run, self.sleep = before_run, sleep
        self.before_turn = before_turn
        self.on_progress = on_progress
        self.checkpoint = checkpoint_path
        self._messages = strip_marks(session or [])
        self._seeded = bool(self._messages)
        self._ran = False
        self.usage = Usage()

    # -- public --
    def take_messages(self) -> list[dict]:
        """Deep copy of the history with the cache marks of the next call. No state is shared."""
        return apply_cache_marks(self._messages)

    def run(self, brief: str) -> HarnessResult:
        result = HarnessResult()
        if self._seeded or self._ran:
            problem = self._check_before_run()
            if problem:
                result.exit_code, result.final_text = 1, f"ERROR: before_run refused: {problem}"
                return self._finish(result)
        self._messages.append({"role": "user", "content": build_user_content(brief, not self._messages)})
        self._ran = True
        deadline = math.inf if (self.timeout_sec is None or self.timeout_sec <= 0) else (self.clock() + self.timeout_sec)
        last_text = ""
        non_receipt_nudges = 0
        truncation_continuations = 0
        quality_rounds = 0
        early_fail_sent = edited = False
        tracked_prompt_tokens = 0
        # A review stage inherits the task's file list, so `owns` alone does not mark a writer
        # (2026-12-24: three reviewers passed 190 turns because only `not owns` bounded them).
        read_only = bool(self.wrap_up_final_turn or not self.owns)
        turns_since_write = 0
        spin_wrapped = False
        try:
            turn = 0
            while self.max_turns <= 0 or turn < self.max_turns:
                turn += 1
                # The first time at the limit, one turn with no tools asks for the receipt. A session that had
                # finished a merge and its acceptance run lost both here (2026-12-26: S04-B3b).
                spinning = self.max_turns <= 0 and not read_only and turns_since_write >= 80
                spin_wrap = spinning and not spin_wrapped
                spin_wrapped = spin_wrapped or spin_wrap
                if spinning and not spin_wrap:
                    return self._fail(
                        result,
                        f"unproductive read-only spin ({turns_since_write} consecutive turns without editing leased files or emitting a receipt)",
                        last_text,
                        code=2,
                    )
                message = self.before_turn() if self.before_turn else ""
                if message:
                    self._messages.append({"role": "user", "content": [{"type": "text", "text": message}]})
                    if tracked_prompt_tokens:
                        tracked_prompt_tokens += max(1, len(message) // 4)
                if self.clock() >= deadline:
                    return self._fail(result, "timeout", last_text, timed_out=True, code=124)
                readonly_spin_wrap = bool(self.max_turns <= 0 and read_only and turn >= 48)
                final_wrap_up = readonly_spin_wrap or spin_wrap or (
                    self.wrap_up_final_turn and self.max_turns >= 4 and turn == self.max_turns
                )
                if self.max_turns <= 0 and not final_wrap_up:
                    if read_only and turn == 40:
                        nudge_ro = (
                            "You have completed 40 read-only inspection turns. Finish any final check and emit your "
                            f"BRIEF {self.task_id} | <sha-or-uncommitted> | PASS or FAIL receipt."
                        )
                        self._messages.append({"role": "user", "content": [{"type": "text", "text": nudge_ro}]})
                    elif not read_only and turns_since_write in EDIT_NUDGE_TURNS:
                        nudge_rw = (
                            f"You have run {turns_since_write} consecutive turns without editing any leased file. Apply your fix with "
                            f"edit_file or write_file, or emit your BRIEF {self.task_id} | <sha-or-uncommitted> | PASS or FAIL receipt now."
                        )
                        self._messages.append({"role": "user", "content": [{"type": "text", "text": nudge_rw}]})
                if final_wrap_up:
                    self._messages.append({"role": "user", "content": [{"type": "text", "text": (
                        FINAL_ORDER + ": do not call any more tools. Emit your complete "
                        "BRIEF <task> | <sha-or-uncommitted> | PASS or FAIL receipt now based on the evidence gathered."
                        + (SPIN_HANDOVER if spin_wrap else "")
                    )}]})
                elif self._maybe_compact(turn, deadline, tracked_prompt_tokens, last_text):
                    tracked_prompt_tokens = 0
                if self.on_progress is not None:
                    self.on_progress(f"[jbi.lite] task={self.task_id} turn={turn} model={self.model} request")
                payload = build_payload(model=self.model, max_tokens=self.max_output_tokens,
                                        effort=self.effort, system=self.system, messages=self._messages,
                                        tools=[] if final_wrap_up else None)
                if self.check_sections and turn == 1:
                    sent = [t for t in map(message_text, payload["messages"]) if "Brief:\n" in t]
                    missing = missing_sections(sent[-1] if sent else "")
                    if missing:
                        return self._fail(result, section_refusal(missing), last_text)
                resp, err = self._call(payload, deadline)
                if err:
                    return self._fail(result, err[1], last_text, timed_out=err[0] == "timeout",
                                      code=124 if err[0] == "timeout" else 1)
                result.turns = turn
                turn_usage = parse_usage(resp.get("usage"))
                self.usage = add_usage(self.usage, turn_usage)
                result.usage = self.usage
                raw_in = turn_usage.input_tokens or 0
                raw_cache_read = turn_usage.cache_read or 0
                if "gemini" in str(self.model or "").lower() and raw_in >= raw_cache_read:
                    api_in = raw_in + (turn_usage.cache_write or 0)
                else:
                    api_in = raw_in + raw_cache_read + (turn_usage.cache_write or 0)
                content = resp.get("content")
                blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
                if api_in > 0:
                    tracked_prompt_tokens = api_in + max(1, _value_chars(blocks) // 4)
                texts = [str(b.get("text") or "") for b in blocks if b.get("type") == "text"]
                if any(t.strip() for t in texts):
                    last_text = "\n".join(t for t in texts if t.strip())
                uses = [b for b in blocks if b.get("type") == "tool_use"]
                if not blocks:
                    return self._fail(result, "model returned no content", last_text)
                if any(not isinstance(b.get("id"), str) or not b.get("id") for b in uses):
                    return self._fail(result, "tool_use block has no id. History not extended", last_text)
                self._messages.append({"role": "assistant", "content": copy.deepcopy(blocks)})
                self._save(turn, last_text)
                if resp.get("stop_reason") == "refusal":
                    return self._fail(result, "model refused the request", last_text)
                if not uses:
                    if resp.get("stop_reason") == "max_tokens":
                        if (self.max_turns <= 0 or turn < self.max_turns) and truncation_continuations < MAX_TRUNCATION_CONTINUATIONS:
                            truncation_continuations += 1
                            cont_msg = (
                                "Your previous reply reached the per-turn output token limit before completing a tool call or receipt. "
                                "Continue directly from where you stopped; split large edits into smaller write_file or edit_file calls if needed, "
                                f"or start line 1 with BRIEF {self.task_id} | <sha-or-uncommitted> | PASS or FAIL if finished."
                            )
                            if self.on_progress is not None:
                                self.on_progress(f"[jbi.lite] task={self.task_id} turn={turn} max_tokens_continue={truncation_continuations}")
                            self._messages.append({"role": "user", "content": [{"type": "text", "text": cont_msg}]})
                            if tracked_prompt_tokens:
                                tracked_prompt_tokens += max(1, len(cont_msg) // 4)
                            self._save(turn, last_text)
                            continue
                        return self._fail(result, "output truncated at max_tokens", last_text)
                    first_line = last_text.strip().splitlines()[0] if last_text.strip() else ""
                    if (self.require_receipt_line and (self.max_turns <= 0 or turn < self.max_turns)
                            and non_receipt_nudges < 2 and not RECEIPT_LINE.match(first_line)):
                        non_receipt_nudges += 1
                        nudge = (
                            "Your reply did not start with a valid receipt header. If you intended to call a tool, "
                            "invoke the tool directly instead of printing JSON. When finished, start line 1 with: "
                            f"BRIEF {self.task_id} | <sha-or-uncommitted> | PASS or FAIL."
                        )
                        self._messages.append({"role": "user", "content": [{"type": "text", "text": nudge}]})
                        if tracked_prompt_tokens:
                            tracked_prompt_tokens += max(1, len(nudge) // 4)
                        self._save(turn, last_text)
                        continue
                    if (self.receipt_check is not None and quality_rounds < QUALITY_ROUNDS
                            and (self.max_turns <= 0 or turn < self.max_turns)):
                        order = quality_message(self.receipt_check(), last_text, self.task_id)
                        if order:
                            quality_rounds += 1
                            turns_since_write = 0       # the order is new work, with its own turns
                            self._messages.append({"role": "user", "content": [{"type": "text", "text": order}]})
                            if tracked_prompt_tokens:
                                tracked_prompt_tokens += max(1, len(order) // 4)
                            self._save(turn, last_text)
                            continue
                    if (self.max_turns <= 0 and turn > 1 and not (read_only or edited or final_wrap_up or early_fail_sent)
                            and RECEIPT_LINE.match(first_line) and not PASS_LINE.match(first_line)):
                        early_fail_sent = True
                        turns_since_write = 0
                        order = f"{EARLY_FAIL_ORDER}BRIEF {self.task_id} | <sha-or-uncommitted> | PASS or FAIL."
                        self._messages.append({"role": "user", "content": [{"type": "text", "text": order}]})
                        if tracked_prompt_tokens:
                            tracked_prompt_tokens += max(1, len(order) // 4)
                        self._save(turn, last_text)
                        continue
                    result.final_text = last_text
                    self._write_receipt(last_text)
                    if self.on_progress is not None:
                        self.on_progress(f"[jbi.lite] task={self.task_id} turn={turn} done "
                                         f"in={self.usage.input_tokens} out={self.usage.output_tokens} "
                                         f"cache_read={self.usage.cache_read}")
                    return result
                truncation_continuations = 0
                if self.on_progress is not None:
                    tool_summary = ",".join(str(b.get("name") or "?") for b in uses)
                    self.on_progress(f"[jbi.lite] task={self.task_id} turn={turn} tools={tool_summary}")
                results = []
                span_entries: list[dict] = []
                for b in uses:
                    t0 = time.monotonic()
                    res = self._tool_result(b, deadline)
                    dur_ms = int(round((time.monotonic() - t0) * 1000))
                    results.append(res)
                    span_entries.append({
                        "ts": round(time.time(), 3),
                        "task": self.task_id,
                        "turn": turn,
                        "tool": str(b.get("name") or "?"),
                        "duration_ms": dur_ms,
                        "is_error": bool(res.get("is_error")),
                    })
                self._record_tool_spans(turn, span_entries)
                if any(
                    str(b.get("name") or "") in ("write_file", "edit_file") and not res.get("is_error")
                    for b, res in zip(uses, results)
                ):
                    turns_since_write, edited = 0, True
                else:
                    turns_since_write += 1
                self._messages.append({"role": "user", "content": results})
                if tracked_prompt_tokens:
                    tracked_prompt_tokens += max(1, _value_chars(results) // 4)
                self._save(turn, last_text)
            return self._fail(result, f"max_turns {self.max_turns} reached", last_text, code=2)
        finally:
            result.usage = self.usage
            self._finish(result)

    # -- internals --
    def _select_compact_cut(self) -> int:
        """Choose an assistant turn index >= 3 so messages[0] and recent intact pairs stay verbatim."""
        if len(self._messages) < 5 or self._messages[0].get("role") != "user":
            return 0
        tail_budget = max(512, self.compact_threshold // 4)
        tail_tokens = 0
        chosen = 0
        for idx in range(len(self._messages) - 1, 2, -1):
            tail_tokens += max(1, _value_chars(self._messages[idx]) // 4)
            if self._messages[idx].get("role") == "assistant":
                if chosen == 0:
                    chosen = idx
                elif tail_tokens <= tail_budget:
                    chosen = idx
                else:
                    break
        return chosen if chosen >= 3 else 0

    def _maybe_compact(self, turn: int, deadline: float, tracked_tokens: int, last_text: str) -> bool:
        """Fold older middle turns at 50 percent of the context window while keeping TOOLS for KV cache hits."""
        if self.compact_threshold <= 0 or (MAX_COMPACTIONS > 0 and self.compactions >= MAX_COMPACTIONS):
            return False
        char_est = estimate_context_tokens(self.system, self._messages)
        capped_tracked = min(tracked_tokens, max(char_est * 2, char_est + 32_000))
        est_tokens = max(char_est, capped_tracked)
        if est_tokens < self.compact_threshold:
            return False
        cut_idx = self._select_compact_cut()
        if cut_idx < 3 or self.clock() >= deadline:
            return False
        middle = self._messages[1:cut_idx]
        summary_messages = [
            *copy.deepcopy(self._messages[:cut_idx]),
            {"role": "user", "content": [{"type": "text", "text": COMPACT_PROMPT}]},
        ]
        # Keep TOOLS unchanged in the payload prefix so local/cloud KV caches reuse the full prompt prefix.
        payload = build_payload(model=self.model, max_tokens=self.max_output_tokens,
                                effort=self.effort, system=self.system, messages=summary_messages,
                                tools=None)
        if self.model.startswith("gemini-"):
            payload["tool_choice"] = {"type": "none"}       # other providers keep the payload, and so their cache
        resp, err = self._call(payload, deadline)
        summary_text = ""
        if not err and isinstance(resp, dict):
            self.usage = add_usage(self.usage, parse_usage(resp.get("usage")))
            content = resp.get("content")
            blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
            texts = [str(b.get("text") or "").strip() for b in blocks if b.get("type") == "text"]
            summary_text = "\n\n".join(t for t in texts if t)
        if len(summary_text) < MIN_CHECKPOINT_CHARS:
            # One line of narration is no checkpoint: S03-B2c and W04-FX3 read the same files again after each
            # of ten compactions, and one review used 700,000 output tokens (2026-12-27).
            summary_text = "\n\n".join(t for t in (summary_text, _deterministic_checkpoint(middle)) if t)
        checkpoint_pair = [
            {"role": "assistant", "content": [{"type": "text", "text": (
                f"<context_checkpoint>\n{summary_text}\n</context_checkpoint>"
            )}]},
            {"role": "user", "content": [{"type": "text", "text": (
                "Context checkpoint recorded. Continue the task from the checkpoint and recent turns below."
            )}]},
        ]
        self._messages = [self._messages[0], *checkpoint_pair, *self._messages[cut_idx:]]
        self.compactions += 1
        after_tokens = estimate_context_tokens(self.system, self._messages)
        if self.on_progress is not None:
            self.on_progress(f"[jbi.lite] task={self.task_id} turn={turn} autocompact#{self.compactions} "
                             f"tokens~{est_tokens}->{after_tokens} folded_msgs={len(middle)}")
        self._save(turn, last_text)
        return True

    def _check_before_run(self) -> str | None:
        try:
            if self.before_run is not None:
                self.before_run()
                return None
            if self.guard._rev() != self.guard.head or self.guard.snapshot() != self.guard.baseline:
                return "workdir is not clean at its base commit"
            fleet = getattr(self.tracking, "fleet", None)
            for lease in (fleet()["leases"] if callable(fleet) else []):
                if (lease.get("released_at") is None and lease.get("task_id") != self.task_id
                        and os.path.realpath(lease.get("worktree", "")) == str(self.root)):
                    return f"task {lease.get('task_id')} holds a live lease on this workdir"
        except Exception as exc:
            return redact(str(exc), self._secrets)
        return None

    def _fail(self, result: HarnessResult, reason: str, last_text: str, *, timed_out: bool = False,
              code: int = 1) -> HarnessResult:
        text = f"ERROR: {redact(reason, self._secrets)}" + agent_text_block(last_text)
        result.final_text, result.exit_code, result.timed_out = text, code, timed_out
        self._save(result.turns, text)
        return result

    def _record_tool_spans(self, turn: int, entries: list[dict]) -> None:
        """Persist per-tool wall-clock latency spans to tool-spans.jsonl and log slow calls (>=500ms)."""
        if not entries:
            return
        if self.checkpoint is not None:
            try:
                span_path = self.checkpoint.parent / "tool-spans.jsonl"
                span_path.parent.mkdir(parents=True, exist_ok=True)
                with span_path.open("a", encoding="utf-8") as fh:
                    for entry in entries:
                        fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
            except OSError:
                pass
        if self.on_progress is not None and any(e["duration_ms"] >= 500 for e in entries):
            timing = ",".join(f"{e['tool']}:{e['duration_ms']}ms" for e in entries)
            self.on_progress(f"[jbi.lite] task={self.task_id} turn={turn} tool_spans={timing}")

    def _save(self, turns: int, final_text: str) -> None:
        if self.checkpoint is not None:
            save_checkpoint(self.checkpoint, self._messages, turns, final_text, self._secrets)

    def _call(self, payload: dict, deadline: float) -> tuple[dict | None, tuple[str, str] | None]:
        """One model call with retries (3 retries for HTTP 502/503/504, 2 for other retryable errors)."""
        attempt = 0
        while True:
            try:
                resp = self.transport(payload)
            except HttpError as exc:
                if exc.status == 400 and isinstance(payload.get("max_tokens"), int):
                    body_lower = str(exc.body or "").lower()
                    if any(tok in body_lower for tok in ("max_tokens", "max_output_tokens", "max_completion_tokens")):
                        cur_mt = int(payload["max_tokens"])
                        lower_mt = next((m for m in MAX_TOKEN_STEPDOWN_LADDER if m < cur_mt), None)
                        if lower_mt is not None:
                            payload = {**payload, "max_tokens": lower_mt}
                            self.max_output_tokens = lower_mt
                            continue
                max_retries = 3 if exc.status in GATEWAY_RETRYABLE_HTTP else 2
                if exc.status in RETRYABLE_HTTP and attempt < max_retries:
                    if not self._wait(exc.retry_after, attempt, deadline):
                        return None, ("timeout", "deadline reached while waiting to retry")
                    attempt += 1
                    continue
                return None, ("http", redact(f"HTTP {exc.status}: {exc.body}", self._secrets))
            except TimeoutError:
                if attempt < 2:
                    if not self._wait(None, attempt, deadline):
                        return None, ("timeout", "deadline reached while waiting to retry")
                    attempt += 1
                    continue
                return None, ("timeout", "endpoint timed out")
            except Exception as exc:
                return None, ("protocol", redact(f"{type(exc).__name__}: {exc}", self._secrets))
            if not isinstance(resp, dict):
                return None, ("protocol", "endpoint answer is not an object")
            return resp, None

    def _wait(self, retry_after: float | None, attempt: int, deadline: float) -> bool:
        delay = min(30.0, retry_after if retry_after is not None else 2.0 * (2 ** attempt))
        if self.clock() + delay >= deadline:
            return False
        self.sleep(delay)
        return True

    # -- the six tools, in fixed order --
