"""A stdio MCP server that serves the six fenced harness tools and the services tool to the `claude` CLI.

Run as `python -m claude_mux_lite.mcp_tools SPEC.json`. It builds one ToolExecutor from the spec,
so a tool call takes the same lease, guard, fence and private git path as LiteHarness. On stdin
EOF (or SIGTERM) it publishes the private git commits, writes a status file and exits.
Standard library only. Messages are JSON-RPC 2.0, one per line.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

from .harness import TOOL_NAMES, TOOLS, HarnessResult, ToolExecutor
from .sandbox import adopt_git_record

try:                                            # resolve prctl before any fork (as jbi/shim.py does)
    _PRCTL = ctypes.CDLL(None, use_errno=True).prctl if sys.platform.startswith("linux") else None
except (OSError, AttributeError):
    _PRCTL = None
PR_SET_PDEATHSIG = 1
PR_SET_CHILD_SUBREAPER = 36
PR_GET_CHILD_SUBREAPER = 37
PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "jbi"


def set_parent_death_signal(sig: int = signal.SIGTERM) -> None:
    """Ask the kernel to send `sig` to this process when its parent dies. A SIGKILL of the parent still stops us.

    A preexec_fn calls this in a forked child, so it uses the pointer that import resolved: no ctypes lookup."""
    if _PRCTL is None:
        return
    try:
        _PRCTL(PR_SET_PDEATHSIG, int(sig), 0, 0, 0)
    except Exception:
        pass


def set_child_subreaper(on: bool) -> bool:
    """Make this process the reaper of its orphaned descendants. Returns True when the kernel accepted it."""
    if _PRCTL is None:
        return False
    try:
        return _PRCTL(PR_SET_CHILD_SUBREAPER, 1 if on else 0, 0, 0, 0) == 0
    except Exception:
        return False


def is_child_subreaper() -> bool:
    """True when this process is a child subreaper."""
    if _PRCTL is None:
        return False
    value = ctypes.c_int(0)
    try:
        return _PRCTL(PR_GET_CHILD_SUBREAPER, ctypes.byref(value), 0, 0, 0) == 0 and value.value != 0
    except Exception:
        return False


def child_pids() -> set[int]:
    """Every unreaped child of this process, from each thread's children list."""
    me, found = os.getpid(), set()
    try:
        names = os.listdir(f"/proc/{me}/task")
    except OSError:
        return found
    for tid in names:
        try:
            kids = open(f"/proc/{me}/task/{tid}/children").read().split()
        except OSError:
            continue
        found.update(int(kid) for kid in kids if kid.isdigit())
    return found


def _child_groups() -> list[int]:
    """Process groups that this process leads for its own children. Fenced bash runs in one of them."""
    found = []
    for kid in sorted(child_pids()):
        try:
            if os.getpgid(kid) == kid:
                found.append(kid)
        except OSError:
            continue
    return found


def status_path(spec: dict) -> Path:
    """Where the server leaves its finish status for the parent process."""
    return Path(str(spec["usage_path"]) + ".mcp")


def mcp_tool_list() -> list[dict]:
    return [{"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]}
            for t in TOOLS]


class McpServer:
    def __init__(self, executor: ToolExecutor, timeout_sec: float = 0.0):
        self.executor = executor
        self.stop_signal = 0            # set by the signal handler; the serve loop ends after the open call
        self.in_call = False
        self.deadline = (math.inf if (timeout_sec is None or float(timeout_sec) <= 0)
                         else executor.clock() + float(timeout_sec))

    def handle(self, message: Any) -> dict | None:
        """The reply for one request, or None for a notification."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
        method, ident = message.get("method"), message.get("id")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        if "id" not in message:
            return None                                   # notifications/initialized and any other
        if method == "initialize":
            return self._ok(ident, {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                                    "serverInfo": {"name": SERVER_NAME, "version": "1"}})
        if method == "ping":
            return self._ok(ident, {})
        if method == "tools/list":
            return self._ok(ident, {"tools": mcp_tool_list()})
        if method == "tools/call":
            name, arguments = params.get("name"), params.get("arguments")
            if name not in TOOL_NAMES:
                return {"jsonrpc": "2.0", "id": ident,
                        "error": {"code": -32602, "message": f"unknown tool {name!r}"}}
            block = {"id": "mcp", "name": name, "input": arguments if arguments is not None else {}}
            self.in_call = True
            try:
                out = self.executor._tool_result(block, self.deadline)
            finally:
                self.in_call = False
            return self._ok(ident, {"content": [{"type": "text", "text": str(out.get("content") or "")}],
                                    "isError": bool(out.get("is_error"))})
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"unknown method {method!r}"}}

    @staticmethod
    def _ok(ident: Any, result: dict) -> dict:
        return {"jsonrpc": "2.0", "id": ident, "result": result}

    def serve(self, stdin, stdout) -> None:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                reply: dict | None = {"jsonrpc": "2.0", "id": None,
                                      "error": {"code": -32700, "message": "parse error"}}
            else:
                reply = self.handle(message)
            if reply is not None:
                try:
                    stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
                    stdout.flush()
                except (OSError, ValueError):
                    pass
            if self.stop_signal:
                return

    def on_signal(self, signum: int) -> None:
        """Stop the agent. An open bash call is killed so that it returns and the fence reconciles."""
        self.stop_signal = self.stop_signal or signum
        if self.in_call:
            for pgid in _child_groups():
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    pass
        else:
            raise SystemExit(0)


def build_executor(spec: dict, tracking: Any, shell_parent: Path | None = None) -> ToolExecutor:
    return ToolExecutor(workdir=Path(spec["workdir"]), task_id=spec["task_id"], tracking=tracking,
                        owns=tuple(spec["owns"]),
                        reads=tuple(str(x) for x in spec.get("reads") or ()),
                        receipt=Path(spec["receipt"]) if spec.get("receipt") else None,
                        shell_parent=shell_parent,
                        services_channel=Path(spec["services_channel"]) if spec.get("services_channel") else None,
                        services_dir=Path(spec["services_dir"]) if spec.get("services_dir") else None,
                        home_allow=tuple(str(x) for x in spec.get("home_allow") or ()),
                        acceptance=spec.get("acceptance"))


def main(arguments: list[str]) -> int:
    """`SPEC.json [SHELL_PARENT]`. SHELL_PARENT is the scratch parent that the lite parent made and removes."""
    if len(arguments) not in (1, 2):
        print("usage: python -m claude_mux_lite.mcp_tools SPEC.json [SHELL_PARENT]", file=sys.stderr)
        return 2
    from jbi.tracking import Tracking
    spec = json.loads(Path(arguments[0]).read_text(encoding="utf-8"))
    adopt_git_record(spec)
    tracking = Tracking(Path(spec["tracking"]))
    executor = build_executor(spec, tracking, Path(arguments[1]) if len(arguments) == 2 else None)
    server = McpServer(executor, float(spec.get("timeout_sec", 0.0)))

    start_parent = os.getppid()
    set_parent_death_signal(signal.SIGTERM)
    parent_gone = os.getppid() != start_parent

    def _term(signum, frame):
        server.on_signal(signum)
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGHUP, _term)
    try:
        if not parent_gone:
            server.serve(sys.stdin, sys.stdout)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        stopped = server.stop_signal or (signal.SIGTERM if parent_gone else 0)
        try:
            executor.guard.reconcile()
        except Exception:
            pass
        result = executor._finish(HarnessResult())
        if stopped and not result.exit_code:
            result.exit_code = 128 + int(stopped)
        try:
            status_path(spec).write_text(json.dumps({"exit_code": result.exit_code,
                                                     "error": result.final_text,
                                                     "records": executor.guard.records,
                                                     "ended": time.time()}))
        except OSError:
            pass
        tracking.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
