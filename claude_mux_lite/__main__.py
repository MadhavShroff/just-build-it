"""Run one leased agent dispatch. No credential or header map enters the spec file."""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from .harness import (RECEIPT_LINE, SYSTEM_RULES, TOOL_NAMES, HarnessResult, LiteHarness, Usage, add_usage,
                      build_system, build_user_content, fence_env, redact, strip_marks, write_receipt)
from .mcp_tools import set_parent_death_signal
from jbi.store import now
from jbi.tracking import Tracking

_READONLY_RECEIPT_RE = re.compile(
    r"-(?:review(?:-[a-z0-9-]+)?|verify|security|test-audit|methodology-audit|dry-run)-\d+\.txt$"
)


def _is_brief_turn(msg: dict) -> bool:
    if msg.get("role") != "user":
        return False
    content = msg.get("content")
    if isinstance(content, str):
        return True
    if isinstance(content, list):
        return not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
    return False


def _continuation_messages(messages: list[dict]) -> tuple[list[dict], str]:
    """Keep complete exchanges; cap multi-attempt history to the latest attempt."""
    kept = list(messages)
    discarded: list[str] = []
    while kept:
        last = kept[-1]
        content = last.get("content")
        if last.get("role") == "assistant":
            blocks = content if isinstance(content, list) else []
            if any(block.get("type") == "tool_use" for block in blocks if isinstance(block, dict)):
                discarded.append("an unanswered tool call")
                kept.pop()
                continue
            break
        if last.get("role") == "user":
            blocks = content if isinstance(content, list) else []
            if not any(block.get("type") == "tool_result" for block in blocks if isinstance(block, dict)):
                discarded.append("the incomplete previous turn")
                kept.pop()
                continue
        break
    if len(kept) > 4 and kept[-1].get("role") == "assistant":
        last_blocks = kept[-1].get("content")
        last_texts = ([last_blocks] if isinstance(last_blocks, str)
                      else [str(b.get("text") or "") for b in (last_blocks or [])
                            if isinstance(b, dict) and b.get("type") == "text"])
        first_line = "\n".join(t for t in last_texts if t.strip()).strip().splitlines()
        if first_line and RECEIPT_LINE.match(first_line[0]) and first_line[0].rstrip().endswith("| PASS"):
            kept = []
    if len(kept) > 30:
        brief_indices = [idx for idx, m in enumerate(kept) if _is_brief_turn(m)]
        if len(brief_indices) > 1:
            kept = kept[brief_indices[-1]:]
    if not discarded:
        return kept, ""
    return kept, ("The previous attempt ended before a valid reply. Its incomplete exchange is omitted. "
                  "Continue the same task with this correction: " + " and ".join(discarded) + ".\n\n")


# ---- the `claude` CLI transport -------------------------------------------------------------

CLI_FLAGS_KEEP = ("CLAUDE_CONFIG_DIR",)
CLI_ENV_DROP_PREFIXES = ("ANTHROPIC_", "CLAUDE_MUX_")
CLI_ENV_DROP = ("CLAUDECODE",)
ARGV_PROMPT_MAX = 100_000
RATE_LIMIT_RE = re.compile(r"\b429\b|rate[_ ]limit", re.IGNORECASE)
LIMIT_TEXT_RE = re.compile(r"hit your\b.{0,40}\blimit|temporarily limiting requests", re.IGNORECASE)
RESETS_IN_RE = re.compile(r"\bresets?\s+in\b", re.IGNORECASE)
MCP_SERVER_NAME = "jbi"
FOLLOWUP_MAX = 2
FOLLOWUP_TIMEOUT_SEC = 300.0
TRANSCRIPT_MAX_BYTES = 200_000
WRAP_UP_TEXT = ("Final turn reached: do not call any more tools. Emit your complete "
                "BRIEF <task> | <sha-or-uncommitted> | PASS or FAIL receipt now based on the evidence gathered.")


def nudge_text(task_id: str) -> str:
    return ("Your reply did not start with a valid receipt header. "
            f"When finished, start line 1 with: BRIEF {task_id} | <sha-or-uncommitted> | PASS or FAIL.")


def cli_binary() -> str:
    """The `claude` binary. JBI_CLAUDE_BIN overrides the PATH search."""
    return os.environ.get("JBI_CLAUDE_BIN") or shutil.which("claude") or "claude"


def cli_env() -> dict[str, str]:
    """The CLI child environment: the fence allowlist, HOME for the sign-in, no credential variable.

    Two layers keep a credential out: the fence allowlist and the drop filter. Each works alone.
    The CLI keeps no auto-memory, so the founder's memory index never enters the agent context."""
    env = fence_env()
    for name in CLI_FLAGS_KEEP:
        if name in os.environ:
            env[name] = os.environ[name]
    env = {k: v for k, v in env.items()
           if k not in CLI_ENV_DROP and not k.startswith(CLI_ENV_DROP_PREFIXES)}
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    return env


def mcp_config(spec_path: Path) -> str:
    """The inline MCP config that names the fenced tool server for this spec."""
    package_root = str(Path(__file__).resolve().parent.parent)
    server = {"command": sys.executable, "args": ["-m", "claude_mux_lite.mcp_tools", str(spec_path)],
              "env": {"PYTHONPATH": package_root, "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                      "HOME": os.environ.get("HOME", "")}}
    return json.dumps({"mcpServers": {MCP_SERVER_NAME: server}}, separators=(",", ":"))


def cli_argv(spec: dict, spec_path: Path | None, system_text: str, system_file: Path | None = None,
             *, tools: bool = True) -> list[str]:
    """The CLI argv. With `tools` false the call names no MCP server and allows no tool."""
    argv = [cli_binary(), "-p", "--model", spec["model"], "--output-format", "stream-json", "--verbose",
            "--tools", "", "--strict-mcp-config"]
    if tools:
        allowed = ",".join(f"mcp__{MCP_SERVER_NAME}__{name}" for name in TOOL_NAMES)
        argv += ["--mcp-config", mcp_config(spec_path), "--allowedTools", allowed]
    argv += ["--setting-sources", "", "--disable-slash-commands",
             "--no-session-persistence", "--permission-mode", "dontAsk"]
    if system_file is not None:
        argv += ["--append-system-prompt-file", str(system_file)]
    else:
        argv += ["--append-system-prompt", system_text]
    return argv + ["--effort", str(spec.get("effort", "high"))]


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except OSError:
        pass


def _drain_group(proc: subprocess.Popen, status_file: Path, stop: bool) -> None:
    """End the CLI process group. The tool server needs time to publish its private commits.

    With `stop` set, send SIGTERM first. Wait for the server status file while the group lives.
    Then send SIGKILL to whatever remains."""
    if stop:
        _signal_group(proc, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        _signal_group(proc, signal.SIGTERM)
    until = time.monotonic() + 30
    while not status_file.exists() and time.monotonic() < until and _group_alive(proc.pid):
        time.sleep(0.2)
    _signal_group(proc, signal.SIGKILL)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _cli_usage(raw: object) -> Usage:
    if not isinstance(raw, dict):
        return Usage()

    def num(key: str) -> int | None:
        value = raw.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    return Usage(num("input_tokens"), num("output_tokens"), num("cache_read_input_tokens"),
                 num("cache_creation_input_tokens"))


def _error_text(message: str, *, status: object = None, rate: dict | None = None) -> str:
    """The failure line. A limit gives `ERROR: HTTP 429: ...`, with the stated reset when the CLI knows it.

    The reset comes from the last rate_limit_event. A transient 429 with an `allowed` event states no reset,
    because that event holds the reset of a window that is not spent. A "hit your ... limit" text always uses it."""
    message = message.strip() or "claude CLI failed"
    if not (status == 429 or RATE_LIMIT_RE.search(message) or LIMIT_TEXT_RE.search(message)):
        return f"ERROR: {message}"
    text = f"ERROR: HTTP 429: {' '.join(message.split())}"
    resets_at = (rate or {}).get("resetsAt")
    state = (rate or {}).get("status")
    spent = (isinstance(state, str) and bool(state) and not state.startswith("allowed")) \
        or bool(re.search(r"hit your\b.{0,40}\blimit", message, re.IGNORECASE))
    if (isinstance(resets_at, (int, float)) and not isinstance(resets_at, bool) and spent
            and not RESETS_IN_RE.search(message)):
        remaining = int(resets_at - time.time())
        if remaining > 0:
            text += f" resets in {remaining}s"
    return text


def _block_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(b.get("text") or "") for b in content if isinstance(b, dict))
    return ""


def _cli_preexec() -> None:
    set_parent_death_signal()


class _CliStream:
    """One `claude` child in its own session, and a reader thread for each pipe."""

    def __init__(self, argv: list[str], cwd: str, prompt: str):
        self.proc = subprocess.Popen(argv, cwd=cwd, env=cli_env(), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
                                     preexec_fn=_cli_preexec, text=True, encoding="utf-8", errors="replace")
        self._lines: queue.Queue = queue.Queue()
        self._stderr: list[str] = []
        threading.Thread(target=self._pump_out, daemon=True).start()
        threading.Thread(target=self._pump_err, daemon=True).start()
        try:
            self.proc.stdin.write(prompt)
            self.proc.stdin.close()
        except OSError:
            pass

    def _pump_out(self) -> None:
        for line in self.proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _pump_err(self) -> None:
        for line in self.proc.stderr:
            self._stderr.append(line)
            if sum(len(p) for p in self._stderr) > 20000:
                del self._stderr[:len(self._stderr) // 2]

    def read(self, timeout: float):
        """A stdout line, None at end of output, or queue.Empty after `timeout`."""
        return self._lines.get(timeout=timeout)

    def stderr_tail(self) -> str:
        return "".join(self._stderr).strip()[-2000:]


def _transcript_tail(parts: list[str]) -> str:
    """The newest text of the run, at most TRANSCRIPT_MAX_BYTES."""
    data = "\n\n".join(parts).encode("utf-8")
    if len(data) <= TRANSCRIPT_MAX_BYTES:
        return data.decode("utf-8")
    return "[older text cut]\n" + data[-TRANSCRIPT_MAX_BYTES:].decode("utf-8", errors="ignore")


def _followup(spec: dict, system_text: str, system_file: Path | None, prompt: str,
              stop_sig: list) -> tuple[dict | None, str]:
    """One CLI call with no tools. Returns (result event, last assistant text)."""
    try:
        stream = _CliStream(cli_argv(spec, None, system_text, system_file, tools=False),
                            str(spec["workdir"]), prompt)
    except OSError:
        return None, ""
    deadline = time.monotonic() + FOLLOWUP_TIMEOUT_SEC
    final: dict | None = None
    last_text = ""
    try:
        while not stop_sig and time.monotonic() < deadline:
            try:
                line = stream.read(0.5)
            except queue.Empty:
                continue
            if line is None:
                break
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "assistant" and isinstance(event.get("message"), dict):
                texts = [str(b.get("text") or "") for b in (event["message"].get("content") or [])
                         if isinstance(b, dict) and b.get("type") == "text"]
                if any(t.strip() for t in texts):
                    last_text = "\n".join(t for t in texts if t.strip())
            elif event.get("type") == "result":
                final = event
    finally:
        _signal_group(stream.proc, signal.SIGKILL)
        try:
            stream.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    return final, last_text


def run_cli(spec: dict, spec_path: Path, brief: str, *, tracking, timeout_sec: float, max_turns: int,
            progress=None, require_receipt: bool = False, wrap_up: bool = False,
            inbox=None) -> HarnessResult:
    """Run one dispatch through the `claude` CLI with the fenced MCP tools. Same result shape as LiteHarness.

    SIGTERM and SIGHUP stop the agent: the CLI group is drained as for a timeout, and the result is non-zero.
    A readonly stage (`wrap_up`) that hits the turn limit gets a receipt call with no tools.
    A stage that needs a receipt (`require_receipt`) gets up to two follow-up calls for a bad first line."""
    result = HarnessResult()
    secrets: list[str] = []
    budget = (f"\n\nTurn budget: this run allows {max_turns} model turns. Each reply that holds a tool call "
              f"uses one turn. Put your receipt in a reply that holds no tool call. "
              f"The run stops after turn {max_turns}, and you can call no more tools.")
    system_text = build_system(spec.get("repo_context", ""), spec.get("frozen_contracts", ""))[0]["text"] + budget
    system_file = None
    if len(system_text.encode("utf-8")) > ARGV_PROMPT_MAX:
        system_file = Path(spec["checkpoint"]).parent / "system-prompt.txt"
        system_file.parent.mkdir(parents=True, exist_ok=True)
        system_file.write_text(system_text, encoding="utf-8")
    status_file = Path(str(spec["usage_path"]) + ".mcp")
    try:
        status_file.unlink()
    except OSError:
        pass
    stop_sig: list[int] = []

    def on_stop(signum, frame) -> None:
        stop_sig.append(signum)

    previous: dict[int, object] = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            previous[sig] = signal.signal(sig, on_stop)
        except ValueError:                              # not the main thread
            pass
    stream: _CliStream | None = None
    drained = False
    try:
        start_text = inbox() if inbox else ""
        try:
            stream = _CliStream(cli_argv(spec, spec_path, system_text, system_file), str(spec["workdir"]),
                                brief + (("\n\n" + start_text) if start_text else ""))
        except OSError as exc:
            result.exit_code, result.final_text = 127, f"ERROR: cannot start the claude CLI: {exc}"
            return result
        proc = stream.proc
        deadline = time.monotonic() + timeout_sec
        message_ids: set[str] = set()
        last_text = ""
        final_event: dict | None = None
        rate: dict = {}
        transcript: list[str] = []
        killed = ""
        while True:
            if stop_sig:
                killed = "signal"
                break
            if time.monotonic() >= deadline:
                killed = "timeout"
                break
            try:
                line = stream.read(0.5)
            except queue.Empty:
                continue
            if line is None:
                break
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "assistant" and isinstance(event.get("message"), dict):
                msg = event["message"]
                ident = msg.get("id") or f"anon-{len(message_ids)}"
                if ident not in message_ids:
                    message_ids.add(str(ident))
                    result.turns = len(message_ids)
                    if progress is not None:
                        progress(f"[jbi.lite] task={spec['task_id']} turn={result.turns} model={spec['model']} cli")
                texts = [str(b.get("text") or "") for b in (msg.get("content") or [])
                         if isinstance(b, dict) and b.get("type") == "text"]
                if any(t.strip() for t in texts):
                    last_text = "\n".join(t for t in texts if t.strip())
                    transcript.append("[assistant]\n" + last_text)
                if len(message_ids) > max_turns:
                    killed = "max_turns"
                    break
            elif kind == "user" and isinstance(event.get("message"), dict):
                content = event["message"].get("content")
                for block in (content if isinstance(content, list) else []):
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        transcript.append("[tool result]\n" + _block_text(block.get("content")))
            elif kind == "rate_limit_event" and isinstance(event.get("rate_limit_info"), dict):
                rate = event["rate_limit_info"]
            elif kind == "result":
                final_event = event
        _drain_group(proc, status_file, stop=bool(killed))
        drained = True
        if stop_sig and not killed:
            killed = "signal"
        publish_error = ""
        try:
            status = json.loads(status_file.read_text(encoding="utf-8"))
            if status.get("exit_code"):
                publish_error = str(status.get("error") or "")
        except (OSError, ValueError):
            pass
        if final_event is not None:
            result.usage = _cli_usage(final_event.get("usage"))
            num_turns = final_event.get("num_turns")
            if isinstance(num_turns, int) and not isinstance(num_turns, bool) and num_turns > result.turns:
                result.turns = num_turns

        def receipt_followups(first_instruction: str) -> str:
            """Up to FOLLOWUP_MAX calls with no tools. Returns the first reply with a valid header, else ''."""
            instruction = first_instruction
            for _ in range(FOLLOWUP_MAX):
                if stop_sig:
                    return ""
                more = inbox() if inbox else ""
                prompt = (f"{brief}\n\n--- Work done so far in this run (text and tool results only) ---\n"
                          f"{_transcript_tail(transcript)}\n\n--- Instruction ---\n{instruction}"
                          + (f"\n\n{more}" if more else ""))
                final, text = _followup(spec, system_text, system_file, prompt, stop_sig)
                if final is None:
                    return ""
                result.usage = add_usage(result.usage, _cli_usage(final.get("usage")))
                if final.get("is_error"):
                    return ""
                reply = str(final.get("result") or text).strip()
                first = reply.splitlines()[0] if reply else ""
                if RECEIPT_LINE.match(first):
                    return reply
                transcript.append("[assistant]\n" + reply)
                instruction = nudge_text(spec["task_id"])
            return ""

        if killed == "timeout":
            result.exit_code, result.timed_out = 124, True
            result.final_text = "ERROR: timeout" + (f"\nLast agent text:\n{last_text}" if last_text else "")
        elif killed == "signal":
            result.exit_code = 128 + stop_sig[0]
            result.final_text = f"ERROR: stopped by {signal.Signals(stop_sig[0]).name}"
        elif killed == "max_turns":
            result.exit_code = 2
            result.final_text = (f"ERROR: max_turns {max_turns} reached"
                                 + (f"\nLast agent text:\n{last_text}" if last_text else ""))
            reply = receipt_followups(WRAP_UP_TEXT) if wrap_up else ""
            if reply:
                result.exit_code, result.final_text = 0, reply
                write_receipt(tracking, spec["task_id"], Path(spec["receipt"]) if spec.get("receipt") else None,
                              reply, secrets)
        elif final_event is not None and final_event.get("is_error"):
            result.exit_code = 1
            result.final_text = _error_text(str(final_event.get("result") or last_text),
                                            status=final_event.get("api_error_status"), rate=rate)
        elif final_event is not None:
            result.final_text = str(final_event.get("result") or last_text)
            first = result.final_text.strip().splitlines()[0] if result.final_text.strip() else ""
            if require_receipt and not RECEIPT_LINE.match(first):
                reply = receipt_followups(nudge_text(spec["task_id"]))
                if reply:
                    result.final_text = reply
            write_receipt(tracking, spec["task_id"], Path(spec["receipt"]) if spec.get("receipt") else None,
                          result.final_text, secrets)
        else:
            result.exit_code = 1
            result.final_text = _error_text(
                f"claude CLI ended with no result (exit {proc.returncode}). {stream.stderr_tail()}", rate=rate)
        if publish_error:
            if result.exit_code:
                result.final_text += "\n" + publish_error
            else:
                result.exit_code, result.final_text = 1, publish_error
        result.final_text = redact(result.final_text, secrets)
        return result
    finally:
        if stream is not None and not drained:
            _drain_group(stream.proc, status_file, stop=True)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except OSError:
        return False
    return True


def bootstrap(spec_path: str) -> int:
    """Read the real credentials once, start the private broker, then exec the neutral child.

    This mode never opens the spec contents and never touches tracking."""
    from . import credentials
    if (os.environ.get(credentials.PROVIDER_ENV_VAR) or "").strip().lower() == "claude":
        credentials.exec_child(spec_path, os.environ, {}, keep=credentials.CLAUDE_CLI_KEEP)
        return 3
    try:
        extra = credentials.start_broker(Path(spec_path).resolve().parent, os.environ)
    except credentials.BrokerError as error:
        print(f"credential broker failed: {error}", file=sys.stderr)
        return 3
    credentials.exec_child(spec_path, os.environ, extra)
    return 3                                    # not reached: exec replaced this process


def main(arguments: list[str]) -> int:
    if len(arguments) == 2 and arguments[0] == "--bootstrap":
        return bootstrap(arguments[1])
    if len(arguments) != 1:
        print("usage: python -m claude_mux_lite [--bootstrap] SPEC.json", file=sys.stderr)
        return 2
    spec = json.loads(Path(arguments[0]).read_text(encoding="utf-8"))
    tracking_path = Path(spec["tracking"])
    usage_path = Path(spec["usage_path"])
    if not tracking_path.is_file():
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        usage_path.write_text(json.dumps({"exit_code": 3,
                                         "final_text": "internal store is missing", "ended_at": now()}))
        print("internal store is missing", file=sys.stderr, flush=True)
        return 3
    tracking = Tracking(tracking_path)
    history: list[dict] = []
    usage_path = Path(spec["usage_path"])
    try:
        receipt_name = Path(spec["receipt"]).name if spec.get("receipt") else ""
        is_readonly_stage = (spec.get("role") in ("review", "verify", "security")
                             or bool(_READONLY_RECEIPT_RE.search(receipt_name)))
        is_jbi_stage = is_readonly_stage or bool(re.search(r"-implement-\d+\.txt$", receipt_name))
        history_key = spec.get("history_session_id") or spec["session_id"]
        if spec.get("continuation") and not is_readonly_stage:
            history, correction_note = _continuation_messages(tracking.session_history(history_key))
        else:
            correction_note = ""
        timeout_sec = float(spec.get("timeout_sec", 1800))
        max_turns = int(spec.get("max_turns", 200))
        if is_readonly_stage:
            timeout_sec = min(timeout_sec, 1080.0)
            max_turns = min(max_turns, 16)
        def inbox() -> str:
            text = []
            for message in tracking.pending_messages(spec["session_id"]):
                text.append(f"Message from {message['sender']}: {message['text']}")
                tracking.message_receipt(message["id"], "delivered", "injected before the next model turn")
            return "\n".join(text).strip()

        import threading
        def progress(msg: str) -> None:
            print(msg, flush=True)

        stop_beat = threading.Event()
        def beat() -> None:
            while not stop_beat.wait(45.0):
                print(f"[jbi.lite] task={spec['task_id']} model={spec['model']} active...", flush=True)

        beat_thread = threading.Thread(target=beat, daemon=True)
        beat_thread.start()
        try:
            if str(spec.get("provider") or "").lower() == "claude":
                result = run_cli(spec, Path(arguments[0]).resolve(), correction_note + spec["brief"],
                                 tracking=tracking, timeout_sec=timeout_sec, max_turns=max_turns,
                                 progress=progress, require_receipt=is_jbi_stage, wrap_up=is_readonly_stage,
                                 inbox=inbox)
                history = ([{"role": "user", "content": build_user_content(spec["brief"], True)},
                            {"role": "assistant", "content": [{"type": "text", "text": result.final_text}]}]
                           if result.final_text else [])
            else:
                harness = LiteHarness(
                    workdir=Path(spec["workdir"]), model=spec["model"], task_id=spec["task_id"],
                    tracking=tracking, owns=tuple(spec["owns"]), session=history,
                    receipt=Path(spec["receipt"]) if spec.get("receipt") else None,
                    checkpoint=Path(spec["checkpoint"]), timeout_sec=timeout_sec,
                    before_turn=inbox, on_progress=progress,
                    max_turns=max_turns, effort=spec.get("effort", "high"),
                    repo_context=spec.get("repo_context", ""), frozen_contracts=spec.get("frozen_contracts", ""),
                    wrap_up_final_turn=is_readonly_stage, require_receipt_line=is_jbi_stage,
                )
                result = harness.run(correction_note + spec["brief"])
                history = harness.take_messages()
        finally:
            stop_beat.set()
        dispatch = int(spec["dispatch_id"])
        tracking.record_cost(dispatch, input_tokens=result.usage.input_tokens,
                             output_tokens=result.usage.output_tokens, cache_read=result.usage.cache_read,
                             cache_write=result.usage.cache_write)
        if history:
            tracking.record_session_history(history_key, strip_marks(history), status="idle")
        usage = {"dispatch_id": dispatch, "input_tokens": result.usage.input_tokens,
                 "output_tokens": result.usage.output_tokens, "cache_read": result.usage.cache_read,
                 "cache_write": result.usage.cache_write, "exit_code": result.exit_code,
                 "final_text": result.final_text, "turns": result.turns, "ended_at": now()}
        usage_path.write_text(json.dumps(usage, separators=(",", ":")))
        if result.exit_code != 0 and result.final_text:
            print(result.final_text, file=sys.stderr, flush=True)
        return result.exit_code
    except sqlite3.Error as error:
        msg = f"internal store error: {error}"
        usage_path.write_text(json.dumps({"dispatch_id": spec["dispatch_id"], "exit_code": 3,
                                         "final_text": msg, "ended_at": now()}))
        print(msg, file=sys.stderr, flush=True)
        return 3
    finally:
        tracking.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
