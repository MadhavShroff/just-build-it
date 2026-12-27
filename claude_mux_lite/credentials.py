"""A private credential broker. The neutral child never holds a real credential.

`python -m claude_mux_lite --bootstrap SPEC.json` reads the real credentials once from its
inherited environment. It binds a Unix socket in a private directory under the session
directory and forks the broker. It then execs the neutral child with a random bearer token
and the socket path. The child sends its model requests to the broker with that token.
The broker checks the token and the peer, adds the real credentials and forwards the
request to the real endpoint. No spec file, argument list, broker message, tracking row or
log line holds a real credential. The broker dies with its parent and deletes its socket.

Derived from the harness of the MIT-licensed research project.
The full notice is in licenses/RSWARM-MIT.txt.
"""
from __future__ import annotations

import ctypes
import hmac
import http.client
import http.server
import json
import os
import secrets
import shutil
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Mapping

BROKER_ENV = "CLAUDE_MUX_BROKER"
TOKEN_ENV = "CLAUDE_MUX_API_KEY"
PROVIDER_ENV_VAR = "CLAUDE_MUX_PROVIDER"
TIMEOUT_HEADER = "X-Broker-Timeout"
UPSTREAM_TIMEOUT_HEADER = "X-Broker-Upstream-Timeout"
TRANSPORT_HEADER = "X-Broker-Transport-Error"
MAX_SOCKET_PATH = 100
MAX_BODY = 64 * 1024 * 1024
# Real credential variables. The bootstrap removes every one of them from the child.
STRIPPED = ("CLAUDE_MUX_API_KEY", "CLAUDE_MUX_HEADERS", "CLAUDE_MUX_BASE_URL", PROVIDER_ENV_VAR,
            "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS",
            "CLAUDE_CONFIG_DIR", "OPENAI_API_KEY", "OPENAI_BASE_URL", "JBI_OPENAI_BASE_URL",
            "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS")
# Provider claude runs through the `claude` CLI, which does its own sign-in. It needs only the
# config directory path, which is not a credential.
CLAUDE_CLI_KEEP = ("CLAUDE_CONFIG_DIR",)
DEFAULT_BASE_URL = "http://127.0.0.1:8788"
# Provider muse-local (brief muse-wire, 2026-12-20). Muse Glimmer 1.5 serves the OpenAI
# wire on http://127.0.0.1:8940/v1 and has no /v1/messages route, while the lite harness
# posts Anthropic-shaped turns to `{base}/v1/messages` (docs/STANDALONE-DESIGN.md). The
# base for this provider is therefore the loopback Anthropic-to-OpenAI adapter on
# 127.0.0.1:8942, which pins the model muse-glimmer-1.5 upstream and drops every
# credential. The key below is a constant placeholder, never a credential, and it never
# reaches Muse. The reasoning rule is the adapter's lane rule: no thinking object keeps
# the model default (reasoning on at xhigh), and a thinking budget maps to
# low/medium/high/xhigh without ever cutting the ask.
MUSE_LOCAL_BASE = "http://127.0.0.1:8942"
MUSE_LOCAL_DUMMY_KEY = "sk-muse-local-placeholder"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
AGY_CLI_UPSTREAM = "agy://cli"
_AGY_TURN_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "input": {"type": "object"},
                },
                "required": ["name", "input"],
            },
        },
    },
    "required": ["text", "tool_calls"],
}, separators=(",", ":"))
# A payload with tool_choice none wants prose. With the turn schema, Gemini answers the order for a context
# checkpoint with more tool calls and one line of text (2026-12-27: S03-B2c, W04-FX3).
_AGY_TEXT_SCHEMA = json.dumps({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                              separators=(",", ":"))


def _text_only(payload: dict) -> bool:
    choice = payload.get("tool_choice")
    return isinstance(choice, dict) and choice.get("type") == "none"


class BrokerError(RuntimeError):
    """The broker cannot start. The child must not run without it."""


def _redact(text: str, secret_values: list[str]) -> str:
    for value in secret_values:
        if len(value) >= 4:
            text = text.replace(value, "[redacted]")
    return text


def _peer(connection: socket.socket) -> tuple[int, int]:
    """The (pid, uid) that the kernel reports for the other end of a Unix connection."""
    raw = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    pid, uid, _gid = struct.unpack("3i", raw)
    return pid, uid


def _parse_agy_response_text(raw_resp: str) -> dict[str, Any]:
    """Parse structured JSON or markdown-fenced JSON from an agy response string."""
    stripped = raw_resp.strip()
    if not stripped:
        return {"text": "", "tool_calls": []}
    candidates = [stripped]
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            candidates.insert(0, "\n".join(lines[1:-1]).strip())
    for cand in candidates:
        if cand.startswith("{") and cand.endswith("}"):
            try:
                parsed = json.loads(cand)
                if isinstance(parsed, dict) and ("text" in parsed or "tool_calls" in parsed):
                    return parsed
            except ValueError:
                pass
    return {"text": raw_resp, "tool_calls": []}


class _AgyBridge:
    """Serve Anthropic-shaped /v1/messages turns through the local `agy` CLI.

    The CLI runs in an empty private directory with slash commands disabled and
    structured JSON output enforced. It never touches the repository worktree;
    the neutral harness executes every tool call inside its lease fence.
    """

    def __init__(self, secret_values: list[str]):
        self._workdir = Path(tempfile.mkdtemp(prefix="jbi-agy-"))
        os.chmod(self._workdir, 0o700)
        self._conversation_id: str | None = None
        self._sent_count = 0
        self._secrets = list(secret_values)

    def close(self) -> None:
        shutil.rmtree(self._workdir, ignore_errors=True)

    # The bound for ONE tool result. The brief and the system text are never cut: the old bound
    # covered the whole joined message and removed the goal, the review step and the receipt rules
    # from 525 large reviews (2026-12-10 to 2026-12-24). PROMPT_MAX_CHARS bounds the whole prompt.
    BLOCK_MAX_CHARS = 24_000

    @staticmethod
    def _flatten_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return json.dumps(content, sort_keys=True)
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(str(block.get("text") or ""))
            elif btype == "tool_use":
                parts.append(f"[tool_use {block.get('name')} id={block.get('id')}]: "
                             f"{json.dumps(block.get('input') or {}, sort_keys=True)}")
            elif btype == "tool_result":
                prefix = "ERROR " if block.get("is_error") else ""
                parts.append(f"[tool_result {prefix}for {block.get('tool_use_id')}]: "
                             f"{_AgyBridge._cap(_AgyBridge._flatten_content(block.get('content')))}")
            else:
                parts.append(json.dumps(block, sort_keys=True))
        return "\n".join(p for p in parts if p)

    @classmethod
    def _cap(cls, text: str) -> str:
        """Truncate one tool result past its bound, with a visible marker."""
        if len(text) <= cls.BLOCK_MAX_CHARS:
            return text
        return text[:cls.BLOCK_MAX_CHARS] + "\n... [truncated by the jbi agy bridge]"

    @staticmethod
    def _render_full_prompt(payload: dict) -> str:
        system_text = _AgyBridge._flatten_content(payload.get("system") or "")
        tools = payload.get("tools") or []
        tool_lines = []
        for tool in tools:
            if isinstance(tool, dict):
                schema = tool.get("input_schema") or {}
                props = list((schema.get("properties") or {}).keys())
                req = list(schema.get("required") or [])
                tool_lines.append(f"- {tool.get('name')}({', '.join(props)}; required: {', '.join(req)}): "
                                  f"{tool.get('description', '')}")
        parts = [
            "JSON API BRIDGE MODE: Do NOT call any built-in agent tools or shell commands yourself. "
            "Respond ONLY with JSON matching the schema {\"text\": string, \"tool_calls\": [{\"name\": string, \"input\": object}]}. "
            "To execute one or more tools in the fenced workspace, put them in tool_calls and wait for their tool_result. "
            "When the task is complete and verified, return tool_calls=[] and put your final receipt response in text.",
        ]
        if system_text:
            parts.append("SYSTEM:\n" + system_text)
        if tool_lines:
            parts.append("AVAILABLE TOOLS:\n" + "\n".join(tool_lines))
        for msg in payload.get("messages") or []:
            if isinstance(msg, dict):
                role = str(msg.get("role") or "user").upper()
                parts.append(f"{role}:\n{_AgyBridge._flatten_content(msg.get('content'))}")
        return "\n\n".join(parts)

    @staticmethod
    def _render_text_prompt(payload: dict) -> str:
        """The history as a closed record, then the last message as the only task. With the bridge prompt and its
        tools, Neon went on with the work and wrote no summary (live test, 2026-12-27)."""
        *history, order = [m for m in payload.get("messages") or [] if isinstance(m, dict)] or [{}]
        record = "\n\n".join(f"[{str(m.get('role') or 'user')}]\n{_AgyBridge._flatten_content(m.get('content'))}"
                             for m in history)
        return ("You are a writer. An engineer stopped work and gave you the record of the session. You do not continue "
                "the work, you run nothing and you request nothing.\n\n"
                f"<record>\n{record}\n</record>\n\n"
                f"YOUR ONLY TASK:\n{_AgyBridge._flatten_content(order.get('content') or '')}\n\n"
                "Write the complete answer now, from the record only. Name the exact paths, line numbers, results and "
                "open findings, because the next engineer cannot see the record. "
                "Return JSON that matches {\"text\": string}, with the complete answer in text.")

    @staticmethod
    def _lost_sections(messages: list, prompt: str) -> list[str]:
        """Brief sections that the payload holds and the rendered prompt lost."""
        from .harness import message_text, missing_sections
        raw = "\n".join(message_text(m) for m in messages if isinstance(m, dict))
        had = set(missing_sections(raw))
        return [name for name in missing_sections(prompt) if name not in had]

    @staticmethod
    def _render_delta_prompt(messages: list[dict], start_index: int) -> str:
        parts = [
            "Continue in JSON API bridge mode. Do NOT invoke built-in tools; return ONLY JSON "
            "matching {\"text\": string, \"tool_calls\": [{\"name\": string, \"input\": object}]}."
        ]
        for msg in messages[start_index:]:
            if isinstance(msg, dict):
                role = str(msg.get("role") or "user").upper()
                parts.append(f"{role}:\n{_AgyBridge._flatten_content(msg.get('content'))}")
        return "\n\n".join(parts)

    # agy cuts one user message after about 192,000 bytes and drops the end, which holds the newest results and
    # the order. 197 of 271 conversations of two days held such a cut (measured 2026-12-27). It runs one turn
    # for each input line, so a long prompt goes in parts.
    MESSAGE_MAX_BYTES = 180_000

    @classmethod
    def _parts(cls, prompt: str) -> list[str]:
        raw, chunks = prompt.encode("utf-8"), []
        while raw:
            end = min(cls.MESSAGE_MAX_BYTES, len(raw))
            if end < len(raw):
                end = raw.rfind(b"\n", end // 2, end) + 1 or end
                while raw[end] & 0xC0 == 0x80:       # never cut inside one UTF-8 character
                    end -= 1
            chunks.append(raw[:end].decode("utf-8"))
            raw = raw[end:]
        if len(chunks) < 2:
            return chunks or [prompt]
        n = len(chunks)
        return [f"[PART {i} OF {n} of one message. Do nothing yet. Reply only {{\"text\":\"ok\",\"tool_calls\":[]}} "
                f"and wait for part {n}.]\n{c}" if i < n else
                f"[PART {n} OF {n}. The message is complete. Now answer the whole message.]\n{c}"
                for i, c in enumerate(chunks, 1)]

    def _invoke(self, model: str, prompt: str, timeout: float, *, conversation_id: str | None,
                schema: str = _AGY_TURN_SCHEMA) -> subprocess.CompletedProcess:
        binary = shutil.which("agy")
        if not binary:
            fallback = Path.home() / ".local" / "bin" / "agy"
            if fallback.is_file() and os.access(fallback, os.X_OK):
                binary = str(fallback)
            else:
                raise FileNotFoundError("agy CLI is not installed on PATH")
        argv = [binary, "--model", model, "--input-format", "stream-json", "--output-format", "stream-json",
                "--disable-slash-commands", "--json-schema", schema]
        if conversation_id:
            argv += ["--conversation", conversation_id]
        argv += ["-p", ""]
        stdin_lines = "".join(json.dumps({"event": "user", "message": {"role": "user", "content": part}},
                                         separators=(",", ":")) + "\n" for part in self._parts(prompt))
        return subprocess.run(argv, cwd=str(self._workdir), input=stdin_lines,
                              capture_output=True, text=True, timeout=timeout)

    # Prompts travel over stdin via `--input-format stream-json`, avoiding the
    # Linux MAX_ARG_STRLEN (128 KiB) argv cap while still bounding runaway payloads.
    PROMPT_MAX_CHARS = 2_000_000

    def handle(self, body: bytes, timeout: float) -> tuple[int, bytes, dict[str, str]]:
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return 400, f"invalid request JSON: {exc}".encode("utf-8"), {}
        model = str(payload.get("model") or "gemini-4-neon-high")
        messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
        text_only = _text_only(payload)
        use_conv = bool(not text_only and self._conversation_id and self._sent_count > 0
                        and len(messages) > self._sent_count)
        prompt = (self._render_text_prompt(payload) if text_only
                  else self._render_delta_prompt(messages, self._sent_count) if use_conv
                  else self._render_full_prompt(payload))
        lost = [] if use_conv else self._lost_sections(messages, prompt)
        if lost:
            from .harness import section_refusal
            return 400, section_refusal(lost).encode("utf-8"), {}
        if len(prompt) > self.PROMPT_MAX_CHARS:
            return 400, (f"prompt too large for the agy bridge: {len(prompt)} chars "
                         f"(max {self.PROMPT_MAX_CHARS})").encode("utf-8"), {}
        try:
            # A normal turn passes no schema argument, so a stand-in for `_invoke` in a test keeps its shape.
            shape = {"schema": _AGY_TEXT_SCHEMA} if text_only else {}
            proc = self._invoke(model, prompt, timeout, conversation_id=self._conversation_id if use_conv else None,
                                **shape)
            if proc.returncode != 0 and use_conv:
                self._conversation_id = None
                full = self._render_full_prompt(payload)
                if len(full) > self.PROMPT_MAX_CHARS:
                    return 400, (f"prompt too large for the agy bridge: {len(full)} chars "
                                 f"(max {self.PROMPT_MAX_CHARS})").encode("utf-8"), {}
                proc = self._invoke(model, full, timeout, conversation_id=None)
        except subprocess.TimeoutExpired:
            return 504, b"", {TIMEOUT_HEADER: "1"}
        except FileNotFoundError as exc:
            return 502, b"", {TRANSPORT_HEADER: _redact(str(exc), self._secrets)[:300]}
        except OSError as exc:
            return 502, b"", {TRANSPORT_HEADER: _redact(f"agy launch failed: {exc}", self._secrets)[:300]}
        if proc.returncode != 0:
            raw_err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            clean = _redact(raw_err, self._secrets)[:500]
            lower = clean.lower()
            if any(tok in lower for tok in ("429", "rate limit", "rate_limit", "quota", "resource_exhausted", "capacity")):
                return 429, clean.encode("utf-8"), {}
            return 502, b"", {TRANSPORT_HEADER: f"agy exited {proc.returncode}: {clean}"[:300]}
        doc: dict[str, Any] | None = None
        raw_out = (proc.stdout or "").strip()
        if raw_out:
            try:
                parsed_whole = json.loads(raw_out)
                if isinstance(parsed_whole, dict):
                    doc = parsed_whole.get("result") if parsed_whole.get("event") == "result" and isinstance(parsed_whole.get("result"), dict) else parsed_whole
            except ValueError:
                for ln in reversed(raw_out.splitlines()):
                    ln = ln.strip()
                    if not ln.startswith("{"):
                        continue
                    try:
                        ev = json.loads(ln)
                    except ValueError:
                        continue
                    if isinstance(ev, dict):
                        if ev.get("event") == "result" and isinstance(ev.get("result"), dict):
                            doc = ev["result"]
                            break
                        if "structured_output" in ev or "response" in ev:
                            doc = ev
                            break
        if not isinstance(doc, dict):
            clean = _redact((proc.stderr or proc.stdout).strip(), self._secrets)[:300]
            return 502, b"", {TRANSPORT_HEADER: f"agy returned non-JSON output: {clean}"[:300]}
        if doc.get("status") == "ERROR":
            clean = _redact(str(doc.get("error") or proc.stderr or "agy stream-json error").strip(), self._secrets)[:500]
            lower = clean.lower()
            if any(tok in lower for tok in ("429", "rate limit", "rate_limit", "quota", "resource_exhausted", "capacity")):
                return 429, clean.encode("utf-8"), {}
            return 502, b"", {TRANSPORT_HEADER: f"agy error: {clean}"[:300]}
        if not text_only and isinstance(doc, dict) and isinstance(doc.get("conversation_id"), str) and doc["conversation_id"]:
            self._conversation_id = doc["conversation_id"]
            self._sent_count = len(messages)
        structured = doc.get("structured_output") if isinstance(doc, dict) else None
        if not isinstance(structured, dict):
            raw_resp = doc.get("response") if isinstance(doc, dict) else ""
            structured = _parse_agy_response_text(raw_resp) if isinstance(raw_resp, str) else {"text": "", "tool_calls": []}
        elif not structured.get("tool_calls") and isinstance(structured.get("text"), str):
            nested = _parse_agy_response_text(structured["text"])
            if nested.get("tool_calls") or (nested.get("text") != structured["text"] and nested.get("text")):
                structured = nested
        text = str(structured.get("text") or "")
        raw_calls = structured.get("tool_calls") if isinstance(structured.get("tool_calls"), list) else []
        if text_only:
            raw_calls = []
        content: list[dict[str, Any]] = []
        if text.strip():
            content.append({"type": "text", "text": text})
        has_tools = False
        for call in raw_calls:
            if not isinstance(call, dict):
                continue
            name = call.get("name")
            inp = call.get("input")
            if isinstance(name, str) and name.strip() and isinstance(inp, dict):
                has_tools = True
                content.append({
                    "type": "tool_use",
                    "id": f"toolu_{uuid.uuid4().hex[:12]}",
                    "name": name.strip(),
                    "input": inp,
                })
        if not content:
            return 502, b"", {TRANSPORT_HEADER: "agy returned empty turn output"}
        raw_usage = doc.get("usage") if isinstance(doc, dict) and isinstance(doc.get("usage"), dict) else {}
        usage: dict[str, int] = {}
        for dst, src in (("input_tokens", "input_tokens"),
                         ("output_tokens", "output_tokens"),
                         ("cache_read_input_tokens", "cache_read_tokens")):
            val = raw_usage.get(src)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                usage[dst] = val
        answer: dict[str, Any] = {
            "id": f"msg_{uuid.uuid4().hex[:12]}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": "tool_use" if has_tools else "end_turn",
        }
        if usage:
            answer["usage"] = usage
        return 200, json.dumps(answer, separators=(",", ":")).encode("utf-8"), {}


class _Server(socketserver.UnixStreamServer):
    """One request at a time. One client process only."""

    allow_reuse_address = False
    request_queue_size = 4

    def __init__(self, sock: socket.socket, handler, *, token: str, upstream: str, key: str,
                 headers: dict[str, str]):
        # The socket is bound and listening already, so no client can connect before the fork.
        socketserver.BaseServer.__init__(self, sock.getsockname(), handler)
        self.socket = sock
        self.token, self.upstream, self.key, self.extra = token, upstream.rstrip("/"), key, headers
        self.client_pid: int | None = None
        self.secret_values = [key, *headers.values()]
        self.agy_bridge = _AgyBridge(self.secret_values) if self.upstream == AGY_CLI_UPSTREAM else None

    def close_bridge(self) -> None:
        if self.agy_bridge is not None:
            self.agy_bridge.close()

    def server_bind(self) -> None:          # bound by the caller
        pass

    def server_activate(self) -> None:      # listening by the caller
        pass

    def get_request(self):
        connection, address = self.socket.accept()
        return connection, address


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server: _Server

    def log_message(self, *_: object) -> None:      # never log
        pass

    def _refuse(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:
        pid, uid = _peer(self.request)
        sent = self.headers.get("Authorization", "")
        if uid != os.getuid():
            return self._refuse(403)
        if not hmac.compare_digest(sent.encode(), f"Bearer {self.server.token}".encode()):
            return self._refuse(401)
        if self.server.client_pid is None:
            self.server.client_pid = pid
        elif pid != self.server.client_pid:
            return self._refuse(403)
        if self.path != "/v1/messages":
            return self._refuse(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self._refuse(400)
        if not 0 <= length <= MAX_BODY:
            return self._refuse(413)
        body = self.rfile.read(length)
        headers = {"Content-Type": "application/json",
                   "anthropic-version": self.headers.get("anthropic-version", "2023-06-01")}
        headers.update(self.server.extra)
        if self.server.key:
            headers["Authorization"] = f"Bearer {self.server.key}"
        try:
            timeout = min(float(self.headers.get(UPSTREAM_TIMEOUT_HEADER, "1200")), 3600.0)
        except ValueError:
            timeout = 1200.0
        status, payload, extra = 200, b"", {}
        if self.server.agy_bridge is not None:
            status, payload, extra = self.server.agy_bridge.handle(body, timeout)
        else:
            request = urllib.request.Request(f"{self.server.upstream}/v1/messages", data=body, headers=headers,
                                             method="POST")
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    status, payload = response.status, response.read()
            except urllib.error.HTTPError as error:
                status = error.code
                payload = _redact(error.read().decode("utf-8", "replace")[:500], self.server.secret_values).encode()
                retry = error.headers.get("Retry-After") if error.headers else None
                if retry:
                    extra["Retry-After"] = retry
            except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as error:
                if isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError):
                    status, extra = 504, {TIMEOUT_HEADER: "1"}
                else:
                    status = 502
                    extra = {TRANSPORT_HEADER: _redact(f"transport failure: {error}", self.server.secret_values)[:300]}
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        for name, value in extra.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)


def _parse_custom_headers(raw: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        name, value = name.strip(), value.strip()
        if name and value:
            headers[name] = value
    return headers


GLM_ENV_FILE_VAR = "JBI_GLM_ENV_FILE"
GLM_TOKEN_HEADER = "X-Glm-Proxy-Token"


def _glm_env_file(environ: Mapping[str, str]) -> Path:
    named = environ.get(GLM_ENV_FILE_VAR)
    if named:
        return Path(named)
    return Path(environ.get("HOME") or str(Path.home())) / ".secrets" / "glm-proxy.env"


def glm_gateway(environ: Mapping[str, str]) -> tuple[str, str]:
    """The fleet gateway base URL and its client token, read from the gateway's env file.

    The file is the one `claude-mux` sources (GLM_PROXY_BIND, GLM_PROXY_PORT,
    GLM_PROXY_TOKEN). It must be a regular file owned by this user and closed to
    group and other, so a planted file cannot redirect an agent's traffic. The
    token never leaves the broker: the child holds only the broker's random token.
    """
    path = _glm_env_file(environ)
    try:
        st = path.stat()
        if not path.is_file() or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise BrokerError(f"{path} must be a regular file owned by this user with mode 600")
        text = path.read_text(encoding="utf-8")
    except OSError:
        raise BrokerError(f"the GLM gateway env file {path} is not readable") from None
    values: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if name.startswith("export "):
            name = name[len("export "):].strip()
        values[name] = value.strip().strip("'\"")
    bind, port, token = values.get("GLM_PROXY_BIND"), values.get("GLM_PROXY_PORT"), values.get("GLM_PROXY_TOKEN")
    if not (bind and port and token):
        raise BrokerError(f"{path} must set GLM_PROXY_BIND, GLM_PROXY_PORT and GLM_PROXY_TOKEN")
    if not port.isdigit():
        raise BrokerError(f"GLM_PROXY_PORT in {path} is not a port number")
    return f"http://{bind}:{port}", token


def take_from_environment(environ: Mapping[str, str]) -> tuple[str, dict[str, str], str]:
    """The real key, the extra headers and the real base URL. Read once from the environment."""
    key = environ.get("CLAUDE_MUX_API_KEY", "")
    raw = environ.get("CLAUDE_MUX_HEADERS")
    headers: dict[str, str] = {}
    if raw:
        try:
            headers = json.loads(raw)
        except ValueError:
            raise BrokerError("CLAUDE_MUX_HEADERS is not valid JSON") from None
        if not isinstance(headers, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                                    for k, v in headers.items()):
            raise BrokerError("CLAUDE_MUX_HEADERS must be a JSON object of strings")
    provider = (environ.get(PROVIDER_ENV_VAR) or "").strip().lower()
    explicit_base = environ.get("CLAUDE_MUX_BASE_URL")
    if explicit_base and provider == "glm":
        # glm reads its address and token from the gateway env file only, so an
        # inherited base URL can never carry a stray key to another endpoint.
        raise BrokerError("CLAUDE_MUX_BASE_URL is set for provider glm; unset it")
    if explicit_base:
        return key, headers, explicit_base
    if provider == "agy":
        return key, headers, AGY_CLI_UPSTREAM
    if provider == "claude":
        # The `claude` CLI does its own sign-in. The broker never reads a Claude token.
        raise BrokerError("provider claude runs through the claude CLI and has no broker")
    if provider == "glm":
        # No Authorization travels: the gateway reads its own token header, and a stray
        # Claude key in Authorization would let it serve the turn on a Claude account.
        base, token = glm_gateway(environ)
        return "", {**headers, GLM_TOKEN_HEADER: token}, base
    if provider == "openai-compatible":
        upstream = environ.get("JBI_OPENAI_BASE_URL") or environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
        if not key:
            key = environ.get("OPENAI_API_KEY") or ""
        return key, headers, upstream
    if provider == "muse-local":
        # The same env override path as openai-compatible; the default is the loopback
        # adapter that fronts Muse. No real credential is read from the environment.
        upstream = environ.get("JBI_OPENAI_BASE_URL") or environ.get("OPENAI_BASE_URL") or MUSE_LOCAL_BASE
        return MUSE_LOCAL_DUMMY_KEY, headers, upstream
    if provider == "codex":
        raise BrokerError("provider codex has no neutral dispatch bridge; the codex CLI "
                          "is a completion lane, not an agent transport")
    return key, headers, DEFAULT_BASE_URL


def _pdeathsig() -> None:
    try:
        ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGTERM), 0, 0, 0)   # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass


def start_broker(session_dir: Path, environ: Mapping[str, str]) -> dict[str, str]:
    """Bind the broker socket, fork the broker and return the environment for the neutral child.

    The returned variables are only the random token and the socket path."""
    key, headers, upstream = take_from_environment(environ)
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    socket_parent = None
    for candidate in (session_dir.parent, session_dir.parent.parent, Path(tempfile.gettempdir())):
        while True:
            try:
                stat = candidate.stat()
            except OSError:
                break
            if stat.st_uid != os.getuid() or stat.st_mode & 0o002:
                break
            try:
                if len(str(candidate / ".jbi-b-12345678/s.sock")) <= MAX_SOCKET_PATH:
                    socket_parent = candidate
                    break
            except OSError:
                break
            if candidate == Path(candidate.anchor):
                break
            candidate = candidate.parent
        if socket_parent is not None:
            break
    if socket_parent is None:
        raise BrokerError("no bounded private broker socket path is available")
    folder = Path(tempfile.mkdtemp(prefix=".jbi-b-", dir=socket_parent))
    os.chmod(folder, 0o700)
    path = folder / "s.sock"
    if len(str(path)) > MAX_SOCKET_PATH:
        os.rmdir(folder)
        raise BrokerError("the session directory path is too long for a Unix socket")
    token = secrets.token_urlsafe(48)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o177)
    try:
        sock.bind(str(path))
    finally:
        os.umask(old)
    os.chmod(path, 0o600)
    sock.listen(4)
    parent = os.getpid()
    pid = os.fork()
    if pid:
        sock.close()
        return {TOKEN_ENV: token, BROKER_ENV: str(path)}
    # ---- the broker process ----
    code = 0
    try:
        for name in STRIPPED:
            os.environ.pop(name, None)
        _pdeathsig()
        null = os.open(os.devnull, os.O_RDWR)
        for descriptor in (0, 1, 2):            # the broker must not hold the pipes of the child
            os.dup2(null, descriptor)
        if os.getppid() != parent:
            raise SystemExit(0)

        stopping: list[int] = []

        def stop(signum: int, _frame: object) -> None:
            stopping.append(signum)            # never raise: an exception could escape past os._exit

        signal.signal(signal.SIGTERM, stop)
        server = _Server(sock, _Handler, token=token, upstream=upstream, key=key, headers=headers)
        server.timeout = 0.5
        try:
            while os.getppid() == parent and not stopping:
                server.handle_request()
        finally:
            server.close_bridge()
    except SystemExit:
        pass
    except BaseException:
        code = 1
    finally:
        # A second SIGTERM during the cleanup would raise SystemExit past os._exit, and the forked child
        # would return into the caller's stack (a second pytest session, verify3 LOW-4). Ignore it here.
        try:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        except BaseException:
            pass
        try:
            os.unlink(path)
            os.rmdir(folder)
        except BaseException:
            pass
        os._exit(code)
    os._exit(1)                                 # not reached: the child never returns into the caller


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("broker", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def post(path: str, token: str, payload: dict, headers: dict[str, str], timeout: float) -> tuple[int, dict, bytes]:
    """Send one request through the broker. Returns (status, response headers, body)."""
    connection = _UnixConnection(path, timeout)
    try:
        send = {**headers, "Authorization": f"Bearer {token}", UPSTREAM_TIMEOUT_HEADER: str(timeout)}
        connection.request("POST", "/v1/messages", body=json.dumps(payload).encode("utf-8"), headers=send)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def exec_child(spec: str, environ: Mapping[str, str], extra: Mapping[str, str],
               keep: tuple[str, ...] = ()) -> None:
    """Replace this process with the neutral child. Only `extra` carries credential material."""
    env = {k: v for k, v in environ.items() if k not in STRIPPED or k in keep}
    env.update(extra)
    env["PYTHONSAFEPATH"] = "1"          # cwd is the worktree; keep it off sys.path
    os.execve(sys.executable, [sys.executable, "-m", "claude_mux_lite", spec], env)
