"""The `claude` CLI transport and the fenced MCP tool server. A fake `claude` script stands in. No network."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

from claude_mux_lite import __main__ as lite_main
from claude_mux_lite import credentials
from claude_mux_lite.harness import TOOL_NAMES, TOOLS
from claude_mux_lite.mcp_tools import McpServer, build_executor
from tests.test_lite_process import ProcessBase

RECEIPT_TEXT = "BRIEF t1 | uncommitted | PASS\nDID: wrote src/new.txt"
FLAGS = ["-p", "--model", "--output-format", "stream-json", "--verbose", "--tools", "--strict-mcp-config",
         "--mcp-config", "--allowedTools", "--setting-sources", "--disable-slash-commands",
         "--no-session-persistence", "--permission-mode", "dontAsk", "--append-system-prompt", "--effort"]


class CliBase(ProcessBase):
    def fake_cli(self, events: list[dict] | None = None, *, sleep_after: float = 0.0, turns_per_sec: int = 0) -> Path:
        """A fake `claude`: it records argv and env, reads stdin, then prints the scripted events."""
        record = self.tmp / "fake-record.json"
        script = self.tmp / "fake-claude"
        script.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, os, sys, time
            sys.stdin.read()
            json.dump({{"argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd()}}, open({str(record)!r}, "w"))
            for event in {events or []!r}:
                print(json.dumps(event), flush=True)
                time.sleep({turns_per_sec})
            time.sleep({sleep_after})
            """))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        self.record = record
        return script

    def cli_spec(self, **over) -> tuple[dict, Path]:
        dispatch_id = self.dispatch(renew=True) if getattr(self, '_dispatched', False) else self.dispatch()
        self._dispatched = True
        spec = self.spec(dispatch_id, provider="claude", model="claude-sonnet-5-5", **over)
        path = self.tmp / "spec.json"
        path.write_text(json.dumps(spec))
        return spec, path

    def run_main(self, spec_path: Path, binary: Path, extra_env: dict | None = None):
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.tmp), "PYTHONPATH": str(Path(lite_main.__file__).resolve().parent.parent),
               "JBI_CLAUDE_BIN": str(binary)}
        env.update(extra_env or {})
        return subprocess.run([sys.executable, "-m", "claude_mux_lite", str(spec_path)], env=env,
                              cwd=str(self.tmp), capture_output=True, text=True, timeout=120)


def assistant(ident: str, text: str = "working") -> dict:
    return {"type": "assistant", "message": {"id": ident, "content": [{"type": "text", "text": text}]}}


def result_event(text: str, *, is_error: bool = False, usage: dict | None = None) -> dict:
    return {"type": "result", "is_error": is_error, "result": text, "num_turns": 2,
            "usage": usage or {"input_tokens": 11, "output_tokens": 7, "cache_read_input_tokens": 100,
                               "cache_creation_input_tokens": 50}}


class CliArgvAndEnv(CliBase):
    def test_t1_argv_carries_every_flag_and_no_builtin_tool(self):
        fake = self.fake_cli([assistant("m1", RECEIPT_TEXT), result_event(RECEIPT_TEXT)])
        spec, path = self.cli_spec()
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rec = json.loads(self.record.read_text())
        argv = rec["argv"]
        for flag in FLAGS:
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--tools") + 1], "")
        self.assertEqual(argv[argv.index("--model") + 1], "claude-sonnet-5-5")
        self.assertEqual(argv[argv.index("--effort") + 1], "high")
        self.assertEqual(argv[argv.index("--setting-sources") + 1], "")
        allowed = argv[argv.index("--allowedTools") + 1].split(",")
        self.assertEqual(allowed, [f"mcp__jbi__{n}" for n in TOOL_NAMES])
        for builtin in ("Bash", "Read", "Write", "Edit", "Glob", "Grep", "WebFetch", "Task"):
            self.assertNotIn(builtin, allowed)
        system = argv[argv.index("--append-system-prompt") + 1]
        self.assertIn("REPO-CONTEXT", system)
        self.assertIn("FROZEN-CONTRACTS", system)
        self.assertIn("exactly six tools", system)
        mcp = json.loads(argv[argv.index("--mcp-config") + 1])
        self.assertEqual(list(mcp["mcpServers"]), ["jbi"])
        self.assertEqual(mcp["mcpServers"]["jbi"]["args"][:2], ["-m", "claude_mux_lite.mcp_tools"])
        self.assertEqual(rec["cwd"], str(self.repo))

    def test_t2_child_env_has_no_credential_variable(self):
        fake = self.fake_cli([assistant("m1", RECEIPT_TEXT), result_event(RECEIPT_TEXT)])
        spec, path = self.cli_spec()
        poison = {"ANTHROPIC_API_KEY": "k", "ANTHROPIC_AUTH_TOKEN": "t", "ANTHROPIC_BASE_URL": "http://x",
                  "ANTHROPIC_CUSTOM_HEADERS": "A: b", "CLAUDECODE": "1", "CLAUDE_MUX_API_KEY": "m",
                  "CLAUDE_MUX_BASE_URL": "http://y", "CLAUDE_MUX_HEADERS": "{}"}
        proc = self.run_main(path, fake, poison)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        env = json.loads(self.record.read_text())["env"]
        self.assertEqual([k for k in env if k.startswith(("ANTHROPIC_", "CLAUDE_MUX_")) or k == "CLAUDECODE"], [])
        self.assertEqual(env["HOME"], str(self.tmp))
        self.assertIn("PATH", env)


class McpServerTests(CliBase):
    def server(self) -> McpServer:
        dispatch_id = self.dispatch()
        spec = self.spec(dispatch_id)
        executor = build_executor(spec, self.tracking)
        self.addCleanup(lambda: executor._finish(__import__("claude_mux_lite.harness", fromlist=["x"]).HarnessResult()))
        return McpServer(executor, 60)

    def call(self, server: McpServer, name: str, arguments: dict) -> dict:
        reply = server.handle({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                               "params": {"name": name, "arguments": arguments}})
        return reply["result"]

    def test_t3_tools_list_is_exactly_the_six_harness_tools(self):
        server = self.server()
        init = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        self.assertIsNone(server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertEqual(server.handle({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"], {})
        tools = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], list(TOOL_NAMES))
        self.assertEqual({t["name"]: (t["description"], t["inputSchema"]) for t in tools},
                         {t["name"]: (t["description"], t["input_schema"]) for t in TOOLS})
        unknown = server.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "Bash"}})
        self.assertIn("error", unknown)

    def test_t4_write_outside_lease_refused_inside_lease_ok(self):
        server = self.server()
        bad = self.call(server, "write_file", {"path": "other/x.txt", "content": "x"})
        self.assertTrue(bad["isError"])
        self.assertIn("write refused", bad["content"][0]["text"])
        self.assertFalse((self.repo / "other").exists())
        good = self.call(server, "write_file", {"path": "src/new.txt", "content": "hello\n"})
        self.assertFalse(good["isError"], good)
        self.assertEqual((self.repo / "src" / "new.txt").read_text(), "hello\n")

    def test_t5_bash_write_to_unleased_file_is_reverted(self):
        server = self.server()
        out = self.call(server, "bash", {"command": "echo hi > stray.txt; echo ok"})
        self.assertFalse((self.repo / "stray.txt").exists(), out)
        self.assertTrue(out["isError"] or "stray.txt" in out["content"][0]["text"])

    def test_server_speaks_json_lines_and_publishes_on_eof(self):
        server = self.server()
        stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\nnot json\n")
        stdout = io.StringIO()
        server.serve(stdin, stdout)
        replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(len(replies[0]["result"]["tools"]), 6)
        self.assertEqual(replies[1]["error"]["code"], -32700)


class CliResults(CliBase):
    def test_t6_rate_limit_result_becomes_http_429_line(self):
        message = "API Error: 429 rate_limit_error: resets in 2h 5m"
        fake = self.fake_cli([assistant("m1", "x"), result_event(message, is_error=True)])
        spec, path = self.cli_spec()
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 1)
        text = json.loads(Path(spec["usage_path"]).read_text())["final_text"]
        self.assertTrue(text.startswith("ERROR: HTTP 429: "), text)
        from jbi.supervisor import _quota_reset_seconds
        self.assertEqual(_quota_reset_seconds(text), 2 * 3600 + 5 * 60)

    def test_t7_max_turns_kills_cli_and_timeout_returns_124(self):
        events = [assistant(f"m{i}") for i in range(1, 6)]
        fake = self.fake_cli(events, sleep_after=60, turns_per_sec=0)
        spec, path = self.cli_spec(max_turns=3)
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("max_turns 3 reached", json.loads(Path(spec["usage_path"]).read_text())["final_text"])
        slow = self.fake_cli([assistant("m1")], sleep_after=60)
        spec, path = self.cli_spec(timeout_sec=2)
        proc = self.run_main(path, slow)
        self.assertEqual(proc.returncode, 124, proc.stderr)

    def test_t8_receipt_header_rules_match_the_harness(self):
        spec, path = self.cli_spec()
        fake = self.fake_cli([assistant("m1", RECEIPT_TEXT), result_event(RECEIPT_TEXT)])
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((self.receipts / "r.receipt").read_text().startswith("BRIEF t1 | uncommitted | PASS"))
        usage = json.loads(Path(spec["usage_path"]).read_text())
        self.assertEqual((usage["input_tokens"], usage["output_tokens"], usage["cache_read"], usage["cache_write"]),
                         (11, 7, 100, 50))
        self.assertGreater(usage["turns"], 0)
        (self.receipts / "r.receipt").unlink()
        bad = "no header here\nBRIEF t1 | uncommitted | PASS"
        fake = self.fake_cli([assistant("m1", bad), result_event(bad)])
        spec, path = self.cli_spec()
        self.run_main(path, fake)
        self.assertFalse((self.receipts / "r.receipt").exists())


class BootstrapClaude(unittest.TestCase):
    def test_t9_bootstrap_for_claude_starts_no_broker_and_passes_no_token(self):
        calls = {}
        real_start, real_exec = credentials.start_broker, credentials.exec_child
        credentials.start_broker = lambda *a, **k: calls.setdefault("broker", True) or {}
        credentials.exec_child = lambda spec, environ, extra, keep=(): calls.update(
            extra=dict(extra), keep=keep, environ=dict(environ))
        old = dict(os.environ)
        try:
            os.environ.update({"CLAUDE_MUX_PROVIDER": "claude", "ANTHROPIC_API_KEY": "sk-secret"})
            lite_main.bootstrap("/nonexistent/spec.json")
        finally:
            credentials.start_broker, credentials.exec_child = real_start, real_exec
            os.environ.clear()
            os.environ.update(old)
        self.assertNotIn("broker", calls)
        self.assertEqual(calls["extra"], {})
        self.assertNotIn("ANTHROPIC_API_KEY", calls["keep"])
        with self.assertRaises(credentials.BrokerError):
            credentials.take_from_environment({"CLAUDE_MUX_PROVIDER": "claude", "ANTHROPIC_API_KEY": "sk-secret"})


if __name__ == "__main__":
    unittest.main()
