"""The `claude` CLI transport and the fenced MCP tool server. A fake `claude` script stands in. No network."""

from __future__ import annotations

import glob
import io
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

from claude_mux_lite import __main__ as lite_main
from claude_mux_lite import credentials
from claude_mux_lite.harness import TOOL_NAMES, TOOLS
from claude_mux_lite.mcp_tools import McpServer, build_executor
from tests.test_lite_process import ProcessBase, git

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
        self.assertEqual(env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")      # F3: no auto-memory in the agent context

    def test_t2_each_env_layer_works_alone(self):
        """F3: the fence allowlist and the drop filter each keep a credential out without the other."""
        poison = {"ANTHROPIC_API_KEY": "k", "ANTHROPIC_AUTH_TOKEN": "t", "CLAUDE_MUX_API_KEY": "m",
                  "CLAUDECODE": "1", "PATH": "/usr/bin:/bin", "HOME": "/h"}

        def leaked(env: dict) -> list[str]:
            return [k for k in env if k.startswith(("ANTHROPIC_", "CLAUDE_MUX_")) or k == "CLAUDECODE"]
        with mock.patch.dict(os.environ, poison, clear=True):
            with mock.patch.object(lite_main, "CLI_ENV_DROP_PREFIXES", ()), \
                    mock.patch.object(lite_main, "CLI_ENV_DROP", ()):
                alone = lite_main.cli_env()                    # the allowlist alone
            self.assertEqual(leaked(alone), [])
            self.assertEqual(alone["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")
            with mock.patch.object(lite_main, "fence_env", lambda: dict(os.environ)):
                alone = lite_main.cli_env()                    # the drop filter alone
            self.assertEqual(leaked(alone), [])
            self.assertEqual(alone["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")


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


# A rate_limit_event line captured live from claude 2.1.322 (claude-sonnet-5-5, stream-json), 2026-11-29.
RATE_LIMIT_EVENT_LIVE = (
    '{"type":"rate_limit_event","rate_limit_info":{"status":"allowed","resetsAt":1796220000,'
    '"rateLimitType":"seven_day","overageStatus":"rejected","overageDisabledReason":"org_level_disabled",'
    '"isUsingOverage":false,"unifiedWindows":{"seven_day":{"utilization":0.66,"resetsAt":1796220000,'
    '"status":"allowed"}}},"uuid":"d4642737-bce8-4e3b-a32c-9f93b87859cd",'
    '"session_id":"e0afcf6a-7a45-492b-b3a3-053ebc1f1c24"}')


def limit_event(seconds: int, status: str = "rejected") -> dict:
    """The live event with its reset moved to now + seconds and its status set. All other keys stay."""
    event = json.loads(RATE_LIMIT_EVENT_LIVE)
    info = event["rate_limit_info"]
    info["resetsAt"] = int(time.time()) + seconds
    info["unifiedWindows"]["seven_day"]["resetsAt"] = info["resetsAt"]
    info["status"] = status
    return event


class CliLimits(CliBase):
    def final_text(self, spec: dict) -> str:
        return json.loads(Path(spec["usage_path"]).read_text())["final_text"]

    def test_f5_api_error_status_429_cools_the_lane_with_the_stated_reset(self):
        from jbi.supervisor import _quota_reset_seconds
        result = {**result_event("Server is temporarily limiting requests", is_error=True), "api_error_status": 429}
        fake = self.fake_cli([assistant("m1", "x"), limit_event(7200), result])
        spec, path = self.cli_spec()
        self.assertEqual(self.run_main(path, fake).returncode, 1)
        text = self.final_text(spec)
        self.assertTrue(text.startswith("ERROR: HTTP 429: Server is temporarily limiting requests"), text)
        self.assertTrue(7000 < _quota_reset_seconds(text) <= 7200, text)

    def test_f5_hit_your_limit_text_without_a_status_uses_the_event_reset(self):
        from jbi.supervisor import _quota_reset_seconds
        message = "You've hit your weekly limit \u00b7 resets 3pm"
        fake = self.fake_cli([assistant("m1", "x"), limit_event(3600), result_event(message, is_error=True)])
        spec, path = self.cli_spec()
        self.run_main(path, fake)
        text = self.final_text(spec)
        self.assertTrue(text.startswith("ERROR: HTTP 429: You've hit your weekly limit"), text)
        self.assertTrue(3400 < _quota_reset_seconds(text) <= 3600, text)

    def test_f5_an_allowed_window_adds_no_reset_to_a_transient_429(self):
        fake = self.fake_cli([assistant("m1", "x"), json.loads(RATE_LIMIT_EVENT_LIVE),
                              {**result_event("temporarily limiting requests", is_error=True), "api_error_status": 429}])
        spec, path = self.cli_spec()
        self.run_main(path, fake)
        text = self.final_text(spec)
        self.assertTrue(text.startswith("ERROR: HTTP 429: "), text)
        self.assertNotIn("resets in", text)


class CliStageHelpers(CliBase):
    def scripted_cli(self, main: list[dict], followups: list[list[dict]], *, sleep_after: float = 0.0) -> Path:
        """A fake `claude`. A call with --mcp-config plays `main`. A call with none plays the next follow-up."""
        calls = self.tmp / "calls.jsonl"
        config = self.tmp / "fake-config.json"
        config.write_text(json.dumps({"main": main, "followups": followups, "sleep_after": sleep_after}))
        script = self.tmp / "fake-claude-scripted"
        script.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, os, sys, time
            prompt = sys.stdin.read()
            cfg = json.load(open({str(config)!r}))
            argv = sys.argv[1:]
            old = [json.loads(l) for l in open({str(calls)!r})] if os.path.exists({str(calls)!r}) else []
            tools = "--mcp-config" in argv
            with open({str(calls)!r}, "a") as fh:
                fh.write(json.dumps({{"argv": argv, "env": dict(os.environ), "prompt": prompt, "tools": tools}}) + "\\n")
            if tools:
                events = cfg["main"]
            else:
                events = cfg["followups"][sum(1 for c in old if not c["tools"])]
            for event in events:
                print(json.dumps(event), flush=True)
            if tools:
                time.sleep(cfg["sleep_after"])
            """))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        self.calls = calls
        return script

    def recorded(self) -> list[dict]:
        return [json.loads(line) for line in self.calls.read_text().splitlines()]

    def turn(self, ident: str) -> dict:
        return {"type": "assistant", "message": {"id": ident, "content": [
            {"type": "text", "text": f"checking {ident}"},
            {"type": "tool_use", "id": "u" + ident, "name": "mcp__jbi__list_dir", "input": {}}]}}


class CliFollowups(CliStageHelpers):
    def test_f4_a_reviewer_that_hits_16_turns_gets_a_receipt_on_the_wrap_up_call(self):
        wrapped = "BRIEF t1 | uncommitted | PASS\nREVIEW: the work is correct."
        used = {"input_tokens": 5, "output_tokens": 3, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        fake = self.scripted_cli([self.turn(f"m{i}") for i in range(1, 19)],
                                 [[assistant("f1", wrapped), result_event(wrapped, usage=used)]], sleep_after=60)
        spec, path = self.cli_spec(role="review", max_turns=40, brief="Review src/a.py.",
                                   receipt=str(self.receipts / "t1-review-1.txt"))
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        calls = self.recorded()
        self.assertEqual([c["tools"] for c in calls], [True, False])
        follow = calls[1]
        argv = follow["argv"]
        self.assertEqual(argv[argv.index("--tools") + 1], "")
        self.assertNotIn("--mcp-config", argv)
        self.assertNotIn("--allowedTools", argv)
        self.assertEqual(argv[argv.index("--model") + 1], "claude-sonnet-5-5")
        self.assertEqual([k for k in follow["env"] if k.startswith(("ANTHROPIC_", "CLAUDE_MUX_"))], [])
        self.assertEqual(follow["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")
        self.assertIn("Review src/a.py.", follow["prompt"])
        self.assertIn("checking m16", follow["prompt"])
        self.assertIn("do not call any more tools", follow["prompt"])
        self.assertTrue((self.receipts / "t1-review-1.txt").read_text().startswith("BRIEF t1 | uncommitted | PASS"))
        usage = json.loads(Path(spec["usage_path"]).read_text())
        self.assertEqual((usage["exit_code"], usage["output_tokens"]), (0, 3))     # the follow-up usage counts
        main_argv = calls[0]["argv"]
        self.assertIn("16 model turns", main_argv[main_argv.index("--append-system-prompt") + 1])

    def test_f4_one_nudge_fixes_a_preamble_before_the_header(self):
        fixed = "BRIEF t1 | uncommitted | PASS\nDID: wrote src/new.txt"
        bad = "Here is my receipt:\n" + fixed
        fake = self.scripted_cli([assistant("m1", bad), result_event(bad)],
                                 [[assistant("f1", fixed), result_event(fixed)]])
        spec, path = self.cli_spec(receipt=str(self.receipts / "t1-implement-1.txt"))
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        calls = self.recorded()
        self.assertEqual([c["tools"] for c in calls], [True, False])
        self.assertIn("did not start with a valid receipt header", calls[1]["prompt"])
        self.assertTrue((self.receipts / "t1-implement-1.txt").read_text().startswith("BRIEF t1 | uncommitted | PASS"))

    def test_f4_at_most_two_followups_then_no_receipt(self):
        bad = "no header"
        fake = self.scripted_cli([assistant("m1", bad), result_event(bad)],
                                 [[assistant("f1", bad), result_event(bad)], [assistant("f2", bad), result_event(bad)],
                                  [assistant("f3", bad), result_event(bad)]])
        spec, path = self.cli_spec(receipt=str(self.receipts / "t1-implement-1.txt"))
        self.run_main(path, fake)
        self.assertEqual(len(self.recorded()), 3)
        self.assertFalse((self.receipts / "t1-implement-1.txt").exists())

    def test_f8_pending_messages_reach_the_prompt_and_are_marked_delivered(self):
        fake = self.scripted_cli([assistant("m1", RECEIPT_TEXT), result_event(RECEIPT_TEXT)], [])
        spec, path = self.cli_spec()
        sent = self.tracking.send("s1", "Change the parse rule", sender="operator")
        self.tracking.message_receipt(sent[0]["id"], "sent", "stored by the runtime")
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Change the parse rule", self.recorded()[0]["prompt"])
        self.assertEqual(self.tracking.fleet()["messages"][0]["delivery_state"], "delivered")
        self.assertEqual(self.tracking.pending_messages("s1"), [])

    def test_f8_a_message_that_arrives_late_reaches_the_followup(self):
        bad = "no header"
        fixed = "BRIEF t1 | uncommitted | PASS"
        fake = self.scripted_cli([assistant("m1", bad), result_event(bad)],
                                 [[assistant("f1", fixed), result_event(fixed)]])
        spec, path = self.cli_spec(receipt=str(self.receipts / "t1-implement-1.txt"))
        sent = self.tracking.send("s1", "Late instruction", sender="operator")
        self.tracking.message_receipt(sent[0]["id"], "sent", "stored by the runtime")
        self.run_main(path, fake)
        calls = self.recorded()
        self.assertIn("Late instruction", calls[0]["prompt"])
        self.assertNotIn("Late instruction", calls[1]["prompt"])   # delivered once, never twice


MCP_CLI = """\
#!{python}
# A fake `claude` that starts the REAL mcp_tools server from --mcp-config and asks it to run one bash call.
import json, os, subprocess, sys, time
sys.stdin.read()
argv = sys.argv[1:]
cfg = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["jbi"]
env = dict(cfg["env"])
server = subprocess.Popen([cfg["command"]] + cfg["args"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
json.dump({{"cli": os.getpid(), "mcp": server.pid}}, open({pids!r}, "w"))
def send(obj):
    server.stdin.write(json.dumps(obj) + "\\n"); server.stdin.flush()
send({{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {{}}}})
server.stdout.readline()
send({{"jsonrpc": "2.0", "method": "notifications/initialized"}})
send({{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {{"name": "bash", "arguments": {{"command": {command!r}}}}}}})
time.sleep(120)
"""


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class OuterStop(CliBase):
    """F1: an outer stop of the lite process must stop the CLI, the MCP server and the bash call."""

    def start_lite(self, command: str) -> tuple[subprocess.Popen, dict]:
        pids = self.tmp / "pids.json"
        script = self.tmp / "fake-mcp-cli"
        script.write_text(MCP_CLI.format(python=sys.executable, pids=str(pids), command=command))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        spec, path = self.cli_spec(timeout_sec=600)
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.tmp), "JBI_CLAUDE_BIN": str(script),
               "PYTHONPATH": str(Path(lite_main.__file__).resolve().parent.parent)}
        lite = subprocess.Popen([sys.executable, "-m", "claude_mux_lite", str(path)], env=env, cwd=str(self.tmp),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(lambda: lite.poll() is None and os.killpg(lite.pid, signal.SIGKILL))
        deadline = time.monotonic() + 20
        while not pids.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        time.sleep(2)                                    # the bash call is now running
        return lite, json.loads(pids.read_text())

    def assert_all_stopped(self, lite: subprocess.Popen, ids: dict) -> None:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and (alive(ids["cli"]) or alive(ids["mcp"])):
            time.sleep(0.2)
        self.assertFalse(alive(ids["cli"]), "the CLI is still running")
        self.assertFalse(alive(ids["mcp"]), "the MCP server is still running")
        time.sleep(1)
        self.assertFalse((self.repo / "src" / "late.txt").exists())
        lite.poll()

    def test_f1_sigterm_of_the_lite_group_stops_the_agent(self):
        lite, ids = self.start_lite("sleep 30; echo late > src/late.txt")
        os.killpg(lite.pid, signal.SIGTERM)
        self.assert_all_stopped(lite, ids)
        self.assertNotEqual(lite.wait(timeout=60), 0)
        usage = json.loads((self.tmp / "state" / "usage.json").read_text())
        self.assertNotEqual(usage["exit_code"], 0)

    def test_f1_sigkill_of_the_lite_process_still_stops_the_agent(self):
        lite, ids = self.start_lite("sleep 30; echo late > src/late.txt")
        os.kill(lite.pid, signal.SIGKILL)
        self.assert_all_stopped(lite, ids)


class McpStop(CliBase):
    """F2: a stop during a bash call must still reconcile and must record a non-zero exit."""

    def test_f2_sigterm_during_bash_reverts_unleased_writes_and_exits_non_zero(self):
        (self.repo / ".gitignore").write_text("build/\n")
        git(self.repo, "add", ".gitignore")
        git(self.repo, "commit", "-q", "-m", "ignore build")
        self.base = git(self.repo, "rev-parse", "HEAD").strip()
        spec, _ = self.cli_spec()
        spec_path = self.tmp / "spec.json"
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.tmp),
               "PYTHONPATH": str(Path(lite_main.__file__).resolve().parent.parent)}
        server = subprocess.Popen([sys.executable, "-m", "claude_mux_lite.mcp_tools", str(spec_path)], env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: server.poll() is None and server.kill())
        command = "echo x > stray.txt; mkdir -p build; echo y > build/evil.txt; sleep 30"
        for message in ({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                         "params": {"name": "bash", "arguments": {"command": command}}}):
            server.stdin.write(json.dumps(message) + "\n")
            server.stdin.flush()
        time.sleep(3)
        started = time.monotonic()
        server.send_signal(signal.SIGTERM)
        server.wait(timeout=30)
        self.assertLess(time.monotonic() - started, 20)
        self.assertFalse((self.repo / "stray.txt").exists())
        self.assertFalse((self.repo / "build" / "evil.txt").exists())
        status = json.loads(Path(str(spec["usage_path"]) + ".mcp").read_text())
        self.assertNotEqual(status["exit_code"], 0)


class InitAndLaunch(CliBase):
    def test_f6_a_bad_headers_value_leaks_no_shell_temp_dir(self):
        from claude_mux_lite.harness import LiteHarness
        pattern = os.path.join(tempfile.gettempdir(), "jbi-lite-shell-*")
        before = set(glob.glob(pattern))
        with mock.patch.dict(os.environ, {"CLAUDE_MUX_HEADERS": "{not json"}):
            with self.assertRaises(ValueError):
                LiteHarness(workdir=self.repo, model="m", task_id="t1", tracking=self.tracking, owns=("src",))
        self.assertEqual(set(glob.glob(pattern)) - before, set())

    def test_f7_neutral_launch_copies_no_anthropic_key_for_provider_claude(self):
        from jbi.shim import neutral_launch
        spec = {"provider": "claude", "cmd": [sys.executable, "-m", "claude_mux_lite", "spec.json"], "env": {}}
        _, env = neutral_launch(spec, {"ANTHROPIC_API_KEY": "sk-host", "PATH": "/usr/bin", "HOME": "/h"})
        self.assertNotIn("CLAUDE_MUX_API_KEY", env)
        self.assertNotIn("sk-host", env.values())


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
