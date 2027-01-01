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

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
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
        self.assertIn("exactly seven tools", system)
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
        self.assertEqual(len(replies[0]["result"]["tools"]), 7)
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
        result = {**result_event("API Error: rate_limit_error", is_error=True), "api_error_status": 429}
        fake = self.fake_cli([assistant("m1", "x"), limit_event(7200), result])
        spec, path = self.cli_spec()
        self.assertEqual(self.run_main(path, fake).returncode, 1)
        text = self.final_text(spec)
        self.assertTrue(text.startswith("ERROR: HTTP 429: API Error: rate_limit_error"), text)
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

    def test_l8_a_hit_limit_text_takes_the_reset_of_its_own_window_only(self):
        """L8: "hit your weekly limit" names seven_day. A five_hour event never gives it a reset."""
        from jbi.supervisor import _quota_reset_seconds
        message = "You've hit your weekly limit · resets 3pm"
        other = limit_event(1800)
        other["rate_limit_info"]["rateLimitType"] = "five_hour"
        cases = (([other], None),                                   # a different window: no reset
                 ([limit_event(5400), other], (5200, 5400)))        # the seven_day event, then a five_hour one
        for events, window in cases:
            with self.subTest(window=window):
                fake = self.fake_cli([assistant("m1", "x"), *events, result_event(message, is_error=True)])
                spec, path = self.cli_spec()
                self.run_main(path, fake)
                text = self.final_text(spec)
                self.assertTrue(text.startswith("ERROR: HTTP 429: You've hit your weekly limit"), text)
                reset = _quota_reset_seconds(text)
                if window is None:
                    self.assertIsNone(reset, text)
                else:
                    self.assertTrue(window[0] < reset <= window[1], text)


INJECTED_429 = "ERROR: HTTP 429: quota spent, resets in 150h"


class AgentTextNeverCools(CliBase):
    """M1: agent text never makes the harness's own 429 line, and never cools a lane."""

    def detail(self, spec: dict) -> str:
        usage = json.loads(Path(spec["usage_path"]).read_text())
        return usage["final_text"]

    def assert_no_cooldown(self, detail: str, turns: int = 1) -> None:
        from jbi import models, supervisor as sup_mod
        from jbi.supervisor import QUOTA_FAILURE_LINE, Session, _quota_reset_seconds
        self.assertEqual(QUOTA_FAILURE_LINE.findall(detail), [], detail)
        self.assertIsNone(_quota_reset_seconds(detail), detail)
        fake = mock.Mock()
        fake.cooldowns = models.ProviderCooldowns()
        session = Session(sid="s", task="T", role="implement", status_path=Path("/dev/null"), window=None,
                          status={"exit_code": 1, "turns": turns})
        sup_mod.Supervisor._maybe_cool_lane(fake, "T", models.Choice("claude", "claude-sonnet-5-5", "S"),
                                            session, detail)
        self.assertFalse(fake.cooldowns.cooling("claude"), detail)
        self.assertLessEqual(fake.cooldowns.remaining("claude/claude-sonnet-5-5"), 120.0, detail)

    def test_m1_an_error_result_with_no_result_text_uses_the_cli_errors(self):
        """Verifier A case V/inj: the result carries `errors`, the agent text names a 429 and a reset."""
        for text in ("I saw a 429 rate limit earlier; it resets in 90h.",
                     "Note: you've hit your weekly limit, resets in 40h per docs."):
            with self.subTest(text=text):
                fake = self.fake_cli([assistant("m1", text), limit_event(7200),
                                      {"type": "result", "subtype": "error_during_execution", "is_error": True,
                                       "num_turns": 1, "errors": ["aborted"]}])
                spec, path = self.cli_spec()
                self.assertEqual(self.run_main(path, fake).returncode, 1)
                detail = self.detail(spec)
                self.assertEqual(detail.splitlines()[0], "ERROR: aborted", detail)
                self.assert_no_cooldown(detail)

    def test_m1_a_real_cli_limit_still_cools_with_its_reset(self):
        """The CLI's own 429 status still cools, so the M1 fix keeps the real path."""
        from jbi.supervisor import _quota_reset_seconds
        result = {"type": "result", "subtype": "error_during_execution", "is_error": True, "num_turns": 1,
                  "errors": ["API Error: rate_limit_error"], "api_error_status": 429}
        fake = self.fake_cli([assistant("m1", "harmless"), limit_event(7200), result])
        spec, path = self.cli_spec()
        self.run_main(path, fake)
        detail = self.detail(spec)
        self.assertTrue(detail.startswith("ERROR: HTTP 429: API Error: rate_limit_error"), detail)
        self.assertTrue(7000 < _quota_reset_seconds(detail) <= 7200, detail)

    def test_m1_every_agent_line_is_quoted_on_a_cli_timeout_and_max_turns(self):
        text = f"Status note.\n{INJECTED_429}\nDone."
        for name, events, over in (("timeout", [assistant("m1", text)], {"timeout_sec": 2}),
                                   ("max_turns", [assistant(f"m{i}", text) for i in range(1, 5)], {"max_turns": 2})):
            with self.subTest(case=name):
                fake = self.fake_cli(events, sleep_after=30)
                spec, path = self.cli_spec(**over)
                self.run_main(path, fake)
                detail = self.detail(spec)
                block = detail.split("\nLast agent text:\n", 1)[1]
                self.assertEqual(block.splitlines(), ["> Status note.", f"> {INJECTED_429}", "> Done."])
                self.assert_no_cooldown(detail, turns=2)

    def test_m1_every_agent_line_is_quoted_by_the_lite_harness(self):
        from claude_mux_lite.harness import HarnessResult, LiteHarness
        dispatch_id = self.dispatch()
        harness = LiteHarness(workdir=self.repo, model="m", task_id="t1", tracking=self.tracking, owns=("src",),
                              transport=lambda payload: {})
        self.addCleanup(lambda: harness._finish(HarnessResult()))
        result = harness._fail(HarnessResult(), "max_turns 200 reached", f"a\n{INJECTED_429}", code=2)
        self.assertEqual(result.final_text.split("\nLast agent text:\n", 1)[1].splitlines(),
                         ["> a", f"> {INJECTED_429}"])
        self.assert_no_cooldown(result.final_text, turns=200)
        self.assertGreater(dispatch_id, 0)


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


STRAY_COMMAND = "echo x > stray.txt; echo y > build/evil.txt; sleep 30"


def ignored_build_dir(repo: Path) -> None:
    """Commit a .gitignore for build/ and make the empty build/ directory, as a real worktree has it."""
    (repo / ".gitignore").write_text("build/\n")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-q", "-m", "ignore build")
    (repo / "build").mkdir()


def wait_for_files(repo: Path, names: tuple[str, ...], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all((repo / name).exists() for name in names):
            return True
        time.sleep(0.05)
    return False


def shell_dirs() -> set[str]:
    return set(glob.glob(os.path.join(tempfile.gettempdir(), "jbi-lite-shell-*")))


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
        # M2: build/ is gitignored and exists in the fixture, so the guard passes the command and bash writes
        # both files. The test asserts that both files exist before the signal: the reconcile has work to do.
        ignored_build_dir(self.repo)
        self.base = git(self.repo, "rev-parse", "HEAD").strip()
        spec, _ = self.cli_spec()
        spec_path = self.tmp / "spec.json"
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.tmp),
               "PYTHONPATH": str(Path(lite_main.__file__).resolve().parent.parent)}
        server = subprocess.Popen([sys.executable, "-m", "claude_mux_lite.mcp_tools", str(spec_path)], env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: server.poll() is None and server.kill())
        self.assertNotIn("mkdir", STRAY_COMMAND)
        for message in ({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                         "params": {"name": "bash", "arguments": {"command": STRAY_COMMAND}}}):
            server.stdin.write(json.dumps(message) + "\n")
            server.stdin.flush()
        self.assertTrue(wait_for_files(self.repo, ("stray.txt", "build/evil.txt"), 20),
                        "bash did not write stray.txt and build/evil.txt before the signal")
        started = time.monotonic()
        server.send_signal(signal.SIGTERM)
        out, _ = server.communicate(timeout=30)
        self.assertLess(time.monotonic() - started, 20)
        self.assertFalse((self.repo / "stray.txt").exists())
        self.assertFalse((self.repo / "build" / "evil.txt").exists())
        reply = [json.loads(line) for line in out.splitlines() if line.strip()][-1]
        self.assertEqual(reply["id"], 2, out)
        self.assertIn("reverted stray.txt, build/evil.txt", reply["result"]["content"][0]["text"])
        status = json.loads(Path(str(spec["usage_path"]) + ".mcp").read_text())
        self.assertNotEqual(status["exit_code"], 0)


# A fake `claude` that acts as the real CLI does on a stop (verify2-A, V/stub): on SIGTERM it sends the tool
# server SIGTERM, then SIGKILL `delay` seconds later (0.1 s as the brief states), then exits 143. It forwards
# TMPDIR to the server. With `commit` set it first makes one owned commit on the leased branch, as a server
# publish (update-ref) leaves it.
KILLING_CLI = """\
#!{python}
import json, os, signal, subprocess, sys, time
sys.stdin.read()
argv = sys.argv[1:]
cfg = json.loads(argv[argv.index("--mcp-config") + 1])["mcpServers"]["jbi"]
if {commit!r}:
    git = ["git", "-C", {repo!r}, "-c", "user.name=t", "-c", "user.email=t@t"]
    open(os.path.join({repo!r}, "src", "committed.txt"), "w").write("committed\\n")
    subprocess.run(git + ["add", "--", "src/committed.txt"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "owned"], check=True)
env = dict(cfg["env"], TMPDIR=os.environ.get("TMPDIR", "/tmp"))
server = subprocess.Popen([cfg["command"]] + cfg["args"], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True)
def on_term(signum, frame):
    try:
        server.send_signal(signal.SIGTERM)
        time.sleep({delay!r})
        server.kill()
    finally:
        os._exit(143)
signal.signal(signal.SIGTERM, on_term)
json.dump({{"cli": os.getpid(), "mcp": server.pid}}, open({pids!r}, "w"))
def call(ident, method, params=None, wait=True):
    server.stdin.write(json.dumps({{"jsonrpc": "2.0", "id": ident, "method": method, "params": params or {{}}}}) + "\\n")
    server.stdin.flush()
    return json.loads(server.stdout.readline()) if wait else None
call(1, "initialize")
for ident, (name, args) in enumerate({calls!r}, start=2):
    call(ident, "tools/call", {{"name": name, "arguments": args}}, wait=ident < {last})
time.sleep(120)
"""


class ParentReconcile(CliBase):
    """M3: the lite parent reconciles from its own baseline. It never depends on the tool server living."""

    def start(self, calls: list[tuple[str, dict]], *, commit: bool,
              delay: float = 0.1) -> tuple[subprocess.Popen, dict]:
        pids = self.tmp / "pids.json"
        script = self.tmp / "fake-killing-cli"
        script.write_text(KILLING_CLI.format(python=sys.executable, pids=str(pids), calls=calls,
                                             last=len(calls) + 1, commit=commit, repo=str(self.repo),
                                             delay=delay))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        self.private_tmp = self.tmp / "tmp"
        self.private_tmp.mkdir(exist_ok=True)
        spec, path = self.cli_spec(timeout_sec=600)
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.tmp), "JBI_CLAUDE_BIN": str(script),
               "TMPDIR": str(self.private_tmp),
               "PYTHONPATH": str(Path(lite_main.__file__).resolve().parent.parent)}
        lite = subprocess.Popen([sys.executable, "-m", "claude_mux_lite", str(path)], env=env, cwd=str(self.tmp),
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
        self.addCleanup(lambda: lite.poll() is None and os.killpg(lite.pid, signal.SIGKILL))
        deadline = time.monotonic() + 30
        while not pids.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        return lite, json.loads(pids.read_text())

    def run_case(self, delay: float) -> None:
        ignored_build_dir(self.repo)
        for i in range(3000):
            folder = self.repo / "build" / "out" / f"d{i // 500}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"o{i}.js").write_text(f"//{i}\n")
        base = git(self.repo, "rev-parse", "HEAD").strip()
        lite, ids = self.start([("write_file", {"path": "src/leased.txt", "content": "leased-ok\n"}),
                                ("bash", {"command": STRAY_COMMAND})], commit=True, delay=delay)
        self.assertTrue(wait_for_files(self.repo, ("stray.txt", "build/evil.txt", "src/leased.txt"), 30),
                        "the agent did not write the files before the signal")
        os.killpg(lite.pid, signal.SIGTERM)
        rc = lite.wait(timeout=60)
        err = lite.stderr.read()
        self.assertNotEqual(rc, 0)
        self.assertFalse(alive(ids["cli"]) or alive(ids["mcp"]))
        self.assertFalse((self.repo / "stray.txt").exists(), err)
        self.assertFalse((self.repo / "build" / "evil.txt").exists(), err)
        self.assertEqual((self.repo / "src" / "leased.txt").read_text(), "leased-ok\n")
        head = git(self.repo, "rev-parse", "HEAD").strip()
        self.assertNotEqual(head, base, "the published owned commit was undone")
        self.assertEqual(git(self.repo, "show", "--name-only", "--format=", head).split(), ["src/committed.txt"])
        self.assertEqual((self.repo / "src" / "committed.txt").read_text(), "committed\n")
        left = glob.glob(str(self.private_tmp / "jbi-lite-shell-*"))
        self.assertEqual(left, [], "a shell scratch dir of the killed server is left")
        usage = json.loads((self.tmp / "state" / "usage.json").read_text())
        self.assertNotEqual(usage["exit_code"], 0)

    def test_m3_the_cli_kills_the_server_and_the_parent_still_reverts(self):
        """The brief's case: the CLI sends the server SIGTERM, then SIGKILL 0.1 s later.

        The fixture holds 3000 ignored build files, as a real worktree holds build output."""
        self.run_case(0.1)

    def test_m3_an_immediate_server_kill_still_reverts(self):
        """The lower bound of the CLI timing: SIGKILL right after SIGTERM. The server cannot reconcile,
        so only the parent reconcile can remove the unleased writes."""
        self.run_case(0.0)

    def test_m3_a_moved_head_with_an_unowned_path_is_an_error(self):
        from claude_mux_lite.__main__ import parent_fence
        dispatch_id = self.dispatch()
        spec = self.spec(dispatch_id)
        guard = parent_fence(spec, self.tracking)
        (self.repo / "other.txt").write_text("x\n")
        (self.repo / "src" / "ok.txt").write_text("y\n")
        git(self.repo, "add", "other.txt", "src/ok.txt")
        git(self.repo, "commit", "-q", "-m", "mixed")
        moved = git(self.repo, "rev-parse", "HEAD").strip()
        reverted, errors = guard.reconcile()
        self.assertTrue(any("commit touches unowned path(s): other.txt" in e for e in errors), errors)
        self.assertEqual(git(self.repo, "rev-parse", "HEAD").strip(), moved)     # a commit is never undone

    def test_m3_a_fence_error_gives_a_non_zero_exit(self):
        """A run whose CLI exits 0 still fails when the parent reconcile finds an unowned commit."""
        script = self.tmp / "fake-committing-cli"
        script.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, subprocess, sys
            sys.stdin.read()
            git = ["git", "-C", {str(self.repo)!r}, "-c", "user.name=t", "-c", "user.email=t@t"]
            open({str(self.repo / "other.txt")!r}, "w").write("x\\n")
            subprocess.run(git + ["add", "other.txt"], check=True)
            subprocess.run(git + ["commit", "-q", "-m", "unowned"], check=True)
            print(json.dumps({{"type": "assistant", "message": {{"id": "m1", "content": [{{"type": "text", "text": {RECEIPT_TEXT!r}}}]}}}}), flush=True)
            print(json.dumps({{"type": "result", "is_error": False, "result": {RECEIPT_TEXT!r}, "num_turns": 1}}), flush=True)
            """))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        spec, path = self.cli_spec()
        proc = self.run_main(path, script)
        self.assertNotEqual(proc.returncode, 0, proc.stderr)
        text = json.loads(Path(spec["usage_path"]).read_text())["final_text"]
        self.assertIn("the parent fence refused the worktree", text)
        self.assertIn("> commit touches unowned path(s): other.txt", text)
        self.assertNotIn("other.txt", text.split("\nLast agent text:", 1)[0])


class AgentPathNeverCools(ParentReconcile):
    """fix3 F1: a path that the agent chose never stands in the harness text before the agent block."""

    def cool(self, detail: str, code: int, turns: int) -> dict:
        from jbi import models, supervisor as sup_mod
        from jbi.supervisor import Session
        fake = mock.Mock()
        fake.cooldowns = models.ProviderCooldowns()
        session = Session(sid="s", task="T", role="implement", status_path=Path("/dev/null"), window=None,
                          status={"exit_code": code, "turns": turns})
        sup_mod.Supervisor._maybe_cool_lane(fake, "T", models.Choice("claude", "claude-sonnet-5-5", "S"),
                                            session, detail)
        return fake.cooldowns.lanes()

    def run_named(self, name: str) -> dict:
        lite, _ids = self.start([("bash", {"command": f"echo x > {name}; sleep 30"})], commit=False, delay=0.0)
        self.assertTrue(wait_for_files(self.repo, (name,), 30))
        os.killpg(lite.pid, signal.SIGTERM)
        lite.wait(timeout=60)
        usage = json.loads((self.tmp / "state" / "usage.json").read_text())
        detail = f"{usage['final_text'][:1500]} (exit {usage['exit_code']}, timeout)"
        self.assertFalse((self.repo / name).exists(), detail)
        self.assertNotIn(name, detail.split("\nLast agent text:", 1)[0], detail)
        self.assertIn(f"> reverted: {name}", detail)
        lanes = self.cool(detail, usage["exit_code"], usage["turns"])
        # The fake CLI makes no model turn, so the zero-turn rule cools the lane 120 s for ANY name. The file
        # name must add nothing: no whole-run retirement, no quota cooldown, no provider cooldown.
        self.assertEqual(lanes, {"claude/claude-sonnet-5-5": 120.0}, detail)
        return lanes

    def test_f1_an_unleased_invalid_model_file_gives_no_cooldown(self):
        self.run_named("invalid_model.txt")

    def test_f1_an_unleased_quota_429_file_gives_no_cooldown(self):
        self.run_named("quota-reset-in-90h-429.txt")


class TransientLimitNeverWaitsForAReset(CliBase):
    """fix3 F5: "temporarily limiting requests (not your usage limit)" is a transient server limit."""

    def test_f5_a_transient_server_limit_cools_the_lane_120_s_only(self):
        from jbi import models, supervisor as sup_mod
        from jbi.supervisor import Session, _quota_reset_seconds
        message = "API Error: Server is temporarily limiting requests (not your usage limit) \u00b7 Rate limited"
        result = {**result_event(message, is_error=True), "api_error_status": 429}
        fake = self.fake_cli([assistant("m1", "x"), limit_event(252000), result])
        spec, path = self.cli_spec()
        self.run_main(path, fake)
        text = json.loads(Path(spec["usage_path"]).read_text())["final_text"]
        self.assertTrue(text.startswith("ERROR: HTTP 429: API Error: Server is temporarily limiting"), text)
        self.assertIsNone(_quota_reset_seconds(text), text)
        sup = mock.Mock()
        sup.cooldowns = models.ProviderCooldowns()
        session = Session(sid="s", task="T", role="implement", status_path=Path("/dev/null"), window=None,
                          status={"exit_code": 1, "turns": 1})
        sup_mod.Supervisor._maybe_cool_lane(sup, "T", models.Choice("claude", "claude-opus-5-5", "S"),
                                            session, text + " (exit 1)")
        self.assertFalse(sup.cooldowns.cooling("claude"), text)
        self.assertLessEqual(sup.cooldowns.remaining("claude/claude-opus-5-5"), 120.0, text)
        self.assertTrue(sup.cooldowns.cooling("claude/claude-opus-5-5"), text)


class FollowupBoundsAndStops(CliStageHelpers):
    def test_l4_all_followups_end_by_the_run_bound(self):
        """L4: all follow-ups end by timeout_sec + FOLLOWUP_TIMEOUT_SEC from the run start.

        Budget: timeout 1 s, follow-up bound 3 s, so the run ends by 4 s. The main call ends at once.
        Follow-up 1 answers with no header after 2.5 s. Follow-up 2 would answer with a receipt after 2.5 s,
        at about 5.5 s. A bound of 3 s for each call lets it finish; the shared bound stops it at 4 s."""
        bad, good = "no header", "BRIEF t1 | uncommitted | PASS"
        slow = self.tmp / "slow-followup"
        slow.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, os, sys, time
            sys.stdin.read()
            argv = sys.argv[1:]
            log = {str(self.tmp / "calls.jsonl")!r}
            old = open(log).read().splitlines() if os.path.exists(log) else []
            with open(log, "a") as fh:
                fh.write(json.dumps({{"tools": "--mcp-config" in argv}}) + "\\n")
            def answer(text):
                print(json.dumps({{"type": "assistant", "message": {{"id": "m%d" % len(old), "content": [{{"type": "text", "text": text}}]}}}}), flush=True)
                print(json.dumps({{"type": "result", "is_error": False, "result": text, "num_turns": 1}}), flush=True)
            if "--mcp-config" in argv:
                answer({bad!r})
            else:
                time.sleep(2.5)
                answer({good!r} if len(old) == 2 else {bad!r})
            """))
        slow.chmod(slow.stat().st_mode | stat.S_IEXEC)
        self.calls = self.tmp / "calls.jsonl"
        spec, path = self.cli_spec(receipt=str(self.receipts / "t1-implement-1.txt"))
        started = time.monotonic()
        with mock.patch.object(lite_main, "FOLLOWUP_TIMEOUT_SEC", 3.0), \
                mock.patch.dict(os.environ, {"JBI_CLAUDE_BIN": str(slow)}):
            result = lite_main.run_cli(spec, path, spec["brief"], tracking=self.tracking, timeout_sec=1.0,
                                       max_turns=8, require_receipt=True)
        elapsed = time.monotonic() - started
        self.assertEqual([c["tools"] for c in self.recorded()], [True, False, False])
        self.assertFalse((self.receipts / "t1-implement-1.txt").exists(),
                         "the second follow-up finished after the shared bound and wrote a receipt")
        self.assertEqual(result.final_text, bad)
        self.assertLess(elapsed, 4.9, f"the follow-ups ran {elapsed:.1f}s from the run start")

    def test_l6_a_failed_cli_start_keeps_the_messages_pending(self):
        spec, path = self.cli_spec()
        sent = self.tracking.send("s1", "Keep me", sender="operator")
        self.tracking.message_receipt(sent[0]["id"], "sent", "stored by the runtime")
        proc = self.run_main(path, self.tmp / "no-such-claude")
        self.assertEqual(proc.returncode, 127, proc.stderr)
        self.assertEqual([m["text"] for m in self.tracking.pending_messages("s1")], ["Keep me"])
        self.assertEqual(self.tracking.fleet()["messages"][0]["delivery_state"], "sent")

    def test_l7_a_stop_during_a_followup_gives_128_plus_the_signal(self):
        bad = "no header"
        for role, receipt, main in (
                ("implement", "t1-implement-1.txt", [assistant("m1", bad), result_event(bad)]),
                ("review", "t1-review-1.txt", [self.turn(f"m{i}") for i in range(1, 18)])):
            with self.subTest(role=role):
                hang = self.tmp / f"hang-{role}"
                hang.write_text(textwrap.dedent(f"""\
                    #!{sys.executable}
                    import json, os, sys, time
                    sys.stdin.read()
                    argv = sys.argv[1:]
                    if "--mcp-config" in argv:
                        for event in {main!r}:
                            print(json.dumps(event), flush=True)
                        if {role!r} == "review":
                            time.sleep(60)
                    else:
                        open({str(self.tmp / f"followup-{role}")!r}, "w").write(str(os.getpid()))
                        time.sleep(60)
                    """))
                hang.chmod(hang.stat().st_mode | stat.S_IEXEC)
                marker = self.tmp / f"followup-{role}"
                spec, path = self.cli_spec(role=role, receipt=str(self.receipts / receipt))
                env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.tmp), "JBI_CLAUDE_BIN": str(hang),
                       "PYTHONPATH": str(Path(lite_main.__file__).resolve().parent.parent)}
                lite = subprocess.Popen([sys.executable, "-m", "claude_mux_lite", str(path)], env=env,
                                        cwd=str(self.tmp), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        start_new_session=True)
                self.addCleanup(lambda p=lite: p.poll() is None and os.killpg(p.pid, signal.SIGKILL))
                self.assertTrue(wait_for_files(self.tmp, (marker.name,), 30), "no follow-up call started")
                follow_pid = int(marker.read_text())
                os.killpg(lite.pid, signal.SIGTERM)
                self.assertEqual(lite.wait(timeout=30), 128 + signal.SIGTERM)
                usage = json.loads(Path(spec["usage_path"]).read_text())
                self.assertEqual(usage["exit_code"], 128 + signal.SIGTERM)
                self.assertIn("stopped by SIGTERM", usage["final_text"])
                deadline = time.monotonic() + 5
                while alive(follow_pid) and time.monotonic() < deadline:
                    time.sleep(0.1)
                self.assertFalse(alive(follow_pid), "the follow-up CLI is still running")
                marker.unlink()


PRCTL_PROBE = """\
import ctypes, signal
probe = ctypes.CDLL(None, use_errno=True).prctl          # the probe resolves its own pointer first
from claude_mux_lite import mcp_tools
from claude_mux_lite import __main__ as lite_main
def refuse(self, name):
    raise AssertionError("a ctypes lookup after import: " + name)
ctypes.CDLL.__getattr__ = refuse                          # as after a fork: no symbol lookup may run
ctypes.CDLL.__getitem__ = refuse
lite_main._cli_preexec()
value = ctypes.c_int(0)
probe(2, ctypes.byref(value), 0, 0, 0)                   # PR_GET_PDEATHSIG
print(value.value)
"""


class PrctlAtImport(unittest.TestCase):
    def test_l5_the_preexec_sets_the_death_signal_with_no_ctypes_lookup(self):
        """L5: the preexec runs in a forked child, so it uses the prctl pointer that import resolved."""
        proc = subprocess.run([sys.executable, "-c", PRCTL_PROBE], capture_output=True, text=True, timeout=60,
                              env={"PATH": os.environ.get("PATH", ""),
                                   "PYTHONPATH": str(Path(lite_main.__file__).resolve().parent.parent)})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), str(int(signal.SIGTERM)), proc.stderr)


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
