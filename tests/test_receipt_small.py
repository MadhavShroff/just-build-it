"""The small receipt call (founder order, 2026-12-31): Sonnet reads the verdict, code writes the header."""
from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from unittest import mock

import tests.test_claude_cli_transport as cli_t
import tests.test_review_effort as effort_t
from claude_mux_lite import __main__ as lite_main
from jbi import briefs, worktrees as wt

OPUS, SMALL = "claude-opus-5-6", "claude-sonnet-5-6"
REPORT = "The work is complete.\nVerdict: PASS\n\n- Low: a name is unclear.\n  indented `code`"
LIVE = "BRIEF t1 | uncommitted | PASS\nwritten by the live follow-up"


class SmallBase(cli_t.CliStageHelpers):
    def fake(self, small, *, report: str = REPORT, live: str = LIVE, live_sleep: float = 0.0) -> Path:
        """`small` is the answer of the small call, or "HANG", "CRASH" or "ERROR"."""
        self.calls = self.tmp / "calls.jsonl"
        script = self.tmp / "fake-small"
        script.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, sys, time
            prompt, argv = sys.stdin.read(), sys.argv[1:]
            kind = "main" if "--mcp-config" in argv else "small" if "--system-prompt" in argv else "live"
            with open({str(self.calls)!r}, "a") as fh:
                fh.write(json.dumps({{"kind": kind, "argv": argv, "prompt": prompt}}) + "\\n")
            small = {small!r}
            if kind == "small" and small == "HANG":
                time.sleep(60)
            if kind == "small" and small == "CRASH":
                sys.exit("API Error: 429 rate limit, hit your weekly limit")
            if kind == "live":
                time.sleep({live_sleep})
            text = {{"main": {report!r}, "small": "PASS" if small == "ERROR" else small, "live": {live!r}}}[kind]
            print(json.dumps({{"type": "result", "is_error": kind == "small" and small == "ERROR", "result": text,
                              "num_turns": 1, "usage": {{"input_tokens": 1000 if kind == "small" else 10,
                                                        "output_tokens": 1}}}}), flush=True)
            """))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        return script

    def run_it(self, small, *, role: str = "implement", model: str = OPUS, inbox=None, timeout_sec: float = 0.0, **over):
        fake = self.fake(small, **{k: over.pop(k) for k in ("report", "live", "live_sleep") if k in over})
        self.receipt = self.receipts / f"t1-{role}-1.txt"
        spec, path = self.cli_spec(role=role, receipt=str(self.receipt), **over)
        spec["model"] = model
        self.log: list[str] = []
        with mock.patch.dict(os.environ, {"JBI_CLAUDE_BIN": str(fake)}):
            return lite_main.run_cli(spec, path, "THE BRIEF", tracking=self.tracking, timeout_sec=timeout_sec,
                                     max_turns=0, require_receipt=True, wrap_up=role == "review", inbox=inbox,
                                     progress=self.log.append)

    def kinds(self) -> list[str]:
        return [c["kind"] for c in self.recorded()]


class TheSmallCall(SmallBase):
    def test_it_is_sonnet_at_medium_with_the_rule_and_the_text_only(self) -> None:
        for model in (OPUS, "claude-sonnet-5-5"):
            self.run_it("PASS", model=model, effort="xhigh")
            call = self.recorded()[-1]
            argv = call["argv"]
            self.assertEqual(call["kind"], "small")
            self.assertEqual([argv[argv.index(f) + 1] for f in ("--model", "--effort", "--tools")], [SMALL, "medium", ""])
            self.assertNotIn("--append-system-prompt", argv)
            self.assertNotIn("THE BRIEF", call["prompt"] + " ".join(argv))
            self.assertIn(REPORT, call["prompt"])

    def test_the_report_cannot_close_its_own_marks(self) -> None:
        marks = {lite_main.verdict_text("t1", "uncommitted", "x").splitlines()[-1] for _ in range(3)}
        self.assertEqual(len(marks), 3)

    def test_another_model_gets_no_small_call(self) -> None:
        self.run_it("PASS", model="anthropic-glm-5-4")
        self.assertEqual(self.kinds(), ["main", "live"])

    def test_a_valid_header_gets_no_call(self) -> None:
        self.run_it("FAIL", report=LIVE)
        self.assertEqual(self.kinds(), ["main"])

    def test_an_empty_text_gets_no_small_call(self) -> None:
        self.run_it("PASS", report=" ")
        self.assertEqual(self.kinds(), ["main", "live"])

    def test_a_pending_message_goes_to_the_live_follow_up(self) -> None:
        self.cli_spec()
        inbox = lite_main.Inbox(self.tracking, "s1")
        with mock.patch.object(inbox, "take", side_effect=[("", []), ("Late", [7]), ("Late", [7])]), \
                mock.patch.object(inbox, "ack"):
            self.run_it("PASS", inbox=inbox)
        self.assertEqual(self.kinds(), ["main", "live"])
        self.assertIn("Late", self.recorded()[1]["prompt"])


class TheHeader(SmallBase):
    def test_code_writes_the_header_and_keeps_the_text(self) -> None:
        for verdict in ("PASS", "FAIL"):
            result = self.run_it(verdict)
            self.assertEqual(self.receipt.read_text().rstrip("\n"), f"BRIEF t1 | uncommitted | {verdict}\n{REPORT}")
            self.assertEqual(result.exit_code, 0)
            self.assertEqual(briefs.parse_receipt(self.receipt).passed, verdict == "PASS")

    def test_a_review_gets_the_head_of_the_host(self) -> None:
        sha = "a1b2c3d4e5f6" + "0" * 28
        with mock.patch.object(wt, "head", return_value=sha):
            self.run_it("PASS", role="review", report="BRIEF t9 | fffffff (x) | PASS")
        got = briefs.parse_receipt(self.receipt)
        self.assertEqual(self.receipt.read_text().splitlines()[0], f"BRIEF t1 | {sha[:12]} | PASS")
        self.assertIsNone(briefs.review_not_done(got, sha))
        self.assertIn(sha[:12], self.recorded()[1]["prompt"])

    def test_an_implementer_gets_uncommitted_also_when_a_head_exists(self) -> None:
        with mock.patch.object(wt, "head", return_value="a" * 40):
            self.run_it("PASS")
        self.assertTrue(self.receipt.read_text().startswith("BRIEF t1 | uncommitted | PASS\n"))

    def test_a_git_error_gives_uncommitted(self) -> None:
        with mock.patch.object(wt, "head", side_effect=wt.GitError("no")):
            self.run_it("PASS", role="review")
        self.assertTrue(self.receipt.read_text().startswith("BRIEF t1 | uncommitted | PASS\n"))


class TheFallback(SmallBase):
    def assert_live(self, result) -> None:
        self.assertEqual(self.kinds(), ["main", "small", "live"])
        self.assertEqual(self.receipt.read_text().strip(), LIVE)
        self.assertEqual((result.exit_code, result.final_text), (0, LIVE))
        self.assertIn("did not start with a valid receipt header", self.recorded()[2]["prompt"])
        self.assertNotIn("429", result.final_text + "".join(self.log))

    def test_unclear_and_bad_answers(self) -> None:
        for answer in ("UNCLEAR", "", "pass", "PASS.", "PASS\nFAIL", "The verdict is PASS", "BRIEF t1 | uncommitted | PASS"):
            self.assert_live(self.run_it(answer))
            self.calls.unlink()

    def test_an_error_event(self) -> None:
        self.assert_live(self.run_it("ERROR"))

    def test_a_crash_with_a_limit_text_reaches_no_result_and_no_log(self) -> None:
        self.assert_live(self.run_it("CRASH"))

    def test_a_timeout_does_not_take_time_from_the_live_follow_up(self) -> None:
        """Budget 1 s + 3 s from the start. The small call uses 3 s, and the live one needs 2 s."""
        with mock.patch.object(lite_main, "REWRITE_TIMEOUT_SEC", 3.0), \
                mock.patch.object(lite_main, "FOLLOWUP_TIMEOUT_SEC", 3.0):
            self.assert_live(self.run_it("HANG", timeout_sec=1.0, live_sleep=2.0))

    def test_a_stop_during_the_small_call_writes_no_receipt(self) -> None:
        fake = self.fake("HANG")
        spec, path = self.cli_spec(receipt=str(self.receipts / "t1-implement-1.txt"))
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(self.tmp), "JBI_CLAUDE_BIN": str(fake),
               "PYTHONPATH": str(Path(lite_main.__file__).resolve().parent.parent)}
        proc = subprocess.Popen([sys.executable, "-m", "claude_mux_lite", str(path)], env=env, cwd=str(self.tmp),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        end = time.monotonic() + 30
        while not (self.calls.exists() and len(self.recorded()) == 2) and time.monotonic() < end:
            time.sleep(0.1)
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=30), 128 + signal.SIGTERM)
        self.assertEqual(self.kinds(), ["main", "small"])
        self.assertFalse((self.receipts / "t1-implement-1.txt").exists())


class TheUsage(SmallBase):
    def test_it_is_recorded_under_its_own_model_and_not_in_the_cost_row(self) -> None:
        fake = self.fake("PASS")
        spec, path = self.cli_spec(receipt=str(self.receipts / "t1-implement-1.txt"))
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        usage = json.loads(Path(spec["usage_path"]).read_text())
        self.assertEqual((usage["rewrite_usage"]["model"], usage["rewrite_usage"]["input_tokens"]), (SMALL, 1000))
        self.assertEqual(usage["input_tokens"], 10)
        self.assertIn(f"receipt rewrite by {SMALL}: PASS", proc.stdout + proc.stderr)

    def test_no_small_call_leaves_the_usage_file_as_it_was(self) -> None:
        fake = self.fake("PASS", report=LIVE)
        spec, path = self.cli_spec(receipt=str(self.receipts / "t1-implement-1.txt"))
        self.run_main(path, fake)
        self.assertNotIn("rewrite_usage", json.loads(Path(spec["usage_path"]).read_text()))


class AfterUnclear:
    """The old follow-up tests, with no change of an assertion, behind a small call that says UNCLEAR."""

    def setUp(self) -> None:
        super().setUp()
        say = 'import sys; sys.stdin.read(); print(\'{"type":"result","is_error":false,"result":"UNCLEAR"}\')'
        patch = mock.patch.object(lite_main, "rewrite_argv", lambda: [sys.executable, "-c", say])
        patch.start()
        self.addCleanup(patch.stop)

    def run_main(self, spec_path: Path, binary: Path, extra_env: dict | None = None):
        wrap = self.tmp / "unclear-first"
        wrap.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import os, sys
            if "--system-prompt" in sys.argv:
                sys.stdin.read()
                print('{{"type":"result","is_error":false,"result":"UNCLEAR"}}')
            else:
                os.execv({str(binary)!r}, [{str(binary)!r}, *sys.argv[1:]])
            """))
        wrap.chmod(wrap.stat().st_mode | stat.S_IEXEC)
        return super().run_main(spec_path, wrap, extra_env)


class OldFollowups(AfterUnclear, cli_t.CliFollowups):
    pass


class OldEfforts(AfterUnclear, effort_t.FollowupEffort):
    pass


class OldBound(AfterUnclear, cli_t.CliStageHelpers):
    test_l4 = cli_t.FollowupBoundsAndStops.test_l4_all_followups_end_by_the_run_bound
