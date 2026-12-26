"""R7: the implementer's own session gets the findings of the host rules when it sends a PASS."""
from __future__ import annotations

import json
import stat
import subprocess
import sys
import textwrap
import threading

import tests.test_claude_cli_transport as cli_t
import tests.test_claude_mux_lite as lite
from claude_mux_lite import __main__ as lite_main
from tests.test_runtime import RunFixture, task

BAD_PY = "async def f(xs):\n    for x in xs:\n        await g(x)\n"
GOOD_PY = "async def f(xs):\n    for x in xs:\n        await g(x)  # sequential-ok: order matters\n"
PASS = "BRIEF t1 | uncommitted | PASS\nDID: it"
FINDING = "await inside loop without 'sequential-ok:' comment"


class HttpSession(lite.Base):
    def spec(self) -> dict:
        base = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        return {"workdir": str(self.repo), "owns": ["src"], "task_id": "t1", "quality_base": base.strip()}

    def run_with(self, *answers):
        t = lite.Script(*answers)
        spec = self.spec()
        return self.harness(t, receipt_check=lambda: lite_main.quality_findings(spec)).run("do it"), t

    def test_the_finding_returns_in_the_same_session_and_the_agent_fixes_it(self):
        result, t = self.run_with(
            lite.reply(lite.use("a", "write_file", path="src/n.py", content=BAD_PY)), lite.reply(lite.text(PASS)),
            lite.reply(lite.use("b", "write_file", path="src/n.py", content=GOOD_PY)), lite.reply(lite.text(PASS)))
        order = t.payloads[2]["messages"][-1]["content"][0]["text"]
        self.assertIn(FINDING, order)
        self.assertIn("src/n.py:3", order)
        self.assertEqual(len(t.payloads[2]["messages"]), 5, "one session: the history grows")
        self.assertEqual((result.exit_code, len(t.payloads)), (0, 4))

    def test_the_rounds_are_bounded_and_a_fail_receipt_ends_at_once(self):
        write = lite.reply(lite.use("a", "write_file", path="src/n.py", content=BAD_PY))
        _result, t = self.run_with(write, *[lite.reply(lite.text(PASS)) for _ in range(3)])
        self.assertEqual(len(t.payloads), 4)
        _result, t = self.run_with(lite.reply(lite.text(PASS.replace("PASS", "FAIL"))))
        self.assertEqual(len(t.payloads), 1)


class CliSession(cli_t.CliBase):
    def test_the_cli_session_stays_open_for_the_findings(self):
        script, log = self.tmp / "fake-claude", self.tmp / "turns.json"
        script.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, sys
            turns = []
            for line in sys.stdin:
                turns.append(json.loads(line)["message"]["content"])
                open("src/n.py", "w").write([{BAD_PY!r}, {GOOD_PY!r}][len(turns) - 1])
                print(json.dumps({{"type": "assistant", "message": {{"id": str(len(turns)), "content": []}}}}), flush=True)
                print(json.dumps({{"type": "result", "result": {PASS!r}, "num_turns": 1,
                                  "usage": {{"input_tokens": 10, "output_tokens": 1}}}}), flush=True)
            json.dump([turns, sys.argv], open({str(log)!r}, "w"))
            """))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        base = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        spec, path = self.cli_spec(quality_base=base.strip())
        done = self.run_main(path, script)
        self.assertEqual(done.returncode, 0, done.stderr)
        turns, argv = json.loads(log.read_text())
        self.assertEqual(len(turns), 2, "one process, two turns")
        self.assertIn("Write src/new.txt.", turns[0])
        self.assertIn(FINDING, turns[1])
        self.assertIn("--input-format", argv)
        usage = json.loads((self.tmp / "state" / "usage.json").read_text())
        self.assertEqual((usage["input_tokens"], usage["turns"]), (20, 2), "both answers count")


    def test_a_message_reaches_the_cli_while_it_works(self):
        script, log = self.tmp / "fake-claude", self.tmp / "turns.json"
        script.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, sys
            turns = [json.loads(sys.stdin.readline())["message"]["content"]]
            print(json.dumps({{"type": "assistant", "message": {{"id": "1", "content": []}}}}), flush=True)
            turns.append(json.loads(sys.stdin.readline())["message"]["content"])
            for n in (1, 2):
                print(json.dumps({{"type": "result", "result": {PASS!r}, "num_turns": 1,
                                  "usage": {{"input_tokens": 10, "output_tokens": 1}}}}), flush=True)
            json.dump(turns, open({str(log)!r}, "w"))
            """))
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        base = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        spec, path = self.cli_spec(quality_base=base.strip())
        timer = threading.Timer(3, lambda: self.tracking.send("s1", "the spec changed", sender="operator"))
        timer.start()
        self.addCleanup(timer.cancel)
        done = self.run_main(path, script)
        self.assertEqual(done.returncode, 0, done.stderr)
        turns = json.loads(log.read_text())
        self.assertNotIn("the spec changed", turns[0])
        self.assertIn("the spec changed", turns[1])
        self.assertEqual(self.tracking.pending_messages("s1"), [])
        usage = json.loads((self.tmp / "state" / "usage.json").read_text())
        self.assertEqual(usage["input_tokens"], 20, "both answers count")


class SpecNamesTheBase(RunFixture):
    def test_only_the_implement_spec_gets_the_check(self):
        from jbi import worktrees as wt
        sup = self.make([task("a")], rigor="high")
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        brief = self.tmp / "b.md"
        brief.write_text("b")
        got = {}
        for role in ("implement", "review"):
            path = sup._store_lite_spec("a", role, tree, "m", 0, brief, self.tmp / "r", sup.run_dir / "s" / role, 0)
            got[role] = json.loads(path.read_text()).get("quality_base")
        self.assertEqual(got, {"implement": wt.head(self.repo, "main"), "review": None})


del RunFixture
