"""Tests for inline quality guard feedback in the harness tool loop."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite.harness import BashGuard, LiteHarness
from jbi import guards
from tests.test_claude_mux_lite import FakeTracking, Script, reply, text, use


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t.invalid", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _long_py_func(name: str = "big", body_lines: int = 199, marker: int = 0) -> str:
    """Return a Python function of `body_lines + 2` lines (201 lines when `body_lines == 199`)."""
    body = "\n".join(f"    x += {i + marker}" for i in range(body_lines))
    return f"def {name}(x):\n{body}\n    return x\n"


def _complex_py_func(name: str, branches: int = 17) -> str:
    body = "\n".join(f"    if x == {i}:\n        return {i}" for i in range(branches))
    return f"def {name}(x):\n{body}\n    return -1\n"


class _FakeToolsHarness(LiteHarness):
    """Real `LiteHarness` tool loop backed by a lightweight fake tool set."""

    def _t_write_file(self, inp: dict, deadline: float) -> str:
        rel = str(inp["path"])
        content = str(inp["content"])
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"OK: wrote {len(content)} chars to {rel}"

    def _t_edit_file(self, inp: dict, deadline: float) -> str:
        rel = str(inp["path"])
        old_text = str(inp["old_text"])
        new_text = str(inp["new_text"])
        target = self.root / rel
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(new_text, encoding="utf-8")
        else:
            src = target.read_text(encoding="utf-8")
            target.write_text(src.replace(old_text, new_text, 1), encoding="utf-8")
        return f"OK: edited {rel}"

    def _t_read_file(self, inp: dict, deadline: float) -> str:
        rel = str(inp["path"])
        return (self.root / rel).read_text(encoding="utf-8")

    def _t_bash(self, inp: dict, deadline: float) -> str:
        cmd = str(inp["command"])
        if cmd.startswith("WRITE:"):
            _, rel, marker = cmd.split(":", 2)
            target = self.root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_long_py_func("from_bash", 199, int(marker)), encoding="utf-8")
        elif cmd.startswith("CLEAN:"):
            _, rel = cmd.split(":", 1)
            target = self.root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("x = 1\n", encoding="utf-8")
        return "[exit_code=0]\nok"


class InlineQualityFeedbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-inline-q-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.repo = self.tmp / "repo"
        (self.repo / "src").mkdir(parents=True)
        (self.repo / "other").mkdir(parents=True)
        (self.repo / "src" / "a.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
        (self.repo / "src" / "complex.py").write_text("def base(x):\n    return x\n", encoding="utf-8")
        (self.repo / "src" / "service.ts").write_text("export function ok() { return 1; }\n", encoding="utf-8")
        (self.repo / "src" / "large.ts").write_text(
            "\n".join(f"export const v{i} = {i};" for i in range(810)) + "\n",
            encoding="utf-8",
        )
        (self.repo / "other" / "outside.py").write_text("def ext():\n    return 1\n", encoding="utf-8")
        _git(self.repo, "init", "-q", "-b", "main")
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-q", "-m", "base")
        self.tr = FakeTracking(["src"])

    def _run(self, *answers, owns=("src",), reads=(), cls=_FakeToolsHarness):
        transport = Script(*answers)
        harness = cls(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=owns,
            reads=reads,
            transport=transport,
            sleep=lambda _: None,
        )
        result = harness.run("apply edit")
        return result, transport

    @staticmethod
    def _turn_results(transport: Script, payload_idx: int) -> list[dict]:
        return transport.payloads[payload_idx]["messages"][-1]["content"]

    @staticmethod
    def _appended_block(content: str, base_text: str) -> str:
        prefix = base_text + "\n\n"
        if not content.startswith(prefix):
            return ""
        return content[len(prefix):]

    def test_tracked_edit_adding_201_line_function_gives_block(self) -> None:
        new_code = "def ok():\n    return 1\n\n" + _long_py_func("too_long", 199)
        result, transport = self._run(
            reply(use("u1", "edit_file", path="src/a.py", old_text="def ok():\n    return 1\n", new_text=new_code)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: edited")),
        )
        self.assertEqual(result.exit_code, 0, result.final_text)
        res = self._turn_results(transport, 1)[0]
        self.assertFalse(res.get("is_error"))
        block = self._appended_block(res["content"], "OK: edited src/a.py")
        self.assertTrue(block, f"expected appended quality block, got: {res['content']!r}")
        self.assertIn("[quality:max-function-lines]", block)
        self.assertIn("src/a.py:4:", block)
        self.assertIn("201 lines (max 200)", block)
        self.assertIn("Hint:", block)

        # Also verify the real default tool set on LiteHarness behaves identically.
        _git(self.repo, "checkout", "--", "src/a.py")
        real_result, real_transport = self._run(
            reply(use("r1", "edit_file", path="src/a.py", old_text="def ok():\n    return 1\n", new_text=new_code)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: edited")),
            cls=LiteHarness,
        )
        self.assertEqual(real_result.exit_code, 0)
        real_res = self._turn_results(real_transport, 1)[0]
        self.assertEqual(real_res["content"], res["content"])

    def test_clean_edit_returns_byte_for_byte_old_result(self) -> None:
        (self.repo / "src" / "legacy.py").write_text(
            "async def old(xs):\n    for x in xs:\n        await x\n\ndef keep():\n    return 1\n",
            encoding="utf-8",
        )
        _git(self.repo, "add", "src/legacy.py")
        _git(self.repo, "commit", "-q", "-m", "legacy")
        bad_code = "def ok():\n    return 2\n\n" + _long_py_func("too_long", 199)
        result, transport = self._run(
            reply(use("u1", "edit_file", path="src/a.py", old_text="return 1", new_text="return 2")),
            reply(use("u2", "edit_file", path="src/legacy.py", old_text="return 1", new_text="return 2")),
            reply(use("u3", "edit_file", path="src/a.py", old_text="def ok():\n    return 2\n", new_text=bad_code)),
            reply(use("u4", "edit_file", path="src/a.py", old_text=bad_code, new_text="def ok():\n    return 3\n")),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: clean")),
        )
        self.assertEqual(result.exit_code, 0)
        res1 = self._turn_results(transport, 1)[0]
        self.assertEqual(res1["content"].encode("utf-8"), b"OK: edited src/a.py")
        self.assertNotIn("is_error", res1)
        res2 = self._turn_results(transport, 2)[0]
        self.assertEqual(res2["content"].encode("utf-8"), b"OK: edited src/legacy.py")
        self.assertNotIn("is_error", res2)
        res3 = self._turn_results(transport, 3)[0]
        self.assertTrue(self._appended_block(res3["content"], "OK: edited src/a.py"), res3["content"])
        res4 = self._turn_results(transport, 4)[0]
        self.assertEqual(res4["content"].encode("utf-8"), b"OK: edited src/a.py")
        self.assertNotIn("is_error", res4)

    def test_eight_line_and_1200_char_caps_hold(self) -> None:
        twelve_awaits = "async def run(items):\n    for x in items:\n" + "".join(
            f"        await fetch({i})\n" for i in range(12)
        )
        eight_long_funcs = "\n".join(
            _complex_py_func(f"very_long_function_name_{i}_" + ("a" * 105), branches=17)
            for i in range(8)
        )
        one_huge_func = _complex_py_func("huge_" + ("z" * 1300), branches=17)

        result, transport = self._run(
            reply(use("u1", "write_file", path="src/many.py", content=twelve_awaits)),
            reply(use("u2", "write_file", path="src/long_names.py", content=eight_long_funcs)),
            reply(use("u3", "write_file", path="src/single_huge.py", content=one_huge_func)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: capped")),
        )
        self.assertEqual(result.exit_code, 0)

        res1 = self._turn_results(transport, 1)[0]
        block1 = self._appended_block(res1["content"], f"OK: wrote {len(twelve_awaits)} chars to src/many.py")
        lines1 = block1.splitlines()
        self.assertEqual(len(lines1), 8, block1)
        self.assertLessEqual(len(block1), 1200)
        for ln in lines1:
            self.assertTrue(ln.startswith("[quality:no-await-in-loop] src/many.py:"), ln)
            self.assertIn("Hint:", ln)

        res2 = self._turn_results(transport, 2)[0]
        block2 = self._appended_block(res2["content"], f"OK: wrote {len(eight_long_funcs)} chars to src/long_names.py")
        lines2 = block2.splitlines()
        self.assertTrue(1 <= len(lines2) < 8, block2)
        self.assertLessEqual(len(block2), 1200)
        for ln in lines2:
            self.assertTrue(ln.startswith("[quality:max-cyclomatic-complexity] src/long_names.py:"), ln)
            self.assertIn("Hint:", ln)

        res3 = self._turn_results(transport, 3)[0]
        block3 = self._appended_block(res3["content"], f"OK: wrote {len(one_huge_func)} chars to src/single_huge.py")
        lines3 = block3.splitlines()
        self.assertEqual(len(lines3), 1, block3)
        self.assertLessEqual(len(block3), 1200)
        self.assertIn("[quality:max-cyclomatic-complexity]", block3)
        self.assertIn("src/single_huge.py:1:", block3)
        self.assertIn("Hint:", block3)

    def test_size_cap_4000_lines_holds(self) -> None:
        func = _long_py_func("too_long", 199)  # 201 lines
        at_limit = func + "\n".join(f"x_{i} = {i}" for i in range(4000 - 201)) + "\n"
        over_limit = func + "\n".join(f"x_{i} = {i}" for i in range(4001 - 201)) + "\n"
        self.assertEqual(len(at_limit.splitlines()), 4000)
        self.assertEqual(len(over_limit.splitlines()), 4001)

        with mock.patch.object(guards, "check_code_quality", wraps=guards.check_code_quality) as spy:
            result, transport = self._run(
                reply(use("u1", "write_file", path="src/at_limit.py", content=at_limit)),
                reply(use("u2", "write_file", path="src/over_limit.py", content=over_limit)),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: size cap")),
            )
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(spy.call_count, 1)
        res1 = self._turn_results(transport, 1)[0]
        self.assertTrue(
            self._appended_block(res1["content"], f"OK: wrote {len(at_limit)} chars to src/at_limit.py"),
            res1["content"],
        )
        res2 = self._turn_results(transport, 2)[0]
        self.assertEqual(res2["content"], f"OK: wrote {len(over_limit)} chars to src/over_limit.py")

    def test_count_cap_40_checks_per_session_holds(self) -> None:
        turns = []
        contents = []
        for idx in range(42):
            body = f"async def run_{idx}(xs):\n    for x in xs:\n        await go(x, {idx})\n"
            contents.append(body)
            turns.append(reply(use(f"u{idx}", "write_file", path="src/a.py", content=body)))
        turns.append(reply(text("BRIEF t1 | uncommitted | PASS\nDID: count cap")))

        with mock.patch.object(guards, "check_code_quality", wraps=guards.check_code_quality) as spy:
            result, transport = self._run(*turns)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(spy.call_count, 40)
        for idx in range(40):
            res = self._turn_results(transport, idx + 1)[0]
            base = f"OK: wrote {len(contents[idx])} chars to src/a.py"
            self.assertIn("[quality:no-await-in-loop]", self._appended_block(res["content"], base))
        for idx in (40, 41):
            res = self._turn_results(transport, idx + 1)[0]
            self.assertEqual(res["content"], f"OK: wrote {len(contents[idx])} chars to src/a.py")

    def test_same_file_checked_again_only_after_new_edit(self) -> None:
        v1 = "async def run(xs):\n    for x in xs:\n        await go(x, 1)\n"
        v2 = "async def run(xs):\n    for x in xs:\n        await go(x, 2)\n"
        with mock.patch.object(guards, "check_code_quality", wraps=guards.check_code_quality) as spy:
            result, transport = self._run(
                reply(use("u1", "write_file", path="src/a.py", content=v1)),
                # Same content written again: no new change -> no re-check.
                reply(use("u2", "write_file", path="src/a.py", content=v1)),
                # Non-edit read tool: no re-check.
                reply(use("u3", "read_file", path="src/a.py")),
                # Editing another file checks only that file, never src/a.py.
                reply(use("u4", "write_file", path="src/clean.py", content="x = 1\n")),
                # New edit to src/a.py changes content -> checked again.
                reply(use("u5", "edit_file", path="src/a.py", old_text="go(x, 1)", new_text="go(x, 2)")),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: same file")),
            )
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(spy.call_count, 3)
        self.assertEqual([list(c.args[1]) for c in spy.call_args_list], [["src/a.py"], ["src/clean.py"], ["src/a.py"]])

        res1 = self._turn_results(transport, 1)[0]
        self.assertIn("[quality:no-await-in-loop]", self._appended_block(res1["content"], f"OK: wrote {len(v1)} chars to src/a.py"))
        res2 = self._turn_results(transport, 2)[0]
        self.assertEqual(res2["content"], f"OK: wrote {len(v1)} chars to src/a.py")
        res3 = self._turn_results(transport, 3)[0]
        self.assertEqual(res3["content"], v1)
        res4 = self._turn_results(transport, 4)[0]
        self.assertEqual(res4["content"], "OK: wrote 6 chars to src/clean.py")
        res5 = self._turn_results(transport, 5)[0]
        self.assertIn("[quality:no-await-in-loop]", self._appended_block(res5["content"], "OK: edited src/a.py"))
        self.assertEqual((self.repo / "src" / "a.py").read_text(encoding="utf-8"), v2)

    def test_unowned_file_reads_file_and_bash_get_no_block(self) -> None:
        bad = _long_py_func("too_long", 199)
        owns = ("src/alpha.py", "src/from_bash.py")
        reads = ("src/alpha.helpers.py",)
        with mock.patch.object(guards, "check_code_quality", wraps=guards.check_code_quality) as spy:
            result, transport = self._run(
                reply(use("u1", "write_file", path="src/alpha.py", content=bad)),
                reply(use("u2", "write_file", path="other/outside.py", content=bad)),
                reply(use("u3", "write_file", path="src/alpha.helpers.py", content=bad)),
                reply(use("u4", "bash", command="WRITE:src/from_bash.py:1")),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: scope")),
                owns=owns,
                reads=reads,
            )
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(list(spy.call_args_list[0].args[1]), ["src/alpha.py"])
        res1 = self._turn_results(transport, 1)[0]
        self.assertIn("[quality:max-function-lines]", self._appended_block(res1["content"], f"OK: wrote {len(bad)} chars to src/alpha.py"))
        res2 = self._turn_results(transport, 2)[0]
        self.assertEqual(res2["content"], f"OK: wrote {len(bad)} chars to other/outside.py")
        res3 = self._turn_results(transport, 3)[0]
        self.assertEqual(res3["content"], f"OK: wrote {len(bad)} chars to src/alpha.helpers.py")
        res4 = self._turn_results(transport, 4)[0]
        self.assertEqual(res4["content"], "[exit_code=0]\nok")

        # Confirm the reads path really depends on BashGuard.is_read_only: turning it off checks the companion.
        with mock.patch.object(BashGuard, "is_read_only", return_value=False):
            with mock.patch.object(guards, "check_code_quality", wraps=guards.check_code_quality) as off_spy:
                off_result, off_transport = self._run(
                    reply(use("u5", "write_file", path="src/alpha.helpers.py", content=bad)),
                    reply(text("BRIEF t1 | uncommitted | PASS\nDID: guard off")),
                    owns=owns,
                    reads=reads,
                )
        self.assertEqual(off_result.exit_code, 0)
        self.assertEqual(off_spy.call_count, 1)
        self.assertEqual(list(off_spy.call_args_list[0].args[1]), ["src/alpha.helpers.py"])
        res5 = self._turn_results(off_transport, 1)[0]
        self.assertIn("[quality:max-function-lines]", self._appended_block(res5["content"], f"OK: wrote {len(bad)} chars to src/alpha.helpers.py"))

    def test_block_names_rule_file_line_and_hint_across_rules(self) -> None:
        ts_bad = (
            "export async function run(items: string[], model: any) {\n"
            "  for (const id of items) {\n"
            "    await fetchItem(id);\n"
            "  }\n"
            "  return model.find({ tenantId: 't1' });\n"
            "}\n"
        )
        new_big_ts = "\n".join(f"export const n{i} = {i};" for i in range(460)) + "\n"
        append_ts = "\n".join(f"export const e{i} = {i};" for i in range(160)) + "\n"
        large_updated = (self.repo / "src" / "large.ts").read_text(encoding="utf-8") + append_ts
        complex_py = _complex_py_func("branchy", 17)

        result, transport = self._run(
            reply(use("u1", "write_file", path="src/complex.py", content=complex_py)),
            reply(use("u2", "write_file", path="src/service.ts", content=ts_bad)),
            reply(use("u3", "write_file", path="src/huge_new.ts", content=new_big_ts)),
            reply(use("u4", "write_file", path="src/large.ts", content=large_updated)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: rules")),
        )
        self.assertEqual(result.exit_code, 0)

        b1 = self._appended_block(self._turn_results(transport, 1)[0]["content"], f"OK: wrote {len(complex_py)} chars to src/complex.py")
        self.assertIn("[quality:max-cyclomatic-complexity] src/complex.py:1:", b1)
        self.assertIn("Hint:", b1)

        b2 = self._appended_block(self._turn_results(transport, 2)[0]["content"], f"OK: wrote {len(ts_bad)} chars to src/service.ts")
        self.assertIn("[quality:no-await-in-loop] src/service.ts:3:", b2)
        self.assertIn("[quality:mongoose-find-limit] src/service.ts:5:", b2)
        self.assertEqual(len(b2.splitlines()), 2)

        b3 = self._appended_block(self._turn_results(transport, 3)[0]["content"], f"OK: wrote {len(new_big_ts)} chars to src/huge_new.ts")
        self.assertIn("[quality:max-new-file-lines] src/huge_new.ts:1:", b3)
        self.assertIn("Hint:", b3)

        b4 = self._appended_block(self._turn_results(transport, 4)[0]["content"], f"OK: wrote {len(large_updated)} chars to src/large.ts")
        self.assertIn("[quality:max-append-to-large-file] src/large.ts:1:", b4)
        self.assertIn("Hint:", b4)

    def test_inline_quality_errors_preserve_old_tool_result(self) -> None:
        bad = _long_py_func("too_long", 199)
        sub_dir = self.repo / "src" / "sub"
        self.addCleanup(lambda: sub_dir.exists() and os.chmod(sub_dir, 0o755))

        class _LockDirAfterWriteHarness(_FakeToolsHarness):
            def _t_write_file(self, inp: dict, deadline: float) -> str:
                out = super()._t_write_file(inp, deadline)
                if inp.get("path") == "src/sub/a.py":
                    os.chmod(self.root / "src" / "sub", 0o000)
                return out

        result, transport = self._run(
            reply(use("u1", "write_file", path="src/sub/a.py", content=bad)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: permission error")),
            cls=_LockDirAfterWriteHarness,
        )
        os.chmod(sub_dir, 0o755)
        self.assertEqual(result.exit_code, 0, result.final_text)
        res1 = self._turn_results(transport, 1)[0]
        self.assertEqual(res1["content"].encode("utf-8"), f"OK: wrote {len(bad)} chars to src/sub/a.py".encode("utf-8"))
        self.assertNotIn("is_error", res1)

        with mock.patch.object(_FakeToolsHarness, "_inline_quality_note", side_effect=RuntimeError("hook boom")):
            result2, transport2 = self._run(
                reply(use("u2", "write_file", path="src/a.py", content=bad)),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: hook error")),
            )
        self.assertEqual(result2.exit_code, 0, result2.final_text)
        res2 = self._turn_results(transport2, 1)[0]
        self.assertEqual(res2["content"].encode("utf-8"), f"OK: wrote {len(bad)} chars to src/a.py".encode("utf-8"))
        self.assertNotIn("is_error", res2)

        harness = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=Script(),
            sleep=lambda _: None,
        )
        self.addCleanup(lambda: (harness._private_git.__exit__(), shutil.rmtree(harness._shell_root, ignore_errors=True)))
        with mock.patch.object(Path, "is_symlink", side_effect=OSError("stat boom")):
            self.assertEqual(harness._inline_quality_note("src/a.py"), "")
        with mock.patch.object(harness, "_quality_target", side_effect=RuntimeError("target boom")):
            self.assertEqual(harness._inline_quality_note("src/a.py"), "")
        with mock.patch.object(guards, "check_code_quality", side_effect=RuntimeError("guard boom")):
            self.assertEqual(harness._inline_quality_note("src/a.py"), "")
        self.assertEqual(harness._quality_checks, 0)

    def test_redacted_block_never_exceeds_8_lines_and_1200_chars(self) -> None:
        one_huge = _complex_py_func("huge_" + ("z" * 1300), branches=17)
        eight_near_cap = "\n".join(
            _complex_py_func(f"fn_{i}_" + ("x" * 11), branches=17)
            for i in range(8)
        )
        env = {"CLAUDE_MUX_API_KEY": "zzzz", "CLAUDE_MUX_HEADERS": '{"X-H": "Hint"}'}
        with mock.patch.dict(os.environ, env, clear=False):
            result, transport = self._run(
                reply(use("u1", "write_file", path="src/red_huge.py", content=one_huge)),
                reply(use("u2", "write_file", path="src/red_eight.py", content=eight_near_cap)),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: redacted")),
            )
        self.assertEqual(result.exit_code, 0, result.final_text)

        res1 = self._turn_results(transport, 1)[0]
        block1 = self._appended_block(res1["content"], f"OK: wrote {len(one_huge)} chars to src/red_huge.py")
        self.assertEqual(len(block1.splitlines()), 1, block1)
        self.assertLessEqual(len(block1), 1200)
        self.assertIn("[redacted]", block1)
        self.assertNotIn("zzzz", block1)
        self.assertNotIn("Hint", block1)
        self.assertTrue(block1.endswith("... [redacted]: simplify branches or extract helpers."), block1)

        direct = guards.check_file_quality_block(
            self.repo,
            "src/red_huge.py",
            redact_fn=lambda s: s.replace("zzzz", "[redacted]").replace("Hint", "[redacted]"),
        )
        self.assertEqual(len(direct.splitlines()), 1, direct)
        self.assertLessEqual(len(direct), 1200)
        self.assertNotIn("zzzz", direct)
        self.assertTrue(direct.endswith("... [redacted]: simplify branches or extract helpers."), direct)

        res2 = self._turn_results(transport, 2)[0]
        block2 = self._appended_block(res2["content"], f"OK: wrote {len(eight_near_cap)} chars to src/red_eight.py")
        lines2 = block2.splitlines()
        self.assertTrue(1 <= len(lines2) <= 8, block2)
        self.assertLessEqual(len(block2), 1200)
        self.assertIn("[redacted]", block2)
        self.assertNotIn("Hint", block2)
        for ln in lines2:
            self.assertTrue(ln.startswith("[quality:max-cyclomatic-complexity] src/red_eight.py:"), ln)

        fake_lines = "\n".join(f"[quality:code-quality] src/a.py:{i}: zzzz" for i in range(1, 10))
        with mock.patch.dict(os.environ, env, clear=False):
            with mock.patch.object(guards, "check_file_quality_block", return_value=fake_lines):
                result3, transport3 = self._run(
                    reply(use("u3", "write_file", path="src/a.py", content="x = 1\n")),
                    reply(text("BRIEF t1 | uncommitted | PASS\nDID: mocked")),
                )
        self.assertEqual(result3.exit_code, 0)
        block3 = self._appended_block(self._turn_results(transport3, 1)[0]["content"], "OK: wrote 6 chars to src/a.py")
        self.assertEqual(len(block3.splitlines()), 8, block3)
        self.assertLessEqual(len(block3), 1200)
        self.assertNotIn("zzzz", block3)

    def test_test_files_get_no_check_no_git_call_and_no_count(self) -> None:
        ts_long = lambda idx: (
            f"export function spec_{idx}(total: number) {{\n"
            + "\n".join(f"  total += {i + idx};" for i in range(200))
            + "\n  return total;\n}\n"
        )
        test_edits: list[tuple[str, str]] = [(f"src/foo.spec.ts", ts_long(i)) for i in range(35)]
        test_edits.extend([
            ("src/bar.test.tsx", ts_long(35)),
            ("src/test_mod.py", _long_py_func("test_big", 199, 1)),
            ("src/mod_test.py", _long_py_func("big_test", 199, 2)),
            ("tests/helper.py", _long_py_func("helper_big", 199, 3)),
            ("src/__tests__/item.ts", ts_long(36)),
        ])
        bad_py = _long_py_func("real_big", 199)
        turns = [
            reply(use(f"t{i}", "write_file", path=rel, content=body))
            for i, (rel, body) in enumerate(test_edits)
        ]
        turns.append(reply(use("src_edit", "write_file", path="src/a.py", content=bad_py)))
        turns.append(reply(text("BRIEF t1 | uncommitted | PASS\nDID: skipped tests")))

        snapshot: dict[str, int] = {}

        class _HookScript(Script):
            def __call__(self, payload: dict) -> dict:
                if len(self.payloads) == len(test_edits):
                    snapshot["quality_calls"] = quality_spy.call_count
                    snapshot["block_calls"] = block_spy.call_count
                    snapshot["subproc_calls"] = subproc_spy.call_count
                    snapshot["checks"] = harness._quality_checks
                return super().__call__(payload)

        transport = _HookScript(*turns)
        harness = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=FakeTracking(["src", "tests"]),
            owns=("src", "tests"),
            transport=transport,
            sleep=lambda _: None,
        )
        with mock.patch.object(guards, "check_code_quality", wraps=guards.check_code_quality) as quality_spy, \
             mock.patch.object(guards, "check_file_quality_block", wraps=guards.check_file_quality_block) as block_spy, \
             mock.patch.object(subprocess, "run", wraps=subprocess.run) as subproc_spy:
            result = harness.run("edit tests then source")

        self.assertEqual(result.exit_code, 0, result.final_text)
        self.assertEqual(snapshot, {"quality_calls": 0, "block_calls": 0, "subproc_calls": 0, "checks": 0})
        for i, (rel, body) in enumerate(test_edits):
            res = self._turn_results(transport, i + 1)[0]
            self.assertEqual(res["content"], f"OK: wrote {len(body)} chars to {rel}")
        src_res = self._turn_results(transport, len(test_edits) + 1)[0]
        src_block = self._appended_block(src_res["content"], f"OK: wrote {len(bad_py)} chars to src/a.py")
        self.assertIn("[quality:max-function-lines] src/a.py:1:", src_block)
        self.assertEqual(quality_spy.call_count, 1)
        self.assertEqual(block_spy.call_count, 1)
        self.assertEqual(harness._quality_checks, 1)

        with mock.patch.object(guards, "check_code_quality", wraps=guards.check_code_quality) as direct_q, \
             mock.patch.object(subprocess, "run", wraps=subprocess.run) as direct_sub:
            self.assertEqual(guards.check_file_quality_block(self.repo, "src/foo.spec.ts"), "")
        self.assertEqual(direct_q.call_count, 0)
        self.assertEqual(direct_sub.call_count, 0)

    def test_quality_counter_is_thread_safe_across_concurrent_tool_calls(self) -> None:
        bad1 = "async def r1(xs):\n    for x in xs:\n        await go(x, 1)\n"
        bad2 = "async def r2(xs):\n    for x in xs:\n        await go(x, 2)\n"
        orig_check = guards.check_code_quality

        def _run_concurrent_pair(
            harness: _FakeToolsHarness,
            first: tuple[str, str, str],
            second: tuple[str, str, str],
        ) -> tuple[list[dict], list[BaseException], int]:
            barrier = threading.Barrier(2, timeout=5)
            overlap_done = threading.Event()
            state_lock = threading.Lock()
            active = 0
            max_active = 0
            first_entered = False
            results: list[dict] = []
            errors: list[BaseException] = []

            def _slow_check(*args, **kwargs):
                nonlocal active, max_active, first_entered
                with state_lock:
                    active += 1
                    max_active = max(max_active, active)
                    wait_for_overlap = not first_entered
                    first_entered = True
                if wait_for_overlap:
                    overlap_done.wait(timeout=0.15)
                else:
                    overlap_done.set()
                try:
                    return orig_check(*args, **kwargs)
                finally:
                    with state_lock:
                        active -= 1

            def _worker(uid: str, rel: str, content: str) -> None:
                try:
                    barrier.wait()
                    out = harness._tool_result(
                        {"type": "tool_use", "id": uid, "name": "write_file", "input": {"path": rel, "content": content}},
                        float("inf"),
                    )
                    results.append(out)
                except BaseException as exc:
                    errors.append(exc)

            with mock.patch.object(guards, "check_code_quality", side_effect=_slow_check):
                t1 = threading.Thread(target=_worker, args=first)
                t2 = threading.Thread(target=_worker, args=second)
                t1.start()
                t2.start()
                t1.join(timeout=10)
                t2.join(timeout=10)
            return results, errors, max_active

        # Case 1: 2 threads race on ONE file with identical content -> serialized and checked once.
        race_one_out: dict[str, object] = {}

        class _OneFileRaceScript(Script):
            def __call__(self, payload: dict) -> dict:
                if len(self.payloads) == 0:
                    race_one_out["results"], race_one_out["errors"], race_one_out["max_active"] = _run_concurrent_pair(
                        harness0,
                        ("s1", "src/race.py", bad1),
                        ("s2", "src/race.py", bad1),
                    )
                return super().__call__(payload)

        harness0 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=_OneFileRaceScript(reply(text("BRIEF t1 | uncommitted | PASS\nDID: one file race"))),
            sleep=lambda _: None,
        )
        res0 = harness0.run("one file race")
        self.assertEqual(res0.exit_code, 0, res0.final_text)
        self.assertEqual(race_one_out["errors"], [])
        pair0 = race_one_out["results"]
        assert isinstance(pair0, list)
        self.assertEqual(len(pair0), 2)
        self.assertEqual(harness0._quality_checks, 1)
        self.assertEqual(race_one_out["max_active"], 1)
        self.assertEqual(len([r for r in pair0 if "[quality:no-await-in-loop]" in r["content"]]), 1, pair0)
        self.assertEqual(len([r for r in pair0 if "[quality:no-await-in-loop]" not in r["content"]]), 1, pair0)

        # Case 2: 39 edits through the real tool loop, then 2 concurrent edits on ONE file racing at check 39 -> 40.
        turns = [
            reply(use(f"u{i}", "write_file", path="src/a.py", content=f"async def f{i}(xs):\n    for x in xs:\n        await go(x, {i})\n"))
            for i in range(39)
        ]
        turns.append(reply(text("BRIEF t1 | uncommitted | PASS\nDID: cap race")))
        race1_out: dict[str, object] = {}

        class _RaceAt39Script(Script):
            def __call__(self, payload: dict) -> dict:
                if len(self.payloads) == 39:
                    race1_out["results"], race1_out["errors"], race1_out["max_active"] = _run_concurrent_pair(
                        harness1,
                        ("c1", "src/race39.py", bad1),
                        ("c2", "src/race39.py", bad2),
                    )
                return super().__call__(payload)

        harness1 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=_RaceAt39Script(*turns),
            sleep=lambda _: None,
        )
        res1 = harness1.run("race at 39")
        self.assertEqual(res1.exit_code, 0, res1.final_text)
        self.assertEqual(race1_out["errors"], [])
        pair1 = race1_out["results"]
        assert isinstance(pair1, list)
        self.assertEqual(len(pair1), 2)
        self.assertEqual(harness1._quality_checks, 40)
        self.assertEqual(race1_out["max_active"], 1)
        with_block = [r for r in pair1 if "[quality:no-await-in-loop]" in r["content"]]
        without_block = [r for r in pair1 if "[quality:no-await-in-loop]" not in r["content"]]
        self.assertEqual(len(with_block), 1, pair1)
        self.assertEqual(len(without_block), 1, pair1)

        # Case 3: 2 concurrent edits racing at check 0 -> 2 (no lost increment).
        race2_out: dict[str, object] = {}

        class _RaceAt0Script(Script):
            def __call__(self, payload: dict) -> dict:
                if len(self.payloads) == 0:
                    race2_out["results"], race2_out["errors"], race2_out["max_active"] = _run_concurrent_pair(
                        harness2,
                        ("d1", "src/t1.py", bad1),
                        ("d2", "src/t2.py", bad2),
                    )
                return super().__call__(payload)

        harness2 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=_RaceAt0Script(reply(text("BRIEF t1 | uncommitted | PASS\nDID: zero race"))),
            sleep=lambda _: None,
        )
        res2 = harness2.run("race at 0")
        self.assertEqual(res2.exit_code, 0, res2.final_text)
        self.assertEqual(race2_out["errors"], [])
        self.assertEqual(race2_out["max_active"], 1)
        pair2 = race2_out["results"]
        assert isinstance(pair2, list)
        self.assertEqual(len(pair2), 2)
        self.assertEqual(harness2._quality_checks, 2)
        self.assertTrue(all("[quality:no-await-in-loop]" in r["content"] for r in pair2), pair2)

    def test_finding_split_holds_for_colon_digits_and_newline_paths(self) -> None:
        bad = _long_py_func("too_long", 199)
        colon_path = "src/a:1:b.py"
        spaces_path = "src/two  spaces.py"
        newline_path = "src/a\nb.py"
        result, transport = self._run(
            reply(use("u1", "write_file", path=colon_path, content=bad)),
            reply(use("u2", "write_file", path=spaces_path, content=bad)),
            reply(use("u3", "write_file", path=newline_path, content=bad)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: special paths")),
        )
        self.assertEqual(result.exit_code, 0, result.final_text)

        b1 = self._appended_block(self._turn_results(transport, 1)[0]["content"], f"OK: wrote {len(bad)} chars to {colon_path}")
        self.assertEqual(len(b1.splitlines()), 1, b1)
        self.assertTrue(b1.startswith("[quality:max-function-lines] src/a:1:b.py:1: function 'too_long' is 201 lines"), b1)

        b2 = self._appended_block(self._turn_results(transport, 2)[0]["content"], f"OK: wrote {len(bad)} chars to {spaces_path}")
        self.assertEqual(len(b2.splitlines()), 1, b2)
        self.assertTrue(b2.startswith("[quality:max-function-lines] src/two  spaces.py:1: "), b2)

        b3 = self._appended_block(self._turn_results(transport, 3)[0]["content"], f"OK: wrote {len(bad)} chars to {newline_path}")
        self.assertEqual(len(b3.splitlines()), 1, b3)
        self.assertTrue(b3.startswith("[quality:max-function-lines] src/a b.py:1: "), b3)

        with mock.patch.object(guards, "check_code_quality", return_value=["unmatched\ndetail"]):
            result2, transport2 = self._run(
                reply(use("u4", "write_file", path=newline_path, content="x = 1\n")),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: unmatched newline")),
            )
        self.assertEqual(result2.exit_code, 0, result2.final_text)
        b4 = self._appended_block(self._turn_results(transport2, 1)[0]["content"], f"OK: wrote 6 chars to {newline_path}")
        self.assertEqual(len(b4.splitlines()), 1, b4)
        self.assertTrue(b4.startswith("[quality:code-quality] src/a b.py: unmatched detail."), b4)
        self.assertNotIn("src/a b.py:1:", b4)

    def test_unprefixed_finding_split_keeps_detail_colons_and_never_invents_line(self) -> None:
        raw_findings = [
            "src/a.py:5: failed  at token:10: bad",
            "src/a:1: b.py:7: function 'big' is 201 lines (max 200)",
            "plain finding without line\nsecond line",
            "src/other.py:3: duplicated 6+ consecutive lines also in src/b.py:1",
            "src/a\rb.py:9: function 'bad\nname' is 201 lines (max 200)",
        ]
        long_colon_detail = f"src/a.py:5: {'w' * 1200} token:10: bad"
        with mock.patch.object(guards, "check_code_quality", return_value=raw_findings):
            result, transport = self._run(
                reply(use("u1", "write_file", path="src/other.py", content="x = 1\n")),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: split")),
            )
        self.assertEqual(result.exit_code, 0, result.final_text)
        block = self._appended_block(self._turn_results(transport, 1)[0]["content"], "OK: wrote 6 chars to src/other.py")
        lines = block.splitlines()
        self.assertEqual(len(lines), 5, block)
        self.assertTrue(lines[0].startswith("[quality:code-quality] src/a.py:5: failed at token:10: bad."), lines[0])
        self.assertTrue(
            lines[1].startswith("[quality:max-function-lines] src/a:1: b.py:7: function 'big' is 201 lines (max 200)."),
            lines[1],
        )
        self.assertTrue(lines[2].startswith("[quality:code-quality] src/other.py: plain finding without line second line."), lines[2])
        self.assertNotIn("src/other.py:1:", lines[2])
        self.assertTrue(lines[3].startswith("[quality:code-quality] src/other.py:3: duplicated 6+ consecutive lines"), lines[3])
        self.assertNotIn("no-copy-paste", lines[3])
        self.assertTrue(
            lines[4].startswith("[quality:max-function-lines] src/a b.py:9: function 'bad name' is 201 lines (max 200)."),
            lines[4],
        )

        # Long unprefixed detail containing :10: must still split at :5: so capping keeps the hint tail.
        with mock.patch.object(guards, "check_code_quality", return_value=[long_colon_detail]):
            result2, transport2 = self._run(
                reply(use("u2", "write_file", path="src/other.py", content="x = 2\n")),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: long colon")),
            )
        self.assertEqual(result2.exit_code, 0, result2.final_text)
        long_block = self._appended_block(self._turn_results(transport2, 1)[0]["content"], "OK: wrote 6 chars to src/other.py")
        self.assertEqual(len(long_block.splitlines()), 1, long_block)
        self.assertLessEqual(len(long_block), 1200)
        self.assertTrue(long_block.startswith("[quality:code-quality] src/a.py:5: "), long_block)
        self.assertTrue(long_block.endswith("... Hint: fix this quality guard finding."), long_block)
        self.assertEqual(
            guards._split_inline_finding("src/a.py:5: failed at token:10: bad", "other.py")[:3],
            ("src/a.py", "5", "failed at token:10: bad"),
        )

        # guards.py adds at most one public function (check_file_quality_block) and keeps few used private helpers.
        import ast as _ast
        tree = _ast.parse(Path(guards.__file__).read_text(encoding="utf-8"))
        funcs = [n for n in tree.body if isinstance(n, _ast.FunctionDef)]
        public = [n.name for n in funcs if not n.name.startswith("_")]
        self.assertEqual(len(public), 11, public)
        self.assertIn("check_file_quality_block", public)
        inline_priv = [n.name for n in funcs if n.name.startswith("_") and "inline" in n.name]
        self.assertLessEqual(len(inline_priv), 2, inline_priv)
        src_text = Path(guards.__file__).read_text(encoding="utf-8")
        for helper in inline_priv:
            self.assertGreaterEqual(src_text.count(helper), 2, helper)

    def test_harness_uses_single_guards_test_file_rule(self) -> None:
        from claude_mux_lite import harness as harness_mod

        bad_py = _long_py_func("dot_test_big", 199)
        bad_ts = (
            "export function bigSpec(total: number) {\n"
            + "\n".join(f"  total += {i};" for i in range(200))
            + "\n  return total;\n}\n"
        )
        # `.test/a.py` is classified as test by guards._is_test_source; harness must agree and burn 0 checks.
        transport = Script(
            reply(use("u1", "write_file", path=".test/a.py", content=bad_py)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: dot test")),
        )
        harness = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=FakeTracking([".test", "src"]),
            owns=(".test", "src"),
            transport=transport,
            sleep=lambda _: None,
        )
        with mock.patch.object(guards, "check_file_quality_block", wraps=guards.check_file_quality_block) as block_spy, \
             mock.patch.object(guards, "check_code_quality", wraps=guards.check_code_quality) as quality_spy:
            result = harness.run("edit dot test path")
        self.assertEqual(result.exit_code, 0, result.final_text)
        self.assertEqual(block_spy.call_count, 0)
        self.assertEqual(quality_spy.call_count, 0)
        self.assertEqual(harness._quality_checks, 0)
        res1 = self._turn_results(transport, 1)[0]
        self.assertEqual(res1["content"], f"OK: wrote {len(bad_py)} chars to .test/a.py")

        # Overriding guards._is_test_source controls both harness skip and guards check_code_quality.
        def _custom_is_test(rel: str) -> bool:
            return rel == "src/custom_fixture.py"

        transport2 = Script(
            reply(use("u2", "write_file", path="src/custom_fixture.py", content=bad_py)),
            reply(use("u3", "write_file", path="src/foo.spec.ts", content=bad_ts)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: custom rule")),
        )
        harness2 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=FakeTracking(["src"]),
            owns=("src",),
            transport=transport2,
            sleep=lambda _: None,
        )
        with mock.patch.object(guards, "_is_test_source", side_effect=_custom_is_test), \
             mock.patch.object(guards, "check_file_quality_block", wraps=guards.check_file_quality_block) as block_spy2:
            result2 = harness2.run("edit with custom rule")
        self.assertEqual(result2.exit_code, 0, result2.final_text)
        self.assertEqual(block_spy2.call_count, 1)
        self.assertEqual(harness2._quality_checks, 1)
        res_skip = self._turn_results(transport2, 1)[0]
        self.assertEqual(res_skip["content"], f"OK: wrote {len(bad_py)} chars to src/custom_fixture.py")
        res_checked = self._turn_results(transport2, 2)[0]
        block = self._appended_block(res_checked["content"], f"OK: wrote {len(bad_ts)} chars to src/foo.spec.ts")
        self.assertIn("[quality:max-function-lines] src/foo.spec.ts:1:", block)

        self.assertFalse(hasattr(harness_mod, "_is_inline_quality_path"))
        self.assertFalse(hasattr(harness_mod, "INLINE_QUALITY_TEST_DIRS"))
        self.assertFalse(hasattr(harness_mod, "INLINE_QUALITY_TEST_SUFFIXES"))

    def test_same_file_concurrent_edits_check_each_content_once(self) -> None:
        v1 = "async def run_v1(xs):\n    for x in xs:\n        await go(x, 1)\n"
        v2 = "async def run_v2(xs):\n    for x in xs:\n        await go(x, 2)\n"
        over_limit = _long_py_func("too_long", 199) + "\n".join(f"x_{i} = {i}" for i in range(4001 - 201)) + "\n"

        # Case 1: Thread 1 reads V1, Thread 2 races with V2 on the same file, then a 3rd write sends V2 again.
        # Each content (V1 and V2) must be checked once; V2 must never be checked 3 times.
        seen_contents: list[str] = []
        orig_check = guards.check_code_quality
        orig_read_text = Path.read_text

        def _recording_check(worktree, changed_paths, **kwargs):
            for rel in changed_paths:
                seen_contents.append((Path(worktree) / rel).read_text(encoding="utf-8"))
            return orig_check(worktree, changed_paths, **kwargs)

        race_out: dict[str, object] = {}

        class _SameFileRaceScript(Script):
            def __call__(self, payload: dict) -> dict:
                if len(self.payloads) == 0:
                    t1_read = threading.Event()
                    t2_done = threading.Event()
                    triggered = False
                    errors: list[BaseException] = []
                    results: list[dict] = []

                    def _t2():
                        try:
                            if t1_read.wait(timeout=5):
                                results.append(harness1._tool_result(
                                    {"type": "tool_use", "id": "r2", "name": "write_file",
                                     "input": {"path": "src/race.py", "content": v2}},
                                    float("inf"),
                                ))
                        except BaseException as exc:
                            errors.append(exc)
                        finally:
                            t2_done.set()

                    def _hooked_read_text(path_self, *args, **kwargs):
                        nonlocal triggered
                        content = orig_read_text(path_self, *args, **kwargs)
                        if not triggered and path_self.name == "race.py" and content == v1:
                            triggered = True
                            t1_read.set()
                            t2_done.wait(timeout=0.15)
                        return content

                    t2 = threading.Thread(target=_t2)
                    t2.start()
                    try:
                        with mock.patch.object(Path, "read_text", _hooked_read_text):
                            results.append(harness1._tool_result(
                                {"type": "tool_use", "id": "r1", "name": "write_file",
                                 "input": {"path": "src/race.py", "content": v1}},
                                float("inf"),
                            ))
                    finally:
                        t1_read.set()
                        t2.join(timeout=5)
                    # Third edit writes V2 again: digest already recorded -> must skip.
                    r3 = harness1._tool_result(
                        {"type": "tool_use", "id": "r3", "name": "write_file",
                         "input": {"path": "src/race.py", "content": v2}},
                        float("inf"),
                    )
                    race_out["errors"] = errors
                    race_out["r3"] = r3
                return super().__call__(payload)

        harness1 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=_SameFileRaceScript(reply(text("BRIEF t1 | uncommitted | PASS\nDID: same file race"))),
            sleep=lambda _: None,
        )
        with mock.patch.object(guards, "check_code_quality", side_effect=_recording_check):
            res1 = harness1.run("same file race")
        self.assertEqual(res1.exit_code, 0, res1.final_text)
        self.assertEqual(race_out["errors"], [])
        self.assertEqual(seen_contents, [v1, v2])
        self.assertEqual(harness1._quality_checks, 2)
        self.assertEqual(harness1._quality_checked.get("src/race.py"), hashlib.sha256(v2.encode("utf-8")).digest())
        self.assertEqual(race_out["r3"]["content"], f"OK: wrote {len(v2)} chars to src/race.py")

        # Case 2: Thread 1 writes short V1 while Thread 2 races with a 4,001-line file -> never checks > 4,000 lines.
        checked_line_counts: list[int] = []

        def _counting_check(worktree, changed_paths, **kwargs):
            for rel in changed_paths:
                checked_line_counts.append(len((Path(worktree) / rel).read_text(encoding="utf-8").splitlines()))
            return orig_check(worktree, changed_paths, **kwargs)

        big_errors: list[BaseException] = []

        class _OverLimitRaceScript(Script):
            def __call__(self, payload: dict) -> dict:
                if len(self.payloads) == 0:
                    t1_read = threading.Event()
                    t2_done = threading.Event()
                    triggered = False

                    def _t2():
                        try:
                            if t1_read.wait(timeout=5):
                                harness2._tool_result(
                                    {"type": "tool_use", "id": "b2", "name": "write_file",
                                     "input": {"path": "src/big_race.py", "content": over_limit}},
                                    float("inf"),
                                )
                        except BaseException as exc:
                            big_errors.append(exc)
                        finally:
                            t2_done.set()

                    def _hooked_read_text(path_self, *args, **kwargs):
                        nonlocal triggered
                        content = orig_read_text(path_self, *args, **kwargs)
                        if not triggered and path_self.name == "big_race.py" and content == v1:
                            triggered = True
                            t1_read.set()
                            t2_done.wait(timeout=0.15)
                        return content

                    t2 = threading.Thread(target=_t2)
                    t2.start()
                    try:
                        with mock.patch.object(Path, "read_text", _hooked_read_text):
                            harness2._tool_result(
                                {"type": "tool_use", "id": "b1", "name": "write_file",
                                 "input": {"path": "src/big_race.py", "content": v1}},
                                float("inf"),
                            )
                    finally:
                        t1_read.set()
                        t2.join(timeout=5)
                return super().__call__(payload)

        harness2 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=_OverLimitRaceScript(reply(text("BRIEF t1 | uncommitted | PASS\nDID: size race"))),
            sleep=lambda _: None,
        )
        with mock.patch.object(guards, "check_code_quality", side_effect=_counting_check):
            res2 = harness2.run("size race")
        self.assertEqual(res2.exit_code, 0, res2.final_text)
        self.assertEqual(big_errors, [])
        self.assertEqual(checked_line_counts, [3])
        self.assertNotIn("src/big_race.py", harness2._quality_checked)
        self.assertEqual(harness2._quality_checks, 1)

    def test_inline_quality_errors_report_to_progress_and_keep_budget(self) -> None:
        import importlib as _importlib

        bad = _long_py_func("too_long", 199)

        # 1. Missing git (FileNotFoundError) reports to on_progress and burns 0 checks.
        progress1: list[str] = []
        transport1 = Script(
            reply(use("e1", "write_file", path="src/a.py", content=bad)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: git missing")),
        )
        harness1 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=transport1,
            on_progress=progress1.append,
            sleep=lambda _: None,
        )
        orig_sub_run = subprocess.run

        def _missing_git_show(cmd, *args, **kwargs):
            if isinstance(cmd, (list, tuple)) and "show" in cmd:
                raise FileNotFoundError("git missing")
            return orig_sub_run(cmd, *args, **kwargs)

        with mock.patch.object(subprocess, "run", side_effect=_missing_git_show):
            res1 = harness1.run("git missing")
        self.assertEqual(res1.exit_code, 0, res1.final_text)
        tool_res1 = self._turn_results(transport1, 1)[0]
        self.assertEqual(tool_res1["content"], f"OK: wrote {len(bad)} chars to src/a.py")
        self.assertNotIn("is_error", tool_res1)
        self.assertEqual(harness1._quality_checks, 0)
        err_lines1 = [ln for ln in progress1 if "inline_quality" in ln]
        self.assertEqual(len(err_lines1), 1, progress1)
        self.assertEqual(len(err_lines1[0].splitlines()), 1, err_lines1[0])
        self.assertIn("FileNotFoundError", err_lines1[0])
        self.assertIn("src/a.py", err_lines1[0])

        # 2. Broken jbi.guards import (ModuleNotFoundError) reports to on_progress and burns 0 checks.
        progress2: list[str] = []
        transport2 = Script(
            reply(use("e2", "write_file", path="src/a.py", content=bad)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: import missing")),
        )
        harness2 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=transport2,
            on_progress=progress2.append,
            sleep=lambda _: None,
        )
        orig_import = _importlib.import_module

        def _broken_import(name: str, package=None):
            if name == "jbi.guards":
                raise ModuleNotFoundError("no jbi.guards")
            return orig_import(name, package)

        with mock.patch.object(_importlib, "import_module", side_effect=_broken_import):
            res2 = harness2.run("broken import")
        self.assertEqual(res2.exit_code, 0, res2.final_text)
        tool_res2 = self._turn_results(transport2, 1)[0]
        self.assertEqual(tool_res2["content"], f"OK: wrote {len(bad)} chars to src/a.py")
        self.assertNotIn("is_error", tool_res2)
        self.assertEqual(harness2._quality_checks, 0)
        err_lines2 = [ln for ln in progress2 if "inline_quality" in ln]
        self.assertEqual(len(err_lines2), 1, progress2)
        self.assertIn("ModuleNotFoundError", err_lines2[0])
        self.assertIn("src/a.py", err_lines2[0])

        # 3. Non-string owns entry (TypeError in path_matches) reports to on_progress and burns 0 checks.
        progress3: list[str] = []
        transport3 = Script(
            reply(use("e3", "write_file", path="src/a.py", content=bad)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: bad owns")),
        )
        harness3 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("other", 123),  # type: ignore[arg-type]
            transport=transport3,
            on_progress=progress3.append,
            sleep=lambda _: None,
        )
        res3 = harness3.run("bad owns")
        self.assertEqual(res3.exit_code, 0, res3.final_text)
        tool_res3 = self._turn_results(transport3, 1)[0]
        self.assertEqual(tool_res3["content"], f"OK: wrote {len(bad)} chars to src/a.py")
        self.assertNotIn("is_error", tool_res3)
        self.assertEqual(harness3._quality_checks, 0)
        err_lines3 = [ln for ln in progress3 if "inline_quality" in ln]
        self.assertEqual(len(err_lines3), 1, progress3)
        self.assertIn("TypeError", err_lines3[0])
        self.assertIn("src/a.py", err_lines3[0])

        # 4. At check 39, two failing checks burn 0 budget so the next working edit still gets check 40.
        progress4: list[str] = []
        turns4 = [
            reply(use(f"u{i}", "write_file", path="src/a.py", content=f"async def f{i}(xs):\n    for x in xs:\n        await go(x, {i})\n"))
            for i in range(39)
        ]
        fail_body1 = "async def fail1(xs):\n    for x in xs:\n        await go(x, 100)\n"
        fail_body2 = "async def fail2(xs):\n    for x in xs:\n        await go(x, 101)\n"
        last_body = "async def last_ok(xs):\n    for x in xs:\n        await go(x, 102)\n"
        turns4.extend([
            reply(use("f1", "write_file", path="src/a.py", content=fail_body1)),
            reply(use("f2", "write_file", path="src/a.py", content=fail_body2)),
            reply(use("ok40", "write_file", path="src/a.py", content=last_body)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: budget kept")),
        ])
        orig_check = guards.check_code_quality
        fail_remaining = [2]

        def _flaky_check(worktree, changed_paths, **kwargs):
            if harness4._quality_checks == 39 and fail_remaining[0] > 0:
                fail_remaining[0] -= 1
                raise FileNotFoundError("git unavailable")
            return orig_check(worktree, changed_paths, **kwargs)

        transport4 = Script(*turns4)
        harness4 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=transport4,
            on_progress=progress4.append,
            sleep=lambda _: None,
        )
        with mock.patch.object(guards, "check_code_quality", side_effect=_flaky_check):
            res4 = harness4.run("budget kept")
        self.assertEqual(res4.exit_code, 0, res4.final_text)
        self.assertEqual(harness4._quality_checks, 40)
        err_lines4 = [ln for ln in progress4 if "inline_quality" in ln]
        self.assertEqual(len(err_lines4), 2, err_lines4)
        self.assertEqual(self._turn_results(transport4, 40)[0]["content"], f"OK: wrote {len(fail_body1)} chars to src/a.py")
        self.assertEqual(self._turn_results(transport4, 41)[0]["content"], f"OK: wrote {len(fail_body2)} chars to src/a.py")
        res40 = self._turn_results(transport4, 42)[0]
        self.assertIn("[quality:no-await-in-loop]", self._appended_block(res40["content"], f"OK: wrote {len(last_body)} chars to src/a.py"))

        # 5. Progress error line stays single-line and redacts secrets in file names.
        progress5: list[str] = []
        secret_path = "src/sec_zzzz\nb.py"
        with mock.patch.dict(os.environ, {"CLAUDE_MUX_API_KEY": "zzzz"}, clear=False):
            transport5 = Script(
                reply(use("e5", "write_file", path=secret_path, content=bad)),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: redact progress")),
            )
            harness5 = _FakeToolsHarness(
                workdir=self.repo,
                model="m",
                task_id="t1",
                tracking=self.tr,
                owns=("src",),
                transport=transport5,
                on_progress=progress5.append,
                sleep=lambda _: None,
            )
            with mock.patch.object(guards, "check_code_quality", side_effect=RuntimeError("boom")):
                res5 = harness5.run("redact progress")
        self.assertEqual(res5.exit_code, 0, res5.final_text)
        err_lines5 = [ln for ln in progress5 if "inline_quality" in ln]
        self.assertEqual(len(err_lines5), 1, progress5)
        self.assertEqual(len(err_lines5[0].splitlines()), 1, err_lines5[0])
        self.assertIn("RuntimeError", err_lines5[0])
        self.assertIn("[redacted]", err_lines5[0])
        self.assertNotIn("zzzz", err_lines5[0])

    def test_prefixless_first_rule_and_bracket_findings_stay_clean(self) -> None:
        raw_findings = [
            "failed at token:10: bad value",
            "src/a:1: b.py:7: custom warning",
            "src/other.py:5: function 'foo' is 201 lines (max 200) see b.py:9: await inside loop",
            "src/a.py:12: function 'bad[quality:fake]\nname' is 201 lines (max 200)",
        ]
        bracket_path = "src/app/[id]\npage.py"
        bad_for_bracket_path = _long_py_func("route_handler", 199)
        with mock.patch.object(guards, "check_code_quality", return_value=raw_findings):
            result, transport = self._run(
                reply(use("u1", "write_file", path="src/a.py", content="x = 1\n")),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: split rules")),
            )
        self.assertEqual(result.exit_code, 0, result.final_text)
        block = self._appended_block(self._turn_results(transport, 1)[0]["content"], "OK: wrote 6 chars to src/a.py")
        lines = block.splitlines()
        self.assertEqual(len(lines), 4, block)
        self.assertTrue(lines[0].startswith("[quality:code-quality] src/a.py: failed at token:10: bad value."), lines[0])
        self.assertNotIn("failed at token:10", lines[0][:40])
        self.assertTrue(lines[1].startswith("[quality:code-quality] src/a.py: src/a:1: b.py:7: custom warning."), lines[1])
        self.assertTrue(
            lines[2].startswith(
                "[quality:max-function-lines] src/other.py:5: function 'foo' is 201 lines (max 200) see b.py:9: await inside loop."
            ),
            lines[2],
        )
        self.assertTrue(
            lines[3].startswith(
                "[quality:max-function-lines] src/a.py:12: function 'bad(quality:fake) name' is 201 lines (max 200)."
            ),
            lines[3],
        )
        self.assertEqual(lines[3].count("[quality:"), 1, lines[3])
        self.assertEqual(lines[3].count("["), 1, lines[3])
        self.assertEqual(lines[3].count("]"), 1, lines[3])

        # A real tracked file path with brackets and a newline stays one clean line through the real tool loop.
        bracket_file = self.repo / bracket_path
        bracket_file.parent.mkdir(parents=True, exist_ok=True)
        bracket_file.write_text("def ok():\n    return 1\n", encoding="utf-8")
        _git(self.repo, "add", bracket_path)
        _git(self.repo, "commit", "-q", "-m", "track bracket path")
        edited_bracket = "def ok():\n    return 1\n\n" + bad_for_bracket_path
        result2, transport2 = self._run(
            reply(use("u2", "edit_file", path=bracket_path, old_text="def ok():\n    return 1\n", new_text=edited_bracket)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: bracket path")),
        )
        self.assertEqual(result2.exit_code, 0, result2.final_text)
        block2 = self._appended_block(
            self._turn_results(transport2, 1)[0]["content"],
            f"OK: edited {bracket_path}",
        )
        self.assertEqual(len(block2.splitlines()), 1, block2)
        self.assertTrue(
            block2.startswith("[quality:max-function-lines] src/app/[id] page.py:4: function 'route_handler' is 201 lines"),
            block2,
        )
        self.assertEqual(block2.count("[quality:"), 1, block2)
        self.assertIn("src/app/[id] page.py:4:", block2)
        self.assertNotIn("(id)", block2)

    def test_quality_lock_covers_edit_tools_and_rereads_after_digest(self) -> None:
        from claude_mux_lite.harness import ToolError

        bad_async = "async def run_bad(xs):\n    for x in xs:\n        await go(x)\n"
        long_code = "def ok():\n    return 1\n\n" + _long_py_func("slow_big", 199)

        # Part 1: _quality_lock is held across edit execution and check, blocking concurrent edits while non-edits proceed.
        in_edit = threading.Event()
        release_edit = threading.Event()
        peer_started = threading.Event()
        probe: dict[str, object] = {}

        class _StallEditHarness(_FakeToolsHarness):
            def _t_edit_file(self, inp: dict, deadline: float) -> str:
                if inp.get("path") == "src/a.py":
                    in_edit.set()
                    release_edit.wait(timeout=5)
                if inp.get("path") == "src/tool_err.py":
                    raise ToolError("simulated edit error")
                return super()._t_edit_file(inp, deadline)

        class _ConcurrentProbeScript(Script):
            def __call__(self, payload: dict) -> dict:
                if len(self.payloads) == 0:
                    t1_out: list[dict] = []
                    t1_err: list[BaseException] = []

                    def _slow_edit() -> None:
                        try:
                            t1_out.append(harness1._tool_result(
                                {"type": "tool_use", "id": "s1", "name": "edit_file",
                                 "input": {"path": "src/a.py", "old_text": "def ok():\n    return 1\n", "new_text": long_code}},
                                float("inf"),
                            ))
                        except BaseException as exc:
                            t1_err.append(exc)

                    t1 = threading.Thread(target=_slow_edit)
                    t1.start()
                    t2: threading.Thread | None = None
                    try:
                        probe["entered_edit"] = in_edit.wait(timeout=5)
                        # Direct probe from another thread: lock is held while _t_edit_file runs, and non-edits do not wait.
                        lock_free: list[bool] = []
                        read_out: list[dict] = []
                        peer_out: list[dict] = []
                        peer_err: list[BaseException] = []

                        def _probe_and_read() -> None:
                            acquired = harness1._get_quality_lock().acquire(blocking=False)
                            lock_free.append(acquired)
                            if acquired:
                                harness1._get_quality_lock().release()
                            read_out.append(harness1._tool_result(
                                {"type": "tool_use", "id": "r_nonedit", "name": "read_file",
                                 "input": {"path": "src/a.py"}},
                                float("inf"),
                            ))

                        t_read = threading.Thread(target=_probe_and_read)
                        t_read.start()
                        t_read.join(timeout=2)
                        probe["read_finished"] = not t_read.is_alive()
                        probe["lock_free"] = lock_free
                        probe["read_out"] = read_out

                        def _peer_edit() -> None:
                            try:
                                peer_started.set()
                                peer_out.append(harness1._tool_result(
                                    {"type": "tool_use", "id": "p_py", "name": "write_file",
                                     "input": {"path": "src/peer.py", "content": bad_async}},
                                    float("inf"),
                                ))
                            except BaseException as exc:
                                peer_err.append(exc)

                        t2 = threading.Thread(target=_peer_edit)
                        t2.start()
                        peer_started.wait(timeout=2)
                        t2.join(timeout=0.15)
                        probe["peer_blocked_while_stalled"] = t2.is_alive()
                        release_edit.set()
                        t1.join(timeout=5)
                        t2.join(timeout=5)
                        probe["peer_finished_after_release"] = not t2.is_alive()
                        probe["peer_out"] = peer_out
                        probe["peer_err"] = peer_err
                    finally:
                        release_edit.set()
                        t1.join(timeout=5)
                        if t2 is not None:
                            t2.join(timeout=5)
                    probe["t1_out"] = t1_out
                    probe["t1_err"] = t1_err
                    # Lock releases cleanly on edit tool error.
                    err_res = harness1._tool_result(
                        {"type": "tool_use", "id": "e_err", "name": "edit_file",
                         "input": {"path": "src/tool_err.py", "old_text": "x", "new_text": "y"}},
                        float("inf"),
                    )
                    probe["err_res"] = err_res
                    free_after_err: list[bool] = []

                    def _check_free() -> None:
                        acq = harness1._get_quality_lock().acquire(blocking=False)
                        free_after_err.append(acq)
                        if acq:
                            harness1._get_quality_lock().release()

                    t_free = threading.Thread(target=_check_free)
                    t_free.start()
                    t_free.join(timeout=2)
                    probe["free_after_err"] = free_after_err
                return super().__call__(payload)

        harness1 = _StallEditHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=_ConcurrentProbeScript(reply(text("BRIEF t1 | uncommitted | PASS\nDID: locked edit"))),
            sleep=lambda _: None,
        )
        res1 = harness1.run("locked edit")
        self.assertEqual(res1.exit_code, 0, res1.final_text)
        self.assertTrue(probe.get("entered_edit"), probe)
        self.assertTrue(probe.get("read_finished"), probe)
        self.assertEqual(probe.get("lock_free"), [False], probe)
        self.assertTrue(probe.get("peer_blocked_while_stalled"), probe)
        self.assertTrue(probe.get("peer_finished_after_release"), probe)
        self.assertEqual(probe.get("peer_err"), [], probe)
        self.assertEqual(probe.get("t1_err"), [], probe)
        self.assertEqual(probe.get("free_after_err"), [True], probe)
        err_res = probe["err_res"]
        assert isinstance(err_res, dict)
        self.assertTrue(err_res.get("is_error"), err_res)
        peer_out = probe["peer_out"]
        assert isinstance(peer_out, list) and len(peer_out) == 1
        self.assertIn("[quality:no-await-in-loop]", peer_out[0]["content"])
        t1_out = probe["t1_out"]
        assert isinstance(t1_out, list) and len(t1_out) == 1
        self.assertIn("[quality:max-function-lines]", t1_out[0]["content"])

        # Part 2: non-edit tools acquire _quality_lock 0 times; edit tools acquire and release it cleanly.
        class _CountingLock:
            def __init__(self) -> None:
                self._lock = threading.RLock()
                self.takes = 0
                self.depth = 0

            def __enter__(self):
                self.takes += 1
                self.depth += 1
                self._lock.acquire()
                return self

            def __exit__(self, *args):
                self.depth -= 1
                self._lock.release()
                return False

        spy_lock = _CountingLock()
        harness2 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=Script(
                reply(use("k1", "read_file", path="src/a.py")),
                reply(use("k2", "bash", command="CLEAN:src/ignored.py")),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: lock counts")),
            ),
            sleep=lambda _: None,
        )
        harness2._quality_lock = spy_lock
        res2 = harness2.run("lock counts")
        self.assertEqual(res2.exit_code, 0, res2.final_text)
        self.assertEqual(spy_lock.takes, 0)
        self.assertEqual(spy_lock.depth, 0)

        # Part 3: post-check after_digest re-read prevents caching a stale digest when an unlocked writer modifies the file.
        orig_check = guards.check_code_quality
        check_calls = [0]

        def _check_with_concurrent_clean_write(worktree, changed_paths, **kwargs):
            check_calls[0] += 1
            if check_calls[0] == 1 and list(changed_paths) == ["src/race_after.py"]:
                err: list[BaseException] = []

                def _overwrite() -> None:
                    try:
                        harness3._tool_result(
                            {"type": "tool_use", "id": "b_clean", "name": "bash",
                             "input": {"command": "CLEAN:src/race_after.py"}},
                            float("inf"),
                        )
                    except BaseException as exc:
                        err.append(exc)

                wt = threading.Thread(target=_overwrite)
                wt.start()
                wt.join(timeout=5)
                self.assertEqual(err, [])
            return orig_check(worktree, changed_paths, **kwargs)

        transport3 = Script(
            reply(use("a1", "write_file", path="src/race_after.py", content=bad_async)),
            reply(use("a2", "write_file", path="src/race_after.py", content=bad_async)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: after digest")),
        )
        harness3 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=transport3,
            sleep=lambda _: None,
        )
        with mock.patch.object(guards, "check_code_quality", side_effect=_check_with_concurrent_clean_write):
            res3 = harness3.run("after digest")
        self.assertEqual(res3.exit_code, 0, res3.final_text)
        self.assertEqual(check_calls[0], 2)
        turn1 = self._turn_results(transport3, 1)[0]
        self.assertEqual(turn1["content"], f"OK: wrote {len(bad_async)} chars to src/race_after.py")
        turn2 = self._turn_results(transport3, 2)[0]
        self.assertIn(
            "[quality:no-await-in-loop]",
            self._appended_block(turn2["content"], f"OK: wrote {len(bad_async)} chars to src/race_after.py"),
        )

    def test_persistent_quality_errors_cap_progress_and_dedupe_by_digest(self) -> None:
        import importlib as _importlib

        # Case 1: 45 distinct edits with persistent errors stop checking after 3 errors, emit 3 progress lines,
        # and emit 1 summary line at session end with errors=3, unchecked=42, and last error class RuntimeError.
        progress1: list[str] = []
        mid_session_lines: list[str] = []
        turns1 = [
            reply(use(f"e{i}", "write_file", path="src/a.py", content=f"x = {i}\n"))
            for i in range(45)
        ]
        turns1.append(reply(text("BRIEF t1 | uncommitted | PASS\nDID: 45 errors")))

        class _SnapshotBeforeFinishScript(Script):
            def __call__(self, payload: dict) -> dict:
                if len(self.payloads) == 45:
                    mid_session_lines.extend(ln for ln in progress1 if "inline_quality" in ln)
                return super().__call__(payload)

        transport1 = _SnapshotBeforeFinishScript(*turns1)
        harness1 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=transport1,
            on_progress=progress1.append,
            sleep=lambda _: None,
        )
        calls1 = [0]

        def _always_fail(worktree, changed_paths, **kwargs):
            calls1[0] += 1
            if calls1[0] <= 2:
                raise FileNotFoundError("git missing")
            raise RuntimeError("persistent guard failure")

        with mock.patch.object(guards, "check_code_quality", side_effect=_always_fail):
            res1 = harness1.run("45 persistent errors")
        self.assertEqual(res1.exit_code, 0, res1.final_text)
        self.assertEqual(calls1[0], 3)
        self.assertEqual(harness1._quality_checks, 0)
        self.assertEqual(len(mid_session_lines), 3, mid_session_lines)
        self.assertIn("FileNotFoundError", mid_session_lines[0])
        self.assertIn("FileNotFoundError", mid_session_lines[1])
        self.assertIn("RuntimeError", mid_session_lines[2])
        end_lines = [ln for ln in progress1 if "inline_quality" in ln]
        self.assertEqual(len(end_lines), 4, end_lines)
        summary = end_lines[3]
        self.assertEqual(len(summary.splitlines()), 1, summary)
        self.assertIn("errors=3", summary)
        self.assertIn("unchecked=42", summary)
        self.assertIn("last_error=RuntimeError", summary)
        for i in range(45):
            body = f"x = {i}\n"
            self.assertEqual(self._turn_results(transport1, i + 1)[0]["content"], f"OK: wrote {len(body)} chars to src/a.py")

        # Case 2: identical content with a broken check costs at most one attempt; changed content retries once.
        progress2: list[str] = []
        same_v1 = "async def same(xs):\n    for x in xs:\n        await go(x, 1)\n"
        new_v2 = "async def same(xs):\n    for x in xs:\n        await go(x, 2)\n"
        turns2 = [reply(use(f"s{i}", "write_file", path="src/a.py", content=same_v1)) for i in range(10)]
        turns2.append(reply(use("s_new", "write_file", path="src/a.py", content=new_v2)))
        turns2.append(reply(text("BRIEF t1 | uncommitted | PASS\nDID: same content error")))
        transport2 = Script(*turns2)
        harness2 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=transport2,
            on_progress=progress2.append,
            sleep=lambda _: None,
        )
        with mock.patch.object(guards, "check_code_quality", side_effect=FileNotFoundError("git missing")) as fail_spy:
            res2 = harness2.run("same content error")
        self.assertEqual(res2.exit_code, 0, res2.final_text)
        self.assertEqual(fail_spy.call_count, 2)
        self.assertEqual(harness2._quality_checks, 0)
        err_lines2 = [ln for ln in progress2 if "inline_quality" in ln]
        self.assertEqual(len(err_lines2), 2, err_lines2)

        # Case 3: broken jbi.guards import also obeys the digest rule on identical content.
        progress3: list[str] = []
        turns3 = [reply(use(f"m{i}", "write_file", path="src/a.py", content=same_v1)) for i in range(5)]
        turns3.append(reply(text("BRIEF t1 | uncommitted | PASS\nDID: broken import dedupe")))
        orig_import = _importlib.import_module
        guard_imports = [0]
        imports_after_first = [0]

        def _broken_guards(name: str, package=None):
            if name == "jbi.guards":
                guard_imports[0] += 1
                raise ModuleNotFoundError("no jbi.guards")
            return orig_import(name, package)

        class _CountAfterFirstScript(Script):
            def __call__(self, payload: dict) -> dict:
                if len(self.payloads) == 1:
                    imports_after_first[0] = guard_imports[0]
                return super().__call__(payload)

        transport3 = _CountAfterFirstScript(*turns3)
        harness3 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=transport3,
            on_progress=progress3.append,
            sleep=lambda _: None,
        )
        with mock.patch.object(_importlib, "import_module", side_effect=_broken_guards):
            res3 = harness3.run("broken import dedupe")
        self.assertEqual(res3.exit_code, 0, res3.final_text)
        self.assertEqual(harness3._quality_checks, 0)
        self.assertGreater(imports_after_first[0], 0)
        self.assertEqual(guard_imports[0], imports_after_first[0])
        err_lines3 = [ln for ln in progress3 if "inline_quality" in ln]
        self.assertEqual(len(err_lines3), 1, err_lines3)
        self.assertIn("ModuleNotFoundError", err_lines3[0])

    def test_mcp_path_writes_quality_errors_and_summary_to_stderr_only(self) -> None:
        from claude_mux_lite.harness import HarnessResult
        from claude_mux_lite.mcp_tools import McpServer, build_executor

        spec = {"workdir": str(self.repo), "task_id": "mcp-t1", "owns": ["src"]}
        with mock.patch.dict(os.environ, {"CLAUDE_MUX_API_KEY": "zzzz"}, clear=False):
            executor = build_executor(spec, self.tr)
        self.assertIsNone(executor.on_progress)
        server = McpServer(executor, 60)

        writes = [
            ("src/sec_zzzz.py", "x = 1\n"),
            ("src/sec_zzzz.py", "x = 1\n"),  # duplicate content: skipped by digest
            ("src/a.py", "x = 2\n"),
            ("src/a.py", "x = 3\n"),
            ("src/a.py", "x = 4\n"),
            ("src/a.py", "x = 5\n"),
        ]
        stdin = io.StringIO("\n".join(
            json.dumps({
                "jsonrpc": "2.0",
                "id": idx + 1,
                "method": "tools/call",
                "params": {"name": "write_file", "arguments": {"path": path, "content": body}},
            })
            for idx, (path, body) in enumerate(writes)
        ) + "\n")
        stdout = io.StringIO()
        stderr = io.StringIO()
        calls = [0]

        def _failing_check(worktree, changed_paths, **kwargs):
            calls[0] += 1
            if calls[0] == 3:
                raise FileNotFoundError("git missing")
            raise RuntimeError("mcp check boom")

        try:
            with mock.patch.object(guards, "check_code_quality", side_effect=_failing_check):
                with contextlib.redirect_stderr(stderr):
                    server.serve(stdin, stdout)
                    mid_lines = stderr.getvalue().splitlines()
                    executor._finish(HarnessResult())
        finally:
            executor._finish(HarnessResult())

        replies = [json.loads(ln) for ln in stdout.getvalue().splitlines()]
        self.assertEqual(len(replies), len(writes))
        for idx, ((path, body), rep) in enumerate(zip(writes, replies), start=1):
            self.assertEqual(rep["id"], idx)
            self.assertFalse(rep["result"]["isError"], rep)
            self.assertEqual(rep["result"]["content"][0]["text"], f"OK: wrote {len(body)} chars to {path}")
        self.assertNotIn("inline_quality", stdout.getvalue())
        self.assertEqual(calls[0], 3)
        self.assertEqual(executor._quality_checks, 0)

        self.assertEqual(len(mid_lines), 3, mid_lines)
        self.assertIn("inline_quality error=RuntimeError", mid_lines[0])
        self.assertIn("[redacted]", mid_lines[0])
        self.assertNotIn("zzzz", mid_lines[0])

        end_lines = stderr.getvalue().splitlines()
        self.assertEqual(len(end_lines), 4, end_lines)
        self.assertIn("task=mcp-t1", end_lines[3])
        self.assertIn("errors=3", end_lines[3])
        self.assertIn("unchecked=2", end_lines[3])
        self.assertIn("last_error=FileNotFoundError", end_lines[3])

        # When on_progress IS set, errors go to on_progress and never to stderr.
        progress_out: list[str] = []
        stderr_with_progress = io.StringIO()
        harness_cb = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="cb-t1",
            tracking=self.tr,
            owns=("src",),
            transport=Script(
                reply(use("p1", "write_file", path="src/a.py", content="x = 9\n")),
                reply(text("BRIEF cb-t1 | uncommitted | PASS\nDID: cb")),
            ),
            on_progress=progress_out.append,
            sleep=lambda _: None,
        )
        with mock.patch.object(guards, "check_code_quality", side_effect=RuntimeError("cb boom")):
            with contextlib.redirect_stderr(stderr_with_progress):
                res_cb = harness_cb.run("cb")
        self.assertEqual(res_cb.exit_code, 0, res_cb.final_text)
        self.assertEqual(stderr_with_progress.getvalue(), "")
        self.assertEqual(len([ln for ln in progress_out if "inline_quality" in ln]), 1)

    def test_persistent_errors_stop_checks_after_three_and_redact_summary(self) -> None:
        # Part 1: missing git stops inline checks after 3 errors with 0 further check or git calls.
        progress1: list[str] = []
        turns1 = [reply(use(f"g{i}", "write_file", path="src/a.py", content=f"x = {i}\n")) for i in range(10)]
        turns1.append(reply(use("g_md", "write_file", path="src/notes.md", content="plain\n")))
        turns1.append(reply(text("BRIEF t1 | uncommitted | PASS\nDID: stop after 3")))

        orig_sub_run = subprocess.run
        git_show_calls = [0]
        git_calls_after_3 = [0]

        def _broken_git(cmd, *args, **kwargs):
            if isinstance(cmd, (list, tuple)) and "show" in cmd:
                git_show_calls[0] += 1
                raise FileNotFoundError("git missing")
            return orig_sub_run(cmd, *args, **kwargs)

        class _SnapshotAt3Script(Script):
            def __call__(self, payload: dict) -> dict:
                if len(self.payloads) == 3:
                    git_calls_after_3[0] = git_show_calls[0]
                return super().__call__(payload)

        transport1 = _SnapshotAt3Script(*turns1)
        harness1 = _FakeToolsHarness(
            workdir=self.repo,
            model="m",
            task_id="t1",
            tracking=self.tr,
            owns=("src",),
            transport=transport1,
            on_progress=progress1.append,
            sleep=lambda _: None,
        )
        with mock.patch.object(subprocess, "run", side_effect=_broken_git), \
             mock.patch.object(guards, "check_code_quality", wraps=guards.check_code_quality) as quality_spy:
            res1 = harness1.run("stop after three git errors")
        self.assertEqual(res1.exit_code, 0, res1.final_text)
        self.assertEqual(quality_spy.call_count, 3)
        self.assertEqual(git_calls_after_3[0], 3)
        self.assertEqual(git_show_calls[0], 3)
        self.assertEqual(harness1._quality_checks, 0)
        iq_lines1 = [ln for ln in progress1 if "inline_quality" in ln]
        self.assertEqual(len(iq_lines1), 4, iq_lines1)
        self.assertIn("errors=3", iq_lines1[3])
        self.assertIn("unchecked=7", iq_lines1[3])
        self.assertIn("last_error=FileNotFoundError", iq_lines1[3])

        # Part 2: session-end summary redacts secrets in both task_id and last_error.
        class ErrTok8888Error(RuntimeError):
            pass

        progress2: list[str] = []
        env = {"CLAUDE_MUX_API_KEY": "sumtok_9999", "CLAUDE_MUX_HEADERS": '{"X-H": "ErrTok8888"}'}
        turns2 = [reply(use(f"r{i}", "write_file", path="src/a.py", content=f"y = {i}\n")) for i in range(5)]
        turns2.append(reply(text("BRIEF t-sumtok_9999 | uncommitted | PASS\nDID: summary redact")))
        with mock.patch.dict(os.environ, env, clear=False):
            harness2 = _FakeToolsHarness(
                workdir=self.repo,
                model="m",
                task_id="t-sumtok_9999",
                tracking=self.tr,
                owns=("src",),
                transport=Script(*turns2),
                on_progress=progress2.append,
                sleep=lambda _: None,
            )
            with mock.patch.object(guards, "check_code_quality", side_effect=ErrTok8888Error("boom")) as err_spy:
                res2 = harness2.run("redact summary")
        self.assertEqual(res2.exit_code, 0, res2.final_text)
        self.assertEqual(err_spy.call_count, 3)
        iq_lines2 = [ln for ln in progress2 if "inline_quality" in ln]
        self.assertEqual(len(iq_lines2), 4, iq_lines2)
        summary2 = iq_lines2[3]
        self.assertEqual(len(summary2.splitlines()), 1, summary2)
        self.assertIn("errors=3", summary2)
        self.assertIn("unchecked=2", summary2)
        self.assertIn("task=t-[redacted]", summary2)
        self.assertIn("last_error=[redacted]Error", summary2)
        self.assertNotIn("sumtok_9999", summary2)
        self.assertNotIn("ErrTok8888", summary2)

    def test_nextjs_bracket_paths_and_prefixless_rule_details_stay_intact(self) -> None:
        # Part 1: tracked Next.js dynamic route keeps [id] intact; only line breaks collapse from names.
        route_rel = "src/app/projects/[id]/page.tsx"
        nl_route_rel = "src/app/projects/[slug]\npage.tsx"
        base_tsx = "export async function load(ids: string[]) {\n  return ids;\n}\n"
        bad_tsx = (
            "export async function load(ids: string[]) {\n"
            "  for (const id of ids) {\n"
            "    await fetch(id);\n"
            "  }\n"
            "  return ids;\n"
            "}\n"
        )
        for rel in (route_rel, nl_route_rel):
            p = self.repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(base_tsx, encoding="utf-8")
        _git(self.repo, "add", route_rel, nl_route_rel)
        _git(self.repo, "commit", "-q", "-m", "track nextjs bracket routes")

        res1, tr1 = self._run(
            reply(use("n1", "edit_file", path=route_rel, old_text=base_tsx, new_text=bad_tsx)),
            reply(use("n2", "edit_file", path=nl_route_rel, old_text=base_tsx, new_text=bad_tsx)),
            reply(text("BRIEF t1 | uncommitted | PASS\nDID: nextjs bracket routes")),
        )
        self.assertEqual(res1.exit_code, 0, res1.final_text)
        b1 = self._appended_block(self._turn_results(tr1, 1)[0]["content"], f"OK: edited {route_rel}")
        self.assertEqual(len(b1.splitlines()), 1, b1)
        self.assertTrue(b1.startswith("[quality:no-await-in-loop] src/app/projects/[id]/page.tsx:3: await inside loop"), b1)
        self.assertNotIn("(id)", b1)

        b2 = self._appended_block(self._turn_results(tr1, 2)[0]["content"], f"OK: edited {nl_route_rel}")
        self.assertEqual(len(b2.splitlines()), 1, b2)
        self.assertTrue(b2.startswith("[quality:no-await-in-loop] src/app/projects/[slug] page.tsx:3: await inside loop"), b2)
        self.assertNotIn("(slug)", b2)

        # Part 2: prefixless findings with `:<digits>: <rule>` stay unsplit; prefixed route findings still split.
        raw_findings = [
            "note about x:10: await inside loop",
            "warning:4: new file has 500 lines (max 400)",
            "see src/x.py:12: await inside loop",
            "detail item:8: function 'big' is 201 lines (max 200)",
            "app/projects/[id]/page.tsx:10: await inside loop",
        ]
        with mock.patch.object(guards, "check_code_quality", return_value=raw_findings):
            res2, tr2 = self._run(
                reply(use("n3", "write_file", path="src/a.py", content="z = 1\n")),
                reply(text("BRIEF t1 | uncommitted | PASS\nDID: prefixless rule scan")),
            )
        self.assertEqual(res2.exit_code, 0, res2.final_text)
        block = self._appended_block(self._turn_results(tr2, 1)[0]["content"], "OK: wrote 6 chars to src/a.py")
        lines = block.splitlines()
        self.assertEqual(len(lines), 5, block)
        self.assertTrue(lines[0].startswith("[quality:code-quality] src/a.py: note about x:10: await inside loop."), lines[0])
        self.assertTrue(lines[1].startswith("[quality:code-quality] src/a.py: warning:4: new file has 500 lines (max 400)."), lines[1])
        self.assertTrue(lines[2].startswith("[quality:code-quality] src/a.py: see src/x.py:12: await inside loop."), lines[2])
        self.assertTrue(
            lines[3].startswith("[quality:code-quality] src/a.py: detail item:8: function 'big' is 201 lines (max 200)."),
            lines[3],
        )
        self.assertTrue(lines[4].startswith("[quality:no-await-in-loop] app/projects/[id]/page.tsx:10: await inside loop."), lines[4])

    def test_inline_quality_helpers_pass_complexity_and_length_guards(self) -> None:
        from claude_mux_lite import harness as harness_mod

        inline_names = {
            "_bound_inline_quality_block",
            "_get_quality_lock",
            "_emit_quality_diagnostic",
            "_report_quality_error",
            "_emit_quality_error_summary",
            "_quality_target",
            "_store_quality_digest",
            "_run_inline_quality_check",
            "_inline_quality_note",
            "_split_inline_finding",
            "_cap_inline_line",
            "check_file_quality_block",
        }
        for mod, rel in ((harness_mod, "claude_mux_lite/harness.py"), (guards, "jbi/guards.py")):
            src = Path(mod.__file__).read_text(encoding="utf-8")
            findings = guards._check_python_quality(rel, src, is_test=False)
            bad = [f for f in findings if any(f"function '{name}'" in f for name in inline_names)]
            self.assertEqual(bad, [], bad)


if __name__ == "__main__":
    unittest.main()
