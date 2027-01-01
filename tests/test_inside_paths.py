"""The host reads and writes no file outside a worktree through a folder that an agent replaced with a link (2026-12-31)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import __main__ as lite
from jbi import briefs, guards, models, rigor, services, site_census, tool_fence, worktrees as wt
from tests.test_host_env import HEAP, SECRET, write
from tests.test_runtime import RunFixture, task

BLOCK = "[\n<<<<<<< ours\n  \"a\",\n=======\n  \"b\",\n>>>>>>> theirs\n]\n"
FIXER = """#!/usr/bin/env python3
import os, pathlib, sys, time
name = pathlib.Path(sys.argv[0]).name
top = pathlib.Path({tree!r})
with open(top / "calls.txt", "a") as f: f.write(name + " " + " ".join(sys.argv[2:]) + "\\n")
(top / (name + ".env")).write_text(repr((os.environ.get("ACME_API_KEY"), os.environ.get("NODE_OPTIONS"))))
if sys.argv[1] == "--stdin-filepath":
    sys.stdout.write(sys.stdin.read().replace("; ", ";\\n")); sys.exit()
for arg in sys.argv[2:]:
    p = pathlib.Path(arg); p.write_text(p.read_text() + "// " + name + "\\n")
{extra}
"""


class Paths(unittest.TestCase):
    def setUp(self):
        self.top = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.tree, self.host, self.deps = self.top / "tree", self.top / "host", self.top / "deps"
        write(self.host, {"a.ts": "const host = 1;\n", "a.json": BLOCK})
        write(self.tree, {"README": "base\n"})
        wt.init_repo(self.tree)
        wt.commit_all(self.tree, "base")
        self.tools()
        self.enterContext(mock.patch.dict(os.environ, {"ACME_API_KEY": SECRET, "NODE_OPTIONS": HEAP}))

    def tools(self, **extra):
        for name in ("eslint", "prettier"):
            write(self.deps, {f"node_modules/.bin/{name}": FIXER.format(tree=str(self.tree), extra=extra.get(name, ""))})
            (self.deps / "node_modules/.bin" / name).chmod(0o755)

    def swap(self, folder, target=None):
        shutil.rmtree(self.tree / folder)
        (self.tree / folder).symlink_to(target or self.host)

    def calls(self):
        return (self.tree / "calls.txt").read_text() if (self.tree / "calls.txt").exists() else ""

    def fix(self, *paths, **kw):
        self.lines = []
        return guards.autofix_worktree_edits(self.tree, paths, source_root=self.deps, log=self.lines.append, **kw)

    def no_read_of_the_host(self):
        real = Path.read_bytes

        def read(path):
            self.assertTrue(wt.inside(self.tree, path), f"the host read {path}")
            return real(path)
        return mock.patch.object(Path, "read_bytes", read)

    def host_is_untouched(self):
        self.assertEqual({p.name: p.read_text() for p in self.host.iterdir()}, {"a.ts": "const host = 1;\n", "a.json": BLOCK})


class Autofix(Paths):
    def test_a_folder_that_became_a_link_is_not_formatted(self):
        write(self.tree, {"src/a.ts": "const a = 1;\n"})
        self.swap("src")
        with self.no_read_of_the_host():
            self.assertEqual(self.fix("src/a.ts", "../host/a.ts"), [])
        self.host_is_untouched()
        self.assertEqual(self.calls(), "")

    def swap_when(self, name):
        """Replace the folder at the search for the tool `name`: after the first check, before the tool."""
        real = guards._find_autofix_bin

        def find(*args, **kw):
            if args[2] == name:
                self.swap("src")
            return real(*args, **kw)
        return mock.patch.object(guards, "_find_autofix_bin", find)

    def test_the_check_is_after_the_first_look_at_the_files(self):
        write(self.tree, {"src/a.ts": "const a = 1;\n"})
        with self.swap_when("prettier"):
            self.assertEqual(self.fix("src/a.ts"), [])
        self.host_is_untouched()
        self.assertEqual(self.calls(), "")

    def test_a_link_that_appears_during_the_lint_stops_the_formatter(self):
        swap = f"import shutil; t = {str(self.tree / 'src')!r}; os.chdir('/'); shutil.rmtree(t); os.symlink({str(self.host)!r}, t)"
        for end in ("", "; sys.exit(3)"):              # an abort puts the old text back, but never through the link
            with self.subTest(end):
                (self.tree / "src").unlink(missing_ok=True) if (self.tree / "src").is_symlink() else None
                write(self.tree, {"src/a.ts": "const a = 1;\n"})
                self.tools(eslint=swap + end)
                self.assertEqual(self.fix("src/a.ts"), [])
                self.host_is_untouched()
        self.assertNotIn("prettier", self.calls())

    def test_a_usual_file_and_a_link_inside_the_repository_are_formatted(self):
        write(self.tree, {"src/a.ts": "const a = 1;\n", "near-real/b.ts": "const b = 1;\n"})
        (self.tree / "near").symlink_to("near-real")
        self.assertEqual(self.fix("src/a.ts", "near/b.ts"), ["near/b.ts", "src/a.ts"])
        self.assertEqual((self.tree / "src/a.ts").read_text(), "const a = 1;\n// eslint\n// prettier\n")
        self.assertEqual(self.lines, [])

    def test_the_lint_gets_the_heap_and_no_variable_of_jbi(self):
        write(self.tree, {"a.ts": "const a = 1;\n"})
        self.fix("a.ts")
        self.assertEqual((self.tree / "eslint.env").read_text(), repr((None, HEAP)))
        self.assertEqual((self.tree / "prettier.env").read_text(), repr((None, None)))

    def test_a_lint_that_does_not_finish_gives_one_line_and_keeps_the_text(self):
        for extra, want in (("time.sleep(30)", "eslint passed its limit of 1 s"), ("os.abort()", "eslint stopped with exit -6"),
                            (f"print({SECRET!r}); sys.exit(2)", "eslint stopped with exit 2")):
            with self.subTest(extra):
                write(self.tree, {"a.ts": "const a = 1;\n"})
                self.tools(eslint=extra)
                self.assertEqual(self.fix("a.ts", eslint_timeout=1), ["a.ts"])
                self.assertEqual((self.tree / "a.ts").read_text(), "const a = 1;\n// prettier\n")
                self.assertEqual(len(self.lines), 1)
                self.assertIn(want, self.lines[0])
                self.assertNotIn(SECRET, self.lines[0])

    def test_a_lint_with_findings_is_a_usual_end(self):
        write(self.tree, {"a.ts": "const a = 1;\n"})
        self.tools(eslint="sys.exit(1)", prettier="sys.exit(2)")
        self.fix("a.ts")
        self.assertEqual((self.tree / "a.ts").read_text(), "const a = 1;\n// eslint\n// prettier\n")
        self.assertEqual(self.lines, [])

    def test_a_tool_that_cannot_start_gives_one_line(self):
        write(self.tree, {"a.ts": "const a = 1;\n"})
        (self.deps / "node_modules/.bin/eslint").write_text("#!/no/such/program\n")
        self.fix("a.ts")
        self.assertEqual(self.lines, ["host autofix: eslint did not start (FileNotFoundError); the task continues without it"])

    def test_the_limit_of_the_lint_is_90_seconds(self):
        write(self.tree, {"a.ts": "const a = 1;\n"})
        with mock.patch.object(guards.tool_fence, "run", wraps=guards.tool_fence.run) as run:
            self.fix("a.ts")
        limits = {Path(c.args[0][0]).name: c.kwargs.get("timeout") for c in run.call_args_list}
        self.assertEqual((limits["eslint"], limits["prettier"]), (90, 30))


class UndoReformatting(Paths):
    def setUp(self):
        super().setUp()
        tail = "".join(f"const t{i} = {i};\n" for i in range(9))
        self.old = "".join(f"const a{i} = {i}; const b{i} = {i};\n" for i in range(60)) + tail
        write(self.tree, {"src/a.ts": self.old})
        wt.commit_all(self.tree, "old")
        self.base = wt.head(self.tree)
        self.new = self.old.replace("; ", ";\n") + "const added = 1;\n"
        write(self.tree, {"src/a.ts": self.new})

    def undo(self):
        return guards.undo_reformatting(self.tree, self.base, source_root=self.deps)

    def outside(self):
        """The host file has the content of the agent, so only the check of the path can stop the tool."""
        self.far = self.top / "far"
        write(self.far, {"a.ts": self.new})
        return self.far / "a.ts"

    def test_a_usual_file_is_restored(self):
        self.assertEqual(self.undo(), ["src/a.ts"])
        self.assertEqual((self.tree / "src/a.ts").read_text(), self.old + "const added = 1;\n")

    def test_a_link_in_place_of_the_folder_is_refused(self):
        far, real = self.outside(), wt.git

        def git(root, *args, **kw):         # git itself does not follow the link, so the swap comes after its answer
            out = real(root, *args, **kw)
            if args[:2] == ("diff", "--numstat"):
                self.swap("src", self.far)
            return out
        with mock.patch.object(wt, "git", git):
            self.assertEqual(self.undo(), [])
        self.assertEqual(far.read_text(), self.new)
        self.assertEqual(self.calls(), "")

    def test_a_link_that_appears_before_the_write_is_refused(self):
        far, real, count = self.outside(), guards._format_text, []

        def fmt(*args):
            count.append(1)
            if len(count) == 3:
                self.swap("src", self.far)
            return real(*args)
        with mock.patch.object(guards, "_format_text", fmt):
            self.assertEqual(self.undo(), [])
        self.assertEqual(far.read_text(), self.new)


class OtherReaders(Paths):
    def link(self):
        write(self.tree, {"conf/a.json": "[]\n"})
        wt.commit_all(self.tree, "conf")
        self.swap("conf")

    def test_conflict_markers_of_the_host_are_not_read(self):
        self.link()
        self.assertEqual(wt.has_conflict_markers(self.tree, ["conf/a.json", "../host/a.json"]), [])
        write(self.tree, {"real/a.json": BLOCK})
        (self.tree / "near").symlink_to("real")
        self.assertEqual(wt.has_conflict_markers(self.tree, ["real/a.json", "near/a.json"]), ["real/a.json", "near/a.json"])

    def test_a_conflict_of_the_host_is_not_resolved(self):
        self.link()
        with self.no_read_of_the_host():
            self.assertEqual(wt.resolve_additive_conflicts(self.tree, ["conf/a.json"], ["conf/a.json"]), ([], ["conf/a.json"]))
        self.host_is_untouched()

    def test_a_link_that_appears_during_the_resolution_gets_no_text(self):
        for step in ("_resolve_additive_text", "check_syntax"):
            with self.subTest(step):
                if (self.tree / "conf").is_symlink():
                    (self.tree / "conf").unlink()
                write(self.tree, {"conf/a.json": BLOCK})
                owner = wt if step.startswith("_") else guards
                real = getattr(owner, step)

                def late(*args):
                    out = real(*args)
                    self.swap("conf")
                    return out if owner is wt else "invented error"
                with mock.patch.object(owner, step, late):
                    self.assertEqual(wt.resolve_additive_conflicts(self.tree, ["conf/a.json"], ["conf/a.json"])[1], ["conf/a.json"])
                self.host_is_untouched()

    def test_a_usual_conflict_is_resolved(self):
        write(self.tree, {"conf/a.json": BLOCK})
        self.assertEqual(wt.resolve_additive_conflicts(self.tree, ["conf/a.json"], ["conf/a.json"]), (["conf/a.json"], []))

    def test_a_symlink_loop_is_outside_and_stops_nothing(self):
        (self.tree / "one").symlink_to("two")
        (self.tree / "two").symlink_to("one")
        with mock.patch.object(Path, "resolve", side_effect=RuntimeError("Symlink loop")):      # Python 3.12 and older
            self.assertFalse(wt.inside(self.tree, self.tree / "one"))
        with mock.patch.object(wt, "dirty_paths", lambda _t: ["one", "one/a.ts"]):
            self.assertEqual(guards.validate_worktree_edits(self.tree), [])
        self.assertEqual(self.fix("one", "one/a.ts"), [])
        self.assertEqual(wt.has_conflict_markers(self.tree, ["one", "one/a.json"]), [])

    def test_the_javascript_check_gets_no_variable_of_jbi(self):
        write(self.top, {"bin/node": f"#!/bin/sh\necho \"${{ACME_API_KEY-unset}} $NODE_OPTIONS\" > {self.top}/node.env\n"})
        (self.top / "bin/node").chmod(0o755)
        write(self.tree, {"a.mjs": "const a = 1;\n"})
        with mock.patch.dict(os.environ, {"PATH": f"{self.top}/bin:{os.environ['PATH']}"}):
            self.assertIsNone(guards.check_syntax(self.tree / "a.mjs"))
        self.assertEqual((self.top / "node.env").read_text(), f"unset {HEAP}\n")

    def test_the_receipt_check_of_a_lite_session_reads_no_host_file(self):
        self.link()
        spec = {"workdir": str(self.tree), "quality_base": "HEAD", "owns": ["conf/"], "task_id": "a"}
        with mock.patch.object(wt, "dirty_paths", lambda _t: ["conf/a.json"]):
            self.assertEqual(lite.quality_findings(spec), [])

    def test_a_service_snapshot_holds_no_host_file(self):
        self.link()
        write(self.tree, {"real/b.txt": "b\n"})
        services.snapshot_tree(self.tree, self.top / "snap")
        self.assertTrue((self.top / "snap/real/b.txt").is_file())
        self.assertFalse((self.top / "snap/conf/a.json").exists())

    def test_a_linked_dependency_folder_below_a_link_is_not_copied(self):
        self.link()
        write(self.top, {"host2/node_modules/x.js": "x\n"})
        (self.tree / "pkg").symlink_to(self.top / "host2")
        write(self.tree, {"ok/node_modules/y.js": "y\n"})
        with mock.patch("claude_mux_lite.sandbox.read_deps_record",
                        lambda _s: {"marker_dirs": ["pkg/node_modules", "ok/node_modules"]}):
            services.snapshot_tree(self.tree, self.top / "snap")
        self.assertFalse((self.top / "snap/pkg/node_modules").exists())
        self.assertTrue((self.top / "snap/ok/node_modules/y.js").is_file())

    def test_the_setup_mark_is_not_read_or_written_through_a_link(self):
        (self.tree / ".jbi").symlink_to(self.host)
        write(self.host, {".prepared-key": "key\n"})
        notes = wt.prepare_worktree(self.tree, setup_commands=["true"], cache_key="key")
        self.assertIn("ran setup: true", notes)
        wt.prepare_worktree(self.tree, setup_commands=["true"], cache_key="key-2")
        self.assertEqual((self.host / ".prepared-key").read_text(), "key\n")

    def test_the_timer_list_reads_no_host_file(self):
        write(self.top, {"host2/a.ts": "\n\nsetInterval(x);\n"})
        (self.tree / site_census.BACKEND).mkdir(parents=True)
        (self.tree / site_census.BACKEND / "far").symlink_to(self.top / "host2")
        row = "{ site: 'far/a.ts:1' }"
        self.assertEqual(site_census.refresh(row, self.tree, lambda _r: "setInterval(x);\n"), row)


class HostSteps(RunFixture):
    def setUp(self):
        self.sup = self.make([task("a", owns=["scripts/"])], use_tmux=False)
        self.tree = wt.create_worktree(self.repo, "a", "main", self.sup.run_dir / "worktrees")
        self.host = self.tmp / "host"

    def put(self, files, link=None):
        write(self.tree, files)
        wt.commit_all(self.tree, "work")
        if link:
            shutil.copytree(self.tree / link, self.host)
            shutil.rmtree(self.tree / link)
            (self.tree / link).symlink_to(self.host)

    def test_a_pin_script_behind_a_link_does_not_run(self):
        ran = self.tree / "node_modules/ran.txt"
        ran.parent.mkdir()
        script = f"require('fs').appendFileSync({str(ran)!r}, 'x');\n".replace("require('fs')", "(await import('fs'))")
        self.put({"scripts/lib/ops/refresh-x-pin.mjs": script})
        self.sup._maybe_refresh_derived_pins("a", self.tree)
        self.assertEqual(ran.read_text(), "x")
        self.put({}, link="scripts/lib/ops")
        # The fence hides the host folder, so the record alone cannot show that JBI called the tool.
        with mock.patch.object(tool_fence, "run", side_effect=AssertionError("a tool started")):
            self.sup._maybe_refresh_derived_pins("a", self.tree)
        self.assertEqual(ran.read_text(), "x")

    def test_a_path_behind_a_link_is_reverted_and_not_read(self):
        self.put({"scripts/lib/ops/refresh-x-pin.mjs": "\n", "conf/a.json": "[]\n"}, link="conf")
        seen, answers = [], [[], ["conf/a.json"]]
        with mock.patch.object(wt, "dirty_paths", lambda _t: answers.pop(0) if answers else []), \
             mock.patch.object(guards, "check_syntax", lambda p: seen.append(p)), \
             mock.patch.object(self.sup, "_host_commit_paths", side_effect=AssertionError("no commit")), \
             mock.patch.object(self.sup, "_revert_uncommitted_paths") as revert:
            self.sup._maybe_refresh_derived_pins("a", self.tree)
        self.assertEqual(seen, [])
        revert.assert_called_once_with(self.tree, ["conf/a.json"])

    def test_a_revert_removes_no_host_file(self):
        self.put({"conf/a.json": "[]\n"}, link="conf")
        write(self.host, {"new.txt": "host\n"})
        write(self.tree, {"new.txt": "tree\n"})
        (self.tree / "out").symlink_to(self.host / "new.txt")
        self.sup._revert_uncommitted_paths(self.tree, ["conf/new.txt", "new.txt", "out"])
        self.assertTrue((self.host / "new.txt").is_file())
        self.assertFalse((self.tree / "new.txt").exists() or (self.tree / "out").is_symlink())

    def test_the_tier2_list_of_the_host_is_not_read_or_written(self):
        self.put({"scripts/lib/ci-tier2-paths": "auth\n", "x.expected-indexes.ts": "export const a = 1;\n"})
        self.assertEqual(self.sup._tier2_prefixes(self.tree), ["auth"])
        base = wt.head(self.repo, "main")
        self.assertFalse(self.sup._delta_touches_tier2(self.tree, base))
        self.put({}, link="scripts/lib")
        self.assertIsNone(self.sup._tier2_prefixes(self.tree))
        self.assertTrue(self.sup._delta_touches_tier2(self.tree, base))
        self.assertEqual(self.sup._sync_ci_tier2_expected_indexes("a", self.tree, None), [])
        self.assertEqual((self.host / "ci-tier2-paths").read_text(), "auth\n")

    def test_the_timer_list_behind_a_link_is_not_written(self):
        folder = str(Path(site_census.CENSUS).parent)
        self.put({site_census.CENSUS: "x\n"}, link=folder)
        wt.commit_all(self.tree, "the link is committed, so the tree is clean")
        with mock.patch.object(site_census, "refresh", side_effect=AssertionError("no read")):
            self.assertFalse(self.sup._refresh_scheduled_sites("a", self.tree, None))

    def test_a_conflict_file_behind_a_link_is_not_read(self):
        self.put({"conf/a.txt": BLOCK})
        self.assertEqual(self.sup._unresolved_conflict_files(self.tree), ["conf/a.txt"])
        shutil.copytree(self.tree / "conf", self.host)
        with mock.patch("jbi.supervisor.subprocess.run", return_value=mock.Mock(stdout="conf/a.txt\n")):
            shutil.rmtree(self.tree / "conf")
            (self.tree / "conf").symlink_to(self.host)
            self.assertEqual(self.sup._unresolved_conflict_files(self.tree), [])

    def test_an_architecture_patch_of_the_host_is_not_used(self):
        got = []
        self.sup.hooks.task_merged = lambda _t, _c, patch: got.append(patch)
        write(self.tree, {".jbi/architecture.patch.json": '{"a": 1}'})
        self.sup._merged(mock.Mock(task="a", worktree=self.tree), "1" * 40)
        shutil.copytree(self.tree / ".jbi", self.host)
        shutil.rmtree(self.tree / ".jbi")
        (self.tree / ".jbi").symlink_to(self.host)
        self.sup._merged(mock.Mock(task="a", worktree=self.tree), "2" * 40)
        self.assertEqual(got, [{"a": 1}, None])

    def test_a_lint_that_does_not_finish_is_in_the_log_and_the_task_continues(self):
        deps = self.tmp / "deps"
        write(deps, {"node_modules/.bin/eslint": "#!/bin/sh\nkill -ABRT $$\n"})
        (deps / "node_modules/.bin/eslint").chmod(0o755)
        wt.pin_git_metadata(self.tree, self.repo)
        self.sup._task_lease("a", self.tree)

        def session(tid, stage, _argv, cwd, *_args, **_kw):
            write(cwd, {"scripts/x.ts": "const a = 1;\n"})
            receipt = briefs.receipt_path(self.sup.run_dir, tid, stage, 0)
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(f"BRIEF {tid} | {stage} | PASS\n")
            return mock.Mock(status={"exit_code": 0})
        self.sup.run_session = session
        self.sup._store_lite_spec = mock.Mock(return_value=self.tmp / "spec.json")
        with mock.patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(deps)}):
            ok, detail, _ = self.sup._agent_stage_with_choice(
                self.store.read("/plan/tasks/a"), rigor.Stage("implement", "implement", "Implement"), self.tree, [],
                state=self.store.snapshot()[1], choice=models.Choice("glm", "glm-5-4", "S"))
        self.assertTrue(ok, detail)
        lines = [r["text"] for r in self.store.read("/timeline") if "host autofix: eslint" in r["text"]]
        self.assertEqual(lines, ["a: host autofix: eslint stopped with exit -6 on 1 file(s); the task continues without it"])


if __name__ == "__main__":
    sys.exit(unittest.main())
