"""The host judges a path by its real place, and a lint holds no model slot (review of inside-paths, 2026-12-31)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, guards, models, rigor, supervisor, worktrees as wt
from tests.test_host_env import write
from tests.test_runtime import RunFixture, task

FIXER = """#!/usr/bin/env python3
import pathlib, sys
for arg in sys.argv[2:]:
    p = pathlib.Path(arg); p.write_text(p.read_text() + "// " + pathlib.Path(sys.argv[0]).name + "\\n")
{extra}
"""


class RealPlace(unittest.TestCase):
    def setUp(self):
        self.top = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.tree, self.host, self.deps = self.top / "tree", self.top / "host", self.top / "deps"
        write(self.tree, {"audit/old.ts": "old\n", "README": "x\n"})
        wt.init_repo(self.tree)
        wt.commit_all(self.tree, "base")
        self.tool("eslint")
        self.tool("prettier")

    def tool(self, name, extra=""):
        write(self.deps, {f"node_modules/.bin/{name}": FIXER.format(extra=extra)})
        (self.deps / "node_modules/.bin" / name).chmod(0o755)

    def fix(self, *paths, **kw):
        return guards.autofix_worktree_edits(self.tree, paths, source_root=self.deps, **kw)

    def test_a_brief_names_no_file_outside_the_worktree(self):
        write(self.host, {"exemplars.json": '{"src": ["README"]}', "secret.ts": "x"})
        write(self.tree, {"shared/good.ts": "x", ".jbi/x": "x"})
        (self.tree / "shared/link.ts").symlink_to(self.host / "secret.ts")
        self.assertEqual(briefs.discover_shared_helpers(self.tree, ["src/a.ts"]), ["shared/good.ts"])
        (self.tree / ".jbi/exemplars.json").symlink_to(self.host / "exemplars.json")
        (self.tree / "lib").mkdir()
        (self.tree / "lib/shared").symlink_to(self.host)
        self.assertEqual(briefs.discover_shared_helpers(self.tree, ["src/a.ts"]), ["shared/good.ts"])
        walked, walk = [], Path.rglob
        with mock.patch.object(Path, "rglob", lambda path, *a: walked.append(path.name) or walk(path, *a)):
            briefs.discover_shared_helpers(self.tree, search_dirs=("shared", "lib/shared"))
        self.assertEqual(len(walked), 1, "the host lists no folder outside the worktree")
        (self.tree / ".jbi/exemplars.json").unlink()
        write(self.tree, {".jbi/exemplars.json": '{"src": ["lib/shared/secret.ts", "../host/secret.ts", "README"]}'})
        self.assertEqual(briefs.discover_shared_helpers(self.tree, ["src/a.ts"]), ["exemplar: README", "shared/good.ts"])

    def test_the_line_limit_reads_no_file_outside_the_worktree(self):
        write(self.host, {"long.ts": "x\n" * 9})
        write(self.tree, {"pkg/long.ts": "x\n" * 9})
        (self.tree / "out").symlink_to(self.host)
        (self.tree / "in").symlink_to(self.tree / "pkg")
        got = [supervisor._file_exceeds_line_limit(self.tree, p, 5) for p in (
            "pkg/long.ts", "in/long.ts", "out/long.ts", "../host/long.ts", str(self.host / "long.ts"))]
        self.assertEqual(got, [True, True, False, False, False])

    def test_an_owned_name_does_not_open_an_unowned_or_tracked_file(self):
        write(self.tree, {"audit/new.ts": "new\n", "ro/new.ts": "new\n", "mine/real/new.ts": "new\n"})
        for name, target in (("audit", "../audit"), ("ro", "../ro"), ("fine", "real")):
            (self.tree / "mine" / name).symlink_to(target)
        self.assertEqual(self.fix("mine/audit/old.ts", "mine/audit/new.ts", owns=["mine/"]), [])
        self.assertEqual(self.fix("mine/audit/old.ts", owns=["mine/", "audit/"]), [])           # owned, but in HEAD
        self.assertEqual(self.fix("mine/ro/new.ts", owns=["mine/"], reads=["ro/"]), [])
        self.assertEqual(self.fix("mine/ro/new.ts", reads=["ro/"]), [])
        self.assertEqual([(self.tree / p).read_text() for p in ("audit/old.ts", "audit/new.ts", "ro/new.ts")], ["old\n", "new\n", "new\n"])
        self.assertEqual(self.fix("mine/fine/new.ts", owns=["mine/"]), ["mine/fine/new.ts"])     # a link to an owned folder stays usual

    def test_a_link_out_of_the_worktree_is_not_formatted(self):
        write(self.host, {"a.ts": "host\n"})
        (self.tree / "out").symlink_to(self.host)
        for owns in ([], ["out/"]):
            with mock.patch.object(guards.tool_fence, "run", side_effect=AssertionError("a tool started")):
                self.assertEqual(self.fix("out/a.ts", owns=owns), [])

    def test_a_folder_that_moves_during_the_lint_opens_no_unowned_file(self):
        write(self.tree, {"audit/a.ts": "audit\n", "mine/x/a.ts": "mine\n"})
        self.tool("eslint", f"import os; os.rename('{self.tree}/mine/x', '{self.tree}/mine/y'); os.symlink('../audit', '{self.tree}/mine/x'); sys.exit(2)")
        self.assertEqual(self.fix("mine/x/a.ts", owns=["mine/"]), [])
        self.assertEqual((self.tree / "audit/a.ts").read_text(), "audit\n")


class Slot(RunFixture):
    def test_the_lint_holds_no_model_slot(self):
        sup = self.make([task("a")], use_tmux=False)
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        lease, seen = mock.Mock(), []
        sup._select_with_slot = lambda *a, **k: (models.Choice("glm", "glm-5-4", "S"), lease)

        def session(tid, stage, *a, **k):
            seen.append(("session", lease.release.called))
            write(tree, {"src/a.txt": "x\n"})
            briefs.receipt_path(sup.run_dir, "a", stage, 0).parent.mkdir(parents=True, exist_ok=True)
            briefs.receipt_path(sup.run_dir, "a", stage, 0).write_text(f"BRIEF a | {wt.head(tree, 'HEAD')} | PASS\n")
            return SimpleNamespace(status={"exit_code": 0}, sid="s")
        sup.run_session = session
        with mock.patch.object(guards, "autofix_worktree_edits", lambda *a, **k: seen.append(("lint", lease.release.called)) or []):
            ok, detail, _ = sup._agent_stage(self.store.read("/plan/tasks/a"), rigor.Stage("implement", "implement", "i"), tree, [])
        self.assertTrue(ok, detail)
        self.assertEqual(seen, [("session", False), ("lint", True)])
        self.assertEqual((lease.release.call_count, sup._stage_slots), (1, {}))

    def test_a_stage_with_no_lint_gives_its_slot_back(self):
        sup = self.make([task("a")], use_tmux=False)
        lease = mock.Mock()
        sup._select_with_slot = lambda *a, **k: (models.Choice("glm", "glm-5-4", "S"), lease)
        sup._agent_stage_with_choice = mock.Mock(side_effect=RuntimeError("stop"))
        with self.assertRaises(RuntimeError):
            sup._agent_stage(self.store.read("/plan/tasks/a"), rigor.Stage("review-1", "review", "r"), self.repo, [])
        self.assertEqual((lease.release.call_count, sup._stage_slots), (1, {}))


if __name__ == "__main__":
    sys.exit(unittest.main())
