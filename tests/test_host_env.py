"""A script of the repository and a compiler get no variable of JBI, and no finding quotes a file of the host (2026-12-31)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import guards, worktrees as wt
from tests.test_runtime import RunFixture, task

SECRET = "invented-value-7391"
HEAP = "--max-old-space-size=8192"
BACKEND = "tangram-backend/nest-backend"
SAY = "console.log(`saw key=${process.env.ACME_API_KEY} home=${!!process.env.HOME} heap=${process.env.NODE_OPTIONS}`);\n"
WANT = f"saw key=undefined home=true heap={HEAP}"


def write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


class HostScripts(RunFixture):
    def setUp(self):
        patch = mock.patch.dict(os.environ, {"ACME_API_KEY": SECRET, "NODE_OPTIONS": HEAP})
        patch.start()
        self.addCleanup(patch.stop)
        self.sup = self.make([task("a")], use_tmux=False)
        self.sup._run_registry_tests = lambda *a, **k: (True, [])
        self.tree = wt.create_worktree(self.repo, "a", "main", self.sup.run_dir / "worktrees")

    def checks(self, files):
        write(self.tree, files)
        wt.commit_all(self.tree, "work")
        ok, notes = self.sup._run_host_pre_merge_checks("a", self.tree, "main")
        return ok, "\n".join(notes)

    def test_the_e01_census_sees_no_variable_of_jbi(self):
        ok, notes = self.checks({f"{BACKEND}/src/a.ts": "export const a = 1;\n",
                                 f"{BACKEND}/scripts/e01-census.mjs": SAY + "process.exit(1);\n"})
        self.assertFalse(ok)
        self.assertIn(WANT, notes)

    def test_the_census_repin_sees_no_variable_of_jbi(self):
        out = self.tree / "repin.txt"
        ok, _ = self.checks({f"{BACKEND}/src/platform-direct/native/a.ts": "export const a = 1;\n",
                             f"{BACKEND}/scripts/census-repin/census-repin.cjs":
                                 f"console.log = (t) => require('fs').writeFileSync({str(out)!r}, t);\n" + SAY})
        self.assertTrue(ok)
        self.assertEqual(out.read_text(), WANT)

    def test_the_guard_preflight_sees_only_its_own_variable(self):
        ok, notes = self.checks({"scripts/lib/ci-guard-preflight.sh":
                                 'echo "saw key=${ACME_API_KEY-undefined} heap=$NODE_OPTIONS deps=$CI_PREFLIGHT_DEPS"; exit 1\n'})
        self.assertFalse(ok)
        self.assertIn(f"saw key=undefined heap={HEAP} deps={self.tree} {self.repo}", notes)

    def test_the_compiler_sees_no_variable_of_jbi(self):
        deps = self.tmp / "deps"
        write(deps, {"node_modules/.bin/tsc": "#!/usr/bin/env node\nconst fs = require('fs'); fs.mkdirSync('dist', { recursive: true });\n"
                     "console.log = (t) => fs.writeFileSync('dist/saw.txt', t);\n" + SAY})
        (deps / "node_modules/.bin/tsc").chmod(0o755)
        write(self.tree, {".gitignore": "pkg/dist/\n", "pkg/tsconfig.build.json": "{}\n", "pkg/src/a.ts": "export const a = 1;\n"})
        self.assertEqual(wt.refresh_linked_workspace_dists(self.tree, source_root=deps), ["pkg/dist"])
        self.assertEqual((self.tree / "pkg/dist/saw.txt").read_text(), WANT)

    def test_an_unset_heap_stays_unset(self):
        os.environ.pop("NODE_OPTIONS")
        self.assertEqual(wt.host_tool_env(), wt._host_env())


class LinksOutOfTheWorktree(unittest.TestCase):
    def setUp(self):
        top = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tree, self.host = top / "tree", top / "tree-host"          # the same first letters: a text prefix is not a parent
        self.bad = f'{{"key": {SECRET}\n'
        long = "export const x = 1;\n" * (guards.MAX_NEW_FILE_LINES + 1)
        write(self.host, {"a.mjs": f"const = {SECRET};\n", "b.json": self.bad, "c.ts": long})
        write(self.tree, {"real/a.mjs": f"const = {SECRET};\n", "real/b.json": self.bad, "real/c.ts": long})
        subprocess.run(["git", "init", "-q", str(self.tree)], check=True)

    def findings(self, where):
        names = [f"{where}/{n}" for n in ("a.mjs", "b.json", "c.ts")]
        with mock.patch.object(wt, "dirty_paths", lambda _t: names):
            return guards.validate_worktree_edits(self.tree), guards.check_code_quality(self.tree, names)

    def test_a_link_to_the_host_gives_no_finding(self):
        (self.tree / "dir_link").symlink_to(self.host)
        (self.tree / "files").mkdir()
        for name in ("a.mjs", "b.json", "c.ts"):
            (self.tree / "files" / name).symlink_to(self.host / name)
        for where in ("dir_link", "files", "../tree-host"):
            with self.subTest(where):
                self.assertEqual(self.findings(where), ([], []))

    def test_a_link_inside_the_repository_is_checked_as_before(self):
        (self.tree / "near").symlink_to("real")
        for where in ("real", "near"):
            errors, quality = self.findings(where)
            self.assertEqual([e.split(":")[0] for e in errors], ["a.mjs", "b.json", f"{where}/c.ts"])
            self.assertEqual(len(quality), 1)

    def test_a_worktree_below_a_link_is_checked_as_before(self):
        self.tree.with_name("alias").symlink_to(self.tree)
        self.assertEqual(len(guards.check_code_quality(self.tree.with_name("alias"), ["real/c.ts"])), 1)


if __name__ == "__main__":
    sys.exit(unittest.main())
