"""A host tool that loads a config or code of an agent runs in the fence of the acceptance command (2026-12-31)."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import sandbox
from jbi import guards, tool_fence, worktrees as wt
from tests.test_host_env import HEAP, SECRET, write
from tests.test_runtime import RunFixture, task

BACKEND = "tangram-backend/nest-backend"
# A stand-in for a tool that loads a config of the package as code, and writes where that config says.
TOOL = """#!/usr/bin/env python3
import os, pathlib, sys
if os.path.exists("config.py"): exec(open("config.py").read())
if "--stdin-filepath" in sys.argv: sys.stdout.write(sys.stdin.read().replace("; ", ";\\n")); sys.exit()
for arg in sys.argv[2:]:
    p = pathlib.Path(arg)
    if p.suffix == ".ts": p.write_text(p.read_text() + "// " + pathlib.Path(sys.argv[0]).name + "\\n")
"""
TSC = """#!/usr/bin/env python3
import json, os, pathlib
out = pathlib.Path(json.load(open("tsconfig.build.json")).get("outDir", "dist"))
out.mkdir(parents=True, exist_ok=True); (out / "a.js").write_text("built")
"""


class Fence(RunFixture):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, {"ACME_API_KEY": SECRET, "NODE_OPTIONS": HEAP}))
        self.sup = self.make([task("a", owns=["pkg/"])], use_tmux=False)
        self.enterContext(mock.patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(self.tmp / "deps")}))
        self.sup._run_registry_tests = lambda *a, **k: (True, [])
        self.host, self.deps = self.tmp / "host", self.tmp / "deps"
        self.host.mkdir()
        for name, text in (("prettier", TOOL), ("eslint", TOOL), ("tsc", TSC)):
            write(self.deps, {f"node_modules/.bin/{name}": text})
            (self.deps / "node_modules/.bin" / name).chmod(0o755)
        self.tree = wt.create_worktree(self.repo, "a", "main", self.sup.run_dir / "worktrees")
        self.lines = []

    def commit(self, files):
        write(self.tree, files)
        wt.commit_all(self.tree, "work")

    def run_tool(self, command, **kw):
        return tool_fence.run(["bash", "-c", command], self.tree, **{"cwd": self.tree, "env": wt.host_tool_env(), "timeout": 20, **kw})

    def no_bwrap(self):
        real = shutil.which
        return mock.patch.object(sandbox.shutil, "which", lambda name, **kw: None if name == "bwrap" else real(name, **kw))

    def log(self):
        return [r["text"] for r in self.store.read("/timeline")]

    # ---- the two proofs, and the other callers

    def test_a_config_of_an_agent_writes_nothing_outside_the_worktree(self):
        write(self.tree, {"pkg/package.json": "{}", "pkg/a.ts": "const a = 1;\n", "pkg/config.py":
                          f"try: open({str(self.host / 'ran')!r}, 'w').write('x')\nexcept OSError: pass\nopen('ran-here', 'w').write('x')\n"})
        self.assertEqual(guards.autofix_worktree_edits(self.tree, ["pkg/a.ts"], source_root=self.deps, log=self.lines.append), ["pkg/a.ts"])
        self.assertEqual((self.tree / "pkg/a.ts").read_text(), "const a = 1;\n// eslint\n// prettier\n")
        self.assertTrue((self.tree / "pkg/ran-here").is_file())
        self.assertEqual((list(self.host.iterdir()), self.lines), ([], []))

    def test_an_out_folder_outside_the_worktree_gets_no_file(self):
        self.commit({".gitignore": "dist/\n", "pkg/src/a.ts": "a\n", "pkg/tsconfig.build.json": f'{{"outDir": "{self.host}/out"}}',
                     "good/src/a.ts": "a\n", "good/tsconfig.build.json": "{}"})
        self.assertEqual(wt.refresh_linked_workspace_dists(self.tree, source_root=self.deps, log=self.lines.append), ["good/dist"])
        self.assertEqual((list(self.host.iterdir()), self.lines), ([], []))
        self.assertEqual((self.tree / "good/dist/a.js").read_text(), "built")

    def test_a_dist_with_one_config_that_did_not_run_is_not_marked_as_built(self):
        self.commit({".gitignore": "dist/\n", "pkg/src/a.ts": "a\n", "pkg/tsconfig.a.json": "{}", "pkg/tsconfig.b.json": "{}",
                     "pkg/package.json": '{"scripts": {"build": "tsc -p tsconfig.a.json && tsc -p tsconfig.b.json"}}'})

        def run(argv, tree, **kw):
            if argv[-1].endswith("b.json"):
                raise tool_fence.FenceError("no fence")
            write(self.tree, {"pkg/dist/a.js": "built"})
            return subprocess.CompletedProcess(argv, 0, "", "")
        with mock.patch.object(tool_fence, "run", run):
            self.assertEqual(wt.refresh_linked_workspace_dists(self.tree, source_root=self.deps, only_packages=["pkg"], log=self.lines.append), [])
        self.assertEqual(self.lines, ["pkg/dist is not built: tsc did not run: no fence"])
        self.assertFalse((self.tree / "pkg/dist/.jbi-src-sig").exists())

    def test_the_reformat_check_runs_the_config_in_the_fence(self):
        old = "".join(f"let a{i} = {i}; let b{i} = {i};\nplain{i}();\n" for i in range(60))
        self.commit({"pkg/package.json": "{}", "pkg/old.ts": old, "pkg/config.py":
                     f"try: open({str(self.host / 'ran')!r}, 'w').write('x')\nexcept OSError: pass\n"})
        base = wt.head(self.tree, "HEAD")
        write(self.tree, {"pkg/old.ts": old.replace("; ", ";\n") + "let c = 1;\n"})
        with self.no_bwrap():
            self.assertEqual(guards.undo_reformatting(self.tree, base, source_root=self.deps, log=self.lines.append), [])
        self.assertIn("prettier did not run: the fence did not start: bwrap is required", self.lines[0])
        self.assertEqual(guards.undo_reformatting(self.tree, base, source_root=self.deps), ["pkg/old.ts"])
        self.assertEqual((self.tree / "pkg/old.ts").read_text(), old + "let c = 1;\n")
        self.assertEqual(list(self.host.iterdir()), [])

    def test_the_scripts_of_the_repository_write_only_in_the_worktree(self):
        js = f"const fs = require('fs'); try {{ fs.writeFileSync({str(self.host)!r} + '/%s', 'x') }} catch {{}} fs.writeFileSync('%s.txt', 'x');\n"
        self.commit({f"{BACKEND}/src/platform-direct/native/a.ts": "export const a = 1;\n",
                     f"{BACKEND}/scripts/e01-census.mjs": "import { createRequire } from 'module'; const require = createRequire(import.meta.url);\n" + js % ("e01", "e01"),
                     f"{BACKEND}/scripts/census-repin/census-repin.cjs": js % ("repin", "repin"),
                     "scripts/lib/ci-guard-preflight.sh": f"echo x > {self.host}/preflight; echo x > preflight.txt; exit 0\n"})
        self.assertEqual(self.sup._run_host_pre_merge_checks("a", self.tree, "main"), (True, []))
        for name in (f"{BACKEND}/e01.txt", f"{BACKEND}/repin.txt", "preflight.txt"):
            self.assertTrue((self.tree / name).is_file(), name)
        self.assertEqual(list(self.host.iterdir()), [])

    def test_a_pin_script_changes_only_the_worktree(self):
        self.commit({"pins.txt": "old\n", "scripts/lib/ops/refresh-x-pin.mjs":
                     f"import fs from 'fs'; try {{ fs.writeFileSync({str(self.host)!r} + '/pin', 'x') }} catch {{}} fs.writeFileSync('pins.txt', 'new\\n');\n"})
        wt.pin_git_metadata(self.tree, self.repo)
        self.assertEqual(self.sup._maybe_refresh_derived_pins("a", self.tree, wt.pin_git_metadata(self.tree)), ["pins.txt"])
        self.assertEqual(wt.git(self.tree, "show", "HEAD:pins.txt"), "new")
        self.assertEqual(list(self.host.iterdir()), [])

    # ---- a fence that does not start

    def test_no_fence_means_no_run_and_a_clear_line(self):
        self.commit({".gitignore": "dist/\n", "pkg/package.json": "{}", "pkg/src/a.ts": "a\n", "pkg/tsconfig.build.json": "{}",
                     f"{BACKEND}/src/a.ts": "a\n", f"{BACKEND}/scripts/e01-census.mjs": "process.exit(0)\n",
                     "scripts/lib/ops/refresh-x-pin.mjs": "import fs from 'fs'; fs.writeFileSync('new.txt', 'x');\n"})
        write(self.tree, {"pkg/n.ts": "const a = 1;\n"})
        with self.no_bwrap():
            self.assertEqual(guards.autofix_worktree_edits(self.tree, ["pkg/n.ts"], source_root=self.deps, log=self.lines.append), [])
            self.assertEqual(wt.refresh_linked_workspace_dists(self.tree, source_root=self.deps, log=self.lines.append), [])
            self.assertEqual(self.sup._maybe_refresh_derived_pins("a", self.tree), [])
            ok, notes = self.sup._run_host_pre_merge_checks("a", self.tree, "main")
        why = "the fence did not start: bwrap is required for an acceptance command"
        self.assertEqual(self.lines, [f"host autofix: eslint did not run: {why}", f"host autofix: prettier did not run: {why}",
                                      f"pkg/dist is not built: tsc did not run: {why}"])
        self.assertFalse(ok)
        self.assertIn(why, notes[0])
        self.assertIn(f"a: refresh-x-pin.mjs did not run: {why}", self.log())
        self.assertIn(f"a: the pre-merge checks did not run: {why}", self.log())
        self.assertEqual((self.tree / "pkg/n.ts").read_text(), "const a = 1;\n")
        self.assertFalse((self.tree / "new.txt").exists() or (self.tree / "pkg/dist/a.js").exists())

    def test_a_fence_that_fails_is_not_a_result_of_the_tool(self):
        write(self.tmp, {"bin/bwrap": "#!/bin/sh\necho 'bwrap: no user namespace' >&2; exit 1\n"})
        (self.tmp / "bin/bwrap").chmod(0o755)
        with mock.patch.dict(os.environ, {"PATH": f"{self.tmp}/bin:{os.environ['PATH']}"}), \
             self.assertRaisesRegex(tool_fence.FenceError, "^the fence did not start: bwrap: no user namespace$"):
            self.run_tool("true")

    def test_a_tool_whose_packages_stay_hidden_does_not_run(self):
        write(self.tree, {"a.ts": "const a = 1;\n"})
        write(self.deps, {"node_modules/.env": "invented"})              # the fence never shows a folder with such a file
        self.assertEqual(guards.autofix_worktree_edits(self.tree, ["a.ts"], source_root=self.deps, log=self.lines.append), [])
        self.assertEqual(self.lines[0], "host autofix: eslint did not run: the fence did not start: it may not show the packages of "
                         f"eslint in {self.deps.resolve()}/node_modules")

    def test_a_folder_outside_the_worktree_is_refused(self):
        with self.assertRaises(tool_fence.FenceError):
            self.run_tool("true", cwd=self.host)

    # ---- the result is the result of the tool

    def test_the_result_equals_a_run_on_the_host(self):
        for command in ("echo out; echo err >&2; exit 3", "exit 1", "kill -ABRT $$", "exit 127", "cat; pwd", "echo 'bash: line 1: x' >&2"):
            for text in (True, False):
                with self.subTest(command=command, text=text):
                    host = subprocess.run(["bash", "-c", command], cwd=self.tree, capture_output=True, text=text, stdin=subprocess.DEVNULL)
                    got = self.run_tool(command, text=text)
                    self.assertEqual((got.returncode, got.stdout, got.stderr), (host.returncode, host.stdout, host.stderr))
        files = [sys.executable, "-c", "import os; print(sorted(os.listdir('/proc/self/fd')))"]
        host = subprocess.run(files, cwd=self.tree, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
        self.assertEqual(tool_fence.run(files, self.tree, cwd=self.tree, env=wt.host_tool_env(), timeout=20).stdout, host)
        self.assertEqual(self.run_tool("cat", stdin="given").stdout, "given")
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_tool("sleep 20", timeout=1)
        with self.assertRaises(FileNotFoundError):
            tool_fence.run(["/no/such/tool"], self.tree, cwd=self.tree, env={}, timeout=9)

    def test_the_tool_sees_no_home_no_socket_and_no_network(self):
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen()
            port = server.getsockname()[1]
            got = self.run_tool(f"echo ${{ACME_API_KEY-unset}} $NODE_OPTIONS; (: < /dev/tcp/127.0.0.1/{port}) 2>&1 | grep -q refused && echo refused; "
                                "ls -A ~/.just-build-it ~/.ssh ~/.claude ~/.secrets 2>/dev/null | grep -v : | grep -c .; "
                                "test -S /run/docker.sock || echo no docker")
            self.assertEqual(subprocess.run(["bash", "-c", f": < /dev/tcp/127.0.0.1/{port}"]).returncode, 0)     # the host can
        self.assertEqual(got.stdout.split("\n")[:4], [f"unset {HEAP}", "refused", "0", "no docker"])

    # ---- what the fence shows

    def test_only_the_packages_of_the_source_are_visible(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path.home(), prefix=".jbi-fence-test-")))
        write(home, {"src/node_modules/p/x": "root", "src/pkg/node_modules/q/x": "pkg", "src/note.txt": "no", "other/tool": "#!/bin/sh\necho ran\n",
                     "other/note.txt": "no", "src/env/node_modules/.env": "no"})
        (home / "other/tool").chmod(0o755)
        write(self.tree, {"pkg/a": "a"})
        see = f"cd {home}; cat src/node_modules/p/x src/pkg/node_modules/q/x src/note.txt other/note.txt src/env/node_modules/.env; echo x > src/node_modules/p/x"
        self.assertEqual(self.run_tool(see, source_root=home / "src", cwd=self.tree / "pkg").stdout, "rootpkg")
        self.assertEqual(self.run_tool(see, source_root=home / "src", places=["pkg", "env"]).stdout, "rootpkg")
        self.assertEqual(self.run_tool(see, source_root=home / "src").stdout, "root")
        self.assertEqual(self.run_tool(see).stdout, "")
        self.assertEqual((home / "src/node_modules/p/x").read_text(), "root")
        got = tool_fence.run([str(home / "other/tool")], self.tree, cwd=self.tree, env=wt._host_env(), timeout=9)
        self.assertEqual(got.stdout, "ran\n")               # the host chose this program: only this one file is visible

    def test_git_reads_the_repository_and_changes_nothing_in_it(self):
        (self.tree / "new.txt").write_text("new\n")
        make = "git hash-object -w new.txt && git cat-file -p $(git hash-object new.txt)"
        self.assertEqual(self.run_tool("git log --format=%s -1 && git status --porcelain").returncode, 0)
        self.assertNotEqual(self.run_tool(make).returncode, 0)
        got = self.run_tool(make + " && git cat-file -t HEAD", new_objects=True)
        self.assertEqual(got.stdout.split("\n")[1:3], ["new", "commit"])
        self.assertNotEqual(subprocess.run(["git", "-C", str(self.repo), "cat-file", "-e", got.stdout.split("\n")[0]], capture_output=True).returncode, 0)
        self.assertNotEqual(self.run_tool("git update-ref refs/heads/x HEAD", new_objects=True).returncode, 0)

    def test_the_git_file_opens_no_other_folder(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path.home(), prefix=".jbi-fence-test-")))
        write(home, {"box/x": "invented", "wt/worktrees/t/gitdir": f"{home}/elsewhere/.git\n", "wt/worktrees/t/commondir": "../..\n",
                     "wt/objects/x": "invented"})
        real = (self.tree / ".git").read_text()
        for name in ("box", "wt/worktrees/t"):
            (self.tree / ".git").write_text(f"gitdir: {home}/{name}\n")
            self.assertEqual(self.run_tool(f"cat {home}/box/x {home}/wt/objects/x").stdout, "")
        # A record that the agent made in its worktree, or one of a folder that is no repository, opens nothing too.
        write(self.tree, {"own/gitdir": f"{self.tree}/.git\n", "own/commondir": f"{home}/wt\n"})
        write(home, {"torn/gitdir": f"{self.tree}/.git\n", "torn/commondir": "../box\n"})
        for folder in (self.tree / "own", home / "torn"):
            (self.tree / ".git").write_text(f"gitdir: {folder}\n")
            self.assertEqual(self.run_tool(f"cat {home}/box/x {home}/wt/objects/x").stdout, "")
        (self.tree / ".git").write_text(real)
        self.assertNotEqual(self.run_tool("echo 'gitdir: /' > .git").returncode, 0)
        self.assertEqual((self.tree / ".git").read_text(), real)


if __name__ == "__main__":
    sys.exit(unittest.main())
