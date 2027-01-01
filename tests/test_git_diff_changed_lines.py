"""A patch diff through `wt.git` must work (2026-12-30).

Each host Git call sets `-c diff.external=` without `--no-ext-diff`. Git then tries to run an external diff
tool with an empty name, exits 128 and prints no patch. `guards._git_changed_line_numbers` read that as
"no changed line", so each quality rule of a tracked file was dropped before it reached the agent.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t.invalid", *args],
        capture_output=True, text=True, check=True,
    )
    return proc.stdout


class GitDiffChangedLinesTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-gitdiff-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.repo = tmp
        _git(tmp, "init", "-q", "-b", "main")
        (tmp / "app.py").write_text("def f():\n    return 1\n", encoding="utf-8")
        _git(tmp, "add", "app.py")
        _git(tmp, "commit", "-q", "-m", "base")

    def _edit(self, text: str) -> None:
        (self.repo / "app.py").write_text(text, encoding="utf-8")

    def test_patch_diff_of_an_uncommitted_edit_exits_zero(self) -> None:
        from jbi import worktrees as wt

        self._edit("def f():\n    return 2\n")
        out = wt.git(self.repo, "diff", "-U0", "HEAD", "--", "app.py")      # check=True: a exit 128 raises
        self.assertIn("+    return 2", out)

    def test_guards_see_the_changed_lines_of_a_tracked_file(self) -> None:
        from jbi import guards

        self._edit("async def f(xs):\n    for x in xs:\n        await x\n")
        self.assertEqual(guards._git_changed_line_numbers(self.repo, "app.py"), {1, 2, 3})

    def test_quality_rule_fires_for_an_edit_in_a_tracked_file(self) -> None:
        from jbi import guards

        self._edit("async def f(xs):\n    for x in xs:\n        await x\n")
        findings = guards.check_code_quality(self.repo, ["app.py"])
        self.assertEqual(findings, ["app.py:3: await inside loop without 'sequential-ok:' comment"])

    def test_a_rule_outside_the_changed_lines_stays_silent(self) -> None:
        from jbi import guards

        self._edit(
            "async def old_loop(xs):\n    for x in xs:\n        await x\n\ndef other():\n    return 1\n"
        )
        _git(self.repo, "add", "app.py")
        _git(self.repo, "commit", "-q", "-m", "await")
        self._edit(
            "async def old_loop(xs):\n    for x in xs:\n        await x\n\ndef other():\n    return 2\n"
        )
        self.assertEqual(guards._git_changed_line_numbers(self.repo, "app.py"), {6})
        self.assertEqual(guards.check_code_quality(self.repo, ["app.py"]), [])

    def test_an_external_diff_setting_of_the_repository_never_runs(self) -> None:
        from jbi import worktrees as wt

        self._edit("def f():\n    return 2\n")
        _git(self.repo, "config", "diff.external", "/bin/false")
        try:
            out = wt.git(self.repo, "diff", "-U0", "HEAD", "--", "app.py")
        finally:
            _git(self.repo, "config", "--unset", "diff.external")
        self.assertIn("+    return 2", out)

    def test_name_only_and_numstat_keep_their_output(self) -> None:
        from jbi import worktrees as wt

        (self.repo / "new.txt").write_text("x\n", encoding="utf-8")
        _git(self.repo, "add", "new.txt")
        self._edit("def f():\n    return 2\n")
        self.assertEqual(wt.git(self.repo, "diff", "--name-only", "HEAD"), "app.py\nnew.txt")
        self.assertEqual(wt.git(self.repo, "diff", "--numstat", "HEAD"), "1\t1\tapp.py\n1\t0\tnew.txt")

    def test_pinned_git_diff_carries_no_ext_diff(self) -> None:
        from jbi import worktrees as wt

        seen: list[list[str]] = []
        real = wt._run_git

        def capture(argv: list[str], env: dict) -> subprocess.CompletedProcess:
            seen.append(list(argv))
            return real(argv, env)

        wt._run_git = capture
        self.addCleanup(setattr, wt, "_run_git", real)
        self._edit("def f():\n    return 2\n")
        (self.repo / ".git").mkdir(exist_ok=True)
        wt.trusted_git(self.repo / ".git", self.repo / ".git", self.repo, "diff", "-U0", "HEAD", "--", "app.py")
        self.assertIn("--no-ext-diff", seen[0])

    def test_sandbox_patch_diff_works_and_ignores_user_external_diff(self) -> None:
        from claude_mux_lite.harness import BashGuard, fence_env
        from claude_mux_lite.private_git import PrivateGit
        from claude_mux_lite.sandbox import LinuxSandbox, leased_shell

        self._edit("def f():\n    return 2\n")
        fake_home = Path(tempfile.mkdtemp(prefix="jbi-gitdiff-home-"))
        scratch = Path(tempfile.mkdtemp(prefix="jbi-gitdiff-scratch-"))
        self.addCleanup(shutil.rmtree, fake_home, ignore_errors=True)
        self.addCleanup(shutil.rmtree, scratch, ignore_errors=True)
        (fake_home / ".gitconfig").write_text("[diff]\n\texternal = /bin/false\n", encoding="utf-8")

        guard = BashGuard(self.repo, ("app.py",), lambda p: p == "app.py")
        private = PrivateGit(guard, scratch)
        self.addCleanup(private.__exit__)
        with mock.patch.dict(os.environ, {"HOME": str(fake_home)}):
            with LinuxSandbox(
                self.repo,
                git_dir=guard.git_dir,
                common_dir=guard.common_dir,
                scratch=scratch / "cmd",
                private_git=True,
                real_common_dir=private.real_common,
                home_allow=(".gitconfig",),
            ) as fence:
                proc = subprocess.run(
                    fence.argv('test -f "$HOME/.gitconfig" && git diff HEAD -- app.py'),
                    capture_output=True, text=True, stdin=subprocess.DEVNULL, env=fence_env(), timeout=30,
                )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("+    return 2", proc.stdout)

        shell_out = leased_shell(BashGuard(self.repo, ("app.py",), lambda p: p == "app.py"), "git diff HEAD -- app.py")
        self.assertEqual(shell_out.returncode, 0, shell_out.stderr)
        self.assertIn("+    return 2", shell_out.stdout)

    def test_quality_findings_checks_uncommitted_and_committed_edits_on_tracked_files(self) -> None:
        from claude_mux_lite import __main__ as lite_main

        (self.repo / "extra.py").write_text("def h():\n    return 1\n", encoding="utf-8")
        _git(self.repo, "add", "extra.py")
        _git(self.repo, "commit", "-q", "-m", "extra")
        base_sha = _git(self.repo, "rev-parse", "HEAD").strip()

        self._edit("async def f(xs):\n    for x in xs:\n        await x\n")
        spec = {"workdir": str(self.repo), "owns": ["app.py", "extra.py"], "task_id": "t1", "quality_base": base_sha}
        self.assertEqual(
            lite_main.quality_findings(spec),
            ["app.py:3: await inside loop without 'sequential-ok:' comment"],
        )

        _git(self.repo, "add", "app.py")
        _git(self.repo, "commit", "-q", "-m", "wip")
        (self.repo / "extra.py").write_text("async def h(ys):\n    for y in ys:\n        await y\n", encoding="utf-8")
        self.assertEqual(
            lite_main.quality_findings(spec),
            [
                "app.py:3: await inside loop without 'sequential-ok:' comment",
                "extra.py:3: await inside loop without 'sequential-ok:' comment",
            ],
        )

    def test_build_shared_diff_block_ignores_repo_external_diff(self) -> None:
        from jbi import briefs

        base_sha = _git(self.repo, "rev-parse", "HEAD").strip()
        self._edit("def f():\n    return 2\n")
        _git(self.repo, "add", "app.py")
        _git(self.repo, "commit", "-q", "-m", "edit")
        _git(self.repo, "config", "diff.external", "/bin/false")
        try:
            block = briefs.build_shared_diff_block(self.repo, base_sha)
        finally:
            _git(self.repo, "config", "--unset", "diff.external")
        self.assertIn("### Diff Stat", block)
        self.assertIn("### Diff\n", block)
        self.assertIn("+    return 2", block)

    def test_host_git_argv_patch_diff_works_and_ignores_external_diff_and_textconv(self) -> None:
        from claude_mux_lite.harness import host_git_argv, host_git_env

        self._edit("def f():\n    return 2\n")
        _git(self.repo, "config", "diff.external", "/bin/false")
        _git(self.repo, "config", "diff.pad.textconv", 'sh -c "echo HEADER; cat \\"$1\\"" --')
        (self.repo / ".git" / "info" / "attributes").write_text("*.py diff=pad\n", encoding="utf-8")
        proc = subprocess.run(
            host_git_argv("diff", "-U0", "HEAD", "--", "app.py", work_tree=self.repo),
            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=host_git_env(),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("@@ -2 +2 @@", proc.stdout)
        self.assertIn("+    return 2", proc.stdout)

        status = subprocess.run(
            host_git_argv("status", "--porcelain", work_tree=self.repo),
            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=host_git_env(),
        )
        self.assertEqual(status.returncode, 0, status.stderr)

    def test_textconv_driver_does_not_shift_changed_lines(self) -> None:
        from jbi import guards, worktrees as wt

        self._edit("async def f(xs):\n    for x in xs:\n        pass\n")
        _git(self.repo, "add", "app.py")
        _git(self.repo, "commit", "-q", "-m", "loop")
        self._edit("async def f(xs):\n    for x in xs:\n        await x\n")
        _git(self.repo, "config", "diff.pad.textconv", 'sh -c "echo HEADER; cat \\"$1\\"" --')

        # Unpinned wt.git with repository .gitattributes
        (self.repo / ".gitattributes").write_text("*.py diff=pad\n", encoding="utf-8")
        self.assertEqual(guards._git_changed_line_numbers(self.repo, "app.py"), {3})
        self.assertEqual(
            guards.check_code_quality(self.repo, ["app.py"]),
            ["app.py:3: await inside loop without 'sequential-ok:' comment"],
        )

        # Pinned wt.git with .git/info/attributes (not masked by --attr-source)
        (self.repo / ".gitattributes").unlink()
        (self.repo / ".git" / "info" / "attributes").write_text("*.py diff=pad\n", encoding="utf-8")
        wt.pin_git_metadata(self.repo, self.repo)
        self.addCleanup(wt.unpin_git_metadata, self.repo)
        self.assertEqual(guards._git_changed_line_numbers(self.repo, "app.py"), {3})
        self.assertEqual(
            guards.check_code_quality(self.repo, ["app.py"]),
            ["app.py:3: await inside loop without 'sequential-ok:' comment"],
        )

    def test_pathspec_named_like_diff_flag_and_leading_global_option_still_get_flags(self) -> None:
        from jbi import worktrees as wt

        weird = self.repo / "--no-ext-diff"
        weird.write_text("base\n", encoding="utf-8")
        _git(self.repo, "add", "--", "--no-ext-diff")
        _git(self.repo, "commit", "-q", "-m", "weird")
        weird.write_text("next\n", encoding="utf-8")

        out = wt.git(self.repo, "diff", "-U0", "HEAD", "--", "--no-ext-diff")
        self.assertIn("+next", out)

        self._edit("def f():\n    return 2\n")
        global_out = wt.git(self.repo, "-c", "color.ui=false", "diff", "-U0", "HEAD", "--", "app.py")
        self.assertIn("+    return 2", global_out)

    def test_base_ref_other_than_head_reports_changed_lines_and_rules(self) -> None:
        from jbi import guards

        base_sha = _git(self.repo, "rev-parse", "HEAD").strip()
        self._edit("async def f(xs):\n    for x in xs:\n        await x\n")
        _git(self.repo, "add", "app.py")
        _git(self.repo, "commit", "-q", "-m", "add-await")
        self.assertEqual(guards._git_changed_line_numbers(self.repo, "app.py", base_ref=base_sha), {1, 2, 3})
        self.assertEqual(
            guards.check_code_quality(self.repo, ["app.py"], base_ref=base_sha),
            ["app.py:3: await inside loop without 'sequential-ok:' comment"],
        )

    def test_duplication_across_two_tracked_files_fires(self) -> None:
        from jbi import guards

        pkg = self.repo / "pkg"
        pkg.mkdir()
        (pkg / "a.py").write_text("def run_a(raw):\n    return raw\n", encoding="utf-8")
        (pkg / "b.py").write_text("def run_b(raw):\n    return raw\n", encoding="utf-8")
        _git(self.repo, "add", "pkg/a.py", "pkg/b.py")
        _git(self.repo, "commit", "-q", "-m", "seed-pkg")

        dup_body = "\n".join([
            "    normalized_tenant = str(raw['tenant']).strip().lower()",
            "    normalized_project = str(raw['project']).strip().lower()",
            "    cache_key = f'{normalized_tenant}:{normalized_project}:summary'",
            "    cached_value = store.get(cache_key)",
            "    if cached_value is not None and len(cached_value) > 0:",
            "        return cached_value.strip()",
        ])
        (pkg / "a.py").write_text(f"def run_a(raw, store):\n{dup_body}\n    return ''\n", encoding="utf-8")
        (pkg / "b.py").write_text(f"def run_b(raw, store):\n{dup_body}\n    return ''\n", encoding="utf-8")
        findings = guards.check_code_quality(self.repo, ["pkg/a.py", "pkg/b.py"])
        self.assertTrue(any("duplicated 6+ consecutive lines" in f for f in findings), findings)

    def test_pinned_wt_git_returns_patch_and_changed_lines(self) -> None:
        from jbi import guards, worktrees as wt

        wt_root = Path(tempfile.mkdtemp(prefix="jbi-gitdiff-wt-"))
        self.addCleanup(shutil.rmtree, wt_root, ignore_errors=True)
        worktree = wt.create_worktree(self.repo, "t1", "main", wt_root)
        wt.pin_git_metadata(worktree, self.repo)
        self.addCleanup(wt.unpin_git_metadata, worktree)

        (worktree / "app.py").write_text("async def f(xs):\n    for x in xs:\n        await x\n", encoding="utf-8")
        patch = wt.git(worktree, "diff", "-U0", "HEAD", "--", "app.py")
        self.assertIn("+        await x", patch)
        self.assertEqual(guards._git_changed_line_numbers(worktree, "app.py"), {1, 2, 3})
        self.assertEqual(
            guards.check_code_quality(worktree, ["app.py"]),
            ["app.py:3: await inside loop without 'sequential-ok:' comment"],
        )


if __name__ == "__main__":
    unittest.main()
