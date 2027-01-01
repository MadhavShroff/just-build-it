"""Focused unit tests for JBI token-efficiency Fixes 1-5."""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness as H
from jbi import briefs, ci_adapter as ci_mod, rigor, supervisor, worktrees as wt
from tests.test_fast_parallel_gates import RunFixture, task


def _init_git_repo(root: Path) -> str:
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "t@test"], check=True)
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "init"], check=True)
    return wt.head(root, "HEAD")


class Fix1SmartRetryAllPassTests(RunFixture):
    def _setup_worktree_with_delta(self, sup, tid: str, *, tier2: bool = False):
        worktree = sup.run_dir / "worktrees" / tid
        wt.create_worktree(self.repo, tid, "main", sup.run_dir / "worktrees")
        if tier2:
            (worktree / "scripts" / "lib").mkdir(parents=True, exist_ok=True)
            (worktree / "scripts" / "lib" / "ci-tier2-paths").write_text("auth/\n", encoding="utf-8")
            (worktree / "auth").mkdir(parents=True, exist_ok=True)
            (worktree / "auth" / "guard.py").write_text("ok = True\n", encoding="utf-8")
            (worktree / "auth" / "test_guard.py").write_text("assert True\n", encoding="utf-8")
        (worktree / "a.txt").write_text("v1\n", encoding="utf-8")
        gate_base = wt.commit_all(worktree, "gate base")
        assert gate_base is not None
        if tier2:
            (worktree / "auth" / "guard.py").write_text("ok = False\n", encoding="utf-8")
        else:
            (worktree / "a.txt").write_text("v2 ci rebase fix\n", encoding="utf-8")
        new_head = wt.commit_all(worktree, "ci fix")
        assert new_head is not None and new_head != gate_base
        return worktree, gate_base, new_head

    def test_all_pass_ci_delta_non_tier2_runs_only_delta_review_cascade(self) -> None:
        t_doc = {**task("a", owns=["a.txt"]), "tier": 2}
        sup = self.make([t_doc], rigor="high")
        worktree, gate_base, new_head = self._setup_worktree_with_delta(sup, "a", tier2=False)
        passed_map = {s.name: gate_base for s in rigor.PARALLEL_GATE_STAGES}
        sup._task_update("a", commit=new_head, passed_gates=passed_map, failed_gates=[], gate_base_commit=gate_base)
        current = self.store.read("/plan/tasks/a")

        calls: list[tuple[str, str | None]] = []

        def fake_agent_stage(task_, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None, **kw):
            calls.append((stage.name, delta_from))
            return True, "ok", "sim-l"

        sup._agent_stage = fake_agent_stage
        ok, _detail, _model = sup._parallel_gate_fanout(current, "high", worktree, [])
        self.assertTrue(ok)
        self.assertEqual(calls, [("review-cascade", gate_base)])
        stages = self.store.read("/plan/tasks/a/stages")
        self.assertEqual(stages["security"]["provider"], "reused")
        self.assertEqual(stages["test-audit"]["provider"], "reused")
        self.assertEqual(stages["methodology-audit"]["provider"], "reused")

    def test_all_pass_ci_delta_tier2_runs_delta_review_and_security(self) -> None:
        t_doc = {**task("a", owns=["a.txt", "scripts/lib/ci-tier2-paths", "auth/**"]), "tier": 2}
        sup = self.make([t_doc], rigor="high")
        worktree, gate_base, new_head = self._setup_worktree_with_delta(sup, "a", tier2=True)
        passed_map = {s.name: gate_base for s in rigor.PARALLEL_GATE_STAGES}
        sup._task_update("a", commit=new_head, passed_gates=passed_map, failed_gates=[], gate_base_commit=gate_base)
        current = self.store.read("/plan/tasks/a")

        calls: list[tuple[str, str | None]] = []

        def fake_agent_stage(task_, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None, **kw):
            calls.append((stage.name, delta_from))
            return True, "ok", "sim-l"

        sup._agent_stage = fake_agent_stage
        ok, _detail, _model = sup._parallel_gate_fanout(current, "high", worktree, [])
        self.assertTrue(ok)
        self.assertEqual(
            sorted(calls),
            [("review-cascade", gate_base), ("security", gate_base)],
        )

    def test_all_pass_ci_delta_undetermined_changed_files_falls_back_to_delta_security(self) -> None:
        t_doc = {**task("a", owns=["a.txt"]), "tier": 2}
        sup = self.make([t_doc], rigor="high")
        worktree, gate_base, new_head = self._setup_worktree_with_delta(sup, "a", tier2=False)
        passed_map = {s.name: gate_base for s in rigor.PARALLEL_GATE_STAGES}
        sup._task_update("a", commit=new_head, passed_gates=passed_map, failed_gates=[], gate_base_commit=gate_base)
        current = self.store.read("/plan/tasks/a")

        calls: list[tuple[str, str | None]] = []

        def fake_agent_stage(task_, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None, **kw):
            calls.append((stage.name, delta_from))
            return True, "ok", "sim-l"

        sup._agent_stage = fake_agent_stage
        with mock.patch.object(sup, "_delta_touches_tier2", return_value=False), \
                mock.patch.object(sup, "_delta_changed_files", return_value=None):
            ok, _detail, _model = sup._parallel_gate_fanout(current, "high", worktree, [])
        self.assertTrue(ok)
        self.assertEqual(
            sorted(calls),
            [("review-cascade", gate_base), ("security", gate_base), ("test-audit", gate_base)],
        )


class Fix2TransientErrorsAndBranchLockTests(RunFixture):
    def test_branch_rename_lock_serializes_concurrent_git_branch_renames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            _init_git_repo(repo)
            for idx in range(8):
                wt.git(repo, "branch", f"jbi/t{idx}")

            errors: list[Exception] = []
            lock_paths: list[Path] = []
            lock = threading.Lock()

            def rename_one(i: int) -> None:
                try:
                    with wt.branch_rename_lock(repo) as lp:
                        with lock:
                            lock_paths.append(lp)
                        wt.git(repo, "branch", "-m", f"jbi/t{i}", f"jbi-parked/t{i}-done")
                except Exception as exc:
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=rename_one, args=(i,)) for i in range(8)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()

            self.assertEqual(errors, [])
            self.assertEqual(len(lock_paths), 8)
            self.assertTrue(all(p == repo / ".git" / ".jbi-branch-rename.lock" for p in lock_paths))
            refs = wt.git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads/jbi-parked/").splitlines()
            self.assertEqual(len(refs), 8)

    def test_transient_merge_infra_classifier(self) -> None:
        samples = [
            "fatal: unable to access '...': Failed to connect to github.com port 443",
            "Could not resolve host: github.com",
            "No route to host",
            "Connection reset by peer",
            "error: unable to move logfile .git/logs/refs/.tmp-renamed-log",
            "CI failed: grant-undecided",
            "CI error: no-such-job",
            "CI void (job 20261223-130135-l1-gB, PR #1357, head faa5f6680518)",
            "verdict VOID  failed gates: none  record not complete",
            "HTTP 502 Bad Gateway",
            "503 Service Unavailable",
            "504 Gateway Timeout",
            "Temporary failure in name resolution",
        ]
        for msg in samples:
            with self.subTest(msg=msg):
                self.assertTrue(supervisor._is_transient_merge_infra_error(msg))
        self.assertFalse(supervisor._is_transient_merge_infra_error("AssertionError: expected 1 to equal 2"))
        self.assertFalse(supervisor._is_transient_merge_infra_error("CONFLICT (content): Merge conflict in a.ts"))
        self.assertFalse(
            supervisor._is_transient_merge_infra_error(
                "verdict VOID  failed gates: none  record not complete\nFAIL sidecar-yaml-drift (1s)"
            )
        )

    def test_merge_one_retries_transient_error_up_to_3_times_and_recovers(self) -> None:
        sup = self.make([task("a")], rigor="fast")
        sup._merge_retry_backoffs = (0.0, 0.0, 0.0)
        worktree = sup.run_dir / "worktrees" / "a"
        wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        (worktree / "a.txt").write_text("hi\n", encoding="utf-8")
        sha = wt.commit_all(worktree, "impl")
        sup._task_update("a", commit=sha)

        attempts = {"n": 0}
        real_handover = sup.ci_adapter.handover

        def flaky_handover(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise ci_mod.CIAdapterError("Failed to connect to github.com port 443")
            return real_handover(*args, **kwargs)

        with mock.patch.object(sup.ci_adapter, "handover", side_effect=flaky_handover), \
                mock.patch.object(sup, "_sync_with_origin_base", return_value=(True, [])), \
                mock.patch.object(sup, "_run_host_pre_merge_checks", return_value=(True, [])):
            # Need a live lease for _finish_verified_merge
            sup._task_lease("a", worktree)
            sup.tracking.record_commit("a", sha)
            ok = sup._merge("a", "fast", worktree)

        self.assertTrue(ok)
        self.assertEqual(attempts["n"], 3)

    def test_persistent_transient_merge_failure_does_not_reset_stage_to_implement(self) -> None:
        sup = self.make([task("a")], rigor="fast")
        sup._merge_retry_backoffs = (0.0, 0.0, 0.0)
        stages_run: list[str] = []
        merge_calls = {"n": 0}
        real_run_stage = sup._run_stage

        def tracked_run_stage(t_doc, stage, level, worktree, findings):
            stages_run.append(stage.name)
            if stage.role == "merge":
                merge_calls["n"] += 1
                if merge_calls["n"] == 1:
                    return False, "HTTP 502 Bad Gateway from CI", None
            return real_run_stage(t_doc, stage, level, worktree, findings)

        sup._run_stage = tracked_run_stage
        sup.start_execution()
        self.assertTrue(self.hooks.merged_event.wait(90), self.store.read("/timeline"))
        # implement, acceptance, review-1 each ran ONCE; merge retried directly without bouncing to implement!
        self.assertEqual(stages_run.count("implement"), 1, stages_run)
        self.assertEqual(stages_run.count("review-1"), 1, stages_run)
        self.assertEqual(stages_run.count("merge"), 2, stages_run)

    def test_claude_mux_lite_retries_502_503_504_three_times(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            _init_git_repo(repo)
            sleeps: list[float] = []
            calls = {"n": 0}

            def transport(_payload: dict) -> dict:
                calls["n"] += 1
                if calls["n"] <= 3:
                    raise H.HttpError(502 if calls["n"] == 1 else (503 if calls["n"] == 2 else 504), "bad gw")
                return {"content": [{"type": "text", "text": "BRIEF t1 | uncommitted | PASS"}],
                        "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 5}}

            h = H.LiteHarness(workdir=repo, model="anthropic-glm-5-4", task_id="t1", tracking=object(),
                              owns=("src",), transport=transport, sleep=sleeps.append)
            res = h.run("do task")
            self.assertEqual(res.exit_code, 0)
            self.assertEqual(calls["n"], 4)
            self.assertEqual(len(sleeps), 3)
            self.assertTrue(supervisor._transient_provider_error("ERROR: HTTP 502: Bad Gateway"))
            self.assertTrue(supervisor._transient_provider_error("ERROR: HTTP 503: Service Unavailable"))
            self.assertTrue(supervisor._transient_provider_error("ERROR: HTTP 504: Gateway Timeout"))


class Fix3CompactThresholdTests(unittest.TestCase):
    def test_compact_thresholds_local_vs_cloud(self) -> None:
        self.assertEqual(H.compact_threshold_for("anthropic-local-inkling-2-mini"), 65_536)
        self.assertEqual(H.compact_threshold_for("anthropic-local-flash-next"), 65_536)
        self.assertEqual(H.compact_threshold_for("anthropic-glm-5-turbo"), 102_400)
        self.assertEqual(H.compact_threshold_for("claude-haiku-4-5"), 100_000)
        self.assertEqual(H.compact_threshold_for("anthropic-glm-5-4"), 200_000)
        self.assertEqual(H.compact_threshold_for("gemini-4-neon-medium"), 200_000)
        self.assertEqual(H.compact_threshold_for("claude-sonnet-4-6"), 200_000)
        self.assertEqual(H.compact_threshold_for("claude-opus-4-6"), 200_000)
        self.assertEqual(H.compact_threshold_for("unknown-future-model"), 200_000)

    def test_gemini_cache_read_and_thinking_output_do_not_trigger_phantom_autocompact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src" / "a.ts").write_text("export const a = 1;\n", encoding="utf-8")
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "t@t"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-qm", "init"], cwd=root, check=True)

            calls = []

            def transport(payload):
                calls.append(payload)
                if len(calls) <= 3:
                    return {
                        "id": f"m{len(calls)}",
                        "stop_reason": "tool_use",
                        "content": [{"type": "tool_use", "id": f"u{len(calls)}", "name": "read_file", "input": {"path": "src/a.ts"}}],
                        # Gemini proxy includes cached tokens in input_tokens AND emits discarded thinking tokens in output_tokens:
                        "usage": {
                            "input_tokens": 115_000,
                            "cache_read_input_tokens": 105_000,
                            "output_tokens": 35_000,
                        },
                    }
                return {
                    "id": "m_done",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "BRIEF T1 | uncommitted | PASS\n- clean"}],
                    "usage": {"input_tokens": 116_000, "cache_read_input_tokens": 105_000, "output_tokens": 200},
                }

            h = H.LiteHarness(
                workdir=root,
                model="gemini-4-neon-high",
                task_id="T1",
                tracking=None,
                owns=("src/a.ts",),
                transport=transport,
            )
            res = h.run("Read src/a.ts and finish.")
            self.assertEqual(res.exit_code, 0)
            self.assertEqual(h.compactions, 0)


class Fix4LeaseFenceCacheFilterAndCapTests(unittest.TestCase):
    def test_ephemeral_cache_paths_are_excluded(self) -> None:
        for ignored in (
            ".jest-cache/haste-map-1",
            "apps/web/.jest-cache/foo.json",
            ".turbo/cache/abc.tar.zst",
            "tangram-ui/.next/cache/webpack/0.pack",
            "jbi/__pycache__/supervisor.cpython-312.pyc",
            ".pytest_cache/v/cache/nodeids",
            ".yarn/install-state.gz",
            "tangram-ui/.yarn/install-state.gz",
        ):
            with self.subTest(path=ignored):
                self.assertTrue(H._is_ephemeral_cache_path(ignored))

        for real in (
            "src/app.ts",
            "tangram-ui/.next/types/routes.d.ts",
            "package.json",
            ".github/workflows/ci.yml",
        ):
            with self.subTest(path=real):
                self.assertFalse(H._is_ephemeral_cache_path(real))

    def test_fence_detail_is_capped_at_10_paths_and_1000_chars(self) -> None:
        many = [f"very/long/unowned/directory/path/number_{i:02d}/file_with_long_name_{'x' * 60}.ts" for i in range(25)]
        detail = H._format_fence_detail(many, [])
        self.assertLessEqual(len(detail), 1000)
        self.assertTrue(detail.endswith("...[truncated]"))
        self.assertIn("number_00", detail)
        self.assertNotIn("number_10", detail)

        short_many = [f"p{i}.ts" for i in range(25)]
        short_detail = H._format_fence_detail(short_many, [])
        self.assertIn("(+15 more)", short_detail)
        self.assertIn("p9.ts", short_detail)
        self.assertNotIn("p10.ts", short_detail)


class Fix5SharedCachedPrefixAndFoldedMethodologyTests(unittest.TestCase):
    def test_shared_diff_prefix_is_byte_identical_across_review_gates_and_cache_marked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            base_sha = _init_git_repo(repo)
            (repo / "src" / "a.py").write_text("x = 2\n" + ("# line\n" * 20), encoding="utf-8")
            wt.commit_all(repo, "change a.py")

            diff_block = briefs.build_shared_diff_block(repo, base_sha)
            self.assertIn("## Shared Task Diff", diff_block)
            self.assertIn("### Diff Stat", diff_block)
            self.assertIn("src/a.py", diff_block)
            self.assertLessEqual(len(diff_block), briefs.SHARED_DIFF_MAX_CHARS)

            t_doc = {
                "id": "T-99",
                "title": "Sample task",
                "goal": "Update a.py",
                "owns": ["src/a.py"],
                "acceptance": "pytest",
                "contracts": ["x must be int"],
            }
            prefixes: list[str] = []
            for role, stage in (
                ("review", "review-cascade"),
                ("security", "security"),
                ("review", "test-audit"),
                ("review", "methodology-audit"),
            ):
                rendered = briefs.render(
                    task=t_doc, role=role, stage=stage, attempt=0,
                    receipt=Path(f"/tmp/r-{stage}.txt"), base_branch=base_sha,
                    shared_diff=diff_block,
                )
                self.assertIn(briefs.SHARED_PREFIX_END_MARKER, rendered)
                # Shared diff must appear BEFORE gate-specific header/instructions
                self.assertLess(rendered.index("## Shared Task Diff"), rendered.index(f"# Brief T-99 — {stage}"))
                blocks = H.build_user_content(rendered, first=True)
                self.assertEqual(len(blocks), 2)
                self.assertIn("cache_control", blocks[0])
                self.assertIn("## Shared Task Diff", blocks[0]["text"])
                self.assertNotIn(f"# Brief T-99 — {stage}", blocks[0]["text"])
                marked = H.apply_cache_marks([{"role": "user", "content": blocks}])
                self.assertIn("cache_control", marked[0]["content"][0])
                prefixes.append(blocks[0]["text"])

            # Every parallel review gate sends the EXACT same prefix bytes!
            self.assertEqual(len(set(prefixes)), 1)

    def test_shared_diff_block_respects_32k_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            base_sha = _init_git_repo(repo)
            (repo / "src" / "huge.py").write_text("\n".join(f"v_{i} = '{'a' * 100}'" for i in range(600)),
                                                  encoding="utf-8")
            wt.commit_all(repo, "huge file")
            block = briefs.build_shared_diff_block(repo, base_sha)
            self.assertLessEqual(len(block), briefs.SHARED_DIFF_MAX_CHARS)
            self.assertIn("truncated at shared prefix cap", block)

    def test_methodology_audit_runs_on_all_high_tasks_and_helpers_work(self) -> None:
        std_s = {"id": "t1", "size": "S"}
        std_m = {"id": "t2", "size": "M"}
        tier2 = {"id": "t3", "size": "S", "tier": 2}
        large = {"id": "t4", "size": "L"}
        xlarge = {"id": "t5", "size": "XL"}
        epic = {"id": "t6", "epic": True}

        # Commit 4652af6 folds methodology-audit on standard S/M non-tier-2 tasks
        # and runs it as a separate 4th gate on tier-2, L/XL, epic, and touches_tier2 tasks.
        for task in (std_s, std_m):
            self.assertEqual(
                [s.name for s in rigor.parallel_gate_stages("high", task=task)],
                ["review-cascade", "security", "test-audit"],
            )
        for task in (tier2, large, xlarge, epic):
            self.assertEqual(
                [s.name for s in rigor.parallel_gate_stages("high", task=task)],
                ["review-cascade", "security", "test-audit", "methodology-audit"],
            )
        self.assertEqual(
            [s.name for s in rigor.parallel_gate_stages("high", task=std_s, touches_tier2=True)],
            ["review-cascade", "security", "test-audit", "methodology-audit"],
        )

    def test_test_path_classifier_and_empty_diff_host_guard(self) -> None:
        self.assertTrue(supervisor.Supervisor._is_test_path("src/auth/login.spec.ts"))
        self.assertTrue(supervisor.Supervisor._is_test_path("src/auth/login.test.tsx"))
        self.assertTrue(supervisor.Supervisor._is_test_path("src/memory/__tests__/export.ts"))
        self.assertTrue(supervisor.Supervisor._is_test_path("tests/test_token_efficiency.py"))
        self.assertFalse(supervisor.Supervisor._is_test_path("src/auth/login.service.ts"))

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            wt.git(repo, "init", "-b", "develop")
            wt.git(repo, "config", "user.email", "t@example.com")
            wt.git(repo, "config", "user.name", "T")
            (repo / "a.txt").write_text("base\n", encoding="utf-8")
            wt.git(repo, "add", "a.txt")
            wt.git(repo, "commit", "-m", "base")

            sup = object.__new__(supervisor.Supervisor)
            self.assertTrue(sup._has_empty_diff(repo, "develop"))
            wt.git(repo, "checkout", "-b", "jbi/t1")
            (repo / "a.txt").write_text("changed\n", encoding="utf-8")
            self.assertFalse(sup._has_empty_diff(repo, "develop"))
            wt.git(repo, "add", "a.txt")
            wt.git(repo, "commit", "-m", "change")
            self.assertFalse(sup._has_empty_diff(repo, "develop"))


if __name__ == "__main__":
    unittest.main()
