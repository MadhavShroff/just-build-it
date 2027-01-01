"""Unit tests for Accelerators #1, #2, #5, and #6a."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, guards, models, rigor, services as services_mod, waves, worktrees as wt
from jbi.store import Store
from jbi.supervisor import Supervisor


class _NoopHooks:
    def __getattr__(self, _name: str):
        return lambda *args, **kwargs: None


def _make_store(root: Path, tasks: list[dict] | dict, *, rigor_level: str = "high") -> Store:
    plan = waves.compile_plan(tasks)
    state = {
        "run": {"id": "run-test", "target": str(root)},
        "config": {
            "rigor": rigor_level,
            "profile": "balanced",
            "max_sessions": 2,
            "dry_run": False,
        },
        "accounts": {
            "agy": {"enabled": True, "status": "ok"},
            "claude": {"enabled": True, "status": "ok"},
        },
        "plan": plan,
        "requests": {},
        "sessions": {},
        "timeline": [],
    }
    return Store(root / "state.json", state)


def _init_git_repo(tmp: Path) -> tuple[Path, str]:
    repo = tmp / "repo"
    wt.init_repo(repo)
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base
    return repo, base


class TestAccelerator1SchedulerAndEscalation(unittest.TestCase):
    def test_transitive_dependents_counts_unique_active_downstream(self) -> None:
        plan = waves.compile_plan([
            {"id": "root", "title": "Root", "goal": "Root", "deps": [], "owns": ["a.ts"], "acceptance": "true"},
            {"id": "a", "title": "A", "goal": "A", "deps": ["root"], "owns": ["b.ts"], "acceptance": "true"},
            {"id": "b", "title": "B", "goal": "B", "deps": ["root"], "owns": ["c.ts"], "acceptance": "true"},
            {"id": "c", "title": "C", "goal": "C", "deps": ["a", "b"], "owns": ["d.ts"], "acceptance": "true"},
            {"id": "d", "title": "D", "goal": "D", "deps": ["c"], "owns": ["e.ts"], "acceptance": "true"},
            {"id": "e", "title": "E", "goal": "E", "deps": ["c"], "owns": ["f.ts"], "acceptance": "true"},
            {"id": "f", "title": "F", "goal": "F", "deps": ["e"], "owns": ["g.ts"], "acceptance": "true"},
        ])
        plan["tasks"]["d"]["status"] = "merged"
        plan["tasks"]["e"]["status"] = "skipped"
        desc = waves.transitive_dependents(plan)
        # root reaches a, b, c, d(merged), e(skipped), f -> 4 active unique downstream tasks.
        self.assertEqual(desc["root"], 4)
        self.assertEqual(desc["c"], 1)
        self.assertEqual(desc["f"], 0)

    def test_prioritize_ready_hol_blocker_beats_sibling_grouping(self) -> None:
        tasks = [
            {"id": "blk_high", "title": "BH", "goal": "BH", "deps": [], "owns": ["bh.ts"], "acceptance": "true", "node": "alpha"},
            {"id": "sib_low", "title": "SL", "goal": "SL", "deps": [], "owns": ["sl.ts"], "acceptance": "true", "node": "alpha"},
            {"id": "blk_mid", "title": "BM", "goal": "BM", "deps": [], "owns": ["bm.ts"], "acceptance": "true", "node": "beta"},
            {"id": "leaf", "title": "LF", "goal": "LF", "deps": [], "owns": ["lf.ts"], "acceptance": "true", "node": "gamma"},
            # 4 downstream for blk_high
            {"id": "h1", "title": "H1", "goal": "H1", "deps": ["blk_high"], "owns": ["h1.ts"], "acceptance": "true"},
            {"id": "h2", "title": "H2", "goal": "H2", "deps": ["blk_high"], "owns": ["h2.ts"], "acceptance": "true"},
            {"id": "h3", "title": "H3", "goal": "H3", "deps": ["h1"], "owns": ["h3.ts"], "acceptance": "true"},
            {"id": "h4", "title": "H4", "goal": "H4", "deps": ["h2"], "owns": ["h4.ts"], "acceptance": "true"},
            # 3 downstream for blk_mid
            {"id": "m1", "title": "M1", "goal": "M1", "deps": ["blk_mid"], "owns": ["m1.ts"], "acceptance": "true"},
            {"id": "m2", "title": "M2", "goal": "M2", "deps": ["blk_mid"], "owns": ["m2.ts"], "acceptance": "true"},
            {"id": "m3", "title": "M3", "goal": "M3", "deps": ["m1"], "owns": ["m3.ts"], "acceptance": "true"},
        ]
        plan = waves.compile_plan(tasks)
        # Even with attempts=1 on sib_low (same node as blk_high), blk_high and blk_mid stay in front.
        plan["tasks"]["sib_low"]["attempts"] = 1
        ordered = waves.prioritize_ready(plan)
        self.assertEqual(ordered[:4], ["blk_high", "blk_mid", "sib_low", "leaf"])

    def test_supervisor_escalates_high_fanout_blocker_after_two_attempts(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-acc1-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        repo, _ = _init_git_repo(tmp)
        tasks = [
            {"id": "root", "title": "Root", "goal": "Root", "deps": [], "owns": ["src/app.ts"], "acceptance": "true"},
            *[{"id": f"d{i}", "title": f"D{i}", "goal": f"D{i}", "deps": ["root"], "owns": [f"src/d{i}.ts"], "acceptance": "true"} for i in range(5)],
        ]
        store = _make_store(tmp, tasks, rigor_level="wave-epic")
        sup = Supervisor(store, _NoopHooks(), tmp / "run", repo=repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)

        calls: list[tuple[str, str | None]] = []

        def fake_agent_stage(task, stage, worktree, findings, *, discard=True, forced_choice=None,
                             delta_from=None, prior_review_findings=None):
            idx = len(calls)
            calls.append((stage.name, forced_choice.model if forced_choice else None))
            if idx == 0:
                return False, "first distinct failure", "claude-sonnet-4-6"
            if idx == 1:
                return False, "second completely different failure", "claude-sonnet-4-6"
            (worktree / "src" / "app.ts").write_text("export const v = 2;\n", encoding="utf-8")
            sha = wt.commit_all(worktree, "fix")
            sup._task_update(task["id"], commit=sha)
            return True, "implemented", forced_choice.model if forced_choice else "gemini-4-neon-high"

        with (
            mock.patch.object(sup, "_agent_stage", side_effect=fake_agent_stage),
            mock.patch.object(sup, "_run_acceptance_command", return_value=(True, "ok")),
            mock.patch.object(sup, "_merge", return_value=True),
            mock.patch.object(sup, "_sync_with_origin_base", return_value=(True, [])),
        ):
            sup._run_task_body("root")

        # Attempts 0 and 1 failed on non-frontier with distinct signatures; attempt 2 escalated to neon-high.
        self.assertEqual(calls[0], ("implement", None))
        self.assertEqual(calls[1], ("implement", None))
        self.assertEqual(calls[2][0], "implement")
        self.assertIsNotNone(calls[2][1])
        self.assertNotIn("carbon", (calls[2][1] or "").lower())
        self.assertEqual(calls[2][1], sup._select_frontier_choice().model)


class TestAccelerator5DeltaReviewAndBriefs(unittest.TestCase):
    def test_full_review_passed_never_bypasses_review_on_new_commit(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-acc5-bypass-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        repo, base = _init_git_repo(tmp)
        store = _make_store(tmp, [
            {"id": "t1", "title": "T1", "goal": "T1", "deps": [], "owns": ["src/app.ts"], "acceptance": "true"},
        ], rigor_level="high")
        sup = Supervisor(store, _NoopHooks(), tmp / "run", repo=repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)

        worktree = wt.create_worktree(repo, "t1", base, sup.run_dir / "worktrees")
        (worktree / "src" / "app.ts").write_text("export const v = 2;\n", encoding="utf-8")
        commit_a = wt.commit_all(worktree, "commit a")
        (worktree / "src" / "app.ts").write_text("export const v = 3;\n", encoding="utf-8")
        commit_b = wt.commit_all(worktree, "commit b")
        assert commit_a and commit_b and commit_a != commit_b

        sup._task_update(
            "t1",
            commit=commit_b,
            resume_after="implement",
            full_review_passed=True,
            full_review_commit=commit_a,
        )
        stages_run: list[str] = []

        def fake_run_stage(task, stage, level, wt_path, findings):
            stages_run.append(stage.name)
            return True, "ok", None

        with (
            mock.patch.object(sup, "_run_stage", side_effect=fake_run_stage),
            mock.patch.object(sup, "_sync_with_origin_base", return_value=(True, [])),
            mock.patch.object(sup, "_merge", return_value=True),
        ):
            sup._run_task_body("t1")

        self.assertIn(rigor.REVIEW_CASCADE_STAGE, stages_run)

    def test_full_review_passed_skips_review_when_head_matches(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-acc5-same-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        repo, base = _init_git_repo(tmp)
        store = _make_store(tmp, [
            {"id": "t1", "title": "T1", "goal": "T1", "deps": [], "owns": ["src/app.ts"], "acceptance": "true"},
        ], rigor_level="high")
        sup = Supervisor(store, _NoopHooks(), tmp / "run", repo=repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)

        worktree = wt.create_worktree(repo, "t1", base, sup.run_dir / "worktrees")
        (worktree / "src" / "app.ts").write_text("export const v = 2;\n", encoding="utf-8")
        commit_a = wt.commit_all(worktree, "commit a")
        assert commit_a

        sup._task_update(
            "t1",
            commit=commit_a,
            resume_after="implement",
            full_review_passed=True,
            full_review_commit=commit_a,
        )
        stages_run: list[str] = []

        def fake_run_stage(task, stage, level, wt_path, findings):
            stages_run.append(stage.name)
            return True, "ok", None

        with (
            mock.patch.object(sup, "_run_stage", side_effect=fake_run_stage),
            mock.patch.object(sup, "_sync_with_origin_base", return_value=(True, [])),
            mock.patch.object(sup, "_merge", return_value=True),
        ):
            sup._run_task_body("t1")

        self.assertNotIn(rigor.REVIEW_CASCADE_STAGE, stages_run)

    def test_parallel_gate_fanout_passes_delta_and_prior_findings(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-acc5-fanout-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        repo, base = _init_git_repo(tmp)
        store = _make_store(tmp, [
            {"id": "t1", "title": "T1", "goal": "T1", "deps": [], "owns": ["src/app.ts", "tests/app.test.ts"], "acceptance": "true"},
        ], rigor_level="high")
        sup = Supervisor(store, _NoopHooks(), tmp / "run", repo=repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)

        worktree = wt.create_worktree(repo, "t1", base, sup.run_dir / "worktrees")
        (worktree / "src" / "app.ts").write_text("export const v = 2;\n", encoding="utf-8")
        gate_base = wt.commit_all(worktree, "first impl")
        assert gate_base
        (worktree / "tests").mkdir(exist_ok=True)
        (worktree / "tests" / "app.test.ts").write_text("test('ok', () => {});\n", encoding="utf-8")
        (worktree / "src" / "app.ts").write_text("export const v = 3;\n", encoding="utf-8")
        head_rev = wt.commit_all(worktree, "fix impl and test")
        assert head_rev

        long_detail = "\n".join(f"  finding-{i}  " for i in range(30))
        sup._task_update(
            "t1",
            commit=head_rev,
            gate_base_commit=gate_base,
            passed_gates={rigor.SECURITY_STAGE: gate_base, rigor.TEST_AUDIT_STAGE: gate_base},
            failed_gates=[rigor.REVIEW_CASCADE_STAGE],
            stages={
                rigor.REVIEW_CASCADE_STAGE: {"status": "failed", "detail": long_detail, "reviewed_commit": gate_base},
                rigor.TEST_AUDIT_STAGE: {"status": "passed", "detail": "prior test audit note"},
            },
        )
        task = store.read("/plan/tasks/t1")
        captured: dict[str, tuple[str | None, list[str] | None]] = {}

        def fake_agent_stage(t, stage, wt_path, findings, *, discard=True, forced_choice=None,
                             delta_from=None, prior_review_findings=None):
            captured[stage.name] = (delta_from, prior_review_findings)
            return True, "PASS", "m"

        with (
            mock.patch.object(guards, "check_mechanical_methodology", return_value=[]),
            mock.patch.object(models, "select", return_value=models.Choice("claude", "claude-sonnet-4-6", "M")),
            mock.patch.object(sup, "_agent_stage", side_effect=fake_agent_stage),
        ):
            ok, _detail, _m = sup._parallel_gate_fanout(task, "high", worktree, [])

        self.assertTrue(ok)
        # Previously failed review-cascade and test-delta-touched test-audit both run in delta mode.
        self.assertEqual(captured[rigor.REVIEW_CASCADE_STAGE][0], gate_base)
        # Each finding arrives. The old cut at 25 lines hid findings from the next reviewer (2026-12-25).
        self.assertEqual(len(captured[rigor.REVIEW_CASCADE_STAGE][1] or ()), len(long_detail.splitlines()))
        self.assertEqual((captured[rigor.REVIEW_CASCADE_STAGE][1] or [])[0], "finding-0")
        self.assertEqual(captured[rigor.TEST_AUDIT_STAGE][0], gate_base)
        self.assertEqual(captured[rigor.TEST_AUDIT_STAGE][1], ["prior test audit note"])

    def test_parallel_gate_fanout_full_review_on_outage_or_unreviewed_stage(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-acc5-outage-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        repo, base = _init_git_repo(tmp)
        store = _make_store(tmp, [
            {"id": "t1", "title": "T1", "goal": "T1", "deps": [], "owns": ["src/app.ts"], "acceptance": "true"},
        ], rigor_level="high")
        sup = Supervisor(store, _NoopHooks(), tmp / "run", repo=repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)

        worktree = wt.create_worktree(repo, "t1", base, sup.run_dir / "worktrees")
        (worktree / "src" / "app.ts").write_text("export const v = 2;\n", encoding="utf-8")
        gate_base = wt.commit_all(worktree, "first impl")
        assert gate_base
        (worktree / "src" / "app.ts").write_text("export const v = 3;\n", encoding="utf-8")
        head_rev = wt.commit_all(worktree, "fix touching tier-2")
        assert head_rev

        sup._task_update(
            "t1",
            commit=head_rev,
            gate_base_commit=gate_base,
            passed_gates={rigor.TEST_AUDIT_STAGE: gate_base},
            failed_gates=[rigor.REVIEW_CASCADE_STAGE, rigor.SECURITY_STAGE],
            stages={
                rigor.REVIEW_CASCADE_STAGE: {
                    "status": "failed",
                    "detail": "HTTP 503 Service Unavailable",
                    "reviewed_commit": gate_base,
                },
                rigor.SECURITY_STAGE: {
                    "status": "failed",
                    "detail": "HIGH: missing auth check",
                    # missing reviewed_commit -> must NOT run in delta mode
                },
                rigor.TEST_AUDIT_STAGE: {"status": "passed", "detail": "ok"},
            },
        )
        task = store.read("/plan/tasks/t1")
        captured: dict[str, tuple[str | None, list[str] | None]] = {}

        def fake_agent_stage(t, stage, wt_path, findings, *, discard=True, forced_choice=None,
                             delta_from=None, prior_review_findings=None):
            captured[stage.name] = (delta_from, prior_review_findings)
            if stage.name == rigor.REVIEW_CASCADE_STAGE:
                return False, "no valid receipt (exit None, timeout)", "m"
            if stage.name == rigor.SECURITY_STAGE:
                return False, "HIGH: still missing auth check", "m"
            if stage.name == rigor.METHODOLOGY_AUDIT_STAGE:
                return False, "RuntimeError: crashed reviewer", None
            return True, "PASS", "m"

        with (
            mock.patch.object(sup, "_task_touches_tier2", return_value=True),
            mock.patch.object(guards, "check_mechanical_methodology", return_value=[]),
            mock.patch.object(models, "select", return_value=models.Choice("claude", "claude-sonnet-4-6", "M")),
            mock.patch.object(sup, "_agent_stage", side_effect=fake_agent_stage),
        ):
            ok, _detail, _m = sup._parallel_gate_fanout(task, "high", worktree, [])

        self.assertFalse(ok)
        # Outage stage, missing reviewed_commit stage, and newly activated methodology-audit all get full review.
        self.assertEqual(captured[rigor.REVIEW_CASCADE_STAGE], (None, None))
        self.assertEqual(captured[rigor.SECURITY_STAGE], (None, None))
        self.assertEqual(captured[rigor.METHODOLOGY_AUDIT_STAGE], (None, None))

        saved_stages = store.read("/plan/tasks/t1/stages")
        self.assertNotIn("reviewed_commit", saved_stages[rigor.REVIEW_CASCADE_STAGE])
        self.assertEqual(saved_stages[rigor.SECURITY_STAGE]["reviewed_commit"], head_rev)
        self.assertNotIn("reviewed_commit", saved_stages[rigor.METHODOLOGY_AUDIT_STAGE])

    def test_briefs_render_delta_prior_findings_and_companion_split_rule(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rev_text = briefs.render(
                task={"id": "t1", "title": "T1", "goal": "Goal", "owns": ["src/a.ts"], "acceptance": "echo ok"},
                role="review",
                stage="review-cascade",
                attempt=1,
                receipt=root / "r.txt",
                delta_from="abcdef1234567890",
                prior_review_findings=["HIGH: missing guard", "MEDIUM: unused import"],
            )
            self.assertIn("## Prior Review Findings to Verify", rev_text)
            self.assertIn("- HIGH: missing guard", rev_text)
            self.assertIn("git diff abcdef1234..HEAD", rev_text)
            self.assertIn("read touched files in full context", rev_text)
            self.assertIn("genuinely resolved without shortcuts", rev_text)
            self.assertIn("zero regressions, shortcuts, or security/test defects", rev_text)

            impl_text = briefs.render(
                task={"id": "t1", "title": "T1", "goal": "Goal", "owns": ["src/foo.service.ts"], "acceptance": "echo ok"},
                role="implement",
                stage="implement",
                attempt=0,
                receipt=root / "r2.txt",
            )
            self.assertIn("Companion helper split rule: to stay under the 450 / +150 line limit", impl_text)
            self.assertLessEqual(len(impl_text.splitlines()), briefs.MAX_LINES)


class TestAccelerator6aAnd2(unittest.TestCase):
    def test_mechanical_short_circuit_skips_llm_and_preserves_state(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-acc6a-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        repo, base = _init_git_repo(tmp)
        store = _make_store(tmp, [
            {"id": "t1", "title": "T1", "goal": "T1", "deps": [], "owns": ["src/app.ts"], "acceptance": "true"},
        ], rigor_level="high")
        sup = Supervisor(store, _NoopHooks(), tmp / "run", repo=repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)

        worktree = wt.create_worktree(repo, "t1", base, sup.run_dir / "worktrees")
        (worktree / "src" / "app.ts").write_text("export const v = 2;\n", encoding="utf-8")
        head_rev = wt.commit_all(worktree, "impl")
        assert head_rev

        sup._task_update(
            "t1",
            commit=head_rev,
            review_rounds=2,
            passed_gates={rigor.REVIEW_CASCADE_STAGE: head_rev, rigor.SECURITY_STAGE: "deadbeef"},
        )
        task = store.read("/plan/tasks/t1")

        with (
            mock.patch.object(guards, "check_mechanical_methodology", return_value=["file exceeds 450 lines"]),
            mock.patch.object(models, "select", side_effect=AssertionError("models.select must not run")),
            mock.patch.object(sup, "_agent_stage", side_effect=AssertionError("_agent_stage must not run")),
        ):
            ok, detail, model = sup._parallel_gate_fanout(task, "high", worktree, [])

        self.assertFalse(ok)
        self.assertIsNone(model)
        self.assertEqual(
            detail,
            f"{rigor.METHODOLOGY_AUDIT_STAGE}: methodology-audit (host): file exceeds 450 lines",
        )
        saved = store.read("/plan/tasks/t1")
        self.assertEqual(saved["review_rounds"], 2)
        self.assertEqual(saved["failed_gates"], [rigor.METHODOLOGY_AUDIT_STAGE])
        self.assertEqual(saved["passed_gates"], {rigor.REVIEW_CASCADE_STAGE: head_rev})
        self.assertEqual(saved["stages"][rigor.METHODOLOGY_AUDIT_STAGE]["status"], "failed")
        self.assertEqual(saved["stages"][rigor.METHODOLOGY_AUDIT_STAGE]["provider"], "host")

    def test_run_acceptance_command_finally_uses_release_after_acceptance_hierarchy(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-acc2-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        repo, base = _init_git_repo(tmp)
        store = _make_store(tmp, [
            {"id": "t1", "title": "T1", "goal": "T1", "deps": [], "owns": ["src/app.ts"],
             "acceptance": "true", "services": ["db"]},
        ], rigor_level="wave-epic")
        sup = Supervisor(store, _NoopHooks(), tmp / "run", repo=repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)
        worktree = wt.create_worktree(repo, "t1", base, sup.run_dir / "worktrees")
        task = store.read("/plan/tasks/t1")
        sup.services_config = services_mod.ServicesConfig({})
        lease = mock.Mock(sock_dir=None)
        lease.env.return_value = {}
        fake_res = mock.Mock(returncode=0, output="ok")

        # 1. release_after_acceptance preferred
        svc1 = mock.Mock(spec=["up", "stop_code_backed", "release_after_acceptance", "end_task"])
        svc1.up.return_value = lease
        sup.services = svc1
        held = []
        with mock.patch("jbi.supervisor.run_command", side_effect=lambda *_a, **_k: held.append(lease.in_use) or fake_res):
            ok, _ = sup._run_acceptance_command(task, worktree)
        self.assertTrue(ok)
        self.assertEqual((held, lease.in_use), ([True], False))     # the idle reaper leaves it during the run only
        svc1.release_after_acceptance.assert_called_once_with("t1", config=sup.services_config)
        svc1.end_task.assert_not_called()

        # 2. stop_code_backed fallback when release_after_acceptance is absent
        svc2 = mock.Mock(spec=["up", "stop_code_backed", "end_task"])
        svc2.up.return_value = lease
        sup.services = svc2
        with mock.patch("jbi.supervisor.run_command", return_value=fake_res):
            ok, _ = sup._run_acceptance_command(task, worktree)
        self.assertTrue(ok)
        self.assertEqual(svc2.stop_code_backed.call_count, 2)  # once pre-up, once in finally
        svc2.end_task.assert_not_called()

        # 3. end_task fallback when neither release_after_acceptance nor stop_code_backed exists
        svc3 = mock.Mock(spec=["up", "end_task"])
        svc3.up.return_value = lease
        sup.services = svc3
        with mock.patch("jbi.supervisor.run_command", return_value=fake_res):
            ok, _ = sup._run_acceptance_command(task, worktree)
        self.assertTrue(ok)
        self.assertEqual(svc3.end_task.call_count, 2)

    def test_run_acceptance_command_gate_refusal_stops_poolables_and_evicts_warm_pool(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-acc2-refusal-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        repo, base = _init_git_repo(tmp)
        store = _make_store(tmp, [
            {"id": "t1", "title": "T1", "goal": "T1", "deps": [], "owns": ["src/app.ts"],
             "acceptance": "true", "services": ["mongo"]},
        ], rigor_level="wave-epic")
        sup = Supervisor(store, _NoopHooks(), tmp / "run", repo=repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)
        sup._gate_retry_interval = 0.01
        sup.services_config = services_mod.ServicesConfig({})
        worktree = wt.create_worktree(repo, "t1", base, sup.run_dir / "worktrees")
        (worktree / "src" / "app.ts").write_text("export const v = 2;\n", encoding="utf-8")
        wt.commit_all(worktree, "impl")
        task = store.read("/plan/tasks/t1")

        lease = mock.Mock(sock_dir=None)
        lease.env.return_value = {}
        svc_mock = mock.Mock(spec=["up", "stop_code_backed", "release_after_acceptance", "end_task", "evict_warm_pool"])
        svc_mock.up.side_effect = [
            services_mod.ServiceError("GATE refused jbi-svc-t1-mongo: capacity full"),
            lease,
        ]
        sup.services = svc_mock
        fake_res = mock.Mock(returncode=0, output="ok")

        with mock.patch("jbi.supervisor.run_command", return_value=fake_res):
            ok, detail = sup._run_acceptance_command(task, worktree)

        self.assertTrue(ok, detail)
        svc_mock.end_task.assert_called_once_with("t1", recycle=False)
        svc_mock.evict_warm_pool.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
