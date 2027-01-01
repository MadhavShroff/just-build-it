"""Tests for parallel post-acceptance gates, smart retry, delta briefs, and HTTP health timeout."""

from __future__ import annotations

import threading
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, rigor, services as services_mod
from tests.test_runtime import RunFixture, task


class FastPipelineLayoutTests(unittest.TestCase):
    def test_high_pipeline_removes_verify_and_deepseek_and_groups_four_gates(self) -> None:
        names = [s.name for s in rigor.PIPELINES["high"]]
        self.assertEqual(
            names,
            ["implement", "acceptance", "review-cascade", "security",
             "test-audit", "methodology-audit", "dry-run", "merge"],
        )
        self.assertNotIn("verify", names)
        for ds in ("review-ds-1", "review-ds-2", "review-ds-3"):
            self.assertNotIn(ds, names)
        gate_names = [s.name for s in rigor.parallel_gate_stages("high")]
        self.assertEqual(gate_names, ["review-cascade", "security", "test-audit", "methodology-audit"])
        # Sequential step count: implement, acceptance, [4 parallel gates], dry-run, merge = 5
        self.assertEqual(len(names) - (len(gate_names) - 1), 5)

    def test_medium_pipeline_drops_deepseek_passes(self) -> None:
        names = [s.name for s in rigor.PIPELINES["medium"]]
        self.assertEqual(names, ["implement", "acceptance", "review-cascade", "merge"])

    def test_legacy_resume_after_aliases_migrate_cleanly(self) -> None:
        self.assertEqual(rigor.next_stage("high", "verify").name, "review-cascade")
        self.assertEqual(rigor.next_stage("high", "review-ds-3").name, "security")

    def test_delta_review_brief_uses_delta_base_commit(self) -> None:
        t = {"id": "R01-B6", "goal": "Fix admin routes", "owns": ["all-admin/a.ts"], "acceptance": "echo ok"}
        text = briefs.render(
            task=t, role="review", stage="review-cascade", attempt=2,
            receipt=Path("/tmp/r.txt"), base_branch="develop",
            delta_from="6573b85e9cf9a5e6c3b25d4fe28e9f9487afe65a",
        )
        self.assertIn("Delta review mode from `6573b85e9c`:", text)
        self.assertIn("git diff 6573b85e9c..HEAD", text)
        self.assertIn("Do not re-run the acceptance command", text)

    def test_services_health_timeout_parses_and_validates(self) -> None:
        cfg = services_mod.parse_config({
            "version": 1,
            "services": {
                "ui": {
                    "kind": "process",
                    "start": "echo hi",
                    "port": 3919,
                    "health": {"kind": "http", "path": "/authenticate", "timeout_s": 90},
                }
            },
        })
        self.assertEqual(cfg.services["ui"].health.timeout_s, 90.0)
        cfg_default = services_mod.parse_config({
            "version": 1,
            "services": {
                "api": {
                    "kind": "process",
                    "start": "echo hi",
                    "port": 4517,
                    "health": {"kind": "http", "path": "/version"},
                }
            },
        })
        self.assertEqual(cfg_default.services["api"].health.timeout_s, 15.0)
        with self.assertRaises(services_mod.ServicesConfigError):
            services_mod.parse_config({
                "version": 1,
                "services": {
                    "ui": {
                        "kind": "process",
                        "start": "echo hi",
                        "port": 3919,
                        "health": {"kind": "http", "path": "/", "timeout_s": 999},
                    }
                },
            })

    def test_unix_dialer_rejects_overlong_af_unix_socket_path(self) -> None:
        long_path = Path("/home/user/" + "a" * 100 + "/ui-standalone.sock")
        with self.assertRaises(ValueError):
            services_mod.unix_dialer(long_path)
        short_path = Path("/tmp/jbilis-1234/ui.sock")
        dial = services_mod.unix_dialer(short_path)
        self.assertTrue(callable(dial))


class ParallelGateExecutionTests(RunFixture):
    def test_all_four_post_acceptance_gates_run_in_parallel(self) -> None:
        t_a = {**task("a"), "tier": 2}
        sup = self.make([t_a], rigor="high")
        GATES = ("review-cascade", "security", "test-audit", "methodology-audit")
        barrier = threading.Barrier(4, timeout=20)
        arrived: list[str] = []
        lock = threading.Lock()
        original = sup._agent_stage

        def agent_stage(task_, stage, worktree, findings, *, discard=True, forced_choice=None, delta_from=None, **kw):
            if stage.name in GATES:
                with lock:
                    arrived.append(stage.name)
                barrier.wait()
            return original(task_, stage, worktree, findings, discard=discard,
                            forced_choice=forced_choice, delta_from=delta_from, **kw)

        sup._agent_stage = agent_stage
        sup.start_execution()
        self.assertTrue(self.hooks.merged_event.wait(90), self.store.read("/timeline"))
        self.assertEqual(sorted(arrived), sorted(GATES))

    def test_smart_retry_reruns_only_failed_gate_plus_delta_review(self) -> None:
        t_a = {**task("a"), "tier": 2}
        sup = self.make([t_a], rigor="high")
        calls: list[tuple[str, str | None]] = []
        lock = threading.Lock()
        fail_once = {"test-audit": True}
        original = sup._agent_stage

        def agent_stage(task_, stage, worktree, findings, *, discard=True, forced_choice=None, delta_from=None, **kw):
            with lock:
                calls.append((stage.name, delta_from))
            if stage.name == "test-audit" and fail_once["test-audit"]:
                fail_once["test-audit"] = False
                return False, "FINDING: stubbed test harness", "sim-l"
            return original(task_, stage, worktree, findings, discard=discard,
                            forced_choice=forced_choice, delta_from=delta_from, **kw)

        sup._agent_stage = agent_stage
        with mock.patch.object(sup, "_delta_touches_tier2", return_value=False):
            sup.start_execution()
            self.assertTrue(self.hooks.merged_event.wait(90), self.store.read("/timeline"))

        # First pass ran all 4 parallel gates with delta_from=None.
        # Second pass (after implement retry) ran ONLY test-audit (delta_from=None)
        # and review-cascade (delta_from=<sha>); security and methodology-audit ran only ONCE!
        by_stage: dict[str, list[str | None]] = {}
        for name, dfrom in calls:
            by_stage.setdefault(name, []).append(dfrom)
        self.assertEqual(len(by_stage.get("security", [])), 1, calls)
        self.assertEqual(len(by_stage.get("methodology-audit", [])), 1, calls)
        self.assertEqual(len(by_stage.get("test-audit", [])), 2, calls)
        self.assertEqual(len(by_stage.get("review-cascade", [])), 2, calls)
        self.assertIsNone(by_stage["review-cascade"][0])
        self.assertIsNotNone(by_stage["review-cascade"][1])
        stages = self.store.read("/plan/tasks/a/stages")
        self.assertEqual(stages["security"]["provider"], "reused")
        self.assertEqual(stages["methodology-audit"]["provider"], "reused")

    def test_diff_only_stages_do_not_start_services_and_transient_gate_refusal_retries(self) -> None:
        t = task("a")
        t["dry_run_required"] = True
        sup = self.make([t], rigor="high")
        sup._gate_retry_interval = 0.02
        events: list[tuple[str, str]] = []
        refusal_once = {"n": 1}
        orig_run_stage = sup._run_stage

        def fake_start(tid: str, worktree: Path) -> str | None:
            events.append(("start", tid))
            if refusal_once["n"] > 0:
                refusal_once["n"] -= 1
                return "mongo: GATE refused job: rejected: held for a higher-priority waiting job (CPUs: free 2)"
            return None

        def fake_end(tid: str) -> None:
            events.append(("end", tid))

        def track_stage(task_, stage, level, worktree, findings):
            events.append(("stage", stage.name))
            return orig_run_stage(task_, stage, level, worktree, findings)

        sup._start_task_services = fake_start
        sup._end_task_services = fake_end
        sup._run_stage = track_stage
        sup.start_execution()
        self.assertTrue(self.hooks.merged_event.wait(90), self.store.read("/timeline"))
        self.assertEqual(refusal_once["n"], 0)
        # Expected sequence: start (refused), start (ok), stage implement, stage acceptance,
        # end (before parallel diff-only barrier), stage review-cascade, start (for dry-run),
        # stage dry-run, end (before merge), stage merge.
        self.assertEqual(
            events[:10],
            [
                ("start", "a"),
                ("start", "a"),
                ("stage", "implement"),
                ("stage", "acceptance"),
                ("end", "a"),
                ("stage", "review-cascade"),
                ("start", "a"),
                ("stage", "dry-run"),
                ("end", "a"),
                ("stage", "merge"),
            ],
        )
        self.assertEqual(sup.store.read("/requests") or {}, {})


if __name__ == "__main__":
    unittest.main()
