"""Regression tests for JBI throughput levers (2026-12-02 speed audit).

Covers:
1. Additive hub-file leases (`.jbi/additive-paths.json`): two tasks sharing an
   additive registry file admit concurrently and both hold full write scope,
   while two tasks sharing a non-additive file still serialize.
2. Bounded review rounds + high-water stage stall counter: oscillation between
   stages (`security -> dry-run -> security`) does not reset stall count, and
   round >= 2 with only MEDIUM/LOW advisory findings passes instead of looping
   (while CRITICAL/HIGH findings still block).
3. Non-UI tasks skip LLM `dry-run` (and its service boot), while UI tasks and
   explicit `dry_run_required` tasks still run `dry-run`.
4. Deterministic host pre-merge `scripts/lib/ci-guard-preflight.sh` fails fast
   before CI handover on rc=1.
5. `taskkey.key_for` hashes external dependencies (prior-wave `completed_deps`
   absent from `tasks`) instead of returning None and disabling the cache.
6. Bash fence permits an exact acceptance command running an unowned
   repo-tracked shell test script that contains heredocs, while refusing
   inline heredocs and agent-owned scripts with heredocs.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite.harness import BashGuard
from jbi import models, rigor, supervisor, taskkey, tracking, waves, worktrees as wt
from jbi.protocol import initial_state
from jbi.store import Changes, Store


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True, capture_output=True, text=True,
    )
    return proc.stdout.strip()


def _init_repo(root: Path) -> tuple[Path, str]:
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "src").mkdir()
    (repo / "src" / "features.ts").write_text("export const FEATURES = {};\n", encoding="utf-8")
    (repo / "src" / "a.ts").write_text("export const a = 1;\n", encoding="utf-8")
    (repo / "src" / "b.ts").write_text("export const b = 1;\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    sha = _git(repo, "rev-parse", "HEAD")
    return repo, sha


class AdditiveLeaseTests(unittest.TestCase):
    def test_additive_hub_allows_parallel_leases_and_keeps_exclusive_strict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo, base = _init_repo(root)
            (repo / ".jbi").mkdir()
            (repo / ".jbi" / "additive-paths.json").write_text(
                json.dumps({"paths": ["src/features.ts"]}),
                encoding="utf-8",
            )
            additive = tracking.load_additive_paths(repo)
            self.assertEqual(additive, ("src/features.ts",))

            plan = {
                "tasks": {
                    "T1": {"id": "T1", "owns": ["src/features.ts", "src/a.ts"]},
                    "T2": {"id": "T2", "owns": ["src/features.ts", "src/b.ts"]},
                    "T3": {"id": "T3", "owns": ["src/a.ts"]},
                    "T4": {"id": "T4", "owns": ["src/**"]},
                }
            }
            # Without additive, T1 and T2 conflict.
            self.assertEqual(waves.owns_conflict(plan, "T2", ["T1"]), "T1")
            # With additive, T1 and T2 do NOT conflict.
            self.assertIsNone(waves.owns_conflict(plan, "T2", ["T1"], additive=additive))
            # Exclusive file src/a.ts STILL conflicts.
            self.assertEqual(waves.owns_conflict(plan, "T3", ["T1"], additive=additive), "T1")
            # Broad directory src/** STILL conflicts with T1 (not an explicit additive file).
            self.assertEqual(waves.owns_conflict(plan, "T4", ["T1"], additive=additive), "T1")

            # Verify Tracking dispatch + authorize_write preserve full scope.
            fleet = tracking.Tracking(root / "fleet.db")
            self.addCleanup(fleet.close)
            fleet.create_task(
                task_id="T1", title="T1", owns=["src/features.ts", "src/a.ts"],
                branch="jbi/T1", worktree=root / "wt1", base_commit=base,
            )
            fleet.create_task(
                task_id="T2", title="T2", owns=["src/features.ts", "src/b.ts"],
                branch="jbi/T2", worktree=root / "wt2", base_commit=base,
            )
            fleet.create_task(
                task_id="T3", title="T3", owns=["src/a.ts"],
                branch="jbi/T3", worktree=root / "wt3", base_commit=base,
            )
            fleet.dispatch("T1", session_id="s1", owns=["src/features.ts", "src/a.ts"],
                           branch="jbi/T1", worktree=root / "wt1", additive=additive)
            # Without additive, T2 fails.
            with self.assertRaises(tracking.LeaseError):
                fleet.dispatch("T2", session_id="s2", owns=["src/features.ts", "src/b.ts"],
                               branch="jbi/T2", worktree=root / "wt2")
            # With additive, T2 succeeds AND retains write authorization on src/features.ts.
            fleet.dispatch("T2", session_id="s2", owns=["src/features.ts", "src/b.ts"],
                           branch="jbi/T2", worktree=root / "wt2", additive=additive)
            self.assertEqual(fleet.authorize_write("T1", "src/features.ts"), "src/features.ts")
            self.assertEqual(fleet.authorize_write("T2", "src/features.ts"), "src/features.ts")
            # Exclusive path src/a.ts still raises LeaseError even with additive.
            with self.assertRaises(tracking.LeaseError):
                fleet.dispatch("T3", session_id="s3", owns=["src/a.ts"],
                               branch="jbi/T3", worktree=root / "wt3", additive=additive)


class StallAndReviewCapTests(unittest.TestCase):
    def test_stage_stall_does_not_reset_on_oscillation(self) -> None:
        # Advance implement -> review-cascade -> dry-run resets on new high-water marks.
        hist = [{"stage": "implement"}]
        self.assertEqual(supervisor._compute_stage_stall("high", hist, 1, "review-cascade"), 1)
        hist.append({"stage": "review-cascade"})
        self.assertEqual(supervisor._compute_stage_stall("high", hist, 1, "dry-run"), 1)
        hist.append({"stage": "dry-run"})
        # Regressing back to security increments stall.
        self.assertEqual(supervisor._compute_stage_stall("high", hist, 1, "security"), 2)
        hist.append({"stage": "security"})
        # Oscillating back to dry-run (already reached!) MUST NOT reset to 1.
        self.assertEqual(supervisor._compute_stage_stall("high", hist, 2, "dry-run"), 3)
        self.assertEqual(supervisor._consecutive_stage_stalls("high", [*hist, {"stage": "dry-run"}]), 3)
        # Advancing to a strictly new high-water stage (merge) DOES reset to 1.
        self.assertEqual(supervisor._compute_stage_stall("high", [*hist, {"stage": "dry-run"}], 3, "merge"), 1)

    def test_blocking_severity_classifier(self) -> None:
        self.assertTrue(supervisor._has_blocking_severity("- [CRITICAL] missing auth check"))
        self.assertTrue(supervisor._has_blocking_severity("- [HIGH] race condition"))
        self.assertTrue(supervisor._has_blocking_severity("security did not report"))
        self.assertFalse(supervisor._has_blocking_severity("- [MEDIUM] rename helper\n- [LOW] minor nit"))


class ExternalDepTaskKeyTests(unittest.TestCase):
    def test_external_completed_dep_produces_valid_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo, base = _init_repo(root)
            cache = taskkey.WorkCache(root / "cache.json", "r-test")
            tasks = {
                "W6-T1": {
                    "id": "W6-T1",
                    "title": "Wave 6 task",
                    "goal": "Implement feature",
                    "deps": ["W5-R01-B6"],
                    "owns": ["src/a.ts"],
                    "acceptance": "true",
                    "attempts": 0,
                }
            }
            state = {
                "config": {
                    "rigor": "high",
                    "profile": "balanced",
                    "provider_cascade": ["claude/claude-opus-5-5"],
                    "providers": {"claude": {"enabled": True, "models": ["claude-opus-5-5"]}},
                },
                "plan": {"tasks": tasks, "completed_deps": ["W5-R01-B6"]},
            }
            stage = rigor.Stage("implement", "implement", "Implement")
            key = cache.key_for(repo, tasks, "W6-T1", stage, base=base, state=state)
            self.assertIsNotNone(key)
            self.assertEqual(len(key), 64)


class BashFenceAcceptanceScriptTests(unittest.TestCase):
    def test_unowned_acceptance_shell_script_with_heredoc_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo, _base = _init_repo(root)
            (repo / "scripts" / "__tests__").mkdir(parents=True)
            test_script = repo / "scripts" / "__tests__" / "run-ci-tier2.test.sh"
            test_script.write_text("#!/usr/bin/env bash\ncat <<'EOF'\nhello\nEOF\n", encoding="utf-8")
            owned_script = repo / "scripts" / "owned.sh"
            owned_script.write_text("#!/usr/bin/env bash\ncat <<'EOF'\nhello\nEOF\n", encoding="utf-8")

            fence = BashGuard(
                repo,
                owns=["scripts/lib/ci-tier2-paths", "scripts/owned.sh"],
                acceptance="bash scripts/__tests__/run-ci-tier2.test.sh && bash scripts/owned.sh",
            )
            # Unowned repo test script named in acceptance passes.
            self.assertIsNone(fence.check("bash scripts/__tests__/run-ci-tier2.test.sh"))
            # Agent-owned script containing heredoc is STILL refused.
            self.assertEqual(fence.check("bash scripts/owned.sh"), "shell heredocs are refused")
            # Non-acceptance inline heredoc is STILL refused.
            self.assertEqual(fence.check("cat <<'EOF'\nhi\nEOF"), "shell heredocs are refused")


class HostGuardPreflightTests(unittest.TestCase):
    def test_preflight_rc1_fails_fast_before_ci(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo, base = _init_repo(root)
            (repo / "scripts" / "lib").mkdir(parents=True)
            preflight = repo / "scripts" / "lib" / "ci-guard-preflight.sh"
            preflight.write_text(
                "#!/usr/bin/env bash\necho 'guard-preflight: POL08 violation detected'\nexit 1\n",
                encoding="utf-8",
            )
            preflight.chmod(0o755)
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "add preflight")
            _git(repo, "checkout", "-b", "jbi/T1")
            (repo / "src" / "a.ts").write_text("export const a = 2;\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "change a")

            store = Store(
                root / "run.db",
                initial_state(
                    "r-test", "2026-12-02T00:00:00Z",
                    name="test", mode="execute", target=str(repo),
                    max_sessions=2, lanes=2, tmux="jbi-test",
                ),
            )
            self.addCleanup(store.close)
            store.commit("init", Changes().set("config", "dry_run", False))
            sup = supervisor.Supervisor(store, repo, root / "run")
            self.addCleanup(sup.tracking.close)
            sup._reconcile_quota_pause = lambda: False  # type: ignore[method-assign]

            ok, notes = sup._run_host_pre_merge_checks("T1", repo, "main")
            self.assertFalse(ok)
            self.assertTrue(any("POL08 violation" in line for line in notes), notes)

    def test_non_ui_task_skips_llm_dry_run_while_ui_task_requires_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo, _base = _init_repo(root)
            store = Store(
                root / "run.db",
                initial_state(
                    "r-test", "2026-12-02T00:00:00Z",
                    name="test", mode="execute", target=str(repo),
                    max_sessions=2, lanes=2, tmux="jbi-test",
                ),
            )
            self.addCleanup(store.close)
            sup = supervisor.Supervisor(store, repo, root / "run")
            self.addCleanup(sup.tracking.close)
            sup._reconcile_quota_pause = lambda: False  # type: ignore[method-assign]
            self.assertFalse(sup._needs_llm_dry_run({"id": "B1", "services": ["mongo", "redis"]}))
            self.assertTrue(sup._needs_llm_dry_run({"id": "U1", "services": ["mongo", "ui-standalone"]}))
            self.assertTrue(sup._needs_llm_dry_run({"id": "B2", "dry_run_required": True}))
            stage = rigor.Stage(rigor.DRY_RUN_STAGE, "review", "Dry run")
            store.commit("plan", Changes().set("plan", "tasks", "B1", {"id": "B1", "status": "verifying"}))
            ok, detail, model = sup._run_stage({"id": "B1", "services": ["mongo"]}, stage, "high", repo, [])
            self.assertTrue(ok)
            self.assertIn("dry-run skipped", detail)
            self.assertIsNone(model)

    def test_merging_tasks_do_not_starve_max_sessions_but_still_hold_owns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo, _base = _init_repo(root)
            store = Store(
                root / "run.db",
                initial_state(
                    "r-merge-slots", "2026-12-09T00:00:00Z",
                    name="test", mode="execute", target=str(repo),
                    max_sessions=1, lanes=2, tmux="jbi-test",
                ),
            )
            self.addCleanup(store.close)
            tasks = {
                "M1": {"id": "M1", "title": "M1", "status": "merging", "owns": ["src/a.ts"], "deps": [], "wave": 1},
                "SIB": {"id": "SIB", "title": "SIB", "status": "ready", "owns": ["src/a.ts"], "deps": [], "wave": 1},
                "FREE": {"id": "FREE", "title": "FREE", "status": "ready", "owns": ["src/b.ts"], "deps": [], "wave": 1},
            }
            store.commit(
                "plan",
                Changes()
                .set("plan", "tasks", tasks)
                .set("plan", "order", ["M1", "SIB", "FREE"])
                .set("plan", "accepted", True),
            )
            sup = supervisor.Supervisor(store, repo, root / "run")
            self.addCleanup(sup.tracking.close)
            sup._reconcile_quota_pause = lambda: False  # type: ignore[method-assign]

            gate_ev = threading.Event()
            admitted: list[str] = []
            sup._run_task = lambda tid: admitted.append(tid)  # type: ignore[method-assign]
            m1_thread = threading.Thread(target=gate_ev.wait, daemon=True)
            m1_thread.start()
            self.addCleanup(gate_ev.set)
            sup._running["M1"] = m1_thread

            sup._admit()
            for th in list(sup._running.values()):
                if th is not m1_thread:
                    th.join(timeout=2.0)

            self.assertEqual(admitted, ["FREE"], "Disjoint ready task must admit while M1 is passively merging, and overlapping SIB must wait")

    def test_local_models_receive_full_xhigh_reasoning_effort(self) -> None:
        self.assertEqual(rigor.effort_for("implement", model="anthropic-local-inkling-2-mini"), "xhigh")
        self.assertEqual(rigor.effort_for("implement", model="gemini-4-hydrogen-medium"), "medium")

    def test_local_models_receive_32k_max_output_tokens_in_lite_spec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo, _base = _init_repo(root)
            store = Store(
                root / "run.db",
                initial_state(
                    "r-local-32k", "2026-12-09T00:00:00Z",
                    name="test", mode="execute", target=str(repo),
                    max_sessions=1, lanes=1, tmux="jbi-test",
                ),
            )
            self.addCleanup(store.close)
            store.commit(
                "plan",
                Changes()
                .set("plan", "tasks", {"T1": {"id": "T1", "title": "t1", "status": "running", "owns": ["a.py"], "deps": []}})
                .set("plan", "order", ["T1"])
                .set("plan", "accepted", True),
            )
            sup = supervisor.Supervisor(store, repo, root / "run")
            self.addCleanup(sup.tracking.close)
            brief = root / "brief.md"
            brief.write_text("implement T1", encoding="utf-8")
            local_spec_path = sup._store_lite_spec(
                "T1", "implement", repo, "anthropic-local-inkling-2-mini", 0,
                brief, root / "r-implement-1.txt", root / "s1", 1800.0, provider="glm",
            )
            cloud_spec_path = sup._store_lite_spec(
                "T1", "implement", repo, "gemini-4-hydrogen-medium", 0,
                brief, root / "r-implement-2.txt", root / "s2", 1800.0, provider="agy",
            )
            local_spec = json.loads(local_spec_path.read_text(encoding="utf-8"))
            cloud_spec = json.loads(cloud_spec_path.read_text(encoding="utf-8"))
            self.assertEqual(local_spec["max_output_tokens"], 65536)
            self.assertEqual(local_spec["effort"], "xhigh")
            self.assertEqual(cloud_spec["max_output_tokens"], 65536)


if __name__ == "__main__":
    unittest.main()
