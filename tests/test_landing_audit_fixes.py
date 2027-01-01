"""Regression tests for landing speed, billing circuit-breaker, idle peer leases, and model provenance."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import ci_adapter, exhaustion, peer_coordination, tracking, worktrees as wt


class LandingAuditFixesTests(unittest.TestCase):
    def test_billing_error_circuit_breaks_for_24h(self) -> None:
        detail = (
            "ERROR: Claude Code can't use your Claude subscription, usually because a payment is past due "
            "· Pay or renew at https://claude.ai/settings/billing (exit 1)"
        )
        ev = exhaustion.detect_exhaustion(
            detail, provider="claude", model="claude-opus-5-5", exit_code=1,
            now=datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc),
        )
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.scope, "provider")
        self.assertEqual(ev.cooldown_seconds, exhaustion.BILLING_CIRCUIT_BREAK_S)

    def test_push_branch_uses_force_with_lease_after_best_effort_fetch(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(argv: list[str], cwd: Path):
            calls.append(list(argv))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        adapter = ci_adapter.CIAdapter(runner=fake_runner)
        adapter.push_branch(Path("/tmp"), "jbi/L02-B4b")
        self.assertEqual(len(calls), 2)
        self.assertIn("fetch", calls[0])
        self.assertIn("push", calls[1])
        self.assertIn("--force-with-lease", calls[1])

    def test_tracking_records_role_provider_pr_lineage_and_provenance_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            wt.init_repo(repo)
            (repo / "a.txt").write_text("v1\n", encoding="utf-8")
            base = wt.commit_all(repo, "init")
            assert base

            run_dir = root / "r-test-provenance"
            run_dir.mkdir()
            ledger = root / "model-provenance.jsonl"
            old_env = os.environ.get("JBI_PROVENANCE_LEDGER")
            os.environ["JBI_PROVENANCE_LEDGER"] = str(ledger)
            try:
                tr = tracking.Tracking(run_dir / "fleet.db")
                tr.ensure_task(task_id="T1", title="Task 1", goal="Ship T1",
                               owns=["a.txt"], branch="jbi/T1", worktree=repo, base_commit=base)
                tr.dispatch("T1", session_id="s-T1", owns=["a.txt"], branch="jbi/T1", worktree=repo)
                d1 = tr.renew_dispatch("T1", model="gemini-4-hydrogen-medium",
                                       role="implement", provider="agy")
                tr.record_cost(d1["dispatch_id"], input_tokens=1000, output_tokens=500)
                d2 = tr.renew_dispatch("T1", model="gemini-4-neon-medium",
                                       role="review-cascade", provider="agy")
                tr.record_cost(d2["dispatch_id"], input_tokens=2000, output_tokens=300)

                md = tr.format_model_lineage_markdown("T1")
                self.assertIn("## Model Lineage", md)
                self.assertIn("`implement` | `gemini-4-hydrogen-medium`", md)
                self.assertIn("`review-cascade` | `gemini-4-neon-medium`", md)

                head_sha = "1" * 40
                squash_sha = "2" * 40
                tr.record_ci("T1", pr_number=1251, head_sha=head_sha, base_commit=base,
                             service_reply={"job": "job-1"}, state="green", green_run="job-1")
                tr.record_merge("T1", pr_number=1251, head_sha=head_sha,
                                squash_sha=squash_sha, green_run="job-1")

                lines = ledger.read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(lines), 1)
                rec = json.loads(lines[0])
                self.assertEqual(rec["run_id"], "r-test-provenance")
                self.assertEqual(rec["task_id"], "T1")
                self.assertEqual(rec["pr_number"], 1251)
                self.assertEqual(rec["squash_sha"], squash_sha)
                self.assertEqual(len(rec["dispatches"]), 2)
                self.assertEqual(rec["dispatches"][0]["role"], "implement")
                self.assertEqual(rec["dispatches"][0]["provider"], "agy")
                self.assertEqual(rec["dispatches"][1]["model"], "gemini-4-neon-medium")
            finally:
                if old_env is None:
                    os.environ.pop("JBI_PROVENANCE_LEDGER", None)
                else:
                    os.environ["JBI_PROVENANCE_LEDGER"] = old_env

    def test_idle_peer_task_lease_does_not_block_sibling_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            wt.init_repo(repo)
            (repo / "lib.ts").write_text("v1\n", encoding="utf-8")
            base = wt.commit_all(repo, "init")
            assert base

            runs_root = root / "runs"
            self_run = runs_root / "r-wave7"
            peer_run = runs_root / "r-wave6"
            self_run.mkdir(parents=True)
            peer_run.mkdir(parents=True)

            # Live peer control.json pointing at current PID
            (peer_run / "control.json").write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")

            # Peer run.db with L02-B5a sitting idle in status='ready' and D06-B4c actively 'running'
            from jbi.store import Store
            Store(peer_run / "run.db", {
                "run": {"target": str(repo)},
                "plan": {
                    "tasks": {
                        "L02-B5a": {"id": "L02-B5a", "status": "ready"},
                        "D06-B4c": {"id": "D06-B4c", "status": "running"},
                    }
                },
            })
            tr = tracking.Tracking(peer_run / "fleet.db")
            tr.ensure_task(task_id="L02-B5a", title="L", goal="G",
                           owns=["lib.ts"], branch="jbi/L02-B5a", worktree=repo, base_commit=base)
            tr.dispatch("L02-B5a", session_id="s-L", owns=["lib.ts"], branch="jbi/L02-B5a", worktree=repo)
            tr.ensure_task(task_id="D06-B4c", title="D", goal="G",
                           owns=["other.ts"], branch="jbi/D06-B4c", worktree=repo, base_commit=base)
            tr.dispatch("D06-B4c", session_id="s-D", owns=["other.ts"], branch="jbi/D06-B4c", worktree=repo)

            mon = peer_coordination.PeerFleetMonitor(runs_root, self_run, repo, ttl_s=0.0)
            snap = mon.snapshot(force=True)
            held_ids = {pl.task_id for pl in snap.active_leases}
            self.assertNotIn("L02-B5a", held_ids)
            self.assertIn("D06-B4c", held_ids)


if __name__ == "__main__":
    unittest.main()
