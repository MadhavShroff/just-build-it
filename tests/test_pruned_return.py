"""Real-function tests for Item (6): free return of pruned plain files through existing widening."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import peer_coordination as pc, protocol, tracking as tracking_mod, waves, worktrees as wt
from jbi.store import Changes, Store, now
from jbi.supervisor import Supervisor


class _NoopHooks:
    def bootstrap_finished(self, ok, detail, commit):
        pass

    def task_merged(self, task, commit, patch):
        pass

    def wave_completed(self, wave):
        pass

    def all_merged(self):
        pass

    def stopped(self, mode):
        pass


def _make_sup(
    runs_root: Path,
    repo: Path,
    tasks: list[dict],
    *,
    name: str,
    rigor_level: str = "vibe",
    ttl_s: float = 15.0,
) -> tuple[Supervisor, Store]:
    run_dir = runs_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    state = protocol.initial_state(
        name, now(), name=name, mode="feature", target=str(repo),
        max_sessions=2, lanes=1, tmux="",
    )
    state["config"]["rigor"] = rigor_level
    state["config"]["dry_run"] = False
    store = Store(run_dir / "run.db", state)
    plan = waves.compile_plan(tasks, 1)
    store.commit(
        "plan.updated",
        Changes()
        .replace("plan", plan)
        .replace("run", "phase", "execute")
        .set("bootstrap", "branch", "main")
        .set("bootstrap", "base_branch", "main"),
        {},
    )
    sup = Supervisor(store, _NoopHooks(), run_dir, repo=repo, use_tmux=False)
    sup._reconcile_quota_pause = lambda: False
    sup._peer_monitor = pc.PeerFleetMonitor(runs_root, run_dir, repo, ttl_s=ttl_s)
    return sup, store


def test_pruned_file_returns_free_past_cap_over_2500_lines_and_cross_module(tmp_path: Path) -> None:
    """A pruned >2,500-line cross-module file returns free at 6/6 cap and re-enables writes."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    auth_own = "tangram-backend/nest-backend/src/modules/auth/auth.service.ts"
    billing_huge = "tangram-backend/nest-backend/src/modules/billing/big-billing.ts"
    same_mod_specs = [
        f"tangram-backend/nest-backend/src/modules/auth/__tests__/s{i}.spec.ts" for i in range(7)
    ]
    for rel in (auth_own, *same_mod_specs):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("export const x = 1;\n", encoding="utf-8")
    (repo / billing_huge).parent.mkdir(parents=True, exist_ok=True)
    (repo / billing_huge).write_text("export const b = 1;\n" + ("// pad\n" * 2505), encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    runs_root = tmp_path / "runs"
    sup, store = _make_sup(
        runs_root, repo,
        [{
            "id": "A", "title": "Task A", "goal": "Auth and billing", "deps": [],
            "owns": [auth_own, billing_huge], "acceptance": "true",
        }],
        name="free-return",
        rigor_level="fast",
    )
    sup._sync_with_origin_base = lambda tid, worktree, base: (True, [])
    sup._capability_preflight = lambda tid: True
    try:
        seen = {"step": 0, "saw_restored_write": False}

        def fake_run_stage(task_doc, stage, level, worktree, findings):
            if stage.name == "implement":
                seen["step"] += 1
                if seen["step"] == 1:
                    # Edit auth_own only -> implement commits clean HEAD -> billing_huge is pruned.
                    (worktree / auth_own).write_text("export const x = 2;\n", encoding="utf-8")
                    wt.commit_all(worktree, "edit auth only")
                    return True, "BRIEF A | ok | PASS", "sim"
                if seen["step"] == 2:
                    # Fill all 6 agent widening slots with same-module specs.
                    return False, "\n".join(f"FAIL {p}" for p in same_mod_specs[:6]), "sim"
                if seen["step"] == 3:
                    # At 6/6 cap, ask for pruned huge cross-module file + 7th non-pruned spec.
                    assert len(store.read("/plan/tasks/A/auto_widened_owns") or []) == 6
                    assert billing_huge in (store.read("/plan/tasks/A/pruned_owns") or [])
                    with pytest.raises(tracking_mod.LeaseError):
                        sup.tracking.authorize_write("A", billing_huge)
                    return False, f"OUT_OF_SCOPE [{billing_huge}]: need pruned billing file back", "sim"
                if seen["step"] == 4:
                    # billing_huge is back, writable again, spent 0 cap slots; 7th non-pruned spec is still refused.
                    sup.tracking.authorize_write("A", billing_huge)
                    seen["saw_restored_write"] = True
                    return False, f"OUT_OF_SCOPE [{same_mod_specs[6]}]: seventh non-pruned file", "sim"
                sup._stopping = "quit"
                return False, "stop", "sim"
            if stage.name == "acceptance":
                # Trigger implement attempt 2 right after post-implement prune ran.
                assert store.read("/plan/tasks/A/pruned_owns") == [billing_huge]
                assert billing_huge not in store.read("/plan/tasks/A/owns")
                return False, "acceptance triggers fix", None
            sup._stopping = "quit"
            return False, "stop", None

        sup._run_stage = fake_run_stage
        sup._run_task_body("A")

        assert seen["saw_restored_write"] is True
        owns_final = set(store.read("/plan/tasks/A/owns") or [])
        lease_final = set(
            [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "A" and r["released_at"] is None][0]["owns"]
        )
        assert billing_huge in owns_final
        assert billing_huge in lease_final
        assert store.read("/plan/tasks/A/pruned_owns") == []
        assert store.read("/plan/tasks/A/auto_widened_owns") == same_mod_specs[:6]
        assert same_mod_specs[6] not in owns_final
        assert (store.read("/plan/tasks/A/diagnosis") or {}).get("due") is True
    finally:
        sup.tracking.close()
        store.close()


def test_pruned_file_return_blocks_reads_companion_and_waits_for_live_peer_run(tmp_path: Path) -> None:
    """Restoring a pruned file refuses `reads` companions and waits cleanly on a peer run despite 15s cache TTL."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    (repo / "src").mkdir(parents=True)
    (repo / "src/alpha.ts").write_text("export const a = 1;\n", encoding="utf-8")
    (repo / "src/beta.ts").write_text("export const b = 1;\n", encoding="utf-8")
    (repo / "src/beta.helpers.ts").write_text("export const bh = 1;\n", encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    runs_root = tmp_path / "runs"
    sup1, store1 = _make_sup(
        runs_root, repo,
        [{
            "id": "A", "title": "Task A", "goal": "Edit alpha", "deps": [],
            "owns": ["src/alpha.ts", "src/beta.ts"], "reads": ["src/beta.helpers.ts"], "acceptance": "true",
        }],
        name="run1",
        ttl_s=15.0,
    )
    sup2, store2 = _make_sup(
        runs_root, repo,
        [{
            "id": "B", "title": "Task B", "goal": "Edit beta", "deps": [],
            "owns": ["src/beta.ts"], "acceptance": "true",
        }],
        name="run2",
        ttl_s=15.0,
    )
    sup1.sibling_lease_poll_interval = 0.05
    try:
        # Mark run2 live with current PID so PeerFleetMonitor reads its fleet.db.
        (sup2.run_dir / "control.json").write_text(json.dumps({"pid": os.getpid(), "port": 1}), encoding="utf-8")

        wt_a = wt.create_worktree(repo, "A", base, sup1.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup1._task_lease("A", wt_a)
        sup1._task_update("A", status="running")

        # Prime run1's 15-second peer cache BEFORE run2 leases src/beta.ts.
        assert sup1._peer_monitor.snapshot().active_leases == ()

        # Run 1 edits src/alpha.ts and prunes src/beta.ts.
        (wt_a / "src/alpha.ts").write_text("export const a = 2;\n", encoding="utf-8")
        wt.commit_all(wt_a, "edit alpha")
        assert sup1._prune_unedited_owns("A", wt_a, "vibe") == ["src/beta.ts"]

        # Run 2 immediately leases src/beta.ts and marks Task B running.
        wt_b = wt.create_worktree(repo, "B", base, sup2.run_dir / "worktrees")
        wt.pin_git_metadata(wt_b, repo)
        sup2._task_lease("B", wt_b)
        sup2._task_update("B", status="running")

        # Reads companion of pruned file is still refused.
        refused_ro: list[str] = []
        w_ro, c_ro = sup1._widen_unleased_or_collect_conflicts(
            "A", ["src/beta.helpers.ts"], enforce_agent_cap=True, worktree=wt_a, out_refused=refused_ro
        )
        assert w_ro == [] and c_ro == [] and refused_ro == ["src/beta.helpers.ts"]

        # Restoring pruned src/beta.ts forces a fresh peer snapshot inside _lease_turn and sees run2:B!
        w_beta, c_beta = sup1._widen_unleased_or_collect_conflicts(
            "A", ["src/beta.ts"], enforce_agent_cap=True, worktree=wt_a
        )
        assert w_beta == []
        assert c_beta == [("src/beta.ts", "run2:B")]

        # Release run2's lease in the background; run1 waits cleanly and restores src/beta.ts for free.
        release_err: list[Exception] = []

        def release_run2() -> None:
            time.sleep(0.1)
            try:
                sup2.tracking.release("B", reason="abandon", abandon=True, repository=repo)
                sup2._task_update("B", status="paused")
            except Exception as exc:
                release_err.append(exc)

        th = threading.Thread(target=release_run2, daemon=True)
        th.start()
        waited_ok = sup1._wait_for_sibling_leases("A", c_beta)
        th.join(timeout=3.0)

        assert release_err == []
        assert waited_ok is True
        assert "src/beta.ts" in store1.read("/plan/tasks/A/owns")
        assert store1.read("/plan/tasks/A/pruned_owns") == []
        assert not (store1.read("/plan/tasks/A/auto_widened_owns") or [])
        sup1.tracking.authorize_write("A", "src/beta.ts")
    finally:
        sup1.tracking.close()
        sup2.tracking.close()
        store1.close()
        store2.close()


def test_pruned_file_returns_free_via_registry_fix_notes(tmp_path: Path) -> None:
    """A registry fix note targeting a pruned >2,500-line cross-module file at 6/6 cap restores it free."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    auth_own = "tangram-backend/nest-backend/src/modules/auth/auth.service.ts"
    billing_huge = "tangram-backend/nest-backend/src/modules/billing/big-reg.ts"
    prior_six = [f"tangram-backend/nest-backend/src/modules/auth/__tests__/r{i}.spec.ts" for i in range(6)]
    for rel in (auth_own, *prior_six):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("export const x = 1;\n", encoding="utf-8")
    (repo / billing_huge).parent.mkdir(parents=True, exist_ok=True)
    (repo / billing_huge).write_text("export const r = 1;\n" + ("// pad\n" * 2505), encoding="utf-8")
    (repo / ".jbi").mkdir(exist_ok=True)
    (repo / ".jbi/registry-tests.json").write_text(json.dumps({"groups": [{
        "cwd": "tangram-backend/nest-backend",
        "runner": "true",
        "when": ["tangram-backend/nest-backend/"],
        "tests": ["src/reg.spec.ts"],
        "fixes": [{"test": "reg.spec.ts", "file": billing_huge, "do": "Update billing registry."}],
    }]}), encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    sup, store = _make_sup(
        tmp_path / "runs", repo,
        [{
            "id": "A", "title": "Task A", "goal": "Auth work", "deps": [],
            "owns": [auth_own, billing_huge, *prior_six], "acceptance": "true",
        }],
        name="reg-free-return",
    )
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)
        sup._task_update("A", auto_widened_owns=list(prior_six))

        # Edit auth_own and prior_six (or just auth_own + keep prior_six touched) so only billing_huge prunes.
        (wt_a / auth_own).write_text("export const x = 2;\n", encoding="utf-8")
        for s in prior_six:
            (wt_a / s).write_text("export const x = 2;\n", encoding="utf-8")
        wt.commit_all(wt_a, "edit auth and specs")
        assert sup._prune_unedited_owns("A", wt_a, "vibe") == [billing_huge]
        assert billing_huge not in store.read("/plan/tasks/A/owns")

        notes = sup._registry_fix_notes("A", "registry tests failed: reg.spec.ts")
        assert notes == [f"Update billing registry. File: {billing_huge} (you own it)."]
        assert billing_huge in store.read("/plan/tasks/A/owns")
        assert store.read("/plan/tasks/A/pruned_owns") == []
        assert store.read("/plan/tasks/A/auto_widened_owns") == prior_six
        sup.tracking.authorize_write("A", billing_huge)
    finally:
        sup.tracking.close()
        store.close()


def test_pruned_plain_file_in_acceptance_stack_trace_counts_and_reaches_diagnosis(tmp_path: Path) -> None:
    """A pruned plain file named in an acceptance stack trace never causes a zero-attempt loop."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    (repo / "src").mkdir(parents=True)
    (repo / "src/alpha.ts").write_text("export const a = 1;\n", encoding="utf-8")
    (repo / "src/beta.ts").write_text("export const b = 1;\n", encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    sup, store = _make_sup(
        tmp_path / "runs", repo,
        [{
            "id": "A", "title": "Task A", "goal": "Edit alpha", "deps": [],
            "owns": ["src/alpha.ts", "src/beta.ts"], "acceptance": "true",
        }],
        name="prune-trace-loop",
        rigor_level="fast",
    )
    sup._sync_with_origin_base = lambda tid, worktree, base: (True, [])
    sup._capability_preflight = lambda tid: True
    sup._frontier_escalation_available = lambda: False
    try:
        counts = {"implement": 0, "acceptance": 0}

        def fake_run_stage(task_doc, stage, level, worktree, findings):
            if stage.name == "implement":
                counts["implement"] += 1
                if counts["implement"] > 8:
                    sup._stopping = "quit"
                    return False, "loop safety stop", "sim"
                (worktree / "src/alpha.ts").write_text(
                    f"export const a = {counts['implement'] + 1};\n", encoding="utf-8"
                )
                wt.commit_all(worktree, f"edit alpha {counts['implement']}")
                return True, "BRIEF A | ok | PASS", "sim"
            if stage.name == "acceptance":
                counts["acceptance"] += 1
                assert "src/beta.ts" in (store.read("/plan/tasks/A/pruned_owns") or [])
                return False, "exit 1\nError: boom\n    at fn (src/beta.ts:1:1)\n", None
            sup._stopping = "quit"
            return False, "stop", None

        sup._run_stage = fake_run_stage
        sup._run_task_body("A")

        task_after = store.read("/plan/tasks/A") or {}
        assert counts["implement"] <= 3
        assert counts["acceptance"] <= 3
        assert int(task_after.get("attempts") or 0) == counts["acceptance"]
        assert int(task_after.get("stage_stall_count") or 0) == counts["acceptance"]
        assert (task_after.get("diagnosis") or {}).get("due") is True
    finally:
        sup.tracking.close()
        store.close()


def test_pruned_spec_restore_prune_cycle_counts_attempts_and_reaches_diagnosis(tmp_path: Path) -> None:
    """Restoring a pruned file on repeated failure counts attempts and stalls until diagnosis."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    (repo / "src").mkdir(parents=True)
    (repo / "src/alpha.ts").write_text("export const a = 1;\n", encoding="utf-8")
    (repo / "src/beta.spec.ts").write_text("it('b', () => {});\n", encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    sup, store = _make_sup(
        tmp_path / "runs", repo,
        [{
            "id": "A", "title": "Task A", "goal": "Edit alpha", "deps": [],
            "owns": ["src/alpha.ts", "src/beta.spec.ts"], "acceptance": "true",
        }],
        name="prune-spec-loop",
        rigor_level="fast",
    )
    sup._sync_with_origin_base = lambda tid, worktree, base: (True, [])
    sup._capability_preflight = lambda tid: True
    sup._frontier_escalation_available = lambda: False
    try:
        counts = {"implement": 0, "acceptance": 0}
        saw_restored_in_round2 = {"ok": False}

        def fake_run_stage(task_doc, stage, level, worktree, findings):
            if stage.name == "implement":
                counts["implement"] += 1
                if counts["implement"] == 2:
                    saw_restored_in_round2["ok"] = "src/beta.spec.ts" in (task_doc.get("owns") or [])
                if counts["implement"] > 8:
                    sup._stopping = "quit"
                    return False, "loop safety stop", "sim"
                # Still edits only alpha.ts, so beta.spec.ts prunes again after implement passes.
                (worktree / "src/alpha.ts").write_text(
                    f"export const a = {counts['implement'] + 1};\n", encoding="utf-8"
                )
                wt.commit_all(worktree, f"edit alpha {counts['implement']}")
                return True, "BRIEF A | ok | PASS", "sim"
            if stage.name == "acceptance":
                counts["acceptance"] += 1
                assert "src/beta.spec.ts" in (store.read("/plan/tasks/A/pruned_owns") or [])
                return False, f"exit 1\nFAIL src/beta.spec.ts\nAssertion {counts['acceptance']} failed\n", None
            sup._stopping = "quit"
            return False, "stop", None

        sup._run_stage = fake_run_stage
        sup._run_task_body("A")

        task_after = store.read("/plan/tasks/A") or {}
        assert saw_restored_in_round2["ok"] is True
        assert counts["implement"] <= 3
        assert counts["acceptance"] <= 3
        assert int(task_after.get("attempts") or 0) == counts["acceptance"]
        assert int(task_after.get("stage_stall_count") or 0) == counts["acceptance"]
        assert not (task_after.get("auto_widened_owns") or [])
        assert (task_after.get("diagnosis") or {}).get("due") is True
    finally:
        sup.tracking.close()
        store.close()
