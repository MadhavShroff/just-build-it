"""Unit tests for autonomous frontier escalation and conflict/scope-gap resolution."""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import model_slots, models, protocol, rigor, supervisor, waves
from jbi import worktrees as wt
from jbi.store import Changes, Store
from jbi.supervisor import (
    Supervisor,
    _is_protected_infra_path,
    _is_safe_widenable_path,
    _is_shared_registry_path,
)


class _NoopHooks:
    def bootstrap_finished(self, *args):
        pass

    task_merged = wave_completed = all_merged = stopped = bootstrap_finished


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c", "protocol.file.allow=always",
            "-c", "core.hooksPath=/dev/null",
            "-c", "user.name=jbi-test",
            "-c", "user.email=jbi@localhost",
            "-C", str(cwd),
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )


def _make_repo_with_origin(tmp: Path, branch: str = "develop") -> tuple[Path, Path, str]:
    origin = tmp / "origin.git"
    _git(tmp, "init", "-q", "--bare", str(origin))
    repo = tmp / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", branch)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    base = wt.commit_all(repo, "base")
    assert base is not None
    _git(repo, "remote", "add", "origin", str(origin))
    _git(repo, "push", "-q", "origin", f"{branch}:{branch}")
    return origin, repo, base


def _advance_origin(tmp: Path, origin: Path, rel_path: str, content: str, branch: str = "develop") -> str:
    clone = tmp / f"pusher-{time.monotonic_ns()}"
    _git(tmp, "clone", "-q", str(origin), str(clone))
    _git(clone, "checkout", "-q", "-B", branch, f"origin/{branch}")
    target = clone / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git(clone, "add", rel_path)
    _git(clone, "commit", "-qm", f"advance {rel_path}")
    _git(clone, "push", "-q", "origin", f"{branch}:{branch}")
    sha = wt.head(clone, "HEAD")
    assert sha is not None
    return sha


def _make_supervisor(
    tmp: Path,
    repo: Path,
    tasks: list[dict],
    *,
    rigor_level: str = "fast",
    name: str = "run",
    base_branch: str = "develop",
    enable_agy: bool = True,
) -> tuple[Supervisor, Store]:
    run_dir = tmp / name
    run_dir.mkdir(parents=True, exist_ok=True)
    state = protocol.initial_state(
        f"r-{name}",
        "now",
        name="demo",
        mode="existing",
        target=str(repo),
        max_sessions=2,
        lanes=1,
        tmux="",
    )
    state["config"]["rigor"] = rigor_level
    state["config"]["role_cascades"] = {
        "implement": [
            {"provider": "glm", "model": "glm-5-4"},
            {"provider": "agy", "model": "gemini-4-hydrogen-medium"},
            {"provider": "claude", "model": "anthropic-local-inkling-2-mini"},
        ],
        "review": [
            {"provider": "agy", "model": "gemini-4-neon-high"},
        ],
    }
    state["accounts"]["glm"] = {"enabled": True, "status": "ok"}
    state["accounts"]["claude"] = {"enabled": True, "status": "ok"}
    state["accounts"]["agy"] = {"enabled": enable_agy, "status": "ok"}
    state["bootstrap"]["branch"] = base_branch
    state["bootstrap"]["base_branch"] = base_branch
    state["plan"] = waves.compile_plan(tasks, 1)
    store = Store(run_dir / "run.db", state)
    sup = Supervisor(store, _NoopHooks(), run_dir, repo, use_tmux=False)
    sup.branch = base_branch
    sup.base_branch = base_branch
    sup.ci_poll_interval = 0.02
    sup.sibling_lease_poll_interval = 0.02
    sup._slot_poll_interval = 0.02
    sup.model_slots = model_slots.ModelSlotPool(slots_dir=run_dir / "slots")
    return sup, store


# ---- 1. Automatic Frontier Escalation on Repeat implement Failure ---------------


def test_repeat_signature_on_glm_escalates_to_neon_high_one_time(tmp_path: Path) -> None:
    # Founder order 2026-12-24: one frontier attempt on a repeat failure (was 2).
    assert rigor.FRONTIER_ESCALATION_ATTEMPTS == 1
    _origin, repo, base = _make_repo_with_origin(tmp_path)
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="vibe",
        name="esc-pass",
    )
    try:
        # Normal first-attempt implement cascade must NOT include gemini-4-neon-high.
        state = store.snapshot()[1]
        normal_candidates = models.ordered_candidates(state, "implement", task=store.read("/plan/tasks/T1"))
        assert [(c.provider, c.model) for c in normal_candidates] == [
            ("glm", "glm-5-4"),
            ("agy", "gemini-4-hydrogen-medium"),
            ("claude", "anthropic-local-inkling-2-mini"),
        ]

        dispatched: list[tuple[str, str]] = []
        counts_seen: list[int] = []

        def fake_agent_stage_with_choice(task, stage, worktree, findings, *, state, choice, discard=True, delta_from=None):
            dispatched.append((choice.provider, choice.model))
            counts_seen.append(int(task.get("frontier_escalation_count", 0) or 0))
            if len(dispatched) <= 2:
                return False, "TypeError: Cannot read properties of undefined (reading 'foo')", choice.model
            return True, "fixed cleanly", choice.model

        sup._agent_stage_with_choice = fake_agent_stage_with_choice
        sup._merge = MagicMock(return_value=True)
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))
        sup._open_request = MagicMock()

        sup._run_task_body("T1")

        # Attempts 1 & 2 ran on glm-5-4; attempt 3 escalated to agy/gemini-4-neon-high.
        assert dispatched == [
            ("glm", "glm-5-4"),
            ("glm", "glm-5-4"),
            ("claude", "claude-opus-5-6"),
        ]
        assert counts_seen == [0, 0, 1]
        # Stage advance reset frontier_escalation_count to 0 and never opened a human request.
        assert store.read("/plan/tasks/T1/frontier_escalation_count") == 0
        assert store.read("/plan/tasks/T1/frontier_escalate") is False
        sup._open_request.assert_not_called()
        sup._merge.assert_called_once()
    finally:
        store.close()
        sup.tracking.close()


def test_repeat_signature_opens_request_after_one_failed_frontier_escalation(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path)
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="vibe",
        name="esc-exhaust",
    )
    try:
        dispatched: list[tuple[str, str]] = []

        def fake_agent_stage_with_choice(task, stage, worktree, findings, *, state, choice, discard=True, delta_from=None):
            dispatched.append((choice.provider, choice.model))
            return False, "SyntaxError: persistent failure signature", choice.model

        sup._agent_stage_with_choice = fake_agent_stage_with_choice
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))

        sup._task_update("T1", diagnosis={"count": rigor.DIAGNOSIS_MAX})      # the diagnoses are used up
        sup._run_task_body("T1")

        # Exactly 2 non-frontier + 1 frontier escalation, then stops (no infinite loop).
        assert dispatched == [
            ("glm", "glm-5-4"),
            ("glm", "glm-5-4"),
            ("claude", "claude-opus-5-6"),
        ]
        assert store.read("/plan/tasks/T1/status") == "request"
        assert store.read("/plan/tasks/T1/frontier_escalation_count") == 1
        assert store.read("/plan/tasks/T1/frontier_escalate") is False
        requests = store.read("/requests") or {}
        assert len(requests) == 1
        req_body = next(iter(requests.values()))["body"]
        assert "1 frontier escalations" in req_body

        # Operator retry resets frontier_escalation_count back to 0.
        sup.control("T1", "retry")
        assert store.read("/plan/tasks/T1/frontier_escalation_count") == 0
        assert store.read("/plan/tasks/T1/frontier_escalate") is False
        assert store.read("/plan/tasks/T1/status") == "ready"
    finally:
        store.close()
        sup.tracking.close()


def test_frontier_escalation_falls_back_to_opus_when_neon_high_cooling_never_carbon(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path)
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="vibe",
        name="esc-opus-fallback",
    )
    try:
        # Ensure Gemini Carbon is never in the frontier escalation ladder.
        assert all("gemini-4-carbon" not in m.casefold() for _p, m in rigor.FRONTIER_ESCALATION_MODELS)

        sup.cooldowns.mark("claude/claude-opus-5-6", 300.0, reason="429")
        sup.cooldowns.mark("agy/gemini-4-neon-high", 300.0, reason="429")
        choice = sup._select_frontier_choice(store.snapshot()[1])
        assert (choice.provider, choice.model) == ("agy", "claude-opus-5-5-high")

        dispatched: list[tuple[str, str]] = []

        def fake_agent_stage_with_choice(task, stage, worktree, findings, *, state, choice, discard=True, delta_from=None):
            dispatched.append((choice.provider, choice.model))
            if len(dispatched) <= 2:
                return False, "ERR_REPEAT_SAME", choice.model
            return True, "resolved on opus fallback", choice.model

        sup._agent_stage_with_choice = fake_agent_stage_with_choice
        sup._merge = MagicMock(return_value=True)
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))

        sup._run_task_body("T1")

        assert dispatched == [
            ("glm", "glm-5-4"),
            ("glm", "glm-5-4"),
            ("agy", "claude-opus-5-5-high"),
        ]
        assert all("gemini-4-carbon" not in m.casefold() for _p, m in dispatched)
    finally:
        store.close()
        sup.tracking.close()


# ---- 2. Autonomous Merge-Conflict & Scope-Gap Resolver Subagent -----------------


def test_merge_conflict_materializes_widens_invokes_resolver_and_completes_merge(tmp_path: Path) -> None:
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    rc_rel = "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json"
    p02_rel = "tangram-backend/nest-backend/src/projects/storage/__tests__/p02-snapshot-promotion.spec.ts"
    upstream_rel = "src/upstream-clean.ts"

    for rel, body in (
        (rc_rel, '{"storeRegistryHash": "v0"}\n'),
        (p02_rel, "export const snap = 'v0';\n"),
        (upstream_rel, "export const up = 0;\n"),
    ):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    base2 = wt.commit_all(repo, "seed shared files")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="fast",
        name="merge-resolve",
        base_branch="develop",
        enable_agy=True,
    )
    try:
        worktree = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        (worktree / rc_rel).write_text('{"storeRegistryHash": "from-task"}\n', encoding="utf-8")
        (worktree / p02_rel).write_text("export const snap = 'from-task';\n", encoding="utf-8")
        task_head = wt.commit_all(worktree, "T1 changes")
        assert task_head is not None
        sup._task_lease("T1", worktree)
        sup._task_update("T1", commit=task_head)
        sup.tracking.record_commit("T1", task_head)

        _advance_origin(tmp_path, origin, upstream_rel, "export const up = 42;\n", branch="develop")
        _advance_origin(tmp_path, origin, rc_rel, '{"storeRegistryHash": "from-origin"}\n', branch="develop")
        origin_tip = _advance_origin(
            tmp_path, origin, p02_rel, "export const snap = 'from-origin';\n", branch="develop"
        )

        resolver_calls: list[dict] = []

        def fake_agent_stage(task, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None):
            assert forced_choice is not None
            assert (forced_choice.provider, forced_choice.model) == ("claude", "claude-opus-5-6")
            # Merge must be in progress with conflict markers materialized on disk.
            assert wt.merge_in_progress(wt_path)
            assert rc_rel in wt.has_conflict_markers(wt_path, [rc_rel, p02_rel])
            assert p02_rel in wt.has_conflict_markers(wt_path, [rc_rel, p02_rel])
            # Ownership and live lease must already be widened to both conflicted files.
            assert rc_rel in task["owns"]
            assert p02_rel in task["owns"]
            live = [l for l in sup.tracking.fleet()["leases"] if l["task_id"] == "T1" and l["released_at"] is None][0]
            assert rc_rel in live["owns"]
            assert p02_rel in live["owns"]

            # Agent resolves both conflict files cleanly with zero markers.
            (wt_path / rc_rel).write_text('{"storeRegistryHash": "merged-both"}\n', encoding="utf-8")
            (wt_path / p02_rel).write_text("export const snap = 'merged-both';\n", encoding="utf-8")
            resolver_calls.append({"choice": forced_choice, "findings": list(findings)})
            return True, "resolved conflict markers cleanly", forced_choice.model

        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = MagicMock(return_value=(True, "exit 0\nok"))
        sup._open_request = MagicMock()

        synced, sync_findings = sup._sync_with_origin_base("T1", worktree, "develop")

        assert synced is True
        assert sync_findings == []
        assert len(resolver_calls) == 1
        assert not wt.merge_in_progress(worktree)
        assert wt.has_conflict_markers(worktree) == []
        assert wt.dirty_paths(worktree) == []
        merged_head = wt.head(worktree, "HEAD")
        assert merged_head is not None and merged_head != task_head
        assert wt.is_ancestor(worktree, origin_tip, merged_head)
        assert (worktree / upstream_rel).read_text(encoding="utf-8") == "export const up = 42;\n"
        assert (worktree / rc_rel).read_text(encoding="utf-8") == '{"storeRegistryHash": "merged-both"}\n'
        assert store.read("/plan/tasks/T1/commit") == merged_head
        assert sup.tracking.get_task("T1")["head_commit"] == merged_head
        sup._run_acceptance_command.assert_called_once()
        sup._open_request.assert_not_called()
        assert store.read("/requests") == {}
    finally:
        store.close()
        sup.tracking.close()


def test_conflict_resolver_bounded_to_two_attempts_per_base_sha(tmp_path: Path) -> None:
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    rc_rel = "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json"
    (repo / rc_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rc_rel).write_text('{"hash": "v0"}\n', encoding="utf-8")
    base2 = wt.commit_all(repo, "seed rc")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="fast",
        name="merge-bounded",
        base_branch="develop",
        enable_agy=True,
    )
    try:
        worktree = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        (worktree / rc_rel).write_text('{"hash": "task"}\n', encoding="utf-8")
        task_head = wt.commit_all(worktree, "T1 rc edit")
        assert task_head is not None
        sup._task_lease("T1", worktree)
        sup._task_update("T1", commit=task_head)
        sup.tracking.record_commit("T1", task_head)

        origin_tip = _advance_origin(tmp_path, origin, rc_rel, '{"hash": "origin"}\n', branch="develop")

        calls = {"n": 0}

        def failing_resolver(task, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None):
            calls["n"] += 1
            # Leave conflict markers unresolved to force failure.
            return False, "could not resolve conflict", (forced_choice.model if forced_choice else None)

        sup._agent_stage = failing_resolver

        ok1, f1 = sup._sync_with_origin_base("T1", worktree, "develop")
        ok2, f2 = sup._sync_with_origin_base("T1", worktree, "develop")
        ok3, f3 = sup._sync_with_origin_base("T1", worktree, "develop")

        assert not ok1 and not ok2 and not ok3
        assert calls["n"] == 2
        assert not wt.merge_in_progress(worktree)
        assert any("attempt limit (2/2)" in line for line in f3)
        assert store.read("/plan/tasks/T1/conflict_resolver_attempts").get(origin_tip) == 2
    finally:
        store.close()
        sup.tracking.close()


def test_conflict_resolver_waits_for_sibling_live_lease_without_parking(tmp_path: Path) -> None:
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    rc_rel = "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json"
    (repo / rc_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rc_rel).write_text('{"hash": "v0"}\n', encoding="utf-8")
    base2 = wt.commit_all(repo, "seed rc")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [
            {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"},
            {"id": "T2", "title": "T2", "goal": "G", "deps": [], "owns": [rc_rel], "acceptance": "true"},
        ],
        rigor_level="fast",
        name="merge-sibling-wait",
        base_branch="develop",
        enable_agy=True,
    )
    try:
        wt1 = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt1, repo)
        (wt1 / rc_rel).write_text('{"hash": "t1"}\n', encoding="utf-8")
        h1 = wt.commit_all(wt1, "T1 rc edit")
        assert h1 is not None
        sup._task_lease("T1", wt1)
        sup._task_update("T1", commit=h1)
        sup.tracking.record_commit("T1", h1)

        wt2 = wt.create_worktree(repo, "T2", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt2, repo)
        sup._task_lease("T2", wt2)

        _advance_origin(tmp_path, origin, rc_rel, '{"hash": "origin"}\n', branch="develop")

        release_err: list[Exception] = []

        def release_t2_soon() -> None:
            time.sleep(0.08)
            try:
                sup.tracking.release("T2", reason="abandon", abandon=True, repository=repo)
            except Exception as exc:
                release_err.append(exc)

        releaser = threading.Thread(target=release_t2_soon, daemon=True)
        releaser.start()

        def resolving_agent(task, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None):
            assert wt.merge_in_progress(wt_path)
            (wt_path / rc_rel).write_text('{"hash": "resolved-after-wait"}\n', encoding="utf-8")
            return True, "resolved", forced_choice.model

        sup._agent_stage = resolving_agent
        sup._run_acceptance_command = MagicMock(return_value=(True, "exit 0\nok"))
        sup._open_request = MagicMock()

        synced, sync_findings = sup._sync_with_origin_base("T1", wt1, "develop")
        releaser.join(timeout=2.0)

        assert release_err == []
        assert synced is True
        assert sync_findings == []
        assert rc_rel in store.read("/plan/tasks/T1/owns")
        assert not wt.merge_in_progress(wt1)
        sup._open_request.assert_not_called()
    finally:
        store.close()
        sup.tracking.close()


def test_shared_registry_paths_are_safe_widenable_and_protected_paths_refused() -> None:
    shared_paths = [
        "tangram-backend/nest-backend/src/shared/privacy/deletion-attestation.registry.ts",
        "tangram-backend/nest-backend/src/shared/privacy/__tests__/deletion-attestation-v33.spec.ts",
        "tangram-backend/nest-backend/src/projects/storage/__tests__/p02-snapshot-promotion.spec.ts",
        "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts",
        "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json",
        "scripts/lib/ci-tier2-paths",
        "tangram-backend/nest-backend/src/t06/t06-families.ts",
        "tangram-backend/nest-backend/src/projects/storage/artifact-store-adapters.ts",
    ]
    for path in shared_paths:
        assert _is_shared_registry_path(path), f"expected shared registry path: {path}"
        assert _is_safe_widenable_path(path), f"expected safe widenable path: {path}"
        assert not _is_protected_infra_path(path), f"must not be protected infra: {path}"

    for protected in ("package.json", "yarn.lock", "scripts/ci", ".github/workflows/ci.yml", ".env.production"):
        assert _is_protected_infra_path(protected)
        assert not _is_safe_widenable_path(protected)

    # 2026-12-28: S03-B6b stopped because a test source file had `.env` in its name.
    for source in ("tangram-ui/e2e/s03/s03.spec.env.ts", "tangram-backend/nest-backend/test/a.env.mjs"):
        assert not _is_protected_infra_path(source)
    for secret in ("tangram-ui/.env.ts", "a/prod.env", "a/prod.env.local", "a/.env.d/x.ts", "a/x.env.json"):
        assert _is_protected_infra_path(secret)


def test_shared_registry_out_of_scope_gap_auto_widens_and_resolves_without_parking(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    reg_rel = "tangram-backend/nest-backend/src/shared/privacy/deletion-attestation.registry.ts"
    spec_rel = "tangram-backend/nest-backend/src/shared/privacy/__tests__/deletion-attestation-v33.spec.ts"
    for rel, body in (
        (reg_rel, "export const REGISTRY = [];\n"),
        (spec_rel, "describe('deletion-attestation', () => {});\n"),
    ):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    base2 = wt.commit_all(repo, "seed deletion attestation registry")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{
            "id": "T1", "title": "T1", "goal": "G", "deps": [],
            "owns": ["tangram-backend/nest-backend/src/shared/privacy/t1.ts"], "acceptance": "true",
        }],
        rigor_level="vibe",
        name="oos-shared-registry",
        base_branch="develop",
        enable_agy=True,
    )
    try:
        calls: list[tuple[str, str, list[str]]] = []

        def fake_agent_stage(task, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None):
            if forced_choice is None:
                # First implement attempt reports OUT_OF_SCOPE on shared registry + paired spec.
                calls.append(("glm", "glm-5-4", list(task.get("owns") or [])))
                return (
                    False,
                    "OUT_OF_SCOPE [deletion-attestation.registry.ts, deletion-attestation-v33.spec.ts]: "
                    "new store requires paired deletion-attestation registry and v33 spec update",
                    "glm-5-4",
                )
            # Scope-gap resolver runs on claude/claude-opus-5-6 with both files already widened into owns + lease.
            assert (forced_choice.provider, forced_choice.model) == ("claude", "claude-opus-5-6")
            assert reg_rel in task["owns"]
            assert spec_rel in task["owns"]
            live = [l for l in sup.tracking.fleet()["leases"] if l["task_id"] == "T1" and l["released_at"] is None][0]
            assert reg_rel in live["owns"]
            assert spec_rel in live["owns"]
            calls.append((forced_choice.provider, forced_choice.model, list(task["owns"])))
            return True, "paired registry update completed", forced_choice.model

        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = MagicMock(return_value=(True, "exit 0\nok"))
        sup._merge = MagicMock(return_value=True)
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))
        sup._open_request = MagicMock()
        sup._open_ownership_gap_request = MagicMock()

        sup._run_task_body("T1")

        assert len(calls) == 2
        assert calls[0][:2] == ("glm", "glm-5-4")
        assert calls[1][:2] == ("claude", "claude-opus-5-6")
        assert reg_rel in store.read("/plan/tasks/T1/owns")
        assert spec_rel in store.read("/plan/tasks/T1/owns")
        sup._open_request.assert_not_called()
        sup._open_ownership_gap_request.assert_not_called()
        sup._merge.assert_called_once()
    finally:
        store.close()
        sup.tracking.close()


def test_a_scope_gap_resolver_that_waits_for_gate_is_followed_by_acceptance_and_not_by_implement(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    reg_rel = "packages/app/src/shared/deletion-attestation.demo.ts"
    (repo / reg_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / reg_rel).write_text("export const REGISTRY = [];\n", encoding="utf-8")
    assert wt.commit_all(repo, "seed registry") is not None
    _git(repo, "push", "-q", "origin", "develop:develop")
    sup, store = _make_supervisor(
        tmp_path, repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["packages/app/src/shared/t1.ts"], "acceptance": "true"}],
        rigor_level="high", name="oos-gate-wait", base_branch="develop", enable_agy=True,
    )
    try:
        agents_run: list[str] = []
        stages: list[str] = []

        def fake_agent_stage(task, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None):
            agents_run.append(stage.label if forced_choice else stage.name)
            if forced_choice is None:
                return False, f"OUT_OF_SCOPE [{reg_rel}]: add the new row", "m"
            return True, "paired update completed", "m"

        def no_room(task, tree):
            sup._gate_deferred["T1"] = "GATE refused: not enough memory"        # as the real wait for GATE ends
            return False, "exit 1\nwaiting for GATE capacity: GATE refused: not enough memory"

        real = sup._run_stage
        sup._run_stage = lambda task, stage, *a: stages.append(stage.name) or real(task, stage, *a)
        sup._agent_stage, sup._run_acceptance_command = fake_agent_stage, no_room
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))
        sup._run_task_body("T1")
        task = store.read("/plan/tasks/T1")
        assert stages[-2:] == ["implement", "acceptance"] and agents_run.count("implement") == 1, (stages, agents_run)
        assert task["status"] == "ready" and task["resume_after"] == "implement" and task["acceptance_owed"] is True
        assert not task.get("findings") and not task.get("attempts") and sup._gate_deferred == {}
    finally:
        store.close()
        sup.tracking.close()


def test_shared_registry_out_of_scope_waits_for_sibling_lease_without_parking(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    reg_rel = "tangram-backend/nest-backend/src/shared/privacy/deletion-attestation.registry.ts"
    (repo / reg_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / reg_rel).write_text("export const REGISTRY = [];\n", encoding="utf-8")
    base2 = wt.commit_all(repo, "seed registry")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [
            {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"},
            {"id": "T2", "title": "T2", "goal": "G", "deps": [], "owns": [reg_rel], "acceptance": "true"},
        ],
        rigor_level="vibe",
        name="oos-sibling-wait",
        base_branch="develop",
        enable_agy=True,
    )
    try:
        wt1 = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt1, repo)
        sup._task_lease("T1", wt1)

        wt2 = wt.create_worktree(repo, "T2", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt2, repo)
        sup._task_lease("T2", wt2)

        release_err: list[Exception] = []

        def release_t2_soon() -> None:
            time.sleep(0.08)
            try:
                sup.tracking.release("T2", reason="abandon", abandon=True, repository=repo)
            except Exception as exc:
                release_err.append(exc)

        releaser = threading.Thread(target=release_t2_soon, daemon=True)
        releaser.start()

        def fake_agent_stage(task, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None):
            assert forced_choice is not None
            assert (forced_choice.provider, forced_choice.model) == ("claude", "claude-opus-5-6")
            assert reg_rel in task["owns"]
            return True, "updated shared registry after sibling release", forced_choice.model

        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = MagicMock(return_value=(True, "exit 0\nok"))
        sup._open_request = MagicMock()
        sup._open_ownership_gap_request = MagicMock()

        ok, findings = sup._run_conflict_resolver_subagent(
            "T1",
            wt1,
            [reg_rel],
            "origin/develop",
            "out_of_scope_shared_registry",
            detail=f"OUT_OF_SCOPE [{reg_rel}]: register new store",
        )
        releaser.join(timeout=2.0)

        assert release_err == []
        assert ok is True
        assert findings == []
        assert reg_rel in store.read("/plan/tasks/T1/owns")
        sup._open_request.assert_not_called()
        sup._open_ownership_gap_request.assert_not_called()
    finally:
        store.close()
        sup.tracking.close()


def test_merge_resolves_origin_conflict_and_proceeds_to_handover(tmp_path: Path) -> None:
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    p02_rel = "tangram-backend/nest-backend/src/projects/storage/__tests__/p02-snapshot-promotion.spec.ts"
    (repo / p02_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / p02_rel).write_text("export const snap = 'v0';\n", encoding="utf-8")
    base2 = wt.commit_all(repo, "seed p02")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="fast",
        name="merge-stage-conflict",
        base_branch="develop",
        enable_agy=True,
    )
    try:
        worktree = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        (worktree / p02_rel).write_text("export const snap = 'task';\n", encoding="utf-8")
        task_head = wt.commit_all(worktree, "T1 p02 change")
        assert task_head is not None
        sup._task_lease("T1", worktree)
        sup._task_update("T1", commit=task_head)
        sup.tracking.record_commit("T1", task_head)

        origin_tip = _advance_origin(tmp_path, origin, p02_rel, "export const snap = 'origin';\n", branch="develop")

        def resolving_agent(task, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None):
            assert (forced_choice.provider, forced_choice.model) == ("claude", "claude-opus-5-6")
            assert wt.merge_in_progress(wt_path)
            (wt_path / p02_rel).write_text("export const snap = 'merged';\n", encoding="utf-8")
            return True, "resolved p02 conflict", forced_choice.model

        handed_over: list[str] = []

        def fake_handover(_repo, task, *, base, tracking):
            head_sha = task["commit"]
            handed_over.append(head_sha)
            from jbi.ci_adapter import HandoverResult
            return HandoverResult("T1", "jbi/T1", 101, head_sha, {"job": "j1"}, base2)

        def fake_confirm(_repo, handover, *, tracking):
            return {"squash_sha": handover.head_sha}

        sup._agent_stage = resolving_agent
        sup._run_acceptance_command = MagicMock(return_value=(True, "exit 0\nok"))
        sup._run_host_pre_merge_checks = MagicMock(return_value=(True, []))
        sup.ci_adapter = SimpleNamespace(
            handover=fake_handover,
            pending=lambda _r, _h: False,
            confirm_merge=fake_confirm,
        )
        sup._finish_verified_merge = MagicMock(side_effect=lambda job, ho, sha: (
            sup._merge_ok.__setitem__(job.task, True) or sup._merge_done[job.task].set() or True
        ))

        ok = sup._merge("T1", "fast", worktree)

        assert ok is True
        assert len(handed_over) == 1
        assert wt.is_ancestor(worktree, origin_tip, handed_over[0])
        assert wt.has_conflict_markers(worktree) == []
        assert store.read("/requests") == {}
    finally:
        store.close()
        sup.tracking.close()


def test_noop_implement_pass_on_prior_ci_red_commit_is_rejected_and_preserves_findings(tmp_path: Path) -> None:
    from jbi import briefs
    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="vibe",
        name="noop-ci-red",
        base_branch="develop",
        enable_agy=True,
    )
    try:
        worktree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        (worktree / "src").mkdir(parents=True, exist_ok=True)
        (worktree / "src/t1.ts").write_text("export const x = 1;\n", encoding="utf-8")
        red_head = wt.commit_all(worktree, "T1 initial")
        assert red_head is not None
        sup._task_lease("T1", worktree)
        sup._task_update("T1", commit=red_head)
        sup.tracking.record_commit("T1", red_head)
        sup.tracking.record_ci(
            "T1",
            pr_number=1255,
            head_sha=red_head,
            base_commit=base,
            state="failed",
            service_reply={"type": "data", "job": "20261223-l0-gA", "text": "FAIL w01-browser"},
        )

        def noop_run_session(tid, stage_name, cmd, wt_path, provider, model, attempt, **kw):
            rec = briefs.receipt_path(sup.run_dir, tid, stage_name, attempt)
            rec.parent.mkdir(parents=True, exist_ok=True)
            rec.write_text(f"BRIEF {tid} | {red_head} | PASS\n- No edits were required.\n", encoding="utf-8")
            return SimpleNamespace(status={"exit_code": 0, "reason": None, "final_text": "PASS"})

        sup.run_session = noop_run_session
        state = store.snapshot()[1]
        task_doc = store.read("/plan/tasks/T1")
        stage = rigor.Stage("implement", "implement", "Implement")
        ok, detail, _m = sup._agent_stage_with_choice(
            task_doc,
            stage,
            worktree,
            ["verdict RED  failed gates: tangram-ui, w01-browser", "FAIL e2e/w01/workflows.spec.ts"],
            state=state,
            choice=models.Choice("glm", "glm-5-4", "L"),
        )
        assert ok is False
        assert "no-op implement rejected:" in detail
        assert "FAIL e2e/w01/workflows.spec.ts" in detail
        assert "T1" in sup._guard_failed
    finally:
        store.close()
        sup.tracking.close()


def test_distinct_failure_messages_still_escalate_to_frontier_at_stall_2(tmp_path: Path) -> None:
    # Founder order 2026-12-24: the stop is 3 stalls, so the one frontier attempt comes at stall 2.
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="vibe",
        name="stall2-frontier",
        base_branch="develop",
        enable_agy=True,
    )
    try:
        dispatched: list[tuple[str, str]] = []
        distinct_msgs = [
            "CI red (job 20261222-235618-l0-gA, PR #1255, head fe1baa65f0bf)",
            "job pr-1255 has no green verdict",
            "Unhandled outbound request GET /api/library",
        ]

        def fake_agent_stage_with_choice(task, stage, worktree, findings, *, state, choice, discard=True, delta_from=None, prior_review_findings=None):
            dispatched.append((choice.provider, choice.model))
            if len(dispatched) <= 2:
                return False, distinct_msgs[len(dispatched) - 1], choice.model
            return True, "resolved on frontier escalation", choice.model

        sup._agent_stage_with_choice = fake_agent_stage_with_choice
        sup._merge = MagicMock(return_value=True)
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))

        sup._run_task_body("T1")

        # 2 distinct failures on glm-5-4 trigger the stall frontier escalation on attempt 3.
        assert dispatched == [
            ("glm", "glm-5-4"),
            ("glm", "glm-5-4"),
            ("claude", "claude-opus-5-6"),
        ]
        sup._merge.assert_called_once()
    finally:
        store.close()
        sup.tracking.close()
