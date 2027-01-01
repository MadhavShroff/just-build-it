"""Real-function tests for Item (1): optional task `reads` paths."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite.__main__ import parent_fence
from claude_mux_lite.harness import BashGuard, ToolError
from claude_mux_lite.mcp_tools import build_executor
from jbi import briefs, dag_loader, guards, peer_coordination as pc, protocol, registry_tests, rigor, site_census, waves, worktrees as wt
from jbi.store import Changes, Store, now
from jbi.supervisor import (
    Supervisor,
    _extract_ownership_gap_findings,
    _extract_shared_registry_oos_paths,
    _extract_widenable_paths,
    _unlisted_owned_gap_paths,
)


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


def _make_sup(tmp_path: Path, repo: Path, tasks: list[dict], *, name: str = "reads-run") -> tuple[Supervisor, Store]:
    runs_root = tmp_path / "runs"
    run_dir = runs_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    state = protocol.initial_state(
        name, now(), name=name, mode="feature", target=str(repo),
        max_sessions=2, lanes=1, tmux="",
    )
    state["config"]["rigor"] = "high"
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
    sup._peer_monitor = pc.PeerFleetMonitor(runs_root, run_dir, repo)
    return sup, store


def test_reads_schema_loader_yaml_subtasks_waves_and_brief(tmp_path: Path) -> None:
    """DAG v2 JSON, subtasks, restricted YAML, waves, and briefs accept `reads` without blocking siblings."""
    # 1. Restricted-YAML accepts `reads` and rejects unsafe or duplicate `reads`.
    yaml_text = "\n".join([
        'project: "demo"',
        'repo: "demo"',
        'mode: "existing"',
        'waves: "auto"',
        "tasks:",
        '  - id: "T1"',
        '    title: "Read context"',
        '    goal: "Implement T1 using read-only reference files"',
        "    deps: []",
        '    owns: ["src/a.ts"]',
        '    reads: ["src/ref/types.ts", "src/shared/contracts.ts"]',
        '    acceptance: "true"',
    ]) + "\n"
    parsed = dag_loader.validate(dag_loader.parse(yaml_text))
    assert parsed["tasks"][0]["reads"] == ["src/ref/types.ts", "src/shared/contracts.ts"]

    for bad_reads in (["/etc/passwd"], ["../escape.ts"], ["a\\b.ts"], ["src/ref.ts", "src/ref.ts"], "not-a-list"):
        bad_doc = {
            "project": "demo", "repo": "demo", "mode": "existing", "waves": "auto",
            "tasks": [{
                "id": "T1", "title": "Bad", "goal": "Bad reads test", "deps": [],
                "owns": ["src/a.ts"], "reads": bad_reads, "acceptance": "true",
            }]
        }
        with pytest.raises(dag_loader.Invalid):
            dag_loader.validate(bad_doc)

    # 2. Subtasks inherit parent `reads` and allow child override.
    expanded, did_expand = dag_loader.expand_node_subtasks([{
        "id": "N1",
        "title": "Node 1",
        "goal": "Parent node goal with enough length",
        "deps": [],
        "owns": ["src/parent.ts"],
        "reads": ["src/ref/parent.ts"],
        "acceptance": "true",
        "subtasks": [
            {"id": "S1", "title": "Sub 1", "deps": [], "owns": ["src/s1.ts"]},
            {"id": "S2", "title": "Sub 2", "deps": [], "owns": ["src/s2.ts"], "reads": ["src/ref/sub.ts"]},
        ],
    }])
    assert did_expand is True
    by_id = {t["id"]: t for t in expanded}
    assert by_id["S1"]["reads"] == ["src/ref/parent.ts"]
    assert by_id["S2"]["reads"] == ["src/ref/sub.ts"]

    # 3. Schema v2 JSON accepts `reads` and preserves it through `dag_loader.parse_dag_json`.
    v2_doc = json.loads((Path(__file__).parent / "fixtures" / "dag_v2_valid.json").read_text(encoding="utf-8"))
    v2_doc["nodes"][0]["tasks"][0]["reads"] = ["src/ref/types.ts"]
    loaded_v2 = dag_loader.parse_dag_json(json.dumps(v2_doc))
    assert loaded_v2["tasks"][0]["reads"] == ["src/ref/types.ts"]

    # 4. `waves.compile_plan` preserves `reads`, and `waves.owns_conflict` never blocks a sibling owning a read path.
    plan = waves.compile_plan([
        {
            "id": "A", "title": "Task A", "goal": "Edit alpha", "deps": [],
            "owns": ["src/alpha.ts"], "reads": ["src/shared/types.ts"], "acceptance": "true",
        },
        {
            "id": "B", "title": "Task B", "goal": "Edit shared types", "deps": [],
            "owns": ["src/shared/types.ts"], "acceptance": "true",
        },
    ], 1)
    assert plan["tasks"]["A"]["reads"] == ["src/shared/types.ts"]
    assert "reads" not in plan["tasks"]["B"]
    assert waves.owns_conflict(plan, "A", ["B"]) is None
    assert waves.owns_conflict(plan, "B", ["A"]) is None

    # 5. Briefs render `## Reads` only when `reads` is present; plans without `reads` stay identical.
    brief_with = briefs.render(
        task=plan["tasks"]["A"], role="implement", stage="implement", attempt=0,
        receipt=tmp_path / "r1.txt",
    )
    assert "## Reads" in brief_with
    assert "- src/shared/types.ts" in brief_with
    task_without_reads = {k: v for k, v in plan["tasks"]["A"].items() if k != "reads"}
    brief_without = briefs.render(
        task=task_without_reads, role="implement", stage="implement", attempt=0,
        receipt=tmp_path / "r2.txt",
    )
    assert "## Reads" not in brief_without
    brief_empty_reads = briefs.render(
        task={**task_without_reads, "reads": []}, role="implement", stage="implement", attempt=0,
        receipt=tmp_path / "r2.txt",
    )
    assert brief_empty_reads == brief_without


def test_reads_is_readable_in_sandbox_never_leased_and_never_blocks_sibling(tmp_path: Path) -> None:
    """Read paths stay readable in the sandbox, refuse writes (even companions & dot-dirs), and never lease."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    files = {
        "src/alpha.ts": "export const alpha = 1;\n",
        "src/alpha.helpers.ts": "export const helper = 2;\n",
        "src/ref/types.ts": "export type Ref = string;\n",
        ".jbi/alpha.ts": "export const jbiA = 1;\n",
        ".jbi/alpha.helpers.ts": "export const jbiHelper = 2;\n",
    }
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    sup, store = _make_sup(tmp_path, repo, [
        {
            "id": "A", "title": "Task A", "goal": "Edit alpha", "deps": [],
            "owns": ["src/alpha.ts", ".jbi/alpha.ts"],
            "reads": ["src/ref/types.ts", "src/alpha.helpers.ts", ".jbi/alpha.helpers.ts"],
            "acceptance": "true",
        },
        {
            "id": "B", "title": "Task B", "goal": "Edit ref types", "deps": [],
            "owns": ["src/ref/types.ts"],
            "acceptance": "true",
        },
    ])
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        wt_b = wt.create_worktree(repo, "B", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_b, repo)

        lease_a = sup._task_lease("A", wt_a)
        lease_b = sup._task_lease("B", wt_b)
        assert "src/ref/types.ts" not in lease_a["owns"]
        assert "src/alpha.helpers.ts" not in lease_a["owns"]
        assert ".jbi/alpha.helpers.ts" not in lease_a["owns"]
        assert "src/ref/types.ts" in lease_b["owns"]

        brief_path = sup.run_dir / "brief-a.md"
        brief_path.write_text("brief", encoding="utf-8")
        spec_path = sup._store_lite_spec(
            "A", "implement", wt_a, "sim-model", 0, brief_path, sup.run_dir / "rcpt-a.md",
            sup.run_dir / "sessions" / "s-A", 60.0, provider="glm",
        )
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        assert spec["reads"] == ["src/ref/types.ts", "src/alpha.helpers.ts", ".jbi/alpha.helpers.ts"]
        assert "src/ref/types.ts" not in spec["owns"]

        executor = build_executor(spec, sup.tracking)
        try:
            # Readable via tool in sandbox.
            assert "export type Ref" in executor._t_read_file({"path": "src/ref/types.ts"}, 1e9)
            assert "export const helper" in executor._t_read_file({"path": "src/alpha.helpers.ts"}, 1e9)
            assert "export const jbiHelper" in executor._t_read_file({"path": ".jbi/alpha.helpers.ts"}, 1e9)

            # Writable on owned path; refused on every reads path including companion and dot-directory.
            ok_write = executor._t_write_file({"path": "src/alpha.ts", "content": "export const alpha = 9;\n"}, 1e9)
            assert ok_write.startswith("OK:")
            for ro in ("src/ref/types.ts", "src/alpha.helpers.ts", ".jbi/alpha.helpers.ts"):
                with pytest.raises(ToolError, match="declared in reads"):
                    executor._t_write_file({"path": ro, "content": "// forbidden\n"}, 1e9)
                with pytest.raises(ToolError, match="declared in reads"):
                    executor._t_edit_file({"path": ro, "old_text": "export", "new_text": "// bad"}, 1e9)

            # BashGuard via parent_fence allows reads and reverts writes to reads paths (including dot-dir).
            fence = parent_fence(spec, sup.tracking)
            assert fence.is_read_only("src/ref/types.ts") is True
            assert fence.is_read_only("src/alpha.helpers.ts") is True
            assert fence.is_read_only(".jbi/alpha.helpers.ts") is True
            assert fence.owned("src/alpha.ts") is True
            assert fence.owned("src/alpha.helpers.ts") is False
            assert fence.owned(".jbi/alpha.helpers.ts") is False
            assert fence.check("cat src/ref/types.ts") is None
            (wt_a / "src/alpha.helpers.ts").write_text("// tampered\n", encoding="utf-8")
            (wt_a / ".jbi/alpha.helpers.ts").write_text("// tampered\n", encoding="utf-8")
            reverted, fence_errors = fence.reconcile()
            assert "src/alpha.helpers.ts" in reverted
            assert ".jbi/alpha.helpers.ts" in reverted
            assert (wt_a / "src/alpha.helpers.ts").read_text(encoding="utf-8") == "export const helper = 2;\n"
            assert (wt_a / ".jbi/alpha.helpers.ts").read_text(encoding="utf-8") == "export const jbiHelper = 2;\n"
        finally:
            executor._private_git.__exit__()
    finally:
        sup.tracking.close()
        store.close()


def test_reads_companion_never_enters_any_commit_gate_or_methodology_pass(tmp_path: Path) -> None:
    """Dirty `reads` companions are excluded from commit_owned, pause, park, stand-down, and methodology checks."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    (repo / "src").mkdir(parents=True)
    (repo / "src/alpha.ts").write_text("export const alpha = 1;\n", encoding="utf-8")
    (repo / "src/alpha.helpers.ts").write_text("export const helper = 1;\n", encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    sup, store = _make_sup(tmp_path, repo, [{
        "id": "A", "title": "Task A", "goal": "Edit alpha", "deps": [],
        "owns": ["src/alpha.ts"],
        "reads": ["src/alpha.helpers.ts"],
        "acceptance": "true",
    }])
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)

        # 1. validate_worktree_edits rejects dirty reads companion, and commit_owned excludes it.
        (wt_a / "src/alpha.ts").write_text("export const alpha = 2;\n", encoding="utf-8")
        (wt_a / "src/alpha.helpers.ts").write_text("export const helper = 999;\n", encoding="utf-8")
        errs = guards.validate_worktree_edits(wt_a, ["src/alpha.ts"], reads=["src/alpha.helpers.ts"])
        assert any("src/alpha.helpers.ts" in e for e in errs)
        sha = wt.commit_owned(wt_a, "draft", ["src/alpha.ts"], reads=["src/alpha.helpers.ts"])
        assert sha is not None
        committed_files = wt.git(wt_a, "show", "--name-only", "--pretty=format:", sha).splitlines()
        assert "src/alpha.ts" in committed_files
        assert "src/alpha.helpers.ts" not in committed_files
        assert "src/alpha.helpers.ts" in wt.dirty_paths(wt_a)

        # 2. _park_awaiting_review discards dirty reads companion instead of committing it.
        head_before_park = wt.head(wt_a, "HEAD")
        sup._park_awaiting_review("A", wt_a, "implement", "review-cascade", "review quota")
        assert wt.head(wt_a, "HEAD") == head_before_park
        assert wt.dirty_paths(wt_a) == []
        assert (wt_a / "src/alpha.helpers.ts").read_text(encoding="utf-8") == "export const helper = 1;\n"

        # 3. _stand_down_task never commits dirty reads companion.
        sup._task_update("A", status="running")
        (wt_a / "src/alpha.ts").write_text("export const alpha = 3;\n", encoding="utf-8")
        (wt_a / "src/alpha.helpers.ts").write_text("export const helper = 888;\n", encoding="utf-8")
        sup._stand_down_task("A")
        head_after_sd = wt.head(wt_a, "HEAD")
        changed_sd = wt.git(wt_a, "diff", "--name-only", f"{base}...{head_after_sd}").splitlines()
        assert "src/alpha.ts" in changed_sd
        assert "src/alpha.helpers.ts" not in changed_sd

        # 4. pause_all never commits dirty reads companion onto jbi/A.
        sup._task_update("A", status="running")
        sup._task_lease("A", wt_a)
        head_before_pause = wt.head(wt_a, "HEAD")
        (wt_a / "src/alpha.ts").write_text("export const alpha = 4;\n", encoding="utf-8")
        (wt_a / "src/alpha.helpers.ts").write_text("export const helper = 666;\n", encoding="utf-8")
        sup._running["A"] = mock.Mock(is_alive=lambda: False, join=lambda timeout=None: None)
        sup.pause_all(force=True)
        assert wt.head(wt_a, "HEAD") == head_before_pause
        wt.discard_changes(wt_a)

        # 5. check_mechanical_methodology rejects a branch that committed a reads companion.
        (wt_a / "src/alpha.helpers.ts").write_text("export const helper = 777;\n", encoding="utf-8")
        wt.commit_all(wt_a, "sneak read-only companion")
        mech = guards.check_mechanical_methodology(
            wt_a, store.read("/plan/tasks/A"), ["src/alpha.ts"], base_branch="main",
        )
        assert any("src/alpha.helpers.ts" in f for f in mech)
    finally:
        sup.tracking.close()
        store.close()


def test_reads_paths_are_refused_by_widening_registry_notes_and_diagnosis(tmp_path: Path) -> None:
    """Automatic widening, unlisted companion naming, registry fix notes, and `_diagnose` never lease `reads`."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    (repo / "src/ref").mkdir(parents=True)
    (repo / "src/alpha.ts").write_text("export const a = 1;\n", encoding="utf-8")
    (repo / "src/alpha.helpers.ts").write_text("export const h = 1;\n", encoding="utf-8")
    (repo / "src/ref/types.spec.ts").write_text("export const t = 1;\n", encoding="utf-8")
    (repo / "tangram-backend/nest-backend/src/shared/privacy").mkdir(parents=True)
    reg = "tangram-backend/nest-backend/src/shared/privacy/deletion-attestation.registry.ts"
    (repo / reg).write_text("export const REG = [];\n", encoding="utf-8")
    (repo / ".jbi").mkdir(exist_ok=True)
    (repo / ".jbi/registry-tests.json").write_text(json.dumps({"groups": [{
        "cwd": "src", "runner": "true", "when": ["src/"], "tests": ["ref/types.spec.ts"],
        "fixes": [{"test": "types.spec.ts", "file": "src/ref/types.spec.ts", "do": "Fix types."}],
    }]}), encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    owns = ["src/alpha.ts"]
    reads = ["src/alpha.helpers.ts", "src/ref/types.spec.ts", reg]

    # Direct helpers refuse exact, companion, directory/glob-covering, and shared-registry reads paths.
    assert _extract_widenable_paths(
        "OUT_OF_SCOPE [src/ref/types.spec.ts, src/alpha.helpers.ts]: need write", repo, owns, reads=reads
    ) == []
    assert _extract_widenable_paths(
        "OUT_OF_SCOPE [src/ref, src/ref/*.ts]: need dir", repo, owns, reads=reads
    ) == []
    assert _unlisted_owned_gap_paths(
        "OUT_OF_SCOPE [src/alpha.helpers.ts]: companion", owns, repo, reads=reads
    ) == []
    assert _extract_shared_registry_oos_paths(
        f"OUT_OF_SCOPE [{reg}]: registry", repo, owns, reads=reads
    ) == []
    assert _extract_ownership_gap_findings(
        "OUT_OF_SCOPE [src/alpha.helpers.ts]: companion is read-only", owns, repo, reads=reads
    ) == ["OUT_OF_SCOPE [src/alpha.helpers.ts]: companion is read-only"]

    sup, store = _make_sup(tmp_path, repo, [{
        "id": "A", "title": "Task A", "goal": "Edit alpha", "deps": [],
        "owns": owns, "reads": reads, "acceptance": "true",
    }])
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)

        # Registry fix notes refuse reads and never say `(you own it)`.
        notes = sup._registry_fix_notes("A", "registry tests failed: src/ref/types.spec.ts")
        assert notes and "read-only; declared in reads" in notes[0]
        assert "you own it" not in notes[0]
        assert "src/ref/types.spec.ts" not in store.read("/plan/tasks/A/owns")

        # Real `_diagnose` refuses a `reads` path and opens a human request instead of leasing it.
        sup._agent_stage = lambda *a, **k: (
            True,
            "ACTION: fix\nOWNS [src/ref/types.spec.ts]: need read-only file\nGUIDANCE: edit types",
            "m",
        )
        sup._open_request("A", 8, ["FAIL src/ref/types.spec.ts"])
        sup._diagnose("A", {**store.read("/plan/tasks/A"), "id": "A"}, wt_a)
        assert "src/ref/types.spec.ts" not in store.read("/plan/tasks/A/owns")
        assert store.read("/plan/tasks/A/status") == "request"
        live = [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "A" and r["released_at"] is None]
        for row in live:
            assert "src/ref/types.spec.ts" not in row["owns"]
    finally:
        sup.tracking.close()
        store.close()


def test_uncapped_widening_host_refreshers_and_merge_never_own_lease_or_commit_reads(tmp_path: Path) -> None:
    """Uncapped widening, all four host refreshers, and merge-conflict paths obey `reads`."""
    from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor

    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    auth_own = "tangram-backend/nest-backend/src/modules/auth/auth.service.ts"
    idx_file = "tangram-backend/nest-backend/src/modules/auth/auth.expected-indexes.ts"
    census_rel = site_census.CENSUS
    tier2_rel = "scripts/lib/ci-tier2-paths"
    derived_pin = "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json"
    p02_pin = "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts"
    p02_spec = "tangram-backend/nest-backend/src/projects/storage/__tests__/p02-source-census.spec.ts"
    jest_rel = "tangram-backend/nest-backend/node_modules/.bin/jest"
    conflict_ro = "tangram-backend/nest-backend/src/modules/billing/shared-contract.ts"
    refresh_script = "scripts/lib/ops/refresh-a02-pin.mjs"

    p02_jest = (
        "#!/bin/sh\n"
        "rc=0\n"
        "want=v0\n"
        "if grep -q '// moved' src/modules/auth/auth.service.ts; then want=v1; fi\n"
        "for t in \"$@\"; do case \"$t\" in --*) continue;; esac\n"
        "  if [ \"$P02_WRITE_PATH_SNAPSHOT\" = 1 ]; then\n"
        "    printf \"export const PATHS = ['%s'];\\n\" \"$want\" > src/projects/storage/project-store-paths.ts\n"
        "  elif ! grep -q \"'$want'\" src/projects/storage/project-store-paths.ts; then\n"
        "    echo \"FAIL $t\"\n"
        "    echo \"project-store-paths.ts drifted\"\n"
        "    rc=1\n"
        "  fi\n"
        "done\n"
        "exit $rc\n"
    )
    files = {
        auth_own: "import { Cron } from '@nestjs/schedule';\nexport class AuthSvc {\n  @Cron('* * * * *')\n  tick() {}\n}\n",
        census_rel: (
            "export const SCHEDULED_SITES = [\n"
            "  { site: 'modules/auth/auth.service.ts:3' },\n"
            "];\n"
        ),
        tier2_rel: "# tier2\ntangram-backend/nest-backend/src/a.expected-indexes.ts\n",
        derived_pin: '{"hash":"v0"}\n',
        p02_pin: "export const PATHS = ['v0'];\n",
        p02_spec: "// p02 source census\n",
        jest_rel: p02_jest,
        conflict_ro: "export const CONTRACT = 'base';\n",
        refresh_script: (
            "import fs from 'node:fs';\n"
            f"fs.writeFileSync({derived_pin!r}, JSON.stringify({{hash: 'v1'}}) + '\\n');\n"
        ),
    }
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    (repo / jest_rel).chmod(0o755)
    (repo / ".jbi").mkdir(exist_ok=True)
    (repo / ".jbi/additive-paths.json").write_text(
        json.dumps({"lease_only": [census_rel, tier2_rel, derived_pin, p02_pin]}), encoding="utf-8"
    )
    (repo / ".jbi/registry-tests.json").write_text(json.dumps({"groups": [{
        "cwd": "tangram-backend/nest-backend",
        "runner": "node_modules/.bin/jest",
        "when": ["tangram-backend/nest-backend/"],
        "tests": ["src/projects/storage/__tests__/p02-source-census.spec.ts"],
        "fixes": [{"test": "p02-source-census.spec.ts", "file": p02_pin, "do": "Refresh p02 snapshot."}],
    }]}), encoding="utf-8")
    base2 = wt.commit_all(repo, "seed")
    assert base2 is not None
    subprocess.run(
        ["git", "-C", str(repo), "push", "-q", "origin", "develop:develop"],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )

    all_reads = [census_rel, tier2_rel, derived_pin, p02_pin, conflict_ro]
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [
            {
                "id": "A", "title": "Task A", "goal": "Auth work", "deps": [],
                "owns": [auth_own, idx_file], "reads": all_reads, "acceptance": "true",
            },
            {
                "id": "B", "title": "Task B", "goal": "Own census", "deps": [],
                "owns": [census_rel], "acceptance": "true",
            },
        ],
        rigor_level="vibe",
        name="reads-uncapped",
        base_branch="develop",
        enable_agy=False,
    )
    store.commit(
        "account.status",
        Changes().set("accounts", "claude", {"enabled": False, "status": "missing"}),
        {},
    )
    sup._peer_monitor = pc.PeerFleetMonitor(sup.run_dir.parent, sup.run_dir, repo)
    try:
        wt_a = wt.create_worktree(repo, "A", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)

        # 1. Direct uncapped widening (`enforce_agent_cap=False`) and `_widen_host_additive_owns` refuse every `reads` path.
        refused: list[str] = []
        reasons: dict[str, str] = {}
        widened, conflicts = sup._widen_unleased_or_collect_conflicts(
            "A", all_reads, enforce_agent_cap=False, worktree=wt_a, out_refused=refused, out_reasons=reasons,
        )
        assert widened == [] and conflicts == []
        assert set(refused) == set(all_reads)
        assert all(reasons[p] == "declared in reads" for p in all_reads)
        sup._widen_host_additive_owns("A", [census_rel, tier2_rel, derived_pin, p02_pin])

        # 2. All four host refreshers skip/revert `reads` paths: never own, never lease, never commit, never block B.
        (wt_a / auth_own).write_text(
            "// moved\n// moved2\nimport { Cron } from '@nestjs/schedule';\n"
            "export class AuthSvc {\n  @Cron('* * * * *')\n  tick() {}\n}\n",
            encoding="utf-8",
        )
        (wt_a / idx_file).write_text("export const IDX = [];\n", encoding="utf-8")
        head_before_refresh = wt.commit_all(wt_a, "shift cron and add index")
        assert head_before_refresh is not None

        pinned = wt._RUNTIME_GIT.get(wt_a.resolve())
        assert sup._maybe_refresh_derived_pins("A", wt_a, pinned) == []
        with mock.patch.object(registry_tests, "LOCK_FILE", sup.run_dir / "registry.lock"):
            registry_tests._BASE_RED.clear()
            assert sup._refresh_p02_snapshot("A", wt_a) is False
            reg_ok, reg_notes = sup._run_registry_tests("A", wt_a, "develop")
        assert reg_ok is False
        assert any("p02-source-census.spec.ts" in line for line in reg_notes)
        assert any("read-only; declared in reads" in line for line in reg_notes)

        assert wt.head(wt_a, "HEAD") == head_before_refresh
        assert wt.dirty_paths(wt_a) == []
        assert (wt_a / p02_pin).read_text(encoding="utf-8") == "export const PATHS = ['v0'];\n"
        assert (wt_a / derived_pin).read_text(encoding="utf-8") == '{"hash":"v0"}\n'

        # Sibling B leases census_rel freely while A stays live!
        wt_b = wt.create_worktree(repo, "B", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_b, repo)
        lease_b = sup._task_lease("B", wt_b)
        assert lease_b["owns"] == [census_rel]

        # 3. Merge conflict on a `reads` path aborts cleanly in both `_sync_with_origin_base` and `_run_conflict_resolver_subagent`.
        (wt_a / conflict_ro).write_text("export const CONTRACT = 'task';\n", encoding="utf-8")
        head_before_sync = wt.commit_all(wt_a, "conflicting commit")
        (repo / conflict_ro).write_text("export const CONTRACT = 'origin';\n", encoding="utf-8")
        wt.commit_all(repo, "origin edit")
        subprocess.run(
            ["git", "-C", str(repo), "push", "-q", "origin", "develop:develop"],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )

        synced, sync_findings = sup._sync_with_origin_base("A", wt_a, "develop")
        assert synced is False
        assert any("declared in reads" in f and conflict_ro in f for f in sync_findings)
        assert wt.merge_in_progress(wt_a) is False
        assert wt.head(wt_a, "HEAD") == head_before_sync

        res_ok, res_findings = sup._run_conflict_resolver_subagent(
            "A", wt_a, [conflict_ro], "origin/develop", "merge_conflict"
        )
        assert res_ok is False
        assert any("declared in reads" in f and conflict_ro in f for f in res_findings)
        assert wt.merge_in_progress(wt_a) is False
        assert wt.head(wt_a, "HEAD") == head_before_sync

        # None of `all_reads` ever entered A's owns or fleet.db lease.
        owns_a = set(store.read("/plan/tasks/A/owns") or [])
        lease_a = set(
            [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "A" and r["released_at"] is None][0]["owns"]
        )
        for ro in all_reads:
            assert ro not in owns_a
            assert ro not in lease_a
    finally:
        registry_tests._BASE_RED.clear()
        sup.tracking.close()
        store.close()


def test_refresh_p02_snapshot_never_marks_reverted_reads_pin_proven(tmp_path: Path) -> None:
    """`_refresh_p02_snapshot` returns False on a reverted `reads` pin and True only when the pin already matches."""
    from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor

    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    auth_own = "tangram-backend/nest-backend/src/modules/auth/auth.service.ts"
    p02_pin = "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts"
    p02_spec = "tangram-backend/nest-backend/src/projects/storage/__tests__/p02-source-census.spec.ts"
    jest_rel = "tangram-backend/nest-backend/node_modules/.bin/jest"
    p02_jest = (
        "#!/bin/sh\n"
        "rc=0\n"
        "want=v0\n"
        "if grep -q 'changed' src/modules/auth/auth.service.ts; then want=v1; fi\n"
        "for t in \"$@\"; do case \"$t\" in --*) continue;; esac\n"
        "  if [ \"$P02_WRITE_PATH_SNAPSHOT\" = 1 ]; then\n"
        "    printf \"export const PATHS = ['%s'];\\n\" \"$want\" > src/projects/storage/project-store-paths.ts\n"
        "  elif ! grep -q \"'$want'\" src/projects/storage/project-store-paths.ts; then\n"
        "    echo \"FAIL $t\"\n"
        "    echo \"snapshot mismatch\"\n"
        "    rc=1\n"
        "  fi\n"
        "done\n"
        "exit $rc\n"
    )
    for rel, body in (
        (auth_own, "export const auth = 'base';\n"),
        (p02_pin, "export const PATHS = ['v0'];\n"),
        (p02_spec, "// p02\n"),
        (jest_rel, p02_jest),
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    (repo / jest_rel).chmod(0o755)
    (repo / ".jbi").mkdir(exist_ok=True)
    (repo / ".jbi/registry-tests.json").write_text(json.dumps({"groups": [{
        "cwd": "tangram-backend/nest-backend",
        "runner": "node_modules/.bin/jest",
        "when": ["tangram-backend/nest-backend/"],
        "tests": ["src/projects/storage/__tests__/p02-source-census.spec.ts"],
        "fixes": [{"test": "p02-source-census.spec.ts", "file": p02_pin, "do": "Refresh p02 snapshot."}],
    }]}), encoding="utf-8")
    base = wt.commit_all(repo, "seed")
    assert base is not None
    subprocess.run(
        ["git", "-C", str(repo), "push", "-q", "origin", "develop:develop"],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{
            "id": "A", "title": "Task A", "goal": "Auth work", "deps": [],
            "owns": [auth_own], "reads": [p02_pin], "acceptance": "true",
        }],
        rigor_level="vibe",
        name="p02-reads-proven",
        base_branch="develop",
        enable_agy=False,
    )
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)

        with mock.patch.object(registry_tests, "LOCK_FILE", sup.run_dir / "registry.lock"):
            registry_tests._BASE_RED.clear()
            # When the committed pin already matches, no revert happens and `_refresh_p02_snapshot` proves it.
            assert sup._refresh_p02_snapshot("A", wt_a) is True

            # After source drifts past the read-only pin, `_refresh_p02_snapshot` reverts the write and returns False.
            (wt_a / auth_own).write_text("export const auth = 'changed';\n", encoding="utf-8")
            head_drifted = wt.commit_all(wt_a, "drift auth")
            assert sup._refresh_p02_snapshot("A", wt_a) is False
            assert wt.head(wt_a, "HEAD") == head_drifted
            assert (wt_a / p02_pin).read_text(encoding="utf-8") == "export const PATHS = ['v0'];\n"
            assert p02_pin not in (store.read("/plan/tasks/A/owns") or [])

            # `_run_registry_tests` must NOT mark `p02-source-census.spec.ts` as proven; it must run and fail red.
            ok, notes = sup._run_registry_tests("A", wt_a, "develop")
            assert ok is False
            assert any("p02-source-census.spec.ts" in line for line in notes)
            assert any("read-only; declared in reads" in line for line in notes)
    finally:
        registry_tests._BASE_RED.clear()
        sup.tracking.close()
        store.close()
