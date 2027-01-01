"""Real-function tests for Items (2), (3), and (4): agent widening cap, host exemption, and uncapped merges."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import guards, peer_coordination as pc, protocol, rigor, site_census, waves, worktrees as wt
from jbi.store import Changes, Store, now
from jbi.supervisor import (
    Supervisor,
    _extract_shared_registry_oos_paths,
    _extract_widenable_paths,
    _resolve_gap_files,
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


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    return proc.stdout.strip()


def _make_sup(
    tmp_path: Path,
    repo: Path,
    tasks: list[dict],
    *,
    name: str = "cap-run",
    rigor_level: str = "high",
    base_branch: str = "main",
) -> tuple[Supervisor, Store]:
    runs_root = tmp_path / "runs"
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
        .set("bootstrap", "branch", base_branch)
        .set("bootstrap", "base_branch", base_branch),
        {},
    )
    sup = Supervisor(store, _NoopHooks(), run_dir, repo=repo, use_tmux=False)
    sup._reconcile_quota_pause = lambda: False
    sup._peer_monitor = pc.PeerFleetMonitor(runs_root, run_dir, repo)
    return sup, store


def test_agent_widen_cap_six_paths_across_attempts_and_already_owned_free(tmp_path: Path) -> None:
    """Agent widening caps at 6 extra paths per task, skips owned paths/companions, and escalates the 7th."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    (repo / "src" / "auth" / "__tests__").mkdir(parents=True)
    (repo / "src" / "auth" / "login.ts").write_text("export const login = 1;\n", encoding="utf-8")
    big_companion = "src/auth/__tests__/login.spec.ts"
    (repo / big_companion).write_text("it('ok', () => {});\n" * 2600, encoding="utf-8")
    specs: list[str] = []
    for i in range(9):
        rel = f"src/auth/__tests__/case{i}.spec.ts"
        (repo / rel).write_text(f"export const c{i} = {i};\n", encoding="utf-8")
        specs.append(rel)
    base = wt.commit_all(repo, "init")
    assert base is not None

    # 1. Single extraction caps at 6 paths.
    detail_all = "\n".join(f"FAIL {p}" for p in specs)
    extracted = _extract_widenable_paths(detail_all, repo, ["src/auth/login.ts"])
    assert len(extracted) == 6
    assert extracted == specs[:6]

    # 2. Already-owned files (even >2,500 lines) in a glob do not spend slots.
    owned_six = ["src/auth/login.ts", big_companion, *specs[:4]]
    glob_files, glob_refused = _resolve_gap_files(repo, ["src/auth/__tests__/*.spec.ts"], owned_six)
    assert glob_refused == []
    assert big_companion in glob_files

    # 3. Across attempts in real `_run_task_body`, a task widens at most 6 extra paths,
    # names an already-owned >2,500-line companion with 0 slots spent, and sends the 7th to diagnosis.
    sup, store = _make_sup(tmp_path, repo, [{
        "id": "A", "title": "Task A", "goal": "Update auth", "deps": [],
        "owns": ["src/auth/login.ts"], "acceptance": "true",
    }], rigor_level="vibe")
    sup._sync_with_origin_base = lambda tid, worktree, base: (True, [])
    sup._capability_preflight = lambda tid: True
    try:
        calls = {"n": 0}

        def fake_run_stage(task_doc, stage, level, worktree, findings):
            if stage.role != "implement":
                return True, "ok", None
            calls["n"] += 1
            if calls["n"] == 1:
                return False, "\n".join(f"FAIL {p}" for p in specs[:4]), "sim-s"
            if calls["n"] == 2:
                return False, "\n".join(f"FAIL {p}" for p in specs[4:9]), "sim-s"
            if calls["n"] == 3:
                # At 6/6 cap: naming an already-owned >2,500-line companion spends 0 slots and succeeds.
                return False, f"OUT_OF_SCOPE [{big_companion}]: name companion", "sim-s"
            if calls["n"] == 4:
                # At 6/6 cap: requesting a 7th unowned file triggers ownership_gap -> diagnosis due.
                return False, f"OUT_OF_SCOPE [{specs[6]}]: seventh file", "sim-s"
            sup._stopping = "quit"
            return False, "stop", "sim-s"

        sup._run_stage = fake_run_stage
        sup._run_task_body("A")

        owns = set(store.read("/plan/tasks/A/owns") or [])
        auto_widened = list(store.read("/plan/tasks/A/auto_widened_owns") or [])
        assert set(specs[:6]).issubset(owns)
        assert big_companion in owns
        assert big_companion not in auto_widened
        assert len(auto_widened) == 6
        assert auto_widened == specs[:6]
        assert specs[6] not in owns
        assert specs[7] not in owns
        assert specs[8] not in owns
        diag = store.read("/plan/tasks/A/diagnosis") or {}
        assert diag.get("due") is True
    finally:
        sup.tracking.close()
        store.close()


def test_agent_widen_refuses_over_2500_lines_and_other_module_until_diagnosis(tmp_path: Path) -> None:
    """Files >2,500 lines and cross-module paths are refused for agents until real `_diagnose` adds them."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    auth_dir = "tangram-backend/nest-backend/src/modules/auth"
    auth_own = f"{auth_dir}/auth.service.ts"
    ok_2500 = f"{auth_dir}/boundary.spec.ts"
    huge_2501 = f"{auth_dir}/huge.spec.ts"
    billing_spec = "tangram-backend/nest-backend/src/modules/billing/__tests__/billing.spec.ts"
    test_own = "tangram-backend/nest-backend/test/auth.e2e-spec.ts"
    src_child = "tangram-backend/nest-backend/src/mikro-orm.config.ts"
    read_spec = f"{auth_dir}/readonly.spec.ts"
    for rel in (auth_own, billing_spec, test_own, src_child, read_spec):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("export const x = 1;\n", encoding="utf-8")
    (repo / ok_2500).write_text("line\n" * 2500, encoding="utf-8")
    (repo / huge_2501).write_text("line\n" * 2501, encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    detail = f"OUT_OF_SCOPE [{ok_2500}, {huge_2501}, {billing_spec}, {read_spec}]: need files\n"
    assert _extract_widenable_paths(detail, repo, [auth_own], reads=[read_spec]) == [ok_2500]

    # Normalized directory own, test/ own, and direct src/ child own still block billing.
    for owns_case in ([auth_dir], [auth_own, test_own], [test_own], [auth_own, src_child], [src_child]):
        assert billing_spec not in _extract_widenable_paths(
            f"OUT_OF_SCOPE [{billing_spec}]: cross module\n", repo, owns_case
        )

    # Real `_diagnose` can grant >2,500-line and cross-module files, but still refuses `reads`.
    sup, store = _make_sup(tmp_path, repo, [{
        "id": "A", "title": "Task A", "goal": "Auth work", "deps": [],
        "owns": [auth_own], "reads": [read_spec], "acceptance": "true",
    }], name="diag-override")
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)

        sup._agent_stage = lambda *a, **k: (
            True,
            f"ACTION: fix\nOWNS [{huge_2501}]: huge\nOWNS [{billing_spec}]: billing\nGUIDANCE: edit both",
            "m",
        )
        sup._open_request("A", 8, [f"FAIL {huge_2501}", f"FAIL {billing_spec}"])
        sup._diagnose("A", {**store.read("/plan/tasks/A"), "id": "A"}, wt_a)
        owns_after = set(store.read("/plan/tasks/A/owns") or [])
        assert huge_2501 in owns_after
        assert billing_spec in owns_after
        assert read_spec not in owns_after
    finally:
        sup.tracking.close()
        store.close()


def test_shared_registry_oos_and_registry_fix_notes_have_no_host_exemption(tmp_path: Path) -> None:
    """Agents get NO host-pin or additive exemption in shared-registry OOS or `_registry_fix_notes`."""
    from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor

    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    auth_own = "tangram-backend/nest-backend/src/modules/auth/auth.service.ts"
    pin_rel = "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts"
    p02_spec = "tangram-backend/nest-backend/src/projects/storage/__tests__/p02-snapshot-promotion.spec.ts"
    census_rel = site_census.CENSUS
    additive_billing = "tangram-backend/nest-backend/src/modules/billing/reg.spec.ts"
    read_spec = "tangram-backend/nest-backend/src/modules/auth/__tests__/ro.spec.ts"
    huge_spec = "tangram-backend/nest-backend/src/modules/auth/__tests__/huge.spec.ts"
    same_mod_specs = [
        f"tangram-backend/nest-backend/src/modules/auth/__tests__/s{i}.spec.ts" for i in range(7)
    ]
    for rel in (auth_own, pin_rel, p02_spec, census_rel, additive_billing, read_spec, *same_mod_specs):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("export const x = 1;\n", encoding="utf-8")
    (repo / huge_spec).write_text("export const h = 1;\n" * 2501, encoding="utf-8")
    (repo / ".jbi").mkdir(exist_ok=True)
    (repo / ".jbi/additive-paths.json").write_text(
        json.dumps({"lease_only": [additive_billing, census_rel, pin_rel]}), encoding="utf-8"
    )
    (repo / ".jbi/registry-tests.json").write_text(json.dumps({"groups": [{
        "cwd": "tangram-backend/nest-backend",
        "runner": "true",
        "when": ["tangram-backend/nest-backend/"],
        "tests": ["src/reg.spec.ts"],
        "fixes": [
            {"test": "reg.spec.ts", "file": additive_billing, "do": "Update billing reg."},
            {"test": "huge-reg.spec.ts", "file": huge_spec, "do": "Update huge."},
            {"test": "pin-reg.spec.ts", "file": pin_rel, "do": "Update pin."},
            {"test": "p02-reg.spec.ts", "file": p02_spec, "do": "Update p02."},
        ],
    }]}), encoding="utf-8")
    base2 = wt.commit_all(repo, "seed")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{
            "id": "T1", "title": "T1", "goal": "Update auth", "deps": [],
            "owns": [auth_own], "reads": [read_spec], "acceptance": "true",
        }],
        rigor_level="vibe",
        name="no-agent-host-exempt",
        base_branch="develop",
        enable_agy=True,
    )
    sup._peer_monitor = pc.PeerFleetMonitor(sup.run_dir.parent, sup.run_dir, repo)
    assert sup._frontier_resolver_available() is True
    try:
        all_requested = [pin_rel, p02_spec, census_rel, additive_billing, read_spec, huge_spec, *same_mod_specs]

        def fake_agent_stage(task, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None):
            if forced_choice is None:
                return False, f"OUT_OF_SCOPE [{', '.join(all_requested)}]: need updates", "glm-5-4"
            return True, "updated", forced_choice.model

        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = MagicMock(return_value=(True, "exit 0\nok"))
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))
        sup._task_update("T1", diagnosis={"count": 99})

        sup._run_task_body("T1")

        owns = set(store.read("/plan/tasks/T1/owns") or [])
        auto_widened = list(store.read("/plan/tasks/T1/auto_widened_owns") or [])
        # Only same-module specs within the 6-path cap enter owns; host pins & cross-module paths are refused.
        assert auto_widened == same_mod_specs[:6]
        assert set(same_mod_specs[:6]).issubset(owns)
        assert same_mod_specs[6] not in owns
        assert pin_rel not in owns
        assert p02_spec not in owns
        assert census_rel not in owns
        assert additive_billing not in owns
        assert huge_spec not in owns
        assert read_spec not in owns
        # Remaining refused gaps were NOT dropped: task paused on ownership_gap request.
        assert store.read("/plan/tasks/T1/status") == "request"

        # Registry fix notes also obey the cap even at 0/6 slots: refuse cross-module additive, p02, pin, and >2,500 lines.
        sup._task_update("T1", status="running", owns=[auth_own], auto_widened_owns=[])
        notes_cross = sup._registry_fix_notes("T1", "registry tests failed: reg.spec.ts")
        assert notes_cross and "not widened" in notes_cross[0] and "you own it" not in notes_cross[0]
        assert additive_billing not in store.read("/plan/tasks/T1/owns")

        notes_huge = sup._registry_fix_notes("T1", "registry tests failed: huge-reg.spec.ts")
        assert notes_huge and "not widened" in notes_huge[0] and "you own it" not in notes_huge[0]
        assert huge_spec not in store.read("/plan/tasks/T1/owns")

        notes_pin = sup._registry_fix_notes("T1", "registry tests failed: pin-reg.spec.ts")
        assert notes_pin and "not widened" in notes_pin[0] and "you own it" not in notes_pin[0]
        assert pin_rel not in store.read("/plan/tasks/T1/owns")

        notes_p02 = sup._registry_fix_notes("T1", "registry tests failed: p02-reg.spec.ts")
        assert notes_p02 and "not widened" in notes_p02[0] and "you own it" not in notes_p02[0]
        assert p02_spec not in store.read("/plan/tasks/T1/owns")
    finally:
        store.close()
        sup.tracking.close()


def test_host_pin_refreshers_bypass_agent_cap_while_agents_stay_capped(tmp_path: Path) -> None:
    """All four host pin refreshers widen & pass methodology at cap 6/6, while agent widening refuses them."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    auth_own = "tangram-backend/nest-backend/src/modules/auth/auth.service.ts"
    auth_spec = "tangram-backend/nest-backend/src/modules/auth/__tests__/auth.spec.ts"
    idx_file = "tangram-backend/nest-backend/src/modules/auth/auth.expected-indexes.ts"
    tier2_rel = "scripts/lib/ci-tier2-paths"
    census_rel = site_census.CENSUS
    derived_pin = "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json"
    p02_pin = "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts"
    header_pin = "tangram-backend/nest-backend/src/platform-direct/native/__tests__/header-census.ts"
    refresh_script = "scripts/lib/ops/refresh-a02-pin.mjs"
    prior_six = [f"tangram-backend/nest-backend/src/modules/auth/__tests__/w{i}.spec.ts" for i in range(6)]

    files = {
        auth_own: "import { Cron } from '@nestjs/schedule';\nexport class AuthSvc {\n  @Cron('* * * * *')\n  tick() {}\n}\n",
        auth_spec: "it('auth', () => {});\n",
        tier2_rel: "# tier2\ntangram-backend/nest-backend/src/a.expected-indexes.ts\n",
        census_rel: (
            "export const SCHEDULED_SITES = [\n"
            "  { site: 'modules/auth/auth.service.ts:3' },\n"
            "];\n"
        ),
        derived_pin: '{"hash":"v0"}\n',
        p02_pin: "export const PATHS = ['v0'];\n",
        header_pin: "export const HEADERS = ['v0'];\n" + ("// pad\n" * 2505),
        refresh_script: (
            "import fs from 'node:fs';\n"
            f"fs.writeFileSync({derived_pin!r}, JSON.stringify({{hash: 'v1'}}) + '\\n');\n"
        ),
        **{p: "export const w = 1;\n" for p in prior_six},
    }
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    (repo / ".jbi").mkdir(exist_ok=True)
    (repo / ".jbi/additive-paths.json").write_text(
        json.dumps({"lease_only": [tier2_rel, census_rel, derived_pin, p02_pin, header_pin]}), encoding="utf-8"
    )
    base = wt.commit_all(repo, "init")
    assert base is not None

    sup, store = _make_sup(tmp_path, repo, [{
        "id": "A", "title": "Task A", "goal": "Edit auth", "deps": [],
        "owns": [auth_own, auth_spec, idx_file, *prior_six],
        "acceptance": "true",
    }], name="host-pins-exempt")
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)
        sup._task_update("A", auto_widened_owns=list(prior_six))

        # First prove an AGENT cannot widen ANY short host pin without diagnosis (even at 0/6 cap).
        assert _extract_widenable_paths(
            f"OUT_OF_SCOPE [{tier2_rel}, {census_rel}, {derived_pin}, {p02_pin}]: agent pin request",
            wt_a, [auth_own],
        ) == []
        refused: list[str] = []
        w_agent, _c = sup._widen_unleased_or_collect_conflicts(
            "A", [tier2_rel, census_rel, derived_pin, p02_pin, header_pin],
            enforce_agent_cap=True, worktree=wt_a, out_refused=refused,
        )
        assert w_agent == []
        assert set(refused) == {tier2_rel, census_rel, derived_pin, p02_pin, header_pin}

        # Shift @Cron down by 2 lines, add an expected-indexes file, and commit owned work.
        (wt_a / auth_own).write_text(
            "// moved\n// moved2\nimport { Cron } from '@nestjs/schedule';\n"
            "export class AuthSvc {\n  @Cron('* * * * *')\n  tick() {}\n}\n",
            encoding="utf-8",
        )
        (wt_a / auth_spec).write_text("it('auth moved', () => {});\n", encoding="utf-8")
        (wt_a / idx_file).write_text("export const IDX = [];\n", encoding="utf-8")
        wt.commit_all(wt_a, "auth work")

        # Run real host refreshers 1, 2, 3 (`_refresh_scheduled_sites`, `_maybe_refresh_derived_pins`,
        # `_sync_ci_tier2_expected_indexes`).
        pinned = wt._RUNTIME_GIT.get(wt_a.resolve())
        refreshed = sup._maybe_refresh_derived_pins("A", wt_a, pinned)
        assert census_rel in refreshed
        assert derived_pin in refreshed
        assert tier2_rel in refreshed

        # Run real host refresher 4 (`_commit_census_pins` on short p02 pin and >2,500-line header pin).
        (wt_a / p02_pin).write_text("export const PATHS = ['v1'];\n", encoding="utf-8")
        (wt_a / header_pin).write_text("export const HEADERS = ['v1'];\n" + ("// pad\n" * 2505), encoding="utf-8")
        assert sup._commit_census_pins("A", wt_a) is True

        # Every refreshed pin is now owned, leased, spent 0 agent cap slots, and passes methodology!
        owns_now = set(store.read("/plan/tasks/A/owns") or [])
        lease_owns = set(
            [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "A" and r["released_at"] is None][0]["owns"]
        )
        for pin in (tier2_rel, census_rel, derived_pin, p02_pin, header_pin):
            assert pin in owns_now
            assert pin in lease_owns
        assert store.read("/plan/tasks/A/auto_widened_owns") == prior_six
        mech = guards.check_mechanical_methodology(
            wt_a, store.read("/plan/tasks/A"), store.read("/plan/tasks/A/owns"), base_branch="main"
        )
        assert not any("modified unowned" in f for f in mech), mech
    finally:
        sup.tracking.close()
        store.close()


def test_merge_conflict_widening_stays_uncapped_while_agent_oos_is_capped(tmp_path: Path) -> None:
    """Merge conflict widening stays 9741abc (uncapped), while agent widening on the same file is refused."""
    from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor

    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    auth_own = "tangram-backend/nest-backend/src/modules/auth/auth.service.ts"
    billing_big = "tangram-backend/nest-backend/src/modules/billing/big.ts"
    prior_six = [f"tangram-backend/nest-backend/src/modules/auth/__tests__/m{i}.spec.ts" for i in range(6)]
    for rel in (auth_own, *prior_six):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("export const x = 1;\n", encoding="utf-8")
    (repo / billing_big).parent.mkdir(parents=True, exist_ok=True)
    (repo / billing_big).write_text("export const v = 'base';\n" + ("// pad\n" * 2505), encoding="utf-8")
    base2 = wt.commit_all(repo, "seed")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path, repo,
        [{
            "id": "T1", "title": "T1", "goal": "Auth task", "deps": [],
            "owns": [auth_own, *prior_six], "acceptance": "true",
        }],
        rigor_level="vibe", name="merge-uncapped", base_branch="develop", enable_agy=False,
    )
    store.commit(
        "account.status",
        Changes().set("accounts", "claude", {"enabled": False, "status": "missing"}),
        {},
    )
    sup._peer_monitor = pc.PeerFleetMonitor(sup.run_dir.parent, sup.run_dir, repo)
    try:
        wt1 = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt1, repo)
        sup._task_lease("T1", wt1)
        sup._task_update("T1", auto_widened_owns=list(prior_six))

        # 1. Agent widening on >2,500-line cross-module file (and at 6/6 cap) is REFUSED.
        assert _extract_widenable_paths(
            f"OUT_OF_SCOPE [{billing_big}]: agent request", wt1, [auth_own]
        ) == []
        refused: list[str] = []
        w_agent, _c = sup._widen_unleased_or_collect_conflicts(
            "T1", [billing_big], enforce_agent_cap=True, worktree=wt1, out_refused=refused
        )
        assert w_agent == []
        assert refused == [billing_big]
        assert billing_big not in store.read("/plan/tasks/T1/owns")

        # 2. Real `_sync_with_origin_base` encountering a merge conflict on that exact same file
        # widens it as in 9741abc (no cap refusal, no merge_scope_refusal request, 0 agent slots spent).
        (wt1 / billing_big).write_text("export const v = 'task';\n" + ("// pad\n" * 2505), encoding="utf-8")
        wt.commit_all(wt1, "task edit")
        (repo / billing_big).write_text("export const v = 'origin';\n" + ("// pad\n" * 2505), encoding="utf-8")
        wt.commit_all(repo, "origin edit")
        _git(repo, "push", "-q", "origin", "develop:develop")

        synced, sync_findings = sup._sync_with_origin_base("T1", wt1, "develop")
        assert synced is False
        assert billing_big in store.read("/plan/tasks/T1/owns")
        assert store.read("/plan/tasks/T1/auto_widened_owns") == prior_six
        assert any("conflict markers" in f for f in sync_findings)
        assert store.read("/requests") == {}
    finally:
        store.close()
        sup.tracking.close()


def test_host_pin_paths_stay_cross_module_for_every_agent_door_and_after_host_refresh(tmp_path: Path) -> None:
    """Host pins are cross-module for every task and never open their modules after a host refresh."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    auth_own = "tangram-backend/nest-backend/src/modules/auth/auth.service.ts"
    storage_own = "tangram-backend/nest-backend/src/projects/storage/store.service.ts"
    tier2_rel = "scripts/lib/ci-tier2-paths"
    derived_pin = "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json"
    p02_pin = "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts"
    p02_spec = "tangram-backend/nest-backend/src/projects/storage/__tests__/p02-snapshot-promotion.spec.ts"
    census_rel = site_census.CENSUS
    header_pin = "tangram-backend/nest-backend/src/platform-direct/native/__tests__/header-census.ts"
    boot_other = "tangram-backend/nest-backend/src/bootstrap/other.service.ts"
    plat_other = "tangram-backend/nest-backend/src/platform-direct/native/__tests__/other.spec.ts"

    files = {
        auth_own: "import { Cron } from '@nestjs/schedule';\nexport class AuthSvc {\n  @Cron('* * * * *')\n  tick() {}\n}\n",
        storage_own: "export const store = 1;\n",
        tier2_rel: "# tier2\n",
        derived_pin: '{"hash":"v0"}\n',
        p02_pin: "export const PATHS = ['v0'];\n",
        p02_spec: "it('p02', () => {});\n",
        census_rel: (
            "export const SCHEDULED_SITES = [\n"
            "  { site: 'modules/auth/auth.service.ts:3' },\n"
            "];\n"
        ),
        header_pin: "export const HEADERS = ['v0'];\n",
        boot_other: "export const otherBoot = 1;\n",
        plat_other: "it('other plat', () => {});\n",
    }
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    (repo / ".jbi").mkdir(exist_ok=True)
    (repo / ".jbi/additive-paths.json").write_text(
        json.dumps({"lease_only": [tier2_rel, derived_pin, p02_pin, census_rel, header_pin]}),
        encoding="utf-8",
    )
    (repo / ".jbi/registry-tests.json").write_text(json.dumps({"groups": [{
        "cwd": "tangram-backend/nest-backend",
        "runner": "true",
        "when": ["tangram-backend/nest-backend/"],
        "tests": ["src/reg.spec.ts"],
        "fixes": [
            {"test": "p02-pin.spec.ts", "file": p02_pin, "do": "Update p02 pin."},
            {"test": "a02-pin.spec.ts", "file": derived_pin, "do": "Update a02 pin."},
            {"test": "tier2-pin.spec.ts", "file": tier2_rel, "do": "Update tier2."},
            {"test": "p02-spec.spec.ts", "file": p02_spec, "do": "Update p02 spec."},
            {"test": "boot-other.spec.ts", "file": boot_other, "do": "Update boot other."},
        ],
    }]}), encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    # 1. Every short host pin is cross-module for an auth task AND even for a same-dir storage task.
    for owns_case in ([auth_own], [storage_own]):
        for pin in (tier2_rel, derived_pin, p02_pin, census_rel, header_pin):
            detail = f"OUT_OF_SCOPE [{pin}]: need pin\n"
            assert _extract_widenable_paths(detail, repo, owns_case) == []
            assert _extract_shared_registry_oos_paths(detail, repo, owns_case) == []

    # 2. Cross-module p02-*.ts is refused for an auth task through OUT_OF_SCOPE and shared-registry OOS.
    p02_detail = f"OUT_OF_SCOPE [{p02_spec}]: need p02\n"
    assert _extract_widenable_paths(p02_detail, repo, [auth_own]) == []
    assert _extract_shared_registry_oos_paths(p02_detail, repo, [auth_own]) == []

    sup, store = _make_sup(tmp_path, repo, [
        {"id": "A", "title": "Auth", "goal": "Auth", "deps": [], "owns": [auth_own], "acceptance": "true"},
        {"id": "S", "title": "Storage", "goal": "Storage", "deps": [], "owns": [storage_own], "acceptance": "true"},
    ], name="host-pin-cross-mod")
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)
        wt_s = wt.create_worktree(repo, "S", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_s, repo)
        sup._task_lease("S", wt_s)

        # 3. Registry fix notes at 0/6 cap refuse host pins (even for same-dir storage task) and cross-module p02.
        for tid, test_name, target_rel in (
            ("A", "p02-pin.spec.ts", p02_pin),
            ("S", "p02-pin.spec.ts", p02_pin),
            ("A", "a02-pin.spec.ts", derived_pin),
            ("A", "tier2-pin.spec.ts", tier2_rel),
            ("A", "p02-spec.spec.ts", p02_spec),
        ):
            notes = sup._registry_fix_notes(tid, f"registry tests failed: {test_name}")
            assert notes and "not widened" in notes[0] and "cross-module" in notes[0]
            assert target_rel not in store.read(f"/plan/tasks/{tid}/owns")

        # 4. After real host refreshers add startup-assertions.service.ts and header-census.ts to A's owns,
        # src/bootstrap/ and src/platform-direct/ STILL stay closed to agent widening!
        (wt_a / auth_own).write_text(
            "// moved\nimport { Cron } from '@nestjs/schedule';\nexport class AuthSvc {\n  @Cron('* * * * *')\n  tick() {}\n}\n",
            encoding="utf-8",
        )
        wt.commit_all(wt_a, "shift cron")
        assert sup._refresh_scheduled_sites("A", wt_a, wt._RUNTIME_GIT.get(wt_a.resolve())) is True
        (wt_a / header_pin).write_text("export const HEADERS = ['v1'];\n", encoding="utf-8")
        assert sup._commit_census_pins("A", wt_a) is True

        owns_a = list(store.read("/plan/tasks/A/owns") or [])
        assert census_rel in owns_a
        assert header_pin in owns_a

        assert _extract_widenable_paths(f"OUT_OF_SCOPE [{boot_other}]: need boot\n", wt_a, owns_a) == []
        assert _extract_widenable_paths(f"OUT_OF_SCOPE [{plat_other}]: need plat\n", wt_a, owns_a) == []
        refused_after: list[str] = []
        w_after, _c = sup._widen_unleased_or_collect_conflicts(
            "A", [boot_other, plat_other], enforce_agent_cap=True, worktree=wt_a, out_refused=refused_after,
        )
        assert w_after == []
        assert set(refused_after) == {boot_other, plat_other}
        notes_boot = sup._registry_fix_notes("A", "registry tests failed: boot-other.spec.ts")
        assert notes_boot and "not widened" in notes_boot[0] and "cross-module" in notes_boot[0]
        assert boot_other not in store.read("/plan/tasks/A/owns")
    finally:
        sup.tracking.close()
        store.close()


def test_repo_root_files_are_cross_module_for_module_tasks_and_bounded_for_root_tasks(tmp_path: Path) -> None:
    """Repo-root files are cross-module for module tasks and bounded to the root scope for root-file tasks."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    auth_own = "tangram-backend/nest-backend/src/modules/auth/auth.service.ts"
    billing_file = "tangram-backend/nest-backend/src/modules/billing/b.ts"
    root_src_file = "src/auth/login.ts"
    tsconfig = "tsconfig.json"
    jest_cfg = "jest.config.ts"
    pkg_json = "package.json"
    for rel, body in (
        (auth_own, "export const auth = 1;\n"),
        (billing_file, "export const billing = 1;\n"),
        (root_src_file, "export const login = 1;\n"),
        (tsconfig, '{"compilerOptions":{}}\n'),
        (jest_cfg, "export default {};\n"),
        (pkg_json, '{"name":"repo"}\n'),
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    # 1. Tasks owning module paths cannot widen repo-root files via OUT_OF_SCOPE without diagnosis.
    for owns_case in ([auth_own], [root_src_file]):
        assert _extract_widenable_paths(
            "OUT_OF_SCOPE [./tsconfig.json, ./jest.config.ts]: root config\n", repo, owns_case
        ) == []

    # 2. A task owning a repo-root file cannot widen into any module, but can widen another unprotected root file.
    assert _extract_widenable_paths(
        f"OUT_OF_SCOPE [{billing_file}, {root_src_file}]: module files\n", repo, [tsconfig]
    ) == []
    assert _extract_widenable_paths(
        "OUT_OF_SCOPE [./jest.config.ts, ./package.json]: root config\n", repo, [tsconfig]
    ) == [jest_cfg]

    # 3. Real supervisor widening (`enforce_agent_cap=True`) enforces the exact same rule, while `_diagnose` still overrides.
    sup, store = _make_sup(tmp_path, repo, [
        {"id": "A", "title": "Auth", "goal": "Auth", "deps": [], "owns": [auth_own], "acceptance": "true"},
        {"id": "R", "title": "Root", "goal": "Root", "deps": [], "owns": [tsconfig], "acceptance": "true"},
    ], name="repo-root-cap")
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)
        wt_r = wt.create_worktree(repo, "R", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_r, repo)
        sup._task_lease("R", wt_r)

        refused_a: list[str] = []
        reasons_a: dict[str, str] = {}
        w_a, _c_a = sup._widen_unleased_or_collect_conflicts(
            "A", ["./tsconfig.json", "./jest.config.ts"],
            enforce_agent_cap=True, worktree=wt_a, out_refused=refused_a, out_reasons=reasons_a,
        )
        assert w_a == []
        assert set(refused_a) == {tsconfig, jest_cfg}
        assert reasons_a[tsconfig] == "cross-module path"
        assert reasons_a[jest_cfg] == "cross-module path"

        refused_r: list[str] = []
        reasons_r: dict[str, str] = {}
        w_r, _c_r = sup._widen_unleased_or_collect_conflicts(
            "R", [billing_file, root_src_file, "./jest.config.ts"],
            enforce_agent_cap=True, worktree=wt_r, out_refused=refused_r, out_reasons=reasons_r,
        )
        assert w_r == [jest_cfg]
        assert set(refused_r) == {billing_file, root_src_file}
        assert reasons_r[billing_file] == "cross-module path"
        assert reasons_r[root_src_file] == "cross-module path"
        assert billing_file not in (store.read("/plan/tasks/R/owns") or [])
        assert jest_cfg in (store.read("/plan/tasks/R/owns") or [])

        # Real `_diagnose` can grant a repo-root file to A and a module file to R.
        sup._agent_stage = lambda *a, **k: (
            True, f"ACTION: fix\nOWNS [{billing_file}]: need billing\nGUIDANCE: edit billing", "m"
        )
        sup._open_request("R", 8, [f"OUT_OF_SCOPE [{billing_file}]: need billing"])
        sup._diagnose("R", {**store.read("/plan/tasks/R"), "id": "R"}, wt_r)
        assert billing_file in (store.read("/plan/tasks/R/owns") or [])
    finally:
        sup.tracking.close()
        store.close()
