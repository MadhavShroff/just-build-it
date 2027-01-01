"""Real-function tests for Items (5) and (7): post-implement plain-file prune and write/lease parity."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite.__main__ import parent_fence
from claude_mux_lite.harness import BashGuard, ToolError
from claude_mux_lite.mcp_tools import build_executor
from jbi import guards, peer_coordination as pc, protocol, site_census, tracking as tracking_mod, waves, worktrees as wt
from jbi.engine import Engine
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
    tmp_path: Path, repo: Path, tasks: list[dict], *, name: str = "prune-run", rigor_level: str = "vibe"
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
        .set("bootstrap", "branch", "main")
        .set("bootstrap", "base_branch", "main"),
        {},
    )
    sup = Supervisor(store, _NoopHooks(), run_dir, repo=repo, use_tmux=False)
    sup._reconcile_quota_pause = lambda: False
    sup._peer_monitor = pc.PeerFleetMonitor(runs_root, run_dir, repo)
    return sup, store


def test_tracking_shrink_lease_drops_unedited_paths_atomically_and_frees_siblings(tmp_path: Path) -> None:
    """`Tracking.shrink_lease` shrinks both task and live lease atomically and refuses widening or merged tasks."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    (repo / "src").mkdir(parents=True)
    (repo / "src/a.ts").write_text("export const a = 1;\n", encoding="utf-8")
    (repo / "src/b.ts").write_text("export const b = 1;\n", encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    tr = tracking_mod.Tracking(tmp_path / "fleet.db")
    try:
        wt_a = wt.create_worktree(repo, "A", base, tmp_path / "wts")
        wt_b = wt.create_worktree(repo, "B", base, tmp_path / "wts")
        tr.create_task(task_id="A", title="A", owns=["src/a.ts", "src/b.ts"], branch="jbi/A", worktree=wt_a, base_commit=base)
        tr.create_task(task_id="B", title="B", owns=["src/b.ts"], branch="jbi/B", worktree=wt_b, base_commit=base)
        tr.dispatch("A", session_id="s-A", owns=["src/a.ts", "src/b.ts"], branch="jbi/A", worktree=wt_a)

        # Sibling B is blocked while A holds src/b.ts.
        with pytest.raises(tracking_mod.LeaseError):
            tr.dispatch("B", session_id="s-B", owns=["src/b.ts"], branch="jbi/B", worktree=wt_b)

        # shrink_lease refuses adding an unowned path and refuses empty owns.
        with pytest.raises(tracking_mod.LeaseError):
            tr.shrink_lease("A", ["src/a.ts", "src/unowned.ts"])
        with pytest.raises(tracking_mod.InvalidInput):
            tr.shrink_lease("A", [])

        res = tr.shrink_lease("A", ["src/a.ts"])
        assert res["owns"] == ["src/a.ts"]
        assert res["pruned"] == ["src/b.ts"]
        assert res["lease"]["owns"] == ["src/a.ts"]
        assert tr.get_task("A")["owns"] == ["src/a.ts"]

        # Sibling B can now lease src/b.ts immediately while A stays live on src/a.ts.
        grant_b = tr.dispatch("B", session_id="s-B", owns=["src/b.ts"], branch="jbi/B", worktree=wt_b)
        assert grant_b["lease"]["owns"] == ["src/b.ts"]
        tr.authorize_write("A", "src/a.ts")
        with pytest.raises(tracking_mod.LeaseError):
            tr.authorize_write("A", "src/b.ts")
    finally:
        tr.close()


def test_post_implement_prune_drops_plain_files_and_keeps_dir_glob_pin_additive_companion_and_rename(
    tmp_path: Path,
) -> None:
    """After implement commits clean HEAD, untouched plain files leave while special owns and renames stay."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    census_pin = site_census.CENSUS
    additive_path = "src/shared/reg.ts"
    additive_comp = "src/shared/reg.helpers.ts"
    files = {
        "src/alpha.ts": "export const a = 1;\n",
        "src/alpha.helpers.ts": "export const ah = 1;\n",
        "src/beta.ts": "export const b = 1;\n",
        "src/old.ts": "export const moved = 1;\n",
        "src/dir/inside.ts": "export const d = 1;\n",
        "src/glob/one.ts": "export const g = 1;\n",
        census_pin: "export const SITES = [];\n",
        additive_path: "export const REG = [];\n",
        additive_comp: "export const REG_H = 1;\n",
    }
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    (repo / ".jbi").mkdir(exist_ok=True)
    (repo / ".jbi/additive-paths.json").write_text(json.dumps({"lease_only": [additive_path]}), encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    initial_owns = [
        "src/alpha.ts",
        "src/alpha.helpers.ts",
        "src/beta.ts",
        "src/old.ts",
        "src/new.ts",
        "src/dir",
        "src/dir/inside.ts",
        "src/glob/*.ts",
        "src/glob/one.ts",
        census_pin,
        additive_path,
        additive_comp,
        "e2e/w01/.out/**",
    ]
    sup, store = _make_sup(tmp_path, repo, [
        {"id": "A", "title": "Task A", "goal": "Edit alpha and rename old", "deps": [], "owns": initial_owns, "acceptance": "true"},
        {"id": "B", "title": "Task B", "goal": "Edit beta", "deps": [], "owns": ["src/beta.ts"], "acceptance": "true"},
    ])
    sup._sync_with_origin_base = lambda tid, worktree, base: (True, [])
    sup._capability_preflight = lambda tid: True
    try:
        def fake_run_stage(task_doc, stage, level, worktree, findings):
            if stage.name == "implement":
                (worktree / "src/alpha.ts").write_text("export const a = 2;\n", encoding="utf-8")
                wt.git(worktree, "mv", "src/old.ts", "src/new.ts")
                # First verify dirty HEAD blocks prune completely.
                assert sup._prune_unedited_owns("A", worktree, level) == []
                assert "src/beta.ts" in store.read("/plan/tasks/A/owns")
                wt.commit_all(worktree, "edit alpha and rename old to new")
                return True, "BRIEF A | ok | PASS", "sim"
            # Stop right after implement so we inspect post-implement pruned state directly.
            sup._stopping = "quit"
            return False, "stop after implement", None

        sup._run_stage = fake_run_stage
        sup._run_task_body("A")

        owns_after = set(store.read("/plan/tasks/A/owns") or [])
        pruned_after = list(store.read("/plan/tasks/A/pruned_owns") or [])
        live_a = [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "A" and r["released_at"] is None][0]

        # Only untouched plain file `src/beta.ts` left the claim.
        assert pruned_after == ["src/beta.ts"]
        assert "src/beta.ts" not in owns_after
        assert "src/beta.ts" not in live_a["owns"]
        assert sorted(owns_after) == sorted(live_a["owns"])

        # Touched file, rename source & target, dir, glob, plain owns covered by dir/glob, pin, additive, companions, and .out stayed.
        for must_keep in (
            "src/alpha.ts",
            "src/alpha.helpers.ts",
            "src/old.ts",
            "src/new.ts",
            "src/dir",
            "src/dir/inside.ts",
            "src/glob/*.ts",
            "src/glob/one.ts",
            census_pin,
            additive_path,
            additive_comp,
            "e2e/w01/.out/**",
        ):
            assert must_keep in owns_after, f"expected {must_keep} kept"
            assert must_keep in live_a["owns"], f"expected {must_keep} leased"

        # Sibling B can immediately claim freed `src/beta.ts` with no conflict in waves or fleet.db.
        assert waves.owns_conflict(store.read("/plan"), "B", ["A"]) is None
        wt_b = wt.create_worktree(repo, "B", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_b, repo)
        lease_b = sup._task_lease("B", wt_b)
        assert lease_b["owns"] == ["src/beta.ts"]
    finally:
        sup.tracking.close()
        store.close()


def test_after_prune_write_checks_and_lease_agree_and_refuse_pruned_file(tmp_path: Path) -> None:
    """After prune, fleet.db, store, ToolExecutor, BashGuard, and edit guards all refuse the pruned plain file."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    files = {
        "src/alpha.ts": "export const a = 1;\n",
        "src/beta.ts": "export const b = 1;\n",
        "src/beta.spec.ts": "it('b', () => {});\n",
        "src/shared/reg.ts": "export const REG = [];\n",
        "src/shared/reg.helpers.ts": "export const REG_H = 1;\n",
    }
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    (repo / ".jbi").mkdir(exist_ok=True)
    (repo / ".jbi/additive-paths.json").write_text(json.dumps({"lease_only": ["src/shared/reg.ts"]}), encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    sup, store = _make_sup(tmp_path, repo, [{
        "id": "A", "title": "Task A", "goal": "Edit alpha", "deps": [],
        "owns": ["src/alpha.ts", "src/beta.ts", "src/shared/reg.ts", "src/shared/reg.helpers.ts"],
        "acceptance": "true",
    }], name="parity-run")
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)

        # Construct a pre-prune BashGuard to prove even a live guard sees the shrunk fleet.db lease.
        brief0 = sup.run_dir / "b0.md"
        brief0.write_text("b", encoding="utf-8")
        pre_spec_path = sup._store_lite_spec(
            "A", "implement", wt_a, "sim", 0, brief0,
            sup.run_dir / "r0.md", sup.run_dir / "sessions" / "s-A-0", 60.0, provider="glm",
        )
        pre_fence = parent_fence(json.loads(pre_spec_path.read_text(encoding="utf-8")), sup.tracking)
        assert pre_fence.owned("src/beta.ts") is True
        assert pre_fence.owned("src/beta.spec.ts") is True

        # Commit edit to src/alpha.ts only and run real prune.
        (wt_a / "src/alpha.ts").write_text("export const a = 2;\n", encoding="utf-8")
        wt.commit_all(wt_a, "edit alpha")
        pruned = sup._prune_unedited_owns("A", wt_a, "vibe")
        assert pruned == ["src/beta.ts"]

        store_owns = store.read("/plan/tasks/A/owns")
        lease_owns = [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "A" and r["released_at"] is None][0]["owns"]
        assert sorted(store_owns) == sorted(lease_owns)
        assert "src/beta.ts" not in store_owns
        assert "src/shared/reg.helpers.ts" in store_owns

        # Pre-prune fence now refuses src/beta.ts and src/beta.spec.ts because authorize reads live fleet.db.
        assert pre_fence.owned("src/beta.ts") is False
        assert pre_fence.owned("src/beta.spec.ts") is False
        assert pre_fence.owned("src/alpha.ts") is True
        assert pre_fence.owned("src/shared/reg.helpers.ts") is True

        # Post-prune spec, ToolExecutor, BashGuard, and validate_worktree_edits all read the shrunk set.
        brief1 = sup.run_dir / "b1.md"
        brief1.write_text("b1", encoding="utf-8")
        post_spec_path = sup._store_lite_spec(
            "A", "implement", wt_a, "sim", 1, brief1, sup.run_dir / "r1.md",
            sup.run_dir / "sessions" / "s-A-1", 60.0, provider="glm",
        )
        post_spec = json.loads(post_spec_path.read_text(encoding="utf-8"))
        assert sorted(post_spec["owns"]) == sorted(lease_owns)
        executor = build_executor(post_spec, sup.tracking)
        try:
            with pytest.raises(ToolError, match="write refused"):
                executor._t_write_file({"path": "src/beta.ts", "content": "export const b = 2;\n"}, 1e9)
            with pytest.raises(ToolError, match="write refused"):
                executor._t_write_file({"path": "src/beta.spec.ts", "content": "it('bad', () => {});\n"}, 1e9)
            assert executor._t_write_file({"path": "src/alpha.ts", "content": "export const a = 3;\n"}, 1e9).startswith("OK:")
            assert executor._t_write_file(
                {"path": "src/shared/reg.helpers.ts", "content": "export const REG_H = 2;\n"}, 1e9
            ).startswith("OK:")
        finally:
            executor._private_git.__exit__()

        post_fence = parent_fence(post_spec, sup.tracking)
        (wt_a / "src/beta.ts").write_text("export const b = 9;\n", encoding="utf-8")
        errs = guards.validate_worktree_edits(wt_a, store_owns)
        assert any("src/beta.ts" in e for e in errs)
        reverted, _f_errs = post_fence.reconcile()
        assert "src/beta.ts" in reverted
        assert (wt_a / "src/beta.ts").read_text(encoding="utf-8") == "export const b = 1;\n"
    finally:
        sup.tracking.close()
        store.close()


def test_prune_keeps_concurrent_task_override_and_glob_coverage_under_lock(tmp_path: Path) -> None:
    """Real `Engine._task_override` and `_prune_unedited_owns` serialize under `_lock` and keep glob coverage."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    files = {
        "src/a.ts": "export const a = 1;\n",
        "src/b.ts": "export const b = 1;\n",
        "src/extra.ts": "export const extra = 1;\n",
        "src/covered/plain.ts": "export const p = 1;\n",
    }
    for rel, body in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    sup, store = _make_sup(tmp_path, repo, [
        {
            "id": "A", "title": "Task A", "goal": "Edit a", "deps": [],
            "owns": ["src/a.ts", "src/b.ts", "src/covered/plain.ts"], "acceptance": "true",
        },
        {
            "id": "B", "title": "Task B", "goal": "Edit b", "deps": [],
            "owns": ["src/b.ts"], "acceptance": "true",
        },
    ], name="concurrent-prune")
    engine = Engine(store, completer=None, runtime=sup)
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)

        (wt_a / "src/a.ts").write_text("export const a = 2;\n", encoding="utf-8")
        wt.commit_all(wt_a, "edit a only")

        git_done = threading.Event()
        db_updated = threading.Event()
        prune_ready_to_lock = threading.Event()
        prune_done = threading.Event()
        interleaved_mid_override = {"hit": False}
        errors: list[BaseException] = []
        pruned_box: dict[str, list[str]] = {}

        real_git_ignored = sup._git_ignored_paths
        real_update_owns = sup.update_task_owns

        def racy_git_ignored(worktree: Path, paths: list[str]) -> set[str] | None:
            result = real_git_ignored(worktree, paths)
            git_done.set()
            assert db_updated.wait(timeout=5.0)
            prune_ready_to_lock.set()
            return result

        def synchronized_update_owns(task_id: str, owns: list[str]) -> list[str]:
            assert git_done.wait(timeout=5.0)
            updated = real_update_owns(task_id, owns)
            db_updated.set()
            assert prune_ready_to_lock.wait(timeout=5.0)
            # If `engine._task_override` runs unlocked between `update_task_owns` and `store.log`,
            # prune finishes here and desyncs `fleet.db` from `store`.
            if prune_done.wait(timeout=0.15):
                interleaved_mid_override["hit"] = True
            return updated

        sup._git_ignored_paths = racy_git_ignored
        sup.update_task_owns = synchronized_update_owns

        def run_prune() -> None:
            try:
                pruned_box["paths"] = sup._prune_unedited_owns("A", wt_a, "vibe")
            except BaseException as exc:
                errors.append(exc)
            finally:
                prune_done.set()

        t_prune = threading.Thread(target=run_prune, daemon=True)
        t_prune.start()
        engine.submit({
            "id": "c-ovr-concurrent",
            "type": "task.override",
            "payload": {
                "task": "A",
                "owns": ["src/a.ts", "src/b.ts", "src/covered/plain.ts", "src/extra.ts", "src/covered/*.ts"],
            },
        })
        t_prune.join(timeout=5.0)
        assert not t_prune.is_alive()
        assert errors == []

        # Prune must not interleave between `update_task_owns` and `store.log`, and both stores agree.
        assert interleaved_mid_override["hit"] is False
        assert pruned_box["paths"] == ["src/b.ts"]
        owns_after = set(store.read("/plan/tasks/A/owns") or [])
        lease_after = set(
            [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "A" and r["released_at"] is None][0]["owns"]
        )
        assert owns_after == {"src/a.ts", "src/extra.ts", "src/covered/*.ts", "src/covered/plain.ts"}
        assert lease_after == owns_after
        assert store.read("/plan/tasks/A/pruned_owns") == ["src/b.ts"]

        # `authorize_write` agrees with `store` on every path, and sibling B leases pruned `src/b.ts`.
        assert sup.tracking.authorize_write("A", "src/extra.ts") == "src/extra.ts"
        assert sup.tracking.authorize_write("A", "src/covered/plain.ts") == "src/covered/plain.ts"
        with pytest.raises(tracking_mod.LeaseError):
            sup.tracking.authorize_write("A", "src/b.ts")
        wt_b = wt.create_worktree(repo, "B", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_b, repo)
        assert sup._task_lease("B", wt_b)["owns"] == ["src/b.ts"]

        # Direct Tracking.shrink_lease(drop_owns=...) drops only the requested path and refuses emptying a lease.
        res = sup.tracking.shrink_lease("A", drop_owns=["src/extra.ts"])
        assert res["pruned"] == ["src/extra.ts"]
        assert set(res["owns"]) == {"src/a.ts", "src/covered/*.ts", "src/covered/plain.ts"}
        with pytest.raises(tracking_mod.LeaseError):
            sup.tracking.shrink_lease("A", drop_owns=["src/a.ts", "src/covered/*.ts", "src/covered/plain.ts"])
    finally:
        sup.tracking.close()
        store.close()


def test_prune_adopts_shrink_lease_owns_and_never_interleaves_engine_task_override(tmp_path: Path) -> None:
    """`_prune_unedited_owns` writes the `owns` returned by `shrink_lease` and serializes with `engine._task_override`."""
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    for rel, body in (
        ("src/a.ts", "export const a = 1;\n"),
        ("src/b.ts", "export const b = 1;\n"),
        ("src/extra.ts", "export const extra = 1;\n"),
        ("src/fleet-only.ts", "export const f = 1;\n"),
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    sup, store = _make_sup(tmp_path, repo, [
        {"id": "A", "title": "Task A", "goal": "Edit a", "deps": [], "owns": ["src/a.ts", "src/b.ts"], "acceptance": "true"},
        {"id": "B", "title": "Task B", "goal": "Edit b", "deps": [], "owns": ["src/b.ts"], "acceptance": "true"},
    ], name="shrink-return-and-override")
    engine = Engine(store, completer=None, runtime=sup)
    try:
        wt_a = wt.create_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_a, repo)
        sup._task_lease("A", wt_a)
        (wt_a / "src/a.ts").write_text("export const a = 2;\n", encoding="utf-8")
        wt.commit_all(wt_a, "edit a")

        # 1. If `fleet.db` already holds an extra leased path, `_prune_unedited_owns` writes `shrink_lease`'s returned owns.
        sup.tracking.widen_lease("A", ["src/fleet-only.ts"])
        pruned = sup._prune_unedited_owns("A", wt_a, "vibe")
        assert pruned == ["src/b.ts"]
        store_owns = set(store.read("/plan/tasks/A/owns") or [])
        lease_owns = set(
            [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "A" and r["released_at"] is None][0]["owns"]
        )
        assert store_owns == {"src/a.ts", "src/fleet-only.ts"}
        assert lease_owns == store_owns

        # 2. Reverse order: `engine._task_override` waiting while prune holds `_lock` runs cleanly after prune commits.
        engine.submit({
            "id": "c-restore-b",
            "type": "task.override",
            "payload": {"task": "A", "owns": ["src/a.ts", "src/b.ts"]},
        })
        in_shrink = threading.Event()
        override_started = threading.Event()
        override_done = threading.Event()
        override_interleaved = {"hit": False}
        errors: list[BaseException] = []
        real_shrink = sup.tracking.shrink_lease

        def paused_shrink(task_id: str, *args, **kwargs):
            res = real_shrink(task_id, *args, **kwargs)
            in_shrink.set()
            assert override_started.wait(timeout=5.0)
            if override_done.wait(timeout=0.15):
                override_interleaved["hit"] = True
            return res

        sup.tracking.shrink_lease = paused_shrink

        def run_override() -> None:
            try:
                assert in_shrink.wait(timeout=5.0)
                override_started.set()
                engine.submit({
                    "id": "c-after-prune",
                    "type": "task.override",
                    "payload": {"task": "A", "owns": ["src/a.ts", "src/extra.ts"]},
                })
            except BaseException as exc:
                errors.append(exc)
            finally:
                override_done.set()

        t_ovr = threading.Thread(target=run_override, daemon=True)
        t_ovr.start()
        pruned2 = sup._prune_unedited_owns("A", wt_a, "vibe")
        t_ovr.join(timeout=5.0)
        assert not t_ovr.is_alive()
        assert errors == []
        assert pruned2 == ["src/b.ts"]
        assert override_interleaved["hit"] is False

        final_store = set(store.read("/plan/tasks/A/owns") or [])
        final_lease = set(
            [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "A" and r["released_at"] is None][0]["owns"]
        )
        assert final_store == {"src/a.ts", "src/extra.ts"}
        assert final_lease == final_store
        assert sup.tracking.authorize_write("A", "src/extra.ts") == "src/extra.ts"
        with pytest.raises(tracking_mod.LeaseError):
            sup.tracking.authorize_write("A", "src/b.ts")
    finally:
        sup.tracking.close()
        store.close()
