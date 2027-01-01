"""Unit and integration tests for all 6 deterministic JBI host pipeline upgrades."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, guards, model_slots, models, protocol, rigor, waves
from jbi import worktrees as wt
from jbi.store import Store
from jbi.supervisor import Supervisor


class _NoopHooks:
    def bootstrap_finished(self, *args):
        pass

    task_merged = wave_completed = all_merged = stopped = bootstrap_finished


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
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
    return proc.stdout.strip()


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


def _advance_origin(tmp: Path, origin: Path, files: dict[str, str], branch: str = "develop") -> str:
    clone = tmp / f"pusher-{time.monotonic_ns()}"
    _git(tmp, "clone", "-q", str(origin), str(clone))
    _git(clone, "checkout", "-q", "-B", branch, f"origin/{branch}")
    for rel_path, content in files.items():
        target = clone / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        _git(clone, "add", rel_path)
    _git(clone, "commit", "-qm", f"advance {', '.join(sorted(files))}")
    _git(clone, "push", "-q", "origin", f"{branch}:{branch}")
    sha = wt.head(clone, "HEAD")
    assert sha is not None
    return sha


def _make_supervisor(
    tmp: Path,
    repo: Path,
    tasks: list[dict],
    *,
    rigor_level: str = "high",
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
        ],
        "review": [
            {"provider": "agy", "model": "gemini-4-neon-high"},
        ],
    }
    state["accounts"]["glm"] = {"enabled": True, "status": "ok"}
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


# ---- 1. Deterministic Derived-Pin & Registry Refresh -----------------------------


def test_pin_script_autodiscovery_commits_only_script_updated_pins_and_reverts_failures(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    ops = repo / "scripts" / "lib" / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    a02_rel = "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json"
    p02_rel = "tangram-backend/nest-backend/docs/runbooks/p02-pin.json"
    bad_rel = "tangram-backend/nest-backend/docs/runbooks/bad-pin.json"
    for rel, body in (
        (a02_rel, '{"hash": "old-a02"}\n'),
        (p02_rel, '{"hash": "old-p02"}\n'),
        (bad_rel, '{"hash": "good-before"}\n'),
        ("src/unrelated.txt", "before\n"),
    ):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")

    (ops / "refresh-a02-rc-pin.mjs").write_text(
        f"import fs from 'node:fs';\nfs.writeFileSync({a02_rel!r}, JSON.stringify({{hash: 'new-a02'}}) + '\\n');\n",
        encoding="utf-8",
    )
    (ops / "refresh-p02-pin.mjs").write_text(
        f"import fs from 'node:fs';\nfs.writeFileSync({p02_rel!r}, JSON.stringify({{hash: 'new-p02'}}) + '\\n');\n",
        encoding="utf-8",
    )
    (ops / "refresh-broken-pin.mjs").write_text(
        f"import fs from 'node:fs';\nfs.writeFileSync({bad_rel!r}, '{{broken');\nprocess.exit(1);\n",
        encoding="utf-8",
    )
    (ops / "other-helper.mjs").write_text(
        "import fs from 'node:fs';\nfs.writeFileSync('SHOULD_NOT_RUN.txt', 'nope');\n",
        encoding="utf-8",
    )
    base2 = wt.commit_all(repo, "seed pin scripts")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="vibe",
        name="pin-discovery",
    )
    try:
        worktree = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        sup._task_lease("T1", worktree)
        # Leave an unrelated dirty edit to prove host commits ONLY the script's updated pin files.
        (worktree / "src" / "unrelated.txt").write_text("local-dirty\n", encoding="utf-8")

        pinned = wt._RUNTIME_GIT.get(worktree.resolve())
        refreshed = sup._maybe_refresh_derived_pins("T1", worktree, pinned)

        assert sorted(refreshed) == sorted([a02_rel, p02_rel])
        assert json.loads((worktree / a02_rel).read_text(encoding="utf-8")) == {"hash": "new-a02"}
        assert json.loads((worktree / p02_rel).read_text(encoding="utf-8")) == {"hash": "new-p02"}
        # Failing script's partial corruption must be reverted.
        assert (worktree / bad_rel).read_text(encoding="utf-8") == '{"hash": "good-before"}\n'
        # Non-matching script must never execute.
        assert not (worktree / "SHOULD_NOT_RUN.txt").exists()
        # Unrelated dirty file must NOT have been committed.
        assert wt.dirty_paths(worktree) == ["src/unrelated.txt"]
        assert wt.git(worktree, "show", "HEAD:src/unrelated.txt") == "before"
    finally:
        store.close()
        sup.tracking.close()


def test_ci_tier2_paths_autosync_on_expected_indexes_additive_owned_and_refused(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    tier2_rel = "scripts/lib/ci-tier2-paths"
    tier2_file = repo / tier2_rel
    tier2_file.parent.mkdir(parents=True, exist_ok=True)
    tier2_file.write_text(
        "# DB schema\n"
        "tangram-backend/nest-backend/src/alpha/alpha.expected-indexes.ts\n"
        "tangram-backend/nest-backend/src/zeta/zeta.expected-indexes.ts\n",
        encoding="utf-8",
    )
    (repo / ".jbi").mkdir(parents=True, exist_ok=True)
    (repo / ".jbi" / "additive-paths.json").write_text(
        json.dumps({"paths": [tier2_rel]}),
        encoding="utf-8",
    )
    base2 = wt.commit_all(repo, "seed ci-tier2-paths")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    idx_rel = "tangram-backend/nest-backend/src/billing/billing.expected-indexes.ts"
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [
            {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": [idx_rel], "acceptance": "true"},
            {"id": "T2", "title": "T2", "goal": "G", "deps": [], "owns": [idx_rel], "acceptance": "true"},
        ],
        rigor_level="vibe",
        name="tier2-sync",
    )
    try:
        # Case 1: Additive path authorizes deterministic sync in sorted order.
        wt1 = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt1, repo)
        (wt1 / idx_rel).parent.mkdir(parents=True, exist_ok=True)
        (wt1 / idx_rel).write_text("export const BILLING_INDEXES = [];\n", encoding="utf-8")
        c1 = wt.commit_all(wt1, "T1 add expected-indexes")
        assert c1 is not None
        sup._task_lease("T1", wt1)
        sup._task_update("T1", commit=c1)
        sup.tracking.record_commit("T1", c1)

        refreshed = sup._maybe_refresh_derived_pins("T1", wt1, wt._RUNTIME_GIT.get(wt1.resolve()))
        assert refreshed == [tier2_rel]
        lines = (wt1 / tier2_rel).read_text(encoding="utf-8").splitlines()
        assert lines == [
            "# DB schema",
            "tangram-backend/nest-backend/src/alpha/alpha.expected-indexes.ts",
            idx_rel,
            "tangram-backend/nest-backend/src/zeta/zeta.expected-indexes.ts",
        ]
        assert wt.dirty_paths(wt1) == []
        assert tier2_rel in (store.read("/plan/tasks/T1/owns") or [])
        # Idempotent on second call.
        assert sup._maybe_refresh_derived_pins("T1", wt1, wt._RUNTIME_GIT.get(wt1.resolve())) == []

        # Case 2: Neither owned nor additive -> must NOT modify scripts/lib/ci-tier2-paths.
        (repo / ".jbi" / "additive-paths.json").write_text(json.dumps({"paths": []}), encoding="utf-8")
        sup._additive_cache = (None, ())
        wt2 = wt.create_worktree(repo, "T2", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt2, repo)
        (wt2 / idx_rel).parent.mkdir(parents=True, exist_ok=True)
        (wt2 / idx_rel).write_text("export const BILLING_INDEXES = [];\n", encoding="utf-8")
        wt.commit_all(wt2, "T2 add expected-indexes")
        assert sup._maybe_refresh_derived_pins("T2", wt2, wt._RUNTIME_GIT.get(wt2.resolve())) == []
        assert idx_rel not in (wt2 / tier2_rel).read_text(encoding="utf-8")
    finally:
        store.close()
        sup.tracking.close()


# ---- 2. Deterministic Additive-List Merge Resolver ------------------------------


def test_additive_merge_resolver_unions_all_pure_additive_files_with_zero_llm_tokens(tmp_path: Path) -> None:
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    app_rel = "src/app.module.ts"
    feat_rel = "src/features.ts"
    tier2_rel = "scripts/lib/ci-tier2-paths"
    list_rel = "src/list.json"

    for rel, body in (
        (
            app_rel,
            "import { CoreModule } from './core';\n"
            "\n"
            "export const MODULES = [\n"
            "  CoreModule,\n"
            "];\n",
        ),
        (
            feat_rel,
            "export const FEATURES = {\n"
            "  chat: true,\n"
            "};\n",
        ),
        (
            tier2_rel,
            "tangram-backend/nest-backend/src/alpha/alpha.expected-indexes.ts\n",
        ),
        (
            list_rel,
            '{\n  "items": [\n    "base-item"\n  ]\n}\n',
        ),
        (
            ".jbi/additive-paths.json",
            json.dumps({"paths": [app_rel, feat_rel, tier2_rel, list_rel]}),
        ),
    ):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    base2 = wt.commit_all(repo, "seed additive files")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": [app_rel, feat_rel, tier2_rel, list_rel], "acceptance": "true"}],
        rigor_level="fast",
        name="additive-zero-llm",
    )
    try:
        worktree = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        (worktree / app_rel).write_text(
            "import { CoreModule } from './core';\n"
            "import { AlphaModule } from './alpha';\n"
            "\n"
            "export const MODULES = [\n"
            "  CoreModule,\n"
            "  AlphaModule,\n"
            "];\n",
            encoding="utf-8",
        )
        (worktree / feat_rel).write_text(
            "export const FEATURES = {\n"
            "  chat: true,\n"
            "  alphaEnabled: true,\n"
            "};\n",
            encoding="utf-8",
        )
        (worktree / tier2_rel).write_text(
            "tangram-backend/nest-backend/src/alpha/alpha.expected-indexes.ts\n"
            "tangram-backend/nest-backend/src/billing/billing.expected-indexes.ts\n",
            encoding="utf-8",
        )
        (worktree / list_rel).write_text(
            '{\n  "items": [\n    "base-item",\n    "alpha-item"\n  ]\n}\n',
            encoding="utf-8",
        )
        task_head = wt.commit_all(worktree, "T1 additive additions")
        assert task_head is not None
        sup._task_lease("T1", worktree)
        sup._task_update("T1", commit=task_head)
        sup.tracking.record_commit("T1", task_head)

        origin_tip = _advance_origin(
            tmp_path,
            origin,
            {
                app_rel: (
                    "import { CoreModule } from './core';\n"
                    "import { BetaModule } from './beta';\n"
                    "\n"
                    "export const MODULES = [\n"
                    "  CoreModule,\n"
                    "  BetaModule,\n"
                    "];\n"
                ),
                feat_rel: (
                    "export const FEATURES = {\n"
                    "  chat: true,\n"
                    "  betaEnabled: false,\n"
                    "};\n"
                ),
                tier2_rel: (
                    "tangram-backend/nest-backend/src/alpha/alpha.expected-indexes.ts\n"
                    "tangram-backend/nest-backend/src/voice/voice.expected-indexes.ts\n"
                ),
                list_rel: '{\n  "items": [\n    "base-item",\n    "beta-item"\n  ]\n}\n',
            },
            branch="develop",
        )

        sup._run_conflict_resolver_subagent = MagicMock(side_effect=AssertionError("LLM resolver must not run"))
        sup._agent_stage = MagicMock(side_effect=AssertionError("LLM agent must not run"))

        synced, findings = sup._sync_with_origin_base("T1", worktree, "develop")

        assert synced is True
        assert findings == []
        sup._run_conflict_resolver_subagent.assert_not_called()
        sup._agent_stage.assert_not_called()
        assert not wt.merge_in_progress(worktree)
        assert wt.has_conflict_markers(worktree) == []
        assert wt.dirty_paths(worktree) == []
        merged_head = wt.head(worktree, "HEAD")
        assert merged_head is not None and wt.is_ancestor(worktree, origin_tip, merged_head)

        app_text = (worktree / app_rel).read_text(encoding="utf-8")
        assert "import { AlphaModule } from './alpha';" in app_text
        assert "import { BetaModule } from './beta';" in app_text
        assert "AlphaModule," in app_text and "BetaModule," in app_text

        feat_text = (worktree / feat_rel).read_text(encoding="utf-8")
        assert "alphaEnabled: true," in feat_text and "betaEnabled: false," in feat_text

        tier2_text = (worktree / tier2_rel).read_text(encoding="utf-8")
        assert "billing.expected-indexes.ts" in tier2_text
        assert "voice.expected-indexes.ts" in tier2_text

        list_data = json.loads((worktree / list_rel).read_text(encoding="utf-8"))
        assert list_data == {"items": ["base-item", "alpha-item", "beta-item"]}
    finally:
        store.close()
        sup.tracking.close()


def test_additive_merge_hands_only_remaining_semantic_and_non_additive_files_to_llm(tmp_path: Path) -> None:
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    feat_rel = "src/features.ts"
    reg_rel = "src/registry.ts"
    logic_rel = "src/logic.ts"

    for rel, body in (
        (feat_rel, "export const FEATURES = {\n  chat: true,\n};\n"),
        (reg_rel, "export const CONFIG = {\n  mode: 'base',\n};\n"),
        (logic_rel, "export function run(): number {\n  return 0;\n}\n"),
        (".jbi/additive-paths.json", json.dumps({"paths": [feat_rel, reg_rel]})),
    ):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    base2 = wt.commit_all(repo, "seed mixed conflict files")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": [logic_rel], "acceptance": "true"}],
        rigor_level="fast",
        name="mixed-additive-llm",
    )
    try:
        worktree = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        (worktree / feat_rel).write_text("export const FEATURES = {\n  chat: true,\n  taskFlag: true,\n};\n", encoding="utf-8")
        (worktree / reg_rel).write_text("export const CONFIG = {\n  mode: 'task-mode',\n};\n", encoding="utf-8")
        (worktree / logic_rel).write_text("export function run(): number {\n  return 1;\n}\n", encoding="utf-8")
        task_head = wt.commit_all(worktree, "T1 edits")
        assert task_head is not None
        sup._task_lease("T1", worktree)
        sup._task_update("T1", commit=task_head)
        sup.tracking.record_commit("T1", task_head)

        _advance_origin(
            tmp_path,
            origin,
            {
                feat_rel: "export const FEATURES = {\n  chat: true,\n  originFlag: true,\n};\n",
                reg_rel: "export const CONFIG = {\n  mode: 'origin-mode',\n};\n",
                logic_rel: "export function run(): number {\n  return 2;\n}\n",
            },
            branch="develop",
        )

        handed_files: list[str] = []

        def fake_agent_stage(task, stage, wt_path, findings, *, discard=True, forced_choice=None, delta_from=None):
            # feat_rel must ALREADY be cleanly resolved and staged with zero conflict markers!
            assert wt.has_conflict_markers(wt_path, [feat_rel]) == []
            assert "taskFlag: true," in (wt_path / feat_rel).read_text(encoding="utf-8")
            assert "originFlag: true," in (wt_path / feat_rel).read_text(encoding="utf-8")
            # Prompt must list ONLY the remaining unresolved files (not feat_rel).
            joined = "\n".join(findings)
            assert feat_rel not in joined
            assert reg_rel in joined and logic_rel in joined
            handed_files.extend(wt.conflicted_files(wt_path))
            (wt_path / reg_rel).write_text("export const CONFIG = {\n  mode: 'merged-mode',\n};\n", encoding="utf-8")
            (wt_path / logic_rel).write_text("export function run(): number {\n  return 3;\n}\n", encoding="utf-8")
            return True, "resolved remaining", forced_choice.model

        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = MagicMock(return_value=(True, "exit 0\nok"))

        synced, findings = sup._sync_with_origin_base("T1", worktree, "develop")

        assert synced is True
        assert findings == []
        assert sorted(handed_files) == sorted([logic_rel, reg_rel])
        assert not wt.merge_in_progress(worktree)
        assert wt.has_conflict_markers(worktree) == []
        assert wt.dirty_paths(worktree) == []
        assert "taskFlag: true," in (worktree / feat_rel).read_text(encoding="utf-8")
        assert "originFlag: true," in (worktree / feat_rel).read_text(encoding="utf-8")
        assert "merged-mode" in (worktree / reg_rel).read_text(encoding="utf-8")
    finally:
        store.close()
        sup.tracking.close()


def test_resolve_additive_conflicts_rejects_symbol_collision_json_object_and_delete_modify(tmp_path: Path) -> None:
    cases = {
        "sym_conflict.ts": (
            "<<<<<<< HEAD\n"
            "import { Foo } from './a';\n"
            "=======\n"
            "import { Foo } from './b';\n"
            ">>>>>>> origin/develop\n"
        ),
        "reexport_conflict.ts": (
            "<<<<<<< HEAD\n"
            "export { Bar } from './a';\n"
            "=======\n"
            "export { Bar } from './b';\n"
            ">>>>>>> origin/develop\n"
        ),
        "rc_conflict.json": (
            "<<<<<<< HEAD\n"
            '{"storeRegistryHash": "from-task"}\n'
            "=======\n"
            '{"storeRegistryHash": "from-origin"}\n'
            ">>>>>>> origin/develop\n"
        ),
        "delete_modify.ts": (
            "export const LIST = [\n"
            "<<<<<<< HEAD\n"
            "=======\n"
            "  'kept',\n"
            ">>>>>>> origin/develop\n"
            "];\n"
        ),
        "id_redef.ts": (
            "export const STORES = [\n"
            "<<<<<<< HEAD\n"
            "  { id: 'store-a', version: 1 },\n"
            "=======\n"
            "  { id: 'store-a', version: 2 },\n"
            ">>>>>>> origin/develop\n"
            "];\n"
        ),
    }
    for name, content in cases.items():
        (tmp_path / name).write_text(content, encoding="utf-8")

    resolved, unresolved = wt.resolve_additive_conflicts(tmp_path, list(cases.keys()), list(cases.keys()))
    assert resolved == []
    assert sorted(unresolved) == sorted(cases.keys())
    # Original conflict markers must remain completely untouched on rejected files.
    for name, content in cases.items():
        assert (tmp_path / name).read_text(encoding="utf-8") == content


# ---- 3. Host Deterministic Autofix Pass -----------------------------------------


def test_autofix_worktree_edits_runs_eslint_and_prettier_strictly_on_owned_files(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    bin_dir = pkg / "node_modules" / ".bin"
    bin_dir.mkdir(parents=True)
    (pkg / "package.json").write_text('{"name": "pkg"}\n', encoding="utf-8")
    (pkg / "src").mkdir()
    (pkg / "src" / "owned.ts").write_text("export const x=1\n", encoding="utf-8")
    (pkg / "src" / "owned.json").write_text('{"a":1}\n', encoding="utf-8")
    (pkg / "src" / "unowned.ts").write_text("export const y=2\n", encoding="utf-8")
    (pkg / "src" / "notes.md").write_text("# raw\n", encoding="utf-8")

    eslint_log = tmp_path / "eslint.log"
    prettier_log = tmp_path / "prettier.log"
    eslint_bin = bin_dir / "eslint"
    eslint_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"Path({str(eslint_log)!r}).write_text('\\n'.join(sys.argv[1:]))\n"
        "for arg in sys.argv[2:]:\n"
        "    p = Path(arg)\n"
        "    p.write_text(p.read_text().replace('x=1', 'x = 1;'))\n"
        "sys.exit(1)\n",  # Non-zero exit after fixing must remain non-blocking!
        encoding="utf-8",
    )
    eslint_bin.chmod(0o755)
    prettier_bin = bin_dir / "prettier"
    prettier_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"Path({str(prettier_log)!r}).write_text('\\n'.join(sys.argv[1:]))\n"
        "for arg in sys.argv[2:]:\n"
        "    p = Path(arg)\n"
        "    p.write_text(p.read_text().rstrip() + ' // formatted\\n' if p.suffix != '.json' else '{\\n  \"a\": 1\\n}\\n')\n",
        encoding="utf-8",
    )
    prettier_bin.chmod(0o755)

    dirty = ["pkg/src/owned.ts", "pkg/src/owned.json", "pkg/src/unowned.ts", "pkg/src/notes.md", "pkg/package.json"]
    owns = ["pkg/src/owned.ts", "pkg/src/owned.json", "pkg/src/notes.md", "pkg/package.json"]

    modified = guards.autofix_worktree_edits(tmp_path, dirty, owns)

    assert modified == ["pkg/src/owned.json", "pkg/src/owned.ts"]
    assert (pkg / "src" / "owned.ts").read_text(encoding="utf-8") == "export const x = 1; // formatted\n"
    assert (pkg / "src" / "owned.json").read_text(encoding="utf-8") == '{\n  "a": 1\n}\n'
    # Unowned, non-JS/TS/JSON, and protected files must never be modified.
    assert (pkg / "src" / "unowned.ts").read_text(encoding="utf-8") == "export const y=2\n"
    assert (pkg / "src" / "notes.md").read_text(encoding="utf-8") == "# raw\n"
    assert (pkg / "package.json").read_text(encoding="utf-8") == '{"name": "pkg"}\n'
    # ESLint receives .ts only (not .json); Prettier receives both owned .ts and .json.
    assert "src/owned.ts" in eslint_log.read_text(encoding="utf-8")
    assert "owned.json" not in eslint_log.read_text(encoding="utf-8")
    assert "unowned.ts" not in eslint_log.read_text(encoding="utf-8")
    assert "src/owned.json" in prettier_log.read_text(encoding="utf-8")


def test_autofix_absent_binaries_fail_safe_and_f6_source_root_boundary(tmp_path: Path) -> None:
    wt_dir = tmp_path / "wt"
    (wt_dir / "src").mkdir(parents=True)
    (wt_dir / "src" / "a.ts").write_text("export const a = 1;\n", encoding="utf-8")
    # No binaries present -> safe empty result.
    assert guards.autofix_worktree_edits(wt_dir, ["src/a.ts"], ["src/a.ts"]) == []

    # Plant a binary inside worktree itself: when source_root is given (F6), worktree binary is never executed.
    marker = tmp_path / "EVIL-RAN"
    (wt_dir / "node_modules" / ".bin").mkdir(parents=True)
    evil = wt_dir / "node_modules" / ".bin" / "prettier"
    evil.write_text(f"#!/bin/sh\necho bad > {marker}\n", encoding="utf-8")
    evil.chmod(0o755)
    assert guards.autofix_worktree_edits(wt_dir, ["src/a.ts"], ["src/a.ts"], source_root=wt_dir) == []
    assert not marker.exists()


def test_autofix_skips_preexisting_tracked_files_in_git_worktree(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    tracked = repo / "src" / "legacy.ts"
    tracked.parent.mkdir(parents=True, exist_ok=True)
    tracked.write_text("export const   legacySingleLine = 1;\n", encoding="utf-8")
    wt.commit_all(repo, "add legacy")

    deps_root = tmp_path / "deps-source"
    bin_dir = deps_root / "node_modules" / ".bin"
    bin_dir.mkdir(parents=True)
    prettier_bin = bin_dir / "prettier"
    prettier_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        "for arg in sys.argv[2:]:\n"
        "    p = Path(arg)\n"
        "    p.write_text('// REFORMATTED\\n' + p.read_text())\n",
        encoding="utf-8",
    )
    prettier_bin.chmod(0o755)

    tracked.write_text("export const   legacySingleLine = 1;\nexport const added = 2;\n", encoding="utf-8")
    brand_new = repo / "src" / "fresh.ts"
    brand_new.write_text("export const fresh = 3;\n", encoding="utf-8")

    modified = guards.autofix_worktree_edits(
        repo,
        ["src/legacy.ts", "src/fresh.ts"],
        ["src/legacy.ts", "src/fresh.ts"],
        source_root=deps_root,
    )
    assert modified == ["src/fresh.ts"]
    assert "// REFORMATTED" not in tracked.read_text(encoding="utf-8")
    assert "// REFORMATTED" in brand_new.read_text(encoding="utf-8")


def test_supervisor_runs_autofix_before_validate_and_refreshes_pins_after_implement(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    tier2_rel = "scripts/lib/ci-tier2-paths"
    (repo / tier2_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / tier2_rel).write_text("src/alpha.expected-indexes.ts\n", encoding="utf-8")
    (repo / ".jbi").mkdir(parents=True, exist_ok=True)
    (repo / ".jbi" / "additive-paths.json").write_text(json.dumps({"paths": [tier2_rel]}), encoding="utf-8")
    (repo / ".gitignore").write_text("node_modules/\n", encoding="utf-8")
    base2 = wt.commit_all(repo, "seed repo")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    # Install trusted prettier in deps_root (outside worktree).
    deps_root = tmp_path / "deps-source"
    bin_dir = deps_root / "node_modules" / ".bin"
    bin_dir.mkdir(parents=True)
    prettier_bin = bin_dir / "prettier"
    prettier_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        "for arg in sys.argv[2:]:\n"
        "    p = Path(arg)\n"
        "    p.write_text(p.read_text().replace('const  v=1', 'const v = 1;'))\n",
        encoding="utf-8",
    )
    prettier_bin.chmod(0o755)

    idx_rel = "src/billing.expected-indexes.ts"
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T-AUTO", "title": "Auto", "goal": "G", "deps": [], "owns": [idx_rel], "acceptance": "true"}],
        rigor_level="vibe",
        name="autofix-wired",
    )
    try:
        worktree = wt.create_worktree(repo, "T-AUTO", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        sup._task_lease("T-AUTO", worktree)

        call_order: list[str] = []
        orig_autofix = guards.autofix_worktree_edits
        orig_validate = guards.validate_worktree_edits

        def wrapped_autofix(*a, **kw):
            call_order.append("autofix")
            return orig_autofix(*a, **kw)

        def wrapped_validate(*a, **kw):
            call_order.append("validate")
            return orig_validate(*a, **kw)

        def fake_run_session(tid, stage_name, cmd, cwd, provider, model, attempt, **_kw):
            # Agent writes unformatted owned expected-indexes.ts and writes a passing receipt.
            (cwd / idx_rel).parent.mkdir(parents=True, exist_ok=True)
            (cwd / idx_rel).write_text("export const  v=1\n", encoding="utf-8")
            receipt = briefs.receipt_path(sup.run_dir, tid, stage_name, attempt)
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(f"BRIEF {tid} | {stage_name} | PASS\n", encoding="utf-8")
            return MagicMock(status={"exit_code": 0})

        sup.run_session = fake_run_session
        sup._store_lite_spec = MagicMock(return_value=tmp_path / "spec.json")
        state = store.snapshot()[1]
        task = store.read("/plan/tasks/T-AUTO")
        impl_stage = rigor.Stage("implement", "implement", "Implement")
        choice = models.Choice("glm", "glm-5-4", "S")

        with patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(deps_root)}), \
             patch.object(guards, "autofix_worktree_edits", side_effect=wrapped_autofix), \
             patch.object(guards, "validate_worktree_edits", side_effect=wrapped_validate):
            ok, _detail, _model = sup._agent_stage_with_choice(
                task, impl_stage, worktree, [], state=state, choice=choice
            )

        assert ok is True
        assert call_order == ["autofix", "validate"]
        assert (worktree / idx_rel).read_text(encoding="utf-8") == "export const v = 1;\n"
        # Post-implement derived pin sync must have automatically added idx_rel to scripts/lib/ci-tier2-paths.
        assert idx_rel in (worktree / tier2_rel).read_text(encoding="utf-8")
        assert wt.dirty_paths(worktree) == []
    finally:
        store.close()
        sup.tracking.close()


# ---- 4. Deterministic Mechanical methodology-audit & dry-run Gate ---------------


def test_check_mechanical_methodology_pass_and_failure_modes(tmp_path: Path) -> None:
    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    worktree = wt.create_worktree(repo, "T1", base, tmp_path / "wts")
    wt.pin_git_metadata(worktree, repo)

    # 1. Empty diff against base fails.
    empty_findings = guards.check_mechanical_methodology(worktree, {"id": "T1"}, ["src/calc.ts"], base_branch="develop")
    assert any("empty diff" in f for f in empty_findings)

    # 2. Source file without test coverage fails.
    (worktree / "src").mkdir(parents=True, exist_ok=True)
    (worktree / "src" / "calc.ts").write_text("export function add(a: number, b: number) { return a + b; }\n", encoding="utf-8")
    wt.commit_all(worktree, "add calc without test")
    no_test_findings = guards.check_mechanical_methodology(worktree, {"id": "T1"}, ["src/calc.ts"], base_branch="develop")
    assert any("missing test coverage" in f for f in no_test_findings)

    # 3. Adding paired test makes mechanical methodology pass cleanly!
    (worktree / "src" / "calc.spec.ts").write_text("test('add', () => expect(1 + 1).toBe(2));\n", encoding="utf-8")
    wt.commit_all(worktree, "add calc test")
    ok_findings = guards.check_mechanical_methodology(
        worktree, {"id": "T1"}, ["src/calc.ts", "src/calc.spec.ts"], base_branch="develop"
    )
    assert ok_findings == []

    # 4. Unowned non-companion path changed vs base fails (commit b507257 grants companion *.spec.ts).
    unowned_findings = guards.check_mechanical_methodology(worktree, {"id": "T1"}, ["src/other.ts"], base_branch="develop")
    assert any("unowned path" in f for f in unowned_findings)

    # 5. Dirty working tree fails.
    (worktree / "src" / "calc.ts").write_text("export function add(a: number, b: number) { return a + b + 0; }\n", encoding="utf-8")
    dirty_findings = guards.check_mechanical_methodology(
        worktree, {"id": "T1"}, ["src/calc.ts", "src/calc.spec.ts"], base_branch="develop"
    )
    assert any("working tree is not clean" in f for f in dirty_findings)
    wt.discard_changes(worktree)

    # 6. AST quality violation (await in loop without sequential-ok) on committed diff fails.
    (worktree / "src" / "calc.ts").write_text(
        "export async function runAll(ids: string[], fn: any) {\n"
        "  for (const id of ids) {\n"
        "    await fn(id);\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    wt.commit_all(worktree, "add await in loop")
    ast_findings = guards.check_mechanical_methodology(
        worktree, {"id": "T1"}, ["src/calc.ts", "src/calc.spec.ts"], base_branch="develop"
    )
    assert any("await inside loop" in f for f in ast_findings)

    # 7. Conflict markers committed fail.
    (worktree / "src" / "calc.ts").write_text(
        "<<<<<<< HEAD\nexport const x = 1;\n=======\nexport const x = 2;\n>>>>>>> origin/develop\n",
        encoding="utf-8",
    )
    wt.commit_all(worktree, "commit conflict markers")
    marker_findings = guards.check_mechanical_methodology(
        worktree, {"id": "T1"}, ["src/calc.ts", "src/calc.spec.ts"], base_branch="develop"
    )
    assert any("unresolved conflict markers" in f for f in marker_findings)


def test_mechanical_methodology_prefers_origin_base_over_stale_local_branch(tmp_path: Path) -> None:
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    # Seed a 900-line file on both local develop and origin/develop.
    big = repo / "src" / "big.ts"
    big.parent.mkdir(parents=True, exist_ok=True)
    big.write_text("\n".join(f"export const v{i} = {i};" for i in range(900)) + "\n", encoding="utf-8")
    wt.commit_all(repo, "seed 900-line big.ts")
    _git(repo, "push", "-q", "origin", "develop:develop")
    stale_local_sha = wt.head(repo, "develop")

    # Advance origin/develop by +300 lines, leaving local `develop` stale.
    origin_sha = _advance_origin(
        tmp_path,
        origin,
        {"src/big.ts": "\n".join(f"export const v{i} = {i};" for i in range(1200)) + "\n"},
        branch="develop",
    )
    _git(repo, "fetch", "-q", "origin")
    assert wt.head(repo, "develop") == stale_local_sha

    # Task branch based on origin/develop adds only +1 line + a test file.
    worktree = wt.create_worktree(repo, "T-ORIGIN", origin_sha, tmp_path / "worktrees")
    (worktree / "src" / "big.ts").write_text(
        (worktree / "src" / "big.ts").read_text(encoding="utf-8") + "export const extra = 1;\n",
        encoding="utf-8",
    )
    (worktree / "src" / "big.spec.ts").write_text("test('extra', () => {});\n", encoding="utf-8")
    wt.commit_all(worktree, "add 1 line to big.ts")

    assert guards._resolve_methodology_base(worktree, {"id": "T-ORIGIN"}, base_branch="develop") == "origin/develop"
    findings = guards.check_mechanical_methodology(
        worktree, {"id": "T-ORIGIN"}, ["src/big.ts", "src/big.spec.ts"], base_branch="develop"
    )
    assert findings == []


def test_is_transient_gate_refusal_matches_memavailable_dip() -> None:
    msg = (
        "mongo: GATE refused jbi-svc--20261201-235849-D06-B4h-mongo: rejected: "
        "MemAvailable 6G < 7G needed (cap 3G + margin 4G); ledger free 33G is not reality"
    )
    assert Supervisor._is_transient_gate_refusal(msg) is True
    assert Supervisor._is_transient_gate_refusal("mongo: container crashed with code 1") is False


def test_deterministic_dry_run_and_methodology_audit_in_supervisor(tmp_path: Path) -> None:
    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [
            {"id": "STD", "title": "Std", "goal": "G", "size": "L", "deps": [], "owns": ["src/std.ts", "src/std.spec.ts"], "acceptance": "true"},
            {"id": "T2", "title": "Tier2", "goal": "G", "tier": 2, "deps": [], "owns": ["src/t2.ts", "src/t2.spec.ts"], "acceptance": "true"},
        ],
        rigor_level="high",
        name="mech-gates",
    )
    try:
        assert rigor.needs_llm_methodology_audit({"id": "STD", "size": "L"}, touches_tier2=False) is False
        assert rigor.needs_llm_methodology_audit({"id": "T2", "tier": 2}, touches_tier2=False) is True
        assert rigor.needs_llm_methodology_audit({"id": "STD", "size": "S"}, touches_tier2=True) is True
        assert rigor.needs_llm_dry_run({"id": "STD", "services": ["mongo"]}) is False
        assert rigor.needs_llm_dry_run({"id": "STD", "dry_run_required": True}) is True

        # Standard L-size non-tier-2 task: dry-run & methodology-audit run purely on host (0 LLM calls).
        wt_std = wt.create_worktree(repo, "STD", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_std, repo)
        (wt_std / "src").mkdir(parents=True, exist_ok=True)
        (wt_std / "src" / "std.ts").write_text("export const stdVal = 1;\n", encoding="utf-8")
        wt.commit_all(wt_std, "STD without test")

        # Deterministic host dry-run FAILS when test file is missing (no LLM called).
        sup._agent_stage = MagicMock(side_effect=AssertionError("LLM must not run for host dry-run"))
        dry_stage = rigor.Stage(rigor.DRY_RUN_STAGE, "review", "Dry run")
        ok_dry_bad, det_dry_bad, mod_dry_bad = sup._run_stage(store.read("/plan/tasks/STD"), dry_stage, "high", wt_std, [])
        assert ok_dry_bad is False
        assert "missing test coverage" in det_dry_bad
        assert mod_dry_bad is None
        sup._agent_stage.assert_not_called()

        # Add test file -> deterministic host dry-run PASSES with 0 LLM calls.
        (wt_std / "src" / "std.spec.ts").write_text("test('std', () => {});\n", encoding="utf-8")
        wt.commit_all(wt_std, "STD add test")
        ok_dry_good, det_dry_good, mod_dry_good = sup._run_stage(store.read("/plan/tasks/STD"), dry_stage, "high", wt_std, [])
        assert ok_dry_good is True
        assert "deterministic host" in det_dry_good
        assert mod_dry_good is None

        # Parallel gate fanout on non-tier-2 L task: LLM runs for review-cascade/security/test-audit, NOT methodology-audit!
        llm_stages_std: list[str] = []

        def fake_llm_stage(task, stage, worktree, findings, **_kw):
            llm_stages_std.append(stage.name)
            return True, "ok", "gemini-4-neon-high"

        sup._agent_stage = fake_llm_stage
        ok_fan_std, _det_fan_std, _m_std = sup._parallel_gate_fanout(store.read("/plan/tasks/STD"), "high", wt_std, [])
        assert ok_fan_std is True
        assert rigor.METHODOLOGY_AUDIT_STAGE not in llm_stages_std
        assert sorted(llm_stages_std) == sorted([rigor.REVIEW_CASCADE_STAGE, rigor.SECURITY_STAGE, rigor.TEST_AUDIT_STAGE])
        assert store.read("/plan/tasks/STD/stages/methodology-audit/provider") == "host"

        # Tier-2 task: mechanical checks pass -> full LLM methodology-audit DOES run alongside the other 3 gates!
        wt_t2 = wt.create_worktree(repo, "T2", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(wt_t2, repo)
        (wt_t2 / "src").mkdir(parents=True, exist_ok=True)
        (wt_t2 / "src" / "t2.ts").write_text("export const t2Val = 2;\n", encoding="utf-8")
        (wt_t2 / "src" / "t2.spec.ts").write_text("test('t2', () => {});\n", encoding="utf-8")
        wt.commit_all(wt_t2, "T2 impl + test")

        llm_stages_t2: list[str] = []

        def fake_llm_t2(task, stage, worktree, findings, **_kw):
            llm_stages_t2.append(stage.name)
            return True, "ok", "gemini-4-neon-high"

        sup._agent_stage = fake_llm_t2
        ok_fan_t2, _det_fan_t2, _m_t2 = sup._parallel_gate_fanout(store.read("/plan/tasks/T2"), "high", wt_t2, [])
        assert ok_fan_t2 is True
        assert sorted(llm_stages_t2) == sorted([
            rigor.REVIEW_CASCADE_STAGE,
            rigor.SECURITY_STAGE,
            rigor.TEST_AUDIT_STAGE,
            rigor.METHODOLOGY_AUDIT_STAGE,
        ])
    finally:
        store.close()
        sup.tracking.close()


# ---- 5. Pre-Flight Service & Worktree Environment Readiness ---------------------


def test_preflight_worktree_restores_git_purges_tsbuildinfo_repairs_symlinks_and_checks_ports(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / ".gitignore").write_text("node_modules/\n*.tsbuildinfo\n", encoding="utf-8")
    base2 = wt.commit_all(repo, "add gitignore")
    assert base2 is not None

    # Create valid node_modules in repo (deps source).
    (repo / "node_modules" / "real-pkg").mkdir(parents=True)
    (repo / "node_modules" / "real-pkg" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")

    worktree = wt.create_worktree(repo, "T-PRE", base2, tmp_path / "wts")
    wt.pin_git_metadata(worktree, repo)
    wt.link_ignored_deps(repo, worktree)

    # 1. Corrupt `.git` pointer in worktree.
    (worktree / ".git").write_text("gitdir: /nonexistent/broken/gitdir\n", encoding="utf-8")
    # 2. Plant stale `.tsbuildinfo`.
    stale_tsb = worktree / "pkg" / "tsconfig.tsbuildinfo"
    stale_tsb.parent.mkdir(parents=True, exist_ok=True)
    stale_tsb.write_text("{}\n", encoding="utf-8")
    # 3. Plant a broken symlink inside linked node_modules.
    os.symlink("/nonexistent/deleted-pkg", worktree / "node_modules" / "dangling-pkg")

    # 4. Start a real listening TCP socket for positive port check.
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    live_port = srv.getsockname()[1]
    try:
        with patch.dict(os.environ, {"JBI_DEPS_SOURCE": ""}):
            ok, notes = wt.preflight_worktree(worktree, repo, service_ports=[live_port], task="T-PRE", base="develop")
        assert ok is True, notes
        assert any("auto-restored broken worktree .git" in n for n in notes)
        assert any("purged 1 tsbuildinfo" in n for n in notes)
        assert any("repaired" in n and "node_modules" in n for n in notes)
        assert any("verified 1 active service" in n for n in notes)
        assert wt.head(worktree, "HEAD") == base2
        assert not stale_tsb.exists()
        assert not os.path.lexists(worktree / "node_modules" / "dangling-pkg")
        assert (worktree / "node_modules" / "real-pkg" / "index.js").is_file()
    finally:
        srv.close()

    # Closed TCP port must fail preflight cleanly BEFORE burning LLM tokens.
    dead_port = live_port
    ok_dead, errs_dead = wt.preflight_worktree(worktree, repo, service_ports=[dead_port], port_timeout_s=0.2)
    assert ok_dead is False
    assert any(str(dead_port) in e for e in errs_dead)

    # Verify Supervisor._run_stage refuses implement launch when service TCP port is unreachable.
    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T-PRE", "title": "Pre", "goal": "G", "deps": [], "owns": ["src/a.ts"], "service_ports": [dead_port], "acceptance": "true"}],
        rigor_level="vibe",
        name="preflight-sup",
    )
    try:
        sup._agent_stage = MagicMock(side_effect=AssertionError("LLM must not run when preflight fails"))
        impl_stage = rigor.Stage("implement", "implement", "Implement")
        ok_stage, detail_stage, model_stage = sup._run_stage(store.read("/plan/tasks/T-PRE"), impl_stage, "vibe", worktree, [])
        assert ok_stage is False
        assert "worktree preflight failed" in detail_stage
        assert model_stage is None
        sup._agent_stage.assert_not_called()
    finally:
        store.close()
        sup.tracking.close()


# ---- 6. Deterministic Workspace Library dist/ Rebuild After develop Sync --------


def test_sync_with_origin_base_rebuilds_changed_workspace_library_dists(tmp_path: Path) -> None:
    origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / ".gitignore").write_text("node_modules/\ntg-contracts/dist/\ntg-ui/dist/\n", encoding="utf-8")

    # Seed tg-contracts (tsconfig.build.json) + tg-ui (tsconfig.view-query.json) + tangram-backend (non-lib).
    (repo / "tg-contracts" / "src").mkdir(parents=True)
    (repo / "tg-contracts" / "tsconfig.build.json").write_text('{"compilerOptions":{"outDir":"dist"}}\n', encoding="utf-8")
    (repo / "tg-contracts" / "src" / "index.ts").write_text("export const CONTRACT_V = 1;\n", encoding="utf-8")

    (repo / "tg-ui" / "src").mkdir(parents=True)
    (repo / "tg-ui" / "tsconfig.view-query.json").write_text('{"compilerOptions":{"outDir":"dist"}}\n', encoding="utf-8")
    (repo / "tg-ui" / "package.json").write_text(
        json.dumps({"name": "tg-ui", "scripts": {"build:view-query": "tsc -p tsconfig.view-query.json"}}) + "\n",
        encoding="utf-8",
    )
    (repo / "tg-ui" / "src" / "view-query.ts").write_text("export const VQ_V = 1;\n", encoding="utf-8")

    (repo / "tangram-backend" / "src").mkdir(parents=True)
    (repo / "tangram-backend" / "src" / "app.ts").write_text("export const APP_V = 1;\n", encoding="utf-8")

    base2 = wt.commit_all(repo, "seed workspace libs")
    assert base2 is not None
    _git(repo, "push", "-q", "origin", "develop:develop")

    # Separate trusted deps source root with fake tsc recording every build.
    deps_root = tmp_path / "deps-source"
    bin_dir = deps_root / "node_modules" / ".bin"
    bin_dir.mkdir(parents=True)
    fake_tsc = bin_dir / "tsc"
    fake_tsc.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "cwd = Path.cwd()\n"
        "cfg = sys.argv[sys.argv.index('-p') + 1] if '-p' in sys.argv else ''\n"
        "lf = cwd.parent / 'node_modules/tsc-builds.log'; lf.parent.mkdir(exist_ok=True)\n"
        "lf.write_text((lf.read_text() if lf.exists() else '') + f'{cwd.name}:{cfg}\\n')\n"
        "(cwd / 'dist').mkdir(exist_ok=True)\n"
        "src_files = sorted((cwd / 'src').glob('*.ts'))\n"
        "body = '\\n'.join(p.read_text() for p in src_files)\n"
        "(cwd / 'dist' / 'bundle.d.ts').write_text('// built: ' + body)\n",
        encoding="utf-8",
    )
    fake_tsc.chmod(0o755)

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["tangram-backend/src/t1.ts"], "acceptance": "true"}],
        rigor_level="fast",
        name="post-sync-dist",
    )
    try:
        worktree = wt.create_worktree(repo, "T1", base2, sup.run_dir / "worktrees")
        wt.pin_git_metadata(worktree, repo)
        sup._task_lease("T1", worktree)
        log_file = worktree / "node_modules" / "tsc-builds.log"

        with patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(deps_root)}):
            # Initial build populates tg-contracts/dist so its signature is cached.
            assert wt.refresh_linked_workspace_dists(worktree, source_root=deps_root) == ["tg-contracts/dist"]
            log_file.write_text("", encoding="utf-8")

            # Sync 1: origin updates only tangram-backend -> NO library dist rebuild triggered!
            _advance_origin(tmp_path, origin, {"tangram-backend/src/app.ts": "export const APP_V = 2;\n"})
            ok1, f1 = sup._sync_with_origin_base("T1", worktree, "develop")
            assert ok1 is True and f1 == []
            assert log_file.read_text(encoding="utf-8").strip() == ""

            # Sync 2: origin updates tg-contracts AND tg-ui -> BOTH dist/ folders rebuilt right away!
            _advance_origin(
                tmp_path,
                origin,
                {
                    "tg-contracts/src/index.ts": "export const CONTRACT_V = 42;\n",
                    "tg-ui/src/view-query.ts": "export const VQ_V = 99;\n",
                },
            )
            ok2, f2 = sup._sync_with_origin_base("T1", worktree, "develop")
            assert ok2 is True and f2 == []

            built_entries = log_file.read_text(encoding="utf-8").strip().splitlines()
            assert "tg-contracts:tsconfig.build.json" in built_entries
            assert "tg-ui:tsconfig.view-query.json" in built_entries
            assert "CONTRACT_V = 42" in (worktree / "tg-contracts" / "dist" / "bundle.d.ts").read_text(encoding="utf-8")
            assert "VQ_V = 99" in (worktree / "tg-ui" / "dist" / "bundle.d.ts").read_text(encoding="utf-8")
            assert wt.dirty_paths(worktree) == []
    finally:
        store.close()
        sup.tracking.close()
