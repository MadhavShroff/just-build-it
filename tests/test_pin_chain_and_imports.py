"""A new store registry gets its deployment hash, and equal import lists are no duplicate code."""

from __future__ import annotations

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import guards, worktrees as wt
from tests.test_deterministic_pipeline import _git, _make_repo_with_origin, _make_supervisor

REGISTRY = "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts"
HASH_FILE = "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json"
NAMES = "".join(f"  normalizeField{i},\n" for i in range(8))


def test_a_new_registry_also_gets_its_deployment_hash_and_its_owner(tmp_path):
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    hook = f"import fs from 'node:fs';\nfs.writeFileSync({HASH_FILE!r}, JSON.stringify('hash of ' + fs.readFileSync({REGISTRY!r}, 'utf8').trim()));\n"
    for rel, body in ((REGISTRY, "old\n"), (HASH_FILE, '"hash of old"'), ("scripts/lib/ops/refresh-a02-rc-pin.mjs", hook)):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(body)
    base = wt.commit_all(repo, "seed")
    _git(repo, "push", "-q", "origin", "develop:develop")
    sup, store = _make_supervisor(tmp_path, repo, [
        {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="vibe", name="pin-chain")
    try:
        tree = wt.create_worktree(repo, "T1", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(tree, repo)
        sup._task_lease("T1", tree)
        (tree / REGISTRY).write_text("new\n")
        assert sup._commit_census_pins("T1", tree)
        assert _git(tree, "show", f"HEAD:{HASH_FILE}") == '"hash of new"'
        assert {REGISTRY, HASH_FILE} <= set(store.read("/plan/tasks/T1/owns"))
        assert store.read("/plan/tasks/T1/commit") == _git(tree, "rev-parse", "HEAD")
    finally:
        store.close()
        sup.tracking.close()


def test_equal_import_lists_are_no_duplicate_code():
    body = "import {\n" + NAMES + "} from './validation';\n"
    assert guards._check_intra_diff_duplication({"src/a.ts": body, "src/b.ts": body}) == []


def test_equal_code_after_the_imports_is_still_found():
    code = "import { a } from './a';\nimport('./lazy');\n" + "".join(f"  callTheService({i});\n" for i in range(8))
    assert len(guards._check_intra_diff_duplication({"src/a.ts": code, "src/b.ts": code})) == 1
