"""A `lease_only` path does not serialize two tasks, and the host never union-merges it."""
import json
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import supervisor, tracking, waves

GLOB = "src/privacy/__tests__/**"


def _repo(tmp_path: Path, doc) -> Path:
    (tmp_path / ".jbi").mkdir()
    (tmp_path / ".jbi" / "additive-paths.json").write_text(json.dumps(doc), encoding="utf-8")
    return tmp_path


def test_lease_only_paths_are_shared_but_not_union_merged(tmp_path):
    repo = _repo(tmp_path, {"paths": ["src/features.ts"], "lease_only": ["src/codec.ts", GLOB]})
    shared = tracking.load_additive_paths(repo)
    assert shared == ("src/features.ts", "src/codec.ts", GLOB)
    assert tracking.load_union_paths(repo) == ("src/features.ts",)

    plan = {"tasks": {
        "A": {"id": "A", "owns": ["src/codec.ts", GLOB, "src/a.ts"]},
        "B": {"id": "B", "owns": ["src/codec.ts", "src/privacy/__tests__/v2.spec.ts", "src/b.ts"]},
        "C": {"id": "C", "owns": ["src/a.ts"]},
    }}
    assert waves.owns_conflict(plan, "B", ["A"], additive=shared) is None
    assert waves.owns_conflict(plan, "C", ["A"], additive=shared) == "A"
    assert not tracking.paths_conflict(GLOB, "src/privacy/__tests__/v2.spec.ts", shared)


def test_a_plain_list_still_loads(tmp_path):
    repo = _repo(tmp_path, ["src/features.ts"])
    assert tracking.load_additive_paths(repo) == ("src/features.ts",)
    assert tracking.load_union_paths(repo) == ("src/features.ts",)


def test_both_merge_routes_use_only_the_union_list():
    lines = Path(supervisor.__file__).read_text(encoding="utf-8").splitlines()
    calls = [i for i, text in enumerate(lines) if "wt.resolve_additive_conflicts(" in text]
    assert len(calls) == 2
    for i in calls:
        assert "load_union_paths(self.repo)" in "\n".join(lines[i - 5:i])


def test_the_scheduler_and_the_lease_table_agree_on_a_companion_glob():
    """2026-12-25: I05-B1b held seven tasks that the lease table permits."""
    shared = ("src/boot/startup.service.ts",)
    glob, hub = "src/boot/startup.*.ts", "src/boot/startup.service.ts"
    plan = {"tasks": {"A": {"id": "A", "owns": [glob]}, "B": {"id": "B", "owns": [hub]},
                      "C": {"id": "C", "owns": ["src/boot/startup.extra.ts"]}}}
    assert not tracking.paths_conflict(glob, hub, shared)
    assert waves.owns_conflict(plan, "B", ["A"], additive=shared) is None
    assert waves.owns_conflict(plan, "A", ["B"], additive=shared) is None
    assert waves.owns_conflict(plan, "C", ["A"], additive=shared) == "A"


def test_a_shared_file_does_not_reserve_its_part_files() -> None:
    base, part = "src/run/foo.service.ts", "src/run/foo.service.stakes.ts"
    assert tracking.paths_conflict(base, part) and tracking.paths_conflict(part, base)
    assert not tracking.paths_conflict(base, part, (base,)) and not tracking.paths_conflict(part, base, (base,))
    assert tracking.paths_conflict(part, part, (base,))
    assert tracking.paths_conflict("src/run/other.service.ts", "src/run/other.service.stakes.ts", (base,))
