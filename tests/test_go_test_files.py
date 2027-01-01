"""A Go test file (`<name>_test.go`) counts as a test at each place that asks "is this a test"."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jbi import atlas, briefs, dag_lint, guards, supervisor, tracking, walkthrough, waves, worktrees as wt
from tests.test_deterministic_pipeline import _make_repo_with_origin

GO = "deploy/byom-egress/main.go"
GO_TEST = "deploy/byom-egress/main_test.go"
NOT_TESTS = ("deploy/x/latest.go", "deploy/x/contest.go", "deploy/x/main_test.gold", "deploy/x/main_test.go.txt", GO)


def _audit(tmp_path: Path, files: dict[str, str], owns: list[str]) -> list[str]:
    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    worktree = wt.create_worktree(repo, "GOT1", base, tmp_path / "wts")
    wt.pin_git_metadata(worktree, repo)
    for rel, text in files.items():
        (worktree / rel).parent.mkdir(parents=True, exist_ok=True)
        (worktree / rel).write_text(text, encoding="utf-8")
    wt.commit_all(worktree, "go change")
    return guards.check_mechanical_methodology(worktree, {"id": "GOT1"}, owns, base_branch="develop")


def test_the_audit_passes_a_go_source_with_its_test(tmp_path: Path) -> None:
    files = {GO: "package main\n\nfunc main() {}\n", GO_TEST: "package main\n"}
    assert _audit(tmp_path, files, [GO, GO_TEST]) == []


@pytest.mark.parametrize("other", [None, "deploy/byom-egress/latest.go", "deploy/byom-egress/contest.go",
                                   "deploy/byom-egress/main_test.gold"])
def test_the_audit_refuses_a_go_source_without_a_test(tmp_path: Path, other: str | None) -> None:
    files = {GO: "package main\n\nfunc main() {}\n"}
    if other:
        files[other] = "package main\n"
    findings = _audit(tmp_path, files, list(files))
    assert len(findings) == 1 and "missing test coverage" in findings[0] and "main.go" in findings[0], findings


@pytest.mark.parametrize("is_test", [
    guards._is_test_source,
    dag_lint._is_test_path,
    lambda p: atlas.file_kind(p) == "test",
    supervisor.Supervisor._is_test_path,
    supervisor._is_safe_widenable_path,
], ids=["guards", "dag_lint", "atlas", "supervisor_delta", "supervisor_widen"])
def test_each_rule_knows_the_go_name_and_no_near_name(is_test) -> None:
    assert is_test(GO_TEST)
    for path in NOT_TESTS:
        assert not is_test(path), path


def test_the_walkthrough_shows_no_go_test_as_a_part() -> None:
    def view(own: str) -> str:
        task = {"id": "GOT1", "owns": [own], "deps": []}
        node = walkthrough._v1_node_from_tasks("GOT", [task], {"project": "p"})
        return json.dumps(node)

    # The path holds "processor", so a file that is no test becomes a queue.
    assert "Async Job Queue" not in view("deploy/processor/main_test.go")
    for name in ("main.go", "latest.go", "contest.go", "main_test.gold"):
        assert "Async Job Queue" in view(f"deploy/processor/{name}"), name


def test_a_task_owns_the_go_test_beside_its_go_file() -> None:
    assert wt.path_owned(GO_TEST, [GO])
    for path in ("deploy/byom-egress/other_test.go", "deploy/byom-egress/main_extra_test.go",
                 "deploy/byom-egress/main.extra.go", "deploy/byom-egress/main_test.gold",
                 "deploy/other/main_test.go", "deploy/byom-egress/__tests__/main_test.go", "main_test.go"):
        assert not wt.path_owned(path, [GO]), path
    assert not wt.path_owned(GO, [GO_TEST])                                   # a test gives no source
    assert not wt.path_owned("deploy/byom-egress/main_test_test.go", [GO_TEST])
    # Two tasks cannot hold the source and its test at one time.
    assert tracking.paths_conflict(GO, GO_TEST)
    assert waves._owns_overlap([GO], [GO_TEST])


def test_the_brief_names_the_go_test_only_for_a_go_file() -> None:
    def brief(own: str) -> str:
        return briefs.render(task={"id": "GOT1", "goal": "g", "owns": [own], "acceptance": "true"},
                             role="implement", stage="implement", attempt=0, receipt=Path("r.txt"))

    assert "you also own <name>_test.go" in brief(GO)
    assert "_test.go" not in brief("src/a.ts")
