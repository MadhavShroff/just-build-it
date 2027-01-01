"""A Go test file (`<name>_test.go`) counts as a test at each place that asks "is this a test"."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness
from jbi import atlas, dag_lint, guards, supervisor, walkthrough, worktrees as wt
from tests.test_deterministic_pipeline import _make_repo_with_origin
from tests.test_tracking_prune import _make_sup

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


def test_only_the_lower_case_go_name_is_a_test_in_the_atlas() -> None:
    assert atlas.file_kind("deploy/x/main_TEST.go") == "code"                 # `go build` compiles it
    for path in ("src/A.SPEC.ts", "pods/x/foo_TEST.py", "pods/x/TEST_foo.py"):
        assert atlas.file_kind(path) == "test", path


def test_a_go_file_gives_no_right_to_its_test() -> None:
    assert not wt.path_owned(GO_TEST, [GO])
    assert not harness.path_matches(GO_TEST, [GO])
    assert wt.path_owned(GO_TEST, [GO, GO_TEST])
    assert harness.path_matches(GO_TEST, [GO, GO_TEST])


@pytest.mark.parametrize("listed", [True, False], ids=["both_listed", "source_only"])
def test_the_real_fence_keeps_the_go_test_only_when_the_task_lists_it(tmp_path: Path, listed: bool) -> None:
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    (repo / GO).parent.mkdir(parents=True)
    (repo / GO).write_text("package main\n", encoding="utf-8")
    base = wt.commit_all(repo, "init")
    owns = [GO, GO_TEST] if listed else [GO]
    sup, store = _make_sup(tmp_path, repo, [{"id": "GOT1", "title": "t", "goal": "g", "deps": [], "owns": owns,
                                             "acceptance": "true"}], name="invented-gotest-run")
    try:
        tree = wt.create_worktree(repo, "GOT1", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(tree, repo)
        sup._task_lease("GOT1", tree)
        executor = harness.ToolExecutor(workdir=tree, task_id="GOT1", tracking=sup.tracking, owns=tuple(owns))
        try:
            if listed:
                wrote = executor._t_write_file({"path": GO_TEST, "content": "package main\n"}, 1e9)
                assert wrote.startswith("OK:"), wrote
            else:
                with pytest.raises(harness.ToolError, match="write refused"):
                    executor._t_write_file({"path": GO_TEST, "content": "package main\n"}, 1e9)
                (tree / GO_TEST).write_text("package main\n", encoding="utf-8")
            out = executor._t_bash({"command": "ls deploy/byom-egress"}, time.monotonic() + 60)
            assert "main.go" in out or not listed, out
            assert ("reverted" in out) is not listed, out
            assert (tree / GO_TEST).exists() is listed
        finally:
            executor._private_git.__exit__()
            shutil.rmtree(executor._shell_root, ignore_errors=True)
    finally:
        sup.tracking.close()
        store.close()
