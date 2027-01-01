"""Regression tests for generalized JBI blocker auto-resolution."""
from __future__ import annotations

import subprocess
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi.ci_adapter import CIAdapter
from jbi.supervisor import (
    _PATH_TOKEN_RE,
    _is_safe_widenable_path,
    _resolve_gap_files,
)


def test_push_branch_prunes_stale_remote_ref_on_missing_remote_branch(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_runner(argv: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if "fetch" in argv:
            return subprocess.CompletedProcess(
                argv, 128, stdout="", stderr="fatal: couldn't find remote ref jbi/C01-F1a\n"
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    adapter = CIAdapter(runner=fake_runner)
    adapter.push_branch(tmp_path, "jbi/C01-F1a")

    assert any(
        "fetch" in cmd and "+refs/heads/jbi/C01-F1a:refs/remotes/origin/jbi/C01-F1a" in cmd
        for cmd in calls
    )
    assert any(
        "update-ref" in cmd and "-d" in cmd and "refs/remotes/origin/jbi/C01-F1a" in cmd
        for cmd in calls
    )
    assert any("push" in cmd and "--force-with-lease" in cmd for cmd in calls)


def test_push_branch_keeps_tracking_ref_when_fetch_succeeds(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_runner(argv: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    adapter = CIAdapter(runner=fake_runner)
    adapter.push_branch(tmp_path, "jbi/W05-B2a")

    assert not any("update-ref" in cmd for cmd in calls)
    assert any("push" in cmd and "--force-with-lease" in cmd for cmd in calls)


def test_expected_indexes_and_tsx_tests_are_safe_widenable() -> None:
    assert _is_safe_widenable_path(
        "tangram-backend/nest-backend/src/modules/products/product.expected-indexes.ts"
    )
    assert _is_safe_widenable_path("tangram-ui/components/foo.test.tsx")
    assert _is_safe_widenable_path("tangram-ui/components/foo.spec.tsx")
    assert _PATH_TOKEN_RE.search("missing product.expected-indexes.ts in census") is not None
    assert _PATH_TOKEN_RE.search("FAIL MailboxHubPage.test.tsx") is not None


def test_resolve_gap_files_resolves_after_file_appears_in_worktree(tmp_path: Path) -> None:
    rel = "tangram-backend/nest-backend/src/modules/products/product.expected-indexes.ts"
    files_before, refused_before = _resolve_gap_files(tmp_path, [rel], [])
    assert files_before == []
    assert refused_before == [rel]

    target = tmp_path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("export const PRODUCT_EXPECTED_INDEXES = [];\n", encoding="utf-8")

    files_after, refused_after = _resolve_gap_files(tmp_path, [rel], [])
    assert files_after == [rel]
    assert refused_after == []
