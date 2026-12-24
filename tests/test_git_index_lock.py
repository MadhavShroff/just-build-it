"""Two git commands in one worktree: the second waits. One failed task does not end the stop (2026-12-25)."""

import threading
import time
from pathlib import Path
from unittest import mock

import pytest

from jbi import worktrees as wt
from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor


def _task(tid: str) -> dict:
    return {"id": tid, "title": tid, "goal": "G", "deps": [], "owns": [f"src/{tid}.ts"], "acceptance": "true"}


def test_git_waits_for_a_held_index(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / "new.txt").write_text("x\n")
    lock = repo / ".git" / "index.lock"
    lock.touch()
    timer = threading.Timer(0.5, lock.unlink)
    timer.start()
    try:
        assert wt.commit_all(repo, "after the lock")
    finally:
        timer.join()


def test_git_reports_an_index_that_stays_held(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / "new.txt").write_text("x\n")
    lock = repo / ".git" / "index.lock"
    lock.touch()
    with mock.patch.object(wt, "GIT_LOCK_WAIT_S", 0.3, create=True), pytest.raises(wt.GitError):
        wt.commit_all(repo, "never")
    assert lock.exists()        # another process can own the lock: JBI never removes it


def test_one_failed_stand_down_does_not_end_the_stop(tmp_path: Path) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(tmp_path, repo, [_task("T1"), _task("T2")], name="stop")
    done = threading.Event()
    try:
        sup._running = {"T1": mock.Mock(), "T2": mock.Mock()}
        seen: list[str] = []

        def stand_down(tid):
            seen.append(tid)
            if tid == "T1":
                raise wt.GitError("index.lock")

        sup._stand_down_task = stand_down
        sup.hooks = mock.Mock(stopped=lambda mode: done.set())
        started = time.monotonic()
        try:
            sup._stop("standdown")
        except wt.GitError:
            pass
        assert seen == ["T1", "T2"] and done.is_set() and time.monotonic() - started < 30
    finally:
        store.close()
        sup.tracking.close()
