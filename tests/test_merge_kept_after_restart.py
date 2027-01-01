"""A cache hit keeps the merge of a restart, and git replays no old conflict solution (2026-12-25: S03-B1c)."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import taskkey, worktrees as wt
from tests.test_autonomous_recovery import _git, _make_repo_with_origin

IMPLEMENT = SimpleNamespace(name="implement", role="implement")


@pytest.mark.parametrize("subject, kept", [
    ("chore(jbi): sync origin/develop (0123456789)", True),
    ("T1: edits of the conflict resolver", True),       # 2026-12-25: R02-B1b lost a finished merge
    ("T1: implement attempt 2", False),         # not the work that the entry names
])
def test_a_hit_keeps_only_host_commits(tmp_path: Path, subject: str, kept: bool) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / "a.txt").write_text("work\n")
    work = wt.commit_all(repo, "T1: implement attempt 1")
    cache = taskkey.WorkCache(tmp_path, "r-1")
    cache.record("k" * 40, IMPLEMENT, task="T1", worktree=repo, detail="ok", model="m")
    (repo / "b.txt").write_text("from the base\n")
    later = wt.commit_all(repo, subject)
    hit = taskkey.consult(cache, "k" * 40, IMPLEMENT, repo=repo, worktree=repo)
    want = later if kept else work
    assert hit is not None and hit.commit == want == wt.head(repo, "HEAD")
    assert cache.evict_commit("T1", want) == ["k" * 40]      # a failed gate can still remove the entry


@pytest.mark.parametrize("pinned", [False, True])
def test_a_repeated_conflict_is_reported_again(tmp_path: Path, pinned: bool) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    _git(repo, "config", "rerere.enabled", "true")
    _git(repo, "config", "rerere.autoupdate", "true")
    (repo / "a.txt").write_text("1\nbase\n3\n")
    base = wt.commit_all(repo, "seed a")
    (repo / "a.txt").write_text("1\ntheirs\n3\n")
    theirs = wt.commit_all(repo, "theirs")
    tree = wt.create_worktree(repo, "T1", base, tmp_path / "trees")
    if pinned:
        wt.pin_git_metadata(tree, repo)
    (tree / "a.txt").write_text("1\nours\n3\n")
    wt.commit_all(tree, "ours")

    def plain(*args: str) -> None:          # another session, with git's own settings
        subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@localhost", "-C", str(repo), *args],
                       capture_output=True)

    plain("checkout", "-q", "-b", "other", wt.head(tree, "HEAD"))
    plain("merge", theirs)
    (repo / "a.txt").write_text("1\nsolved\n3\n")
    plain("add", "a.txt")
    plain("commit", "-q", "-m", "solved")
    assert list((repo / ".git" / "rr-cache").glob("*/postimage*"))
    clean, files = wt.start_merge_no_commit(tree, theirs)
    assert (clean, files) == (False, ["a.txt"])
