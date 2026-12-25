"""`commit_all` scans again when a file goes away while git reads the tree."""
import pytest

from jbi import worktrees as wt


def _repo(tmp_path):
    wt.init_repo(tmp_path)
    (tmp_path / "a.txt").write_text("a\n")
    wt.commit_all(tmp_path, "base")
    (tmp_path / "b.txt").write_text("b\n")
    return tmp_path


def _failing(monkeypatch, times, text):
    real, seen = wt.git, []

    def git(path, *args, **kw):
        if args[:2] == ("add", "-A"):
            seen.append(1)
            if len(seen) <= times:
                raise wt.GitError(text)
        return real(path, *args, **kw)

    monkeypatch.setattr(wt, "git", git)
    monkeypatch.setattr(wt.time, "sleep", lambda _s: None)
    return seen


def test_a_vanished_file_gets_a_new_scan(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    seen = _failing(monkeypatch, 2, "git add -A: fatal: unable to stat 'x.ts': No such file or directory")
    assert wt.commit_all(repo, "work")
    assert len(seen) == 3 and wt.git(repo, "show", "HEAD:b.txt") == "b"


@pytest.mark.parametrize("times, text, calls", [(9, "fatal: unable to stat 'x.ts'", 3), (9, "fatal: bad object", 1)])
def test_a_lasting_or_different_error_still_fails(tmp_path, monkeypatch, times, text, calls):
    repo = _repo(tmp_path)
    seen = _failing(monkeypatch, times, text)
    with pytest.raises(wt.GitError):
        wt.commit_all(repo, "work")
    assert len(seen) == calls
