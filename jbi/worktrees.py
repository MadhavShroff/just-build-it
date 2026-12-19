"""Thin git helpers. Every call uses an argument list, never a shell.

The target repository keeps its base branch checked out (`main` for a new repository). Each task works in its own worktree on
branch `jbi/<task>`.
Host Git calls disable agent-controlled hooks, monitors, and external diff.
The configured CI service performs every merge. Host functions synchronize only its verified squash.
"""

from __future__ import annotations

import fcntl
import fnmatch
import hashlib
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

MAIN = "main"
IDENTITY = ("-c", "user.name=just-build-it", "-c", "user.email=jbi@localhost")
HOST_CONFIG = ("--no-optional-locks", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
               "-c", "diff.external=", "-c", "protocol.file.allow=never")


def _host_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM") if k in os.environ}
    return {**env, "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"}


_RUNTIME_GIT: dict[Path, tuple[Path, Path]] = {}


def pin_git_metadata(worktree: Path, repository: Path | None = None) -> tuple[Path, Path]:
    """Bind the registered identity of a task worktree before trust-dependent Git calls."""
    key = Path(worktree).resolve()
    if key not in _RUNTIME_GIT:
        _RUNTIME_GIT[key] = trusted_git_metadata(worktree, repository)
    return _RUNTIME_GIT[key]


def unpin_git_metadata(worktree: Path) -> None:
    _RUNTIME_GIT.pop(Path(worktree).resolve(), None)


def _branch_rename_lock_path(repo_or_git_dir: Path | None = None) -> Path:
    """Resolve the lockfile path used to serialize `git branch -m` reflog renames."""
    if repo_or_git_dir is not None:
        candidate = Path(repo_or_git_dir)
        dot_git = candidate / ".git"
        if dot_git.is_dir():
            return dot_git / ".jbi-branch-rename.lock"
        if candidate.is_dir() and (candidate.name == ".git" or (candidate / "HEAD").is_file()):
            return candidate / ".jbi-branch-rename.lock"
        if dot_git.is_file():
            try:
                common = git(candidate, "rev-parse", "--git-common-dir", check=False).strip()
                if common:
                    common_path = Path(common)
                    if not common_path.is_absolute():
                        common_path = (candidate / common_path).resolve()
                    if common_path.is_dir():
                        return common_path / ".jbi-branch-rename.lock"
            except Exception:
                pass
    return Path.home() / ".just-build-it" / "git-branch-rename.lock"


@contextmanager
def branch_rename_lock(repo_or_git_dir: Path | None = None) -> Iterator[Path]:
    """Serialize `git branch -m` across threads and processes via an flock lockfile."""
    lock_path = _branch_rename_lock_path(repo_or_git_dir)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield lock_path
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class GitError(RuntimeError):
    """A git command failed. The message holds git's own error text."""


def trusted_git_metadata(workdir: Path, repository: Path | None = None) -> tuple[Path, Path]:
    """Pin trusted paths without Git. Repositories supply their trusted task registrations."""
    from claude_mux_lite.sandbox import discover_git
    path = Path(workdir).resolve()
    if repository is not None:
        root, common = discover_git(Path(repository).resolve())
        entry = path / ".git"
        if entry.is_dir():
            if root.resolve() != entry.resolve():
                raise GitError(f"the plain worktree {workdir} differs from repository {repository}")
            return root, common
        if not entry.is_file() or entry.is_symlink():
            raise GitError(f"cannot pin linked worktree {workdir}: its .git file is irregular")
        linked = (common / "worktrees").resolve()
        owner = linked / path.name
        record = owner / "gitdir"
        try:
            if owner.is_symlink() or not record.is_file() or record.is_symlink():
                raise GitError(f"no trusted registration for task worktree {workdir}")
            if owner.resolve().parent != linked or os.path.realpath(record.read_text().strip()) != str(entry):
                raise GitError(f"worktree registration mismatch for {workdir}")
        except OSError as exc:
            raise GitError(f"cannot inspect task worktree registrations: {exc}") from exc
        git_dir = owner.resolve()
        pointer = git_dir / "commondir"
        try:
            if pointer.read_text(encoding="utf-8").strip() != "../..":
                raise GitError(f"worktree {workdir} leaves repository metadata {repository}")
        except OSError as exc:
            raise GitError(f"cannot read the registered worktree commondir: {exc}") from exc
        current_common = common
        if not (git_dir / "HEAD").is_file():
            raise GitError(f"the registered worktree {workdir} has no HEAD")
        if current_common != common:
            raise GitError(f"worktree {workdir} resolves outside repository {repository}")
        return git_dir, current_common
    raise GitError("trusted Git storage requires the repository path")


def trusted_git(git_dir: Path, common_dir: Path, workdir: Path, *args: str,
                check: bool = True, result: bool = False) -> str | subprocess.CompletedProcess:
    """Run fixed host Git operations on pinned metadata and an empty attribute source."""
    from claude_mux_lite.harness import host_git_env
    if not common_dir.is_dir() or (common_dir / "objects" == git_dir / "objects" and common_dir != git_dir):
        raise GitError("pinned Git metadata does not name its shared repository")
    argv = ["git", *IDENTITY, "--no-replace-objects", "-c", "core.hooksPath=/dev/null",
            "-c", "core.fsmonitor=false", "-c", "diff.external=", "-c", "protocol.file.allow=never",
            "-c", "core.attributesFile=/dev/null", "-c", "core.untrackedCache=false",
            "--attr-source=4b825dc642cb6eb9a060e54bf8d69288fbee4904",
            "-c", "commit.gpgSign=false", "-c", "extensions.worktreeConfig=false",
            "-c", "core.bare=false", *args]
    env = host_git_env()
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_ATTR_NOSYSTEM"] = "1"
    env["GIT_COMMON_DIR"] = str(Path(common_dir).resolve())
    env["GIT_DIR"] = str(Path(git_dir).resolve())
    env["GIT_WORK_TREE"] = str(Path(workdir).resolve())
    proc = subprocess.run(argv, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env)
    if result:
        return proc
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {(proc.stderr or proc.stdout).strip()}")
    if "-z" in args:
        return proc.stdout
    return proc.stdout.strip()


def git(repo: Path | str, *args: str, check: bool = True) -> str:
    pinned = _RUNTIME_GIT.get(Path(repo).resolve())
    if pinned is not None:
        return trusted_git(*pinned, Path(repo).resolve(), *args, check=check)
    result = subprocess.run(["git", *IDENTITY, *HOST_CONFIG, "-C", str(repo), *args],
                            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=_host_env())
    if check and result.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {(result.stderr or result.stdout).strip()}")
    if "-z" in args:
        return result.stdout
    return result.stdout.strip()


def init_repo(path: Path) -> str:
    """Create `path` as a repository on `main` if it is not one yet. Returns its current branch.

    An existing repository keeps its own branch. A detached HEAD raises GitError."""
    path.mkdir(parents=True, exist_ok=True)
    if not (path / ".git").exists():
        git(path, "init", "-q", "-b", MAIN)
    return current_branch(path)


def current_branch(repo: Path) -> str:
    """The branch that HEAD names. Raises GitError on a detached HEAD."""
    out = git(repo, "symbolic-ref", "-q", "--short", "HEAD", check=False)
    if not out:
        raise GitError(f"{repo} has a detached HEAD. Check out a branch, then retry bootstrap.")
    return out


def head(repo: Path, ref: str = MAIN) -> str | None:
    """The commit that `ref` names, or None when the ref does not exist yet."""
    out = git(repo, "rev-parse", "--verify", "-q", f"{ref}^{{commit}}", check=False)
    return out or None


def fetch_branch(repo: Path, name: str, *, update_local: bool = False) -> str | None:
    """Refresh one branch from `origin`. Best effort: return its head, or None.

    The CI service merges on GitHub and fetches in its own lanes, so a squash commit
    it reports never exists in this repository until this host fetches the base.
    `update_local` also fast-forwards the local branch to `origin/<name>` when that
    branch is the one checked out here. A rewritten origin, a dirty target root, or
    a detached checkout never moves this host: the merge must fast-forward or it
    does not happen. A failed fetch returns None, never raises, so an offline host
    keeps its current base. The fetch alone re-enables the file protocol: this host
    fetches a remote its own owner configured, which is exactly the case
    `HOST_CONFIG` otherwise refuses.
    """
    argv = ["git", *IDENTITY, *HOST_CONFIG, "-c", "protocol.file.allow=always",
            "-C", str(repo), "fetch", "--quiet", "origin", name]
    result = subprocess.run(argv, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                            env=_host_env())
    if result.returncode != 0:
        return None
    if update_local and current_branch_or_none(repo) == name:
        origin_ref = f"refs/remotes/origin/{name}"
        merge = subprocess.run(["git", *IDENTITY, *HOST_CONFIG, "-C", str(repo),
                                "merge", "--quiet", "--ff-only", origin_ref],
                               capture_output=True, text=True, stdin=subprocess.DEVNULL,
                               env=_host_env())
        if merge.returncode != 0:
            return head(repo, name)          # fetched, but the local branch stays put
    return head(repo, name)


def missing_branch(repo: Path, name: str) -> bool:
    """True when `name` names no branch under `refs/heads`.

    A tag, a short SHA, or HEAD is not a branch: `fast_forward_main` advances
    `refs/heads/<name>`, so only a real branch counts."""
    if git(repo, "rev-parse", "--verify", "-q", f"refs/heads/{name}", check=False):
        return False
    return name != git(repo, "symbolic-ref", "-q", "--short", "HEAD", check=False)


def ensure_branch(repo: Path, name: str, base: str) -> bool:
    """Create branch `name` at `base` when `name` names no branch. True when created."""
    if not missing_branch(repo, name):
        return False
    if head(repo, base) is None:
        raise GitError(f"cannot create branch {name}: base branch {base} has no commit")
    git(repo, "branch", name, base)
    return True


def is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    """Check ancestry without changing the repository."""
    result = subprocess.run(["git", *IDENTITY, *HOST_CONFIG, "-C", str(repo), "merge-base",
                             "--is-ancestor", ancestor, descendant], capture_output=True,
                            stdin=subprocess.DEVNULL, env=_host_env())
    if result.returncode == 1:
        return False
    if result.returncode != 0:
        raise GitError(result.stderr.decode(errors="replace").strip())
    return True


def tree_of(repo: Path, sha: str) -> str:
    return git(repo, "rev-parse", f"{sha}^{{tree}}")


def commit_all(path: Path, message: str) -> str | None:
    """Stage everything and commit. Returns the new sha, or None when nothing changed."""
    git(path, "add", "-A")
    if not git(path, "status", "--porcelain"):
        return None
    git(path, "commit", "-q", "--no-verify", "-m", message)
    return git(path, "rev-parse", "HEAD")


def _path_text(value: str) -> str:
    """Remove only the explicit repository-relative prefix and one offered quote."""
    text = value.strip()
    if len(text) > 1 and text[0] == text[-1] == '"':
        text = text[1:-1]
    return text[2:] if text.startswith("./") else text


def dirty_paths(worktree: Path) -> list[str]:
    """Return every modified, added, deleted, renamed, or untracked path in `worktree`."""
    out = git(worktree, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    if not out:
        return []
    from claude_mux_lite.harness import parse_status
    paths: list[str] = []
    if not out.endswith("\0"):
        for raw in out.splitlines():
            parts = raw.split(None, 1)
            if len(parts) == 2:
                for item in (parts[1].split(" -> ") if " -> " in parts[1] else [parts[1]]):
                    cleaned = _path_text(item)
                    if cleaned and cleaned not in paths:
                        paths.append(cleaned)
        return paths
    for xy, path, origin in parse_status(out.encode("utf-8", "surrogateescape")):
        for item in (path, origin):
            if item and item not in paths:
                paths.append(item)
    return paths


def path_owned(path: str, owns: Iterable[str]) -> bool:
    """Return True when `path` matches at least one owned path, directory prefix, or glob."""
    normalized = _path_text(path)
    for raw in owns:
        pattern = _path_text(raw).rstrip("/")
        if not pattern:
            continue
        if normalized == pattern or normalized.startswith(pattern + "/"):
            return True
        if pattern.endswith("/**"):
            prefix = pattern[:-3].rstrip("/")
            if not prefix or normalized == prefix or normalized.startswith(prefix + "/"):
                return True
        if any(ch in pattern for ch in "*?[") and fnmatch.fnmatchcase(normalized, pattern):
            return True
    return False


def create_worktree(repo: Path, task: str, base: str, root: Path) -> Path:
    """A worktree for `task` on branch jbi/<task>. An existing worktree is reused."""
    path = root / task
    if (path / ".git").exists():
        pin_git_metadata(path, repo)
        return path
    root.mkdir(parents=True, exist_ok=True)
    branch = f"jbi/{task}"
    if head(repo, branch):
        if (path / ".git").exists():
            git(path, "checkout", "-q", branch)
        else:
            git(repo, "worktree", "add", "-q", str(path), branch)
    elif (path / ".git").exists():
        git(path, "checkout", "-q", "-b", branch, base)
    else:
        git(repo, "worktree", "add", "-q", "-b", branch, str(path), base)
    pin_git_metadata(path, Path(repo))
    return path


def _clean_untracked_test_outputs(path: Path) -> list[str]:
    """Remove untracked `.out/` test-artifact files/dirs before branch/parked checkout.

    Never touches tracked files or non-`.out` untracked files.
    """
    cleaned: list[str] = []
    if not (path / ".git").exists():
        return cleaned
    status = git(path, "status", "--porcelain", "--untracked-files=all", check=False)
    roots_to_remove: set[Path] = set()
    for line in status.splitlines():
        if not line.startswith("?? "):
            continue
        rel = line[3:].strip().strip('"')
        parts = Path(rel).parts
        if ".out" not in parts:
            continue
        idx = parts.index(".out")
        out_dir = (path / Path(*parts[: idx + 1])).resolve()
        try:
            out_dir.relative_to(path.resolve())
        except ValueError:
            continue
        roots_to_remove.add(out_dir)
    for target in sorted(roots_to_remove):
        try:
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.is_dir():
                shutil.rmtree(target)
            cleaned.append(str(target.relative_to(path.resolve())))
        except OSError:
            continue
    return cleaned


def restore_worktree(repo: Path, task: str, base: str, root: Path, expected_head: str | None = None) -> Path:
    """Attach a released task to its exact parked branch. Never overwrite existing work."""
    path = root / task
    if not (path / ".git").exists():
        unpin_git_metadata(path)
    else:
        pin_git_metadata(path, Path(repo))
    branch = f"jbi/{task}"
    if not (path / ".git").exists():
        existing = git(repo, "for-each-ref", "--format=%(refname)", "refs/heads/jbi-parked/").splitlines()
        refs = [ref for ref in existing if ref.removeprefix("refs/heads/jbi-parked/").startswith(f"{task}-")]
        if not refs:
            return create_worktree(repo, task, base, root)
    if current_branch_or_none(path) == branch:
        return path
    if expected_head is not None and head(repo, branch) == expected_head:
        if (path / ".git").exists() and dirty_paths(path):
            _clean_untracked_test_outputs(path)
        if (path / ".git").exists() and dirty_paths(path):
            raise GitError(f"task {task} has dirty or untracked work; branch-checkout refused")
        if not (path / ".git").exists():
            git(repo, "worktree", "prune", check=False)
            if path.exists():
                raise GitError(f"task {task} has files but no worktree metadata")
            git(repo, "worktree", "add", "-q", str(path), branch)
        else:
            git(path, "checkout", branch)
        pin_git_metadata(path, Path(repo))
        return path
    if (expected_head is None and (path / ".git").exists() and current_branch_or_none(path) is None
            and head(path, "HEAD") == base and not dirty_paths(path)):
        return create_worktree(repo, task, base, root)
    refs = git(repo, "for-each-ref", "--format=%(refname)", "refs/heads/jbi-parked/").splitlines()
    refs = [ref for ref in refs if ref.removeprefix("refs/heads/jbi-parked/").startswith(f"{task}-")]
    matches = [ref for ref in refs if expected_head is None or head(repo, ref) == expected_head]
    if len(matches) != 1:
        raise GitError(f"task {task} has {len(matches)} parked refs matching its recorded head")
    if (path / ".git").exists() and dirty_paths(path):
        _clean_untracked_test_outputs(path)
    if (path / ".git").exists() and dirty_paths(path):
        raise GitError(f"task {task} has dirty or untracked work; parked-checkout refused")
    if not (path / ".git").exists():
        git(repo, "worktree", "prune", check=False)
    existing = head(repo, branch)
    if existing and existing != head(repo, matches[0]):
        raise GitError(f"task {task} already has a different branch {branch}")
    if not (path / ".git").exists():
        if path.exists():
            raise GitError(f"task {task} has files but no worktree metadata")
        git(repo, "worktree", "add", "-q", "--detach", str(path), matches[0])
    if matches[0] != branch:
        with branch_rename_lock(Path(repo)):
            git(repo, "branch", "-m", matches[0].removeprefix("refs/heads/"), branch)
    git(path, "checkout", branch)
    pin_git_metadata(path, Path(repo))
    return path


def current_branch_or_none(repo: Path) -> str | None:
    return git(repo, "symbolic-ref", "-q", "--short", "HEAD", check=False) or None


def discard_changes(path: Path) -> None:
    """Drop uncommitted edits, for example from a verifier that must not edit code."""
    git(path, "reset", "-q", "--hard", "HEAD")
    git(path, "clean", "-q", "-fd")


def conflicted_files(worktree: Path) -> list[str]:
    """Return unmerged conflicted repository-relative paths in `worktree`."""
    if not (Path(worktree) / ".git").exists():
        return []
    raw = git(worktree, "diff", "--name-only", "--diff-filter=U", check=False)
    seen: list[str] = []
    for line in raw.splitlines():
        cleaned = _path_text(line)
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return seen


def merge_in_progress(worktree: Path) -> bool:
    """True when `worktree` currently holds an unfinished merge (`MERGE_HEAD` exists)."""
    if not (Path(worktree) / ".git").exists():
        return False
    return bool(git(worktree, "rev-parse", "--verify", "-q", "MERGE_HEAD", check=False))


def abort_merge(worktree: Path) -> None:
    """Abort an in-progress merge cleanly when `MERGE_HEAD` exists."""
    if merge_in_progress(worktree):
        git(worktree, "merge", "--abort", check=False)


def has_conflict_markers(worktree: Path, files: Iterable[str] | None = None) -> list[str]:
    """Return repository-relative files in `worktree` that still contain git conflict markers."""
    root = Path(worktree)
    if not (root / ".git").exists():
        return []
    candidates: list[str] = []
    if files is not None:
        for raw in files:
            cleaned = _path_text(raw)
            if cleaned and cleaned not in candidates:
                candidates.append(cleaned)
    else:
        try:
            proc = subprocess.run(
                ["git", *HOST_CONFIG, "-C", str(root), "grep", "-l", "-I", "-E", "^<<<<<<< "],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60, env=_host_env(),
            )
            for line in (proc.stdout or "").splitlines():
                cleaned = _path_text(line)
                if cleaned and cleaned not in candidates:
                    candidates.append(cleaned)
        except (OSError, subprocess.TimeoutExpired):
            return []
    found: list[str] = []
    for rel in candidates:
        target = root / rel
        if not target.is_file() or target.is_symlink():
            continue
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if (
            re.search(r"^<<<<<<< ", text, re.M)
            and re.search(r"^=======$", text, re.M)
            and re.search(r"^>>>>>>> ", text, re.M)
        ):
            found.append(rel)
    return found


def start_merge_no_commit(worktree: Path, base_ref: str) -> tuple[bool, list[str]]:
    """Run `git merge --no-commit --no-ff <base_ref>` on `worktree`.

    Returns `(True, [])` on a clean merge (leaving `MERGE_HEAD` staged for commit, or
    unchanged if already up to date), or `(False, conflicted_files)` when conflict markers
    are materialized in the working tree.
    """
    wt_root = Path(worktree).resolve()
    pinned = _RUNTIME_GIT.get(wt_root)
    if pinned is not None:
        proc = trusted_git(
            *pinned, wt_root,
            "merge", "--no-commit", "--no-ff", base_ref,
            check=False, result=True,
        )
    else:
        proc = subprocess.run(
            ["git", *IDENTITY, *HOST_CONFIG, "-c", "commit.gpgSign=false",
             "-C", str(wt_root), "merge", "--no-commit", "--no-ff", base_ref],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=_host_env(),
        )
    if proc.returncode == 0:
        return True, []
    return False, conflicted_files(wt_root)


def finalize_merge_commit(worktree: Path, message: str, *, paths: Iterable[str] | None = None) -> str:
    """Verify zero conflict markers, stage resolved files, and finalize the host merge commit."""
    wt_root = Path(worktree).resolve()
    path_list = [_path_text(p) for p in paths if _path_text(p)] if paths is not None else None
    remaining_markers = has_conflict_markers(wt_root, path_list)
    if remaining_markers:
        raise GitError(f"unresolved conflict markers remain in: {', '.join(remaining_markers)}")
    pinned = _RUNTIME_GIT.get(wt_root)
    add_args = ("add", "--", *path_list) if path_list else ("add", "-A")
    if pinned is not None:
        add_proc = trusted_git(*pinned, wt_root, *add_args, check=False, result=True)
    else:
        add_proc = subprocess.run(
            ["git", *IDENTITY, *HOST_CONFIG, "-C", str(wt_root), *add_args],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=_host_env(),
        )
    if add_proc.returncode != 0:
        raise GitError(f"git add failed during merge finalize: {(add_proc.stderr or add_proc.stdout).strip()}")
    unmerged = conflicted_files(wt_root)
    if unmerged:
        raise GitError(f"unmerged paths remain before merge commit: {', '.join(unmerged)}")
    if pinned is not None:
        commit_proc = trusted_git(
            *pinned, wt_root,
            "commit", "--no-verify", "--no-edit", "-m", message,
            check=False, result=True,
        )
    else:
        commit_proc = subprocess.run(
            ["git", *IDENTITY, *HOST_CONFIG, "-c", "commit.gpgSign=false",
             "-C", str(wt_root), "commit", "--no-verify", "--no-edit", "-m", message],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=_host_env(),
        )
    if commit_proc.returncode != 0:
        raise GitError(f"git commit failed during merge finalize: {(commit_proc.stderr or commit_proc.stdout).strip()}")
    new_head = head(wt_root, "HEAD")
    if not new_head:
        raise GitError("merge commit finalized without a readable HEAD")
    return new_head


def squash_merge_tree(repo: Path, base: str, branch: str, tmp: Path) -> str:
    """Squash-merge `branch` onto `base` in a fresh detached worktree at `tmp`.

    Returns the tree of the combined result. Raises GitError on a conflict."""
    remove_worktree(repo, tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "-q", "--detach", str(tmp), base)
    merged = subprocess.run(["git", *IDENTITY, "-C", str(tmp), "merge", "-q", "--squash", branch],
                            capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if merged.returncode != 0:
        raise GitError(f"squash merge of {branch} onto {base[:10]} conflicts: "
                       f"{(merged.stdout + merged.stderr).strip()}")
    git(tmp, "add", "-A")
    return git(tmp, "write-tree")


def commit_tree(repo: Path, tree: str, parent: str, message: str) -> str:
    """Create a commit object for `tree` on `parent` without touching any checkout."""
    return git(repo, "commit-tree", tree, "-p", parent, "-m", message)


def fast_forward_main(repo: Path, sha: str, expected: str, branch: str = MAIN) -> bool:
    """Move `branch` from `expected` to `sha`. Refuses when it is no longer `expected`."""
    if head(repo, branch) != expected:
        return False
    checked_out = git(repo, "symbolic-ref", "-q", "HEAD", check=False) == f"refs/heads/{branch}"
    if checked_out:
        git(repo, "merge", "-q", "--ff-only", sha)
    else:
        git(repo, "update-ref", f"refs/heads/{branch}", sha, expected)
    return head(repo, branch) == sha


def remove_worktree(repo: Path, path: Path) -> None:
    unpin_git_metadata(path)
    if path.exists():
        git(repo, "worktree", "remove", "--force", str(path), check=False)
    git(repo, "worktree", "prune", check=False)


def purge_tsbuildinfo(worktree: Path) -> list[str]:
    """Delete stale `*.tsbuildinfo` files under `worktree` so `tsc` never gives a false green."""
    removed: list[str] = []
    if not worktree.is_dir():
        return removed
    for root, dirs, files in os.walk(worktree):
        dirs[:] = [d for d in dirs if d not in (".git", "node_modules")]
        for name in files:
            if name.endswith(".tsbuildinfo"):
                target = Path(root) / name
                try:
                    target.unlink()
                    removed.append(str(target.relative_to(worktree)))
                except OSError:
                    pass
    return sorted(removed)


def link_ignored_deps(repo: Path, worktree: Path) -> list[str]:
    """Create gitignored `node_modules/` directories in `worktree` populated with symlinks to `repo`.

    Git pattern `node_modules/` (trailing slash) ignores real directories, not
    top-level symlinks. Creating a real directory whose immediate children are
    symlinks into `repo/<rel>/node_modules/*` keeps `dirty_paths` and `commit_all`
    completely clean while exposing all packages and `.bin` executables read-only
    inside the bwrap root mount.
    """
    linked: list[str] = []
    marker_dirs: list[str] = []
    repo_root = deps_source_root(repo)
    wt_root = Path(worktree).resolve()
    if repo_root == wt_root or not repo_root.is_dir() or not wt_root.is_dir():
        return linked
    try:
        return _link_ignored_deps(repo_root, wt_root, linked, marker_dirs)
    finally:
        # fix1 F1a: the host records each marker dir it made, outside the worktree. A fence
        # binds only what this record names; a marker that the agent writes grants nothing.
        from claude_mux_lite.sandbox import write_deps_record
        try:
            write_deps_record(wt_root, repo_root, marker_dirs)
        except OSError:
            pass


def deps_source_root(repo: Path | None) -> Path:
    """The dependency source root: JBI_DEPS_SOURCE, else the target repository."""
    deps_override = os.environ.get("JBI_DEPS_SOURCE", "").strip()
    return Path(deps_override).resolve() if deps_override else Path(repo or ".").resolve()


def _prelinked_under_root(dst: Path, repo_root: Path, wt_root: Path | None = None) -> bool:
    """True when `dst` is a host-linked dependency dir whose links all stay inside.

    Each top-level symlink, and each child link of an `@scope` dir, must resolve under the
    deps source root or under the worktree itself (the linker points workspace packages at
    the worktree's own copy; those need no bind). At least one must resolve under the root."""
    if dst.is_symlink() or not dst.is_dir() or not (dst / ".jbi-linked-deps").is_file():
        return False
    root = os.path.realpath(repo_root)
    wt = os.path.realpath(wt_root) if wt_root is not None else None
    under_root = 0

    def check(path: str) -> bool:
        nonlocal under_root
        real = os.path.realpath(path)
        if real.startswith(root + os.sep):
            under_root += 1
            return True
        return wt is not None and (real == wt or real.startswith(wt + os.sep))

    try:
        entries = list(os.scandir(dst))
    except OSError:
        return False
    for entry in entries:
        if entry.is_symlink():
            if not check(entry.path):
                return False
        elif entry.name.startswith("@") and entry.is_dir(follow_symlinks=False):
            try:
                children = list(os.scandir(entry.path))
            except OSError:
                return False
            for child in children:
                if child.is_symlink() and not check(child.path):
                    return False
    return under_root > 0


def _is_stale_symlink_dir(dst: Path) -> bool:
    """True when `dst` is a symlink or a directory containing only symlinks / @scope symlink dirs.

    Never returns True for a real package install containing regular files or directories,
    so auto-repair can safely recreate broken/unmarked dependency link dirs without
    touching real `node_modules` installs.
    """
    if dst.is_symlink():
        return True
    if not dst.is_dir():
        return False
    try:
        entries = list(os.scandir(dst))
    except OSError:
        return False
    saw_link = False
    for entry in entries:
        if entry.name == ".jbi-linked-deps":
            continue
        if entry.is_symlink():
            saw_link = True
            continue
        if entry.name.startswith("@") and entry.is_dir(follow_symlinks=False):
            try:
                children = list(os.scandir(entry.path))
            except OSError:
                return False
            if not children:
                continue
            for child in children:
                if not child.is_symlink():
                    return False
                saw_link = True
            continue
        return False
    return saw_link or not entries


def _link_ignored_deps(repo_root: Path, wt_root: Path, linked: list[str], marker_dirs: list[str]) -> list[str]:
    skip_dirs = {".git", "worktrees", ".next", "dist", "build", "coverage", ".turbo", "__pycache__"}
    candidates: list[Path] = []
    for base, dirs, _files in os.walk(repo_root, followlinks=False):
        rel_base = Path(base).relative_to(repo_root)
        depth = len(rel_base.parts)
        if "node_modules" in dirs:
            candidates.append(rel_base / "node_modules" if depth > 0 else Path("node_modules"))
            dirs.remove("node_modules")
        if depth >= 3:
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
    for rel in sorted(candidates):
        src = repo_root / rel
        dst = wt_root / rel
        if not src.is_dir() or not dst.parent.is_dir():
            continue
        if os.path.lexists(dst):
            # A worktree linked before the host record existed (fix2): record the dir only
            # when it is a real dir with the host marker AND every top-level symlink resolves
            # under the deps source root. bind_target_allowed still checks each bind.
            if _prelinked_under_root(dst, repo_root, wt_root):
                marker_dirs.append(rel.as_posix())
                continue
            # Self-heal broken/unmarked symlink-only dependency directories (for example
            # dangling links pointing to an unmounted worktree or missing `.jbi-linked-deps`)
            # when git ignores the path, without ever touching real installed packages.
            chk_stale = subprocess.run(
                ["git", *HOST_CONFIG, "-C", str(wt_root), "check-ignore", "-q", rel.as_posix() + "/"],
                capture_output=True, stdin=subprocess.DEVNULL, env=_host_env(),
            )
            if chk_stale.returncode == 0 and _is_stale_symlink_dir(dst):
                try:
                    if dst.is_symlink():
                        dst.unlink()
                    else:
                        shutil.rmtree(dst)
                except OSError:
                    continue
            else:
                continue
        chk = subprocess.run(["git", *HOST_CONFIG, "-C", str(wt_root), "check-ignore", "-q", rel.as_posix() + "/"],
                             capture_output=True, stdin=subprocess.DEVNULL, env=_host_env())
        if chk.returncode != 0:
            continue
        try:
            dst.mkdir(exist_ok=True)
            (dst / ".jbi-linked-deps").write_text("", encoding="utf-8")
            marker_dirs.append(rel.as_posix())
            with os.scandir(src) as src_entries:
                entries = list(src_entries)
            for entry in entries:
                if entry.name in (".vite", ".vite-temp", ".cache", ".jbi-linked-deps"):
                    continue
                link_path = dst / entry.name
                if os.path.lexists(link_path):
                    continue
                target_path = Path(entry.path)
                if entry.name == "zod" and entry.is_dir(follow_symlinks=False):
                    try:
                        shutil.copytree(entry.path, link_path, copy_function=os.link, symlinks=True)
                        continue
                    except OSError:
                        shutil.rmtree(link_path, ignore_errors=True)
                if entry.is_symlink():
                    try:
                        real_target = Path(os.path.realpath(entry.path))
                        rel_target = real_target.relative_to(repo_root)
                        wt_pkg = wt_root / rel_target
                        if wt_pkg.is_dir():
                            target_path = wt_pkg
                            src_dist = real_target / "dist"
                            dst_dist = wt_pkg / "dist"
                            if src_dist.is_dir() and not os.path.lexists(dst_dist):
                                dchk = subprocess.run(
                                    ["git", *HOST_CONFIG, "-C", str(wt_root), "check-ignore", "-q",
                                     (rel_target / "dist").as_posix() + "/"],
                                    capture_output=True, stdin=subprocess.DEVNULL, env=_host_env())
                                if dchk.returncode == 0:
                                    try:
                                        shutil.copytree(src_dist, dst_dist, copy_function=os.link, symlinks=True)
                                        (dst_dist / ".jbi-linked-deps").write_text("", encoding="utf-8")
                                    except OSError:
                                        shutil.rmtree(dst_dist, ignore_errors=True)
                                        dst_dist.mkdir(exist_ok=True)
                                        (dst_dist / ".jbi-linked-deps").write_text("", encoding="utf-8")
                                        marker_dirs.append((rel_target / "dist").as_posix())
                                        for dentry in os.scandir(src_dist):
                                            os.symlink(dentry.path, dst_dist / dentry.name)
                    except (OSError, ValueError):
                        pass
                os.symlink(target_path, link_path)
            linked.append(rel.as_posix())
        except OSError:
            pass
    return linked


def _package_src_signature(pkg_dir: Path) -> str:
    """Content digest of `tsconfig.build.json` and every file under `pkg_dir/src`."""
    digest = hashlib.sha256()
    build_cfg = pkg_dir / "tsconfig.build.json"
    if build_cfg.is_file():
        digest.update(b"tsconfig.build.json\0")
        digest.update(build_cfg.read_bytes())
        digest.update(b"\0")
    src_dir = pkg_dir / "src"
    if src_dir.is_dir():
        for root, dirs, files in os.walk(src_dir, followlinks=False):
            dirs.sort()
            for name in sorted(files):
                fpath = Path(root) / name
                if fpath.is_file() and not fpath.is_symlink():
                    rel = fpath.relative_to(pkg_dir).as_posix()
                    digest.update(rel.encode("utf-8") + b"\0")
                    digest.update(fpath.read_bytes())
                    digest.update(b"\0")
    return digest.hexdigest()


def _find_tsc_executable(worktree: Path, pkg_dir: Path, source_root: Path | None = None) -> str | None:
    """Locate `tsc` ONLY under the deps source root, by realpath (fix1 F6).

    The host never executes a file that the agent can write. A `node_modules/.bin/tsc`
    in the worktree (or a link from it) is never a candidate: each candidate must
    resolve under the source root and outside the worktree. No PATH fallback."""
    if source_root is None:
        return None
    root = Path(os.path.realpath(source_root))
    wt_real = Path(os.path.realpath(worktree))
    if root == wt_real or not root.is_dir() or root in wt_real.parents or wt_real in root.parents:
        return None
    try:
        rel_pkg = Path(os.path.realpath(pkg_dir)).relative_to(wt_real)
    except ValueError:
        rel_pkg = None
    bases = ([root / rel_pkg] if rel_pkg is not None else []) + [root]
    for base in bases:
        cand = Path(os.path.realpath(base / "node_modules" / ".bin" / "tsc"))
        if not (cand == root or root in cand.parents) or wt_real in cand.parents:
            continue
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def refresh_linked_workspace_dists(worktree: Path, *, timeout: int = 120,
                                   source_root: Path | None = None) -> list[str]:
    """Rebuild gitignored `<pkg>/dist` folders in `worktree` when `<pkg>/src` outpaces linked `dist`.

    `tsc` runs only from `source_root` (the deps source root); without one nothing rebuilds."""
    rebuilt: list[str] = []
    wt_root = Path(worktree).resolve()
    if not wt_root.is_dir() or not (wt_root / ".git").exists():
        return rebuilt
    skip = {".git", "node_modules", "worktrees", ".jbi"}
    for pkg_dir in sorted(wt_root.iterdir()):
        if pkg_dir.name in skip or pkg_dir.name.startswith("."):
            continue
        if not pkg_dir.is_dir() or pkg_dir.is_symlink():
            continue
        if not (pkg_dir / "tsconfig.build.json").is_file() or not (pkg_dir / "src").is_dir():
            continue
        chk = subprocess.run(
            ["git", *HOST_CONFIG, "-C", str(wt_root), "check-ignore", "-q", f"{pkg_dir.name}/dist/"],
            capture_output=True, stdin=subprocess.DEVNULL, env=_host_env(),
        )
        if chk.returncode != 0:
            continue
        sig = _package_src_signature(pkg_dir)
        dist_dir = pkg_dir / "dist"
        sig_file = dist_dir / ".jbi-src-sig"
        if sig_file.is_file():
            try:
                if sig_file.read_text(encoding="utf-8").strip() == sig:
                    continue
            except OSError:
                pass
        tsc_bin = _find_tsc_executable(wt_root, pkg_dir, source_root)
        if not tsc_bin:
            continue
        # Remove hardlinked `dist` directory first so JBI_DEPS_SOURCE files are never mutated.
        shutil.rmtree(dist_dir, ignore_errors=True)
        proc = subprocess.run(
            [tsc_bin, "-p", "tsconfig.build.json"],
            cwd=str(pkg_dir), capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout,
        )
        if proc.returncode == 0 and dist_dir.is_dir():
            try:
                (dist_dir / ".jbi-linked-deps").write_text("", encoding="utf-8")
                sig_file.write_text(sig + "\n", encoding="utf-8")
            except OSError:
                pass
            rebuilt.append(f"{pkg_dir.name}/dist")
    return rebuilt


def prepare_worktree(worktree: Path, *, repo: Path | None = None, setup_commands: Iterable[str] = (),
                     cache_key: str | None = None, timeout: int = 300) -> list[str]:
    """Purge stale `.tsbuildinfo` caches, link gitignored `node_modules`, and run `setup_commands`."""
    notes: list[str] = []
    if repo is not None:
        linked = link_ignored_deps(repo, worktree)
        if linked:
            notes.append(f"linked {len(linked)} node_modules dir(s)")
    refreshed = refresh_linked_workspace_dists(
        worktree, source_root=deps_source_root(repo) if repo is not None else None)
    if refreshed:
        notes.append(f"rebuilt {', '.join(refreshed)}")
    purged = purge_tsbuildinfo(worktree)
    if purged:
        notes.append(f"purged {len(purged)} tsbuildinfo file(s)")
    commands = [cmd.strip() for cmd in setup_commands if isinstance(cmd, str) and cmd.strip()]
    if not commands:
        return notes
    marker = worktree / ".jbi" / ".prepared-key"
    if cache_key and marker.is_file():
        try:
            if marker.read_text(encoding="utf-8").strip() == cache_key:
                notes.append(f"setup cache hit ({cache_key[:12]})")
                return notes
        except OSError:
            pass
    for cmd in commands:
        proc = subprocess.run(cmd, shell=True, cwd=str(worktree), capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=timeout)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-400:]
            raise GitError(f"worktree setup command failed (rc={proc.returncode}): {cmd}: {detail}")
        notes.append(f"ran setup: {cmd}")
    if cache_key:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(cache_key + "\n", encoding="utf-8")
        except OSError:
            pass
    return notes


def host_admission_check(*, max_load_per_cpu: float = 0.0, min_free_mem_mb: int = 0) -> str | None:
    """Return None when host CPU load and available memory allow a new job, else a refusal reason."""
    if max_load_per_cpu > 0:
        try:
            load1 = os.getloadavg()[0]
            cpus = max(1, os.cpu_count() or 1)
            ratio = load1 / cpus
            if ratio > max_load_per_cpu:
                return f"host load {load1:.2f} across {cpus} CPUs ({ratio:.2f}/cpu > {max_load_per_cpu:.2f})"
        except OSError:
            pass
    if min_free_mem_mb > 0:
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    avail_mb = int(line.split()[1]) // 1024
                    if avail_mb < min_free_mem_mb:
                        return f"host MemAvailable {avail_mb} MiB < {min_free_mem_mb} MiB"
                    break
        except (OSError, ValueError, IndexError):
            pass
    return None
