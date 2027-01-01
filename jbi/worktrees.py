"""Thin git helpers. Every call uses an argument list, never a shell.

The target repository keeps its base branch checked out (`main` for a new repository). Each task works in its own worktree on
branch `jbi/<task>`.
Host Git calls disable agent-controlled hooks, monitors, and external diff.
The configured CI service performs every merge. Host functions synchronize only its verified squash.
"""

from __future__ import annotations

import contextlib
import difflib
import fcntl
import fnmatch
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Iterator

from claude_mux_lite.sandbox import GIT_RECORD, SandboxError, _registered_git_dirs, discover_git, is_credential
from . import open_files, tool_fence
from .store import OWED, Store

MAIN = "main"
IDENTITY = ("-c", "user.name=just-build-it", "-c", "user.email=jbi@localhost")
# `rerere` replays an old conflict solution from any branch. Git then reports a failed merge and lists no
# conflict, so JBI had nothing to solve and the task lost an attempt (2026-12-25: S03-B1c).
NO_RERERE = ("-c", "rerere.enabled=false", "-c", "rerere.autoupdate=false")
HOST_CONFIG = (*NO_RERERE, "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
               "-c", "diff.external=", "-c", "protocol.file.allow=never")


def _host_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM") if k in os.environ}
    return {**env, "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"}


def host_tool_env() -> dict[str, str]:
    """The environment of a repository script or a compiler that runs on the host: no other variable of JBI reaches it.

    Node reads NODE_OPTIONS. The run service sets a heap of 8 GiB there, and the TypeScript tools of a large tree use it."""
    return {**_host_env(), **{k: os.environ[k] for k in ("NODE_OPTIONS",) if k in os.environ}}


def inside(worktree: Path, path: Path) -> bool:
    """True when `path` stays in `worktree` after each link, also a link of a parent directory.

    An agent can replace a folder with a link. The host then reads and writes no file outside the worktree."""
    try:
        return path.resolve().is_relative_to(worktree.resolve())
    except (OSError, RuntimeError):
        return False


_RUNTIME_GIT = GIT_RECORD                 # the record of each task worktree. No agent can write it
_REPOSITORIES: dict[Path, Path] = {}     # each main repository that a caller named, and its shared Git folder


def know_repository(repository: Path | None) -> None:
    """Remember a main repository, so that `task_git` finds the record of a worktree that has no pin."""
    with contextlib.suppress(OSError, RuntimeError, TypeError):         # None is no repository
        root = Path(repository).resolve()
        bare = not (root / ".git").exists() and (root / "objects").is_dir()
        _REPOSITORIES[root] = root if bare else discover_git(root)[1].resolve()


def _record_in(common: Path, root: Path) -> Path | None:
    """The Git folder that the repository `common` registered for the worktree `root`. It reads nothing in `root`."""
    linked = common / "worktrees"
    for own in (linked / root.name, *(linked.iterdir() if linked.is_dir() else ())):    # git adds a number to a used name
        with contextlib.suppress(OSError, ValueError):
            back = own / (own / "gitdir").read_text(encoding="utf-8").strip()
            if (back.name == ".git" and os.path.realpath(back.parent) == str(root) and not own.is_symlink()
                    and os.path.realpath(own / (own / "commondir").read_text(encoding="utf-8").strip()) == str(common) and (own / "HEAD").is_file()):
                return own
    return None


def task_git(worktree: Path | str) -> tuple[Path, Path] | None:
    """The record of a task worktree: its pin, or what a known main repository registered. It never reads `.git`."""
    root = Path(worktree).resolve()
    if root in _RUNTIME_GIT:
        return _RUNTIME_GIT[root]
    if root not in _REPOSITORIES and os.path.lexists(root / ".git"):
        for common in list(_REPOSITORIES.values()):      # another thread can add one
            if own := _record_in(common, root):
                return own, common
    return None


def task_env(worktree: Path | str) -> dict[str, str]:
    """The environment of a host git command in `worktree`. The record decides the repository, not the `.git` entry."""
    own = task_git(worktree)
    return _host_env() if own is None else {**_host_env(), "GIT_DIR": str(own[0]), "GIT_COMMON_DIR": str(own[1]),
                                            "GIT_WORK_TREE": str(Path(worktree).resolve())}


def _names_record(root: Path, own: Path) -> bool:
    """True when the `.git` entry of the worktree still leads to its record `own`."""
    entry = root / ".git"
    with contextlib.suppress(OSError, ValueError):
        if entry.is_file() and not entry.is_symlink():
            word, _, name = entry.read_text(encoding="utf-8").partition(":")
            return word == "gitdir" and os.path.realpath(root / name.strip()) == os.path.realpath(own)
    return entry == own and entry.is_dir() and not entry.is_symlink()


def _git_stays_inside(git_dir: Path, common: Path) -> bool:
    """False when a part of the Git folder leads out of it, or when it names another object store."""
    objects, plain = common / "objects", git_dir == common
    other = objects / "info/alternates"
    with contextlib.suppress(OSError):
        if plain and common not in list(_REPOSITORIES.values()):      # an agent can write this folder
            for config in filter(Path.exists, (common / "config", common / "config.worktree")):
                if re.search(rb"\[(include|filter)", config.read_bytes().lower()):     # a file outside, or a command
                    return False
        found = [q for name in ("config", "config.worktree", "packed-refs", "refs", "objects")
                 for q in (common / name, *(common / name).glob("**/*" if plain else "*"))]
        return (all(inside(git_dir, git_dir / name) for name in ("index", "HEAD")) and all(inside(common, p) for p in found)
                and not (other.exists() and other.read_bytes().strip()))
    return False


def pin_git_metadata(worktree: Path, repository: Path | None = None) -> tuple[Path, Path]:
    """Bind the registered identity of a task worktree before trust-dependent Git calls."""
    key = Path(worktree).resolve()
    if key not in _RUNTIME_GIT:
        _RUNTIME_GIT[key] = trusted_git_metadata(worktree, repository)
        know_repository(repository)
    return _RUNTIME_GIT[key]


def registered_git(worktree: Path) -> tuple[Path, Path] | None:
    """The Git folder and the shared folder of `worktree`: the pinned pair, or the pair that the repository registered.

    None says that the `.git` entry does not lead to the record, or that the Git folder reads files outside."""
    root = Path(worktree).resolve()
    entry, own = root / ".git", task_git(root)
    if own is None:             # no caller named the repository of this worktree
        own = (entry, entry) if entry.is_dir() and not entry.is_symlink() else tuple(_registered_git_dirs(root))
    elif root not in _RUNTIME_GIT and not _names_record(root, own[0]):
        return None
    return own if own and _git_stays_inside(*own) else None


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
        own = _record_in(common.resolve(), path)
        if own is None:
            raise GitError(f"repository {repository} has no valid registration for task worktree {workdir}")
        return own, common
    raise GitError("trusted Git storage requires the repository path")


def _git_runs_on(git_dir: Path, workdir: Path) -> bool:
    """True when a live process has the index lock open, or a git process works on this worktree."""
    lock, own = str(git_dir / "index.lock"), str(workdir)
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if (proc / "comm").read_text().strip().startswith("git"):
                cwd = os.readlink(proc / "cwd")
                env = (proc / "environ").read_bytes()
                if cwd == own or cwd.startswith(own + "/") or os.fsencode(str(git_dir)) in env:
                    return True
            if any(os.readlink(fd) == lock for fd in (proc / "fd").iterdir()):
                return True
        except OSError:
            continue        # the process ended, or it belongs to another user
    return False


def clear_dead_locks(worktrees_dir: Path, repository: Path | None = None) -> list[str]:
    """Remove each `index.lock` that a killed git command left in a task worktree of this run.

    Only a resume calls this, before a task starts: the earlier supervisor is gone then. A lock that a live
    process can own stays (2026-12-25: a restart left one, and D06-B4h failed after three retries)."""
    cleared: list[str] = []
    know_repository(repository)
    for tree in sorted(p for p in Path(worktrees_dir).glob("*") if (p / ".git").exists()):
        try:
            own = registered_git(tree)
            if own is None:
                continue
            git_dir = own[0]
            if (git_dir / "index.lock").is_file() and not _git_runs_on(git_dir.resolve(), tree.resolve()):
                (git_dir / "index.lock").unlink()
                cleared.append(tree.name)
        except OSError:
            continue
    return cleared


GIT_LOCK_WAIT_S = 10.0       # a git command in a worktree holds its index for less than this


def _run_git(argv: list[str], env: dict) -> subprocess.CompletedProcess:
    """Run git, and wait for another git command that holds the index of the same worktree.

    Git does nothing when it cannot take `index.lock`, so a second run is safe. Two host threads met here on
    2026-12-25: one error cancelled a pause, and one ended the stop thread, so systemd killed the run."""
    deadline = time.monotonic() + GIT_LOCK_WAIT_S
    while True:
        proc = subprocess.run(argv, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env)
        if (proc.returncode == 0 or "index.lock': File exists" not in (proc.stderr or "")
                or time.monotonic() >= deadline):
            return proc
        time.sleep(0.2)


_GIT_GLOBAL_VALUE_FLAGS = frozenset({
    "-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env", "--attr-source",
})


def _safe_diff_args(args: tuple[str, ...]) -> tuple[str, ...]:
    """Give each `git diff` the flags `--no-ext-diff` and `--no-textconv`.

    Each host Git call sets `diff.external` to an empty name, so that no external diff tool of a user runs.
    Without `--no-ext-diff`, Git tries to run that empty name for a patch diff, exits 128 and prints no patch.
    Without `--no-textconv`, a repository `diff.<driver>.textconv` filter transforms diff output and shifts hunk lines.
    Skips leading global flags and checks only options before `--` so a pathspec never suppresses these flags."""
    idx = 0
    while idx < len(args) and args[idx].startswith("-") and args[idx] != "--":
        idx += 2 if args[idx] in _GIT_GLOBAL_VALUE_FLAGS else 1
    if idx >= len(args) or args[idx] != "diff":
        return args
    tail = args[idx + 1:]
    opts = tail[:tail.index("--")] if "--" in tail else tail
    extra = tuple(f for f in ("--no-ext-diff", "--no-textconv") if f not in opts)
    if not extra:
        return args
    return (*args[:idx + 1], *extra, *tail)


def trusted_git(git_dir: Path, common_dir: Path, workdir: Path, *args: str,
                check: bool = True, result: bool = False) -> str | subprocess.CompletedProcess:
    """Run fixed host Git operations on pinned metadata and an empty attribute source."""
    from claude_mux_lite.harness import host_git_env
    if not common_dir.is_dir() or (common_dir / "objects" == git_dir / "objects" and common_dir != git_dir):
        raise GitError("pinned Git metadata does not name its shared repository")
    git_args = _safe_diff_args(args)
    argv = ["git", *IDENTITY, "--no-replace-objects", "-c", "core.hooksPath=/dev/null",
            "-c", "core.fsmonitor=false", "-c", "diff.external=", "-c", "protocol.file.allow=never",
            "-c", "core.attributesFile=/dev/null", "-c", "core.untrackedCache=false",
            "--attr-source=4b825dc642cb6eb9a060e54bf8d69288fbee4904",
            "-c", "commit.gpgSign=false", "-c", "extensions.worktreeConfig=false",
            "-c", "core.bare=false", *NO_RERERE, *git_args]
    env = host_git_env()
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_ATTR_NOSYSTEM"] = "1"
    env["GIT_COMMON_DIR"] = str(Path(common_dir).resolve())
    env["GIT_DIR"] = str(Path(git_dir).resolve())
    env["GIT_WORK_TREE"] = str(Path(workdir).resolve())
    proc = _run_git(argv, env)
    if result:
        return proc
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {(proc.stderr or proc.stdout).strip()}")
    if "-z" in args:
        return proc.stdout
    return proc.stdout.strip()


def git(repo: Path | str, *args: str, check: bool = True) -> str:
    pinned = task_git(repo)
    if pinned is not None:
        return trusted_git(*pinned, Path(repo).resolve(), *args, check=check)
    git_args = _safe_diff_args(args)
    result = _run_git(["git", *IDENTITY, *HOST_CONFIG, "-C", str(repo), *git_args], _host_env())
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
                            stdin=subprocess.DEVNULL, env=task_env(repo))
    if result.returncode == 1:
        return False
    if result.returncode != 0:
        raise GitError(result.stderr.decode(errors="replace").strip())
    return True


def tree_of(repo: Path, sha: str) -> str:
    return git(repo, "rev-parse", f"{sha}^{{tree}}")


def _scan_again(add: Callable[[], object]) -> None:
    """Run an `add -A`, and run it again when a file went away between the scan and the read.

    A stop or an agent still moved files (2026-12-25: W03-FX1, I05-B1b; then L02-FX4 and R02-B1b in
    `save_work`, whose stand-down failed). A new scan reads the tree as it is now."""
    for left in (2, 1, 0):
        try:
            add()
            return
        except GitError as exc:
            if not left or "unable to stat" not in str(exc):
                raise
            time.sleep(0.5)


def _run_of(path: Path) -> tuple[Store | None, Path]:           # `path` can be a folder in the worktree
    return next(((store, p) for p in (Path(path).resolve() / "_").parents if (store := OWED.get(p.parent))), (None, Path(path).resolve()))


def not_to_commit(path: Path, *, merge: bool = False) -> list[str]:
    """The files that wait for their revert, out of the index. Each function that commits task work asks here."""
    store, root = _run_of(path)
    if not (owed := store and store.read(f"/plan/tasks/{root.name}/reverts_owed")):
        return []
    if merge or merge_in_progress(root):        # without the file, the commit would undo the change of the base
        raise SaveError(f"no merge commit and no CI: the revert of {', '.join(owed)} waits")
    git(root, "--literal-pathspecs", "reset", "-q", "--", *owed, check=False)
    return [rel for rel in dirty_paths(root) if "." in owed or rel in owed]         # `add` refuses to exclude an ignored file


def commit_all(path: Path, message: str) -> str | None:
    """Stage everything and commit. Returns the new sha, or None when nothing changed."""
    but = ["--", ":/", *(f":(top,exclude,literal){rel}" for rel in not_to_commit(path))]
    _scan_again(lambda: git(path, "add", "-A", *but))
    if not git(path, "status", "--porcelain", *but):
        return None
    git(path, "commit", "-q", "--no-verify", "-m", message)
    return git(path, "rev-parse", "HEAD")


def commit_owned(
    path: Path, message: str, owns: Iterable[str], *, reads: Iterable[str] = ()
) -> str | None:
    """Commit only the dirty paths that the task owns and not paths in `reads`. Other edits stay."""
    owns_list, owed = list(owns), [] if merge_in_progress(path) else not_to_commit(path)
    reads_list = [p for p in reads if isinstance(p, str) and p.strip()]
    owned = [
        f":(top,literal){rel}" for rel in dirty_paths(path)
        if path_owned(rel, owns_list) and rel not in owed
        and not (reads_list and is_read_only_path(rel, owns_list, reads_list))
    ]
    if not owned or merge_in_progress(path):
        return None
    git(path, "add", "-A", "--", *owned)
    git(path, "commit", "-q", "--no-verify", "--only", "-m", message, "--", *owned)
    return git(path, "rev-parse", "HEAD")


def _strip_dot_slash(text: str) -> str:
    """Strip only leading `./` prefixes without removing leading dots from dot-directories."""
    while text.startswith("./"):
        text = text.removeprefix("./")
    return text


def _path_text(value: str) -> str:
    """Remove only the explicit repository-relative prefix and one offered quote."""
    text = value.strip()
    if len(text) > 1 and text[0] == text[-1] == '"':
        text = text[1:-1]
    return _strip_dot_slash(text)


def _path_declared(path: str, patterns: Iterable[str]) -> bool:
    """Return True when `path` directly matches an entry, directory prefix, or glob in `patterns`."""
    clean = _strip_dot_slash(str(path or "").strip().replace("\\", "/"))
    if not clean:
        return False
    for raw in patterns:
        pat = _strip_dot_slash(str(raw or "").strip().replace("\\", "/")).rstrip("/")
        if not pat:
            continue
        if clean == pat or clean.startswith(pat + "/"):
            return True
        if pat.endswith("/**"):
            prefix = pat[:-3].rstrip("/")
            if not prefix or clean == prefix or clean.startswith(prefix + "/"):
                return True
        if any(ch in pat for ch in "*?[") and fnmatch.fnmatchcase(clean, pat):
            return True
    return False


def is_read_only_path(path: str, owns: Iterable[str] = (), reads: Iterable[str] = ()) -> bool:
    """Return True when `path` matches `reads` and is not explicitly declared in `owns`."""
    reads_list = [p for p in reads if isinstance(p, str) and p.strip()]
    if not reads_list or not _path_declared(path, reads_list):
        return False
    owns_list = [p for p in owns if isinstance(p, str) and p.strip()]
    return not (owns_list and _path_declared(path, owns_list))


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


_COMPANION_EXTS = frozenset({".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".py"})
_COMPANION_FORBIDDEN_SUBPARTS = frozenset({
    "controller", "module", "service", "entity", "adapter", "resolver", "gateway",
})


def _companion_owned(normalized: str, owns: Iterable[str]) -> bool:
    """Allow companion helper/test modules in the same parent dir as an explicitly owned file."""
    normalized = _path_text(normalized)
    if not normalized or normalized.startswith("/") or ".." in normalized.split("/"):
        return False
    cand_parent, _, cand_name = normalized.rpartition("/")
    for raw in owns:
        cleaned = _path_text(raw)
        if not cleaned or cleaned.endswith("/"):
            continue
        pattern = cleaned.rstrip("/")
        if any(ch in pattern for ch in "*?[") or ".." in pattern.split("/"):
            continue
        own_parent, _, own_name = pattern.rpartition("/")
        stem, ext = os.path.splitext(own_name)
        # Go keeps the test of `main.go` beside it as `main_test.go`. The name is exact, so `main` is safe here.
        if ext == ".go" and stem and not stem.endswith("_test") and cand_parent == own_parent \
                and cand_name == f"{stem}_test.go":
            return True
        if ext not in _COMPANION_EXTS or len(stem) < 3 or stem in {"index", "main"}:
            continue
        if cand_parent == own_parent:
            cand_stem, cand_ext = os.path.splitext(cand_name)
            if cand_ext == ext and cand_stem.startswith(stem + "."):
                subpart = cand_stem[len(stem) + 1:]
                parts = subpart.split(".")
                if subpart and all(parts) and not any(part.lower() in _COMPANION_FORBIDDEN_SUBPARTS for part in parts):
                    return True
        test_parent = f"{own_parent}/__tests__" if own_parent else "__tests__"
        if cand_parent == test_parent:
            for suffix in (f".spec{ext}", f".test{ext}"):
                if cand_name.startswith(stem) and cand_name.endswith(suffix) and len(cand_name) >= len(stem) + len(suffix):
                    return True
    return False


def base_change_matters(worktree: Path, base_ref: str, owns: Iterable[str]) -> str | None:
    """Why the work in `worktree` must merge `base_ref` now, or None. It reads local refs only."""
    owns = list(owns)
    tip, mine = head(worktree, base_ref), head(worktree, "HEAD")
    if not tip or not mine or is_ancestor(worktree, tip, mine):
        return None
    changed = git(worktree, "diff", "--name-only", f"{mine}...{tip}", check=False).splitlines()
    shared = [path for path in changed if owns and path_owned(path, owns)]
    if shared:
        return f"it changed {len(shared)} file(s) of the task: {', '.join(shared[:4])}"
    return "it conflicts with the branch" if base_conflicts(worktree, base_ref) else None


def base_conflicts(worktree: Path, base_ref: str) -> bool:
    """True when a merge of `base_ref` into HEAD has conflicts. The worktree does not change."""
    done = subprocess.run(["git", *HOST_CONFIG, "-C", str(worktree), "merge-tree", "--write-tree", "--name-only",
                           "HEAD", base_ref], capture_output=True, text=True, stdin=subprocess.DEVNULL, env=task_env(worktree))
    return done.returncode == 1         # 0 is clean; another number is an error and proves nothing


def path_owned(path: str, owns: Iterable[str]) -> bool:
    """Return True when `path` matches at least one owned path, directory prefix, or glob."""
    normalized = _path_text(path)
    owns_list = list(owns)
    for raw in owns_list:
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
    return _companion_owned(normalized, owns_list)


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
    if roots_to_remove:
        save_work(path, "removed test outputs")
        _tell_lost(path, git(path, "ls-files", "-o", "-z", "--", *(f":(literal){p}" for p in roots_to_remove)).split("\0"))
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


def _restore_missing_files(path: Path) -> None:
    """Put back files that are only missing from a parked worktree. HEAD holds each one, so no work is lost.

    The caller found the work on a parked branch, and this tree is detached. 2026-12-28: a session that ended
    after the stand-down left one file missing, and D06-B4h failed at the restart."""
    if current_branch_or_none(path) is not None:
        return
    missing = [rel for rel in git(path, "diff", "--name-only", "--diff-filter=D", "-z", check=False).split("\0") if rel]
    if missing:
        git(path, "checkout", "HEAD", "--", *missing)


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
    if (path / ".git").exists():
        # Yarn rewrites this tracked file; it refused the checkout three times (2026-12-25: C01-B2d).
        stale = [rel for rel in git(path, "diff", "--name-only", check=False).splitlines()
                 if rel == INSTALL_STATE or rel.endswith("/" + INSTALL_STATE)]
        if stale:
            git(path, "checkout", "--", *stale)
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
        _restore_missing_files(path)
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


SAVED_REFS = "refs/jbi-saved"
SAVED_KEEP = 20
INTERRUPTED_MERGE = "interrupted merge"


EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def _index_git(path: Path, index: Path, *args: str, own: tuple[Path, Path] | None = None, feed: str = "") -> str:
    """Run git on `path` with a scratch index, so the real index never changes. No filter of an attribute runs."""
    own = own or task_git(path) or registered_git(path)
    if own is None:
        raise GitError(f"{path} has no trusted Git record")
    env = {**_host_env(), "GIT_CONFIG_GLOBAL": os.devnull, "GIT_ATTR_NOSYSTEM": "1", "GIT_DIR": str(own[0]),
           "GIT_COMMON_DIR": str(own[1]), "GIT_WORK_TREE": str(Path(path).resolve()), "GIT_INDEX_FILE": str(index)}
    proc = subprocess.run(["git", *IDENTITY, *HOST_CONFIG, "-c", "core.bare=false", "-c", "commit.gpgSign=false",
                           "-c", "core.attributesFile=/dev/null", f"--attr-source={EMPTY_TREE}", *args],
                          capture_output=True, text=True, input=feed, env=env, cwd=str(path))
    if proc.returncode != 0:
        raise GitError(f"git {' '.join(args[:2])}: {(proc.stderr or proc.stdout).strip()}")
    return proc.stdout.strip()


def saved_refs(path: Path) -> list[str]:
    """The saved-work refs of the task in `path`, newest first."""
    return [ref for ref, _merge in _saves(path)]


def _saves(path: Path) -> list[tuple[str, bool]]:
    """Each ref of `saved_refs`, and if it holds an interrupted merge. The copies of the fence are not in it."""
    base = f"{SAVED_REFS}/{Path(path).name}/"
    rows = git(path, "for-each-ref", "--sort=-refname", "--format=%(refname) %(contents:subject)", base, check=False)
    return [(ref, reason.startswith(INTERRUPTED_MERGE)) for ref, _, reason in (row.partition(" ") for row in rows.splitlines())
            if not ref.startswith(f"{base}fence/")]


class SaveError(GitError, SandboxError):
    """JBI could not look at the work, or could not keep it. This is a fault of the host, and nothing may be deleted."""
    paths: list[str] = []               # what the caller wanted to revert


def _new_secrets(path: Path, files: Iterable[str]) -> list[str]:
    """The credential files of `files` that are on the disk, but not in HEAD or an open merge. No copy may hold one."""
    return sorted({rel for rel in files if is_credential(rel) and rel[-1] != "/" and os.path.lexists(Path(path) / rel) and not any(
        git(path, "rev-parse", "-q", "--verify", f"{rev}:{rel}", check=False) for rev in ("HEAD", "MERGE_HEAD"))})


def _tell_lost(path: Path, files: Iterable[str]) -> None:           # after the save, before the deletion of `files`
    if lost := _new_secrets(path, files):
        store, root = _run_of(path)
        print(text := f"{root.name}: not saved, removed: credential file {', '.join(lost)}", file=sys.stderr, flush=True)
        store and store.log("git", text, task=root.name)


def save_work(path: Path, reason: str, *, probe: bool = False) -> str | None:
    """`_save_work`, where each failure is a `SaveError`. None says that JBI looked and found nothing to save.
    A `probe` writes a commit also when nothing changed, so it proves that a save works. It keeps no empty copy."""
    try:
        return _save_work(Path(path), reason, probe)
    except (GitError, OSError, subprocess.SubprocessError) as error:
        raise SaveError(f"cannot save the work in {path}: {error}") from error


def save_files(root: Path, files: list[str], refs: str, reason: str, *, own: tuple[Path, Path] | None = None) -> str:
    """Keep only `files` of `root`, ignored ones too, as a commit at `refs`/<tree>. Equal content gives the same ref.

    It raises a `SaveError` when one of them is not in the commit, for example a file of an inner repository."""
    try:
        with tempfile.TemporaryDirectory(prefix="jbi-save-") as tmp:
            index, names = Path(tmp) / "index", Path(tmp) / "names"
            names.write_bytes(b"\0".join(map(os.fsencode, files)))
            _index_git(root, index, "--literal-pathspecs", "-c", "core.autocrlf=false", "add", "-f",
                       f"--pathspec-from-file={names}", "--pathspec-file-nul", own=own)
            tree = _index_git(root, index, "write-tree", own=own)
            rows = _index_git(root, index, "ls-tree", "-r", "-z", tree, own=own).split("\0")
            held = {row.partition("\t")[2] for row in rows if not row.startswith("160000 ")}
            if lost := [rel for rel in files if rel not in held]:
                raise GitError(f"{lost[0]} cannot be saved")
            _index_git(root, index, "update-ref", f"{refs}/{tree}",
                       _index_git(root, index, "commit-tree", tree, "-m", reason, own=own), own=own)
        return f"{refs}/{tree}"
    except (GitError, OSError, ValueError, subprocess.SubprocessError) as error:
        raise SaveError(f"cannot save {len(files)} file(s) of {root}: {error}") from error


def _save_work(path: Path, reason: str, probe: bool = False) -> str | None:
    """Keep the uncommitted work of a worktree as a commit under `refs/jbi-saved/<task>/`.

    Every step that resets, aborts or removes a worktree calls this first, so no caller can lose an
    edit by a wrong choice (2026-12-24: a restart of five waves deleted the work of five tasks).
    The commit has the edits and the untracked files; an open merge adds MERGE_HEAD as a second
    parent. The worktree and its index do not change. It raises when the work cannot be kept."""
    known = task_git(path) is not None or os.path.lexists(path / ".git")        # a pin works without the entry
    head_sha = git(path, "rev-parse", "-q", "--verify", "HEAD", check=False) if known else ""
    if not head_sha:
        if _holds_files(path):
            raise GitError("no Git record or no HEAD, and the folder holds files")
        return None
    merge = git(path, "rev-parse", "-q", "--verify", "MERGE_HEAD", check=False)
    secret = _new_secrets(path, edits := dirty_paths(path))
    dirty = [p for p in edits if not p.endswith(".yarn/install-state.gz") and p not in secret]
    if not dirty and not merge and not probe:
        return None
    with tempfile.TemporaryDirectory(prefix="jbi-save-") as tmp:
        index = Path(tmp) / "index"
        _index_git(path, index, "read-tree", "HEAD")
        ignored = secret and git(path, "ls-files", "-c", "-i", "-z", "--exclude-standard").split("\0")
        but = [f":(top,exclude,literal){p}" for p in secret if p not in ignored]        # `add` refuses an ignored name
        _scan_again(lambda: _index_git(path, index, "add", "-A", "--", ":/", *but))
        tree = _index_git(path, index, "write-tree")
    saves = _saves(path)
    if saves and not probe and git(path, "rev-parse", f"{saves[0][0]}^{{tree}}", check=False) == tree \
            and git(path, "log", "-1", "--format=%P", saves[0][0], check=False).split() == [head_sha, *([merge] if merge else [])]:
        return saves[0][0]
    sha = git(path, "commit-tree", tree, "-p", head_sha, *(["-p", merge] if merge else []), "-m", reason)
    ref = f"{SAVED_REFS}/{path.name}/{time.time_ns()}"
    if not dirty and not merge:         # take the lock of the ref and write none
        _index_git(path, index, "update-ref", "--stdin", feed=f"start\ncreate {ref} {sha}\nprepare\nabort\n")
        return None
    git(path, "update-ref", ref, sha)
    for stale in [ref for ref, interrupted in saves[SAVED_KEEP - 1:] if not interrupted]:      # the resolver takes those back
        git(path, "update-ref", "-d", stale, check=False)
    return ref


def restore_interrupted_merge(worktree: Path) -> list[str]:
    """Put back the finished files of a merge that a stop interrupted. Call it after the merge starts again.

    A saved file is valid only when neither side of that file changed since the save, and when it
    has no conflict marker. Returns the restored paths."""
    saved = next((ref for ref, interrupted in _saves(worktree) if interrupted), None)
    if not saved or not merge_in_progress(worktree):
        return []

    def blob(rev: str, rel: str) -> str:
        return git(worktree, "rev-parse", "-q", "--verify", f"{rev}:{rel}", check=False)
    restored: list[str] = []
    for rel in [p for p in git(worktree, "diff", "--name-only", "-z", saved, check=False).split("\0") if p]:
        if blob("HEAD", rel) != blob(f"{saved}^1", rel) or blob("MERGE_HEAD", rel) != blob(f"{saved}^2", rel):
            continue
        # `-I` skips a binary file: the text of a gzip file cannot be decoded (2026-12-24: two tasks failed).
        if rel.endswith(INSTALL_STATE) or not blob(saved, rel) or git(
                worktree, "grep", "-l", "-I", "-E", "^(<<<<<<<|>>>>>>>) ", saved, "--", f":(literal){rel}", check=False):
            continue
        git(worktree, "checkout", saved, "--", rel)
        restored.append(rel)
    return restored


def discard_changes(path: Path) -> None:
    """Drop uncommitted edits, for example from a verifier that must not edit code. A copy stays saved."""
    try:
        save_work(path, "discarded edits")
    except SaveError as error:
        error.paths = ["."]                     # nobody can list the files: each edit is unwanted
        with contextlib.suppress(GitError, OSError):
            error.paths = dirty_paths(path) or ["."]
        raise
    _tell_lost(path, dirty_paths(path))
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


def abort_merge(worktree: Path, *, interrupted: bool = False) -> None:
    """Abort an in-progress merge cleanly when `MERGE_HEAD` exists. The merge state stays saved, and
    `interrupted` marks it for `restore_interrupted_merge`."""
    if merge_in_progress(worktree):
        save_work(worktree, INTERRUPTED_MERGE if interrupted else "aborted merge")
        _tell_lost(worktree, dirty_paths(worktree) if interrupted else git(worktree, "diff", "--cached", "--name-only", "-z").split("\0"))
        if interrupted:                 # `merge --abort` keeps edits of files outside the merge
            git(worktree, "reset", "-q", "--hard", "HEAD")
            git(worktree, "clean", "-q", "-fd")
            return
        git(worktree, "merge", "--abort", check=False)
        if merge_in_progress(worktree):
            # Git refuses the abort when an agent changed or deleted a merged file. The merge stayed open, and
            # no agent can close it (2026-12-25: S03-B1b, four sessions). `save_work` has every edit.
            git(worktree, "reset", "-q", "--hard", "HEAD")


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
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60, env=task_env(root),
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
        if not target.is_file() or target.is_symlink() or not inside(root, target):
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


MERGE_REFUSALS: dict[Path, str] = {}     # what git said when it refused a merge and no file had a conflict


def start_merge_no_commit(worktree: Path, base_ref: str) -> tuple[bool, list[str]]:
    """Run `git merge --no-commit --no-ff <base_ref>` on `worktree`.

    Returns `(True, [])` on a clean merge (leaving `MERGE_HEAD` staged for commit, or
    unchanged if already up to date), or `(False, conflicted_files)` when conflict markers
    are materialized in the working tree.
    """
    wt_root = Path(worktree).resolve()
    pinned = task_git(wt_root)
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
            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=task_env(wt_root),
        )
    if proc.returncode == 0:
        return True, []
    conflicted = conflicted_files(wt_root)
    MERGE_REFUSALS[wt_root] = "" if conflicted else (proc.stderr or proc.stdout or "").strip()[:600]
    return False, conflicted


INSTALL_STATE = ".yarn/install-state.gz"


def drop_install_state(worktree: Path, base: str, owns: Iterable[str] = ()) -> list[str]:
    """Give each committed yarn install-state file its `base` content again. Return the paths.

    Yarn rewrites this tracked file on each install. It is never the work of a task."""
    changed = [rel for rel in git(worktree, "diff", "--name-only", base, "HEAD", check=False).splitlines()
               if (rel == INSTALL_STATE or rel.endswith("/" + INSTALL_STATE)) and not path_owned(rel, list(owns))
               and git(worktree, "ls-tree", base, "--", rel, check=False)]
    if changed and not merge_in_progress(worktree):
        git(worktree, "checkout", base, "--", *changed)
        git(worktree, "commit", "-q", "--no-verify", "--only", "-m", "chore(jbi): restore yarn install state",
            "--", *changed)
        return changed
    return []


def finalize_merge_commit(worktree: Path, message: str, *, paths: Iterable[str] | None = None) -> str:
    """Verify zero conflict markers, stage resolved files, and finalize the host merge commit."""
    wt_root = Path(worktree).resolve()
    path_list = [_path_text(p) for p in paths if _path_text(p)] if paths is not None else None
    remaining_markers = has_conflict_markers(wt_root, path_list)
    if remaining_markers:
        raise GitError(f"unresolved conflict markers remain in: {', '.join(remaining_markers)}")
    pinned = task_git(wt_root)
    # `add -A` below must not commit what a yarn install wrote: the index holds the merged file.
    unmerged_now = set(conflicted_files(wt_root))
    stale = [rel for rel in git(wt_root, "diff", "--name-only", check=False).splitlines()
             if (rel == INSTALL_STATE or rel.endswith("/" + INSTALL_STATE)) and rel not in unmerged_now]
    if stale:
        git(wt_root, "checkout", "--", *stale)
    not_to_commit(wt_root, merge=True)
    add_args = ("add", "--", *path_list) if path_list else ("add", "-A")
    if pinned is not None:
        add_proc = trusted_git(*pinned, wt_root, *add_args, check=False, result=True)
    else:
        add_proc = subprocess.run(
            ["git", *IDENTITY, *HOST_CONFIG, "-C", str(wt_root), *add_args],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=task_env(wt_root),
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
            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=task_env(wt_root),
        )
    if commit_proc.returncode != 0:
        raise GitError(f"git commit failed during merge finalize: {(commit_proc.stderr or commit_proc.stdout).strip()}")
    new_head = head(wt_root, "HEAD")
    if not new_head:
        raise GitError("merge commit finalized without a readable HEAD")
    return new_head


_ADDITIVE_GLOB_CHARS = "*?["
_ADDITIVE_PLAIN_SUFFIXES = frozenset({"", ".paths", ".txt", ".list", ".gitignore", ".ignore", ".cfg", ".conf"})
_ADDITIVE_CODE_SUFFIXES = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".json", ".py"})
_ADDITIVE_FORBIDDEN_PREFIX_RE = re.compile(
    r"^(?:if|else|for|while|switch|case|default\s*:|return|throw|try|catch|finally|"
    r"const|let|var|function|class|interface|type|enum|async|await|def|elif|with|yield|break|continue|"
    r"export\s+(?:default|const|let|var|function|class|interface|type|enum|async))\b"
)
_ADDITIVE_PATH_LINE_RE = re.compile(r"^[A-Za-z0-9_@./*+\-]+(?:\s+#.*)?$")
_ADDITIVE_JS_IMPORT_RE = re.compile(
    r"^(?:import\s+(?:type\s+)?(?P<clause>[\s\S]+?)\s+from\s+['\"][^'\"]+['\"]|import\s+['\"][^'\"]+['\"]|"
    r"export\s+(?:type\s+)?(?:\*|(?P<eclause>\{[\s\S]*?\}))\s+from\s+['\"][^'\"]+['\"])\s*;?$"
)
_ADDITIVE_PY_IMPORT_RE = re.compile(
    r"^(?:import\s+(?P<mod>[A-Za-z_][\w.,\s]*(?:\s+as\s+[A-Za-z_]\w*)?)|"
    r"from\s+[A-Za-z_.][\w.]*\s+import\s+(?P<names>[\s\S]+))$"
)
_ADDITIVE_PROP_RE = re.compile(
    r"^(?:(?:\"([^\"\\]+)\"|'([^'\\]+)'|([A-Za-z_$][\w$-]*))\s*:\s*([\s\S]+?))\s*,?$"
)
_ADDITIVE_STR_ITEM_RE = re.compile(
    r"^(?:'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`(?:\\.|[^`\\])*`)\s*,?$"
)
_ADDITIVE_IDENT_ITEM_RE = re.compile(
    r"^(?:\.\.\.)?[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*\s*,?$"
)
_ADDITIVE_LITERAL_ITEM_RE = re.compile(
    r"^(?:-?\d+(?:\.\d+)?|true|false|null|True|False|None)\s*,?$"
)
_ADDITIVE_OBJ_ID_RE = re.compile(
    r"(?:[\"']?(id|name|key|collection|prefix|path|store|table|code|slug|route|family|module)[\"']?"
    r"\s*:\s*(?:'([^'\\]*)'|\"([^\"\\]*)\"))"
)
_ADDITIVE_PROP_FORBIDDEN_KEYS = frozenset({
    "case", "default", "return", "throw", "if", "else", "for", "while", "switch", "try", "catch", "finally",
})


def _matches_additive_path(rel: str, additive_paths: Iterable[str]) -> bool:
    clean = _path_text(rel).replace("\\", "/")
    if not clean or not additive_paths:
        return False
    for raw in additive_paths:
        pat = _path_text(str(raw or "")).replace("\\", "/")
        if not pat or pat == "*":
            continue
        if clean == pat:
            return True
        if any(ch in pat for ch in _ADDITIVE_GLOB_CHARS) and fnmatch.fnmatchcase(clean, pat):
            return True
    return False


def _delimiter_delta(text: str) -> tuple[int, int, int]:
    """Return net (curly, square, paren) nesting delta outside strings and line comments."""
    c = s = p = 0
    i = 0
    n = len(text)
    quote = ""
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch == "/" and nxt == "/":
            break
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            continue
        if ch == "{":
            c += 1
        elif ch == "}":
            c -= 1
        elif ch == "[":
            s += 1
        elif ch == "]":
            s -= 1
        elif ch == "(":
            p += 1
        elif ch == ")":
            p -= 1
        i += 1
    return c, s, p


def _context_inside_array(prev_text: str) -> bool:
    """True when the nearest unclosed delimiter before a conflict block is `[`."""
    stack: list[str] = []
    quote = ""
    i = 0
    n = len(prev_text)
    while i < n:
        ch = prev_text[i]
        nxt = prev_text[i + 1] if i + 1 < n else ""
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch == "/" and nxt == "/":
            nl = prev_text.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "/" and nxt == "*":
            end = prev_text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            continue
        if ch in "{[(":
            stack.append(ch)
        elif ch in "}])" and stack:
            stack.pop()
        i += 1
    return bool(stack and stack[-1] == "[")


def _extract_js_import_symbols(clause: str) -> frozenset[str]:
    symbols: set[str] = set()
    text = clause.strip()
    if not text:
        return frozenset()
    m_star = re.search(r"\*\s+as\s+([A-Za-z_$][\w$]*)", text)
    if m_star:
        symbols.add(f"sym:{m_star.group(1)}")
    brace_m = re.search(r"\{([\s\S]*?)\}", text)
    if brace_m:
        for part in brace_m.group(1).split(","):
            tok = re.sub(r"^type\s+", "", part.strip())
            if not tok:
                continue
            as_m = re.match(r"^[A-Za-z_$][\w$]*\s+as\s+([A-Za-z_$][\w$]*)$", tok)
            if as_m:
                symbols.add(f"sym:{as_m.group(1)}")
            elif re.match(r"^[A-Za-z_$][\w$]*$", tok):
                symbols.add(f"sym:{tok}")
        before_brace = text[:brace_m.start()].strip().rstrip(",").strip()
        if re.match(r"^[A-Za-z_$][\w$]*$", before_brace):
            symbols.add(f"sym:{before_brace}")
    elif not m_star and re.match(r"^[A-Za-z_$][\w$]*$", text):
        symbols.add(f"sym:{text}")
    return frozenset(symbols)


def _extract_py_import_symbols(m: re.Match[str]) -> frozenset[str]:
    symbols: set[str] = set()
    if m.group("mod"):
        for part in m.group("mod").split(","):
            tok = part.strip()
            if not tok:
                continue
            as_m = re.match(r"^[A-Za-z_][\w.]*\s+as\s+([A-Za-z_]\w*)$", tok)
            if as_m:
                symbols.add(f"sym:{as_m.group(1)}")
            else:
                symbols.add(f"sym:{tok.split('.')[0]}")
    elif m.group("names"):
        cleaned = m.group("names").strip().strip("()")
        for part in cleaned.split(","):
            tok = part.strip()
            if not tok or tok == "*":
                continue
            as_m = re.match(r"^[A-Za-z_]\w*\s+as\s+([A-Za-z_]\w*)$", tok)
            if as_m:
                symbols.add(f"sym:{as_m.group(1)}")
            elif re.match(r"^[A-Za-z_]\w*$", tok):
                symbols.add(f"sym:{tok}")
    return frozenset(symbols)


def _parse_additive_entries(
    lines: list[str],
    suffix: str,
    prev_text: str,
) -> list[dict] | None:
    """Classify every logical entry in one conflict side, or return None if non-additive."""
    entries: list[dict] = []
    if suffix in _ADDITIVE_PLAIN_SUFFIXES:
        for raw in lines:
            stripped = raw.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                entries.append({
                    "kind": "comment",
                    "raw_lines": [raw],
                    "norm": stripped,
                    "keys": frozenset(),
                    "comma_sep": False,
                })
                continue
            if not _ADDITIVE_PATH_LINE_RE.match(stripped):
                return None
            entries.append({
                "kind": "path_entry",
                "raw_lines": [raw],
                "norm": stripped.split("#", 1)[0].strip(),
                "keys": frozenset(),
                "comma_sep": False,
            })
        return entries

    if suffix not in _ADDITIVE_CODE_SUFFIXES:
        return None

    # Group lines into balanced chunks so multi-line imports, properties, or object list items stay intact.
    chunks: list[list[str]] = []
    cur_chunk: list[str] = []
    dc = ds = dp = 0
    for raw in lines:
        stripped = raw.strip()
        if not cur_chunk and not stripped:
            continue
        if not cur_chunk and (stripped.startswith("//") or (suffix == ".py" and stripped.startswith("#"))):
            chunks.append([raw])
            continue
        cur_chunk.append(raw)
        c, s, p = _delimiter_delta(raw)
        dc += c
        ds += s
        dp += p
        if dc < 0 or ds < 0 or dp < 0:
            return None
        if dc == 0 and ds == 0 and dp == 0:
            chunks.append(cur_chunk)
            cur_chunk = []
    if cur_chunk or dc != 0 or ds != 0 or dp != 0:
        return None

    in_array = _context_inside_array(prev_text)
    for chunk in chunks:
        joined = "".join(chunk).strip()
        if not joined:
            continue
        if len(chunk) == 1 and (joined.startswith("//") or (suffix == ".py" and joined.startswith("#"))):
            entries.append({
                "kind": "comment",
                "raw_lines": chunk,
                "norm": joined,
                "keys": frozenset(),
                "comma_sep": False,
            })
            continue
        if _ADDITIVE_FORBIDDEN_PREFIX_RE.match(joined):
            return None

        # Strip single-line trailing // comment for classification when chunk is one line.
        code_body = joined
        if len(chunk) == 1 and suffix != ".py" and "//" in joined:
            # Strip trailing // comment only when outside quotes.
            in_q = ""
            cut = -1
            for idx, ch in enumerate(joined):
                if in_q:
                    if ch == "\\":
                        continue
                    if ch == in_q:
                        in_q = ""
                    continue
                if ch in ("'", '"', "`"):
                    in_q = ch
                elif ch == "/" and idx + 1 < len(joined) and joined[idx + 1] == "/":
                    cut = idx
                    break
            if cut >= 0:
                code_body = joined[:cut].strip()

        # 1. Import / re-export statements (non-JSON code files)
        if suffix != ".json":
            if suffix == ".py":
                py_m = _ADDITIVE_PY_IMPORT_RE.match(code_body)
                if py_m:
                    entries.append({
                        "kind": "import",
                        "raw_lines": chunk,
                        "norm": re.sub(r"\s+", " ", code_body),
                        "keys": _extract_py_import_symbols(py_m),
                        "comma_sep": False,
                    })
                    continue
            else:
                js_m = _ADDITIVE_JS_IMPORT_RE.match(code_body)
                if js_m:
                    syms = _extract_js_import_symbols(js_m.group("clause") or js_m.group("eclause") or "")
                    entries.append({
                        "kind": "import",
                        "raw_lines": chunk,
                        "norm": re.sub(r"\s+", " ", code_body),
                        "keys": syms,
                        "comma_sep": False,
                    })
                    continue

        # 2. Object property line / balanced property entry (`key: value,`)
        prop_m = _ADDITIVE_PROP_RE.match(code_body)
        if prop_m and not code_body.startswith(("{", "[")):
            prop_key = prop_m.group(1) or prop_m.group(2) or prop_m.group(3) or ""
            prop_val = prop_m.group(4).strip()
            if (
                prop_key
                and prop_key not in _ADDITIVE_PROP_FORBIDDEN_KEYS
                and ";" not in prop_val
                and not prop_val.startswith("=>")
            ):
                entries.append({
                    "kind": "property",
                    "raw_lines": chunk,
                    "norm": re.sub(r"\s+", " ", code_body.rstrip(",").strip()),
                    "keys": frozenset({f"prop:{prop_key}"}),
                    "comma_sep": True,
                })
                continue

        # 3. Array / list items (string literals, identifiers, literals, or balanced object/array items inside `[`)
        if (
            _ADDITIVE_STR_ITEM_RE.match(code_body)
            or _ADDITIVE_IDENT_ITEM_RE.match(code_body)
            or _ADDITIVE_LITERAL_ITEM_RE.match(code_body)
        ):
            entries.append({
                "kind": "list_item",
                "raw_lines": chunk,
                "norm": re.sub(r"\s+", " ", code_body.rstrip(",").strip()),
                "keys": frozenset(),
                "comma_sep": True,
            })
            continue

        stripped_comma = code_body.rstrip(",").strip()
        if (
            (stripped_comma.startswith("{") and stripped_comma.endswith("}"))
            or (stripped_comma.startswith("[") and stripped_comma.endswith("]"))
        ):
            if not in_array:
                # Top-level object/array conflict (e.g., whole JSON document modified by both sides) is semantic.
                return None
            obj_keys: set[str] = set()
            if stripped_comma.startswith("{"):
                for id_m in _ADDITIVE_OBJ_ID_RE.finditer(stripped_comma):
                    field_name = id_m.group(1)
                    field_val = id_m.group(2) if id_m.group(2) is not None else (id_m.group(3) or "")
                    if field_name and field_val:
                        obj_keys.add(f"id:{field_name}={field_val}")
            entries.append({
                "kind": "list_item",
                "raw_lines": chunk,
                "norm": re.sub(r"\s+", " ", stripped_comma),
                "keys": frozenset(obj_keys),
                "comma_sep": True,
            })
            continue

        return None

    return entries


def _ensure_trailing_comma(lines: list[str], *, want: bool) -> list[str]:
    """Ensure the last non-blank code line in `lines` ends (or does not end) with `,`."""
    out = list(lines)
    for idx in range(len(out) - 1, -1, -1):
        raw = out[idx]
        nl = "\r\n" if raw.endswith("\r\n") else ("\n" if raw.endswith("\n") else "")
        body = raw[:-len(nl)] if nl else raw
        if not body.strip():
            continue
        # Separate optional trailing // comment (outside quotes).
        comment_idx = -1
        in_q = ""
        for pos, ch in enumerate(body):
            if in_q:
                if ch == "\\":
                    continue
                if ch == in_q:
                    in_q = ""
                continue
            if ch in ("'", '"', "`"):
                in_q = ch
            elif ch == "/" and pos + 1 < len(body) and body[pos + 1] == "/":
                comment_idx = pos
                break
        code_part = body[:comment_idx] if comment_idx >= 0 else body
        comment_part = body[comment_idx:] if comment_idx >= 0 else ""
        code_rstripped = code_part.rstrip()
        trailing_ws = code_part[len(code_rstripped):]
        if want and not code_rstripped.endswith(","):
            out[idx] = f"{code_rstripped},{trailing_ws}{comment_part}{nl}"
        elif not want and code_rstripped.endswith(","):
            out[idx] = f"{code_rstripped[:-1]}{trailing_ws}{comment_part}{nl}"
        break
    return out


def _merge_single_additive_hunk(
    ours_lines: list[str],
    theirs_lines: list[str],
    suffix: str,
    prev_text: str,
    *,
    followed_by_more: bool,
) -> list[str] | None:
    """Merge one pure-additive `(ours_lines, theirs_lines)` hunk, or return None if semantic."""
    if not any(ln.strip() for ln in ours_lines) or not any(ln.strip() for ln in theirs_lines):
        return None
    ours_entries = _parse_additive_entries(ours_lines, suffix, prev_text)
    theirs_entries = _parse_additive_entries(theirs_lines, suffix, prev_text)
    if not ours_entries or not theirs_entries:
        return None
    ours_code = [e for e in ours_entries if e["kind"] != "comment"]
    theirs_code = [e for e in theirs_entries if e["kind"] != "comment"]
    if not ours_code or not theirs_code:
        return None

    kinds = {e["kind"] for e in (*ours_code, *theirs_code)}
    if len(kinds) != 1:
        return None

    ours_key_map: dict[str, set[str]] = {}
    for entry in ours_code:
        for k in entry["keys"]:
            ours_key_map.setdefault(k, set()).add(entry["norm"])
    for entry in theirs_code:
        for k in entry["keys"]:
            if k in ours_key_map and entry["norm"] not in ours_key_map[k]:
                return None

    merged: list[dict] = []
    seen_norms: set[str] = set()
    seen_comments: set[str] = set()
    for entry in (*ours_entries, *theirs_entries):
        if entry["kind"] == "comment":
            if entry["norm"] in seen_comments:
                continue
            seen_comments.add(entry["norm"])
            merged.append(entry)
        else:
            if entry["norm"] in seen_norms:
                continue
            seen_norms.add(entry["norm"])
            merged.append(entry)

    comma_sep = bool(ours_code[0]["comma_sep"])
    if comma_sep:
        code_indices = [idx for idx, e in enumerate(merged) if e["kind"] != "comment"]
        for idx in code_indices[:-1]:
            merged[idx] = {**merged[idx], "raw_lines": _ensure_trailing_comma(merged[idx]["raw_lines"], want=True)}
        if code_indices:
            last_idx = code_indices[-1]
            if followed_by_more:
                merged[last_idx] = {
                    **merged[last_idx],
                    "raw_lines": _ensure_trailing_comma(merged[last_idx]["raw_lines"], want=True),
                }
            elif suffix == ".json":
                merged[last_idx] = {
                    **merged[last_idx],
                    "raw_lines": _ensure_trailing_comma(merged[last_idx]["raw_lines"], want=False),
                }

    out: list[str] = []
    for entry in merged:
        out.extend(entry["raw_lines"])
    return out


def _first_next_code_char(lines: Iterable[str], suffix: str) -> str:
    for raw_ln in lines:
        s_ln = raw_ln.strip()
        if not s_ln or s_ln.startswith("//") or (suffix == ".py" and s_ln.startswith("#")):
            continue
        return s_ln[0]
    return ""


def _resolve_additive_text(text: str, suffix: str) -> str | None:
    """Resolve all pure-additive conflict blocks in `text`, or return None if any block is semantic."""
    lines = text.splitlines(keepends=True)
    segments: list[tuple[str, object]] = []
    state = "NORMAL"
    plain_buf: list[str] = []
    ours: list[str] = []
    base: list[str] | None = None
    theirs: list[str] = []
    conflict_count = 0

    for line in lines:
        stripped = line.rstrip("\r\n")
        if state == "NORMAL":
            if stripped.startswith("<<<<<<< "):
                if plain_buf:
                    segments.append(("plain", plain_buf))
                    plain_buf = []
                ours, base, theirs = [], None, []
                state = "OURS"
            elif stripped == "=======" or stripped.startswith(">>>>>>> "):
                return None
            else:
                plain_buf.append(line)
        elif state == "OURS":
            if stripped.startswith("<<<<<<< ") or stripped.startswith(">>>>>>> "):
                return None
            if stripped.startswith("||||||| "):
                base = []
                state = "BASE"
            elif stripped == "=======":
                state = "THEIRS"
            else:
                ours.append(line)
        elif state == "BASE":
            if stripped.startswith("<<<<<<< ") or stripped.startswith("||||||| ") or stripped.startswith(">>>>>>> "):
                return None
            if stripped == "=======":
                state = "THEIRS"
            else:
                assert base is not None
                base.append(line)
        elif state == "THEIRS":
            if stripped.startswith("<<<<<<< ") or stripped.startswith("||||||| ") or stripped == "=======":
                return None
            if stripped.startswith(">>>>>>> "):
                conflict_count += 1
                segments.append(("conflict", (ours, base, theirs)))
                state = "NORMAL"
            else:
                theirs.append(line)

    if state != "NORMAL" or conflict_count == 0:
        return None
    if plain_buf:
        segments.append(("plain", plain_buf))

    out_parts: list[str] = []
    for seg_idx, (seg_kind, payload) in enumerate(segments):
        if seg_kind == "plain":
            out_parts.extend(payload)  # type: ignore[arg-type]
            continue
        ours_lines, base_lines, theirs_lines = payload  # type: ignore[misc]
        if not any(ln.strip() for ln in ours_lines) or not any(ln.strip() for ln in theirs_lines):
            # One side empty indicates a delete/modify conflict, never pure additive.
            return None
        if base_lines is not None:
            ours_norm_set = {re.sub(r"\s+", " ", ln.strip().rstrip(",")) for ln in ours_lines if ln.strip()}
            theirs_norm_set = {re.sub(r"\s+", " ", ln.strip().rstrip(",")) for ln in theirs_lines if ln.strip()}
            for bln in base_lines:
                bn = re.sub(r"\s+", " ", bln.strip().rstrip(","))
                if bn and (bn not in ours_norm_set or bn not in theirs_norm_set):
                    return None

        next_code_char = ""
        for nxt_kind, nxt_payload in segments[seg_idx + 1:]:
            if nxt_kind != "plain":
                next_code_char = "x"
                break
            next_code_char = _first_next_code_char(nxt_payload, suffix)  # type: ignore[arg-type]
            if next_code_char:
                break
        followed_by_more = bool(next_code_char and next_code_char not in "]}),;")

        direct = _merge_single_additive_hunk(
            ours_lines,
            theirs_lines,
            suffix,
            "".join(out_parts),
            followed_by_more=followed_by_more,
        )
        if direct is not None:
            out_parts.extend(direct)
            continue

        # Git frequently coalesces two nearby additive insertions separated by shared unchanged
        # lines into a single conflict block (e.g. an import + array entry in `*.module.ts`).
        # Split on identical shared anchor lines when every differing sub-hunk is a two-sided
        # `replace` of pure additive entries.
        opcodes = difflib.SequenceMatcher(None, ours_lines, theirs_lines, autojunk=False).get_opcodes()
        has_equal_anchor = any(tag == "equal" and any(ln.strip() for ln in ours_lines[i1:i2]) for tag, i1, i2, _, _ in opcodes)
        if not has_equal_anchor or any(tag in ("delete", "insert") for tag, *_ in opcodes):
            return None

        sub_out: list[str] = []
        running_prefix = "".join(out_parts)
        for op_idx, (tag, i1, i2, j1, j2) in enumerate(opcodes):
            if tag == "equal":
                anchor_lines = ours_lines[i1:i2]
                sub_out.extend(anchor_lines)
                running_prefix += "".join(anchor_lines)
                continue
            sub_next_char = ""
            for _nt, ni1, ni2, _nj1, _nj2 in opcodes[op_idx + 1:]:
                if _nt == "equal":
                    sub_next_char = _first_next_code_char(ours_lines[ni1:ni2], suffix)
                    if sub_next_char:
                        break
            if not sub_next_char:
                sub_next_char = next_code_char
            sub_followed = bool(sub_next_char and sub_next_char not in "]}),;")
            merged_sub = _merge_single_additive_hunk(
                ours_lines[i1:i2],
                theirs_lines[j1:j2],
                suffix,
                running_prefix,
                followed_by_more=sub_followed,
            )
            if merged_sub is None:
                return None
            sub_out.extend(merged_sub)
            running_prefix += "".join(merged_sub)
        out_parts.extend(sub_out)

    return "".join(out_parts)


# Files with values that a repository script (`scripts/lib/ops/refresh-*-pin.mjs`) computes after each merge.
DERIVED_PIN_KEYS: dict[str, frozenset[str]] = {
    "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json":
        frozenset({"storeRegistryHash", "manifestDigest"}),
}
_CONFLICT_BLOCK_RE = re.compile(
    r"^<<<<<<< [^\n]*\n(?P<ours>.*?)(?:^\|\|\|\|\|\|\|[^\n]*\n(?P<base>.*?))?^=======\n(?P<theirs>.*?)^>>>>>>> [^\n]*\n?",
    re.M | re.S,
)
_PIN_LINE_RE = re.compile(r'\s*"(\w+)": "[0-9a-f]{64}",?')


def _resolve_derived_pin_text(text: str, keys: frozenset[str]) -> str | None:
    """Take the incoming side when each conflict holds only computed hash lines. The refresh script then
    writes the correct values. A side that holds the all-zero template hash wins on either side: a template
    has no refresh script (2026-12-25: A02-FX1 got the hash of develop back at each sync). Any other conflict
    returns None: an agent must read it."""
    blocks = list(_CONFLICT_BLOCK_RE.finditer(text))
    for block in blocks:
        sides = [_PIN_LINE_RE.fullmatch(line) for side in ("ours", "theirs")
                 for line in block[side].splitlines()]
        if not all(m and m[1] in keys for m in sides) or not block["ours"] or not block["theirs"]:
            return None
    side = "ours" if any(f'"{"0" * 64}"' in block["ours"] for block in blocks) else "theirs"
    return _CONFLICT_BLOCK_RE.sub(lambda m: m[side], text) if blocks else None


def resolve_additive_conflicts(
    worktree: Path,
    conflict_files: Iterable[str],
    additive_paths: Iterable[str],
) -> tuple[list[str], list[str]]:
    """Deterministically union-merge pure additive conflicts in files matching `additive_paths`.

    Returns `(resolved_files, unresolved_files)`. Every resolved file is syntax-validated via
    `guards.check_syntax()` and verified to have zero remaining conflict markers before being
    staged (when a git merge is in progress). Any non-additive or semantic conflict is left
    untouched in `unresolved_files` for LLM resolution.
    """
    from . import guards

    wt_root = Path(worktree).resolve()
    additive_list = tuple(str(p) for p in additive_paths if isinstance(p, str) and p.strip())
    resolved: list[str] = []
    unresolved: list[str] = []
    seen: set[str] = set()
    active_merge = merge_in_progress(wt_root)
    pinned = task_git(wt_root)

    for raw in conflict_files:
        rel = _path_text(str(raw or ""))
        if not rel or rel in seen:
            continue
        seen.add(rel)
        pin_keys = DERIVED_PIN_KEYS.get(rel)
        if not pin_keys and (not additive_list or not _matches_additive_path(rel, additive_list)):
            unresolved.append(rel)
            continue
        target = wt_root / rel
        if not target.is_file() or target.is_symlink() or not inside(wt_root, target):
            unresolved.append(rel)
            continue
        try:
            orig_bytes = target.read_bytes()
            orig_text = orig_bytes.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            unresolved.append(rel)
            continue

        candidate = _resolve_derived_pin_text(orig_text, pin_keys) if pin_keys else _resolve_additive_text(orig_text, target.suffix.lower())
        if candidate is None:
            unresolved.append(rel)
            continue

        def put(data: bytes) -> None:
            if not inside(wt_root, target):
                raise OSError(f"{rel} is outside the worktree")
            target.write_bytes(data)

        try:
            put(candidate.encode("utf-8"))
            syntax_err = guards.check_syntax(target)
            markers = has_conflict_markers(wt_root, [rel]) if (wt_root / ".git").exists() else (
                [rel] if (
                    re.search(r"^<<<<<<< ", candidate, re.M)
                    and re.search(r"^=======$", candidate, re.M)
                    and re.search(r"^>>>>>>> ", candidate, re.M)
                ) else []
            )
            if syntax_err or markers:
                put(orig_bytes)
                unresolved.append(rel)
                continue
            if active_merge:
                if pinned is not None:
                    add_proc = trusted_git(*pinned, wt_root, "add", "--", rel, check=False, result=True)
                else:
                    add_proc = subprocess.run(
                        ["git", *IDENTITY, *HOST_CONFIG, "-C", str(wt_root), "add", "--", rel],
                        capture_output=True, text=True, stdin=subprocess.DEVNULL, env=task_env(wt_root),
                    )
                if add_proc.returncode != 0:
                    put(orig_bytes)
                    unresolved.append(rel)
                    continue
            resolved.append(rel)
        except OSError:
            try:
                put(orig_bytes)
            except OSError:
                pass
            unresolved.append(rel)

    return resolved, unresolved


def squash_merge_tree(repo: Path, base: str, branch: str, tmp: Path) -> str:
    """Squash-merge `branch` onto `base` in a fresh detached worktree at `tmp`.

    Returns the tree of the combined result. Raises GitError on a conflict."""
    remove_worktree(repo, tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "-q", "--detach", str(tmp), base)
    merged = subprocess.run(["git", *IDENTITY, *HOST_CONFIG, "-C", str(tmp), "merge", "-q", "--squash", branch],
                            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=task_env(tmp))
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


def _holds_files(path: Path) -> bool:
    return path.is_dir() and any(p.name != ".git" for p in path.iterdir())


def _work_is_saved(path: Path) -> bool:
    """Save the work before a removal. False when files are there and no trusted record can hold them.

    A repository inside the worktree is only a link in the saved commit, so its files are not saved."""
    if not _holds_files(path):
        return True
    if task_git(path) is None or head(path, "HEAD") is None:
        return False
    ref = save_work(path, "removed worktree")
    return ref is None or not any(row.startswith("160000 ") for row in git(path, "ls-tree", "-r", "-z", ref).split("\0"))


def remove_worktree(repo: Path, path: Path) -> bool:
    """Save the work, then remove the worktree. False: JBI cannot save the files, so the folder stays."""
    _REPOSITORIES.pop(path.resolve(), None)             # it is a task worktree now, also when a run had it as its target
    know_repository(repo)
    if not _work_is_saved(path):
        print(f"[jbi.worktrees] kept {path}: its files cannot be saved in {repo}", file=sys.stderr, flush=True)
        return False
    _tell_lost(path, git(path, "ls-files", "-c", "-o", "-z", "--", ".", ":(exclude)*node_modules/*", check=False).split("\0"))
    unpin_git_metadata(path)
    if path.exists():
        git(repo, "worktree", "remove", "--force", str(path), check=False)
    git(repo, "worktree", "prune", check=False)
    return True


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
    know_repository(repo)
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
                capture_output=True, stdin=subprocess.DEVNULL, env=task_env(wt_root),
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
                             capture_output=True, stdin=subprocess.DEVNULL, env=task_env(wt_root))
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
                                    capture_output=True, stdin=subprocess.DEVNULL, env=task_env(wt_root))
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


WORKSPACE_LIB_PACKAGES: frozenset[str] = frozenset({
    "tg-contracts",
    "tg-module-spec",
    "tg-ui",
})
_TSC_BUILD_CONFIG_RE = re.compile(r"\btsc\s+-p\s+([A-Za-z0-9_.\-]+)")


def _package_tsconfig_build_files(pkg_dir: Path) -> list[str]:
    """Return safe relative `tsconfig*.json` files built into `dist/` for `pkg_dir`."""
    configs: list[str] = []
    if (pkg_dir / "tsconfig.build.json").is_file():
        configs.append("tsconfig.build.json")
    pkg_json = pkg_dir / "package.json"
    if pkg_json.is_file():
        try:
            data = json.loads(pkg_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        scripts = data.get("scripts") if isinstance(data, dict) else None
        if isinstance(scripts, dict):
            for name, cmd in sorted(scripts.items()):
                if not isinstance(name, str) or not isinstance(cmd, str):
                    continue
                if name != "build" and not name.startswith("build:"):
                    continue
                for m in _TSC_BUILD_CONFIG_RE.finditer(cmd):
                    cfg = m.group(1)
                    if "/" in cfg or "\\" in cfg or ".." in cfg:
                        continue
                    if (pkg_dir / cfg).is_file() and cfg not in configs:
                        configs.append(cfg)
    return configs


def refresh_linked_workspace_dists(worktree: Path, *, timeout: int = 120,
                                   source_root: Path | None = None,
                                   only_packages: Iterable[str] | None = None,
                                   force: bool = False,
                                   log: Callable[[str], None] = lambda _line: None) -> list[str]:
    """Rebuild gitignored `<pkg>/dist` folders in `worktree` when `<pkg>/src` outpaces linked `dist`.

    `tsc` runs only from `source_root` (the deps source root); without one nothing rebuilds."""
    rebuilt: list[str] = []
    wt_root = Path(worktree).resolve()
    if not wt_root.is_dir() or not (wt_root / ".git").exists():
        return rebuilt
    skip = {".git", "node_modules", "worktrees", ".jbi"}
    allow_pkgs = {str(p).strip().strip("/") for p in only_packages if str(p).strip()} if only_packages is not None else None
    for pkg_dir in sorted(wt_root.iterdir()):
        if pkg_dir.name in skip or pkg_dir.name.startswith("."):
            continue
        if allow_pkgs is not None and pkg_dir.name not in allow_pkgs:
            continue
        if not pkg_dir.is_dir() or pkg_dir.is_symlink():
            continue
        tsconfigs = _package_tsconfig_build_files(pkg_dir)
        has_build_cfg = "tsconfig.build.json" in tsconfigs and (pkg_dir / "src").is_dir()
        if not has_build_cfg and not (allow_pkgs is not None and tsconfigs):
            continue
        chk = subprocess.run(
            ["git", *HOST_CONFIG, "-C", str(wt_root), "check-ignore", "-q", f"{pkg_dir.name}/dist/"],
            capture_output=True, stdin=subprocess.DEVNULL, env=task_env(wt_root),
        )
        if chk.returncode != 0:
            continue
        sig = _package_src_signature(pkg_dir)
        dist_dir = pkg_dir / "dist"
        sig_file = dist_dir / ".jbi-src-sig"
        if not force and sig_file.is_file():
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
        run_configs = ["tsconfig.build.json"] if has_build_cfg else tsconfigs
        all_ok = True
        for cfg in run_configs:
            try:
                proc = tool_fence.run([tsc_bin, "-p", cfg], wt_root, cwd=pkg_dir, timeout=timeout, env=host_tool_env(),
                                      source_root=source_root)
            except (tool_fence.FenceError, FileNotFoundError) as error:
                log(f"{pkg_dir.name}/dist is not built: tsc did not run: {error}")
                all_ok = False
                break
            if proc.returncode != 0:
                all_ok = False
                break
        if all_ok and dist_dir.is_dir():
            try:
                (dist_dir / ".jbi-linked-deps").write_text("", encoding="utf-8")
                sig_file.write_text(sig + "\n", encoding="utf-8")
            except OSError:
                pass
            rebuilt.append(f"{pkg_dir.name}/dist")
    return rebuilt


def rebuild_changed_workspace_dists(
    worktree: Path,
    before_sha: str,
    after_sha: str,
    *,
    source_root: Path | None = None,
    timeout: int = 120,
    log: Callable[[str], None] = lambda _line: None,
) -> list[str]:
    """Inspect `git diff --name-only <before_sha>..<after_sha>` and rebuild changed workspace library `dist/` dirs.

    Covers `tg-contracts/`, `tg-module-spec/`, `tg-ui/`, and any package with a `dist/`
    TypeScript build configuration detected by `refresh_linked_workspace_dists`.
    """
    wt_root = Path(worktree).resolve()
    if not before_sha or not after_sha or before_sha == after_sha:
        return []
    if not wt_root.is_dir() or not (wt_root / ".git").exists():
        return []
    diff_out = git(wt_root, "diff", "--name-only", f"{before_sha}..{after_sha}", check=False)
    changed_paths = [p.strip() for p in diff_out.splitlines() if p.strip()]
    if not changed_paths:
        return []
    changed_pkgs = sorted({p.split("/", 1)[0] for p in changed_paths if "/" in p})
    target_pkgs: list[str] = []
    for pkg in changed_pkgs:
        pkg_dir = wt_root / pkg
        if not pkg_dir.is_dir() or pkg_dir.is_symlink():
            continue
        if pkg in WORKSPACE_LIB_PACKAGES or _package_tsconfig_build_files(pkg_dir):
            target_pkgs.append(pkg)
    if not target_pkgs:
        return []
    return refresh_linked_workspace_dists(
        wt_root,
        timeout=timeout,
        source_root=source_root,
        only_packages=target_pkgs,
        force=True,
        log=log,
    )


def _find_broken_linked_node_modules(worktree: Path, repo: Path | None) -> list[Path]:
    """Return gitignored linked `node_modules` dirs in `worktree` with broken symlinks or missing links."""
    wt_root = Path(worktree).resolve()
    broken: list[Path] = []
    skip_dirs = {".git", "worktrees", ".next", "dist", "build", "coverage", ".turbo", "__pycache__"}
    seen: set[Path] = set()

    for base, dirs, files in os.walk(wt_root, followlinks=False):
        rel_base = Path(base).relative_to(wt_root)
        depth = len(rel_base.parts)
        if "node_modules" in files:
            nm_file = Path(base) / "node_modules"
            if nm_file.is_symlink() and not nm_file.exists() and nm_file not in seen:
                seen.add(nm_file)
                broken.append(nm_file)
        if "node_modules" in dirs:
            nm = Path(base) / "node_modules"
            dirs.remove("node_modules")
            is_broken = False
            if nm.is_symlink():
                is_broken = not nm.exists()
            elif (nm / ".jbi-linked-deps").is_file() or _is_stale_symlink_dir(nm):
                try:
                    for entry in os.scandir(nm):
                        if entry.is_symlink() and not os.path.exists(entry.path):
                            is_broken = True
                            break
                        if entry.name.startswith("@") and entry.is_dir(follow_symlinks=False):
                            for child in os.scandir(entry.path):
                                if child.is_symlink() and not os.path.exists(child.path):
                                    is_broken = True
                                    break
                            if is_broken:
                                break
                except OSError:
                    is_broken = True
            if is_broken and nm not in seen:
                seen.add(nm)
                broken.append(nm)
        if depth >= 3:
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]

    if repo is not None:
        src_root = deps_source_root(repo)
        if src_root != wt_root and src_root.is_dir():
            for base, dirs, _files in os.walk(src_root, followlinks=False):
                rel_base = Path(base).relative_to(src_root)
                depth = len(rel_base.parts)
                if "node_modules" in dirs:
                    dirs.remove("node_modules")
                    dst = wt_root / rel_base / "node_modules" if depth > 0 else wt_root / "node_modules"
                    if dst.parent.is_dir() and not os.path.lexists(dst):
                        rel_nm = (rel_base / "node_modules" if depth > 0 else Path("node_modules")).as_posix() + "/"
                        chk = subprocess.run(
                            ["git", *HOST_CONFIG, "-C", str(wt_root), "check-ignore", "-q", rel_nm],
                            capture_output=True, stdin=subprocess.DEVNULL, env=task_env(wt_root),
                        )
                        if chk.returncode == 0 and dst not in seen:
                            seen.add(dst)
                            broken.append(dst)
                if depth >= 3:
                    dirs[:] = []
                    continue
                dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]

    return broken


def _check_service_endpoint(endpoint: int | tuple[str, int] | Path | str, *, timeout_s: float = 2.0) -> str | None:
    """Verify one TCP port or Unix socket answers cleanly. Returns None on success, else error string."""
    if isinstance(endpoint, Path) or (isinstance(endpoint, str) and not endpoint.isdigit()):
        sock_path = Path(endpoint)
        if not sock_path.exists():
            return f"service socket {sock_path} is missing"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        try:
            sock.connect(str(sock_path))
            return None
        except OSError as exc:
            return f"service socket {sock_path} did not answer ({exc})"
        finally:
            try:
                sock.close()
            except OSError:
                pass

    host = "127.0.0.1"
    label = ""
    if isinstance(endpoint, tuple) and len(endpoint) == 2:
        raw_host, raw_port = endpoint
        port = int(raw_port)
        raw_host_str = str(raw_host).strip()
        if raw_host_str in ("127.0.0.1", "localhost", "::1") or "." in raw_host_str or ":" in raw_host_str:
            host = raw_host_str
            label = f"{host}:{port}"
        else:
            label = f"{raw_host_str} (127.0.0.1:{port})"
    else:
        port = int(endpoint)
        label = f"127.0.0.1:{port}"

    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return None
    except OSError as exc:
        return f"service TCP port {label} did not answer ({exc})"


NOT_REPAIRED = "worktree .git invalid and auto-restore failed: "


def preflight_worktree(
    worktree: Path,
    repo: Path | None,
    service_ports: Iterable[int | tuple[str, int] | Path | str] = (),
    *,
    task: str | None = None,
    base: str | None = None,
    expected_head: str | None = None,
    port_timeout_s: float = 2.0,
    log: Callable[[str], None] = lambda _line: None,
) -> tuple[bool, list[str]]:
    """Run deterministic host environment readiness checks before launching an `implement` LLM turn.

    1. Verifies `.git` worktree validity (auto-restoring from `repo` when broken).
    2. Purges stale `*.tsbuildinfo` via `purge_tsbuildinfo()`.
    3. Verifies linked `node_modules` symlinks are not broken (re-running `link_ignored_deps()` on missing targets).
    4. Verifies active task service TCP ports / sockets answer cleanly before burning tokens.

    Returns `(True, notes)` when ready, or `(False, errors)` when environment readiness failed.
    """
    notes: list[str] = []
    errors: list[str] = []
    wt_root = Path(worktree).resolve()
    repo_root = Path(repo).resolve() if repo is not None else None

    # 1. Verify that the `.git` entry on the disk still leads to the record, and auto-restore if it is broken.
    git_ok = False
    if wt_root != repo_root:
        _REPOSITORIES.pop(wt_root, None)
    know_repository(repo_root)
    own = task_git(wt_root)
    entry = wt_root / ".git"            # without a record, only a repository of its own is right: a link leads outside
    alone = own is None and (repo_root in (None, wt_root) or (entry.is_dir() and not entry.is_symlink()))
    if wt_root.is_dir() and entry.exists() and (alone or (own is not None and _names_record(wt_root, own[0]))):
        chk_dir = subprocess.run(
            ["git", *HOST_CONFIG, "-C", str(wt_root), "rev-parse", "--git-dir"],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=task_env(wt_root),
        )
        if chk_dir.returncode == 0:
            chk_head = subprocess.run(
                ["git", *HOST_CONFIG, "-C", str(wt_root), "rev-parse", "--verify", "-q", "HEAD^{commit}"],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, env=task_env(wt_root),
            )
            git_ok = chk_head.returncode == 0 and bool(chk_head.stdout.strip())

    if not git_ok:
        unpin_git_metadata(wt_root)
        if repo_root is None or not (repo_root / ".git").exists():
            return False, [f"{NOT_REPAIRED}worktree {wt_root} has invalid .git metadata and no repository for restore"]
        task_id = task or wt_root.name
        restore_base = base or current_branch_or_none(repo_root) or MAIN
        restored = False
        restore_err = ""
        try:
            common_dir = _REPOSITORIES.get(repo_root)
            reg_dir = _record_in(common_dir, wt_root) if common_dir and wt_root != repo_root else None
            dot_git = wt_root / ".git"
            if reg_dir is None and _holds_files(wt_root):
                raise GitError("the repository has no record of this worktree, and the folder holds files. JBI keeps them")
            if os.path.lexists(dot_git):        # an agent can have work in it too
                aside = wt_root.parent.parent / "set-aside" / f"{wt_root.name}-{time.time_ns()}"
                aside.parent.mkdir(exist_ok=True)
                if dot_git.is_dir() and not dot_git.is_symlink():
                    dot_git.chmod(0o700)        # a read-only folder cannot move to another folder
                dot_git.rename(aside)
                log(f"moved the invalid .git entry to {aside}")
            if reg_dir is not None and _holds_files(wt_root):
                dot_git.write_text(f"gitdir: {reg_dir}\n", encoding="utf-8")
            else:                               # the folder is empty or missing
                if wt_root.exists():
                    wt_root.rmdir()
                git(repo_root, "worktree", "prune", check=False)
                restore_worktree(repo_root, task_id, restore_base, wt_root.parent, expected_head=expected_head)
            pin_git_metadata(wt_root, repo_root)
            restored = head(wt_root, "HEAD") is not None
        except Exception as exc:
            restore_err = str(exc)

        if not restored:
            return False, [f"{NOT_REPAIRED}{restore_err or 'unknown error'}"]
        notes.append("auto-restored broken worktree .git metadata")

    # 2. Purge stale *.tsbuildinfo files.
    purged = purge_tsbuildinfo(wt_root)
    if purged:
        notes.append(f"purged {len(purged)} tsbuildinfo file(s)")

    # 3. Verify linked node_modules symlinks are not broken; repair via link_ignored_deps.
    broken_nm = _find_broken_linked_node_modules(wt_root, repo_root)
    if broken_nm and repo_root is not None:
        repaired_targets = 0
        for nm in broken_nm:
            if os.path.lexists(nm):
                rel_nm = nm.relative_to(wt_root).as_posix() + "/"
                chk = subprocess.run(
                    ["git", *HOST_CONFIG, "-C", str(wt_root), "check-ignore", "-q", rel_nm],
                    capture_output=True, stdin=subprocess.DEVNULL, env=task_env(wt_root),
                )
                if chk.returncode == 0 and (nm.is_symlink() or (nm / ".jbi-linked-deps").is_file() or _is_stale_symlink_dir(nm)):
                    try:
                        if nm.is_symlink():
                            nm.unlink()
                        else:
                            shutil.rmtree(nm)
                        repaired_targets += 1
                    except OSError:
                        pass
            else:
                repaired_targets += 1
        relinked = link_ignored_deps(repo_root, wt_root)
        notes.append(f"repaired {repaired_targets} broken/missing node_modules dir(s) (relinked {len(relinked)})")

    if repo_root is not None:
        refreshed = refresh_linked_workspace_dists(wt_root, source_root=deps_source_root(repo_root), log=log)
        if refreshed:
            notes.append(f"refreshed linked workspace dist(s): {', '.join(refreshed)}")
            purge_tsbuildinfo(wt_root)

    # 4. Verify active task service TCP ports / sockets answer cleanly.
    ports_list = list(service_ports or ())
    for ep in ports_list:
        err = _check_service_endpoint(ep, timeout_s=port_timeout_s)
        if err:
            errors.append(err)
    if errors:
        return False, errors
    if ports_list:
        notes.append(f"verified {len(ports_list)} active service endpoint(s)")

    return True, notes


def prepare_worktree(worktree: Path, *, repo: Path | None = None, setup_commands: Iterable[str] = (),
                     cache_key: str | None = None, timeout: int = 300,
                     log: Callable[[str], None] = lambda _line: None) -> list[str]:
    """Purge stale `.tsbuildinfo` caches, link gitignored `node_modules`, and run `setup_commands`."""
    notes: list[str] = []
    if repo is not None:
        linked = link_ignored_deps(repo, worktree)
        if linked:
            notes.append(f"linked {len(linked)} node_modules dir(s)")
    refreshed = refresh_linked_workspace_dists(
        worktree, source_root=deps_source_root(repo) if repo is not None else None, log=log)
    if refreshed:
        notes.append(f"rebuilt {', '.join(refreshed)}")
    purged = purge_tsbuildinfo(worktree)
    if purged:
        notes.append(f"purged {len(purged)} tsbuildinfo file(s)")
    commands = [cmd.strip() for cmd in setup_commands if isinstance(cmd, str) and cmd.strip()]
    if not commands:
        return notes
    marker = worktree / ".jbi" / ".prepared-key"
    if cache_key and marker.is_file() and inside(worktree, marker):
        try:
            if marker.read_text(encoding="utf-8").strip() == cache_key:
                notes.append(f"setup cache hit ({cache_key[:12]})")
                return notes
        except OSError:
            pass
    for cmd in commands:
        proc = subprocess.run(cmd, shell=True, cwd=str(worktree), capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=timeout, preexec_fn=open_files.restore)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-400:]
            raise GitError(f"worktree setup command failed (rc={proc.returncode}): {cmd}: {detail}")
        notes.append(f"ran setup: {cmd}")
    if cache_key and inside(worktree, marker):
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
