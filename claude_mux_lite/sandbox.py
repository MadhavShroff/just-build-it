"""A Linux shell fence. Namespace mounts expose only authorized writable directories.

The fence needs `bwrap`. It allows no live shell fallback when the executable is absent.
Git refs and configuration remain read-only. The parent publishes a validated private commit.

Derived from the harness of the MIT-licensed research project.
The full notice is in licenses/RSWARM-MIT.txt.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

# HOME is default-deny inside every fence: `--tmpfs $HOME`, then only these toolchain paths
# come back read-only (2026-11-29 lock-down: agent bash read ~/*.env files and a production
# backend.env). This tuple is the module default. A run adds paths through the
# JBI_SANDBOX_HOME_ALLOW variable (colon list) or `sandbox.home_allow` in .jbi/services.json.
# A path that does not exist is skipped. A masked path never comes back.
DEFAULT_HOME_ALLOW: tuple[str, ...] = (
    ".nvm", ".cargo/bin", ".cargo/registry", ".cargo/git", ".rustup",
    ".local/bin", ".local/lib", ".local/share/uv",
    ".local/share/pnpm", ".local/go", ".yarn", ".npm", ".bun", "sdk", "go",
    ".cache/ms-playwright", ".cache/node-gyp", ".cache/pip",
    # corepack keeps the pinned yarn and pnpm releases here. Without it `corepack yarn`
    # tries a download, and the fence has no network (fix1 F3).
    ".cache/node/corepack",
)
HOME_ALLOW_ENV = "JBI_SANDBOX_HOME_ALLOW"
# A runtime socket directory gives a host-side escape: the user systemd bus starts host
# units, docker.sock starts containers, an ssh agent signs as the user. Every fence hides
# the whole of /run (and /var/run, a symlink to it on this host) with a tmpfs. These
# entries alone come back, read-only, because they hold plain files and no socket.
RUN_KEEP: tuple[str, ...] = ("/run/systemd/resolve",)
# Daemon sockets outside /run on some hosts. Each one is masked by its REAL path with
# /dev/null, after the /run tmpfs, so a socket that a symlink moves elsewhere is hidden too.
DAEMON_SOCKETS: tuple[str, ...] = (
    "/run/docker.sock", "/var/run/docker.sock",
    "/run/containerd/containerd.sock", "/run/containerd/containerd.sock.ttrpc",
    "/run/podman/podman.sock", "/run/crio/crio.sock", "/run/buildkit/buildkitd.sock",
    "/var/lib/docker.sock", "/run/snapd.socket", "/run/snapd-snap.socket",
)
# Where the service sockets of one lease appear inside a fence (see jbi.services).
SERVICES_MOUNT = "/run/jbi-services"

# Host credential and control-plane directories masked with empty tmpfs inside bwrap
# before any authorized worktree leaf is mounted on top. With HOME default-deny these
# masks are defence in depth: they still hide a credential directory that an allowlist
# entry would otherwise expose.
MASKED_HOME_DIRS: tuple[str, ...] = (
    ".ssh",
    ".claude",
    ".just-build-it",
    ".aws",
    ".gnupg",
    ".config/gh",
    ".tangram-dev",
    ".gemini",
    ".codex",
    # The fleet gateway token and every other provider key (2026-11-28 review).
    ".secrets",
)


def is_credential(rel: str) -> bool:
    """True for a file that no saved copy may hold: by its name, or inside a folder that the fence masks."""
    path = f"/{rel.lower().strip('/')}/"
    return not path.endswith((".example/", ".sample/", ".template/")) and (any(f"/{folder}/" in path for folder in MASKED_HOME_DIRS)
            or any(part.startswith(".env") or part.endswith((".pem", ".key")) for part in path.split("/")))


def _home() -> Path:
    return Path(os.environ.get("HOME") or Path.home())


def secret_mask_args(home: Path | None = None) -> list[str]:
    """Return bwrap --tmpfs arguments that hide sensitive directories under HOME."""
    base = home if home is not None else _home()
    args: list[str] = []
    for rel in MASKED_HOME_DIRS:
        target = base / rel
        if target.is_dir():
            args += ["--tmpfs", str(target)]
    return args


def _clean_relative(entry: str) -> str | None:
    """A safe HOME-relative path, or None. Absolute paths and parent steps are refused."""
    text = str(entry).strip().strip("/")
    parts = [p for p in text.split("/") if p and p != "."]
    if not parts or str(entry).strip().startswith("/") or any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def _under_mask(rel: str) -> bool:
    return any(rel == m or rel.startswith(m + "/") for m in MASKED_HOME_DIRS)


def home_allow_list(extra: Iterable[str] | None = None,
                    environ: dict[str, str] | None = None) -> tuple[str, ...]:
    """The HOME-relative paths that a fence binds back read-only.

    The list is the module default, then JBI_SANDBOX_HOME_ALLOW, then `extra` (the run
    configuration). An unsafe entry, or an entry at or under a masked directory, is dropped."""
    env = os.environ if environ is None else environ
    raw = list(DEFAULT_HOME_ALLOW) + [p for p in (env.get(HOME_ALLOW_ENV) or "").split(":") if p]
    raw += list(extra or ())
    out: list[str] = []
    for entry in raw:
        rel = _clean_relative(entry)
        if rel and not _under_mask(rel) and rel not in out:
            out.append(rel)
    return tuple(out)


def home_fence_args(home: Path | None = None, allow: Iterable[str] | None = None) -> list[str]:
    """Default-deny HOME: an empty tmpfs, the allowlist read-only, then the secret masks.

    The masks come after the allowlist, so an allowed parent never exposes a masked child."""
    base = home if home is not None else _home()
    entries = home_allow_list() if allow is None else tuple(allow)
    args = ["--tmpfs", str(base)]
    for rel in entries:
        clean = _clean_relative(rel)
        if not clean or _under_mask(clean):
            continue
        source = base / clean
        if os.path.lexists(source) and (source.is_dir() or source.is_file()):
            args += ["--ro-bind", str(source), str(source)]
    return args + secret_mask_args(base)


def runtime_fence_args() -> list[str]:
    """Hide every runtime socket: an empty /run, a read-only keep list, daemon sockets masked.

    /var/run is a symlink to /run on most hosts. A host where it is a real directory gets
    its own tmpfs. Each daemon socket that exists is masked by its real path."""
    args = ["--tmpfs", "/run"]
    for keep in RUN_KEEP:
        if os.path.isdir(keep):
            args += ["--ro-bind", keep, keep]
    if os.path.isdir("/var/run") and not os.path.islink("/var/run"):
        args += ["--tmpfs", "/var/run"]
    # The daemon socket masks are NOT here: `socket_mask_args` applies them after every
    # bind, so no later bind of a parent directory can re-open one (fix1 F1c).
    return args


def _masked_absolute(path: str, home: Path) -> bool:
    """True when `path` sits under a masked HOME directory."""
    try:
        rel = Path(path).relative_to(home).as_posix()
    except ValueError:
        return False
    return any(rel == m or rel.startswith(m + "/") for m in MASKED_HOME_DIRS)


# ---- dependency binds (fix1 F1) ----------------------------------------------------------
#
# The HOST is the only source of a dependency bind. `jbi.worktrees.link_ignored_deps` writes
# one record for each worktree in a host directory that no fence can write (under the JBI
# state, which every fence masks). A `.jbi-linked-deps` marker in a worktree grants nothing.
# Each bind target must sit under the deps source root, by realpath, and is checked again
# when a fence reads the record.

DEPS_RECORD_ENV = "JBI_DEPS_RECORD_DIR"
# Never a bind target, and never a deps source root: an allowlist under the source root
# applies first, and these prefixes are a second check.
FORBIDDEN_BIND_ROOTS: tuple[str, ...] = ("/run", "/var/run", "/proc", "/sys", "/dev", "/etc", "/boot", "/root")


def deps_record_dir() -> Path:
    raw = os.environ.get(DEPS_RECORD_ENV, "").strip()
    if raw:
        return Path(raw)
    jbi_home = os.environ.get("JBI_HOME", "").strip()
    return (Path(jbi_home) if jbi_home else _home() / ".just-build-it") / "deps-binds"


def _record_path(workdir: Path) -> Path:
    import hashlib
    real = os.path.realpath(workdir)
    return deps_record_dir() / (hashlib.sha256(real.encode("utf-8", "surrogateescape")).hexdigest()[:32] + ".json")


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _has_env_entry(directory: str) -> bool:
    try:
        return any(e.name.startswith(".env") for e in os.scandir(directory))
    except OSError:
        return True


def safe_source_root(source: Path | str, home: Path | None = None) -> str | None:
    """The realpath of a deps source root, or None when it may not serve binds."""
    base = os.path.realpath(home if home is not None else _home())
    real = os.path.realpath(source)
    if real in ("/", base) or not os.path.isdir(real):
        return None
    if any(_under(real, f) for f in FORBIDDEN_BIND_ROOTS) or _masked_absolute(real, Path(base)):
        return None
    return real


def bind_target_allowed(target: str, source_root: str, home: Path | None = None) -> bool:
    """True when one bind target is a real directory strictly under the deps source root,
    is no `.env*` path, holds no `.env*` entry at its top level, and is no forbidden path."""
    base = os.path.realpath(home if home is not None else _home())
    real = os.path.realpath(target)
    if real != target or not os.path.isdir(real) or real == source_root:
        return False
    if not _under(real, source_root) or real == base:
        return False
    if any(part.startswith(".env") for part in Path(real).parts):
        return False
    if any(_under(real, f) for f in FORBIDDEN_BIND_ROOTS) or _masked_absolute(real, Path(base)):
        return False
    return not _has_env_entry(real)


def compute_dependency_binds(link_dirs: Iterable[Path], source_root: str,
                             home: Path | None = None) -> list[str]:
    """The bind targets for the symlinks that the HOST made in `link_dirs`.

    Each symlink target needs a bind: the nearest `node_modules` ancestor of its real
    path, else its directory. A scoped package directory (`@scope`) is followed one level.
    Every target is checked with `bind_target_allowed`; a refused target gives no bind."""
    dests: set[str] = set()

    def add(link: str) -> None:
        real = os.path.realpath(link)
        if not os.path.exists(real):
            return
        path = Path(real)
        dest = next((a for a in [path, *path.parents] if a.name == "node_modules"), None)
        if dest is None:
            dest = path if path.is_dir() else path.parent
        if bind_target_allowed(str(dest), source_root, home):
            dests.add(str(dest))

    for directory in link_dirs:
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            if not entry.is_symlink():
                continue
            add(entry.path)
            if entry.name.startswith("@") and os.path.isdir(entry.path):
                try:
                    for child in os.scandir(entry.path):
                        if child.is_symlink():
                            add(child.path)
                except OSError:
                    pass
    return sorted(d for d in dests if not any(d != o and d.startswith(o + os.sep) for o in dests))


def write_deps_record(workdir: Path, source_root: Path | str, marker_dirs: Iterable[str]) -> Path | None:
    """HOST side only: record the marker dirs and bind roots that the linker made for
    `workdir`. The record lives outside the worktree; a record dir inside it is refused."""
    import json
    root = os.path.realpath(workdir)
    source = safe_source_root(source_root)
    record_dir = deps_record_dir()
    if source is None or _under(os.path.realpath(record_dir), root):
        return None
    rels = sorted({str(r) for r in marker_dirs})
    binds = compute_dependency_binds([Path(root) / r for r in rels], source)
    record_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(record_dir, 0o700)
    path = _record_path(Path(root))
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"worktree": root, "source_root": source, "marker_dirs": rels,
                               "binds": binds}), encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_deps_record(workdir: Path) -> dict | None:
    """The host record of `workdir`, or None. A record for another worktree is ignored."""
    import json
    try:
        doc = json.loads(_record_path(workdir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("worktree") != os.path.realpath(workdir):
        return None
    return doc


def dependency_bind_args(workdir: Path, home: Path | None = None, *, record_of: Path | None = None) -> list[str]:
    """Read-only binds for the dependency trees that the HOST linked into `workdir`.

    The binds come only from the host record of `record_of` (default `workdir`). Each one
    is checked again against the source root of that record. A `.jbi-linked-deps` marker
    or a symlink that the agent made gives no bind."""
    doc = read_deps_record(record_of if record_of is not None else workdir)
    if doc is None:
        return []
    source = safe_source_root(str(doc.get("source_root") or ""), home)
    if source is None or source != doc.get("source_root"):
        return []
    args: list[str] = []
    for dest in doc.get("binds") or []:
        if isinstance(dest, str) and bind_target_allowed(dest, source, home):
            args += ["--ro-bind", dest, dest]
    return args


def socket_mask_args(keep: Iterable[Path | str] = (), home: Path | None = None,
                     visible: Iterable[str] = ()) -> list[str]:
    """Mask every daemon socket that a fence can still see, by its real path (fix1 F1c, F7).

    The list is the fixed DAEMON_SOCKETS and every listening unix socket in /proc/net/unix
    that lies outside the hidden roots (/run, /tmp, HOME), plus each one under a re-exposed
    path (`visible`: RUN_KEEP and the HOME, dependency and Git binds). A socket under `keep`
    (the granted service sockets, the worktree, scratch) stays. These args go LAST."""
    base = os.path.realpath(home if home is not None else _home())
    keeps = [os.path.realpath(k) for k in keep]
    shown = [os.path.realpath(v) for v in (*RUN_KEEP, *visible) if os.path.realpath(v) != "/"]
    forced = {os.path.realpath(c) for c in DAEMON_SOCKETS}
    found: list[str] = sorted(forced)
    try:
        with open("/proc/net/unix", encoding="utf-8", errors="replace") as fh:
            next(fh, None)
            for line in fh:
                parts = line.split()
                if len(parts) >= 8 and parts[7].startswith("/"):
                    found.append(os.path.realpath(parts[7]))
    except OSError:
        pass
    args: list[str] = []
    seen: set[str] = set()
    import stat as _stat
    for real in found:
        if real in seen or any(_under(real, k) for k in keeps):
            continue
        seen.add(real)
        hidden = any(_under(real, h) for h in ("/run", "/var/run", "/tmp", base, "/proc", "/dev"))
        if hidden and real not in forced and not any(_under(real, v) for v in shown):
            continue
        try:
            if not _stat.S_ISSOCK(os.stat(real).st_mode):
                continue
        except OSError:
            continue
        args += ["--ro-bind", "/dev/null", real]
    return args


def _bound_paths(argv: list[str]) -> list[str]:
    out = []
    for i, a in enumerate(argv):
        if a in ("--ro-bind", "--bind") and i + 2 < len(argv):
            out.append(argv[i + 2])
    return out


def services_bind_args(services_dir: Path | None) -> list[str]:
    """Bind one lease's service sockets and the JBI helper into a fence, both read-only."""
    if services_dir is None:
        return []
    return ["--ro-bind", str(services_dir), SERVICES_MOUNT, "--ro-bind", str(SVC_BIN_DIR), SVC_BIN_MOUNT]


# The helper `jbi-svc-port` starts loopback forwarders inside a fence (see jbi.services).
SVC_BIN_DIR = Path(__file__).resolve().parent / "svcbin"
SVC_BIN_MOUNT = "/run/jbi-bin"
SVC_HELPER = SVC_BIN_MOUNT + "/jbi-svc-port"
# The command a fence runs before the caller's command when a lease is bound. It starts
# one forwarder for each granted service, so 127.0.0.1:<port> reaches that service.
# A failed forwarder start prints its reason and never blocks the command.
# It then exports the lease env names (JBI_SVC_* and each service's export map).
SVC_PRELUDE = (f"/usr/bin/python3 -I {SVC_HELPER} --all --quiet\n"
               f"eval \"$(/usr/bin/python3 -I {SVC_HELPER} --exports)\"\n")


GIT_OBJECTS_MOUNT = "/run/jbi-git-objects"


# The Git folder and the shared folder of each task worktree. JBI writes them here, and a session gets them in its spec.
GIT_RECORD: dict[Path, tuple[Path, Path]] = {}


def adopt_git_record(spec: dict) -> None:
    """Take the Git record of the worktree from the spec that JBI wrote. An older spec has none."""
    if own := spec.get("git_record"):
        GIT_RECORD[Path(os.path.realpath(spec["workdir"]))] = (Path(own[0]), Path(own[1]))


def _registered_git_dirs(worktree: Path) -> list[Path]:
    """The Git folder of a linked worktree and its repository, or [] when Git did not register this worktree there.

    An agent can write the `.git` file. A name in it is no proof: the fence showed each host folder that it named
    (2026-12-31). The record that `git worktree add` writes in the repository must point back to this worktree."""
    if worktree in GIT_RECORD:
        return list(GIT_RECORD[worktree]) if len(set(GIT_RECORD[worktree])) > 1 else []
    entry = worktree / ".git"
    try:
        text = entry.read_text(encoding="utf-8", errors="replace").strip() if entry.is_file() else ""
        if not text.startswith("gitdir:"):
            return []
        own = Path(os.path.realpath(worktree / text.split(":", 1)[1].strip()))
        back = os.path.realpath(own / (own / "gitdir").read_text(encoding="utf-8").strip())     # git also writes a relative path
        common = Path(os.path.realpath(own / (own / "commondir").read_text(encoding="utf-8").strip()))
    except (OSError, ValueError):
        return []
    # The agent can make a record of its own in the worktree, so a record there is no proof.
    if own.is_relative_to(worktree) or back != str(entry) or own.parent != common / "worktrees" or not (common / "objects").is_dir():
        return []
    return [own, common]


def acceptance_argv(command: str, workdir: Path, *,
                    bwrap_path: str | None = None, services_dir: Path | None = None,
                    home_allow: Iterable[str] | None = None, cwd: Path | None = None,
                    read_only: Iterable[str] = (), git_objects: Path | None = None,
                    lock_git_file: bool = False) -> list[str]:
    """Wrap one acceptance command, or one host tool (`jbi.tool_fence`), in the same fence as agent bash.

    The fence unshares every namespace, the network included: only the sockets of the
    granted services (`services_dir`) are reachable, through 127.0.0.1 forwarders that
    start before the command. HOME is default-deny, /run is empty, and the host
    filesystem outside the worktree, its Git storage and /tmp stays read-only.
    """
    exe = bwrap_path or shutil.which("bwrap")
    resolved = workdir.resolve()
    if not exe:
        raise SandboxError("bwrap is required for an acceptance command")
    allow = home_allow_list(home_allow)
    argv = [
        exe, "--unshare-all", "--die-with-parent", "--new-session",
        "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
        "--tmpfs", "/tmp",
        *runtime_fence_args(),
        *home_fence_args(allow=allow),
        *dependency_bind_args(resolved),
        *(a for p in read_only for a in ("--ro-bind", str(p), str(p))),
        "--bind", str(resolved), str(resolved),
    ]
    storage = _registered_git_dirs(resolved)
    for folder in storage:
        argv += ["--ro-bind", str(folder), str(folder)]
    if git_objects is not None and storage:
        # git writes its new objects into the scratch folder and reads the old ones from a second, read-only mount.
        objects = storage[-1] / "objects"
        (git_objects / "info").mkdir(parents=True, exist_ok=True)
        (git_objects / "info" / "alternates").write_text(GIT_OBJECTS_MOUNT + "\n", encoding="utf-8")
        argv += ["--ro-bind", str(objects), GIT_OBJECTS_MOUNT, "--bind", str(git_objects), str(objects)]
    if lock_git_file and (resolved / ".git").exists():
        argv += ["--ro-bind", str(resolved / ".git"), str(resolved / ".git")]
    prelude = ""
    if services_dir is not None:
        argv += services_bind_args(services_dir)
        argv += ["--setenv", "JBI_SERVICES_DIR", SERVICES_MOUNT,
                 "--setenv", "PATH", SVC_BIN_MOUNT + ":" + os.environ.get("PATH", "/usr/bin:/bin")]
        prelude = SVC_PRELUDE
    keep = [resolved] + ([services_dir] if services_dir is not None else [])
    argv += socket_mask_args(keep, visible=[p for p in _bound_paths(argv) if p not in map(str, keep)])
    argv += ["--chdir", str(cwd or resolved), "--", "bash", "-c", prelude + command]
    return argv


def discover_git(workdir: Path) -> tuple[Path, Path]:
    """Return (git_dir, common_dir) by reading the `.git` entry. No Git program runs.

    Call this before an agent runs. The agent can rewrite the `.git` file afterward."""
    entry = Path(os.path.realpath(workdir)) / ".git"
    if entry.parent in GIT_RECORD:
        return GIT_RECORD[entry.parent]
    if entry.is_dir():
        return entry, entry
    text = entry.read_text(encoding="utf-8").strip()
    if not text.startswith("gitdir:"):
        raise SandboxError("the .git entry is not a gitdir file")
    git_dir = Path(os.path.realpath(entry.parent / text.split(":", 1)[1].strip()))
    common = git_dir
    pointer = git_dir / "commondir"
    if pointer.is_file():
        common = Path(os.path.realpath(git_dir / pointer.read_text(encoding="utf-8").strip()))
    return git_dir, common


class SandboxError(RuntimeError):
    """The required operating-system fence cannot run."""


class LinuxSandbox:
    """Expose the worktree, one private Git repository and an own scratch directory."""

    def __init__(self, workdir: Path, *, executable: str | None = None, scratch: Path | None = None,
                 git_dir: Path | None = None, common_dir: Path | None = None,
                 private_git: bool = False, real_common_dir: Path | None = None,
                 services_dir: Path | None = None, home_allow: Iterable[str] | None = None):
        self.workdir = workdir.resolve()
        self.executable = executable or shutil.which("bwrap")
        self.scratch = scratch
        self.root: Path | None = None
        self.git_dir, self.common_dir = git_dir, common_dir
        self.private_git = private_git
        self.real_common_dir = real_common_dir
        self.no_hooks: Path | None = None
        # A granted services lease (jbi.services): its sockets and the forwarder helper.
        self.services_dir = Path(services_dir) if services_dir else None
        self.home_allow = home_allow_list(home_allow)
        if not self.executable:
            raise SandboxError("bwrap is required for live bash dispatch")
        if not (self.workdir / ".git").exists():
            raise SandboxError("bash dispatch needs a git worktree")

    def __enter__(self) -> "LinuxSandbox":
        if self.root is not None:
            return self
        scratch_root = self.scratch.parent if self.scratch else None
        if scratch_root is not None:
            scratch_root.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="jbi-lite-sandbox-", dir=scratch_root))
        if self.git_dir is None or self.common_dir is None:
            self.git_dir, self.common_dir = discover_git(self.workdir)
        scratch = Path(self.scratch) if self.scratch else self.root / "scratch"
        scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(scratch, 0o700)
        self.scratch = scratch
        self.no_hooks = self.root / "no-hooks"
        self.no_hooks.mkdir(mode=0o700)
        return self

    def __exit__(self, *_: object) -> None:
        if self.scratch:
            subprocess.run(["chmod", "--recursive", "u+w", str(self.scratch)], capture_output=True)
        if self.root is not None:
            shutil.rmtree(self.root, ignore_errors=True)
        self.root = None

    # ---- Git storage mounts ----------------------------------------------------------------

    @staticmethod
    def _ro(path: Path) -> list[str]:
        return ["--ro-bind", str(path), str(path)]

    def git_mounts(self) -> list[str]:
        """Make all Git storage read-only. The parent uses no pointer controlled by the shell."""
        git_dir, common = self.git_dir, self.common_dir
        assert git_dir is not None and common is not None
        args = (["--bind", str(common), str(common)] if self.private_git else self._ro(common))
        if git_dir != common:
            args += (["--bind", str(git_dir), str(git_dir)] if self.private_git else self._ro(git_dir))
        entry = self.workdir / ".git"
        if entry.is_file():
            args += self._ro(entry)
        if self.private_git and self.real_common_dir is not None:
            args += self._ro(Path(self.real_common_dir))
        return args

    def argv(self, command: str) -> list[str]:
        """Wrap one shell in a read-only root, a private /tmp and the authorized writable leaves.

        Git ignores user and system config (`GIT_CONFIG_GLOBAL=/dev/null`, `GIT_CONFIG_NOSYSTEM=1`),
        so a host `diff.external` setting never runs while `git diff` keeps the built-in diff."""
        if self.root is None:
            raise SandboxError("the sandbox must be entered before bash dispatch")
        # Order matters: the HOME tmpfs and the /run tmpfs come first, so the worktree, Git
        # storage and scratch binds that follow stay visible even when they live under HOME.
        argv = [self.executable, "--unshare-all", "--die-with-parent", "--new-session",
                "--clearenv", "--setenv", "PATH", os.environ.get("PATH", "/usr/bin:/bin"),
                "--setenv", "HOME", os.environ.get("HOME", str(self.workdir)),
                "--setenv", "USER", os.environ.get("USER", "jbi"),
                "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
                "--tmpfs", "/tmp",
                *runtime_fence_args(),
                *home_fence_args(allow=self.home_allow),
                *dependency_bind_args(self.workdir),
                "--bind", str(self.workdir), str(self.workdir),
                *self.git_mounts(),
                "--bind", str(self.scratch), str(self.scratch),
                "--ro-bind", str(self.no_hooks), str(self.no_hooks),
                "--setenv", "JBI_WORKDIR", str(self.workdir), "--setenv", "TMPDIR", str(self.scratch),
                "--setenv", "NODE_OPTIONS", "--max-old-space-size=8192",
                "--setenv", "GIT_CONFIG_GLOBAL", os.devnull,
                "--setenv", "GIT_CONFIG_NOSYSTEM", "1"]
        if self.private_git:
            argv += ["--setenv", "GIT_DIR", str(self.git_dir),
                     "--setenv", "GIT_COMMON_DIR", str(self.common_dir),
                     "--setenv", "GIT_WORK_TREE", str(self.workdir),
                     "--setenv", "GIT_CONFIG_COUNT", "5",
                     "--setenv", "GIT_CONFIG_KEY_0", "commit.gpgSign",
                     "--setenv", "GIT_CONFIG_VALUE_0", "false",
                     "--setenv", "GIT_CONFIG_KEY_1", "core.hooksPath",
                     "--setenv", "GIT_CONFIG_VALUE_1", str(self.no_hooks),
                     "--setenv", "GIT_CONFIG_KEY_2", "core.fsmonitor",
                     "--setenv", "GIT_CONFIG_VALUE_2", "false",
                     "--setenv", "GIT_CONFIG_KEY_3", "tag.gpgSign",
                     "--setenv", "GIT_CONFIG_VALUE_3", "false",
                     "--setenv", "GIT_CONFIG_KEY_4", "core.untrackedCache",
                     "--setenv", "GIT_CONFIG_VALUE_4", "false"]
        prelude = ""
        if self.services_dir is not None:
            argv += services_bind_args(self.services_dir)
            argv += ["--setenv", "JBI_SERVICES_DIR", SERVICES_MOUNT,
                     "--setenv", "PATH", SVC_BIN_MOUNT + ":" + os.environ.get("PATH", "/usr/bin:/bin")]
            prelude = SVC_PRELUDE
        keep = [self.workdir, self.scratch, self.no_hooks] + ([self.services_dir] if self.services_dir else [])
        keep_text = {str(k) for k in keep}
        argv += socket_mask_args(keep, visible=[p for p in _bound_paths(argv) if p not in keep_text])
        argv += ["--", "bash", "-c", prelude + 'cd "$JBI_WORKDIR" && ' + command]
        return argv


def fenced_argv(guard: object, command: str, private: object, scratch: Path, *,
                services_dir: Path | None = None,
                home_allow: Iterable[str] | None = None) -> tuple[list[str], LinuxSandbox]:
    """Return the production private-Git shell invocation. The caller owns process timing."""
    refusal = guard.check(command)
    if refusal:
        raise ValueError("command refused by the fence: " + refusal)
    fence = LinuxSandbox(guard.root, git_dir=guard.git_dir, common_dir=guard.common_dir,
                         scratch=scratch / "command", private_git=True,
                         real_common_dir=private.real_common, services_dir=services_dir,
                         home_allow=home_allow)
    fence.__enter__()
    return fence.argv(command), fence


def fenced_bash(guard: object, command: str, private: object, scratch: Path, *,
                timeout: float = 120) -> subprocess.CompletedProcess:
    """A focused direct-shell check uses the same private Git mechanism as the harness."""
    argv, fence = fenced_argv(guard, command, private, scratch)
    from .harness import ToolError, fence_env
    with fence:
        result = subprocess.run(argv, capture_output=True, text=True,
                                stdin=subprocess.DEVNULL, env=fence_env(), timeout=timeout)
    private.checkpoint()
    reverted, errors = guard.reconcile(command)
    if errors or reverted:
        private.checkpoint_error = "the command changed an unowned path; private commits are refused"
    if reverted or errors:
        result.stderr += "\n" + "; ".join([f"reverted {', '.join(reverted)}"] if reverted else [] + errors)
        result.returncode = result.returncode or 1
    return result


def leased_shell(guard: object, command: str) -> subprocess.CompletedProcess:
    """Run a complete direct-shell transaction. Test fixtures use this boundary."""
    from .private_git import PrivateGit
    scratch = Path(tempfile.mkdtemp(prefix="jbi-shell-test-"))
    private = PrivateGit(guard, scratch)
    try:
        result = fenced_bash(guard, command, private, scratch)
        private.publish()
        return result
    except (ValueError, RuntimeError) as error:
        return subprocess.CompletedProcess(command, 1, "", str(error))
    finally:
        private.__exit__()
        shutil.rmtree(scratch, ignore_errors=True)


def shell_command(workdir: Path, command: str, *, scratch: Path | None = None) -> tuple[list[str], LinuxSandbox]:
    """Return a fenced shell argv and its owning context. The caller must close the context."""
    fence = LinuxSandbox(workdir, scratch=Path(scratch) if scratch else None)
    fence.__enter__()
    return fence.argv(command), fence
