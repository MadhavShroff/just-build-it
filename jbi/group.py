"""`jbi execute DAG [DAG ...]`: run several DAGs as one coordinated group.

One supervisor process spawns one ordinary `jbi` child process for each DAG. Each child is the
existing single-run code path with its own run directory, port and base path. The children
share one git repository, so `peer_coordination` already links them: it releases a cross-run
hold when the upstream task merges, and it refuses two runs that write the same owned path.
This module adds only the group layer: argument parsing, a preflight across every DAG, a
manifest, the child lifecycle, and one combined status view.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

from . import dag_loader, peer_coordination as pc
from .planner import slug

RESTART_LIMIT = 3            # restarts allowed for one child ...
RESTART_WINDOW_S = 600.0     # ... in this many seconds
PORT_STEP = 2
TERMINAL = ("done", "failed", "stopped")


class GroupError(Exception):
    """A refusal with a message the founder can act on."""


# --------------------------------------------------------------------------- arguments

def split_dag_args(tokens: Iterable[str]) -> list[str]:
    """Turn `a b c`, `a,b,c` and `a, b, c` into the same list of DAG paths."""
    out: list[str] = []
    for token in tokens:
        for part in str(token).split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


# --------------------------------------------------------------------------- preflight

class Member:
    """One DAG of the group, with its parsed task table."""

    def __init__(self, name: str, dag: Path) -> None:
        self.name = name
        self.dag = dag
        self.raw: dict[str, Any] = {}
        self.deps: dict[str, list[str]] = {}       # task id -> deps, in file order
        self.pending: set[str] = set()
        self.completed: set[str] = set()
        self.repo: str = ""
        self.undeclared: list[str] = []            # cross-member deps the file does not declare

    @property
    def ids(self) -> list[str]:
        return list(self.deps)


def _member_name(dag: Path, taken: set[str]) -> str:
    base = slug(dag.stem, "dag")
    name, n = base, 2
    while name in taken:
        name, n = f"{base}-{n}", n + 1
    return name


def _parse_member(member: Member) -> None:
    try:
        text = member.dag.read_text(encoding="utf-8")
    except OSError as error:
        raise GroupError(f"cannot read {member.dag}: {error.strerror}")
    is_json = member.dag.suffix.lower() == ".json" or text.lstrip().startswith(("{", "["))
    try:
        if is_json:
            raw = json.loads(text)
            if not isinstance(raw, dict):
                raise GroupError(f"{member.dag}: the DAG root must be an object")
            if raw.get("schemaVersion") == 2:
                from . import dag_v2
                tasks = dag_v2.load(raw)
            else:
                items = raw.get("nodes") if "nodes" in raw else raw.get("tasks")
                if isinstance(items, dict):
                    order = raw.get("order") if isinstance(raw.get("order"), list) else list(items)
                    items = [items[t] for t in order if t in items]
                if not isinstance(items, list):
                    raise GroupError(f"{member.dag}: the DAG needs a 'nodes' or 'tasks' list")
                tasks, _ = dag_loader.expand_node_subtasks(items)
        else:
            raw = dag_loader.parse(text)
            tasks = raw.get("tasks") or []
    except GroupError:
        raise
    except Exception as error:                      # any loader refusal names the file
        raise GroupError(f"{member.dag}: {error}")
    member.raw = raw
    for task in tasks:
        tid = str(task.get("id") or "").strip()
        if not tid:
            raise GroupError(f"{member.dag}: a task has no id")
        if tid in member.deps:
            raise GroupError(f"{member.dag}: the task id {tid} appears twice")
        member.deps[tid] = [str(d) for d in (task.get("deps") or ())]
    member.pending = {str(d) for d in (raw.get("pending_deps") or ())}
    done = raw.get("completed_deps") if "completed_deps" in raw else raw.get("satisfied_deps")
    member.completed = {str(d) for d in (done or ())}
    member.repo = str(raw.get("repo") or raw.get("target") or "").strip()


def _find_cycle(graph: dict[str, list[str]]) -> list[str] | None:
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for dep in graph.get(node, ()):
            if dep not in graph:
                continue
            if state.get(dep) == 1:
                return stack[stack.index(dep):] + [dep]
            if state.get(dep) is None:
                found = visit(dep)
                if found:
                    return found
        stack.pop()
        state[node] = 2
        return None

    for node in graph:
        if state.get(node) is None:
            found = visit(node)
            if found:
                return found
    return None


def preflight(dags: list[Path]) -> list[Member]:
    """Check every DAG against the others. Return the members, or raise `GroupError`.

    A dependency on a task of another member is accepted: it is the `pending_deps` hold path.
    """
    if not dags:
        raise GroupError("Give at least one DAG: jbi execute dag1.json dag2.json dag3.json")
    members: list[Member] = []
    taken: set[str] = set()
    for dag in dags:
        member = Member(_member_name(dag, taken), dag)
        taken.add(member.name)
        _parse_member(member)
        members.append(member)

    owner: dict[str, Member] = {}
    for member in members:
        for tid in member.ids:
            if tid in owner:
                raise GroupError(
                    f"duplicate task id {tid}: it is in {owner[tid].dag} and in {member.dag}")
            owner[tid] = member

    repos: dict[str, Member] = {}
    for member in members:
        if member.repo and member.repo != ".":
            identity = pc.repo_identity(Path(member.repo).expanduser())
            for seen, first in repos.items():
                if seen != identity:
                    raise GroupError(
                        f"members name different repos: {first.dag} names {first.repo}, "
                        f"{member.dag} names {member.repo}")
            repos.setdefault(identity, member)

    graph: dict[str, list[str]] = {}
    for member in members:
        for tid, deps in member.deps.items():
            edges: list[str] = []
            for dep in deps:
                if dep in member.deps:
                    edges.append(dep)
                elif dep in member.pending or dep in member.completed:
                    continue
                elif dep in owner:
                    edges.append(dep)
                    if dep not in member.undeclared:
                        member.undeclared.append(dep)
                else:
                    raise GroupError(
                        f"unresolved dependency: task {tid} in {member.dag} depends on {dep}. "
                        f"{dep} is in no member of the group, and the file lists it in neither "
                        f"pending_deps nor completed_deps")
            for dep in deps:                         # a declared pending dep that another member owns
                if dep in member.pending and dep in owner and dep not in member.deps:
                    edges.append(dep)
            graph[tid] = edges
    cycle = _find_cycle(graph)
    if cycle:
        hops = " -> ".join(f"{t} ({owner[t].dag.name})" for t in cycle)
        raise GroupError(f"dependency cycle across the group: {hops}")

    for member in members:                           # a dependency may be undeclared: the group declares it
        if member.undeclared and member.dag.suffix.lower() not in (".json",):
            raise GroupError(
                f"{member.dag} depends on tasks of other members ({', '.join(member.undeclared)}) "
                f"and is not JSON. List them in its pending_deps.")
    return members


def effective_dag(member: Member, group_dir: Path) -> Path:
    """The DAG file a child loads. Undeclared cross-member deps join `pending_deps` in a copy."""
    if not member.undeclared:
        return member.dag.resolve()
    raw = dict(member.raw)
    raw["pending_deps"] = sorted(member.pending | set(member.undeclared))
    target = group_dir / "dags" / f"{member.name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target, raw)
    return target


# --------------------------------------------------------------------------- manifest

def write_json_atomic(path: Path, doc: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(doc, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def groups_root(home: Path) -> Path:
    return Path(home) / "groups"


def load_manifest(home: Path, group: str) -> dict:
    path = groups_root(home) / group / "group.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise GroupError(f"No stored group {group!r} at {path}")
    except ValueError:
        raise GroupError(f"The manifest {path} is not valid JSON")


# --------------------------------------------------------------------------- ports

def port_is_free(port: int) -> bool:
    for host in ("0.0.0.0", "127.0.0.1"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind((host, port))
        except OSError:
            return False
        finally:
            sock.close()
    return True


def _ephemeral_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("0.0.0.0", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def assign_ports(count: int, start: int = 0, *, taken: Iterable[int] = (),
                 is_free: Callable[[int], bool] = port_is_free) -> list[int]:
    """One unique port for each member. From `start`, step 2; with `start` 0, free ports."""
    used = set(taken)
    ports: list[int] = []
    candidate = start
    while len(ports) < count:
        if start > 0:
            if candidate > 65535:
                raise GroupError(f"No free port from {start} upward for {count} members")
            if candidate not in used and is_free(candidate):
                ports.append(candidate)
                used.add(candidate)
            candidate += PORT_STEP
        else:
            port = _ephemeral_port()
            if port not in used:
                ports.append(port)
                used.add(port)
    return ports


def base_path_for(group: str, member: str) -> str:
    return f"/jbi/{group}/{member}"


# --------------------------------------------------------------------------- commands

# Flags that `jbi execute` shares with a single run: (dest, flag, kind)
_SHARED = (
    ("repo", "--repo", "value"), ("base", "--base", "value"), ("branch", "--branch", "value"),
    ("max_sessions", "--max-sessions", "value"), ("cascade", "--cascade", "value"),
    ("ci_service", "--ci-service", "value"), ("provider", "--provider", "value"),
    ("no_tailscale", "--no-tailscale", "bool"), ("offline", "--offline", "bool"),
    ("dry_run", "--dry-run", "bool"),
)


def _shared_flags(args: argparse.Namespace) -> list[str]:
    out: list[str] = []
    for dest, flag, kind in _SHARED:
        value = getattr(args, dest, None)
        if kind == "bool":
            if value:
                out.append(flag)
        elif value is not None and value != "":
            out += [flag, str(value)]
    return out


def start_command(member: dict, shared: list[str]) -> list[str]:
    """The ordinary single-run start for one member."""
    return [sys.executable, "-m", "jbi", "--base-path", member["base_path"],
            "--dag", member["effective_dag"], "--start", "--no-menu",
            "--port", str(member["port"]), "--run-id", member["run_id"], *shared]


def resume_command(member: dict, shared: list[str]) -> list[str]:
    """The ordinary resume of one member. Never a `--dag` start."""
    keep = [f for f in shared if f in ("--no-tailscale", "--offline", "--ci-service")]
    ci = []
    if "--ci-service" in shared:
        i = shared.index("--ci-service")
        ci = ["--ci-service", shared[i + 1]]
        keep = [f for f in keep if f != "--ci-service"]
    return [sys.executable, "-m", "jbi", "--base-path", member["base_path"],
            "resume", "--port", str(member["port"]), "--no-menu", *keep, *ci, member["run_dir"]]


# --------------------------------------------------------------------------- supervisor

class Supervisor:
    """Spawn, watch, restart and stop one child process for each member."""

    def __init__(self, group_dir: Path, manifest: dict, build_command: Callable[[dict, bool], list[str]],
                 *, restart_delay: float = 2.0, spawn_gap: float = 1.0, poll_s: float = 0.2,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.dir = Path(group_dir)
        self.manifest = manifest
        self.build_command = build_command
        self.restart_delay = restart_delay
        self.spawn_gap = spawn_gap
        self.poll_s = poll_s
        self.clock = clock
        self.procs: dict[str, subprocess.Popen] = {}
        self.restart_times: dict[str, collections.deque] = {}
        self.restart_at: dict[str, float] = {}
        self.stopping = threading.Event()
        self.killing = threading.Event()
        self.lock = threading.RLock()
        self.ever_failed = False

    # -- manifest
    def members(self) -> list[dict]:
        return self.manifest["members"]

    def save(self) -> None:
        with self.lock:
            write_json_atomic(self.dir / "group.json", self.manifest)

    def _set(self, member: dict, **fields: Any) -> None:
        with self.lock:
            member.update(fields)
            self.save()

    # -- children
    def _spawn(self, member: dict, *, resume: bool) -> None:
        argv = self.build_command(member, resume)
        logs = self.dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / f"{member['name']}.log", "ab") as log:
            log.write(f"\n--- {datetime.now().isoformat(timespec='seconds')} {' '.join(argv)}\n".encode())
            log.flush()
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        self.procs[member["name"]] = proc
        self._set(member, pid=proc.pid, state="running")

    def start_all(self, *, resume: bool) -> None:
        for index, member in enumerate(self.members()):
            if self.stopping.is_set():
                break
            if index and self.spawn_gap:
                time.sleep(self.spawn_gap)           # runs stamp their own start second; stay apart
            self._spawn(member, resume=resume)

    # -- signals
    def on_signal(self, signum: int, frame: Any = None) -> None:
        """First signal: SIGTERM every child, then wait. Second signal: SIGKILL every child."""
        with self.lock:
            if not self.stopping.is_set():
                self.stopping.set()
                self._signal_children(signal.SIGTERM)
                return
            self.killing.set()
            self._signal_children(signal.SIGKILL)

    def _signal_children(self, sig: int) -> None:
        for proc in list(self.procs.values()):
            if proc.poll() is None:
                try:
                    os.kill(proc.pid, sig)
                except OSError:
                    pass

    # -- loop
    def step(self) -> bool:
        """One pass over the children. Return True while any member is not terminal."""
        now = self.clock()
        live = False
        for member in self.members():
            name = member["name"]
            state = member.get("state")
            if state in TERMINAL:
                continue
            proc = self.procs.get(name)
            if proc is None:
                if name in self.restart_at and not self.stopping.is_set():
                    live = True
                    if now >= self.restart_at[name]:
                        del self.restart_at[name]
                        self._spawn(member, resume=True)
                elif self.stopping.is_set():
                    self._set(member, state="stopped")
                else:
                    live = True
                continue
            code = proc.poll()
            if code is None:
                live = True
                continue
            del self.procs[name]
            if code == 0:
                self._set(member, state="done", pid=0, exit_code=0)
            elif self.stopping.is_set():
                self._set(member, state="stopped", pid=0, exit_code=code)
            else:
                times = self.restart_times.setdefault(name, collections.deque())
                while times and now - times[0] > RESTART_WINDOW_S:
                    times.popleft()
                if len(times) >= RESTART_LIMIT:
                    self.ever_failed = True
                    self._set(member, state="failed", pid=0, exit_code=code,
                              restarts=member.get("restarts", 0))
                else:
                    times.append(now)
                    self._set(member, state="restarting", pid=0, exit_code=code,
                              restarts=member.get("restarts", 0) + 1)
                    self.restart_at[name] = now + self.restart_delay
                    live = True
        return live

    def run(self, *, resume: bool, install_signals: bool = True) -> int:
        self._set_group_state("running")
        if install_signals:
            signal.signal(signal.SIGINT, self.on_signal)
            signal.signal(signal.SIGTERM, self.on_signal)
        self.start_all(resume=resume)
        while self.step():
            time.sleep(self.poll_s)
        failed = any(m["state"] == "failed" for m in self.members())
        stopped = any(m["state"] == "stopped" for m in self.members())
        self._set_group_state("failed" if failed else "stopped" if stopped else "done")
        return 1 if failed else 0

    def _set_group_state(self, state: str) -> None:
        with self.lock:
            self.manifest["state"] = state
            self.manifest["supervisor_pid"] = os.getpid() if state == "running" else 0
            self.save()


# --------------------------------------------------------------------------- execute

def _new_member(name: str, member: Member, home: Path, group: str, stamp: str, port: int,
                group_dir: Path) -> dict:
    run_id = f"r-{stamp}-{name}"
    return {
        "name": name,
        "dag": str(member.dag.resolve()),
        "effective_dag": str(effective_dag(member, group_dir)),
        "run_id": run_id,
        "run_dir": str(Path(home) / "runs" / run_id),
        "port": port,
        "base_path": base_path_for(group, name),
        "pid": 0,
        "state": "pending",
        "restarts": 0,
        "tasks": member.ids,
    }


def execute_command(args: argparse.Namespace, *, home: Path | None = None) -> int:
    from .cli import HOME
    home = Path(home) if home is not None else HOME
    try:
        if getattr(args, "status", None):
            print(format_status(home, args.status))
            return 0
        if getattr(args, "resume", None):
            return _resume(args, home)
        return _fresh(args, home)
    except GroupError as error:
        sys.stderr.write(f"jbi execute: {error}\n")
        return 2


def _fresh(args: argparse.Namespace, home: Path) -> int:
    paths = [Path(p).expanduser() for p in split_dag_args(args.dags)]
    members = preflight(paths)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    group = slug(args.name, "group") if getattr(args, "name", None) else f"g-{stamp}"
    group_dir = groups_root(home) / group
    if (group_dir / "group.json").exists():
        raise GroupError(f"The group {group} exists. Resume it with: jbi execute --resume {group}")
    ports = assign_ports(len(members), int(getattr(args, "port", 0) or 0))
    manifest = {
        "group": group, "created": datetime.now().isoformat(timespec="seconds"),
        "repo": str(args.repo) if getattr(args, "repo", None) else next((m.repo for m in members if m.repo), ""),
        "flags": _shared_flags(args), "state": "pending", "supervisor_pid": 0,
        "members": [_new_member(m.name, m, home, group, stamp, port, group_dir)
                    for m, port in zip(members, ports)],
    }
    write_json_atomic(group_dir / "group.json", manifest)
    print(f"group {group}: {len(members)} members, manifest {group_dir / 'group.json'}", flush=True)
    for m in manifest["members"]:
        print(f"  {m['name']}: port {m['port']}  {m['base_path']}  run {m['run_id']}", flush=True)
    return _supervise(group_dir, manifest, resume=False)


def _resume(args: argparse.Namespace, home: Path) -> int:
    group = args.resume
    manifest = load_manifest(home, group)
    group_dir = groups_root(home) / group
    pid = int(manifest.get("supervisor_pid") or 0)
    if pid and pid != os.getpid() and pc._pid_alive(pid):
        raise GroupError(f"The group {group} already runs under supervisor pid {pid}")
    taken: set[int] = set()
    for m in manifest["members"]:
        if not (Path(m["run_dir"]) / "run.db").is_file() and not getattr(args, "dry_run", False):
            raise GroupError(f"Member {m['name']} has no stored run at {m['run_dir']}. Nothing to resume.")
        if m["port"] in taken or not port_is_free(m["port"]):
            m["port"] = assign_ports(1, m["port"] + PORT_STEP, taken=taken)[0]
        taken.add(m["port"])
        m.update(state="pending", pid=0, restarts=0)
    return _supervise(group_dir, manifest, resume=True)


def _supervise(group_dir: Path, manifest: dict, *, resume: bool) -> int:
    shared = list(manifest.get("flags") or [])

    def build(member: dict, as_resume: bool) -> list[str]:
        return resume_command(member, shared) if as_resume else start_command(member, shared)

    sup = Supervisor(group_dir, manifest, build)
    return sup.run(resume=resume)


# --------------------------------------------------------------------------- status

def _bar(done: int, total: int, width: int = 20) -> str:
    filled = int(width * done / total) if total else 0
    return "[" + "#" * filled + "-" * (width - filled) + f"] {done}/{total}"


def read_member_tasks(member: dict) -> dict[str, dict]:
    state = pc._read_run_state_ro(Path(member["run_dir"]) / "run.db")
    return ((state or {}).get("plan") or {}).get("tasks") or {}


def format_status(home: Path, group: str) -> str:
    manifest = load_manifest(home, group)
    members = manifest["members"]
    live: dict[str, dict] = {m["name"]: read_member_tasks(m) for m in members}
    owner = {tid: m["name"] for m in members for tid in m.get("tasks", ())}
    merged = {tid for tasks in live.values() for tid, t in tasks.items()
              if isinstance(t, dict) and t.get("status") == "merged"}
    lines = [f"group {manifest['group']}  state {manifest.get('state', '?')}  "
             f"supervisor pid {manifest.get('supervisor_pid') or '-'}"]
    total_done = total = 0
    holds: list[str] = []
    width = max((len(m["name"]) for m in members), default=0)
    for m in members:
        tasks = live[m["name"]]
        count = len(tasks) or len(m.get("tasks", ()))
        done = sum(1 for t in tasks.values() if isinstance(t, dict) and t.get("status") == "merged")
        total, total_done = total + count, total_done + done
        lines.append(f"  {m['name']:<{width}} {_bar(done, count)}  {m.get('state', '?'):<10} "
                     f"port {m['port']}  pid {m.get('pid') or '-'}  restarts {m.get('restarts', 0)}")
        for tid, task in tasks.items():
            if not isinstance(task, dict) or not task.get("hold"):
                continue
            for up in pc.parse_hold_deps(task["hold"]):
                if up not in merged:
                    holds.append(f"  {tid} -> {up} ({owner.get(up, 'outside the group')})")
    lines.append(f"  {'total':<{width}} {_bar(total_done, total)}")
    if holds:
        lines.append("waiting on another member:")
        lines += holds
    return "\n".join(lines)


def group_command(args: argparse.Namespace, *, home: Path | None = None) -> int:
    from .cli import HOME
    home = Path(home) if home is not None else HOME
    try:
        if args.group_command == "status":
            print(format_status(home, args.group))
            return 0
    except GroupError as error:
        sys.stderr.write(f"jbi group: {error}\n")
        return 2
    sys.stderr.write("jbi group: give a subcommand: status GROUP\n")
    return 2


# --------------------------------------------------------------------------- parser

EXECUTE_HELP = """\
Run several DAGs as one coordinated group. One supervisor starts one jbi run for each DAG,
gives each its own run directory, port and base path (/jbi/GROUP/MEMBER), and keeps them
running. The runs share one repository, so a task that waits on a task of another DAG is held
until that task merges. DAG paths may be separated by spaces or commas.
"""


def add_parsers(sub: Any) -> None:
    ex = sub.add_parser("execute", help="run several DAGs as one coordinated group",
                        description=EXECUTE_HELP + "\n  jbi execute dag1.json dag2.json dag3.json\n"
                        "  jbi execute 'dag1.json, dag2.json, dag3.json' --name wave\n"
                        "  jbi execute --resume GROUP\n  jbi execute --status GROUP\n"
                        "\nThe manifest is ~/.just-build-it/groups/GROUP/group.json. The first SIGINT or\n"
                        "SIGTERM stands every child down; the second kills them. A child that exits with\n"
                        "an error is resumed, at most 3 times in 10 minutes, then marked failed.",
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    ex.add_argument("dags", nargs="*", help="DAG files, space or comma separated")
    ex.add_argument("--name", default=None, help="the group name (default: g-<timestamp>)")
    ex.add_argument("--resume", metavar="GROUP", default=None,
                    help="resume every member of a stored group with `resume <run dir>`")
    ex.add_argument("--status", metavar="GROUP", default=None, help="print the combined status of a group")
    ex.add_argument("--repo", type=Path, default=None, help="the git repository every member builds in")
    ex.add_argument("--port", type=int, default=0,
                    help="first dashboard port; each member takes the next free port, step 2 (default: free ports)")
    ex.add_argument("--max-sessions", type=int, default=None, help="agents that run at the same time, for each member")
    ex.add_argument("--base", default=None, help="the branch every task branch is cut from")
    ex.add_argument("--branch", default=None, help="the branch where verified work lands")
    ex.add_argument("--cascade", default=None, help="the provider cascade, as for a single run")
    ex.add_argument("--ci-service", choices=("ci-conductor",), default=None)
    ex.add_argument("--provider", default=None, choices=("agy", "glm", "openai-compatible", "claude", "codex"))
    ex.add_argument("--no-tailscale", action="store_true", help="listen on loopback only")
    ex.add_argument("--offline", action="store_true", help="use the offline simulator for every model")
    ex.add_argument("--dry-run", action="store_true", help="rehearse every member; land nothing")
    grp = sub.add_parser("group", help="inspect a coordinated group")
    gsub = grp.add_subparsers(dest="group_command")
    st = gsub.add_parser("status", help="one progress bar for each member, a total, and the cross-run holds")
    st.add_argument("group")
