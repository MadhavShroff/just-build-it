"""Cross-run peer coordination for concurrent JBI daemons sharing one repository.

When multiple JBI runs execute concurrently against the same Git repository
(for example Wave 5, Wave 6, and Wave 7), each daemon keeps its own `run.db`
and `fleet.db`. This module lets a daemon observe sibling runs read-only:

1. Automatic cross-run hold release: tasks paused with `hold` (from
   `pending_deps`, e.g. `"waits for A03-B6, W02-B5 to merge"`) automatically
   transition to `ready` as soon as every named upstream task reaches `merged`
   in any sibling run for the same repository.
2. Cross-run exclusive-file lease guard: before admitting a task, the scheduler
   checks active unreleased leases in live sibling runs and defers admission if
   any non-additive owned path conflicts (paths in `.jbi/additive-paths.json`
   remain concurrently admissible).

3. Order of work (founder, 2026-12-31): the number of open tasks of all live runs that
   depend on a task gives its rank. `start_claims` keeps a file for a higher task.

All peer reads are strictly read-only (`?mode=ro`), bounded by a short timeout,
and cached by `(run_db_mtime, fleet_db_mtime)` + TTL so a busy or corrupted
peer never blocks the scheduler.
"""

from __future__ import annotations

import functools
import json
import os
import re
import sqlite3
import subprocess
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable

from . import jsonpatch as jp
from . import tracking, waves

_HOLD_RE = re.compile(r"^\s*waits\s+for\s+(.+?)\s+to\s+merge\s*$", re.IGNORECASE)
_TASK_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_HOLDS_RE = re.compile(r"(\S+)\s+holds\s+(.+)$")

YIELD_REASON = "yields "


def waits_for_files(reason: str) -> bool:
    """True when the reason of a wait names a task that holds a file."""
    return not reason.startswith(YIELD_REASON) and _HOLDS_RE.match(reason) is not None


def extract_lease_wait(
    task: dict,
    tasks: dict[str, dict] | None = None,
    *,
    additive: Iterable[str] | None = None,
) -> tuple[str, tuple[str, ...]] | None:
    """Return `(holder_ref, waited_paths)` when `task` records a file-lease wait, else None."""
    if not isinstance(task, dict):
        return None
    if task.get("status") not in ("ready", "awaiting_review", "waiting-model", "running"):
        return None
    owns = tuple(str(p).strip() for p in (task.get("owns") or ()) if str(p).strip())
    not_started = task.get("not_started")
    ns_reason = str(not_started.get("reason") or "").strip() if isinstance(not_started, dict) else ""
    waiting_reason = str(task.get("waiting_reason") or "").strip()
    waits_for = str(task.get("waits_for") or "").strip()

    for text in (ns_reason, waiting_reason, waits_for):
        if not text or text.startswith(YIELD_REASON):
            continue
        match = _HOLDS_RE.search(text)
        if match:
            holder = match.group(1).strip()
            tail = match.group(2).strip().strip("'\"")
            if tail == "a path that this task owns":
                holder_owns = tuple(
                    str(p).strip()
                    for p in ((tasks or {}).get(holder) or {}).get("owns") or ()
                    if str(p).strip()
                )
                if holder_owns and owns:
                    overlap = tuple(
                        p for p in owns if any(tracking.paths_conflict(p, h, additive=additive) for h in holder_owns)
                    )
                    return holder, overlap or owns
                return holder, owns
            return holder, (tail,)
        if "lease" in text.lower():
            return "", owns

    if waits_for and tasks and waits_for in tasks:
        return waits_for, owns
    return None


def parse_hold_deps(hold: object) -> list[str]:
    """Extract upstream task IDs from a task's `hold` field (string or list)."""
    if not hold:
        return []
    if isinstance(hold, (list, tuple, set)):
        return [str(x).strip() for x in hold if str(x).strip()]
    text = str(hold).strip()
    m = _HOLD_RE.match(text)
    body = m.group(1) if m else text
    return [tok.strip() for tok in body.split(",") if tok.strip() and _TASK_ID_RE.fullmatch(tok.strip())]


def repo_identity(repo_path: Path | str) -> str:
    """Canonical identity for a Git repo, unifying worktrees via git-common-dir."""
    p = Path(repo_path)
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p
    try:
        proc = subprocess.run(
            ["git", "-C", str(resolved), "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, timeout=2.0, check=False,
            env={k: v for k, v in os.environ.items()
                 if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE")},
        )
        if proc.returncode == 0 and proc.stdout.strip():
            common = Path(proc.stdout.strip())
            if not common.is_absolute():
                common = resolved / common
            return os.path.realpath(common)
    except (OSError, subprocess.SubprocessError):
        pass
    return os.path.realpath(resolved)


SHORT_RETRY_S = 120.0       # a task keeps its files when its wait for an automatic retry starts this short
RETRY_START_S = 10.0        # and this much longer, so that the scheduler can start it with its files
# A task of the merge stage keeps its files for this time in a wait for GATE. Run records to 2 January 2027: 28 of
# the 33 waits that only GATE caused ended within 20 minutes (26 within 15, 29 within 30).
GATE_KEEPS_FILES_S = 1200.0


def keeps_files_until(task: dict) -> float:
    """Until when a `ready` task keeps its lease for its automatic retry. 0.0 when it keeps nothing.

    `retry_keeps_files` is the retry time for which the task keeps its files, so another retry time ends it."""
    at = task.get("retry_keeps_files")
    return at + RETRY_START_S if at and task.get("status") == "ready" and at == task.get("infra_retry_at") else 0.0


def claim_holds(until: float, longest: float = SHORT_RETRY_S + RETRY_START_S) -> bool:
    """True while a claim that ends at `until` counts. The owner and each peer ask this.

    An end farther away than the `longest` claim comes from a clock that stepped back: it is no claim."""
    return 0 < until - time.time() <= longest + RETRY_START_S


def gate_keeps_files_until(task: dict) -> float:
    """Until when a `ready` task of the merge stage keeps its lease in a wait for GATE. 0.0 when it keeps nothing."""
    return float(task.get("gate_keeps_files") or 0.0) if task.get("status") == "ready" else 0.0


def keeps_files(task: dict) -> bool:
    """True while a task with no session keeps its files: for a short retry, or in a wait for GATE."""
    return claim_holds(keeps_files_until(task)) or claim_holds(gate_keeps_files_until(task), GATE_KEEPS_FILES_S)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _run_is_live(run_dir: Path) -> bool:
    ctrl = run_dir / "control.json"
    if not ctrl.is_file():
        return False
    try:
        doc = json.loads(ctrl.read_text(encoding="utf-8"))
        pid = int(doc.get("pid") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    return _pid_alive(pid)


def _pid_schedules(run_dir: Path) -> bool:
    """False when the process of a run cannot start a task: a zombie, a process that a signal stopped, or a process
    that got the number of the ended run. Such a run gets no claim on a file. Its leases do not change."""
    try:
        control = run_dir / "control.json"
        pid = int(json.loads(control.read_text(encoding="utf-8"))["pid"])
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rpartition(")")[2].split()
        uptime = float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
        started = time.time() - uptime + int(stat[19]) / os.sysconf("SC_CLK_TCK")
        return stat[0] not in "ZXTt" and started <= control.stat().st_mtime + 60.0
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def _read_run_state_ro(db_path: Path) -> dict | None:
    """Load the latest state dict from a peer `run.db` strictly read-only."""
    if not db_path.is_file():
        return None
    uri = f"file:{db_path}?mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True, timeout=1.0)
        try:
            row = con.execute("SELECT seq, state FROM snapshots ORDER BY seq DESC LIMIT 1").fetchone()
            if row is not None:
                seq = int(row[0])
                state = json.loads(row[1])
            else:
                seq = 0
                state = {}
            for ev_seq, ops_raw in con.execute(
                "SELECT seq, ops FROM events WHERE seq > ? ORDER BY seq ASC", (seq,)
            ):
                try:
                    state = jp.apply(state, json.loads(ops_raw))
                except Exception:
                    continue
            return state if isinstance(state, dict) else None
        finally:
            con.close()
    except (sqlite3.Error, OSError, ValueError):
        return None


def _read_active_leases_ro(fleet_db: Path) -> list[tuple[str, list[str]]]:
    """Read `(task_id, owns)` for all unreleased leases from a peer `fleet.db`."""
    if not fleet_db.is_file():
        return []
    uri = f"file:{fleet_db}?mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True, timeout=1.0)
        try:
            rows = con.execute(
                "SELECT task_id, owns FROM leases WHERE released_at IS NULL"
            ).fetchall()
            out: list[tuple[str, list[str]]] = []
            for tid, raw_owns in rows:
                try:
                    owns = json.loads(raw_owns) if isinstance(raw_owns, str) else []
                except ValueError:
                    owns = []
                if tid and isinstance(owns, list):
                    out.append((str(tid), [str(x) for x in owns if x]))
            return out
        finally:
            con.close()
    except (sqlite3.Error, OSError, ValueError):
        return []


@dataclass(frozen=True)
class PeerLease:
    run_name: str
    task_id: str
    owns: tuple[str, ...]
    awaiting_review: bool = False


@dataclass(frozen=True)
class PeerWaiter:
    run_name: str
    task_id: str
    paths: tuple[str, ...]
    holder: str = ""


@dataclass(frozen=True)
class RunView:
    """What the order of work needs to know about one run."""
    name: str
    tasks: dict[str, dict] = field(default_factory=dict)
    order: tuple[str, ...] = ()
    config: dict = field(default_factory=dict)
    open_requests: frozenset[str] = field(default_factory=frozenset)
    can_start: bool = True


_VIEW_FIELDS = ("status", "deps", "upstream_deps", "hold", "owns", "stage", "resume_after", "override", "not_started",
                "waiting_reason", "infra_retry_at", "paused_by", "pr_number")


def run_view(name: str, state: dict) -> RunView:
    """Reduce the state document of one run to a `RunView`."""
    run, plan = state.get("run") or {}, state.get("plan") or {}
    tasks = {str(tid): {k: doc[k] for k in _VIEW_FIELDS if k in doc}
             for tid, doc in (plan.get("tasks") or {}).items() if isinstance(doc, dict)}
    config = state.get("config") or {}
    held = any(isinstance(run.get(k), dict) and run[k].get("paused") for k in ("operator_pause", "quota_pause"))
    return RunView(
        name=name, tasks=tasks, order=tuple(plan.get("order") or tasks),
        config={k: config[k] for k in ("rigor", "profile") if k in config},
        open_requests=frozenset(str(q.get("task")) for q in (state.get("requests") or {}).values()
                                if isinstance(q, dict) and q.get("status") == "open" and q.get("task")),
        can_start=not held and not run.get("stopping") and run.get("phase") in (None, "execute"),
    )


@dataclass(frozen=True)
class PeerSnapshot:
    merged_ids: frozenset[str] = field(default_factory=frozenset)
    active_leases: tuple[PeerLease, ...] = field(default_factory=tuple)
    waiting_tasks: tuple[PeerWaiter, ...] = field(default_factory=tuple)
    runs: tuple[RunView, ...] = field(default_factory=tuple)        # the live peer runs
    merged_in: tuple[tuple[str, frozenset[str]], ...] = field(default_factory=tuple)    # (run, merged ids), dead runs too


class PeerFleetMonitor:
    """TTL-cached read-only observer of sibling JBI runs sharing the same Git repo."""

    def __init__(
        self,
        runs_root: Path,
        self_run_dir: Path,
        repo_root: Path | str,
        *,
        ttl_s: float = 15.0,
    ) -> None:
        self.runs_root = Path(runs_root)
        self.self_run_dir = Path(self_run_dir).resolve()
        self.repo_id = repo_identity(repo_root)
        self.ttl_s = max(0.0, float(ttl_s))
        self._last_scan = 0.0
        self._cached = PeerSnapshot()
        self._repo_cache: dict[str, str] = {}
        self._run_cache: dict[
            Path,
            tuple[int, int, str, frozenset[str], dict[str, float], frozenset[str], tuple[PeerWaiter, ...], RunView],
        ] = {}

    def _same_repo(self, raw_repo: str) -> bool:
        if not raw_repo:
            return False
        if raw_repo not in self._repo_cache:
            self._repo_cache[raw_repo] = repo_identity(raw_repo)
        return self._repo_cache[raw_repo] == self.repo_id

    def snapshot(self, *, force: bool = False) -> PeerSnapshot:
        now = time.monotonic()
        if not force and self._last_scan and (now - self._last_scan) < self.ttl_s:
            return self._cached
        self._last_scan = now
        if not self.runs_root.is_dir():
            self._cached = PeerSnapshot()
            return self._cached

        merged: set[str] = set()
        leases: list[PeerLease] = []
        waiters: list[PeerWaiter] = []
        views: list[RunView] = []
        merged_in: list[tuple[str, frozenset[str]]] = []
        try:
            entries = sorted(self.runs_root.iterdir())
        except OSError:
            return self._cached

        for entry in entries:
            if not entry.is_dir():
                continue
            try:
                resolved = entry.resolve()
            except OSError:
                continue
            if resolved == self.self_run_dir:
                continue
            run_db = resolved / "run.db"
            if not run_db.is_file():
                continue
            try:
                st = run_db.stat()
                sig = (st.st_mtime_ns, st.st_size)
                # A commit goes to the WAL first. `run.db` itself can stay the same for an hour, and this
                # run then read an old status of the peer (2026-12-29: D06-B4h and S03-B6b held one file).
                try:
                    wal = run_db.with_name("run.db-wal").stat()
                    sig = (st.st_mtime_ns + wal.st_mtime_ns, st.st_size + wal.st_size)
                except FileNotFoundError:
                    pass
            except OSError:
                continue

            cached_entry = self._run_cache.get(resolved)
            if cached_entry and cached_entry[0] == sig[0] and cached_entry[1] == sig[1]:
                peer_repo, peer_merged, peer_idle, peer_awaiting, peer_waiters, view = cached_entry[2:]
            else:
                state = _read_run_state_ro(run_db)
                if not state:
                    continue
                run_meta = state.get("run") or {}
                peer_repo = str(run_meta.get("target") or run_meta.get("repo") or "").strip()
                tasks = (state.get("plan") or {}).get("tasks") or {}
                peer_merged = frozenset(
                    str(tid) for tid, td in tasks.items()
                    if isinstance(td, dict) and td.get("status") == "merged"
                )
                # Tasks parked in paused/waiting-model/request/ready hold no active worker
                # session and must not cross-run deadlock active sibling waves.
                # A pause waits for the end of the present session, so a task with a running session is
                # not idle (2026-12-29: W05-B7, paused and resumed, shared a file with D06-B4h).
                in_session = {
                    str(x.get("task")) for x in (state.get("sessions") or {}).values()
                    if isinstance(x, dict) and x.get("status") == "running"
                }
                # The value holds the times until which an idle task still keeps its files: for a retry, and for GATE.
                peer_idle = {
                    str(tid): (keeps_files_until(td), gate_keeps_files_until(td)) for tid, td in tasks.items()
                    if isinstance(td, dict) and str(tid) not in in_session
                    and td.get("status") in ("paused", "waiting-model", "request", "ready", "merged", "skipped")
                }
                peer_awaiting = frozenset(
                    str(tid) for tid, td in tasks.items()
                    if isinstance(td, dict) and td.get("status") == "awaiting_review"
                )
                extracted_waiters: list[PeerWaiter] = []
                for tid, td in tasks.items():
                    wait_info = extract_lease_wait(td, tasks)
                    if wait_info is not None:
                        holder_ref, wait_paths = wait_info
                        if holder_ref or wait_paths:
                            extracted_waiters.append(
                                PeerWaiter(run_name=resolved.name, task_id=str(tid), paths=wait_paths, holder=holder_ref)
                            )
                peer_waiters = tuple(extracted_waiters)
                try:
                    view = run_view(resolved.name, state)
                except (AttributeError, TypeError, ValueError):     # a damaged plan has no place in the order
                    view = RunView(resolved.name)
                self._run_cache[resolved] = (
                    sig[0], sig[1], peer_repo, peer_merged, peer_idle, peer_awaiting, peer_waiters, view,
                )

            if not self._same_repo(peer_repo):
                continue

            merged.update(peer_merged)
            merged_in.append((resolved.name, peer_merged))

            if _run_is_live(resolved):
                views.append(replace(view, can_start=view.can_start and _pid_schedules(resolved)))
                for tid, owns in _read_active_leases_ro(resolved / "fleet.db"):
                    if owns and (tid not in peer_idle or claim_holds(peer_idle[tid][0])
                                 or claim_holds(peer_idle[tid][1], GATE_KEEPS_FILES_S)):
                        leases.append(PeerLease(run_name=resolved.name, task_id=tid, owns=tuple(owns),
                                                awaiting_review=tid in peer_awaiting))
                waiters.extend(peer_waiters)

        self._cached = PeerSnapshot(
            merged_ids=frozenset(merged),
            active_leases=tuple(leases),
            waiting_tasks=tuple(waiters),
            runs=tuple(views),
            merged_in=tuple(merged_in),
        )
        return self._cached


def blocking_leases(leases: Iterable[PeerLease], *, run_name: str, task_id: str,
                    awaiting_review: bool) -> tuple[PeerLease, ...]:
    """The peer leases that may defer this task.

    Two tasks parked in `awaiting_review` in sibling runs each keep a lease and run no session.
    Each one deferred the other forever (2026-12-24: W04-B6b and I05-B1b, more than a day). Of two
    parked tasks, the one with the lower (run, task) key goes first; every other lease still blocks."""
    if not awaiting_review:
        return tuple(leases)
    return tuple(x for x in leases
                 if not (x.awaiting_review and (run_name, task_id) < (x.run_name, x.task_id)))


def find_peer_lease_conflict(
    owns: Iterable[str],
    peer_leases: Iterable[PeerLease],
    additive: Iterable[str] | None = None,
) -> tuple[PeerLease, str, str] | None:
    """Return `(peer_lease, wanted_path, held_path)` on the first non-additive conflict, else None."""
    wanted = [str(p).strip() for p in owns if str(p).strip()]
    if not wanted:
        return None
    for lease in peer_leases:
        for w in wanted:
            for h in lease.owns:
                if tracking.paths_conflict(w, h, additive=additive):
                    return lease, w, h
    return None


# ---- the order of work -----------------------------------------------------------------------------------

_OPEN_NOT = ("merged", "skipped")
_UNTIL_RE = re.compile(r"\buntil (\S+Z)")


def dependents(runs: Iterable[RunView], merged_in: Iterable[tuple[str, frozenset[str]]] = (),
               ) -> tuple[dict[tuple[str, str], list[tuple[str, str]]], dict[tuple[str, str], bool]]:
    """Return ({(run, task): tasks that wait for it directly}, {(run, task): it is open}).

    A key holds the run, so an id that two runs use never mixes. `deps` names tasks of the same run.
    `upstream_deps` and a hold name tasks of other runs: the merge in any other run satisfies them, so
    each other run that still has the id open gets the dependent."""
    views = list(runs)
    holders: dict[str, list[str]] = {}
    merged: dict[str, set[str]] = {}
    for view in views:
        for tid, task in view.tasks.items():
            holders.setdefault(tid, []).append(view.name)
            if task.get("status") == "merged":
                merged.setdefault(tid, set()).add(view.name)
    for name, ids in merged_in:
        for tid in ids:
            merged.setdefault(tid, set()).add(name)
    children: dict[tuple[str, str], list[tuple[str, str]]] = {}
    is_open: dict[tuple[str, str], bool] = {}
    for view in views:
        for tid, task in view.tasks.items():
            node = (view.name, tid)
            is_open[node] = task.get("status") not in _OPEN_NOT
            for dep in task.get("deps") or ():
                children.setdefault((view.name, dep), []).append(node)
            outside = {*(task.get("upstream_deps") or ()), *_hold_waits(task.get("hold"))}
            for dep in outside:
                if merged.get(dep, set()) - {view.name}:
                    continue
                others = [name for name in holders.get(dep, ()) if name != view.name]
                for name in others or holders.get(dep, ()):
                    children.setdefault((name, dep), []).append(node)
    return children, is_open


def fleet_ranks(runs: Iterable[RunView],
                merged_in: Iterable[tuple[str, frozenset[str]]] = ()) -> dict[tuple[str, str], int]:
    """Return {(run, task): number of distinct open tasks of all `runs` that depend on it}."""
    children, is_open = dependents(runs, merged_in)
    ranks: dict[tuple[str, str], int] = {}
    for root, live in is_open.items():
        if not live:
            continue
        seen, stack = {root}, [root]
        count = 0
        while stack:
            for child in children.get(stack.pop(), ()):
                if child not in seen and is_open[child]:        # nothing waits through a merged or skipped task
                    seen.add(child)
                    count += 1
                    stack.append(child)
        ranks[root] = count
    return ranks


Node = tuple[str, str]      # (run, task)


@functools.lru_cache(maxsize=65536)
def path_conflict(a: str, b: str, additive: frozenset[str]) -> bool:
    """`tracking.paths_conflict` with a memory: each pass compares the same paths again."""
    return tracking.paths_conflict(a, b, additive=additive)


def holder_finder(runs: Iterable[RunView], leases: Iterable[PeerLease], *, additive: Iterable[str] = (),
                  more_paths: dict[Node, tuple[str, ...]] | None = None) -> Callable[[Node], list[Node]]:
    """Return a function that gives the open tasks which hold a path that one task wants.

    `more_paths` holds paths that a task waits for and does not own yet."""
    views = {view.name: view for view in runs}
    add = frozenset(additive)
    held = [((x.run_name, x.task_id), path) for x in leases for path in x.owns
            if x.run_name in views
            and (views[x.run_name].tasks.get(x.task_id) or {}).get("status", "merged") not in _OPEN_NOT]

    def find(node: Node) -> list[Node]:
        paths = [*(views[node[0]].tasks[node[1]].get("owns") or ()), *(more_paths or {}).get(node, ())]
        wanted = [str(p).strip() for p in paths if str(p).strip()]
        return list(dict.fromkeys(who for who, path in held
                                  if who != node and any(path_conflict(p, path, add) for p in wanted)))
    return find


ACTIVE = ("running", "verifying", "merging", "queued")
_PLACES_RE = re.compile(r"all \d+ session places are in use$")


def _hold_waits(hold: object) -> list[str]:
    """The task ids of a hold that waits for a merge. A hold for another reason, such as an env name, has none."""
    return parse_hold_deps(hold) if not isinstance(hold, str) or _HOLD_RE.match(hold) else []


def _not_started(task: dict) -> str:
    doc = task.get("not_started")
    return str(doc.get("reason") or "") if isinstance(doc, dict) else ""


def why_blocked(view: RunView, tid: str, now_ts: float) -> str | None:
    """Return why `tid` cannot go on now, or None when only a path, a model slot or a session place can stop it."""
    task = view.tasks.get(tid) or {}
    status = task.get("status")
    if status not in (*ACTIVE, "ready", "blocked", "waiting-model", "awaiting_review"):
        return f"status {status}"
    waits = [d for d in task.get("deps") or () if (view.tasks.get(d) or {}).get("status") != "merged"]
    if waits:
        return "waits for " + ", ".join(waits)
    if tid in view.open_requests:
        return "a request is open"
    if status in ACTIVE:
        return None                         # the notes below tell about a task that did not start
    if not view.can_start:
        return "the run is paused, stopped or has no quota"
    if now_ts < float(task.get("infra_retry_at") or 0):
        return "an infrastructure fault: a retry is scheduled"
    reason = _not_started(task)
    if reason and not (reason.startswith(YIELD_REASON) or _HOLDS_RE.match(reason) or _PLACES_RE.match(reason)):
        return reason
    if status == "waiting-model":
        text = str(task.get("waiting_reason") or "no model is free")
        found = _UNTIL_RE.search(text)
        until = waves._parse_iso_epoch(found.group(1)) if found else None
        if until is None or now_ts < until:
            return text
    return None


def why_not_startable(view: RunView, tid: str, now_ts: float) -> str | None:
    """Return why the scheduler of `view` cannot start `tid` now, paths of other runs apart, or None when it can.

    A run writes in `not_started` why its last pass left a ready task. A yield, or a path that
    another run holds, can end without a pass of `view`, so the caller compares the paths itself."""
    task = view.tasks.get(tid) or {}
    if task.get("status") in (*ACTIVE, "awaiting_review"):
        return f"status {task.get('status')}"
    reason = _not_started(task)
    held = _HOLDS_RE.match(reason)
    return why_blocked(view, tid, now_ts) or (
        reason if _PLACES_RE.match(reason) or (held and ":" not in held.group(1)) else None)


def with_waiting_ranks(ranks: dict[Node, int], runs: Iterable[RunView], holders: Callable[[Node], list[Node]],
                       now_ts: float) -> dict[Node, int]:
    """Give each holder of a file the highest rank of the tasks that wait for the file.

    Without this a task of rank 0 can hold a file of a task of rank 17 and wait for ever behind rank 1."""
    waits = {(view.name, tid): holders((view.name, tid)) for view in runs for tid in view.tasks
             if why_blocked(view, tid, now_ts) is None}
    out = dict(ranks)
    for start in sorted(waits, key=lambda n: (-ranks.get(n, 0), n)):        # the highest rank first, so each is final
        rank, stack = ranks.get(start, 0), [start]
        while stack:
            for holder in waits.get(stack.pop(), ()):
                if holder in out and out[holder] < rank:
                    out[holder] = rank
                    stack.append(holder)
    return out


def work_order(runs: Iterable[RunView], merged_in: Iterable[tuple[str, frozenset[str]]], leases: Iterable[PeerLease],
               entries: Iterable, *, additive: Iterable[str] = (), more_paths: dict[Node, tuple[str, ...]] | None = None,
               now_ts: float | None = None) -> tuple[dict[Node, int], dict[Node, int], dict[Node, object]]:
    """Return (score, rank, mark of the user) of each open task. The highest score goes first.

    A score holds, from the highest part: only the merge is due, the user's order, the rank."""
    from . import fleet_priority
    views, merged_in = list(runs), list(merged_in)
    holders = holder_finder(views, leases, additive=additive, more_paths=more_paths)
    ranks = fleet_ranks(views, merged_in)
    marks = fleet_priority.marks(entries, views, merged_in, holders)
    scores = fleet_priority.scores(
        with_waiting_ranks(ranks, views, holders, time.time() if now_ts is None else now_ts), marks)
    for view in views:
        for tid, task in view.tasks.items():
            if (view.name, tid) in scores and waves.merge_ready(task, view.config):
                scores[(view.name, tid)] += waves.MERGE_FIRST
    return scores, ranks, marks


@dataclass(frozen=True)
class StartClaim:
    run_name: str
    task_id: str
    score: int
    owns: tuple[str, ...]


def start_claims(runs: Iterable[RunView], scores: dict[Node, int], leases: Iterable[PeerLease], *,
                 additive: Iterable[str] = (), now_ts: float | None = None) -> list[StartClaim]:
    """Return the tasks that can start now and yield to no other task. Highest score first.

    A claim has no path in a lease of another task and no path in a claim with a higher score. So a claim never
    waits for another claim, each yield goes to a strictly higher score, and no circle of yields can exist."""
    now_epoch = time.time() if now_ts is None else now_ts
    add = frozenset(additive)
    held = [(x.run_name, x.task_id, h) for x in leases for h in x.owns]
    found = [StartClaim(view.name, tid, scores.get((view.name, tid), 0),
                        tuple(str(p).strip() for p in task.get("owns") or () if str(p).strip()))
             for view in runs for tid, task in view.tasks.items()
             if why_not_startable(view, tid, now_epoch) is None]
    claims: list[StartClaim] = []
    for cand in sorted(found, key=lambda c: (-c.score, c.run_name, c.task_id)):
        if (not any((run, tid) != (cand.run_name, cand.task_id) and path_conflict(w, h, add)
                    for run, tid, h in held for w in cand.owns)
                and yields_to(claims, cand.owns, cand.score, additive=add) is None):
            claims.append(cand)
    return claims


def yields_to(claims: Iterable[StartClaim], owns: Iterable[str], score: int, *, additive: Iterable[str] = (),
              not_run: str | None = None) -> tuple[StartClaim, str] | None:
    """Return the first claim with a higher `score` that wants a path of `owns`, and that path, else None."""
    add = frozenset(additive)
    wanted = [str(p).strip() for p in owns if str(p).strip()]
    return next(((claim, want) for claim in claims if claim.score > score and claim.run_name != not_run
                 for want in wanted if any(path_conflict(want, h, add) for h in claim.owns)), None)


def _why_waiting(view: RunView, tid: str, score: int, leases: list[PeerLease], claims: list[StartClaim],
                 additive: tuple[str, ...], now_ts: float, lines: list[str]) -> str:
    task = view.tasks[tid]
    status = task.get("status")
    if status in ACTIVE:
        return "waits for a slot of " + " or ".join(lines) if lines else ""
    if status == "paused":
        return str(task.get("hold") or f"paused by {task.get('paused_by') or 'an operator'}")
    if status == "awaiting_review":
        return str(_not_started(task) or task.get("waiting_reason") or "waits for a review")
    why = "a request is open" if status == "request" else why_not_startable(view, tid, now_ts)
    if why is not None:
        return why
    hit = find_peer_lease_conflict(task.get("owns") or (), [x for x in leases if (x.run_name, x.task_id) != (view.name, tid)],
                                   additive=additive)
    if hit is not None:
        return f"{hit[0].run_name}:{hit[0].task_id} holds {hit[2]}"
    ahead = yields_to(claims, task.get("owns") or (), score, additive=additive)
    return f"{YIELD_REASON}{ahead[1]} to {ahead[0].run_name}:{ahead[0].task_id}" if ahead else "it can start now"


ENDED_S = 86400.0


def _ended_lately(run_dir: Path, now_ts: float) -> bool:
    try:
        return now_ts - (run_dir / "run.db").stat().st_mtime < ENDED_S and (run_dir / "control.json").is_file()
    except OSError:
        return False


def fleet_rank_rows(runs_root: Path, *, now_ts: float | None = None, entries: Iterable = (),
                    slot_lines: Callable[[str, str], list[str]] = lambda run, task: []) -> list[dict]:
    """Return one row for each open task of each live run, in the order of work. It changes no run.

    A run that ended in the last `ENDED_S` with open tasks gets one row that says so."""
    entries, now_epoch = list(entries), time.time() if now_ts is None else now_ts
    repos: dict[str, str] = {}
    empty = {"rank": 0, "priority": None, "reason": None, "needed_by": None, "pr_number": None}
    others: list[dict] = []
    down: dict[str, str] = {}
    for entry in sorted(runs_root.iterdir()) if runs_root.is_dir() else ():
        runs = entry.is_dir() and _run_is_live(entry) and _pid_schedules(entry)
        if runs or _ended_lately(entry, now_epoch):
            state = _read_run_state_ro(entry / "run.db") or {}
            meta = state.get("run")
            if not runs and isinstance(meta, dict):
                left = sum(task.get("status") not in _OPEN_NOT for task in run_view(entry.name, state).tasks.values())
                down[entry.name] = f"no process of this run works; {left} open tasks wait for its start"
                if not left or _run_is_live(entry):
                    continue
                others.append({"place": 0, "task": "", "run": entry.name, **empty, "state": "not running",
                               "why": down[entry.name], "repo": "not running"})
                continue
            repo = str(meta.get("target") or meta.get("repo") or "").strip() if isinstance(meta, dict) else ""
            if repo:
                repos.setdefault(repo_identity(repo), repo)
            else:
                others.append({"place": 0, "task": "", "run": entry.name, **empty, "state": "unreadable",
                               "why": "the database of this run cannot be read", "repo": "unreadable"})
    rows: list[dict] = []
    for repo_id, repo in repos.items():
        snap = PeerFleetMonitor(runs_root, runs_root / ".no-own-run", repo, ttl_s=0.0).snapshot(force=True)
        additive, leases = tuple(tracking.load_additive_paths(Path(repo))), list(snap.active_leases)
        scores, ranks, marks = work_order(snap.runs, snap.merged_in, leases, entries, additive=additive, now_ts=now_epoch)
        claims = start_claims(snap.runs, scores, leases, additive=additive, now_ts=now_epoch)
        views = {view.name: view for view in snap.runs}
        place = {(v.name, tid): i for v in snap.runs for i, tid in enumerate(v.order)}
        nodes = sorted(scores, key=lambda n: (-scores[n], views[n[0]].tasks[n[1]].get("status") != "awaiting_review",
                                              n[0], place.get(n, 0)))
        for i, (run, tid) in enumerate(nodes, 1):
            task, mark = views[run].tasks[tid], marks.get((run, tid))
            rows.append({
                "place": i, "task": tid, "run": run, "rank": ranks[(run, tid)],
                "state": "not running" if run in down and task.get("status") in ACTIVE else task.get("status"),
                "priority": mark.label if mark else None, "reason": mark.entry.reason if mark else None,
                "needed_by": ":".join(mark.needed_by) if mark and mark.needed_by else None,
                "pr_number": task.get("pr_number"), "repo": repo_id,
                "why": down.get(run) or _why_waiting(views[run], tid, scores[(run, tid)], leases, claims, additive,
                                                             now_epoch, slot_lines(run, tid))})
    return rows + others


def format_fleet_rank(rows: list[dict]) -> str:
    """Lay out `fleet_rank_rows` as one text table for each repository."""
    if not rows:
        return "No live run has an open task."
    heads = ("place", "task", "run", "rank", "state", "priority", "why")
    lines: list[str] = []
    for repo in dict.fromkeys(row["repo"] for row in rows):
        table = [heads, *((*(str(row[k]) for k in heads[:5]),
                           f"{row['priority']} ({row['reason']})" if row["priority"] else "", row["why"])
                          for row in rows if row["repo"] == repo)]
        widths = [max(len(line[i]) for line in table) for i in range(len(heads) - 1)]
        lines += [f"repository {repo}"]
        lines += ["  ".join([*(cell.ljust(w) for cell, w in zip(line, widths)), line[-1]]).rstrip() for line in table]
    return "\n".join(lines)
