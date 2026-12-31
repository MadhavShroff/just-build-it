"""The user's order of work for all runs (founder, 2026-12-31).

The default order is the fleet rank (`peer_coordination.fleet_ranks`). One record below the JBI home names the tasks
and runs that the user puts first. Each pass computes their prerequisites again: `deps`, `upstream_deps`, merge holds,
and the task that now holds a file that they need. An override changes the order and nothing else.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Iterator

from . import peer_coordination as pc
from .providers import redact

RECORD = "fleet-priority.json"
_DAMAGE = (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError)
_PLACE = 1_000_000          # more than any rank, so the user's place decides first. Each score is below waves.MERGE_FIRST
_PLACES = 1_000_000         # more than any number of entries

Node = pc.Node


class PriorityError(ValueError):
    """A command that the record refuses. The text names the matches."""


@dataclass(frozen=True)
class Entry:
    """One line of the user's order. `task` is empty for a whole run, with the tasks that it gets later."""
    run: str
    task: str
    reason: str
    by: str
    at: str

    @property
    def target(self) -> str:
        return f"{self.run}:{self.task}" if self.task else self.run


@dataclass(frozen=True)
class Mark:
    entry: Entry
    place: int                      # the place of the entry in the user's order
    needed_by: Node | None = None   # set for a prerequisite: a task that needs it
    chosen: bool = False            # the user named this task or its run

    @property
    def label(self) -> str:
        return "user" if self.chosen or self.needed_by is None else f"needed by {self.needed_by[1]}"


def _parse(text: str) -> list[Entry]:
    doc = json.loads(text)
    out: list[Entry] = []
    if not isinstance(doc["entries"], list):
        raise ValueError("the entries are no list")
    for row in doc["entries"]:
        entry = Entry(**{k: row[k] for k in ("run", "task", "reason", "by", "at")})
        if not all(isinstance(v, str) for v in asdict(entry).values()) or not entry.run:
            raise ValueError("an entry has a wrong field")
        "".join(asdict(entry).values()).encode()        # text that cannot be printed is damage too
        out.append(replace(entry, reason=redact(entry.reason), by=redact(entry.by)))       # also a line written by hand
    return out


class Reader:
    """Reads the record again when the file changes. One log line for each missing or damaged state."""

    def __init__(self, home: Path):
        self.path = Path(home) / RECORD
        self._sig: object = ()
        self._entries: list[Entry] = []
        self._problem = ""

    def entries(self, log: Callable[[str], object] | None = None) -> list[Entry]:
        sig: object = ()                        # a file that cannot be read now is tried again in each pass
        problem = ""
        try:
            stat = self.path.stat()
            sig = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino)
            if sig == self._sig:
                return self._entries
            self._entries = []
            self._entries = _parse(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self._entries, problem = [], f"no record {self.path.name}"
        except _DAMAGE as error:
            self._entries, problem = [], f"the record {self.path} is damaged or cannot be read ({type(error).__name__})"
            if isinstance(error, OSError):
                sig = ()
        said = f"{problem}{sig}"
        if problem and said != self._problem and log is not None:
            log(f"{problem}; the default order of work applies")
        self._sig, self._problem = sig, said if problem else ""
        return self._entries


@contextlib.contextmanager
def _locked(home: Path, *, wait: bool = True) -> Iterator[None]:
    home.mkdir(parents=True, exist_ok=True)
    with open(home / f".{RECORD}.lock", "a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _load(path: Path) -> list[Entry]:
    try:
        return _parse(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except _DAMAGE as error:
        raise PriorityError(f"{path} cannot be read ({type(error).__name__}). Repair it or move the file away, then try again.") from None


def _save(path: Path, entries: list[Entry]) -> None:
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}-{threading.get_ident()}")
    try:
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"schema": 1, "entries": [asdict(e) for e in entries]}, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def live_runs(runs_root: Path) -> list[tuple[str, str, dict[str, str]]]:
    """Return (directory name, title, {task: status}) for each live run. Read-only."""
    out = []
    for entry in sorted(runs_root.iterdir()) if runs_root.is_dir() else ():
        if entry.is_dir() and pc._run_is_live(entry):
            state = pc._read_run_state_ro(entry / "run.db") or {}
            run, plan = state.get("run"), state.get("plan")
            tasks = plan.get("tasks") if isinstance(plan, dict) else None
            tasks = tasks if isinstance(tasks, dict) else {}
            out.append((entry.name, str(run.get("name") or "") if isinstance(run, dict) else "",
                        {tid: str(doc.get("status")) for tid, doc in tasks.items() if isinstance(doc, dict)}))
    return out


def by_directory(text: str, runs: Iterable[tuple[str, str, dict[str, str]]]) -> str:
    """Replace the title of a run in `title` or `title:task` by its directory name, as the record holds it."""
    run_part, colon, task = text.rpartition(":")
    names = {name for name, title, _tasks in runs if title and title == (run_part if colon else text)}
    return text if len(names) != 1 else f"{names.pop()}:{task}" if colon else names.pop()


def resolve(targets: Iterable[str], runs: Iterable[tuple[str, str, dict[str, str]]]) -> list[Node]:
    """Turn each `task`, `run:task` or run name into one (run, task). `runs` holds (directory name, title, statuses)."""
    known = list(runs)
    out: list[Node] = []
    for text in targets:
        run_part, colon, task_part = text.rpartition(":")
        hits = [(name, "") for name, title, _tasks in known if not colon and text in (name, title)]
        states = [(name, task_part, tasks[task_part]) for name, title, tasks in known
                  if task_part in tasks and (not colon or run_part in (name, title))]
        hits += [(name, tid) for name, tid, status in states if status not in ("merged", "skipped")]
        if len(hits) > 1:
            raise PriorityError(f"{text!r} is ambiguous. Matches: "
                                + ", ".join(f"{r}:{t}" if t else f"run {r}" for r, t in hits))
        if not hits:
            ended = ", ".join(f"{r}:{t} is {s}" for r, t, s in states)
            near = [f"{name}:{tid}" for name, _title, tasks in known for tid, status in tasks.items()
                    if status not in ("merged", "skipped") and task_part.lower() in tid.lower()][:10]
            raise PriorityError(f"{text!r} is no open task and no live run. "
                                + (ended or "Matches: " + (", ".join(near) or "none")))
        if hits[0] not in out:
            out.append(hits[0])
    return out


def add(home: Path, nodes: list[Node], *, reason: str, by: str, top: bool = False) -> list[Entry]:
    """Put `nodes` after the present entries, or before them with `top`. A second entry for one target is not made:
    without `top` it keeps its place and gets the new reason."""
    at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    fresh = [Entry(run, task, redact(reason), redact(by), at) for run, task in nodes]
    with _locked(home):
        old = _load(home / RECORD)
        by_node = {(e.run, e.task): e for e in fresh}
        if top:
            entries = fresh + [e for e in old if (e.run, e.task) not in by_node]
        else:
            entries = [by_node.pop((e.run, e.task), e) for e in old] + list(by_node.values())
        _save(home / RECORD, entries)
    return entries


def remove(home: Path, targets: Iterable[str] | None) -> list[Entry]:
    """Remove the named entries, or each entry for None. A name that fits no entry, or two, is refused."""
    with _locked(home):
        if targets is None:
            _save(home / RECORD, [])            # this also repairs a damaged record
            return []
        old = _load(home / RECORD)
        gone: list[Entry] = []
        for text in targets:
            hits = [e for e in old if text in (e.target, e.task or e.run)]
            if len(hits) != 1:
                raise PriorityError(f"{text!r} fits {len(hits)} entries. Entries: "
                                    + (", ".join(e.target for e in hits or old) or "none"))
            gone += hits
        entries = [e for e in old if e not in gone]
        _save(home / RECORD, entries)
    return entries


def drop_ended(home: Path, ended: set[Node]) -> str:
    """Take out the entries of tasks that are merged or skipped. A later retry does not bring the priority back.

    A scheduler calls this, so it never waits and never raises: the next pass tries again. Return the fault, or ""."""
    try:
        with _locked(home, wait=False):
            old = _load(home / RECORD)
            entries = [e for e in old if not e.task or (e.run, e.task) not in ended]
            if entries != old:
                _save(home / RECORD, entries)
    except BlockingIOError:                     # a command writes now
        pass
    except (OSError, PriorityError) as error:
        return f"the record {home / RECORD} keeps an ended task ({type(error).__name__}); the order does not change"
    return ""


def marks(entries: Iterable[Entry], runs: Iterable[pc.RunView], merged_in: Iterable[tuple[str, frozenset[str]]],
          holders: Callable[[Node], list[Node]]) -> dict[Node, Mark]:
    """Return the overridden open tasks. Each task gets the first place that reaches it, so a circle ends.

    `holders` comes from `peer_coordination.holder_finder`. It also gives the holder of a path of a task that
    cannot start yet."""
    entries = list(entries)
    if not entries:
        return {}
    views = {view.name: view for view in runs}
    children, is_open = pc.dependents(views.values(), merged_in)
    needs: dict[Node, list[Node]] = {}
    for dep, waiting in children.items():
        for node in waiting:
            needs.setdefault(node, []).append(dep)
    named: list[tuple[int, Entry, list[Node]]] = []
    for place, entry in enumerate(entries):
        ids = [entry.task] if entry.task else list(views[entry.run].tasks) if entry.run in views else []
        named.append((place, entry, [(entry.run, tid) for tid in ids if is_open.get((entry.run, tid))]))
    everyone = {node for _place, _entry, nodes in named for node in nodes}
    out: dict[Node, Mark] = {}
    for place, entry, nodes in named:
        for node in nodes:
            out.setdefault(node, Mark(entry, place, chosen=True))
        for root in nodes:
            stack, seen = [root], {root}
            while stack:
                node = stack.pop()
                for other in [*needs.get(node, ()), *holders(node)]:
                    if other not in seen and is_open.get(other):
                        seen.add(other)
                        stack.append(other)
                        mark = Mark(entry, place, root, other in everyone)
                        if out.setdefault(other, mark).place == place and out[other].needed_by is None:
                            out[other] = mark           # a task of a chosen run that another task of it waits for
    return out


def scores(ranks: dict[Node, int], found: dict[Node, Mark]) -> dict[Node, int]:
    """Return one number for each task, for use where the rank is used: the user's place, a prerequisite first, the rank."""
    out = dict(ranks)
    for node, mark in found.items():
        if node in out:
            out[node] += _PLACE * (2 * (_PLACES - mark.place) + (mark.needed_by is not None))
    return out
