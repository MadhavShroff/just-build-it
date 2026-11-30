"""Named queries over a loaded DAG (founder, 2026-11-30: "store the DAG ... and then kinda query it").

Each query reads the plan that `dag_loader.load` returns, so it works on a v1 and a v2 file alike, and
returns plain JSON-ready data. `python3 -m jbi.dag_tool query <file> <name> [arg]` prints it. The outcome
deck, the verifier and the DAG writer's self-checks use the same functions.
"""
from __future__ import annotations

from typing import Any, Callable

from .waves import _paths_overlap


def _tasks(plan: dict) -> list[dict]:
    return [plan["tasks"][tid] for tid in plan["order"]]


def owners(plan: dict, path: str) -> list[str]:
    """The tasks whose owned paths overlap `path` (a file, a directory or a glob)."""
    return [t["id"] for t in _tasks(plan) if any(_paths_overlap(path, own) for own in t.get("owns") or ())]


def shared(plan: dict, _arg: str | None = None) -> list[dict]:
    """Each owned path that two or more tasks hold, with the tasks, in plan order."""
    seen: dict[str, list[str]] = {}
    for t in _tasks(plan):
        for own in t.get("owns") or ():
            seen.setdefault(own, []).append(t["id"])
    return [{"path": p, "tasks": ids} for p, ids in seen.items() if len(ids) > 1]


def deps(plan: dict, tid: str) -> dict:
    """The tasks `tid` waits for (transitively), and the tasks that wait for `tid`."""
    tasks = plan["tasks"]
    if tid not in tasks:
        raise KeyError(f"unknown task '{tid}'")

    def walk(start: str, step: Callable[[str], list[str]]) -> list[str]:
        out: list[str] = []
        frontier = step(start)
        while frontier:
            nxt = []
            for x in frontier:
                if x not in out:
                    out.append(x)
                    nxt.extend(step(x))
            frontier = nxt
        return [x for x in plan["order"] if x in out]

    before = walk(tid, lambda x: list(tasks[x].get("deps") or ()))
    after = walk(tid, lambda x: [t for t in plan["order"] if x in (tasks[t].get("deps") or ())])
    return {"task": tid, "waits_for": before, "needed_by": after,
            "outside": list(tasks[tid].get("upstream_deps") or ())}


def trace(plan: dict, _arg: str | None = None) -> list[dict]:
    """Each behaviour, the task that proves it, and the test titles that prove it (v2 tasks only)."""
    rows = []
    for t in _tasks(plan):
        for b in t.get("behaviours") or ():
            if isinstance(b, dict):
                rows.append({"behaviour": b["id"], "case": b.get("case_id"), "task": t["id"],
                             "tests": [d.get("title") for d in b.get("tests") or ()]})
    return rows


def untested(plan: dict, _arg: str | None = None) -> list[str]:
    """Tasks that prove no behaviour with a named test. Every v1 task is in this list."""
    return [t["id"] for t in _tasks(plan)
            if not any(isinstance(b, dict) and b.get("tests") for b in t.get("behaviours") or ())]


def held(plan: dict, _arg: str | None = None) -> list[dict]:
    """Tasks that start paused because they wait on an unmerged outside task (`pending_deps`)."""
    return [{"task": t["id"], "hold": t["hold"]} for t in _tasks(plan) if t.get("hold")]


def files(plan: dict, tid: str) -> dict:
    """What one task may change, create and only read."""
    t = plan["tasks"][tid]
    return {"task": tid, "owns": list(t.get("owns") or ()), "creates": list(t.get("creates") or ()),
            "read_only": list(t.get("read_only") or ())}


QUERIES: dict[str, tuple[Callable[..., Any], bool, str]] = {
    "owners": (owners, True, "<path>: the tasks that may change this path"),
    "shared": (shared, False, "every path that two or more tasks own"),
    "deps": (deps, True, "<task>: what it waits for and what waits for it"),
    "trace": (trace, False, "behaviour -> task -> test titles"),
    "untested": (untested, False, "tasks that prove no behaviour with a named test"),
    "held": (held, False, "tasks paused on an unmerged outside task"),
    "files": (files, True, "<task>: owns, creates and read_only"),
}


def run(plan: dict, name: str, arg: str | None) -> Any:
    if name not in QUERIES:
        raise KeyError(f"unknown query '{name}'; the queries are: {', '.join(QUERIES)}")
    fn, needs_arg, _ = QUERIES[name]
    if needs_arg and not arg:
        raise KeyError(f"query '{name}' needs an argument: {QUERIES[name][2]}")
    return fn(plan, arg) if needs_arg else fn(plan)
