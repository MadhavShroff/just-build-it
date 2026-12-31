"""Plan validation and wave compilation.

A plan is an ordered list of task dicts. `compile_plan` validates the list, computes
Kahn topological levels in plan order, and returns the `plan` section of the state
document. A wave groups tasks for display only: the scheduler starts a task as soon
as its own dependencies are merged (`ready_tasks`).
"""

from __future__ import annotations

import fnmatch
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import models, rigor
from .protocol import TASK_ID, ProtocolError
from .worktrees import _companion_owned

REQUIRED = ("id", "title", "goal", "deps", "acceptance")
DONE = "merged"

STAGE_ETA_SECONDS: dict[str, int] = {
    "implement": 180,
    "acceptance": 30,
    "verify": 60,
    "review": 45,
    "security": 45,
    "merge": 60,
}
OWNS_FILE_ETA_SECONDS = 15
EFFORT_ETA_SECONDS: dict[str, int] = {
    "XS": 180,
    "S": 300,
    "M": 600,
    "L": 900,
    "XL": 1200,
}
OPTIONAL_TASK_META = (
    "node", "batch", "owner", "path", "spec", "deliverable",
    "effort", "eta_s", "estimated_seconds", "consumers", "prTag", "prTitle", "number",
    "upstream_deps", "spec_details", "contracts", "invariants", "test_cases", "done_criteria",
    "complexity", "services", "service_overrides", "service_ports", "dry_run_required", "llm_methodology_audit", "no_tests_ok",
    # Schema v2 (docs/DAG-WRITER-REQUIREMENTS.md): the owned-path kinds, the files a task
    # creates, the behaviours with their test descriptors, the test files the implementer may
    # not edit, and the just-in-time steps file. The brief and the verifier read them.
    "owns_spec", "creates", "distinct_from", "behaviours", "reads", "read_only", "steps", "tier2",
    "tier", "size", "epic", "kind",
    "hold", "needs_env", "notes", "ci_machinery", "size_reason", "allow_conflict_reason", "split_plan",
)


def normalize(task: dict) -> dict:
    """Return a task with every field the state document expects."""
    out = {
        "id": task["id"], "title": task["title"].strip(), "goal": task["goal"].strip(),
        "deps": list(task.get("deps", [])), "acceptance": task["acceptance"].strip(),
        "owns": list(task.get("owns", [])), "components": list(task.get("components", [])),
        "wave": 0, "status": "blocked", "stage": None, "attempts": 0,
        # A DAG node's routing override must survive compilation. The supervisor
        # reads the compiled plan, so an override dropped here is an override the
        # runtime never sees: a pinned node would run on the account preference instead.
        "override": dict(task.get("override") or {}),
        "branch": f"jbi/{task['id']}", "commit": None, "receipt": None,
    }
    for key in OPTIONAL_TASK_META:
        if key in task and task[key] is not None:
            out[key] = list(task[key]) if key == "reads" and isinstance(task[key], list) else task[key]
    return out


def validate(tasks: list[dict]) -> None:
    if not tasks:
        raise ProtocolError("conflict", "The plan has no tasks.")
    seen: set[str] = set()
    for index, task in enumerate(tasks):
        missing = [f for f in REQUIRED if f not in task]
        if missing:
            raise ProtocolError("conflict", f"Task {index + 1} lacks {', '.join(missing)}.", task=index)
        tid = task["id"]
        if not isinstance(tid, str) or not TASK_ID.match(tid):
            raise ProtocolError("conflict", f"Task id {tid!r} must match {TASK_ID.pattern}.", task=tid)
        if tid in seen:
            raise ProtocolError("conflict", f"Task id {tid!r} appears twice.", task=tid)
        seen.add(tid)
        for name in ("title", "goal", "acceptance"):
            if not isinstance(task[name], str) or not task[name].strip():
                raise ProtocolError("conflict", f"Task {tid!r} needs a non-empty {name}.", task=tid)
        for path in task.get("owns", []):
            if not isinstance(path, str) or path.startswith("/") or ".." in path.split("/") or "\\" in path:
                raise ProtocolError("conflict", f"Task {tid!r} owns an unsafe path {path!r}.", task=tid)
        if "reads" in task and task["reads"] is not None:
            if not isinstance(task["reads"], list):
                raise ProtocolError("conflict", f"Task {tid!r} has a bad reads list.", task=tid)
            for path in task["reads"]:
                if (not isinstance(path, str) or not path.strip()
                        or path.startswith("/") or ".." in path.split("/") or "\\" in path):
                    raise ProtocolError("conflict", f"Task {tid!r} reads an unsafe path {path!r}.", task=tid)
    for task in tasks:
        deps = task["deps"]
        if not isinstance(deps, list) or len(set(deps)) != len(deps):
            raise ProtocolError("conflict", f"Task {task['id']!r} has a bad or repeated dependency list.")
        for dep in deps:
            if dep == task["id"]:
                raise ProtocolError("conflict", f"Task {dep!r} depends on itself.", cycle=[dep, dep])
            if dep not in seen:
                raise ProtocolError("conflict", f"Task {task['id']!r} depends on unknown task {dep!r}.")
    cycle = find_cycle({t["id"]: t["deps"] for t in tasks})
    if cycle:
        raise ProtocolError("conflict", "Dependency cycle: " + " -> ".join(cycle), cycle=cycle)


def find_cycle(deps: dict[str, list[str]]) -> list[str] | None:
    """Return one closed cycle such as [a, b, a], or None. Iterative, so deep plans are safe."""
    colour = {node: 0 for node in deps}          # 0 new, 1 on stack, 2 done
    for root in deps:
        if colour[root]:
            continue
        stack, path = [(root, iter(deps[root]))], [root]
        colour[root] = 1
        while stack:
            node, children = stack[-1]
            child = next(children, None)
            if child is None:
                colour[node] = 2
                stack.pop()
                path.pop()
            elif colour[child] == 1:
                return path[path.index(child):] + [child]
            elif colour[child] == 0:
                colour[child] = 1
                stack.append((child, iter(deps[child])))
                path.append(child)
    return None


def levels(tasks: list[dict]) -> list[list[str]]:
    """Kahn topological levels, each level in plan order."""
    order = [t["id"] for t in tasks]
    pending = {t["id"]: set(t["deps"]) for t in tasks}
    result: list[list[str]] = []
    done: set[str] = set()
    while len(done) < len(order):
        level = [tid for tid in order if tid not in done and pending[tid] <= done]
        if not level:
            raise ProtocolError("conflict", "The plan has a cycle.")
        result.append(level)
        done.update(level)
    return result


def _manual_waves(groups: object, ordered_ids: list[str]) -> list[list[str]] | None:
    """The document's manual wave groups when they are usable, else None.

    A group list is usable when every entry is a list of known task ids and no
    id repeats. Tasks the groups never name are appended as their own trailing
    wave in document order, so a partial manual layout never strands a task
    without a wave (M1)."""
    if not isinstance(groups, list) or not groups:
        return None
    if not all(isinstance(group, list) for group in groups):
        return None
    known = set(ordered_ids)
    seen: set[str] = set()
    waves: list[list[str]] = []
    for group in groups:
        named = [str(tid) for tid in group]
        if any(tid not in known or tid in seen for tid in named):
            return None
        seen.update(named)
        waves.append(named)
    rest = [tid for tid in ordered_ids if tid not in seen]
    if rest:
        waves.append(rest)
    return waves


def compile_plan(tasks: list[dict] | dict, revision: int = 1) -> dict:
    explicit_waves: list[list[str]] | None = None
    if isinstance(tasks, dict):
        # Manual wave_groups are honored whenever they are usable, in explicit
        # and in auto mode alike: the DAG author's grouping is the plan (M1).
        raw_items = tasks.get("tasks")
        if isinstance(raw_items, dict):
            ordered_ids = list(tasks.get("order") or raw_items.keys())
        elif isinstance(raw_items, list):
            ordered_ids = [t["id"] for t in raw_items if isinstance(t, dict) and "id" in t]
        else:
            ordered_ids = []
        explicit_waves = _manual_waves(tasks.get("wave_groups"), ordered_ids)
        if isinstance(raw_items, dict):
            order = tasks.get("order") or list(raw_items)
            tasks = [raw_items[tid] for tid in order]
        elif isinstance(raw_items, list):
            tasks = raw_items
        else:
            tasks = []
    validate(tasks)
    normalized = {t["id"]: normalize(t) for t in tasks}
    waves = explicit_waves if explicit_waves is not None else levels(tasks)
    for number, wave in enumerate(waves, start=1):
        for tid in wave:
            normalized[tid]["wave"] = number
    for task in normalized.values():
        # A task held by a pending outside dependency starts paused (dag_loader._apply_pending_deps).
        task["status"] = "paused" if task.get("hold") else ("ready" if not task["deps"] else "blocked")
    return {"revision": revision, "tasks": normalized, "order": [t["id"] for t in tasks], "waves": waves}


def ready_tasks(plan: dict) -> list[str]:
    """Tasks whose dependencies are all merged and that have not started.

    `waiting-model` is eligible again: a task that waits for a pinned model is
    not started and not failed, so the next pump must offer it to the scheduler
    again. The supervisor re-checks the pin each time, so a task that is still
    blocked simply waits again.
    """
    tasks = plan.get("tasks", {})
    return [tid for tid in plan.get("order", [])
            if tasks[tid]["status"] in ("blocked", "ready", "waiting-model")
            and all(tasks[d]["status"] == DONE for d in tasks[tid]["deps"])]


def awaiting_review_tasks(plan: dict) -> list[str]:
    """Tasks that passed implement and host acceptance and await review-gate models."""
    tasks = plan.get("tasks", {})
    return [tid for tid in plan.get("order", [])
            if tasks[tid].get("status") == "awaiting_review"
            and all(tasks[d]["status"] == DONE for d in tasks[tid].get("deps", ()))]


def _norm_own(path: str) -> str:
    p = path.strip()
    while p.startswith("./"):
        p = p[2:]
    return p.rstrip("/") or p


def _is_universal_own(path: str) -> bool:
    return _norm_own(path) in ("*", "**", "**/*")


def _has_glob(segment: str) -> bool:
    return any(ch in segment for ch in ("*", "?", "["))


def _segments_overlap(a: str, b: str) -> bool:
    if a == b or a == "*" or b == "*":
        return True
    if not _has_glob(a) and not _has_glob(b):
        return False
    if not _has_glob(a):
        return fnmatch.fnmatchcase(a, b)
    if not _has_glob(b):
        return fnmatch.fnmatchcase(b, a)
    if "[" not in a and "[" not in b and "?" not in a and "?" not in b:
        pa, tail_a = a.split("*", 1)[0], a.rsplit("*", 1)[-1]
        pb, tail_b = b.split("*", 1)[0], b.rsplit("*", 1)[-1]
        return (pa.startswith(pb) or pb.startswith(pa)) and (tail_a.endswith(tail_b) or tail_b.endswith(tail_a))
    return True


def _can_be_directory(segments: list[str], raw: str) -> bool:
    if raw.endswith("/"):
        return True
    last = segments[-1]
    if last in ("*", "**"):
        return True
    if _has_glob(last):
        suffix = last.rsplit("*", 1)[-1]
        return "." not in suffix
    return "." not in last


def _paths_overlap(raw_a: str, raw_b: str) -> bool:
    a = _norm_own(raw_a)
    b = _norm_own(raw_b)
    if not a or not b:
        return False
    if a == b or _is_universal_own(a) or _is_universal_own(b):
        return True
    if not _has_glob(a) and not _has_glob(b):
        if a.startswith(b + "/") or b.startswith(a + "/"):
            return True
        if raw_a.strip().endswith("/") or raw_b.strip().endswith("/"):
            return False
        return _companion_owned(a, (b,)) or _companion_owned(b, (a,))

    segs_a = [s for s in a.split("/") if s]
    segs_b = [s for s in b.split("/") if s]
    dir_a = _can_be_directory(segs_a, raw_a.strip())
    dir_b = _can_be_directory(segs_b, raw_b.strip())
    memo: dict[tuple[int, int], bool] = {}

    def match(i: int, j: int) -> bool:
        state = (i, j)
        if state in memo:
            return memo[state]
        if i == len(segs_a) or j == len(segs_b):
            res = True
        elif segs_a[i] == "**" and segs_b[j] == "**":
            res = match(i + 1, j) or match(i, j + 1) or match(i + 1, j + 1)
        elif segs_a[i] == "**":
            can_consume_b = (i + 1 == len(segs_a)) or (j + 1 < len(segs_b)) or dir_b
            res = match(i + 1, j) or (can_consume_b and match(i, j + 1))
        elif segs_b[j] == "**":
            can_consume_a = (j + 1 == len(segs_b)) or (i + 1 < len(segs_a)) or dir_a
            res = match(i, j + 1) or (can_consume_a and match(i + 1, j))
        elif _segments_overlap(segs_a[i], segs_b[j]):
            res = match(i + 1, j + 1)
        else:
            res = False
        memo[state] = res
        return res

    return match(0, 0)


def _is_additive_own(path: str, additive: Iterable[str] | None) -> bool:
    if not additive:
        return False
    norm = _norm_own(path)
    if not norm or _is_universal_own(norm):
        return False
    if _has_glob(norm):
        return norm in set(additive)
    for pattern in additive:
        if norm == pattern:
            return True
        if _has_glob(pattern) and fnmatch.fnmatchcase(norm, pattern):
            return True
    return False


def _owns_overlap(mine_raw: Iterable[str], theirs_raw: Iterable[str],
                  additive: Iterable[str] | None = None) -> bool:
    from . import tracking

    mine = [p for p in mine_raw if isinstance(p, str) and p.strip()]
    theirs = [p for p in theirs_raw if isinstance(p, str) and p.strip()]
    if any(_is_universal_own(p) for p in mine) or any(_is_universal_own(p) for p in theirs):
        return True
    if not mine or not theirs:
        return False
    add_norm = tuple(_norm_own(p) for p in additive if isinstance(p, str) and p.strip()) if additive else ()
    for a in mine:
        for b in theirs:
            if _paths_overlap(a, b):
                if add_norm and _is_additive_own(a, add_norm) and _is_additive_own(b, add_norm):
                    continue
                # The lease table permits this pair, so the scheduler must not hold the task for it.
                if add_norm and (tracking._concrete_additive_vs_sibling_glob(_norm_own(a), _norm_own(b), add_norm)
                                 or tracking._concrete_additive_vs_sibling_glob(_norm_own(b), _norm_own(a), add_norm)):
                    continue
                return True
    return False


def owns_conflict(plan: dict, tid: str, running: Iterable[str],
                  additive: Iterable[str] | None = None) -> str | None:
    """Return a running task that owns a path overlapping `tid`, or None."""
    mine = plan["tasks"][tid].get("owns") or []
    for other in running:
        if other != tid and _owns_overlap(mine, plan["tasks"][other].get("owns") or [], additive=additive):
            return other
    return None


def detect_wave_owns_conflicts(plan: dict[str, Any], *,
                               additive: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Return every pair of parallel tasks in the same wave whose non-additive `owns` paths overlap
    and neither task carries `allow_conflict_reason`."""
    tasks = plan.get("tasks") or {}
    conflicts: list[dict[str, Any]] = []
    for wave_num, wave_ids in enumerate(plan.get("waves") or (), start=1):
        valid = [tid for tid in wave_ids if tid in tasks]
        for i, a in enumerate(valid):
            owns_a = tasks[a].get("owns") or ()
            reason_a = str(tasks[a].get("allow_conflict_reason") or "").strip()
            for b in valid[i + 1:]:
                owns_b = tasks[b].get("owns") or ()
                reason_b = str(tasks[b].get("allow_conflict_reason") or "").strip()
                if reason_a or reason_b:
                    continue
                if _owns_overlap(owns_a, owns_b, additive=additive):
                    conflicts.append({"wave": wave_num, "task_a": a, "task_b": b})
    return conflicts


def transitive_dependents(plan: dict[str, Any]) -> dict[str, int]:
    """Return for every task in `plan['tasks']` the count of unique active downstream tasks."""
    tasks = plan.get("tasks") or {}
    if not tasks:
        return {}
    children: dict[str, list[str]] = {tid: [] for tid in tasks}
    for tid, task in tasks.items():
        for dep in (task or {}).get("deps") or ():
            if dep in children:
                children[dep].append(tid)
    done_like = (DONE, "skipped")
    counts: dict[str, int] = {}
    for root in tasks:
        visited: set[str] = set()
        stack = list(children[root])
        active = 0
        while stack:
            node = stack.pop()
            if node == root or node in visited:
                continue
            visited.add(node)
            if (tasks.get(node) or {}).get("status") not in done_like:
                active += 1
            stack.extend(children[node])
        counts[root] = active
    return counts


READY_AGE_WINDOW_S = 2 * 3600


def _parse_iso_epoch(raw: object) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _ready_age_points(task: dict[str, Any], now_epoch: float) -> int:
    """Return one aging point for each full 2 hours that `task` has waited as ready."""
    not_started = task.get("not_started")
    raw = (
        task.get("ready_since")
        or (not_started.get("since") if isinstance(not_started, dict) else None)
        or task.get("awaiting_review_since")
    )
    since = _parse_iso_epoch(raw)
    if since is None:
        return 0
    return max(0, int((now_epoch - since) // READY_AGE_WINDOW_S))


def _stage_progress(task: dict[str, Any], config: dict[str, Any] | None) -> int:
    """Count completed pipeline stages so tasks nearer to merge rank ahead."""
    override = task.get("override") or {}
    if config and "rigor" in config and "profile" in config:
        level, _ = rigor.effective(task, config)
    else:
        level = str(override.get("rigor") or (config or {}).get("rigor") or "high")
    if level not in rigor.PIPELINES:
        level = "high"
    if "resume_after" in task:
        resume_after = task.get("resume_after")
        if not resume_after:
            return 0
        aliases = getattr(rigor, "_LEGACY_STAGE_ALIASES", {})
        name = aliases.get(str(resume_after), str(resume_after))
        idx = rigor.stage_index(level, name)
        return idx + 1 if idx >= 0 else 1
    stages = task.get("stages") or {}
    if isinstance(stages, dict):
        return sum(1 for v in stages.values() if isinstance(v, dict) and v.get("status") == "passed")
    return 0


def prioritize_ready(plan: dict[str, Any], ready_ids: Iterable[str] | None = None,
                     config: dict[str, Any] | None = None,
                     lease_waiters: dict[str, int] | None = None,
                     *, now_ts: float | None = None) -> list[str]:
    """Order ready tasks by blocked waiters and DAG descendants, or legacy HOL order when `lease_waiters` is None.

    When `lease_waiters` is provided, each task ranks by `(-blocked_total, -dag_descendants, -stage_progress, index)`
    where `blocked_total = lease_waiters[id] + (dag_descendants if dag_descendants >= 3 else 0) + age_points`
    and `age_points` adds one point per 2 hours ready so tasks with no waiters do not starve. When `lease_waiters`
    is None, the order stays unchanged from the HOL/finish-first/critical-path/node-grouped order.

    With `wave_gate` set, a task waits until every task of every earlier wave has
    finished or was skipped: the DAG author's wave_groups become a hard barrier
    (audit M1). Off by default, so a run keeps draining ready work across waves."""
    tasks = plan.get("tasks") or {}
    order = plan.get("order") or list(tasks)
    index_map = {tid: idx for idx, tid in enumerate(order)}
    candidates = list(ready_tasks(plan) if ready_ids is None else ready_ids)
    if config and config.get("wave_gate") and len(candidates) > 1:
        done_like = (DONE, "skipped")
        wave_of = plan.get("waves") or []
        for tid in list(candidates):
            wave = int((tasks.get(tid) or {}).get("wave") or 1)
            if any((tasks.get(x) or {}).get("status") not in done_like
                   for group in wave_of[:max(0, wave - 1)] for x in group):
                candidates.remove(tid)
    if len(candidates) <= 1:
        return candidates
    desc = transitive_dependents(plan)
    if lease_waiters is not None:
        now_epoch = time.time() if now_ts is None else float(now_ts)

        def waiter_key(tid: str) -> tuple[int, int, int, int]:
            task = tasks.get(tid) or {}
            d = desc.get(tid, 0)
            waiters = max(0, int(lease_waiters.get(tid) or 0))
            blocked_total = waiters + (d if d >= 3 else 0) + _ready_age_points(task, now_epoch)
            progress = _stage_progress(task, config)
            return (-blocked_total, -d, -progress, index_map.get(tid, 0))

        out = sorted(candidates, key=waiter_key)
    else:
        cp = set(critical_path(plan, config=config).get("path") or ())

        def sort_key(tid: str) -> tuple[int, int, int, int, int]:
            task = tasks.get(tid) or {}
            d = desc.get(tid, 0)
            hol_tier = -d if d >= 3 else 0
            finish_boost = 0 if int(task.get("attempts") or 0) > 0 else 1
            on_cp = 0 if tid in cp else 1
            return (hol_tier, finish_boost, on_cp, -d, index_map.get(tid, 0))

        ranked = sorted(candidates, key=sort_key)
        front = [tid for tid in ranked if desc.get(tid, 0) >= 3]
        rest_grouped: dict[str, list[str]] = {}
        for tid in ranked:
            if desc.get(tid, 0) < 3:
                node = str((tasks.get(tid) or {}).get("node") or tid)
                rest_grouped.setdefault(node, []).append(tid)
        # Only `< 3`-descendant tasks group by node so a sibling never jumps ahead of a `>= 3` blocker.
        out = [*front, *(tid for group in rest_grouped.values() for tid in group)]
    # A stop took these from the merge step. They go first, or a task that has only started takes a path
    # that they own and an approved PR waits for it (2026-12-25: S01-FX1 behind D09-B3b).
    out.sort(key=lambda tid: not _stopped_at_merge(tasks.get(tid) or {}))
    # A restart releases every path. A task that waited for the paths of another ready task goes after it
    # (2026-12-27: C01-B3a took the paths of S04-B3b, which was next for the model).
    for tid in list(out):
        found = _HOLDER_RE.match(str(((tasks.get(tid) or {}).get("not_started") or {}).get("reason") or ""))
        holder = found.group(1) if found else None
        if holder in out and out.index(holder) > out.index(tid):
            out.remove(tid)
            out.insert(out.index(holder) + 1, tid)
    return out


_HOLDER_RE = re.compile(r"(\S+) holds ")


def _stopped_at_merge(task: dict[str, Any]) -> bool:
    return task.get("stage") == "merge" and bool(task.get("resume_after"))


MERGE_FIRST = 10 ** 15      # more than any other score: a task that only needs its merge goes before all other work


def merge_ready(task: dict[str, Any], config: dict[str, Any] | None) -> bool:
    """True when `task` passed its reviews and only needs the merge."""
    if task.get("status") in ("merging", "queued"):
        return True
    if task.get("status") in ("running", "verifying") or not task.get("resume_after"):
        return False
    level = (rigor.effective(task, config)[0] if config and "rigor" in config and "profile" in config
             else str((task.get("override") or {}).get("rigor") or (config or {}).get("rigor") or "high"))
    due = rigor.next_stage(level if level in rigor.PIPELINES else "high", str(task["resume_after"]))
    return _stopped_at_merge(task) or due is None or due.role == "merge"


def wave_preflight(plan: dict[str, Any], wave_number: int, *,
                   open_requests: Iterable[dict[str, Any]] = (),
                   repo: Path | None = None, base_branch: str | None = None,
                   required_tools: Iterable[str] = ()) -> dict[str, Any]:
    """Deterministic Wave Preflight Gate before starting Wave `wave_number`.

    `open_requests` is the one open-request parameter: a list of dicts with
    `id`, `status`, `task` or `node`, `blocking`, `urgency` and `title`.
    """
    tasks = plan.get("tasks") or {}
    raw_waves = plan.get("waves") or []
    blockers: list[str] = []
    warnings: list[str] = []
    if wave_number < 1 or wave_number > len(raw_waves):
        blockers.append(f"wave {wave_number} does not exist (plan has {len(raw_waves)} wave(s))")
        return {"ok": False, "wave": wave_number, "blockers": blockers, "warnings": warnings}

    wave_ids = [tid for tid in raw_waves[wave_number - 1] if tid in tasks]
    wave_set = set(wave_ids)
    wave_nodes = {str(tasks[tid].get("node") or tid) for tid in wave_ids}

    for tid in wave_ids:
        for dep in tasks[tid].get("deps") or ():
            if dep not in wave_set and dep in tasks and tasks[dep].get("status") != DONE:
                blockers.append(f"task {tid} depends on unmerged upstream task {dep} ({tasks[dep].get('status')})")

    for request in open_requests:
        if not isinstance(request, dict):
            continue
        status = str(request.get("status") or "open").lower()
        if status in ("resolved", "closed", "dismissed", "answered", "superseded"):
            continue
        target = str(request.get("task") or request.get("node") or "")
        blocking = bool(request.get("blocking")) or str(request.get("urgency") or "").lower() == "blocker"
        if blocking or (target and (target in wave_set or target in wave_nodes)):
            did = request.get("id") or "unknown"
            title = str(request.get("title") or "")[:80]
            blockers.append(f"open request {did} blocks wave {wave_number}: {title}")

    for conflict in detect_wave_owns_conflicts(plan):
        if conflict["wave"] == wave_number:
            warnings.append(f"overlapping owns in wave {wave_number}: {conflict['task_a']} and {conflict['task_b']}")

    if repo is not None and base_branch:
        from . import worktrees as wt
        if wt.head(Path(repo), base_branch) is None:
            blockers.append(f"base branch {base_branch!r} has no commit in {repo}")

    for tool in required_tools:
        if isinstance(tool, str) and tool.strip() and shutil.which(tool.strip()) is None:
            blockers.append(f"required tool {tool.strip()!r} is missing from PATH")

    return {"ok": not blockers, "wave": wave_number, "blockers": blockers, "warnings": warnings}


def _stage_wall_seconds(stage: rigor.Stage) -> int:
    # The three DeepSeek review stages run in parallel with review-cascade.
    if stage.name in rigor.REVIEW_DEEPSEEK_STAGES:
        return 0
    return STAGE_ETA_SECONDS.get(stage.role, 45)


def estimate_task_seconds(task: dict[str, Any], config: dict[str, Any] | None = None) -> tuple[int, int]:
    """Return (total_eta_s, remaining_eta_s) for one task from its rigor pipeline and owned paths."""
    cfg = {"rigor": "high", "profile": "balanced", **(config or {})}
    level, _ = rigor.effective(task, cfg)
    stages = rigor.pipeline(level)
    owns_bonus = min(120, len(task.get("owns") or ()) * OWNS_FILE_ETA_SECONDS)

    explicit = task.get("eta_s") or task.get("estimated_seconds")
    effort = str(task.get("effort") or "").upper()
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool) and explicit > 0:
        total = int(round(float(explicit)))
    elif effort in EFFORT_ETA_SECONDS:
        total = EFFORT_ETA_SECONDS[effort]
    else:
        total = sum(_stage_wall_seconds(s) for s in stages) + owns_bonus

    status = task.get("status")
    if status in (DONE, "skipped"):
        return total, 0

    recorded = task.get("stages") or {}
    if not recorded:
        return total, total

    elapsed_est = 0
    for stage in stages:
        wall = _stage_wall_seconds(stage)
        if stage.role == "implement":
            wall += owns_bonus
        st_rec = recorded.get(stage.name)
        if isinstance(st_rec, dict) and st_rec.get("status") == "passed":
            elapsed_est += wall
    remaining = max(5, total - elapsed_est) if status != DONE else 0
    return total, min(total, remaining)


def critical_path(plan: dict[str, Any], durations: dict[str, int] | None = None,
                  config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute the longest-path critical path, earliest/latest times, and per-task slack."""
    tasks = plan.get("tasks") or {}
    order = [tid for tid in (plan.get("order") or list(tasks)) if tid in tasks]
    if not order:
        return {
            "path": [],
            "total_seconds": 0,
            "earliest_start": {},
            "earliest_finish": {},
            "latest_start": {},
            "latest_finish": {},
            "slack": {},
        }

    weights: dict[str, int] = {}
    for tid in order:
        if durations is not None and tid in durations:
            weights[tid] = max(0, int(durations[tid]))
        else:
            weights[tid] = estimate_task_seconds(tasks[tid], config)[0]

    topo: list[str] = []
    seen: set[str] = set()
    for wave in plan.get("waves") or [order]:
        for tid in wave:
            if tid in tasks and tid not in seen:
                topo.append(tid)
                seen.add(tid)
    for tid in order:
        if tid not in seen:
            topo.append(tid)
            seen.add(tid)

    # A task that task.add put in a late wave can come before an old task of an early wave
    # (2026-12-24: the wrong order stopped the scheduler of four runs). Sort by the dependencies.
    pending, topo = topo, []
    placed: set[str] = set()
    while pending:
        free = [t for t in pending if all(d in placed or d not in seen for d in tasks[t].get("deps") or ())]
        if not free:
            free = pending[:]           # a cycle: the loader refuses one, so keep the given order
        topo.extend(free)
        placed.update(free)
        pending = [t for t in pending if t not in placed]

    earliest_start: dict[str, int] = {}
    earliest_finish: dict[str, int] = {}
    predecessor: dict[str, str | None] = {}

    for tid in topo:
        deps = [d for d in (tasks[tid].get("deps") or ()) if d in earliest_finish]
        if not deps:
            earliest_start[tid] = 0
            predecessor[tid] = None
        else:
            best_dep = max(deps, key=lambda d: (earliest_finish[d], -topo.index(d)))
            earliest_start[tid] = earliest_finish[best_dep]
            predecessor[tid] = best_dep
        earliest_finish[tid] = earliest_start[tid] + weights[tid]

    end_tid = max(topo, key=lambda t: (earliest_finish[t], -topo.index(t)))
    total_seconds = earliest_finish[end_tid]

    path: list[str] = []
    cursor: str | None = end_tid
    while cursor is not None:
        path.append(cursor)
        cursor = predecessor.get(cursor)
    path.reverse()

    dependents: dict[str, list[str]] = {tid: [] for tid in topo}
    for tid in topo:
        for dep in tasks[tid].get("deps") or ():
            if dep in dependents:
                dependents[dep].append(tid)

    latest_finish: dict[str, int] = {}
    latest_start: dict[str, int] = {}
    for tid in reversed(topo):
        children = dependents[tid]
        if not children:
            latest_finish[tid] = total_seconds
        else:
            latest_finish[tid] = min(latest_start[c] for c in children)
        latest_start[tid] = latest_finish[tid] - weights[tid]

    slack = {tid: max(0, latest_start[tid] - earliest_start[tid]) for tid in topo}
    return {
        "path": path,
        "total_seconds": total_seconds,
        "earliest_start": earliest_start,
        "earliest_finish": earliest_finish,
        "latest_start": latest_start,
        "latest_finish": latest_finish,
        "slack": slack,
    }


def _wave_wall_seconds(task_ids: list[str], weights: dict[str, int], max_sessions: int) -> int:
    if not task_ids:
        return 0
    vals = sorted((max(0, weights.get(tid, 0)) for tid in task_ids), reverse=True)
    slots = max(1, int(max_sessions or 1))
    loads = [0] * min(slots, len(vals))
    for duration in vals:
        idx = min(range(len(loads)), key=loads.__getitem__)
        loads[idx] += duration
    return max(loads, default=0)


def describe_preview(plan: dict[str, Any], config: dict[str, Any] | None = None,
                     sessions: dict[str, Any] | None = None,
                     accounts: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the deterministic DAG preview model: waves, parallel groups, critical path, and ETAs.

    Each task also carries the pipeline the run will actually execute and the
    routing the resolver names for its implement stage, both served from Python,
    so no client recomputes either (audit M4)."""
    cfg = {"rigor": "high", "profile": "balanced", "max_sessions": 3, **(config or {})}
    tasks = plan.get("tasks") or {}
    order = [tid for tid in (plan.get("order") or list(tasks)) if tid in tasks]
    raw_waves = plan.get("waves") or ([order] if order else [])
    max_sessions = int(cfg.get("max_sessions") or 3)

    def served_routing(task: dict) -> dict[str, Any]:
        level, _profile = rigor.effective(task, cfg)
        pipeline = [[s.name, s.role] for s in rigor.PIPELINES.get(level, rigor.PIPELINES["high"])]
        state = {"config": {"profile": cfg.get("profile", "balanced"),
                            "provider_cascade": cfg.get("provider_cascade") or []},
                 "accounts": accounts or {}}
        choice = models.select(state, "implement", task=task, attempts=int(task.get("attempts") or 0))
        return {"pipeline": pipeline, "provider": choice.provider,
                "model": choice.model, "tier": choice.tier}

    total_by_task: dict[str, int] = {}
    rem_by_task: dict[str, int] = {}
    for tid in order:
        tot, rem = estimate_task_seconds(tasks[tid], cfg)
        total_by_task[tid] = tot
        rem_by_task[tid] = rem

    cp_total = critical_path(plan, total_by_task, cfg)
    cp_remaining = critical_path(plan, rem_by_task, cfg)
    cp_set = set(cp_total["path"])

    wave_items: list[dict[str, Any]] = []
    cumulative_eta = 0
    cumulative_rem = 0
    waves_completed = 0

    for number, wave_ids in enumerate(raw_waves, start=1):
        valid_ids = [tid for tid in wave_ids if tid in tasks]
        merged_count = sum(1 for tid in valid_ids if tasks[tid].get("status") == DONE)
        active_count = sum(
            1 for tid in valid_ids
            if tasks[tid].get("status") in ("running", "verifying", "queued", "merging")
        )
        if valid_ids and merged_count == len(valid_ids):
            w_status = "merged"
            waves_completed += 1
        elif active_count > 0 or (merged_count > 0 and merged_count < len(valid_ids)):
            w_status = "running"
        elif any(tasks[tid].get("status") == "ready" for tid in valid_ids):
            w_status = "ready"
        else:
            w_status = "blocked"

        wave_eta_s = _wave_wall_seconds(valid_ids, total_by_task, max_sessions)
        wave_rem_s = _wave_wall_seconds(valid_ids, rem_by_task, max_sessions)
        cumulative_eta += wave_eta_s
        cumulative_rem += wave_rem_s

        wave_tasks: list[dict[str, Any]] = []
        for tid in valid_ids:
            t = tasks[tid]
            parallel_peers = [other for other in valid_ids if other != tid]
            conflicts = [
                other for other in parallel_peers
                if _owns_overlap(t.get("owns") or (), tasks[other].get("owns") or ())
            ]
            true_parallel = [other for other in parallel_peers if other not in conflicts]
            served = served_routing(t)
            wave_tasks.append({
                "id": tid,
                "title": t.get("title") or tid,
                "goal": t.get("goal") or "",
                "status": t.get("status") or "blocked",
                "stage": t.get("stage"),
                "stages": t.get("stages") or {},
                "deps": list(t.get("deps") or ()),
                "owns": list(t.get("owns") or ()),
                "wave": number,
                "attempts": int(t.get("attempts") or 0),
                "dry_run": bool(t.get("dry_run")),
                "pipeline": served["pipeline"],
                "routing": {"provider": served["provider"], "model": served["model"],
                            "tier": served["tier"]},
                "eta_s": total_by_task[tid],
                "remaining_eta_s": rem_by_task[tid],
                "earliest_start_s": cp_total["earliest_start"].get(tid, 0),
                "earliest_finish_s": cp_total["earliest_finish"].get(tid, 0),
                "slack_s": cp_total["slack"].get(tid, 0),
                "critical": tid in cp_set,
                "parallel": len(true_parallel) > 0,
                "parallel_with": true_parallel,
                "owns_conflict_with": conflicts,
            })

        wave_items.append({
            "wave": number,
            "status": w_status,
            "task_ids": valid_ids,
            "tasks": wave_tasks,
            "total_count": len(valid_ids),
            "merged_count": merged_count,
            "parallel": len(valid_ids) > 1,
            "parallel_count": len(valid_ids),
            "eta_s": wave_eta_s,
            "remaining_eta_s": wave_rem_s,
            "cumulative_eta_s": cumulative_eta,
            "cumulative_remaining_eta_s": cumulative_rem,
        })

    merged_total = sum(1 for tid in order if tasks[tid].get("status") == DONE)
    running_total = sum(
        1 for tid in order
        if tasks[tid].get("status") in ("running", "verifying", "queued", "merging")
    )
    return {
        "dry_run": bool(cfg.get("dry_run")),
        "rigor": cfg.get("rigor", "high"),
        "max_sessions": max_sessions,
        "total_tasks": len(order),
        "merged_tasks": merged_total,
        "running_tasks": running_total,
        "waves_total": len(wave_items),
        "waves_completed": waves_completed,
        "critical_path": cp_total["path"],
        "critical_path_eta_s": cp_total["total_seconds"],
        "remaining_eta_s": cp_remaining["total_seconds"],
        "waves": wave_items,
    }
