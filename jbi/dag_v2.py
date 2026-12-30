"""Schema version 2 DAGs: check against `data/dag.schema.json`, cross-check ids, flatten to tasks.

A v2 document holds nodes, and each node holds its contracts, behaviours and tasks
(docs/DAG-WRITER-REQUIREMENTS.md, R1 and R3). The scheduler runs a flat task list, so
`flatten` turns each node's tasks into the task dicts that `dag_loader.validate` and
`waves.compile_plan` already accept. Nothing in a v2 document is dropped: the full
owned-path objects ride on `owns_spec`, and each task carries the behaviours it proves.
"""
from __future__ import annotations

from typing import Any

from . import schema_check
from .dag_types import FEATURE_REQUIRED_FIELDS


class Invalid(ValueError):
    """Raised for a v2 document that fails the schema or an id cross-check."""


def _is_none_list(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict) and "none" in value[0]


def _real(value: Any) -> list:
    """The entries of a list section, or [] when the section is a `none` marker."""
    return [] if _is_none_list(value) else list(value or [])


def cross_check(doc: dict[str, Any]) -> list[str]:
    """Id checks that a JSON Schema cannot express. Each line names the node and the id."""
    problems: list[str] = []
    seen_tasks: set[str] = set()
    for node in doc["nodes"]:
        nid = node["id"]
        contracts = {c["id"] for c in node["contracts"]}
        screens = {s["id"] for s in _real(node["screens"])}
        behaviours = {b["id"]: b for b in node["behaviours"]}
        if len(behaviours) != len(node["behaviours"]):
            problems.append(f"node {nid}: a behaviour id repeats")
        for b in node["behaviours"]:
            for cid in b["contracts"]:
                if cid not in contracts:
                    problems.append(f"node {nid} behaviour {b['id']}: names unknown contract {cid}")
            if b.get("screen") and b["screen"] not in screens:
                problems.append(f"node {nid} behaviour {b['id']}: names unknown screen {b['screen']}")
            for t in b["tests"]:
                if t["case_id"] != b["case_id"]:
                    problems.append(f"node {nid} behaviour {b['id']}: test {t['id']} has case id "
                                    f"{t['case_id']}, the behaviour has {b['case_id']}")
                if b["case_id"] not in t["title"]:
                    problems.append(f"node {nid} behaviour {b['id']}: test title must carry the case id "
                                    f"{b['case_id']} so the verifier can match it: {t['title']!r}")
        delta = node["architecture_delta"]
        resource_ids = {r["id"] for r in _real(delta["resources"])}
        for r in _real(delta["requests"]):
            for end in (r["from"], r["to"]):
                if end not in resource_ids:
                    problems.append(f"node {nid}: request '{r['label']}' names unknown resource {end}")
        proven_by: dict[str, list[str]] = {bid: [] for bid in behaviours}
        for task in node["tasks"]:
            tid = task["id"]
            if tid in seen_tasks:
                problems.append(f"node {nid}: task id {tid} repeats")
            seen_tasks.add(tid)
            for bid in task["behaviours"]:
                if bid not in behaviours:
                    problems.append(f"node {nid} task {tid}: names unknown behaviour {bid}")
                else:
                    proven_by[bid].append(tid)
        for bid, owners in proven_by.items():
            if len(owners) != 1:
                problems.append(f"node {nid} behaviour {bid}: must be proven by exactly one task, "
                                f"found {len(owners)} ({', '.join(owners) or 'none'})")
    if "features" in doc:
        seen_features: set[str] = set()
        covered_tasks: set[str] = set()
        for idx, feat in enumerate(doc.get("features") or ()):
            if not isinstance(feat, dict):
                continue
            fid = str(feat.get("id") or f"features[{idx}]")
            if fid in seen_features:
                problems.append(f"feature {fid}: feature id repeats")
            seen_features.add(fid)
            for key in FEATURE_REQUIRED_FIELDS:
                if key == "tasks":
                    continue
                if not str(feat.get(key) or "").strip():
                    problems.append(f"feature {fid}: '{key}' must be non-empty")
            for tid in feat.get("tasks") or ():
                if tid not in seen_tasks:
                    problems.append(f"feature {fid}: names unknown task {tid} (do not split a feature across DAGs)")
                else:
                    covered_tasks.add(tid)
        for tid in sorted(seen_tasks - covered_tasks):
            problems.append(f"task {tid}: not covered by any feature in 'features'")
    return problems


def flatten(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn every node's tasks into the flat task dicts the scheduler runs."""
    tasks: list[dict[str, Any]] = []
    for node in doc["nodes"]:
        behaviours = {b["id"]: b for b in node["behaviours"]}
        for task in node["tasks"]:
            owns_spec = list(task["owns"])
            proved = [behaviours[bid] for bid in task["behaviours"] if bid in behaviours]
            out: dict[str, Any] = {
                "id": task["id"],
                "title": task["title"],
                "goal": task["goal"],
                "deps": list(task["deps"]),
                "acceptance": task["acceptance"],
                "owns": [o["path"] for o in owns_spec],
                "owns_spec": owns_spec,
                "creates": [o["path"] for o in owns_spec if o["kind"] == "create"],
                "distinct_from": {o["path"]: o["distinct_from"] for o in owns_spec if o.get("distinct_from")},
                "node": node["id"],
                "spec": node["spec"],
                "path": node["plan"],
                "behaviours": proved,
                "test_cases": [f"{b['case_id']}: {b['ears']}" for b in proved],
                "invariants": [i["text"] for i in _real(task["invariants"])],
                "services": _real(task["services"]),
                "read_only": list(task.get("read_only") or []),
                "complexity": task["complexity"],
                "effort": task["effort"],
            }
            for key in ("eta_s", "steps", "tier2", "notes", "needs_env", "ci_machinery",
                        "size_reason", "allow_conflict_reason", "split_plan"):
                if key in task:
                    out[key] = task[key]
            if "reads" in task:
                out["reads"] = list(task["reads"])
            tasks.append(out)
    return tasks


def load(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Check a parsed v2 document and return its flat task list. Raises `Invalid` with every problem."""
    problems = schema_check.errors(raw)
    if not problems:
        problems = cross_check(raw)
    if problems:
        shown = problems[:20]
        which = f", the first {len(shown)} shown" if len(problems) > len(shown) else ""
        raise Invalid(f"DAG schema v2: {len(problems)} problem(s){which}:\n  " + "\n  ".join(shown))
    return flatten(raw)
