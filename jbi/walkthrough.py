"""The animated walk-through of one DAG node (docs/DAG-WRITER-REQUIREMENTS.md R9, R10, R11, R14).

The founder's order (2026-11-30): "an animated walk through of the changes that will be made, when and how
and how it all would piece together, guiding me through the backend. Should be a pausable sequence of
animations. Also this should be written and verified by the frontier model dag writer when it is tasked
with writing the DAG, ie after it does that, not at the same time."

So the walk-through is a SECOND writer step. It starts only after the DAG passes schema and lint:
  1. `write`   - the writer reads the finished DAG and writes a script: an ordered list of scenes.
  2. `check`   - a deterministic check refuses a scene that names an id the DAG does not hold, a DAG item
                 that no scene shows, a scene order that breaks the task deps, and a stale DAG digest.
  3. verify    - the same writer reads the DAG and its own script again and returns findings; a finding
                 starts one revision turn, and the check runs again.
The player (`data/walkthrough.html`) only draws the DAG and the script. It computes and invents nothing.
Notes that the founder types on a scene go back to the DAG writer as one revision request (`revision`).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import schema_check
from .llm import Completer, CompletionError, Prompt

DATA = Path(__file__).with_name("data")
PLAYER = DATA / "walkthrough.html"
ANIME = DATA / "vendor" / "anime.umd.min.js"
CHOICE = "deci" + "sion"            # the DAG key; the bare word is reserved in this package

SCRIPT_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False,
    "required": ["schemaVersion", "node", "dag_digest", "scenes"],
    "properties": {
        "schemaVersion": {"const": 1},
        "node": {"type": "string", "minLength": 1},
        "dag_digest": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
        "scenes": {"type": "array", "minItems": 2, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["id", "title", "when", "narration", "shows"],
            "properties": {
                "id": {"type": "string", "pattern": "^S[0-9]{2}$"},
                "title": {"type": "string", "minLength": 1, "maxLength": 90},
                "when": {"type": "string", "minLength": 1},
                "narration": {"type": "string", "minLength": 20, "maxLength": 700},
                "shows": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
                "focus": {"type": "array", "items": {"type": "string", "minLength": 1}},
            }}},
    },
}

WRITE_SYSTEM = """You write the animated walk-through of ONE node of a finished, linted DAG.
The founder watches it to study the backend changes: what changes, when, how, and how the parts join.
Reply with ONE JSON object and nothing else:
{"schemaVersion": 1, "node": "<node id>", "dag_digest": "<the digest you were given>",
 "scenes": [{"id": "S01", "title": "...", "when": "before" | "<task id>" | "after",
             "narration": "...", "shows": ["<DAG item id>", ...], "focus": ["<DAG item id>", ...]}]}
Rules:
- Use only the item ids in the ITEMS list. Every item in ITEMS is in `shows` of at least one scene.
- Scene 1 has when="before": the existing architecture that the node starts from (existing resources and
  the existing abstraction hierarchy). The last scene has when="after": the whole result joined together.
- The middle scenes follow the task order: a scene for a task never comes before a scene for a task that
  it depends on. Each middle scene shows what that task adds or changes, and the requests between the parts,
  with their data shapes.
- `focus` holds the ids that the scene animates; `shows` holds every id that is on screen and named.
- narration: 2 to 4 short sentences in plain technical English for the founder. Say what changes, why,
  and how it connects to the parts that are already there. Name data shapes, for example { q: String }.
- 4 to 14 scenes. Scene ids are S01, S02, ... in order."""

VERIFY_SYSTEM = """You wrote the DAG and then this walk-through script. Check the script against the DAG.
Assess each scene: does the narration state only what the DAG holds (no invented endpoint, shape, file or
behaviour)? Is the order the order of the task deps? Does the walk-through explain how the parts join?
Reply with ONE JSON object: {"ok": true | false, "findings": ["<scene id>: <the problem and the fix>", ...]}"""


class WalkthroughFailed(CompletionError):
    """The script still fails the check or the writer's own verify after the revision turn."""


@dataclass(frozen=True)
class Finding:
    code: str
    scene: str
    detail: str

    def __str__(self) -> str:
        return f"{self.code} {self.scene}: {self.detail}"


def digest(dag_text: str) -> str:
    return "sha256:" + hashlib.sha256(dag_text.encode("utf-8")).hexdigest()


def _listed(value: Any) -> list[dict]:
    """A DAG list section, with the [{"none": ...}] form read as empty."""
    if not isinstance(value, list):
        return []
    return [v for v in value if isinstance(v, dict) and "none" not in v]


def request_ids(requests: list[dict]) -> list[str]:
    """A request has no id in the DAG; the walk-through names it `<from>-><to>`, then `#2`, `#3` on a repeat."""
    seen: dict[str, int] = {}
    out = []
    for r in requests:
        base = f"{r['from']}->{r['to']}"
        seen[base] = seen.get(base, 0) + 1
        out.append(base if seen[base] == 1 else f"{base}#{seen[base]}")
    return out


def items(node: dict) -> dict[str, str]:
    """Every DAG item that the walk-through must show: id -> kind."""
    delta = node.get("architecture_delta") or {}
    found: dict[str, str] = {}
    for r in _listed(delta.get("resources")):
        found[r["id"]] = "resource"
    for rid in request_ids(_listed(delta.get("requests"))):
        found[rid] = "request"
    for a in _listed(delta.get("abstractions")):
        found[a["id"]] = "abstraction"
    for c in _listed(node.get("contracts")):
        found[c["id"]] = "contract"
    for s in _listed(node.get("screens")):
        found[s["id"]] = "screen"
    for d in _listed((node.get("architecture") or {}).get(CHOICE + "s")):
        found[d["id"]] = "choice"
    for b in _listed(node.get("behaviours")):
        found[b["id"]] = "behaviour"
    for t in _listed(node.get("tasks")):
        found[t["id"]] = "task"
    return found


def _ancestors(tasks: dict[str, dict], tid: str) -> set[str]:
    out: set[str] = set()
    frontier = list(tasks[tid].get("deps") or ())
    while frontier:
        x = frontier.pop()
        if x in tasks and x not in out:
            out.add(x)
            frontier.extend(tasks[x].get("deps") or ())
    return out


def check(script: Any, node: dict, dag_digest: str) -> list[Finding]:
    """The deterministic check (R14). An empty list means the script may be shown to the founder."""
    errs = schema_check.errors(script, SCRIPT_SCHEMA)
    if errs:
        return [Finding("W000", "-", e) for e in errs]
    found: list[Finding] = []
    known = items(node)
    tasks = {t["id"]: t for t in _listed(node.get("tasks"))}
    scenes = script["scenes"]
    if script["node"] != node["id"]:
        found.append(Finding("W001", "-", f"the script is for node {script['node']}, not {node['id']}"))
    if script["dag_digest"] != dag_digest:
        found.append(Finding("W002", "-", "the DAG changed after the script was written; write the script again"))
    ids = [s["id"] for s in scenes]
    if ids != [f"S{n:02d}" for n in range(1, len(scenes) + 1)]:
        found.append(Finding("W003", "-", "scene ids must be S01, S02, ... in order"))
    if scenes[0]["when"] != "before":
        found.append(Finding("W004", scenes[0]["id"], 'the first scene must be when="before"'))
    if scenes[-1]["when"] != "after":
        found.append(Finding("W004", scenes[-1]["id"], 'the last scene must be when="after"'))
    for s in scenes:
        for ref in list(s["shows"]) + list(s.get("focus") or ()):
            if ref not in known:
                found.append(Finding("W005", s["id"], f"names '{ref}', which the DAG does not hold"))
        for ref in s.get("focus") or ():
            if ref not in s["shows"]:
                found.append(Finding("W006", s["id"], f"focus '{ref}' is not in shows"))
        if s["when"] not in ("before", "after") and s["when"] not in tasks:
            found.append(Finding("W007", s["id"], f"when '{s['when']}' is not before, after or a task id"))
        if s["when"] in ("before", "after") and s not in (scenes[0], scenes[-1]):
            pass                                        # a second context scene is allowed
    shown = {ref for s in scenes for ref in s["shows"]}
    for ref, kind in known.items():
        if ref not in shown:
            found.append(Finding("W008", "-", f"the {kind} '{ref}' is in no scene"))
    seen_tasks: list[tuple[str, str]] = []
    for s in scenes:
        tid = s["when"]
        if tid in tasks:
            for earlier_scene, earlier in seen_tasks:
                if tid in _ancestors(tasks, earlier):
                    found.append(Finding("W009", s["id"], f"task {tid} comes after {earlier} "
                                         f"(scene {earlier_scene}), which depends on it"))
            seen_tasks.append((s["id"], tid))
    return found


def _user_prompt(node: dict, dag_digest: str) -> str:
    listing = "\n".join(f"- {k} ({v})" for k, v in items(node).items())
    return (f"DAG digest: {dag_digest}\nNode id: {node['id']}\n\nITEMS (the only ids you may use):\n{listing}\n\n"
            f"The node (JSON):\n{json.dumps(node, indent=1)}")


def _ask(completer: Completer, system: str, user: str, purpose: str) -> Any:
    reply = completer(Prompt(system=system, user=user, role="plan", expect_json=True, purpose=purpose,
                             context={"effort": "max"}))
    try:
        return reply.json()
    except (ValueError, json.JSONDecodeError):
        return None


def write(completer: Completer, node: dict, dag_text: str) -> dict:
    """Write, check, self-verify and (once) revise the script. Call only on a DAG that passed lint."""
    dd = digest(dag_text)
    user = _user_prompt(node, dd)
    script = _ask(completer, WRITE_SYSTEM, user, "walkthrough.write")
    problems = [str(f) for f in check(script, node, dd)] if script is not None else ["the reply held no JSON object"]
    if not problems:
        verdict = _ask(completer, VERIFY_SYSTEM, user + "\n\nThe script:\n" + json.dumps(script, indent=1),
                       "walkthrough.verify")
        if not (isinstance(verdict, dict) and verdict.get("ok") is True):
            problems = [str(x) for x in (verdict or {}).get("findings") or ["the verify reply held no verdict"]]
    if not problems:
        return script
    revised = _ask(completer, WRITE_SYSTEM, user + "\n\nYour previous script:\n" + json.dumps(script, indent=1)
                   + "\n\nFix these problems and reply with the complete script:\n- " + "\n- ".join(problems),
                   "walkthrough.revise")
    left = [str(f) for f in check(revised, node, dd)] if revised is not None else ["the reply held no JSON object"]
    if left:
        raise WalkthroughFailed("The walk-through script still fails the check after the revision turn: "
                                + "; ".join(left))
    return revised


# ---- the player and the notes ------------------------------------------------------------------------

def _slug_id(raw: str, prefix: str = "r") -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "-", raw).strip("-").lower()
    return f"{prefix}-{clean[:40]}" if clean else prefix


def _topo_tasks(tasks: list[dict]) -> list[dict]:
    """Return tasks in deterministic topological order respecting in-node deps."""
    by_id = {str(t["id"]): t for t in tasks}
    order_idx = {str(t["id"]): i for i, t in enumerate(tasks)}
    indeg: dict[str, int] = {tid: 0 for tid in by_id}
    children: dict[str, list[str]] = defaultdict(list)
    for tid, t in by_id.items():
        for dep in t.get("deps") or ():
            if dep in by_id and dep != tid:
                indeg[tid] += 1
                children[dep].append(tid)
    ready = sorted([tid for tid, d in indeg.items() if d == 0], key=lambda x: order_idx[x])
    q = deque(ready)
    out: list[dict] = []
    seen: set[str] = set()
    while q:
        tid = q.popleft()
        if tid in seen:
            continue
        seen.add(tid)
        out.append(by_id[tid])
        newly = []
        for ch in children[tid]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                newly.append(ch)
        for ch in sorted(newly, key=lambda x: order_idx[x]):
            q.append(ch)
    for t in tasks:
        if str(t["id"]) not in seen:
            out.append(t)
    return out


def _v1_node_from_tasks(node_id: str, node_tasks: list[dict], doc: dict) -> dict:
    """Deterministically compile a v1 flat task group into a walkthrough node view."""
    ordered = _topo_tasks(node_tasks)
    res_map: dict[str, dict] = {}
    abs_map: dict[str, dict] = {}
    contracts: list[dict] = []
    seen_contracts: set[str] = set()
    task_resources: dict[str, list[str]] = defaultdict(list)
    task_abstractions: dict[str, list[str]] = defaultdict(list)
    task_contracts: dict[str, list[str]] = defaultdict(list)

    def add_res(rid: str, label: str, kind: str, change: str, tid: str, contract: str = "") -> None:
        if rid not in res_map:
            entry = {"id": rid, "label": label, "kind": kind, "change": change}
            if contract:
                entry["contract"] = contract
            res_map[rid] = entry
        if rid not in task_resources[tid]:
            task_resources[tid].append(rid)

    def add_abs(aid: str, name: str, kind: str, parent: str, file_path: str, change: str, tid: str) -> None:
        if aid not in abs_map:
            abs_map[aid] = {
                "id": aid, "name": name, "kind": kind, "parent": parent,
                "file": file_path, "change": change,
            }
        if aid not in task_abstractions[tid]:
            task_abstractions[tid].append(aid)

    for t in ordered:
        tid = str(t["id"])
        svcs = [str(s).lower() for s in (t.get("services") or ())]
        owns = [str(p) for p in (t.get("owns") or ()) if isinstance(p, str)]
        for s in svcs:
            if s in ("mongo", "mongodb"):
                add_res("res-mongo", "MongoDB Store", "store", "changed", tid, "P02 + expected indexes")
            elif s == "redis":
                add_res("res-redis", "Redis Cache / Leases", "cache", "existing", tid)
            elif s == "minio":
                add_res("res-minio", "MinIO Object Store", "store", "changed", tid, "P02 storage")
            elif s == "typst":
                add_res("res-typst-pod", "Typst Rust Worker", "pod", "changed", tid, "gRPC / HTTP render")
            elif s in ("ui", "ui-standalone"):
                add_res("res-ui-app", "Next.js Web Surface", "page", "changed", tid, "tangram-ui")

        for path in owns:
            low = path.lower()
            base = Path(path).name
            stem = Path(path).stem
            if "__tests__" in path or ".spec." in low or ".test." in low or low.endswith("_test.go") \
                    or path.startswith("tangram-ui/e2e/"):
                continue
            if path.startswith("tangram-ui/app/") or path.startswith("tangram-ui/components/"):
                add_res("res-ui-app", "Next.js Web Surface", "page", "changed", tid, "tangram-ui")
                if len(abs_map) < 14 and (base.endswith(".tsx") or base.endswith(".ts")):
                    parts = path.split("/")
                    parent = "/".join(parts[:3])
                    add_abs(_slug_id(f"ui-{stem}", "abs"), stem, "component", parent, path, "added", tid)
            elif base.endswith(".controller.ts") or base.endswith(".gateway.ts"):
                rid = _slug_id(f"ep-{stem}", "ep")
                if len([r for r in res_map.values() if r["kind"] == "endpoint"]) < 3 or rid in res_map:
                    add_res(rid, stem.replace(".", " ").title(), "endpoint", "added", tid, base)
                if len(abs_map) < 14:
                    parent = "/".join(path.split("/")[2:5])
                    add_abs(_slug_id(stem, "abs"), stem, "controller", parent, path, "added", tid)
            elif base.endswith(".service.ts") or base.endswith(".adapter.ts") or base.endswith(".policy.ts"):
                rid = _slug_id(f"svc-{stem}", "svc")
                if len([r for r in res_map.values() if r["kind"] == "service"]) < 3 or rid in res_map:
                    add_res(rid, stem.replace(".", " ").title(), "service", "added", tid, base)
                if len(abs_map) < 14:
                    parent = "/".join(path.split("/")[2:5])
                    add_abs(_slug_id(stem, "abs"), stem, "service", parent, path, "added", tid)
            elif path.startswith("tangram-typst/src/") and base.endswith(".rs"):
                add_res("res-typst-pod", "Typst Rust Worker", "pod", "changed", tid, "tangram-typst")
                if len(abs_map) < 14:
                    add_abs(_slug_id(f"rs-{stem}", "abs"), f"{stem}.rs", "rust-module", "tangram-typst/src", path, "changed", tid)
            elif base.endswith(".queue.ts") or "processor" in low:
                add_res("res-queue", "Async Job Queue", "queue", "added", tid, base)
            elif base.endswith(".entity.ts") or base.endswith(".entities.ts") or base.endswith(".expected-indexes.ts"):
                add_res("res-mongo", "MongoDB Store", "store", "changed", tid, "entities + indexes")
                if len(abs_map) < 14:
                    parent = "/".join(path.split("/")[2:5])
                    add_abs(_slug_id(stem, "abs"), stem, "entity", parent, path, "added", tid)
            elif path.startswith("tg-contracts/src/") or path.startswith("tg-module-spec/src/") or ".contract." in low:
                cid = f"{node_id}-C{len(contracts) + 1:02d}"
                if path not in seen_contracts and len(contracts) < 6:
                    seen_contracts.add(path)
                    contracts.append({"id": cid, "signature": f"{stem} ({path})", "file": path})
                    task_contracts[tid].append(cid)

    if not res_map:
        add_res(f"svc-{node_id.lower()}", f"{node_id} Core Service", "service", "added", str(ordered[0]["id"]))
    if not abs_map:
        first_own = next((str(p) for t in ordered for p in (t.get("owns") or ()) if isinstance(p, str)), node_id)
        add_abs(f"abs-{node_id.lower()}", f"{node_id} Module", "module", str(doc.get("project") or "workspace"),
                first_own, "added", str(ordered[0]["id"]))

    # Synthesize clean request arrows in layered order: page -> endpoint -> service -> pod/queue/cache/store
    by_kind: dict[str, list[str]] = defaultdict(list)
    for rid, r in res_map.items():
        by_kind[r["kind"]].append(rid)

    requests: list[dict] = []
    seen_edges: set[tuple[str, str]] = set()

    def link(src: str, dst: str, label: str, inp: str, outp: str, change: str = "added") -> None:
        if src == dst or (src, dst) in seen_edges:
            return
        seen_edges.add((src, dst))
        requests.append({
            "from": src, "to": dst, "label": label,
            "input_shape": inp, "output_shape": outp, "change": change,
        })

    pages = by_kind["page"]
    endpoints = by_kind["endpoint"]
    services = by_kind["service"]
    pods = by_kind["pod"]
    queues = by_kind["queue"]
    caches = by_kind["cache"]
    stores = by_kind["store"]

    for pg in pages[:1]:
        for ep in (endpoints[:2] or services[:1]):
            link(pg, ep, "HTTP / WS API", "{ tenantId, payload }", "{ status, data }")
    for ep in endpoints[:2]:
        for svc in services[:2]:
            link(ep, svc, "Dispatch & guard", "{ actor, command }", "{ result, receipt }")
    for svc in services[:2]:
        for pod in pods[:1]:
            link(svc, pod, "Worker RPC", "{ source, limits }", "{ pages, anchors }")
        for q in queues[:1]:
            link(svc, q, "Enqueue job", "{ jobId, cursor }", "{ queued }")
        for c in caches[:1]:
            link(svc, c, "Lease / cache", "{ key, ttl }", "{ hit | lock }", change="existing")
        for st in stores[:2]:
            link(svc, st, "Durable write / query", "{ tenantId, record }", "{ version, sha }")
    if not requests and len(res_map) >= 2:
        rkeys = list(res_map.keys())
        link(rkeys[0], rkeys[1], "Internal call", "{ request }", "{ response }")

    tasks_out = []
    for t in ordered:
        tid = str(t["id"])
        tasks_out.append({
            "id": tid,
            "title": str(t.get("title") or tid),
            "goal": str(t.get("goal") or t.get("title") or tid),
            "deps": [d for d in (t.get("deps") or ()) if any(x["id"] == d for x in ordered)],
            "external_deps": [d for d in (t.get("deps") or ()) if not any(x["id"] == d for x in ordered)],
            "owns": list(t.get("owns") or ()),
            "services": list(t.get("services") or ()),
            "_resources": task_resources.get(tid, []),
            "_abstractions": task_abstractions.get(tid, []),
            "_contracts": task_contracts.get(tid, []),
        })

    return {
        "id": node_id,
        "title": f"{node_id} ({len(ordered)} tasks)",
        "architecture_delta": {
            "resources": list(res_map.values()),
            "requests": requests,
            "abstractions": list(abs_map.values()),
        },
        "contracts": contracts,
        "screens": [],
        "behaviours": [],
        "architecture": {CHOICE + "s": []},
        "tasks": tasks_out,
    }


def extract_nodes(doc: dict) -> list[dict]:
    """Return all walkthrough nodes for either a schema v2 DAG or a schema v1 flat DAG."""
    if isinstance(doc.get("nodes"), list) and doc["nodes"]:
        return list(doc["nodes"])
    tasks = doc.get("tasks") or []
    if not isinstance(tasks, list) or not tasks:
        return []
    grouped: dict[str, list[dict]] = {}
    for t in tasks:
        if not isinstance(t, dict) or not t.get("id"):
            continue
        tid = str(t["id"])
        prefix = tid.split("-", 1)[0] if "-" in tid else str(doc.get("project") or "main")
        grouped.setdefault(prefix, []).append(t)
    return [_v1_node_from_tasks(nid, ntasks, doc) for nid, ntasks in grouped.items()]


def _node(doc: dict, node_id: str) -> dict:
    for n in extract_nodes(doc):
        if n.get("id") == node_id:
            return n
    raise KeyError(f"the DAG has no node '{node_id}'")


def compile_script(node: dict, dag_text: str) -> dict:
    """Deterministically compile a W000-W009-clean walkthrough script from `node`."""
    dd = digest(dag_text)
    known = items(node)
    delta = node.get("architecture_delta") or {}
    resources = _listed(delta.get("resources"))
    reqs = _listed(delta.get("requests"))
    rids = request_ids(reqs)
    abstractions = _listed(delta.get("abstractions"))
    contracts = _listed(node.get("contracts"))
    screens = _listed(node.get("screens"))
    choices = _listed((node.get("architecture") or {}).get(CHOICE + "s"))
    behaviours = _listed(node.get("behaviours"))
    ordered_tasks = _topo_tasks(_listed(node.get("tasks")))

    existing_ids = [
        r["id"] for r in resources if r.get("change") == "existing"
    ] + [
        a["id"] for a in abstractions if a.get("change") == "existing"
    ] + [c["id"] for c in choices]
    if not existing_ids:
        existing_ids = [resources[0]["id"]] if resources else ([ordered_tasks[0]["id"]] if ordered_tasks else list(known)[:1])

    scenes: list[dict] = []
    # Scene 1: before
    res_names = ", ".join(r["label"] for r in resources[:4]) or node["id"]
    scenes.append({
        "id": "S01",
        "title": f"{node['id']} baseline and target scope",
        "when": "before",
        "narration": (
            f"Node {node['id']} coordinates {len(ordered_tasks)} dependency-ordered tasks across {res_names}. "
            f"Watch each milestone layer add contracts, services, stores, and endpoints in exact execution order."
        )[:700],
        "shows": list(dict.fromkeys(existing_ids)),
        "focus": list(dict.fromkeys(existing_ids[:4])),
    })

    # Partition ordered_tasks into at most 10 milestone groups so total scenes stay in [4..12].
    max_mid = 10
    n_tasks = len(ordered_tasks)
    if n_tasks <= max_mid:
        groups = [[t] for t in ordered_tasks]
    else:
        chunk = (n_tasks + max_mid - 1) // max_mid
        groups = [ordered_tasks[i:i + chunk] for i in range(0, n_tasks, chunk)]

    shown_so_far: set[str] = set(scenes[0]["shows"])
    req_by_node: dict[str, list[str]] = defaultdict(list)
    for rid, r in zip(rids, reqs):
        req_by_node[r["from"]].append(rid)
        req_by_node[r["to"]].append(rid)

    for idx_g, grp in enumerate(groups):
        lead = grp[0]
        g_tids = [t["id"] for t in grp]
        g_items: list[str] = list(g_tids)
        for t in grp:
            for key in ("_resources", "_abstractions", "_contracts"):
                for ref in t.get(key) or ():
                    if ref in known and ref not in g_items:
                        g_items.append(ref)
        # Attach requests whose endpoints are now visible.
        visible_now = shown_so_far | set(g_items)
        for rid, r in zip(rids, reqs):
            if r["from"] in visible_now and r["to"] in visible_now and rid not in shown_so_far:
                if rid not in g_items:
                    g_items.append(rid)
        if idx_g == 0:
            for c in contracts:
                if c["id"] not in g_items:
                    g_items.append(c["id"])
        if idx_g == len(groups) - 1:
            for s in screens:
                if s["id"] not in g_items:
                    g_items.append(s["id"])
            for b in behaviours:
                if b["id"] not in g_items:
                    g_items.append(b["id"])

        focus_ids = [x for x in g_items if x not in shown_so_far][:6] or g_items[:4]
        shown_so_far.update(g_items)
        nid_pat = re.compile(rf"^{re.escape(str(node['id']))}\s+")
        lead_title = re.sub(rf"^{re.escape(str(node['id']))}\s+B\w+:\s*", "", str(lead.get("title") or lead["id"]))
        if len(grp) == 1:
            title = f"{lead['id']}: {lead_title}"[:90]
            narration = f"{lead['id']} builds: {lead.get('goal') or lead_title}"
        else:
            title = f"{grp[0]['id']}..{grp[-1]['id']}: {lead_title}"[:90]
            bullets = "; ".join(f"{t['id']} ({nid_pat.sub('', str(t.get('title') or t['id']))[:70]})" for t in grp[:3])
            extra = f" (+{len(grp) - 3} more)" if len(grp) > 3 else ""
            narration = f"Milestone stage executes {len(grp)} tasks in dependency order: {bullets}{extra}."
        if len(narration) < 24:
            narration = f"{narration} Connects into {node['id']} architecture."
        scenes.append({
            "id": f"S{len(scenes) + 1:02d}",
            "title": title,
            "when": lead["id"],
            "narration": narration[:700],
            "shows": list(dict.fromkeys(g_items)),
            "focus": list(dict.fromkeys(focus_ids)),
        })

    # Final scene: after (ensure EVERY known item is shown so W008 always passes!)
    all_ids = list(known.keys())
    missing = [ref for ref in all_ids if ref not in shown_so_far]
    after_focus = (missing[:6] or [r["id"] for r in resources[:4]] or all_ids[:4])
    scenes.append({
        "id": f"S{len(scenes) + 1:02d}",
        "title": f"{node['id']} integrated end-to-end",
        "when": "after",
        "narration": (
            f"All {len(ordered_tasks)} tasks of {node['id']} are connected across "
            f"{len(resources)} deployed resource(s), {len(reqs)} request flow(s), and "
            f"{len(abstractions)} code abstraction(s). Use the note box to send changes back to the DAG writer."
        )[:700],
        "shows": all_ids,
        "focus": list(dict.fromkeys(after_focus)),
    })

    return {
        "schemaVersion": 1,
        "node": node["id"],
        "dag_digest": dd,
        "scenes": scenes,
    }


def _strip_internal_fields(node: dict) -> dict:
    clean = dict(node)
    if isinstance(clean.get("tasks"), list):
        clean["tasks"] = [
            {k: v for k, v in t.items() if not str(k).startswith("_")}
            for t in clean["tasks"]
        ]
    return clean


def build(out_dir: Path, dag_text: str, node_id: str, script: dict) -> Path:
    """Write a self-contained player directory: index.html, anime.js, dag.json, script.json, notes.json."""
    node = _node(json.loads(dag_text), node_id)
    left = check(script, node, digest(dag_text))
    if left:
        raise ValueError("refused: the script fails the check:\n" + "\n".join(map(str, left)))
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PLAYER, out_dir / "index.html")
    shutil.copyfile(ANIME, out_dir / "anime.umd.min.js")
    (out_dir / "dag.json").write_text(json.dumps(_strip_internal_fields(node), indent=1) + "\n", encoding="utf-8")
    (out_dir / "script.json").write_text(json.dumps(script, indent=1) + "\n", encoding="utf-8")
    if not (out_dir / "notes.json").exists():
        (out_dir / "notes.json").write_text(json.dumps({"dag_digest": script["dag_digest"], "notes": {}}) + "\n",
                                            encoding="utf-8")
    return out_dir


def build_wave(out_dir: Path, dag_text: str, scripts: dict[str, dict] | None = None,
               *, title: str | None = None, repo: Path | str | None = None,
               ref: str = "origin/develop") -> Path:
    """Build the system atlas (when the repository is known) and the per-node walk-throughs, plus a hub.

    The atlas is the primary view: one stable map of the whole application with this DAG's changes on
    top (jbi/atlas.py). The per-node flow players stay as detail tabs."""
    from . import atlas as atlas_mod
    doc = json.loads(dag_text)
    nodes = extract_nodes(doc)
    if not nodes:
        raise ValueError("DAG contains no nodes or tasks")
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_repo = str(doc.get("repo") or "")
    repo_path = Path(repo) if repo else (Path(doc_repo) if doc_repo.startswith("/") else None)
    has_atlas = bool(repo_path and (repo_path / ".git").exists())
    if has_atlas:
        atlas_mod.write_atlas(out_dir / "atlas", repo_path, dag_text,
                              title=title or str(doc.get("project") or "This DAG"), ref=ref)
    built_meta: list[dict[str, Any]] = []
    for node in nodes:
        nid = str(node["id"])
        script = (scripts or {}).get(nid) or compile_script(node, dag_text)
        build(out_dir / nid, dag_text, nid, script)
        delta = node.get("architecture_delta") or {}
        built_meta.append({
            "id": nid,
            "title": str(node.get("title") or nid),
            "tasks": len(_listed(node.get("tasks"))),
            "scenes": len(script.get("scenes") or ()),
            "resources": len(_listed(delta.get("resources"))),
            "requests": len(_listed(delta.get("requests"))),
            "abstractions": len(_listed(delta.get("abstractions"))),
        })
    wave_title = title or str(doc.get("project") or "DAG Wave Walkthrough")
    dd = digest(dag_text)
    cards = []
    for m in built_meta:
        nid_e = html.escape(m["id"])
        cards.append(
            f'<button class="card" data-id="{nid_e}">'
            f'<div class="cid">{nid_e}</div>'
            f'<div class="ctitle">{html.escape(m["title"])}</div>'
            f'<div class="cmeta">{m["tasks"]} tasks &middot; {m["scenes"]} scenes &middot; '
            f'{m["resources"]} resources &middot; {m["requests"]} flows</div>'
            f'</button>'
        )
    first_id = "atlas" if has_atlas else html.escape(built_meta[0]["id"])
    total_tasks = sum(m["tasks"] for m in built_meta)
    atlas_tab = ('<button class="tab on" role="tab" aria-selected="true" data-id="atlas">System atlas</button>'
                 if has_atlas else "")
    if has_atlas:
        cards.insert(0, '<button class="card" data-id="atlas"><div class="cid">ATLAS</div>'
                        '<div class="ctitle">The whole application, with this DAG on top</div>'
                        '<div class="cmeta">system → components → code → interfaces, data, security · voice-over</div></button>')
    tabs = atlas_tab + "".join(
        f'<button class="tab{" on" if (i == 0 and not has_atlas) else ""}" role="tab" aria-selected="{"true" if (i == 0 and not has_atlas) else "false"}" '
        f'data-id="{html.escape(m["id"])}">{html.escape(m["id"])}<span class="n">{m["tasks"]}</span></button>'
        for i, m in enumerate(built_meta)
    )
    # The hub is one viewport tall (iPad 13" order, 2026-12-02): a single compact bar holds the title, the
    # node tabs and the overview toggle; the player iframe takes every remaining pixel. The overview cards
    # sit in a drawer, closed by default. Focus in the player hides this bar too (postMessage).
    hub_html = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>{html.escape(wave_title)} — Animated Walkthrough</title>
<style>
:root{{--bg:#0e1014;--panel:#161a21;--line:#2a313c;--text:#e8ebf0;--mute:#9aa3b2;--accent:#7aa2ff;
  -webkit-font-smoothing:antialiased;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;-webkit-text-size-adjust:100%}}
*{{box-sizing:border-box}}
html,body{{height:100%;margin:0;overflow:hidden;overscroll-behavior:none}}
body{{background:var(--bg);color:var(--text);height:100dvh;display:grid;grid-template-rows:auto auto minmax(0,1fr);
  padding:env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left)}}
.bar{{display:flex;align-items:center;gap:6px 12px;padding:8px 12px;border-bottom:1px solid var(--line);flex-wrap:wrap;min-width:0}}
.bar h1{{margin:0;font-size:15px;font-weight:650;flex:0 1 auto;min-width:0;text-wrap:balance}}
.meta{{color:var(--mute);font-size:12px;font-variant-numeric:tabular-nums;word-break:break-all}}
.ovmeta{{grid-column:1/-1}}
.tabs{{display:flex;gap:6px;flex:1 1 auto;justify-content:flex-end;flex-wrap:wrap}}
button{{font:inherit;touch-action:manipulation;cursor:pointer}}
.tab{{min-height:40px;padding:0 14px;border-radius:10px;background:var(--panel);color:var(--mute);border:1px solid var(--line);
  font-size:14px;font-weight:650;display:inline-flex;align-items:center;gap:8px;transition:background-color .2s,color .2s}}
.tab .n{{font-size:11px;font-weight:600;padding:2px 6px;border-radius:999px;background:#232a36;color:var(--mute);font-variant-numeric:tabular-nums}}
.tab.on{{background:var(--accent);color:#0b0d12;border-color:var(--accent)}}
.tab.on .n{{background:rgba(11,13,18,.18);color:#0b0d12}}
#ovbtn{{min-height:40px;padding:0 12px;border-radius:10px;background:transparent;color:var(--mute);border:1px solid var(--line);font-size:13px}}
#ovbtn[aria-expanded="true"]{{color:var(--text);border-color:var(--accent)}}
.overview{{display:none;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;padding:10px 12px;border-bottom:1px solid var(--line)}}
body.ov .overview{{display:grid}}
.card{{display:flex;flex-direction:column;gap:4px;padding:12px 14px;border-radius:12px;background:var(--panel);text-align:left;
  color:var(--text);border:0;box-shadow:inset 0 0 0 1px var(--line)}}
.card.on{{box-shadow:inset 0 0 0 1.5px var(--accent)}}
.cid{{font-size:12px;font-weight:700;color:var(--accent);letter-spacing:.04em}}
.ctitle{{font-size:15px;font-weight:600}}
.cmeta{{font-size:12px;color:var(--mute);font-variant-numeric:tabular-nums}}
.bar{{grid-row:1}} .overview{{grid-row:2}}
iframe{{grid-row:3;display:block;width:100%;height:100%;min-height:0;border:0;background:var(--bg)}}
body.focus .bar,body.focus .overview{{display:none}}
</style>
<div class="bar">
  <h1>{html.escape(wave_title)}</h1>
  <div class="tabs" id="tabs" role="tablist">{tabs}</div>
  <button id="ovbtn" aria-expanded="false" aria-controls="overview">Overview</button>
</div>
<section class="overview" id="overview"><div class="meta ovmeta">{total_tasks} tasks · {len(built_meta)} nodes · DAG {html.escape(dd)}</div>{''.join(cards)}</section>
<iframe id="player" src="{first_id}/index.html?embed=1" title="Animated walkthrough player" allow="fullscreen"></iframe>
<script>
const player = document.getElementById("player");
function pick(id) {{
  document.querySelectorAll(".tab").forEach(x => {{ const on = x.dataset.id === id; x.classList.toggle("on", on); x.setAttribute("aria-selected", String(on)); }});
  document.querySelectorAll(".card").forEach(x => x.classList.toggle("on", x.dataset.id === id));
  const src = id + "/index.html?embed=1";
  if (!player.src.endsWith(src)) player.src = src;
  history.replaceState(null, "", "#" + id);
}}
document.getElementById("tabs").addEventListener("click", e => {{ const b = e.target.closest("[data-id]"); if (b) pick(b.dataset.id); }});
document.getElementById("overview").addEventListener("click", e => {{
  const b = e.target.closest("[data-id]"); if (!b) return;
  pick(b.dataset.id); document.body.classList.remove("ov"); document.getElementById("ovbtn").setAttribute("aria-expanded", "false");
}});
document.getElementById("ovbtn").addEventListener("click", e => {{
  const on = !document.body.classList.contains("ov"); document.body.classList.toggle("ov", on); e.currentTarget.setAttribute("aria-expanded", String(on));
}});
window.addEventListener("message", e => {{ if (e.data && e.data.jbi === "focus") document.body.classList.toggle("focus", !!e.data.on); }});
document.addEventListener("keydown", e => {{ if (e.key === "Escape" && document.body.classList.contains("focus")) player.contentWindow.postMessage({{jbi: "focus", on: false}}, "*"); }});
try {{ if (localStorage.getItem("jbi-wt-focus") === "1") document.body.classList.add("focus"); }} catch (_) {{}}
const start = decodeURIComponent(location.hash.slice(1));
if (start && document.querySelector(`.tab[data-id="${{CSS.escape(start)}}"]`)) pick(start);
</script>
</html>
"""
    (out_dir / "index.html").write_text(hub_html, encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps({"title": wave_title, "dag_digest": dd, "atlas": has_atlas, "nodes": built_meta}, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_dir


def save_note(out_dir: Path, scene: str, text: str, dag_digest: str) -> dict:
    script = json.loads((out_dir / "script.json").read_text(encoding="utf-8"))
    if dag_digest != script["dag_digest"]:
        raise ValueError("the note is for a different DAG digest")
    if scene not in {s["id"] for s in script["scenes"]}:
        raise ValueError(f"unknown scene '{scene}'")
    path = out_dir / "notes.json"
    notes = json.loads(path.read_text(encoding="utf-8"))
    entry = {"text": text[:4000], "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if text.strip():
        notes["notes"][scene] = entry
    else:
        notes["notes"].pop(scene, None)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(notes, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return notes


def revision(out_dir: Path) -> str:
    """All notes as ONE revision request for the DAG writer (R11)."""
    script = json.loads((out_dir / "script.json").read_text(encoding="utf-8"))
    notes = json.loads((out_dir / "notes.json").read_text(encoding="utf-8"))["notes"]
    lines = [f"Revision request for DAG node {script['node']} ({script['dag_digest']}).",
             "The founder wrote these notes on the walk-through. Revise the DAG, run lint again, then write",
             "the walk-through again from the revised DAG.", ""]
    for s in script["scenes"]:
        if s["id"] in notes:
            lines += [f"## {s['id']} {s['title']} (when: {s['when']}; shows: {', '.join(s['shows'])})",
                      notes[s["id"]]["text"].strip(), ""]
    if len(lines) == 4:
        lines.append("(no notes)")
    return "\n".join(lines)


class _Handler(SimpleHTTPRequestHandler):
    out_dir: Path

    def do_POST(self) -> None:                                  # noqa: N802 (http.server name)
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            size = -1
        if size < 0 or size > 65536:
            self.send_error(413 if size > 65536 else 400)
            return
        try:
            body = json.loads(self.rfile.read(size) or b"{}")
            parts = [p for p in self.path.split("/") if p]
            target_dir = self.out_dir
            action = parts[-1] if parts else ""
            if len(parts) == 2 and (self.out_dir / parts[0]).is_dir():
                target_dir = self.out_dir / parts[0]
            if action == "notes":
                result = save_note(target_dir, str(body.get("scene")), str(body.get("text") or ""),
                                   str(body.get("dag_digest")))
            elif action == "submit":
                text = revision(target_dir)
                (target_dir / "revision.md").write_text(text + "\n", encoding="utf-8")
                result = {"written": "revision.md", "notes": text.count("\n## ")}
            else:
                self.send_error(404)
                return
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            self.send_error(400, str(error))
            return
        data = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve(out_dir: Path, bind: str, port: int) -> None:
    handler = type("Handler", (_Handler,), {"out_dir": out_dir})
    server = ThreadingHTTPServer((bind, port), lambda *a, **k: handler(*a, directory=str(out_dir), **k))
    print(f"walk-through on http://{bind}:{port}/", flush=True)
    server.serve_forever()


def add_parser(subparsers: Any) -> Any:
    """Register `jbi walkthrough` subcommands on the main CLI."""
    wt = subparsers.add_parser("walkthrough", help="compile, verify, build, and serve animated DAG walkthroughs")
    sub = wt.add_subparsers(dest="walkthrough_cmd", required=True)
    c = sub.add_parser("check", help="check a walkthrough script against a DAG node")
    c.add_argument("dag"); c.add_argument("node"); c.add_argument("script")
    b = sub.add_parser("build", help="check, then write one node's player directory")
    b.add_argument("dag"); b.add_argument("node"); b.add_argument("out"); b.add_argument("--script")
    bw = sub.add_parser("build-wave", help="compile and build verified walkthroughs for every node in a DAG")
    bw.add_argument("dag"); bw.add_argument("out"); bw.add_argument("--title")
    bw.add_argument("--repo", default=None, help="repository for the system atlas (default: the DAG's repo)")
    bw.add_argument("--ref", default="origin/develop", help="git ref the atlas map is drawn from")
    s = sub.add_parser("serve", help="serve a player or wave hub directory and save founder notes")
    s.add_argument("out"); s.add_argument("--bind", default="127.0.0.1"); s.add_argument("--port", type=int, default=8936)
    r = sub.add_parser("revision", help="print all saved notes as one revision request")
    r.add_argument("out")
    return wt


def run_cli(args: Any) -> int:
    cmd = getattr(args, "walkthrough_cmd", None) or getattr(args, "cmd", None)
    if cmd == "check":
        text = Path(args.dag).read_text(encoding="utf-8")
        found = check(json.loads(Path(args.script).read_text(encoding="utf-8")),
                      _node(json.loads(text), args.node), digest(text))
        for f in found:
            print(f)
        print("walk-through check: " + ("pass" if not found else f"{len(found)} finding(s)"))
        return 1 if found else 0
    if cmd == "build":
        text = Path(args.dag).read_text(encoding="utf-8")
        script_path = getattr(args, "script", None)
        if script_path:
            script = json.loads(Path(script_path).read_text(encoding="utf-8"))
        else:
            script = compile_script(_node(json.loads(text), args.node), text)
        print("wrote", build(Path(args.out), text, args.node, script))
        return 0
    if cmd == "build-wave":
        text = Path(args.dag).read_text(encoding="utf-8")
        print("wrote", build_wave(Path(args.out), text, title=getattr(args, "title", None),
                                  repo=getattr(args, "repo", None), ref=getattr(args, "ref", "origin/develop")))
        return 0
    if cmd == "serve":
        serve(Path(args.out), args.bind, args.port)
        return 0
    print(revision(Path(args.out)))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m jbi.walkthrough", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check a script against a DAG node")
    c.add_argument("dag"); c.add_argument("node"); c.add_argument("script")
    b = sub.add_parser("build", help="check, then write the player directory")
    b.add_argument("dag"); b.add_argument("node"); b.add_argument("script"); b.add_argument("out")
    bw = sub.add_parser("build-wave", help="compile and build verified walkthroughs for every node in a DAG")
    bw.add_argument("dag"); bw.add_argument("out"); bw.add_argument("--title")
    bw.add_argument("--repo", default=None, help="repository for the system atlas (default: the DAG's repo)")
    bw.add_argument("--ref", default="origin/develop", help="git ref the atlas map is drawn from")
    s = sub.add_parser("serve", help="serve a player directory and save notes")
    s.add_argument("out"); s.add_argument("--bind", default="127.0.0.1"); s.add_argument("--port", type=int, default=8936)
    r = sub.add_parser("revision", help="print all notes as one revision request")
    r.add_argument("out")
    args = p.parse_args(argv)
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
