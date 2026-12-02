"""The system atlas: one stable, hierarchical map of the whole application, with a DAG's changes on top.

Founder order (2026-12-02): every DAG walk-through must show the change "in comparison and alongside the
entire application", with the SAME system map across DAGs, so the founder sees the system evolve slowly.
The camera zooms by level: the whole system -> the components that implement and host the change -> the
code (files, objects, interfaces) -> interfaces, data and security. A voice-over reads each scene.

Determinism is the point of this module:
  * The base map comes only from the git tree at a fixed ref (default `origin/develop`). Systems, lanes and
    component tiles sit at positions computed from sorted names, so two DAGs on the same ref draw the
    same map, and a new commit moves at most the tiles after an inserted name.
  * Every system container reserves one empty "room to grow" row. A component that a DAG creates goes
    into that row, so an overlay never moves the base map.
  * The overlay (added / changed files, per DAG node) and the scene script are pure functions of the base
    map and the DAG. Narration is template text built from the same data; nothing is invented.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import math
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DATA = Path(__file__).with_name("data")
PLAYER = DATA / "atlas.html"
ANIME = DATA / "vendor" / "anime.umd.min.js"

TILE_W, TILE_H, GAP, PAD, HEAD = 240, 84, 12, 24, 150
BAND_GAP, SYS_GAP, BAND_MAX_W = 170, 72, 5400
STORE_W, STORE_H = 420, 170

LANES: tuple[tuple[str, str], ...] = (
    ("clients", "People and clients"),
    ("services", "Application services"),
    ("workers", "Workers and pods"),
    ("shared", "Shared contracts and libraries"),
    ("data", "Data, storage and delivery"),
)

# id, label, kind, lane, root prefix. The order inside a lane is the drawing order (left to right).
SYSTEMS: tuple[tuple[str, str, str, str, str], ...] = (
    ("web", "Web app · tangram-ui", "client", "clients", "tangram-ui/"),
    ("admin", "Admin console · all-admin", "client", "clients", "all-admin/"),
    ("api", "API and orchestration · nest-backend", "service", "services", "tangram-backend/nest-backend/"),
    ("typst", "Typst render worker", "worker", "workers", "tangram-typst/"),
    ("pods", "Worker pods", "worker", "workers", "pods/"),
    ("memory", "Memory engine · tg-memory", "worker", "workers", "tg-memory/"),
    ("speech", "Voice pipeline · tangram-speech", "worker", "workers", "tangram-speech/"),
    ("sidecar", "Sidecar · tg-sidecar", "worker", "workers", "tg-sidecar/"),
    ("contracts", "Shared contracts · tg-contracts", "library", "shared", "tg-contracts/"),
    ("spec", "Module spec DSL · tg-module-spec", "library", "shared", "tg-module-spec/"),
    ("uikit", "Component library · tg-ui", "library", "shared", "tg-ui/"),
)
STORES: tuple[tuple[str, str, str], ...] = (
    ("mongo", "MongoDB", "documents, indexes, grants"),
    ("redis", "Redis", "queues, leases, cache"),
    ("minio", "MinIO", "object storage (P02 stores)"),
    ("clamd", "ClamAV", "upload virus scan"),
)
TOOLING = ("tooling", "CI and delivery tooling · scripts", "tooling", "data", "scripts/")

EDGES: tuple[tuple[str, str, str, str], ...] = (
    ("web", "api", "HTTPS and WebSocket /tp", "request"),
    ("admin", "api", "HTTPS admin API", "request"),
    ("api", "typst", "render RPC", "request"),
    ("api", "pods", "gRPC worker jobs", "request"),
    ("api", "memory", "gRPC memory recall", "request"),
    ("api", "speech", "voice stream", "request"),
    ("api", "mongo", "MikroORM documents", "data"),
    ("api", "redis", "queues, leases, cache", "data"),
    ("api", "minio", "object storage", "data"),
    ("api", "clamd", "upload scan", "data"),
    ("web", "contracts", "shared types", "contract"),
    ("api", "contracts", "shared types", "contract"),
    ("api", "spec", "module DSL", "contract"),
    ("web", "uikit", "UI components", "contract"),
    ("tooling", "api", "CI gates", "delivery"),
)

KIND_ONE = {
    "entity": "entity", "indexes": "index set", "controller": "controller", "service": "service",
    "module": "Nest module", "contract": "contract", "guard": "guard or policy", "test": "test",
    "rust": "Rust module", "ui": "UI view", "config": "config file", "script": "script", "code": "other code file",
}
KIND_LABEL = {
    "entity": "entities", "indexes": "index sets", "controller": "controllers", "service": "services",
    "module": "Nest modules", "contract": "contracts", "guard": "guards and policies", "test": "tests",
    "rust": "Rust modules", "ui": "UI views", "config": "config", "script": "scripts", "code": "other code",
}

_SEC_RX = re.compile(r"(?:^|/)(auth|tenants?|privacy|vault|audit|guards?|access|pii)(?:/|[-.])", re.I)


# ---- the tree ---------------------------------------------------------------------------------------

def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    return proc.stdout if proc.returncode == 0 else ""


def tree_files(repo: Path, ref: str) -> tuple[list[str], str]:
    """All tracked paths at `ref` and the commit sha. Falls back to HEAD when the ref is unknown."""
    sha = _git(repo, "rev-parse", "--verify", "-q", f"{ref}^{{commit}}").strip()
    if not sha:
        ref = "HEAD"
        sha = _git(repo, "rev-parse", "--verify", "-q", "HEAD^{commit}").strip()
    out = _git(repo, "ls-tree", "-r", "--name-only", ref)
    return sorted(p for p in out.splitlines() if p), sha


def recent_paths(repo: Path, ref: str, days: int = 14) -> set[str]:
    out = _git(repo, "log", f"--since={days}.days", "--name-only", "--pretty=format:", ref)
    return {p.strip() for p in out.splitlines() if p.strip()}


def tier2_prefixes(repo: Path, ref: str) -> list[str]:
    text = _git(repo, "show", f"{ref}:scripts/lib/ci-tier2-paths")
    return [ln.split("#", 1)[0].strip().rstrip("/") for ln in text.splitlines()
            if ln.split("#", 1)[0].strip()]


# ---- path -> system and component -------------------------------------------------------------------

def _generic(parts: list[str]) -> str:
    if parts and parts[0] == "src" and len(parts) > 2:
        return parts[1]
    if len(parts) > 1:
        return parts[0]
    return "config and build"


def component_of(path: str) -> tuple[str, str] | None:
    """(system id, component label) for a repo path, or None when no system owns it."""
    for sid, _label, _kind, _lane, root in (*SYSTEMS, TOOLING):
        if not path.startswith(root):
            continue
        parts = path[len(root):].split("/")
        if sid == "api":
            if parts[0] == "src":
                if len(parts) > 3 and parts[1] in ("modules", "platform-direct"):
                    return sid, f"{parts[1]}/{parts[2]}"
                return sid, parts[1] if len(parts) > 2 else "src root"
            if parts[0] == "test":
                return sid, "test harness"
            return sid, "scripts" if parts[0] == "scripts" else "config and build"
        if sid == "web":
            if parts[0] == "app":
                if len(parts) > 3 and parts[1].startswith("("):
                    return sid, f"app/{parts[2]}"
                return sid, f"app/{parts[1]}" if len(parts) > 2 else "app root"
            if parts[0] == "components" and len(parts) > 2:
                return sid, f"components/{parts[1]}"
            if parts[0] in ("lib", "hooks", "utils", "contexts", "e2e", "__tests__", "public"):
                return sid, parts[0]
            return sid, "config and build"
        if sid == "typst":
            if parts[0] == "src" and len(parts) == 2:
                return sid, parts[1].rsplit(".", 1)[0]
            return sid, parts[0] if parts[0] in ("proto", "tests") else "config and build"
        if sid == "speech":
            if parts[0] == "containers" and len(parts) > 2:
                return sid, parts[1]
            return sid, _generic(parts)
        if sid == "pods":
            return sid, parts[0] if len(parts) > 1 else "pods root"
        if sid == "uikit":
            if parts[:2] == ["src", "components"] and len(parts) > 3:
                return sid, f"components/{parts[2]}"
            return sid, _generic(parts)
        if sid == "tooling":
            return sid, parts[0] if len(parts) > 1 else "scripts root"
        return sid, _generic(parts)
    return None


def file_kind(path: str) -> str:
    base = path.rsplit("/", 1)[-1].lower()
    if re.search(r"(\.spec\.|\.test\.|e2e-spec|/__tests__/|/tests?/|_test\.py$|test_.*\.py$)", path.lower()):
        return "test"
    if base.endswith((".entity.ts", ".entities.ts")):
        return "entity"
    if base.endswith(".expected-indexes.ts") or "/migrations/" in path:
        return "indexes"
    if base.endswith((".controller.ts", ".gateway.ts")):
        return "controller"
    if base.endswith(".module.ts"):
        return "module"
    if (".contract." in base or base.endswith((".proto", ".schema.json")) or path.startswith("tg-contracts/src/")):
        return "contract"
    if re.search(r"(guard|policy|interceptor)\.ts$", base):
        return "guard"
    if base.endswith((".service.ts", ".processor.ts", ".adapter.ts", ".listener.ts", ".registry.ts")):
        return "service"
    if base.endswith(".rs"):
        return "rust"
    if base.endswith((".tsx", ".jsx", ".css")):
        return "ui"
    if base.endswith((".json", ".yaml", ".yml", ".toml")) or base in ("dockerfile", "makefile"):
        return "config"
    if base.endswith((".sh", ".py", ".mjs", ".cjs")) or "." not in base:
        return "script"
    return "code"


def _is_security(path: str, tier2: list[str]) -> bool:
    if any(path == p or path.startswith(p + "/") for p in tier2):
        return True
    return bool(_SEC_RX.search(path))


# ---- the base map -------------------------------------------------------------------------------------

def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "x"


def _grid_cols(n: int) -> int:
    # Near-square containers: a zoom into one system fills a tablet panel in either orientation.
    return max(2, min(max(n, 2), int(math.ceil(math.sqrt(max(1, n) * TILE_H / TILE_W * 2.6)))))


def build_atlas(repo: Path | str, ref: str = "origin/develop") -> dict[str, Any]:
    """The base map of the application at `ref`, with deterministic positions."""
    repo = Path(repo)
    files, sha = tree_files(repo, ref)
    recent = recent_paths(repo, ref)
    tier2 = tier2_prefixes(repo, ref)
    comp_files: dict[tuple[str, str], list[str]] = defaultdict(list)
    for f in files:
        key = component_of(f)
        if key:
            comp_files[key].append(f)
    present = {sid for sid, _ in comp_files}
    sys_defs = [s for s in SYSTEMS if s[0] in present]
    if TOOLING[0] in present:
        sys_defs.append(TOOLING)

    systems: list[dict] = []
    components: list[dict] = []
    for sid, label, kind, lane, root in sys_defs:
        names = sorted(c for (s, c) in comp_files if s == sid)
        cols = _grid_cols(len(names))
        rows = int(math.ceil(len(names) / cols)) + 1            # + one reserved "room to grow" row
        w = PAD * 2 + cols * TILE_W + (cols - 1) * GAP
        h = HEAD + PAD + rows * TILE_H + (rows - 1) * GAP
        sys_files = [f for (s, _c), fs in comp_files.items() if s == sid for f in fs]
        systems.append({"id": sid, "label": label, "kind": kind, "lane": lane, "root": root, "cols": cols,
                        "w": w, "h": h, "files": len(sys_files), "store": False,
                        "recent": sum(1 for f in sys_files if f in recent), "components": []})
        for i, name in enumerate(names):
            fs = comp_files[(sid, name)]
            cid = f"{sid}:{_slug(name)}"
            components.append({"id": cid, "system": sid, "label": name, "slot": i, "files": len(fs),
                               "recent": sum(1 for f in fs if f in recent),
                               "security": any(_is_security(f, tier2) for f in fs if file_kind(f) != "test"),
                               "contract": any(file_kind(f) == "contract" for f in fs)})
            systems[-1]["components"].append(cid)
    for sid, label, sub in STORES:
        systems.append({"id": sid, "label": label, "sub": sub, "kind": "store", "lane": "data", "root": "",
                        "cols": 0, "w": STORE_W, "h": STORE_H, "files": 0, "store": True, "recent": 0,
                        "components": []})

    # Bands top to bottom; systems left to right, wrapped at BAND_MAX_W; every row centred on the widest.
    lanes = []
    by_lane: dict[str, list[dict]] = defaultdict(list)
    for s in systems:
        by_lane[s["lane"]].append(s)
    rows_by_lane: dict[str, list[list[dict]]] = {}
    for ln, _ in LANES:
        rows: list[list[dict]] = []
        for s in by_lane.get(ln) or []:
            if rows and sum(x["w"] for x in rows[-1]) + SYS_GAP * len(rows[-1]) + s["w"] <= BAND_MAX_W:
                rows[-1].append(s)
            else:
                rows.append([s])
        rows_by_lane[ln] = rows
    row_w = lambda r: sum(x["w"] for x in r) + SYS_GAP * max(0, len(r) - 1)
    full_w = max([row_w(r) for rows in rows_by_lane.values() for r in rows] or [0])
    y = 120
    for ln, llabel in LANES:
        rows = rows_by_lane.get(ln) or []
        if not rows:
            continue
        top = y
        for r in rows:
            row_h = max(x["h"] for x in r)
            x = 60 + (full_w - row_w(r)) / 2
            for s in r:
                s["x"], s["y"] = round(x), round(y + (row_h - s["h"]) / 2 if s["store"] else y)
                x += s["w"] + SYS_GAP
            y += row_h + SYS_GAP
        y -= SYS_GAP
        lanes.append({"id": ln, "label": llabel, "x": 30, "y": top - 84, "w": full_w + 60, "h": y - top + 108})
        y += BAND_GAP
    sys_by_id = {s["id"]: s for s in systems}
    for c in components:
        s = sys_by_id[c["system"]]
        r, k = divmod(c["slot"], s["cols"])
        c["x"] = s["x"] + PAD + k * (TILE_W + GAP)
        c["y"] = s["y"] + HEAD + r * (TILE_H + GAP)
        c["w"], c["h"] = TILE_W, TILE_H
    for s in systems:
        if not s["store"]:
            used_rows = int(math.ceil(len(s["components"]) / s["cols"])) if s["components"] else 0
            s["grow"] = {"x": s["x"] + PAD, "y": s["y"] + HEAD + used_rows * (TILE_H + GAP),
                         "w": s["w"] - 2 * PAD, "h": TILE_H}
    edges = [{"id": f"{a}->{b}", "from": a, "to": b, "label": lbl, "kind": kind}
             for a, b, lbl, kind in EDGES if a in sys_by_id and b in sys_by_id]
    return {"schemaVersion": 1, "ref": ref, "commit": sha, "files": len(files),
            "width": full_w + 120, "height": y - BAND_GAP + 60,
            "lanes": lanes, "systems": systems, "components": components, "edges": edges,
            "tier2": tier2}


# ---- the overlay of one DAG ---------------------------------------------------------------------------

def _dag_tasks(doc: dict) -> list[dict]:
    if isinstance(doc.get("nodes"), list) and doc["nodes"]:
        return [dict(t, _node=n.get("id")) for n in doc["nodes"] for t in (n.get("tasks") or ())]
    out = []
    for t in doc.get("tasks") or ():
        tid = str(t.get("id") or "")
        out.append(dict(t, _node=tid.split("-", 1)[0] if "-" in tid else str(doc.get("project") or "main")))
    return out


def overlay(atlas: dict, doc: dict, files_at_ref: set[str]) -> dict[str, Any]:
    """Which files, components and systems each DAG node adds or changes. Base positions never move."""
    comp_by_key = {(c["system"], c["label"]): c for c in atlas["components"]}
    sys_by_id = {s["id"]: s for s in atlas["systems"]}
    tier2 = atlas.get("tier2") or []
    nodes: list[str] = []
    titles: dict[str, list[str]] = defaultdict(list)
    per_file: dict[str, dict] = {}
    patterns: dict[str, list[str]] = defaultdict(list)
    new_comp: dict[str, dict] = {}
    unmapped: list[str] = []
    for t in _dag_tasks(doc):
        node = str(t["_node"])
        if node not in nodes:
            nodes.append(node)
        titles[node].append(str(t.get("title") or t.get("id")))
        for raw in t.get("owns") or ():
            path = str(raw).strip()
            if not path:
                continue
            key = component_of(path.split("*", 1)[0] if "*" in path else path)
            if key is None:
                continue
            comp = comp_by_key.get(key)
            if comp is None and key[0] not in sys_by_id:
                unmapped.append(path)                   # a system that does not exist at this ref yet
                continue
            if comp is None:
                sid, label = key
                cid = f"{sid}:{_slug(label)}"
                if cid not in new_comp:
                    s = sys_by_id[sid]
                    k = len([c for c in new_comp.values() if c["system"] == sid])
                    g = s["grow"]
                    cols = s["cols"]
                    r, kk = divmod(k, cols)
                    new_comp[cid] = {"id": cid, "system": sid, "label": label, "slot": -1, "files": 0,
                                     "recent": 0, "security": False, "contract": False, "new": True,
                                     "x": g["x"] + kk * (TILE_W + GAP), "y": g["y"] + r * (TILE_H + GAP),
                                     "w": TILE_W, "h": TILE_H}
                comp = new_comp[cid]
            if "*" in path:
                if node not in patterns[comp["id"]]:
                    patterns[comp["id"]].append(node)
                continue
            entry = per_file.setdefault(path, {
                "path": path, "component": comp["id"], "system": comp["system"],
                "status": "changed" if path in files_at_ref else "added", "kind": file_kind(path),
                "nodes": [], "tasks": []})
            if node not in entry["nodes"]:
                entry["nodes"].append(node)
            if t.get("id") and t["id"] not in entry["tasks"]:
                entry["tasks"].append(str(t["id"]))
    files = sorted(per_file.values(), key=lambda f: (f["component"], f["kind"] == "test", f["kind"], f["path"]))
    for f in files:
        f["security"] = _is_security(f["path"], tier2) and f["kind"] != "test"
        f["contract"] = f["kind"] == "contract"
        f["data"] = f["kind"] in ("entity", "indexes") or "/storage/" in f["path"] or "/database/" in f["path"]
        f["id"] = "f:" + f["path"]
    # File tiles packed inside their component tile (a map you zoom into).
    comps = {c["id"]: c for c in atlas["components"]} | new_comp
    by_comp: dict[str, list[dict]] = defaultdict(list)
    for f in files:
        by_comp[f["component"]].append(f)
    for cid, fs in by_comp.items():
        c = comps[cid]
        ix, iy, iw, ih = c["x"] + 6, c["y"] + 24, c["w"] - 12, c["h"] - 30
        n = len(fs)
        cols = max(1, int(math.ceil(math.sqrt(n * iw / ih * 0.35))))
        rows = int(math.ceil(n / cols))
        g = 0.6
        tw, th = (iw - (cols - 1) * g) / cols, (ih - (rows - 1) * g) / rows
        for i, f in enumerate(fs):
            r, k = divmod(i, cols)
            f.update({"x": round(ix + k * (tw + g), 2), "y": round(iy + r * (th + g), 2),
                      "w": round(tw, 2), "h": round(th, 2)})
    comp_stat: dict[str, dict] = {}
    for cid in set(by_comp) | set(patterns):
        fs = by_comp.get(cid, [])
        node_set = list(dict.fromkeys([n for f in fs for n in f["nodes"]] + patterns.get(cid, [])))
        comp_stat[cid] = {"status": "added" if cid in new_comp else "changed",
                          "added": sum(1 for f in fs if f["status"] == "added"),
                          "changed": sum(1 for f in fs if f["status"] == "changed"),
                          "patterns": len(patterns.get(cid, [])), "nodes": node_set}
    sys_stat: dict[str, dict] = {}
    for cid, st in comp_stat.items():
        sid = comps[cid]["system"]
        e = sys_stat.setdefault(sid, {"components": 0, "added": 0, "changed": 0, "nodes": []})
        e["components"] += 1
        e["added"] += st["added"]
        e["changed"] += st["changed"]
        for n in st["nodes"]:
            if n not in e["nodes"]:
                e["nodes"].append(n)
    # Data stores light up when a node touches entities/indexes (Mongo), object storage (MinIO) or
    # declares the matching service.
    store_nodes: dict[str, list[str]] = defaultdict(list)
    for t in _dag_tasks(doc):
        node = str(t["_node"])
        svcs = {str(s).lower() for s in (t.get("services") or ())}
        owns = " ".join(str(p) for p in (t.get("owns") or ()))
        hits = set()
        if "mongo" in svcs or re.search(r"\.entit(y|ies)\.ts|expected-indexes|boot-collections", owns):
            hits.add("mongo")
        if "redis" in svcs:
            hits.add("redis")
        if "minio" in svcs or "/storage/" in owns or "object-store" in owns:
            hits.add("minio")
        if "clamd" in svcs:
            hits.add("clamd")
        for h in hits:
            if h in sys_by_id and node not in store_nodes[h]:
                store_nodes[h].append(node)
    for sid, ns in store_nodes.items():
        sys_stat.setdefault(sid, {"components": 0, "added": 0, "changed": 0, "nodes": []})["nodes"] = ns
    return {"nodes": nodes, "titles": dict(titles), "files": files, "components": comp_stat,
            "systems": sys_stat, "new_components": list(new_comp.values()),
            "patterns": {k: v for k, v in patterns.items()}, "unmapped": sorted(set(unmapped))}


# ---- the scene script ---------------------------------------------------------------------------------

def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _short_names(paths: list[str]) -> list[str]:
    """File names for narration; a repeated name gets its parent folder so each name is distinct."""
    base = Counter(p.rsplit("/", 1)[-1] for p in paths)
    out = []
    for p in paths:
        parts = p.split("/")
        out.append("/".join(parts[-2:]) if base[parts[-1]] > 1 and len(parts) > 1 else parts[-1])
    return list(dict.fromkeys(out))


def _join(items: list[str], limit: int = 5) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    head = items[:limit]
    more = len(items) - len(head)
    text = ", ".join(head[:-1]) + (" and " if len(head) > 1 else "") + head[-1] if len(head) > 1 else head[0]
    return text + (f", plus {more} more" if more > 0 else "")


def compile_script(atlas: dict, ov: dict, dag_text: str, title: str) -> dict:
    """The deterministic scene script: overview -> each DAG node by zoom level -> the result."""
    import hashlib
    digest = "sha256:" + hashlib.sha256(dag_text.encode("utf-8")).hexdigest()
    sys_by_id = {s["id"]: s for s in atlas["systems"]}
    comps = {c["id"]: c for c in atlas["components"]} | {c["id"]: c for c in ov["new_components"]}
    lane_label = dict(LANES)
    scenes: list[dict] = []

    def add(chapter: str, title_: str, narration: str, camera: list[str], *, level: int, lit: Any,
            reveal: list[str] | None = None, edges: list[str] | None = None, focus: list[str] | None = None):
        scenes.append({"id": f"S{len(scenes) + 1:02d}", "chapter": chapter, "when": chapter, "title": title_[:110],
                       "narration": narration.strip(), "camera": camera, "shows": camera, "level": level,
                       "lit": lit, "reveal": reveal or [], "edges": edges or [], "focus": focus or []})

    real = [s for s in atlas["systems"] if not s["store"]]
    lanes_present = [ln["id"] for ln in atlas["lanes"]]
    add("Today", "The whole application today",
        f"This is the whole application at {atlas['ref']}, commit {atlas['commit'][:9]}. It has "
        f"{_plural(len(real), 'system')} and {_plural(len(atlas['components']), 'component')} built from "
        f"{atlas['files']:,} tracked files, plus {_plural(sum(1 for s in atlas['systems'] if s['store']), 'data store')}. "
        f"Read it top to bottom: {_join([lane_label[x].lower() for x in lanes_present], 6)}. "
        f"Every DAG walk-through uses this same map, so you watch one system grow.",
        ["all"], level=0, lit=[])
    add("Today", "How a request travels through the system",
        "A person works in the web app, which talks to the API over HTTPS and the /tp WebSocket. The API "
        "orchestrates everything: it calls the Typst render worker, the worker pods, the memory engine and the "
        "voice pipeline, and it keeps state in MongoDB, Redis and MinIO. Shared contracts and the module spec "
        "keep the clients and the API on the same types.",
        ["all"], level=0, lit=[], edges=[e["id"] for e in atlas["edges"]])
    total_added = sum(1 for f in ov["files"] if f["status"] == "added")
    total_changed = len(ov["files"]) - total_added
    touched = [sid for sid in ov["systems"] if not sys_by_id[sid]["store"]]
    add("Wave", f"What {title} changes",
        f"{title} has {_plural(len(ov['nodes']), 'part')}: {_join(ov['nodes'], 8)}. Together they add "
        f"{_plural(total_added, 'file')} and change {_plural(total_changed, 'existing file')} in "
        f"{_plural(len(ov['components']), 'component')} across {_plural(len(touched), 'system')}: "
        f"{_join([sys_by_id[s]['label'].split(' · ')[0] for s in touched], 6)}. Green is new, amber is changed.",
        ["all"], level=0, lit="all")

    lit_so_far: list[str] = []
    for node in ov["nodes"]:
        nfiles = [f for f in ov["files"] if node in f["nodes"]]
        ncomps = [cid for cid, st in ov["components"].items() if node in st["nodes"]]
        nsys = [sid for sid, st in ov["systems"].items() if node in st["nodes"]]
        lit_now = lit_so_far + [node]
        first = (ov["titles"].get(node) or [node])[0]
        goal = re.sub(r"^\S+\s+\S+:\s*", "", first)
        added = sum(1 for f in nfiles if f["status"] == "added")
        add(node, f"{node}: where this part lands",
            f"Part {node} has {_plural(len(ov['titles'].get(node, [])), 'task')}. It starts with: {goal}. "
            f"It adds {_plural(added, 'file')} and changes {_plural(len(nfiles) - added, 'file')} in "
            f"{_plural(len(ncomps), 'component')}, and it touches "
            f"{_join([sys_by_id[s]['label'].split(' · ')[0] for s in nsys], 6)}.",
            nsys or ["all"], level=0, lit=lit_now, focus=nsys)
        sys_rank = sorted([s for s in nsys if not sys_by_id[s]["store"]],
                          key=lambda s: (-sum(1 for f in nfiles if f["system"] == s and f["kind"] != "test"), s))
        for sid in sys_rank[:2]:
            sc = [c for c in ncomps if comps[c]["system"] == sid]
            new_names = [comps[c]["label"] for c in sc if ov["components"][c]["status"] == "added"]
            code_n = lambda c: sum(1 for f in nfiles if f["component"] == c and f["kind"] != "test")
            sc_sorted = sorted(sc, key=lambda c: (-code_n(c), comps[c]["label"]))
            add(node, f"{node}: inside {sys_by_id[sid]['label'].split(' · ')[0]}",
                f"Inside {sys_by_id[sid]['label']}, part {node} works in {_plural(len(sc), 'component')}: "
                f"{_join([comps[c]['label'] for c in sc_sorted], 6)}."
                + (f" New components: {_join(new_names, 4)}." if new_names else "")
                + " The rest of the system stays as it is, shown in grey.",
                [sid], level=1, lit=lit_now, focus=sc)
        comp_rank = sorted([c for c in ncomps if any(f["component"] == c and f["kind"] != "test" for f in nfiles)],
                           key=lambda c: (-sum(1 for f in nfiles if f["component"] == c and f["kind"] != "test"),
                                          comps[c]["label"]))
        for cid in comp_rank[:2]:
            cf = [f for f in nfiles if f["component"] == cid]
            kinds = Counter(f["kind"] for f in cf)
            parts = [f"1 {KIND_ONE.get(k, k)}" if n == 1 else f"{n} {KIND_LABEL.get(k, k)}"
                     for k, n in kinds.most_common()]
            names = _short_names([f["path"] for f in cf if f["kind"] != "test"])
            add(node, f"{node}: the code in {comps[cid]['label']}",
                f"Zoom into {comps[cid]['label']}. Part {node} touches {_plural(len(cf), 'file')} here: "
                f"{_join(parts, 5)}. Key files: {_join(names, 5)}.",
                [cid], level=2, lit=lit_now, reveal=[f["id"] for f in cf], focus=[f["id"] for f in cf])
        con = [f for f in nfiles if f["contract"]]
        dat = [f for f in nfiles if f["data"]]
        sec = [f for f in nfiles if f["security"]]
        if con or dat or sec:
            cam = list(dict.fromkeys([f["component"] for f in con + dat + sec]))
            stores = [s for s in nsys if sys_by_id[s]["store"]]
            bits = []
            if con:
                bits.append(f"{_plural(len(con), 'interface or contract file')} ({_join(_short_names([f['path'] for f in con]), 3)})")
            if dat:
                bits.append(f"{_plural(len(dat), 'data file')} for entities, indexes and stores"
                            + (f", which reach {_join([sys_by_id[s]['label'] for s in stores], 4)}" if stores else ""))
            if sec:
                bits.append(f"{_plural(len(sec), 'security-sensitive file')} on tier-2 surfaces such as auth, tenancy, "
                            "privacy and guards; these run the full suite with negative controls in CI")
            add(node, f"{node}: interfaces, data and security",
                f"Now the cross-cutting view of part {node}: {'; '.join(bits)}.",
                cam + stores, level=3, lit=lit_now, reveal=[f["id"] for f in con + dat + sec],
                focus=[f["id"] for f in con + dat + sec] + stores,
                edges=[e["id"] for e in atlas["edges"] if e["to"] in stores or (con and e["kind"] == "contract")])
        lit_so_far.append(node)
    add("After", f"The application after {title}",
        f"This is the same map after every part of {title} is merged: {_plural(total_added, 'new file')} and "
        f"{_plural(total_changed, 'changed file')}, with the new components in each system's room to grow. "
        "Add a note on any scene to send a change back to the DAG writer.",
        ["all"], level=0, lit="all", reveal=[f["id"] for f in ov["files"]])
    return {"schemaVersion": 1, "kind": "atlas", "dag_digest": digest, "title": title, "scenes": scenes}


def check_script(script: dict, atlas: dict, ov: dict) -> list[str]:
    """Deterministic check: every id that a scene names exists in the map or the overlay."""
    known = {"all"} | {s["id"] for s in atlas["systems"]} | {c["id"] for c in atlas["components"]} \
        | {c["id"] for c in ov["new_components"]} | {f["id"] for f in ov["files"]}
    edges = {e["id"] for e in atlas["edges"]}
    nodes = set(ov["nodes"])
    found = []
    ids = [s["id"] for s in script.get("scenes") or ()]
    if ids != [f"S{n:02d}" for n in range(1, len(ids) + 1)]:
        found.append("A001 scene ids must be S01, S02, ... in order")
    for s in script.get("scenes") or ():
        for ref in list(s["camera"]) + list(s["reveal"]) + list(s["focus"]):
            if ref not in known:
                found.append(f"A002 {s['id']}: names '{ref}', which the map does not hold")
        for e in s["edges"]:
            if e not in edges:
                found.append(f"A003 {s['id']}: unknown edge '{e}'")
        if s["lit"] != "all":
            for n in s["lit"]:
                if n not in nodes:
                    found.append(f"A004 {s['id']}: unknown DAG part '{n}'")
        if len(s["narration"]) < 20:
            found.append(f"A005 {s['id']}: narration too short")
    return found


# The local voice (founder 2026-12-02: "use the local voice rendering that the dvb work was doing"):
# Kokoro-82M, voice am_michael at speed 1.12, -16 LUFS, the DVB video studio settings. It renders on the
# CPU so it needs no GPU admission. JBI_TTS_PYTHON names the interpreter that has kokoro and torch.
TTS_PYTHON_DEFAULT = "/tmp/dvb-demo-runner/tts-venv/bin/python"
TTS_SCRIPT = DATA / "tts_kokoro.py"
TTS_VOICE, TTS_SPEED = "am_michael", 1.12
TTS_CACHE = Path(os.environ.get("JBI_TTS_CACHE", str(Path.home() / ".cache" / "jbi" / "tts")))


def tts_python() -> str | None:
    cand = os.environ.get("JBI_TTS_PYTHON") or TTS_PYTHON_DEFAULT
    return cand if cand and Path(cand).is_file() else None


def narrate(script: dict, out_dir: Path, *, timeout_s: int = 1800) -> dict:
    """Render each scene's narration to audio/<hash>.mp3 with the local voice; add `audio` to each scene.

    Returns {"voice": ..., "rendered": n} or {"voice": None, "reason": ...}. The player falls back to the
    browser's speech engine only for a scene with no audio."""
    py = tts_python()
    if not py or not TTS_SCRIPT.is_file():
        return {"voice": None, "reason": "no local TTS interpreter (set JBI_TTS_PYTHON)"}
    items = []
    for sc in script["scenes"]:
        key = f"{TTS_VOICE}_" + hashlib.sha256(f"{TTS_VOICE}|{TTS_SPEED}|{sc['narration']}".encode()).hexdigest()[:16]
        sc["_tts_key"] = key
        if key not in {i["key"] for i in items}:
            items.append({"key": key, "text": sc["narration"]})
    todo = [i for i in items if not (TTS_CACHE / f"{i['key']}.mp3").is_file()]
    stdout, why = None, ""
    if todo and os.environ.get("JBI_TTS_DEVICE", "gate") == "gate":
        # GPU through GATE (no GPU work outside GATE). On the CPU Kokoro takes about 70 s per scene.
        stdout, why = _narrate_via_gate(py, items)
    if stdout is None:
        req = {"items": items, "out": str(TTS_CACHE), "voice": TTS_VOICE, "speed": TTS_SPEED, "device": "cpu", "threads": 4}
        try:
            proc = subprocess.run([py, str(TTS_SCRIPT)], input=json.dumps(req), capture_output=True, text=True,
                                  timeout=timeout_s, env={**os.environ, "PATH": "/usr/local/bin:/usr/bin:/bin:" + os.environ.get("PATH", "")})
        except (OSError, subprocess.TimeoutExpired) as exc:
            for sc in script["scenes"]:
                sc.pop("_tts_key", None)
            return {"voice": None, "reason": f"local TTS failed: {exc} {why}".strip()}
        if proc.returncode != 0:
            for sc in script["scenes"]:
                sc.pop("_tts_key", None)
            return {"voice": None, "reason": "local TTS failed: " + (proc.stderr.strip().splitlines() or ["?"])[-1][:300]}
        stdout = proc.stdout
    class _P:                                   # keep the lines below unchanged
        pass
    proc = _P(); proc.stdout = stdout
    durations = json.loads(proc.stdout.strip().splitlines()[-1])["durations"]
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for sc in script["scenes"]:
        key = sc.pop("_tts_key")
        shutil.copyfile(TTS_CACHE / f"{key}.mp3", audio_dir / f"{key}.mp3")
        sc["audio"] = {"src": f"audio/{key}.mp3", "duration_s": durations[key]}
    return {"voice": f"Kokoro-82M {TTS_VOICE}", "rendered": len(items)}


def _narrate_via_gate(py: str, items: list[dict], *, cap_gb: float = 6.0, cpus: float = 4.0,
                      timeout_s: int = 1500) -> tuple[str | None, str]:
    """Run the Kokoro render as one GATE job on the GPU. Returns (stdout, reason); stdout None = not run."""
    import time
    import urllib.request
    TTS_CACHE.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256("".join(i["key"] for i in items).encode()).hexdigest()[:10]
    req_p, out_p, log_p = (TTS_CACHE / f".req-{tag}.json", TTS_CACHE / f".out-{tag}.json", TTS_CACHE / f".log-{tag}.txt")
    req_p.write_text(json.dumps({"items": items, "out": str(TTS_CACHE), "voice": TTS_VOICE, "speed": TTS_SPEED,
                                 "device": "cuda", "threads": int(cpus)}), encoding="utf-8")
    out_p.unlink(missing_ok=True)
    cmd = (f"PATH=/usr/local/bin:/usr/bin:/bin {py} {TTS_SCRIPT} < {req_p} > {out_p}.tmp 2> {log_p}"
           f" && mv {out_p}.tmp {out_p}")
    body = json.dumps({"name": f"jbi-tts-{tag}", "cmd": cmd, "mem_cap_gb": cap_gb, "cpus": cpus}).encode()
    try:
        r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8800/jobs", data=body, method="POST",
                                                          headers={"content-type": "application/json"}), timeout=30)
        job = json.loads(r.read().decode() or "{}")
    except Exception as exc:                         # refused (409) or GATE down: the caller uses the CPU
        return None, f"GATE refused the TTS job: {exc}"
    jid, t0 = job.get("id"), time.time()
    while time.time() - t0 < timeout_s:
        time.sleep(3)
        if out_p.is_file() and out_p.stat().st_size > 2:
            return out_p.read_text(encoding="utf-8"), ""
        try:
            st = json.loads(urllib.request.urlopen("http://127.0.0.1:8800/status", timeout=15).read().decode())
        except Exception:
            continue
        done = [f for f in st.get("finished") or () if f.get("id") == jid]
        if done and done[0].get("state") != "done" and not out_p.is_file():
            tail = log_p.read_text(encoding="utf-8", errors="replace")[-300:] if log_p.is_file() else ""
            return None, f"GATE TTS job {jid} {done[0].get('state')}: {tail}"
    return None, f"GATE TTS job {jid} timed out"


def write_atlas(out_dir: Path, repo: Path | str, dag_text: str, *, title: str, ref: str = "origin/develop",
                voice: bool = True) -> Path:
    """Build the base map, the overlay and the script, check them, and write a self-contained player."""
    doc = json.loads(dag_text)
    base = build_atlas(repo, ref)
    files, _sha = tree_files(Path(repo), ref)
    ov = overlay(base, doc, set(files))
    script = compile_script(base, ov, dag_text, title)
    problems = check_script(script, base, ov)
    if problems:
        raise ValueError("atlas script fails the check:\n" + "\n".join(problems))
    out_dir.mkdir(parents=True, exist_ok=True)
    script["voice"] = narrate(script, out_dir) if voice else {"voice": None, "reason": "voice disabled"}
    shutil.copyfile(PLAYER, out_dir / "index.html")
    shutil.copyfile(ANIME, out_dir / "anime.umd.min.js")
    (out_dir / "atlas.json").write_text(json.dumps({"map": base, "overlay": ov}, indent=1) + "\n", encoding="utf-8")
    (out_dir / "script.json").write_text(json.dumps(script, indent=1) + "\n", encoding="utf-8")
    if not (out_dir / "notes.json").exists():
        (out_dir / "notes.json").write_text(json.dumps({"dag_digest": script["dag_digest"], "notes": {}}) + "\n",
                                            encoding="utf-8")
    return out_dir
