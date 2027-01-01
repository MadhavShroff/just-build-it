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
    if re.search(r"(\.spec\.|\.test\.|e2e-spec|/__tests__/|/tests?/|_test\.py$|test_.*\.py$)", path.lower()) \
            or path.endswith("_test.go"):                # Go builds main_TEST.go as product code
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
    node_meta: dict[str, dict[str, Any]] = {}
    per_file: dict[str, dict] = {}
    patterns: dict[str, list[str]] = defaultdict(list)
    new_comp: dict[str, dict] = {}
    unmapped: list[str] = []
    for t in _dag_tasks(doc):
        node = str(t["_node"])
        if node not in nodes:
            nodes.append(node)
        nm = node_meta.setdefault(node, {"goals": [], "contracts": [], "invariants": [], "spec_details": [], "tasks": {}})
        title_str = str(t.get("title") or t.get("id"))
        titles[node].append(title_str)
        goal_str = str(t.get("goal") or "").strip()
        if goal_str and goal_str not in nm["goals"]:
            nm["goals"].append(goal_str)
        for field in ("contracts", "invariants", "spec_details"):
            for item in (t.get(field) or ()):
                s_item = str(item).strip()
                if s_item and s_item not in nm[field]:
                    nm[field].append(s_item)
        tid = str(t.get("id") or "")
        if tid:
            nm["tasks"][tid] = {"title": title_str, "goal": goal_str}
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
                "nodes": [], "tasks": [], "purpose": ""})
            if node not in entry["nodes"]:
                entry["nodes"].append(node)
            if tid and tid not in entry["tasks"]:
                entry["tasks"].append(tid)
            if not entry["purpose"]:
                entry["purpose"] = _file_purpose(path, entry["kind"], entry["status"], title_str, goal_str)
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
    return {"nodes": nodes, "titles": dict(titles), "node_meta": node_meta, "files": files, "components": comp_stat,
            "systems": sys_stat, "new_components": list(new_comp.values()),
            "patterns": {k: v for k, v in patterns.items()}, "unmapped": sorted(set(unmapped))}


# ---- the scene script ---------------------------------------------------------------------------------

_FILE_TOKEN_RX = re.compile(
    r"`?[\w./-]+\.(?:ts|tsx|js|jsx|mjs|cjs|rs|py|sh|json|typ|proto|sql|md)`?",
    re.I,
)
_CODE_FENCE_RX = re.compile(r"`([^`]+)`")
_WS_RX = re.compile(r"\s+")

_KIND_BADGE = {
    "entity": "ENTITY", "indexes": "INDEX", "controller": "CONTROLLER", "service": "SERVICE",
    "module": "MODULE", "contract": "CONTRACT", "guard": "GUARD", "rust": "WORKER",
    "ui": "UI", "config": "CONFIG", "script": "SCRIPT", "code": "CODE", "test": "TEST",
}


def _human_name(path: str) -> str:
    """Turn a file path into a clean architectural title without extensions."""
    base = path.rsplit("/", 1)[-1]
    base = re.sub(
        r"\.(?:e2e-spec|spec|test|entities|entity|expected-indexes|controller|gateway|service|"
        r"processor|adapter|listener|registry|module|contract|policy|guard|interceptor)\.[a-z]+$",
        "",
        base,
        flags=re.I,
    )
    base = re.sub(r"\.[a-z0-9]+$", "", base, flags=re.I)
    base = re.sub(r"[-_]+", " ", base).strip()
    return base[:1].upper() + base[1:] if base else path


def _clean_prose(text: str, *, max_chars: int = 260) -> str:
    """Strip code punctuation and raw file paths so text reads cleanly when spoken."""
    s = str(text or "").strip()
    if not s:
        return ""
    # Replace raw file names with clean conceptual phrases before stripping backticks.
    s = _FILE_TOKEN_RX.sub(lambda m: _human_name(m.group(0).strip("`")), s)
    s = _CODE_FENCE_RX.sub(lambda m: m.group(1).replace("_", " "), s)
    # Remove TypeScript interface braces or verbose code snippets from spoken prose.
    s = re.sub(r"\{[^}]{24,}\}", "typed contract", s)
    s = _WS_RX.sub(" ", s).strip()
    if len(s) > max_chars:
        cut = s[:max_chars]
        end = max(cut.rfind(". "), cut.rfind("; "))
        s = (cut[:end + 1] if end > max_chars // 2 else cut.rsplit(" ", 1)[0].rstrip(",;:") + ".")
    return s


def _first_sentence(text: str, *, max_chars: int = 190) -> str:
    clean = _clean_prose(text, max_chars=max_chars * 2)
    if not clean:
        return ""
    m = re.search(r"^(.+?[.!?])(?:\s|$)", clean)
    sent = m.group(1) if m else clean
    if len(sent) > max_chars:
        sent = sent[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return sent


def _file_purpose(path: str, kind: str, status: str, task_title: str, task_goal: str) -> str:
    """Concise 1-line explanation of what a file/entity/service does and why it exists."""
    verb = "Adds" if status == "added" else "Updates"
    role = KIND_ONE.get(kind, "code")
    clean_title = re.sub(r"^[A-Z]\d+\s+B\w+:\s*", "", str(task_title or "")).strip()
    summary = _first_sentence(task_goal, max_chars=135) or _first_sentence(clean_title, max_chars=135)
    if summary:
        return f"{verb} {role}: {summary}"
    return f"{verb} {role} for {_human_name(path)}."


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _short_names(paths: list[str]) -> list[str]:
    """File names for compact display; a repeated name gets its parent folder so each name is distinct."""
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


def _role_impact_phrase(files: list[dict]) -> str:
    """Explain what the controllers, entities, services, contracts and UI views accomplish together."""
    kinds = Counter(f["kind"] for f in files if f["kind"] != "test")
    bits: list[str] = []
    if kinds["entity"] or kinds["indexes"]:
        bits.append("durable data entities and explicit index contracts")
    if kinds["service"]:
        bits.append("domain orchestration services")
    if kinds["controller"]:
        bits.append("API endpoints and real-time gateways")
    if kinds["contract"]:
        bits.append("strict shared type contracts")
    if kinds["guard"]:
        bits.append("security and policy guards")
    if kinds["rust"]:
        bits.append("sandboxed native worker execution")
    if kinds["ui"]:
        bits.append("interactive user-facing screens")
    if not bits:
        return "supporting configuration and verification"
    return _join(bits, 4)


def _global_data_model_fit(files: list[dict], stores: list[str], sys_by_id: dict[str, dict],
                           nm: dict[str, Any]) -> str:
    """Explain how the added or updated entities fit into the global Tangram data model."""
    paths = " ".join(f["path"] for f in files)
    anchors: list[str] = []
    if "mikro-orm.config" in paths or any(f["kind"] == "entity" for f in files):
        anchors.append("registers new MikroORM entities inside the shared tenant-scoped MongoDB schema")
    if "boot-collections" in paths or "boot-index-roster" in paths or any(f["kind"] == "indexes" for f in files):
        anchors.append("pins startup collection and index assertions so production boots fail closed if an index is missing")
    if "project-store-census" in paths or "project-snapshot-policy" in paths or "p02" in paths:
        anchors.append("wires every store into the P02 project store census for consistent snapshots and erasure")
    if "pii-collections" in paths or "privacy" in paths:
        anchors.append("declares privacy and erasure boundaries in the global PII inventory")
    if stores:
        store_names = _join([sys_by_id[s]["label"] for s in stores], 4)
        anchors.append(f"persists and coordinates state across {store_names}")
    if not anchors:
        return "Integrates with existing application state through typed domain ports without introducing unmanaged storage."
    lead = anchors[0][:1].upper() + anchors[0][1:]
    if len(anchors) == 1:
        return lead + "."
    return lead + ", and " + "; ".join(anchors[1:]) + "."


def _abstraction_rationale(nm: dict[str, Any], files: list[dict]) -> str:
    """Explain why the chosen abstractions are right by surfacing key invariants and guardrails."""
    invs = [_first_sentence(x, max_chars=155) for x in (nm.get("invariants") or ()) if x]
    invs = [x for x in invs if len(x) > 18]
    if len(invs) >= 2:
        return f"This abstraction enforces clear safety boundaries: {invs[0]} {invs[1]}"
    if len(invs) == 1:
        return f"This abstraction is chosen so the system enforces a hard invariant: {invs[0]}"
    if any(f["security"] for f in files):
        return "Isolating policy checks behind explicit guards and typed contracts keeps tenant boundaries enforceable across every caller."
    if any(f["contract"] for f in files):
        return "Freezing shared wire contracts prevents drift between the frontend, backend, and background workers."
    return "Separating persistence, domain orchestration, and transport keeps each layer independently testable and safe to evolve."


def _node_mission(node: str, ov: dict) -> str:
    """High-level summary of what a DAG node accomplishes across its tasks."""
    nm = (ov.get("node_meta") or {}).get(node) or {}
    goals = [_first_sentence(g, max_chars=155) for g in (nm.get("goals") or ()) if g]
    if len(goals) >= 2:
        return f"{goals[0]} {goals[1]}"
    if goals:
        return goals[0]
    first = (ov["titles"].get(node) or [node])[0]
    clean = re.sub(r"^[A-Z]\d+\s+B\w+:\s*", "", first).strip()
    return _clean_prose(clean, max_chars=180)


def _build_ticker(files: list[dict], nm: dict[str, Any], stores: list[str], sys_by_id: dict[str, dict],
                  *, include_invariants: bool = True, limit: int = 28) -> list[dict[str, str]]:
    """Build the slowly scrolling dynamic list of concrete building blocks and design rules."""
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    # 1. Data stores first if present.
    for sid in stores:
        s = sys_by_id.get(sid)
        if not s:
            continue
        key = f"store:{sid}"
        if key not in seen:
            seen.add(key)
            items.append({
                "badge": "STORE", "title": s["label"],
                "detail": s.get("sub") or "Global backing store updated by this step.",
                "status": "changed",
            })
    # 2. Architectural code files (non-test first, prioritized by architectural impact).
    priority = {"entity": 0, "indexes": 1, "contract": 2, "controller": 3, "service": 4,
                "guard": 5, "rust": 6, "ui": 7, "module": 8, "config": 9, "code": 10, "script": 11, "test": 12}
    ordered = sorted(files, key=lambda f: (priority.get(f["kind"], 10), f["status"] != "added", f["path"]))
    for f in ordered:
        if f["kind"] == "test" and len(items) >= 12:
            continue
        title = _human_name(f["path"])
        key = f"{f['kind']}:{title.lower()}"
        if key in seen:
            continue
        seen.add(key)
        badge = "SECURITY" if f.get("security") else _KIND_BADGE.get(f["kind"], "CODE")
        items.append({
            "badge": badge, "title": title,
            "detail": f.get("purpose") or f"{'Adds' if f['status'] == 'added' else 'Updates'} {KIND_ONE.get(f['kind'], 'module')}.",
            "status": f["status"],
        })
        if len(items) >= limit - 4:
            break
    # 3. Key invariants / design rationale rules so the scrolling stream carries the 'why'.
    if include_invariants:
        for inv in (nm.get("invariants") or ())[:4]:
            clean = _first_sentence(inv, max_chars=155)
            if clean and clean not in seen:
                seen.add(clean)
                items.append({"badge": "INVARIANT", "title": "Design guardrail", "detail": clean, "status": "rule"})
    return items[:limit]


def compile_script(atlas: dict, ov: dict, dag_text: str, title: str,
                   *, narratives: dict[str, Any] | None = None) -> dict:
    """The deterministic scene script: high-level architectural explainer + zoom levels + scrolling blocks."""
    digest = "sha256:" + hashlib.sha256(dag_text.encode("utf-8")).hexdigest()
    sys_by_id = {s["id"]: s for s in atlas["systems"]}
    comps = {c["id"]: c for c in atlas["components"]} | {c["id"]: c for c in ov["new_components"]}
    node_meta = ov.get("node_meta") or {}
    lane_label = dict(LANES)
    overrides = narratives or {}
    scenes: list[dict] = []

    def add(chapter: str, title_: str, narration: str, camera: list[str], *, level: int, lit: Any,
            explainer: dict[str, str], ticker: list[dict[str, str]],
            reveal: list[str] | None = None, edges: list[str] | None = None, focus: list[str] | None = None):
        sid = f"S{len(scenes) + 1:02d}"
        ov_scene = overrides.get(sid) if isinstance(overrides.get(sid), dict) else None
        final_narr = str(ov_scene["narration"]).strip() if ov_scene and ov_scene.get("narration") else narration.strip()
        final_exp = dict(explainer)
        if ov_scene and isinstance(ov_scene.get("explainer"), dict):
            final_exp.update({k: str(v) for k, v in ov_scene["explainer"].items() if v})
        scenes.append({
            "id": sid, "chapter": chapter, "when": chapter, "title": title_[:110],
            "narration": final_narr, "explainer": final_exp, "ticker": ticker,
            "camera": camera, "shows": camera, "level": level,
            "lit": lit, "reveal": reveal or [], "edges": edges or [], "focus": focus or [],
        })

    real = [s for s in atlas["systems"] if not s["store"]]
    lanes_present = [ln["id"] for ln in atlas["lanes"]]
    add("Today", "The whole application today",
        f"Here is the full Tangram application baseline before this wave lands. "
        f"It spans {_plural(len(real), 'system')} arranged from user clients at the top down through application "
        f"services, specialized workers, shared contracts, and core data stores. "
        f"Every DAG walkthrough reuses this exact layout, so you can track how each new capability reshapes the same living architecture.",
        ["all"], level=0, lit=[],
        explainer={
            "what": f"Baseline map at {atlas['ref']} ({atlas['commit'][:9]}) with {_plural(len(real), 'system')} and {_plural(len(atlas['components']), 'component')}.",
            "data_model": "MongoDB holds tenant-scoped domain documents, Redis coordinates queues and leases, MinIO stores immutable blobs, and ClamAV scans uploads.",
            "why": "Keeping one stable coordinate system across every DAG lets you spot architectural growth and surface area immediately.",
            "impact": "Establishes the before-state against which every new entity, service, and controller is compared.",
        },
        ticker=[{"badge": s["kind"].upper(), "title": s["label"].split(" · ")[0],
                 "detail": s.get("sub") or f"{s['files']} tracked files across {len(s.get('components') or ())} components.",
                 "status": "rule"} for s in atlas["systems"]])

    add("Today", "How requests and data flow end to end",
        "Every user action starts in the web app or admin console and flows into the NestJS API over HTTPS or the real-time WebSocket. "
        "The API owns authorization, tenant isolation, and orchestration, delegating heavy rendering and background work to the Typst worker, pods, memory engine, and voice pipeline while committing durable state to MongoDB, Redis, and MinIO.",
        ["all"], level=0, lit=[], edges=[e["id"] for e in atlas["edges"]],
        explainer={
            "what": "Traces the live request, orchestration, and persistence backbone across all five architectural bands.",
            "data_model": "Shared contracts and the module spec DSL bind the frontend, API, and workers to one strict type system.",
            "why": "Centralizing auth and persistence in the API lets specialized workers stay stateless, sandboxed, and easy to bound.",
            "impact": "Every new wave capability plugs cleanly into these existing seams instead of inventing parallel stacks.",
        },
        ticker=[{"badge": e["kind"].upper(), "title": f"{sys_by_id[e['from']]['label'].split(' · ')[0]} -> {sys_by_id[e['to']]['label'].split(' · ')[0]}",
                 "detail": e["label"], "status": "rule"} for e in atlas["edges"]])

    total_added = sum(1 for f in ov["files"] if f["status"] == "added")
    total_changed = len(ov["files"]) - total_added
    touched = [sid for sid in ov["systems"] if not sys_by_id[sid]["store"]]
    wave_missions = [_first_sentence(_node_mission(n, ov), max_chars=110) for n in ov["nodes"][:4]]
    add("Wave", f"What {title} changes across the app",
        f"{title} delivers {_plural(len(ov['nodes']), 'major capability stream')} across {_join([sys_by_id[s]['label'].split(' · ')[0] for s in touched], 5)}. "
        f"Taken together, these changes introduce {_role_impact_phrase(ov['files'])}, expanding the application without disrupting unrelated subsystems. "
        f"Green marks brand-new capabilities and amber marks extensions to existing modules.",
        ["all"], level=0, lit="all",
        explainer={
            "what": f"Coordinates {len(ov['nodes'])} streams ({', '.join(ov['nodes'])}) adding {total_added} new modules and updating {total_changed} existing ones.",
            "data_model": _global_data_model_fit(ov["files"], [s for s in ov["systems"] if sys_by_id[s]["store"]], sys_by_id, {}),
            "why": "Splitting work into explicit capability streams lets each domain evolve behind frozen contracts and P02 store registration.",
            "impact": " ".join(wave_missions[:2]) or f"Advances the platform across {len(touched)} active systems.",
        },
        ticker=[{"badge": n, "title": f"Stream {n} ({len(ov['titles'].get(n, []))} tasks)",
                 "detail": _node_mission(n, ov), "status": "added"} for n in ov["nodes"]])

    lit_so_far: list[str] = []
    for node in ov["nodes"]:
        nfiles = [f for f in ov["files"] if node in f["nodes"]]
        ncomps = [cid for cid, st in ov["components"].items() if node in st["nodes"]]
        nsys = [sid for sid, st in ov["systems"].items() if node in st["nodes"]]
        nstores = [s for s in nsys if sys_by_id[s]["store"]]
        nreal_sys = [s for s in nsys if not sys_by_id[s]["store"]]
        nm = node_meta.get(node) or {}
        lit_now = lit_so_far + [node]
        mission = _node_mission(node, ov)
        role_phrase = _role_impact_phrase(nfiles)
        data_fit = _global_data_model_fit(nfiles, nstores, sys_by_id, nm)
        rationale = _abstraction_rationale(nm, nfiles)
        sys_names = _join([sys_by_id[s]["label"].split(" · ")[0] for s in nreal_sys], 5)

        add(node, f"{node}: architectural mission and app impact",
            f"Stream {node} upgrades {sys_names or 'the platform'} by introducing {role_phrase}. "
            f"{mission} "
            f"{data_fit} "
            f"{rationale}",
            nsys or ["all"], level=0, lit=lit_now, focus=nsys,
            explainer={
                "what": mission,
                "data_model": data_fit,
                "why": rationale,
                "impact": f"Extends {sys_names or 'core services'} across {_plural(len(ncomps), 'component')} while keeping untouched systems isolated.",
            },
            ticker=_build_ticker(nfiles, nm, nstores, sys_by_id))

        sys_rank = sorted(nreal_sys,
                          key=lambda s: (-sum(1 for f in nfiles if f["system"] == s and f["kind"] != "test"), s))
        for sid in sys_rank[:2]:
            sc = [c for c in ncomps if comps[c]["system"] == sid]
            sfiles = [f for f in nfiles if f["system"] == sid]
            new_names = [comps[c]["label"] for c in sc if ov["components"][c]["status"] == "added"]
            sys_short = sys_by_id[sid]["label"].split(" · ")[0]
            s_role = _role_impact_phrase(sfiles)
            s_goals = []
            for f in sfiles:
                for tid in f.get("tasks") or ():
                    g = ((nm.get("tasks") or {}).get(tid) or {}).get("goal") or ""
                    fs = _first_sentence(g, max_chars=150)
                    if fs and fs not in s_goals:
                        s_goals.append(fs)
                    if len(s_goals) >= 2:
                        break
                if len(s_goals) >= 2:
                    break
            goal_line = s_goals[0] if s_goals else mission
            new_line = f" It creates dedicated new modules for {_join(new_names, 3)} so new domain logic stays cleanly separated." if new_names else " It plugs directly into existing modules so callers keep one unified surface."
            add(node, f"{node}: what changes inside {sys_short}",
                f"Inside {sys_short}, stream {node} adds {s_role}. "
                f"{goal_line}{new_line} "
                f"Every grey module in this subsystem remains untouched, keeping blast radius narrow.",
                [sid], level=1, lit=lit_now, focus=sc,
                explainer={
                    "what": goal_line,
                    "data_model": _global_data_model_fit(sfiles, nstores if sid == "api" else [], sys_by_id, nm),
                    "why": rationale,
                    "impact": f"Focuses {sys_short} changes into {_plural(len(sc), 'component')}; all sibling modules stay untouched.",
                },
                ticker=_build_ticker(sfiles, nm, nstores if sid == "api" else [], sys_by_id))

        comp_rank = sorted([c for c in ncomps if any(f["component"] == c and f["kind"] != "test" for f in nfiles)],
                           key=lambda c: (-sum(1 for f in nfiles if f["component"] == c and f["kind"] != "test"),
                                          comps[c]["label"]))
        for cid in comp_rank[:2]:
            cf = [f for f in nfiles if f["component"] == cid]
            c_role = _role_impact_phrase(cf)
            c_label = comps[cid]["label"]
            c_goals = []
            for f in cf:
                for tid in f.get("tasks") or ():
                    g = ((nm.get("tasks") or {}).get(tid) or {}).get("goal") or ""
                    fs = _first_sentence(g, max_chars=155)
                    if fs and fs not in c_goals:
                        c_goals.append(fs)
                    if len(c_goals) >= 2:
                        break
                if len(c_goals) >= 2:
                    break
            c_what = " ".join(c_goals[:2]) if c_goals else mission
            c_data = _global_data_model_fit(cf, nstores if any(f["data"] for f in cf) else [], sys_by_id, nm)
            add(node, f"{node}: design of {c_label}",
                f"Zooming into {c_label}, this step builds {c_role}. "
                f"{c_what} "
                f"{rationale} "
                f"Scan the scrolling list for every entity, service, and guardrail wired here.",
                [cid], level=2, lit=lit_now, reveal=[f["id"] for f in cf], focus=[f["id"] for f in cf],
                explainer={
                    "what": c_what,
                    "data_model": c_data,
                    "why": rationale,
                    "impact": f"Delivers {c_role} inside {c_label} with explicit verification.",
                },
                ticker=_build_ticker(cf, nm, nstores if any(f["data"] for f in cf) else [], sys_by_id))

        con = [f for f in nfiles if f["contract"]]
        dat = [f for f in nfiles if f["data"]]
        sec = [f for f in nfiles if f["security"]]
        if con or dat or sec:
            cam = list(dict.fromkeys([f["component"] for f in con + dat + sec]))
            bits = []
            if con:
                bits.append("freezes shared wire and domain contracts so clients and services never drift")
            if dat:
                bits.append("integrates its new entities, indexes, and stores into the global MongoDB and P02 data model")
            if sec:
                bits.append("enforces auth, tenancy, and privacy invariants on tier-2 security surfaces verified with negative controls")
            add(node, f"{node}: global data model, contracts and security",
                f"At the cross-cutting layer, stream {node} {_join(bits, 3)}. "
                f"{data_fit} "
                f"{rationale}",
                cam + nstores, level=3, lit=lit_now, reveal=[f["id"] for f in con + dat + sec],
                focus=[f["id"] for f in con + dat + sec] + nstores,
                edges=[e["id"] for e in atlas["edges"] if e["to"] in nstores or (con and e["kind"] == "contract")],
                explainer={
                    "what": f"Cross-cutting contract, persistence, and security boundaries for stream {node}.",
                    "data_model": data_fit,
                    "why": rationale,
                    "impact": f"Touches {len(con)} contract, {len(dat)} data-model, and {len(sec)} tier-2 security surfaces.",
                },
                ticker=_build_ticker(con + dat + sec, nm, nstores, sys_by_id))
        lit_so_far.append(node)

    add("After", f"Overall application state after {title}",
        f"Once every stream of {title} merges, the application gains cohesive new capabilities across {_join([sys_by_id[s]['label'].split(' · ')[0] for s in touched], 5)}, "
        f"with all new entities registered in the global data model and protected by explicit index and security assertions. "
        f"Leave a note on any scene if you want the DAG writer to revise an abstraction or scope boundary.",
        ["all"], level=0, lit="all", reveal=[f["id"] for f in ov["files"]],
        explainer={
            "what": f"Complete post-wave state: {total_added} new modules and {total_changed} updated modules across {len(ov['nodes'])} streams.",
            "data_model": _global_data_model_fit(ov["files"], [s for s in ov["systems"] if sys_by_id[s]["store"]], sys_by_id, {}),
            "why": "Every new component lands inside its system's reserved room to grow with explicit contracts and fail-closed checks.",
            "impact": f"Upgrades the platform with {_role_impact_phrase(ov['files'])} while preserving existing architecture.",
        },
        ticker=_build_ticker(ov["files"], {}, [s for s in ov["systems"] if sys_by_id[s]["store"]], sys_by_id, include_invariants=False))

    return {"schemaVersion": 2, "kind": "atlas", "dag_digest": digest, "title": title, "scenes": scenes}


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


# The local voice (founder 2026-12-02: "use the local voice rendering that the dvb work was doing",
# sped up by 20% from 1.12 -> 1.34 per founder 2026-12-02): Kokoro-82M, voice am_michael, -16 LUFS.
TTS_PYTHON_DEFAULT = "/tmp/dvb-demo-runner/tts-venv/bin/python"
TTS_SCRIPT = DATA / "tts_kokoro.py"
TTS_VOICE, TTS_SPEED = "am_michael", 1.34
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
    pending = [i for i in items if not (TTS_CACHE / f"{i['key']}.mp3").is_file()]
    stdout, why = None, ""
    if pending and os.environ.get("JBI_TTS_DEVICE", "gate") == "gate":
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
                voice: bool = True, narratives: dict[str, Any] | None = None) -> Path:
    """Build the base map, the overlay and the script, check them, and write a self-contained player."""
    doc = json.loads(dag_text)
    base = build_atlas(repo, ref)
    files, _sha = tree_files(Path(repo), ref)
    ov = overlay(base, doc, set(files))
    script = compile_script(base, ov, dag_text, title, narratives=narratives)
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
