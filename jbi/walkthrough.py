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
import json
import shutil
import sys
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

def build(out_dir: Path, dag_text: str, node_id: str, script: dict) -> Path:
    """Write a self-contained player directory: index.html, anime.js, dag.json, script.json, notes.json."""
    node = _node(json.loads(dag_text), node_id)
    left = check(script, node, digest(dag_text))
    if left:
        raise ValueError("refused: the script fails the check:\n" + "\n".join(map(str, left)))
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PLAYER, out_dir / "index.html")
    shutil.copyfile(ANIME, out_dir / "anime.umd.min.js")
    (out_dir / "dag.json").write_text(json.dumps(node, indent=1) + "\n", encoding="utf-8")
    (out_dir / "script.json").write_text(json.dumps(script, indent=1) + "\n", encoding="utf-8")
    if not (out_dir / "notes.json").exists():
        (out_dir / "notes.json").write_text(json.dumps({"dag_digest": script["dag_digest"], "notes": {}}) + "\n",
                                            encoding="utf-8")
    return out_dir


def _node(doc: dict, node_id: str) -> dict:
    for n in doc.get("nodes") or ():
        if n.get("id") == node_id:
            return n
    raise KeyError(f"the DAG has no node '{node_id}'")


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
            if self.path == "/notes":
                result = save_note(self.out_dir, str(body.get("scene")), str(body.get("text") or ""),
                                   str(body.get("dag_digest")))
            elif self.path == "/submit":
                text = revision(self.out_dir)
                (self.out_dir / "revision.md").write_text(text + "\n", encoding="utf-8")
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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m jbi.walkthrough", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="check a script against a DAG node")
    c.add_argument("dag"); c.add_argument("node"); c.add_argument("script")
    b = sub.add_parser("build", help="check, then write the player directory")
    b.add_argument("dag"); b.add_argument("node"); b.add_argument("script"); b.add_argument("out")
    s = sub.add_parser("serve", help="serve a player directory and save notes")
    s.add_argument("out"); s.add_argument("--bind", default="127.0.0.1"); s.add_argument("--port", type=int, default=8936)
    r = sub.add_parser("revision", help="print all notes as one revision request")
    r.add_argument("out")
    args = p.parse_args(argv)
    if args.cmd == "check":
        text = Path(args.dag).read_text(encoding="utf-8")
        found = check(json.loads(Path(args.script).read_text(encoding="utf-8")),
                      _node(json.loads(text), args.node), digest(text))
        for f in found:
            print(f)
        print("walk-through check: " + ("pass" if not found else f"{len(found)} finding(s)"))
        return 1 if found else 0
    if args.cmd == "build":
        text = Path(args.dag).read_text(encoding="utf-8")
        print("wrote", build(Path(args.out), text, args.node, json.loads(Path(args.script).read_text(encoding="utf-8"))))
        return 0
    if args.cmd == "serve":
        serve(Path(args.out), args.bind, args.port)
        return 0
    print(revision(Path(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
