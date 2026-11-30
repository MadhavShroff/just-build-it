"""`jbi spec`: run the SPEC interview from a shell or a coding session (R13).

Each call is one step, so a coding session can drive the interview one turn at a time and a person
can run a long interview across days. The state lives in `<dir>/interview.json`; the SPEC is written
to `<dir>/SPEC.md` only when every required checklist item has an answer in the user's own words.

    jbi spec new <dir> --title "<the work>"     start an interview
    jbi spec say <dir> "<message>"             send one user message, print the reply
    jbi spec status <dir> [--json]             list the open and answered items
    jbi spec write <dir>                       write SPEC.md; exit 1 while an item is open
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import spec_interview as si
from .llm import Completer

STATE_FILE = "interview.json"
SPEC_FILE = "SPEC.md"


def add_parser(sub: argparse._SubParsersAction) -> None:
    spec = sub.add_parser("spec", help="interview the user for a behaviour SPEC (R13)")
    spec_sub = spec.add_subparsers(dest="spec_command", required=True)
    p_new = spec_sub.add_parser("new", help="start an interview in a directory")
    p_new.add_argument("dir", type=Path)
    p_new.add_argument("--title", required=True)
    p_new.add_argument("--force", action="store_true", help="replace an existing interview")
    p_say = spec_sub.add_parser("say", help="send one user message and print the reply")
    p_say.add_argument("dir", type=Path)
    p_say.add_argument("text")
    p_say.add_argument("--provider", default="claude", help="the provider account for the interview")
    p_say.add_argument("--offline", action="store_true", help="use the deterministic simulator")
    p_status = spec_sub.add_parser("status", help="list the open and answered checklist items")
    p_status.add_argument("dir", type=Path)
    p_status.add_argument("--json", action="store_true")
    p_write = spec_sub.add_parser("write", help="write SPEC.md when every required item has an answer")
    p_write.add_argument("dir", type=Path)


def _load(directory: Path) -> si.State:
    path = directory.expanduser() / STATE_FILE
    if not path.is_file():
        raise SystemExit(f"No interview at {path}. Start one with: jbi spec new {directory} --title ...")
    return si.State.from_json(path.read_text(encoding="utf-8"))


def _save(directory: Path, state: si.State) -> None:
    path = directory.expanduser() / STATE_FILE
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(state.to_json() + "\n", encoding="utf-8")
    tmp.replace(path)


def _completer(provider: str, offline: bool) -> Completer:
    if offline:
        from .simulator import offline_completer
        return offline_completer()
    from .providers import completer
    state = {"accounts": {provider: {"enabled": True}}, "config": {}}
    return completer(lambda: state)


def _status_lines(state: si.State) -> list[str]:
    lines = []
    for item in si.CHECKLIST:
        got = state.answers[item.id]
        lines.append(f"{'done' if got else 'OPEN'}  {item.id}: " + ("; ".join(got) if got else item.question))
    return lines


def run(args: argparse.Namespace, *, completer: Completer | None = None) -> int:
    directory: Path = args.dir.expanduser()
    if args.spec_command == "new":
        if (directory / STATE_FILE).exists() and not args.force:
            raise SystemExit(f"An interview exists at {directory / STATE_FILE}; pass --force to replace it.")
        directory.mkdir(parents=True, exist_ok=True)
        state = si.State(title=args.title)
        _save(directory, state)
        print(f"Interview started in {directory}. {si.next_question(state)}")
        return 0
    state = _load(directory)
    if args.spec_command == "say":
        reply = si.user_turn(state, args.text, completer or _completer(args.provider, args.offline))
        _save(directory, state)
        print(reply)
        open_items = state.open_items()
        print(f"[{len(si.CHECKLIST) - len(open_items)}/{len(si.CHECKLIST)} required items answered]",
              file=sys.stderr)
        return 0
    if args.spec_command == "status":
        if args.json:
            print(json.dumps({"title": state.title, "complete": state.complete(),
                              "open": [i.id for i in state.open_items()], "answers": state.answers,
                              "suggestions": state.suggestions}, indent=2))
        else:
            print("\n".join(_status_lines(state)))
        return 0
    if args.spec_command == "write":
        try:
            text = si.render_spec(state)
        except si.Incomplete as exc:
            print(f"jbi spec: {exc}", file=sys.stderr)
            return 1
        (directory / SPEC_FILE).write_text(text, encoding="utf-8")
        print(f"Wrote {directory / SPEC_FILE}")
        return 0
    raise SystemExit(f"unknown spec command {args.spec_command}")
