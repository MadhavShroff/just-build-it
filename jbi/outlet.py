"""The outlet for open requests: JBI gives each one to a command of the host, as one JSON document on stdin.

`<JBI home>/request-command.json` names the command: `{"command": ["/absolute/path", "argument"]}`. With no such file,
nothing runs. The command stores the document and exits 0. An answer comes back as the usual `request.answer` command.
JBI sends a document again when the request changes, when it ends, and when the command failed. So the receiver can get
the same document two times, and it must use `run.id` and `request` as the key. docs/PROTOCOL.md has the fields.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from . import briefs, policy_files
from .store import Store

SETTING, SENT = "request-command.json", "outlet.json"
TIMEOUT_S, POLL_S, RETRY_MAX_S = 30.0, 5.0, 300.0
PERSON, OPERATOR, UNCLEAR = "person", "operator", "unclear"
CHOICE_REASON = "a diagnosis found a choice that a person must make"
# What a diagnosis writes in QUESTION [<topic>]. The brief of the diagnosis lists the same words.
PERSON_TOPICS, OPERATOR_TOPICS = ("scope", "legal", "spend", "outside action"), ("requirements", "test")
OPERATOR_KINDS = ("infrastructure", "environment", "ownership_gap", "refused_lanes", "defect")
_QUESTION = re.compile(r"QUESTION(?: \[([^\]]*)\])?:\s*(\S.*)")
_CHOICE = re.compile(r"CHOICE \[([A-Za-z0-9][A-Za-z0-9 _-]{0,38})\]:\s*(\S.*)")
CHOICES_MAX = 4
# These fields say how a request ended, not what it asks.
_ENDS = ("status", "answer", "answered_by", "confirmation", "closed_reason")


def revision(request: Mapping) -> str:
    """A short name for what the request asks now. It changes when the question changes.

    The details of a needs-input request also hold the attempts and the kept commit. They change no question."""
    asks = ({"kind": request.get("kind"), "needs": request["needs"]} if request.get("needs")
            else {k: v for k, v in request.items() if k not in _ENDS})
    return hashlib.sha256(json.dumps(asks, sort_keys=True).encode()).hexdigest()[:16]


def _asked(request: Mapping) -> tuple[str | None, str, list[tuple[str, str]]]:
    """The topic, the question and the choices that a diagnosis wrote."""
    lines = str(request.get("body") or "").splitlines()
    at, question = next(((i, m) for i, line in enumerate(lines) if (m := _QUESTION.match(line))), (0, None))
    choices: dict[str, tuple[str, str]] = {}
    for line in lines[at + 1:] if question else ():
        match = _CHOICE.match(line)
        if not match:
            break                                       # the findings of the task start here
        choices[match.group(1).strip().lower()] = (match.group(1).strip(), match.group(2).strip())
    topic = (question.group(1) or "").strip().lower() if question else ""
    return topic or None, question.group(2).strip() if question else "", list(choices.values())


def _live(needs: list) -> bool:
    """True when the operator must run a live case after the act of the person. `done` before that case is too early."""
    return any(briefs.ENV_NAME.fullmatch(n["name"]) or n["name"] in (briefs.ATTENDED_ACT, briefs.CREDENTIAL_ACT) for n in needs)


def audience(request: Mapping, task: Mapping) -> tuple[str, str]:
    """Who must answer, and why. `unclear` goes to the operator too, and the receiver must show it.

    Only fields that JBI writes and fixed words decide. A free text of an agent never makes a question one for the person."""
    kind = request.get("kind")
    if kind == "needs-input":
        needs = request.get("needs") or []
        if not needs:
            return UNCLEAR, "the request does not list what it needs"
        says = briefs.supply_sentences(task)
        for need in needs:
            name = need["name"]
            if not (briefs.ENV_NAME.fullmatch(name)
                    or name in (briefs.CREDENTIAL_ACT, briefs.CONSENT_ACT, briefs.ATTENDED_ACT) and says):
                return UNCLEAR, f"the specification does not say what the person must supply ({name})"
        return PERSON, "the task needs input that only a person can supply"
    if kind == "defect" and request.get("reason") == CHOICE_REASON:
        topic, _question, choices = _asked(request)
        if topic in OPERATOR_TOPICS:
            return OPERATOR, f"a technical question ({topic})"
        if topic not in PERSON_TOPICS:
            return UNCLEAR, "the diagnosis asks a person, but it names no known topic"
        if not 2 <= len(choices) <= CHOICES_MAX:
            return UNCLEAR, f"a question about {topic} with no usable list of choices"
        return PERSON, f"a question about {topic}"
    if kind in OPERATOR_KINDS:
        return OPERATOR, f"a technical stop ({kind})"
    return UNCLEAR, "JBI does not know this kind of request"


def _waiting(tid: str | None, tasks: Mapping) -> list[str]:
    """Each open task that cannot start before this one ends."""
    found, edge = [], [tid] if tid else []
    while edge:
        edge = [t for t, doc in tasks.items() if t not in found and t != tid and doc.get("status") not in ("merged", "skipped")
                and set(doc.get("deps") or ()) & set(edge)]
        found += edge
    return found


def _choices(request: Mapping, waiting: list[str]) -> list[dict]:
    """What the person can choose. `answer` is the value for `request.answer`; null means that the operator acts first."""
    if request.get("kind") == "needs-input":
        out = [{"name": "ready", "text": "I did my part.", "answer": None,
                "effect": "The operator runs the live case outside JBI. The task stays stopped until that case passes."}
               if _live(request.get("needs") or []) else
               {"name": "done", "text": "I did what the task needs.", "answer": "done",
                "effect": "JBI continues the task from the kept work."}]
    else:
        out = [{"name": name, "text": text, "answer": f"The owner chose {name}: {text}"[:4000],
                "effect": "JBI starts the next attempt with this choice."} for name, text in _asked(request)[2]]
    taken = {c["name"].lower() for c in out}
    out += [c for c in (
        {"name": "skip", "text": "Do not build this task.", "answer": "skip", "effect": "JBI skips the task."
         + (f" The {len(waiting)} tasks that wait for it stay blocked." if waiting else "")},
        {"name": "wait", "text": "Not now.", "answer": None, "effect": "The task stays stopped. The other tasks continue."})
        if c["name"] not in taken]
    return [{**c, "recommended": i == 0} for i, c in enumerate(out)]


def document(rid: str, request: Mapping, state: Mapping, run_dir: Path, seq: int = 0) -> dict:
    """The JSON document for one request."""
    run, tasks = state.get("run") or {}, (state.get("plan") or {}).get("tasks") or {}
    tid = request.get("task")
    task = tasks.get(tid) or {}
    head = {"schema": 1, "event": "open" if request.get("status") == "open" else "closed",
            "run": {"id": run.get("id"), "name": run.get("name"), "dir": str(run_dir)}, "seq": seq, "request": rid,
            "revision": revision(request), "kind": request.get("kind"),
            "task": {"id": tid, "title": task.get("title"), "goal": task.get("goal")} if tid else None}
    if head["event"] == "closed":                       # no text of the answer: a person can paste a value in it
        return {**head, "status": request.get("status"), "answered_by": request.get("answered_by"),
                "closed_reason": request.get("closed_reason")}
    who, why = audience(request, task)
    waiting = _waiting(tid, tasks)
    return {**head, "audience": who, "audience_reason": why, "title": request.get("title"), "question": _asked(request)[1] or None,
            "needs": request.get("needs") or [], "sentences": briefs.supply_sentences(task), "receipt": task.get("receipt"),
            "waiting": waiting, "choices": _choices(request, waiting) if who == PERSON else []}


def _parse(text: str) -> list[str]:
    command = json.loads(text)["command"]
    if not (isinstance(command, list) and command and all(isinstance(a, str) for a in command) and os.path.isabs(command[0])):
        raise ValueError('"command" must be a list of strings that starts with an absolute path')
    return command


def command(warn: Callable[[str], None] | None = None) -> list[str] | None:
    """The command of the setting, or None. A change of the file needs no restart."""
    home = Path(os.environ.get("JBI_HOME", Path.home() / ".just-build-it"))
    return policy_files.DEFAULT.load(home / SETTING, _parse, None, key="request-command", warn=warn)


class Outlet:
    """Keeps the command up to date with the requests of one run. `outlet.json` in the run folder records what it took."""

    def __init__(self, store: Store, run_dir: Path):
        self.store, self.run_dir, self.path = store, Path(run_dir), Path(run_dir) / SENT
        self._wait, self._next = 0.0, 0.0
        try:
            self.sent = dict(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            self.sent = {}                              # the receiver drops a copy

    def start(self) -> None:
        threading.Thread(target=self._loop, name="jbi-outlet", daemon=True).start()

    def _loop(self) -> None:
        seq = 0
        while not self.store._closed:
            try:
                self.sync()
            except Exception as error:                  # a fault here must never stop the run
                print(f"[jbi.outlet] {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            time.sleep(1)
            seq = self.store.wait(seq, POLL_S)

    def sync(self) -> None:
        """Send each request that is new, changed or ended since the command last took it."""
        argv = command(lambda text: self.store.log("request", f"{text}. JBI sends no request to a command"))
        if not argv or time.monotonic() < self._next or self.store.read("/config/dry_run"):
            return
        due = []
        for rid, request in (self.store.read("/requests") or {}).items():
            mark = f"{revision(request)} {request.get('status')}"
            if self.sent.get(rid) != mark and (request.get("status") == "open" or rid in self.sent):
                due.append(rid)
        if not due:
            return
        seq, state = self.store.snapshot()
        for rid in due:
            request = state["requests"][rid]
            if rid not in self.sent:                    # a stop can come after the command took it: then its end is still due
                self._save(rid, "")
            if not self._give(argv, document(rid, request, state, self.run_dir, seq)):
                return
            self._save(rid, f"{revision(request)} {request.get('status')}")

    def _save(self, rid: str, mark: str) -> None:
        self.sent[rid] = mark
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.sent), encoding="utf-8")
        os.replace(temp, self.path)

    def _give(self, argv: list[str], doc: dict) -> bool:
        try:
            code = subprocess.run(argv, input=json.dumps(doc), text=True, capture_output=True, timeout=TIMEOUT_S).returncode
            fault = f"exit {code}" if code else None
        except (OSError, subprocess.SubprocessError) as error:
            fault = type(error).__name__
        if fault is None:
            if self._wait:
                self.store.log("request", "the request command works again")
            self._wait = self._next = 0.0
            return True
        if not self._wait:                              # one line for one outage; the output of the command stays out
            self.store.log("request", f"the request command failed ({fault}) for {doc['request']}. JBI tries again, and the request stays open")
        self._wait = min(RETRY_MAX_S, max(POLL_S, self._wait * 2))
        self._next = time.monotonic() + self._wait
        return False
