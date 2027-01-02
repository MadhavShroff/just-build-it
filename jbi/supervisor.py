"""The execution runtime: private tmux sessions, internal leases, direct CI, and stop modes.

`Supervisor` implements `jbi.contracts.Runtime`. Every agent runs through the shim in
its own private tmux window. The scheduler admits tasks when dependencies are merged.

A dispatch grants a lease before an agent execution. A verified CI merge ends the task.
A refusal preserves the lease and uncommitted work.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import fnmatch
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator

from . import (
    gc as gc_mod,
    agents,
    briefs,
    ci_adapter as ci_mod,
    exhaustion as exhaustion_mod,
    guards,
    fleet_priority,
    host_paths,
    metrics as metrics_mod,
    model_slots,
    models,
    peer_coordination,
    providers,
    registry_tests,
    site_census,
    rigor,
    service_hold,
    services as services_mod,
    taskkey,
    tracking as tracking_mod,
    waves,
    worktrees as wt,
    tool_fence,
)
from claude_mux_lite.sandbox import SandboxError
from . import lifecycle_metrics, open_files, outlet
from .contracts import Hooks
from .lanes import MergeJob
from .protocol import ProtocolError, sent_pause
from .shim import Groups, alive, process_start, run_command
from .store import Changes, Store, now
from .tracking import Tracking

ACCEPTANCE_TIMEOUT = 900.0
# A provider that refuses a model as unknown ("model not recognized",
# "invalid_model") never serves that model again. Its lane cools for the whole run
# and the same stage re-runs on the next lane without an attempt penalty. The
# reroute bound keeps a run whose every lane is retired from spinning: past it, the
# failure counts like any other and the task escalates to a request.
PERMANENT_MODEL_TOKENS = ("model not recognized", "invalid_model")
PERMANENT_REROUTE_LIMIT = 6


# The supervisor ends a failure detail with "(exit <code>)" or "(exit <code>, <reason>)".
_DETAIL_EXIT = re.compile(r"\(exit (?P<code>-?\d+|None)(?:, [\w-]+)?\)\s*$")


def _permanent_model_error(detail: str) -> bool:
    """True when the provider itself says that it does not know the model.

    Only the harness text counts (the text before the first agent-text marker), and only a harness
    failure line: the token must follow "ERROR:" on the same line. A stage that exited 0 never
    retires a lane, because its text is the agent's own reply (verify3 MEDIUM-2, 2026-11-29)."""
    text = str(detail)
    exit_match = _DETAIL_EXIT.search(text)
    if exit_match and exit_match.group("code") in ("0", "None"):
        return False
    for line in _harness_text(text).lower().splitlines():
        at = line.find("error:")
        if at >= 0 and any(token in line[at:] for token in PERMANENT_MODEL_TOKENS):
            return True
    return False


# The agy CLI refuses an unknown model with this text. It also does so for a model that it serves again some minutes
# later (2026-12-09), so the lane only waits. The line has to be the error of the CLI itself: "agy returned non-JSON
# output: ..." quotes what the model wrote.
_AGY_REFUSED_RE = re.compile(
    r"^error: protocolerror: agy (?:exited \d+|error): (?:error: )?invalid model selection \(.*\): "
    r"model \S+ is not recognized as a known model\b")


def _provider_refused_model(detail: str) -> bool:
    """True when a session failed because agy does not know its model. Needs the "(exit N)" end of the supervisor."""
    text = str(detail)
    end = _DETAIL_EXIT.search(text)
    return bool(end) and end.group("code") not in ("0", "None") and any(
        _AGY_REFUSED_RE.match(line) for line in _harness_text(text).lower().splitlines())


TRANSIENT_PROVIDER_TOKENS = (
    "http 429",
    "rate_limit_error",
    "http 502",
    "http 503",
    "http 504",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "http 529",
    "overloaded_error",
    "resource_exhausted",
)

BASE_WATCH_S = 30.0             # seconds between two looks at the tip of the base branch

TRANSIENT_MERGE_INFRA_TOKENS: tuple[str, ...] = (
    "failed to connect to github.com",
    "could not resolve host",
    "no route to host",
    "connection reset",
    "unable to move logfile",
    "grant-undecided",
    "no-such-job",
    "ci void",
    "verdict void",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "temporary failure in name resolution",
)

MERGE_TRANSIENT_BACKOFFS: tuple[float, ...] = (5.0, 15.0, 30.0)
GATE_RETRY_BACKOFFS: tuple[float, ...] = (20.0, 40.0, 60.0, 120.0)
GATE_RELEASE_AFTER_S: float = 120.0
GATE_LOG_INTERVAL_S: float = 300.0
GATE_CLAIM_ENDED: float = 1.0       # `gate_keeps_files` of a task whose claim ended while its wait for GATE goes on
# The host makes these files from the other code. A branch with only these files carries no work of its task.
HOST_WRITTEN_PATHS = frozenset({
    "scripts/lib/ci-tier2-paths",
    "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json",
    "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts",
})
_CENSUS_PIN_PATHS = frozenset({
    "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts",
    "tangram-backend/nest-backend/src/platform-direct/native/__tests__/header-census.ts",
    "tangram-backend/nest-backend/src/platform-direct/native/__tests__/header-census-registration.body.ts",
    "tangram-backend/nest-backend/src/platform-direct/native/__tests__/header-census.spec.ts",
})
HOST_REFRESHED_PIN_PATHS = HOST_WRITTEN_PATHS | _CENSUS_PIN_PATHS | frozenset({site_census.CENSUS})
P02_CENSUS = "src/projects/storage/__tests__/p02-source-census.spec.ts"
# The answers to a defect request. "split" and "change spec" pause the task until the plan has changed.
DEFECT_CHOICES = {
    "split": "split: the task pauses. Add the smaller tasks with task.add, then skip this task.",
    "change spec": "change spec: the task pauses. It starts again when task.amend changes it.",
    "guidance": "guidance: write the guidance as the answer. The next attempt gets it as its first finding.",
}
ATTENDED_ACT = briefs.ATTENDED_ACT
UNKNOWN_ACT = "check of the credentials of this task"
LIVE_RUN = ("JBI gives no credential value to a command of a task, also when the JBI environment has the variable. The acceptance "
            "command has no network, so JBI cannot test a live provider. The founder provides: {needs}. Main runs the live case "
            "outside JBI. After a pass, main uses task.amend to give the task an acceptance command that needs no value and no "
            "network, with the result of the live run as the reason, and answers this request. JBI then tests, reviews and merges "
            "the kept commit.")
INPUT_RELEASE = ("Only an answer continues the task: `jbi answer <request> done --confirmed-by <who> --founder-words \"<words>\"` or "
                 "`--card <board card id>`. A variable in the JBI environment does not. JBI cannot "
                 "tell the founder from an agent, so it asks for one of the two. It does not store the words. Never write a value "
                 "in an answer.")
REVIEW_NOT_DONE = "review not done: "    # a PASS that is no evidence of a review
REVIEW_RERUNS = 2
SENT_BACK_MAX = 3       # times that the merge step sends one commit back to acceptance before it asks


# The host starts the detail of an acceptance run with its exit code.
_ACCEPTANCE_DETAIL = re.compile(r"exit (?:-?\d+|timeout)\n")
# A harness failure line, with the name of a parallel gate before it or not.
_PROVIDER_FAILURE_LINE = re.compile(r"\s*(?:[\w-]+: )?(?:error: |http [45]\d\d\b)")


def _transient_provider_error(detail: str) -> bool:
    """True when a dispatch failed on provider rate-limiting or overload rather than task code.

    Test output and review findings can hold the same words ("expected 200, got HTTP 429"). They gave a free
    run of the stage each time (board row 17126), so only a failure line of the harness counts."""
    text = str(detail)
    if _ACCEPTANCE_DETAIL.match(text):
        return False
    lines = _harness_text(text).lower().splitlines()
    exit_match = _DETAIL_EXIT.search(text)
    if not (exit_match and exit_match.group("code") not in ("0", "None")):
        lines = [line for line in lines if _PROVIDER_FAILURE_LINE.match(line)]
    return any(token in line for line in lines for token in TRANSIENT_PROVIDER_TOKENS)


def _is_session_outage(detail: str) -> bool:
    """True when an agent session gave no verdict: provider error, no receipt, stop, or a review not done."""
    stripped = (detail or "").strip()
    return (
        stripped.startswith(("no valid receipt (", "stopped by ", REVIEW_NOT_DONE))
        or stripped == "paused by operator"
        or re.search(r"\(exit [^()\n]+\)\s*$", stripped) is not None
        or exhaustion_mod.detect_exhaustion(detail) is not None
        or _transient_provider_error(detail)
        or _permanent_model_error(detail)
    )


# The host's own texts for a push, a CI service or a CI record that did not work. None of them is about the code.
_MERGE_FAULTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("push refused", re.compile(r"failed to push some refs|unable to access|remote rejected|could not read from remote", re.I)),
    ("CI did not take the pull request", re.compile(r"ci ready refused: (?:not-open|head-mismatch)|Text file busy"
                                                    r"|ci job returned no JSON|No bound CI handover", re.I)),
    ("CI gave no verdict", re.compile(r"^CI void|verdict VOID|has no green verdict|has no merge record"
                                      r"|does not name PR", re.I | re.M)),
)
# The form that JBI gives to a session with no verdict. Free prose of an agent never has this form.
_SESSION_FAULT_RE = re.compile(r"\A\s*(?:ERROR: |HTTP [45]\d\d\b|no valid receipt \(|" + re.escape(REVIEW_NOT_DONE)
                               + r"|Prior implement attempt ended without a receipt)|\(exit [^()\n]+\)\s*\Z")
# A session that ran and achieved nothing is a failed attempt, also when its shim reports an exit code.
_AGENT_AT_FAULT_RE = re.compile(r"unproductive read-only spin|max_turns \d+ reached")


WINDOW_CLOSED = "the agent window was closed from outside"      # the shim got SIGHUP: its tmux server ended
SERVICE_MEMORY_KILL = "a service ended at its memory limit during acceptance"
SAVE_PROBES = 4                 # tries of a save with no session, after a save failed, before the task asks a person
HOST_CHECK_FAULT = "a check of the host did not run: "           # only the host starts a detail with this text
HOST_MEMORY_KILL = "the memory guard of the host stopped a test process during this run"
REGISTRY_ALSO_RED = "These registry tests are red too. Close them in the same attempt:"
HOST_GUARD_LOG = host_paths.host_guard_log()
_GUARD_KILL_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) .*\bshedding .*? pid=\d+ .*?\bcwd=(.*?) :: ")


def _host_memory_kills(worktree: Path, since: float) -> int:
    """How many processes of `worktree` the memory guard stopped after `since`.

    Only the host writes this log. The words of a test runner prove nothing, because the task can print them."""
    try:
        with open(HOST_GUARD_LOG, "rb") as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 400_000))
            lines = log.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return 0
    root, count = os.path.realpath(worktree), 0
    for hit in filter(None, map(_GUARD_KILL_RE.match, lines)):
        at = time.mktime(time.strptime(hit.group(1), "%Y-%m-%d %H:%M:%S"))
        count += at >= int(since) and (hit.group(2) + "/").startswith(root + "/")
    return count


def _no_receipt_note(code: object, reason: str | None, excerpt: str) -> str:
    """The first finding after an implement session with no receipt.

    It names a stop that is the fault of the agent. Without the name, `_infra_fault` read the stop as a provider
    error and gave a free retry (2026-12-26: R02-B2a, W04-FX3 and D09-B5b each spent 80 turns with no edit)."""
    first = (excerpt.splitlines() or [""])[0]
    stop = _AGENT_AT_FAULT_RE.search(first) if first.startswith("ERROR: ") else None
    why = "".join(f", {part}" for part in (reason, stop.group(0) if stop else None) if part)
    return f"{NO_RECEIPT} (exit {code}{why}); continue fixing the remaining findings below:"


def _infra_fault(role: str, detail: str, gates: dict[str, tuple[bool, str]] | None = None) -> str | None:
    """The infrastructure class of a failed stage, or None when the work itself failed (audit R5).

    `gates` holds the result of each parallel review. One real finding makes the round a defect."""
    text = str(detail or "")
    if role in ("merge", "acceptance") and text.startswith(HOST_CHECK_FAULT):
        return "host check did not run"
    if role == "implement" and text.lstrip().startswith(REVIEW_NOT_DONE):
        return None                         # the implementer wrote it: only the host gives this state, to a review
    if role == "merge":
        void = re.search(r"^CI void|^verdict VOID", text, re.M)     # CI itself says that its result does not count
        if not void and re.search(r"^\s*FAIL\s+\S|^verdict RED", text, re.M):
            return None
        named = next((name for name, pattern in _MERGE_FAULTS if pattern.search(text)), None)
        return named or ("host or network error" if _is_transient_merge_infra_error(text) else None)
    if services_mod.environment_reason(text) == "services did not start":
        return "service did not start"
    if role == "acceptance":
        # Only the host writes line 2. The same words in test output do not count.
        second = (text.splitlines() + ["", ""])[1]
        if second.startswith(HOST_MEMORY_KILL):
            return "host memory limit"
        return "service memory limit" if second.startswith(SERVICE_MEMORY_KILL) else None
    failed = [d for ok, d in (gates or {}).values() if not ok] or [text]
    if any(_AGENT_AT_FAULT_RE.search(d) for d in failed):
        return None
    if not all(_SESSION_FAULT_RE.search(d) for d in failed):
        return None
    if all(d.startswith(WINDOW_CLOSED) for d in failed):
        return WINDOW_CLOSED
    return "provider error or no receipt" if role == "implement" else "review outage"


def _host_fault_of(notes: list[str]) -> str:
    """The first note when it says that a check of the host did not run, else an empty text."""
    first = str(notes[0]) if notes else ""
    return first if first.startswith(HOST_CHECK_FAULT) else ""


def _review_fault(detail: str) -> str:
    """The fault of a method review or a diagnosis that gave no answer."""
    return WINDOW_CLOSED if detail.startswith(WINDOW_CLOSED) else "review outage"


def _diagnosis_details(lines: list[str], guidance: list[str]) -> list[str]:
    """The lines of a diagnosis that are no order to JBI: the exact edits, what to leave alone, what passed.

    2026-12-28: 67 of 69 diagnoses lost these lines. D06-B4h did not get "the last browser run passed, so make
    no product change", and the next session rewrote authorization code."""
    control = re.compile(r"(?:ACTION:|OWNS\s*\[|SERVICE\s*\[|FEATURES\s*\[|BRIEF\s|(?:PASS|FAIL)\b)")
    return [f"Diagnosis: {line}" for line in lines
            if line not in guidance and not line.startswith("#") and not control.match(line)][:40]


def _review_rounds_that_failed(history: list[dict]) -> list[list[str]]:
    """The findings of each failed LLM review round. A host rule that stopped a round is not a review."""
    return [list(h.get("findings") or []) for h in history
            if h.get("stage") == rigor.REVIEW_CASCADE_STAGE and "(host)" not in "".join((h.get("findings") or [])[:1])]


# The brief of the method reviewer also holds the diff and the specification, and a session with a context of 200,000
# tokens compacts at half of it. At 3 characters for each token this is about 67,000 tokens.
MAX_ROUND_EVIDENCE = 200_000


def _round_evidence(rounds: list[list[str]], receipts: str, limit: int = MAX_ROUND_EVIDENCE) -> list[str]:
    """Each line of each failed round, at most `limit` characters.

    The limit cuts the other lines first, then the details of a blocking, high or medium finding, then such a
    finding itself. Each round keeps its first lines, because the reader compares the rounds."""
    ranked = []
    for n, found in enumerate(rounds, 1):
        rank = 2
        for at, line in enumerate(line for line in found if line.strip()):
            head = _NEGATED_SEVERITY_RE.sub(" ", _STAGE_PREFIX_RE.sub("", line.strip(), count=1))[:60]
            serious = _is_serious(head, line)
            if serious:
                rank = 1
            elif _strip_gate_prefix(line)[0] or _MINOR_START_RE.match(head):
                rank = 2            # another finding starts here
            ranked.append((0 if serious else rank, at, n, f"Round {n}: {line}"))
    kept, used = set(), 0
    for item in sorted(ranked):
        size = len(item[3]) + 3         # the brief adds "- " and a line end
        if used + size <= limit:        # a line that is too long does not stop the shorter ones after it
            used += size
            kept.add(item)
    lost = [item for item in ranked if item not in kept]
    note = [f"({len(lost)} lines of these rounds are left out by the size limit, {sum(i[0] == 0 for i in lost)} of them "
            f"blocking, high or medium findings. The complete reports are in {receipts})"] if lost else []
    return [*note, *(item[3] for item in ranked if item in kept)]


_MODEL_UNSET: object = object()
_PARALLEL_GATE_NAMES: tuple[str, ...] = tuple(s.name for s in rigor.PARALLEL_GATE_STAGES)
_HOST_CHECK_DETAIL_RE = re.compile(
    r"^(?:(?:review-cascade|security|test-audit|methodology-audit|dry-run):\s+)?"
    r"(?:(?:methodology-audit|dry-run) \(host\):|empty diff against )"
)
_INTERRUPTED_DETAIL_RE = re.compile(r"^(?:stopped by |interrupted by |paused by operator$)")
_GATE_MISSING_REPORT_RE = re.compile(r"^[\w-]+ did not report$")


def _strip_gate_prefix(line: str) -> tuple[str | None, str]:
    """Split a leading `<parallel-gate>: ` prefix from `line`, or return `(None, line)`."""
    for gate in _PARALLEL_GATE_NAMES:
        prefix = f"{gate}:"
        if line.startswith(prefix):
            rest = line[len(prefix):]
            if not rest or rest[0].isspace():
                return gate, rest.lstrip()
    return None, line


def _is_review_findings_verdict(
    stage: rigor.Stage,
    findings: list[str],
    *,
    ci_refused: bool = False,
    model: object = _MODEL_UNSET,
) -> bool:
    """True when `findings` come from a real review or security verdict.

    Rejects host checks, CI refusals, missing-model failures (such as gate-thread
    exceptions), session outages, turn-cap stops, and read-only spins. Real review
    findings that happen to mention `(host)` in prose still return True.
    """
    if (
        ci_refused
        or model is None
        or model == ""
        or stage.role not in ("review", "security")
        or stage.name == rigor.DRY_RUN_STAGE
    ):
        return False
    lines = [str(ln).strip() for item in findings for ln in str(item).splitlines() if str(ln).strip()]
    if not lines:
        return False
    first = lines[0]
    _gate, unprefixed_first = _strip_gate_prefix(first)
    if not unprefixed_first:
        return False
    if _HOST_CHECK_DETAIL_RE.match(first) or _HOST_CHECK_DETAIL_RE.match(unprefixed_first):
        return False
    if unprefixed_first.startswith("CI red"):
        return False
    if _INTERRUPTED_DETAIL_RE.match(unprefixed_first) or _GATE_MISSING_REPORT_RE.fullmatch(unprefixed_first):
        return False
    unprefixed_joined = "\n".join([unprefixed_first, *lines[1:]])
    if (
        _is_session_outage(unprefixed_joined)
        or _SESSION_FAULT_RE.search(unprefixed_joined)
        or _AGENT_AT_FAULT_RE.search(unprefixed_joined)
    ):
        return False
    return True


def _has_open_review_findings(raw: object) -> bool:
    """True when `raw` is a non-empty per-gate open review findings mapping."""
    return isinstance(raw, Mapping) and bool(raw)


def _read_open_review_findings(raw: object) -> dict[str, list[str]]:
    """Return a normalized `{gate: [lines]}` mapping in fixed gate order."""
    return {gate: lines for gate, lines in briefs.ordered_open_review_gates(raw)}


def _gate_verdict_lines(detail: str, max_lines: int = 100) -> list[str]:
    """Return stripped non-empty lines of one gate's verdict, capped per gate at `max_lines`.

    When a verdict exceeds `max_lines`, keep head and tail lines up to `max_lines - 1`
    with an explicit middle notice stating the omitted line count.
    """
    if max_lines <= 0:
        return []
    non_empty = [ln.strip() for ln in str(detail or "").splitlines() if ln.strip()]
    if len(non_empty) <= max_lines:
        return non_empty
    if max_lines == 1:
        return [non_empty[0]]
    keep_total = max_lines - 1
    tail = 15 if max_lines >= 35 else (keep_total // 3)
    head = keep_total - tail
    cut = len(non_empty) - keep_total
    notice = f"... ({cut} more verdict lines left out)"
    if tail <= 0:
        return [*non_empty[:head], notice]
    return [*non_empty[:head], notice, *non_empty[-tail:]]


def _apply_gate_outcomes(
    prior_open: Mapping[str, Iterable[str]] | None,
    gate_outcomes: Mapping[str, tuple[str, str]],
) -> dict[str, list[str]]:
    """Apply per-gate review outcomes to the `{gate: [lines]}` mapping.

    A gate with `"passed"` deletes its entry. A gate with `"verdict"` replaces its
    entry with the verdict's stripped lines. A gate with `"non_verdict"` (outage,
    turn cap, spin, pause, stop, crash, host check, or CI refusal) keeps its prior
    entry untouched. Any gate absent from `gate_outcomes` keeps its prior entry.
    """
    updated = _read_open_review_findings(prior_open)
    for raw_gate, (status, detail) in gate_outcomes.items():
        gate = str(raw_gate).strip()
        if not gate:
            continue
        if status == "passed":
            updated.pop(gate, None)
        elif status == "verdict":
            lines = _gate_verdict_lines(detail)
            if lines:
                updated[gate] = lines
        elif status == "non_verdict":
            continue
        else:
            raise ValueError(f"unknown gate outcome status: {status!r}")
    return _read_open_review_findings(updated)


_DIAGNOSIS_OPEN_BUDGET = 40


def _diagnosis_findings(
    findings: list[str],
    open_review_findings: Mapping[str, Iterable[str]] | None,
) -> list[str]:
    """Combine stop findings and per-gate open review findings inside the diagnosis brief budget.

    Reserve up to 40 lines for open review findings in fixed gate order with per-gate
    budgets, keeping repeated detail lines intact across gates and stage errors, within
    the 99 non-blank lines after `Stop reason:` (matching `briefs.render`'s 100-item
    limit). Returns `findings` unchanged when no open review finding exists.
    """
    ordered_open = briefs.ordered_open_review_gates(open_review_findings)
    if not ordered_open:
        return findings
    needs = [len(lines) for _gate, lines in ordered_open]
    allocs = briefs.allocate_gate_budgets(needs, _DIAGNOSIS_OPEN_BUDGET)
    review_lines: list[str] = []
    for (gate, lines), alloc in zip(ordered_open, allocs):
        if alloc <= 0:
            continue
        if alloc >= len(lines):
            review_lines.append(f"{gate}: {lines[0]}")
            review_lines.extend(lines[1:])
        elif alloc == 1:
            review_lines.append(f"{gate}: {lines[0]}")
        else:
            kept = alloc - 1
            review_lines.append(f"{gate}: {lines[0]}")
            review_lines.extend(lines[1:kept])
            cut = len(lines) - kept
            review_lines.append(f"{gate}: ... ({cut} more finding lines left out)")
    flat_findings = [ln.strip() for item in findings for ln in str(item).splitlines() if ln.strip()]
    keep = max(0, 99 - (len(review_lines) + 1))
    return [*flat_findings[:keep], "Open review findings:", *review_lines]


def _clip_middle(text: str) -> str:
    """Keep the first line and the last 3500 characters of a long request body."""
    if len(text) <= 4000:
        return text
    return f"{text.splitlines()[0][:400]}\n... (middle truncated) ...\n{text[-3500:]}"


LANE_KEYS_READ_S = 60.0         # between two questions to CI about the keys that stay for a lane
WITHDRAWN_READ_S = 120.0        # between two questions to GitHub about the withdrawn pull requests
# A result that CI itself gave. It counts also when it arrives during a stop.
_CI_RESULT_RE = re.compile(r"^\s*FAIL\s+\S|^CI (?:red|void)\b|\bverdict\s+(?:RED|VOID)\b|\bmerge-blocked\b", re.M)


def _is_transient_merge_infra_error(detail: str) -> bool:
    """True when a merge failed on a transient host/network/git-lock/CI-infra error."""
    text = str(detail or "")
    if re.search(r"^\s*FAIL\s+\S", text, re.M):
        return False
    if ci_mod.ended_by_signal(text):            # no CI result (S01-B6a)
        return True
    lower = text.lower()
    return any(token in lower for token in TRANSIENT_MERGE_INFRA_TOKENS)


_FAILED_GATES_LINE_RE = re.compile(r"^\s*failed_gates?\s*:\s*(.+)$", re.M | re.I)


def _is_suspected_unrelated_w01_flake(detail: str, owns: list[str] | tuple[str, ...]) -> bool:
    """True when CI failed only on `w01-browser` and the task owns zero `e2e/w01/` paths."""
    norm_owns = [str(p).replace("\\", "/") for p in (owns or ())]
    if any(p.startswith("e2e/w01/") or "/e2e/w01/" in p or p == "e2e/w01" for p in norm_owns):
        return False
    text = str(detail or "")
    matches = _FAILED_GATES_LINE_RE.findall(text)
    if not matches:
        return False
    gates: list[str] = []
    for raw in matches:
        for part in raw.split(","):
            token = part.strip().lower()
            if token:
                gates.append(token)
    return bool(gates) and all(g == "w01-browser" for g in gates)


QUOTA_FAILURE_LINE = exhaustion_mod.QUOTA_FAILURE_LINE
QUOTA_RESET = exhaustion_mod.QUOTA_RESET
QUOTA_RESET_PART = exhaustion_mod.QUOTA_RESET_PART
QUOTA_RESET_UNITS = exhaustion_mod.QUOTA_RESET_UNITS
QUOTA_RESET_AT = exhaustion_mod.QUOTA_RESET_AT
QUOTA_RESET_AT_UTC_OFFSET_H = exhaustion_mod.QUOTA_RESET_AT_UTC_OFFSET_H
QUOTA_RESET_MARGIN_S = exhaustion_mod.QUOTA_RESET_MARGIN_S
QUOTA_RESET_CEILING_S = exhaustion_mod.QUOTA_RESET_CEILING_S
QUOTA_FALLBACK_COOLDOWN_S = exhaustion_mod.QUOTA_FALLBACK_COOLDOWN_S
AGENT_TEXT_MARKER = exhaustion_mod.AGENT_TEXT_MARKER


def _harness_text(detail: str) -> str:
    """The harness's own failure text: `detail` up to the first agent-text marker."""
    return exhaustion_mod.harness_text(detail)


def _quota_reset_seconds(detail: str, now: datetime | None = None) -> float | None:
    """Seconds until a provider quota resets, when the harness's HTTP 429 line states it. Else None.

    `now` is an aware UTC datetime for clock-time forms (default: the real clock)."""
    return exhaustion_mod.quota_reset_seconds(detail, now=now or datetime.now(timezone.utc))


SUMMARY_FAILURE_MARKERS: tuple[str, ...] = (
    "FAIL ",
    "● ",
    "Error",
    "Expected",
    "Received",
    "TS2",
    "TS1",
    "TS7",
    "unreviewed",
    "drifted",
    "refused",
    " conflict",
    "at Object.",
    "at src/",
    "at test/",
    "e01-census:",
    "Blocked by lease",
    "does not own",
    "modified unowned path",
)
_SUMMARY_TS_RE = re.compile(r"\bTS\d+:")


# The header of a jest diff. The values that differ stand under it, out of reach of the context lines.
_JEST_DIFF_HEAD_RE = re.compile(r"^\s*- Expected\s+- \d+\s*$")
_JEST_DIFF_VALUE_RE = re.compile(r"^\s*[-+]\s")
JEST_DIFF_MAX_LINES = 60


def _jest_diff_lines(lines: list[str]) -> set[int]:
    """The indices of the changed values in each jest diff, up to its stack trace."""
    found: set[int] = set()
    for i, line in enumerate(lines):
        if not _JEST_DIFF_HEAD_RE.match(line):
            continue
        for j in range(i, min(len(lines), i + JEST_DIFF_MAX_LINES)):
            if re.match(r"\s*(?:at |\d+ \||> \d+ \||● )", lines[j]):
                break
            if _JEST_DIFF_VALUE_RE.match(lines[j]):
                found.add(j)
    return found


def _is_summary_failure_line(line: str) -> bool:
    return any(marker in line for marker in SUMMARY_FAILURE_MARKERS) or bool(_SUMMARY_TS_RE.search(line))


_LITE_HEARTBEAT_RE = re.compile(r"^\[jbi\.lite\]\s+task=\S+\s+model=\S+\s+active\.\.\.$")


def _clean_stderr_excerpt(raw: str, max_chars: int = 2000) -> str:
    """Drop repetitive `[jbi.lite] ... active...` heartbeat lines before slicing the tail."""
    lines = [ln for ln in str(raw or "").splitlines() if not _LITE_HEARTBEAT_RE.match(ln.strip())]
    cleaned = "\n".join(lines).strip()
    return cleaned[-max_chars:] if len(cleaned) > max_chars else cleaned


ACCEPTANCE_TAIL = 12000
_FAILED_CASE_RE = re.compile(r"^\s*(?:FAIL\s+\S|● (?!Console\b)\S|\d+\) \[\w[^\]]*\] › |×\s+\S)")


def _acceptance_output(out: str, limit: int = ACCEPTANCE_TAIL) -> str:
    """The end of the output, after the failed cases that the end does not show.

    Application log lines after a failure can fill the whole end (2026-12-28: W04-FX4). The report then said
    "1 failed" with no name, and the diagnosis had to guess the cause."""
    text = str(out or "")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    if len(text) <= limit:
        return text
    lost, tail = text[:-limit], text[-limit:]
    lines, picked, last, size = lost.splitlines(), [], -1, 0
    for n, line in enumerate(lines):
        if n <= last or not _FAILED_CASE_RE.match(line):
            continue
        last = n
        for m in range(n, min(n + 25, len(lines))):
            if m > n and (_FAILED_CASE_RE.match(lines[m]) or "console." in lines[m]):
                break
            row = lines[m][:300]
            if size + len(row) > 5000:
                break
            picked.append(row)
            size += len(row) + 1
            last = m
    if not picked:
        return tail
    head = "Failed cases from earlier in the output:"
    return "\n".join([head, *picked, "The end of the output:", tail])


def _summarize_findings(detail: str, max_lines: int = 100) -> list[str]:
    """Extract up to `max_lines` of head, failure-marker context, and tail lines in order."""
    if max_lines <= 0:
        return []
    raw_lines = str(detail or "").splitlines()
    n = len(raw_lines)
    if n <= max_lines:
        return raw_lines
    edge = 15 if max_lines >= 35 else max(1, max_lines // 3)
    head_indices = set(range(0, min(edge, n)))
    tail_indices = set(range(max(0, n - edge), n))
    kept = head_indices | tail_indices
    budget = max(0, max_lines - len(kept))
    if budget > 0:
        diffs = _jest_diff_lines(raw_lines)
        matches = [i for i, line in enumerate(raw_lines) if i in diffs or _is_summary_failure_line(line)]
        with_context = sorted({
            j for i in matches for j in range(max(0, i - 2), min(n, i + 3))
            if j not in kept
        })
        if len(with_context) <= budget:
            kept.update(with_context)
        else:
            chosen_mid: list[int] = []
            chosen_set: set[int] = set()
            for i in matches:
                if i not in kept and i not in chosen_set:
                    chosen_mid.append(i)
                    chosen_set.add(i)
                    if len(chosen_mid) >= budget:
                        break
            for delta in (-1, 1, -2, 2):
                if len(chosen_mid) >= budget:
                    break
                for i in matches:
                    j = i + delta
                    if 0 <= j < n and j not in kept and j not in chosen_set:
                        chosen_mid.append(j)
                        chosen_set.add(j)
                        if len(chosen_mid) >= budget:
                            break
            kept.update(chosen_mid)
    return [raw_lines[i] for i in sorted(kept)][:max_lines]


def _consecutive_stage_stalls(level: str, history: list[dict]) -> int:
    """Derive consecutive non-advancing failure count from `attempt_history`.

    Resets to 1 only when a failure reaches a strictly new high-water stage
    index never seen earlier in `history`, so oscillating between stages
    (for example `security -> dry-run -> security`) never resets the stall cap.
    """
    if not history:
        return 0
    stall = 0
    max_idx: int = -1
    for entry in history:
        sname = str((entry or {}).get("stage") or "")
        idx = rigor.stage_index(level, sname)
        if max_idx >= 0 and idx > max_idx:
            stall = 1
        else:
            stall += 1
        if idx > max_idx:
            max_idx = idx
    return stall


def _compute_stage_stall(level: str, prev_history: list[dict], prev_stall: object,
                         current_stage: str) -> int:
    """Compute updated consecutive stall count, resetting to 1 only on a strictly new high-water stage."""
    if isinstance(prev_stall, int) and not isinstance(prev_stall, bool) and prev_stall >= 0:
        base_stall = prev_stall
    else:
        base_stall = _consecutive_stage_stalls(level, prev_history)
    if base_stall == 0 or not prev_history:
        return 1
    max_prev_idx = max(
        (rigor.stage_index(level, str((entry or {}).get("stage") or "")) for entry in prev_history),
        default=-1,
    )
    cur_idx = rigor.stage_index(level, current_stage)
    if max_prev_idx >= 0 and cur_idx > max_prev_idx:
        return 1
    return base_stall + 1


_BLOCKING_SEVERITY_RE = re.compile(
    r"(?:\[\s*(?:CRITICAL|HIGH|BLOCKER|P0|P1)\s*\]"
    r"|\b(?:CRITICAL|HIGH|BLOCKER)\s*:"
    r"|\bseverity\s*[:=]\s*(?:critical|high|blocker)\b"
    r"|did not report|timed out|timeout|exception|traceback|guard refused)",
    re.IGNORECASE,
)


_NEGATED_SEVERITY_RE = re.compile(
    r"\b(?:non|not|no|zero|0|without(?: any)?)[ -]+(?:(?:critical|high|blockers?|blocking)(?:\s*(?:/|,|or|and)\s*)?)+",
    re.IGNORECASE,
)
_BLOCKING_WORD_RE = re.compile(
    r"\b(?:CRITICAL|HIGH|BLOCKERS?|BLOCKING)\b|(?i:\bblocking\b|\(high\)|\bblockers?\b)"
)


_SEVERITY_TAG_RE = re.compile(r"\b(?:CRITICAL|HIGH|MEDIUM|BLOCKERS?|BLOCKING)\b|(?i:\bblocking\b)")
# A finding starts with its severity, in any case: "- **High** [a.ts]", "2. minor: ...", "FINDING 2 [high]", "F1 (medium, ...".
_FINDING_START = r"(?i)\W*(?:\d+[.)]\W*)?(?:(?:finding|f)[ -]*\d*\W+)?"
_SERIOUS_START_RE = re.compile(_FINDING_START + r"(?:critical|high|medium|major|blockers?|blocking)\b")
_MINOR_START_RE = re.compile(_FINDING_START + r"(?:low|minor|nit|info|note|p[3-9])\b")
_SEVERITY_FIELD_RE = re.compile(r"(?i)\bseverity\W{1,6}(?:critical|high|medium|major|blocker|blocking)\b")


def _is_serious(head: str, line: str) -> bool:
    """True when a review line is a blocking, high or medium finding. `head` is its start with no negated severity."""
    return bool(_SEVERITY_TAG_RE.search(head) or _SERIOUS_START_RE.match(head) or _SEVERITY_FIELD_RE.search(line)
                or any(pattern.search(head) for name, pattern in lifecycle_metrics._SEVERITY_PATTERNS
                       if name in ("critical", "high", "medium")))


_SETTLED_RE = re.compile(r"\bRESOLVED\b|(?i:\b(?:is|are|now)\s+(?:resolved|fixed)\b|:\s*\**\s*resolved\b)")
_UNSETTLED_RE = re.compile(r"(?i)\b(?:not|un|partly|partially|never)[ -]*(?:resolved|fixed)\b")


def _signature_line(findings: list[str]) -> str:
    """The line that names the failure: the first open finding with a severity near its start.

    A review starts with a sentence about its method. That sentence is almost the same each time, so two
    different findings looked like one repeated finding (2026-12-25: D09-B3b)."""
    lines = [str(f).strip() for f in findings if str(f).strip()]
    for line in lines:
        head = _NEGATED_SEVERITY_RE.sub(" ", _STAGE_PREFIX_RE.sub("", line, count=1))
        if len(head) >= 30 and _SEVERITY_TAG_RE.search(head[:60]) and (
                not _SETTLED_RE.search(line) or _UNSETTLED_RE.search(line)):
            return line
    return lines[0] if lines else ""


# "OK, prior HIGH [a.ts]", "NOTE (LOW) ..." and "no change is needed" name no open work. "No change is needed if ..." does.
_NO_WORK_RE = re.compile(
    r"^\W*(?:\d+[.)]\s*\W*)?(?:ok|note)(?![\w./-])"
    r"|\bno (?:code |further |other )?(?:change|action)s? (?:is |are )?(?:needed|required|necessary)\b(?! (?:if|when|once|unless|until)\b)",
    re.IGNORECASE,
)
_FINDING_TAG_RE = re.compile(r"\b(?:CRITICAL|HIGH|MEDIUM|LOW|MAJOR|MINOR|BLOCKERS?|BLOCKING)\b|(?i:\bblocking\b)")


def _owned_repairs_remain(detail: str, blocked: Iterable[str], owns: Iterable[str], worktree: Path) -> bool:
    """True when an open review finding names an existing file of the task and no file of `blocked`.

    Such a finding can be repaired now, so the task does not wait or ask for the `blocked` files first."""
    owns_list, blocked_set = list(owns), set(blocked)
    lines = []
    for line in str(detail or "").splitlines():
        head = _NEGATED_SEVERITY_RE.sub(" ", _STAGE_PREFIX_RE.sub("", line.strip(), count=1))
        if (_FINDING_TAG_RE.search(head[:60]) and "OUT_OF_SCOPE" not in line and not _NO_WORK_RE.search(head)
                and (not _SETTLED_RE.search(line) or _UNSETTLED_RE.search(line))):
            lines.append([wt._strip_dot_slash(name.strip("()[]")) for name in _FILE_NAME_RE.findall(line)])
    if not any(lines):
        return False
    try:
        tracked = [f for f in wt.git(worktree, "ls-files", "-z").split("\0") if f]
    except (wt.GitError, OSError):
        return False
    for names in lines:
        # A reviewer also writes a path from its package, or only the file name.
        files = {f for f in tracked if any(name and (f == name or f.endswith("/" + name)) for name in names)}
        if not files & blocked_set and any(wt.path_owned(f, owns_list) for f in files):
            return True
    return False


def _has_blocking_severity(detail: str) -> bool:
    """True when gate failure text reports CRITICAL/HIGH/BLOCKER findings or an execution error."""
    text = str(detail or "").strip()
    if not text:
        return True
    if _BLOCKING_SEVERITY_RE.search(text):
        return True
    # Reviewers also write "HIGH, correctness", "HIGH | spec", "**Blocking**" and "FINDING [blocking]".
    # Until 2026-12-24 those passed as advisory notes. Only a negated mention is not a finding.
    claims = _NEGATED_SEVERITY_RE.sub(" ", text)
    if _BLOCKING_WORD_RE.search(claims):
        return True
    # Only downgrade to advisory when the gate explicitly tagged MEDIUM/LOW/NIT/INFO
    # findings without any CRITICAL/HIGH/BLOCKER marker.
    if re.search(r"\b(?:MEDIUM|LOW|NIT|MINOR|INFO|ADVISORY)\b", text, re.IGNORECASE):
        return False
    return True


PROTECTED_INFRA_EXACT = frozenset({
    "scripts/ci", ".git", ".claude", ".github", "package.json", "yarn.lock", "package-lock.json",
})
PROTECTED_INFRA_PREFIXES = (".git/", ".claude/", ".github/", "scripts/ci-runner/", "scripts/hooks/")
SAFE_WIDENABLE_EXACT = frozenset({
    "tangram-backend/nest-backend/scripts/e01-census.mjs",
    "tangram-backend/nest-backend/src/mikro-orm.config.ts",
    "tangram-backend/nest-backend/docs/runbooks/a02-auth-deployment.rc.json",
    "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts",
    "tangram-backend/nest-backend/src/projects/storage/artifact-store-adapters.ts",
    "scripts/lib/ci-tier2-paths",
})
SAFE_WIDENABLE_PREFIXES = (
    "tangram-backend/nest-backend/src/projects/storage/",
    "tangram-backend/nest-backend/src/memory/privacy/",
    "tangram-backend/nest-backend/src/shared/privacy/",
    "tangram-backend/nest-backend/src/bootstrap/",
    "tangram-backend/nest-backend/src/database/",
)
SHARED_REGISTRY_BASENAME_PATTERNS: tuple[str, ...] = (
    "deletion-attestation*.ts",
    "p02-*.ts",
    "project-store-paths.ts",
    "a02-auth-deployment.rc.json",
    "ci-tier2-paths",
    "t06-families.ts",
    "artifact-store-adapters.ts",
)
_PATH_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_./@\[\]()-]+/[A-Za-z0-9_./@\[\]()-]+"
    r"|[A-Za-z0-9_.-]+\.(?:spec|test|e2e-spec|p02-rows|expected-indexes|module)\.tsx?\b"
    r"|(?:deletion-attestation[A-Za-z0-9_.-]*\.ts|p02-[A-Za-z0-9_.-]*\.ts"
    r"|project-store-paths\.ts|a02-auth-deployment\.rc\.json|ci-tier2-paths"
    r"|t06-families\.ts|artifact-store-adapters\.ts)\b"
)
_LINE_LEASE_GAP_RE = re.compile(
    r"(?:\[BLOCKED\]\[(?:LEASE|HIGH)\]|OUT_OF_SCOPE\b|LEASE GAP:|MISSING_LEASE:|blocked on unleased|refused the write|does not own|lease excludes|outside (?:the |this |[A-Za-z0-9._-]+\s+)?(?:current )?(?:owned\s+paths?\b|owns\b|write[- ]lease\b|lease\b)|unleased\b|Read-only file system|EROFS)",
    re.I,
)
_NON_CODE_CHURN_RE = re.compile(
    r"(?:merge-conflict|conflicts\s+with\s+develop|CI\s+merge-blocked|with\s+conflict\s+markers\s+in\s+owned\s+files)",
    re.IGNORECASE,
)
_MERGE_CONFLICT_ERR_RE = re.compile(
    r"(?:merge[- ]conflict|conflicts?\s+with\s+(?:origin/)?[A-Za-z0-9._/-]+"
    r"|CONFLICT\s*\([^)]+\)|cannot\s+be\s+cleanly\s+merged"
    r"|CI\s+merge-blocked|not\s+mergeable|mergeable_state[=:\s]+dirty"
    r"|automatic\s+merge\s+failed)",
    re.IGNORECASE,
)


def _is_non_code_merge_churn(detail: str) -> bool:
    """True when a failure is purely a develop-moved merge conflict rather than a code defect."""
    return bool(_NON_CODE_CHURN_RE.search(str(detail or "")))


def _is_git_merge_conflict_error(detail: str) -> bool:
    """True when a CI or git error indicates a merge conflict with the base branch."""
    return bool(_MERGE_CONFLICT_ERR_RE.search(str(detail or "")))


def _is_frontier_model(model: str | None) -> bool:
    """True when `model` is already a frontier escalation model (neon-high or opus-5-5)."""
    low = str(model or "").strip().lower()
    if not low:
        return False
    if "/" in low:
        low = low.split("/", 1)[1]
    return low in (
        "gemini-4-neon-high",
        "claude-opus-5-5-high",
        "claude-opus-5-5",
        "claude-opus-5-6",
    )


_OUT_OF_SCOPE_HEAD_RE = re.compile(r"^OUT_OF_SCOPE(?:\s*\[([^\]]+)\])?\s*:\s*(.+)$")
_OPTIONAL_GAP_RE = re.compile(r"^OUT_OF_SCOPE\s*\[[^\]]+\]\s*:\s*[*`]*OPTIONAL\b[*`]*\s*:")     # the brief gives this form
NO_RECEIPT = "Prior implement attempt ended without a receipt"
_BLOCKED_OWNERSHIP_HEAD_RE = re.compile(r"^BLOCKED(?:\s*\[[^\]]+\])?\s*:\s*(.+)$")
_OWNERSHIP_PHRASE_RE = re.compile(
    r"(?:outside\s+(?:the\s+|this\s+|[A-Za-z0-9._-]+\s+)?(?:current\s+)?(?:owned\s+paths?\b|owns\b|write[- ]lease\b|lease\b)|unowned\s+(?:path|file)s?\b|not\s+in\s+(?:the\s+)?(?:task'?s\s+)?owns\b|unleased\s+(?:path|file)s?\b)",
    re.I,
)
_SERVICE_GAP_RE = re.compile(
    r"(?:this\s+task\s+has\s+no\s+services|brief\s+grants\s+none|task-brief-services|\.jbi/services\.json|brief\s+grants\s+no)",
    re.IGNORECASE,
)
_SERVICE_ALIASES: dict[str, str] = {
    "mongo": "mongo",
    "mongod": "mongo",
    "mongosh": "mongo",
    "mongodb": "mongo",
    "mongodump": "mongo",
    "mongorestore": "mongo",
    "redis": "redis",
    "redis-server": "redis",
    "minio": "minio",
    "clamd": "clamd",
    "clamscan": "clamd",
    "clamav": "clamd",
    "typst": "typst",
}


_FILE_NAME_RE = re.compile(r"[\w./@()\[\]-]*[\w)\]]\.(?:[cm]?[jt]sx?|json|py|rs|sql|md|s?css|ya?ml|sh)\b")


def _gap_names_held_service(gap: str, held: Iterable[str], specs: dict) -> bool:
    """True when a gap line names a service the task already holds.

    A spec can call a service by its image or build context (`tangram-typst`) while the
    registry calls it `typst`. The service is granted and running, so the line is not a gap.
    The name of a file is no service name (2027-01-01: W05-B7c ran two more attempts, because
    `tangram-backend/x.service.ts` read as the running service `backend`)."""
    head = _OUT_OF_SCOPE_HEAD_RE.match(str(gap or "").strip())
    named = (head.group(1) or "").replace("`", "") if head else ""
    if (_FILE_NAME_RE.search(named) and ".jbi/services.json" not in named
            and not re.sub(r":\d+(?:-\d+)?|\band\b|[,\s]", "", _FILE_NAME_RE.sub("", named))):
        return False                            # the brackets hold files only
    low = _FILE_NAME_RE.sub(" ", str(gap or "")).lower()
    if not low or not any(w in low for w in ("service", "worker", "granted", "registry")):
        return False
    for name in held:
        spec = specs.get(name)
        names = {str(name).lower()}
        if spec is not None:
            for extra in (getattr(spec, "image", ""), getattr(spec, "build_context", "")):
                extra = str(extra or "").lower().split(":")[0].strip()
                if extra:
                    names.add(extra)
        names |= {f"tangram-{n}" for n in list(names)}
        for n in names:
            if n and re.search(rf"(?<![a-z0-9_-]){re.escape(n)}(?![a-z0-9_-])", low):
                return True
    return False


def _extract_missing_declared_services(
    detail: str,
    current_services: Iterable[str],
    available_services: Iterable[str],
) -> list[str]:
    """Return declared `.jbi/services.json` service names requested by a service-gap failure."""
    text = str(detail or "")
    if not text or not _SERVICE_GAP_RE.search(text):
        return []
    available = set(available_services)
    current = set(current_services)
    found: list[str] = []
    lower = text.lower()
    for token, svc in _SERVICE_ALIASES.items():
        if svc in available and svc not in current and svc not in found:
            if re.search(rf"(?<![a-z0-9_-]){re.escape(token)}(?![a-z0-9_-])", lower):
                found.append(svc)
    for svc in sorted(available):
        if svc not in current and svc not in found:
            if re.search(rf"(?<![a-z0-9_-]){re.escape(svc.lower())}(?![a-z0-9_-])", lower):
                found.append(svc)
    return found
_STAGE_PREFIX_RE = re.compile(r"^[a-z0-9-]+:\s+")
_CREATABLE_SOURCE_SUFFIXES = (
    ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".py", ".sql", ".md", ".css", ".scss", ".yaml", ".yml",
)


_CODE_SUFFIXES = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".py")


def _is_protected_infra_path(rel: str) -> bool:
    """True when `rel` names a protected repository or CI infrastructure path that must never widen."""
    try:
        clean = tracking_mod.normalize_path(rel)
    except Exception:
        return True
    if clean in PROTECTED_INFRA_EXACT or any(clean.startswith(p) for p in PROTECTED_INFRA_PREFIXES):
        return True
    parts = clean.split("/")
    if parts[-1] in ("package.json", "yarn.lock", "package-lock.json"):
        return True
    if any(part.startswith(".env") or fnmatch.fnmatchcase(part, "*.env*") for part in parts[:-1]):
        return True
    # A source file such as `s03.spec.env.ts` holds code, not secrets (2026-12-28: S03-B6b stopped on it).
    name = parts[-1]
    return name.startswith(".env") or (".env" in name and not name.endswith(_CODE_SUFFIXES))


def _is_shared_registry_path(rel: str) -> bool:
    """True when `rel` names a shared registry, privacy, or snapshot file eligible for auto-widening."""
    try:
        clean = tracking_mod.normalize_path(rel)
    except Exception:
        return False
    if _is_protected_infra_path(clean):
        return False
    name = clean.split("/")[-1]
    return any(fnmatch.fnmatchcase(name, pat) for pat in SHARED_REGISTRY_BASENAME_PATTERNS)


def _is_safe_widenable_path(rel: str) -> bool:
    """True when `rel` matches safe widenable test, module-wiring, shared-registry, or census patterns and is not protected."""
    try:
        clean = tracking_mod.normalize_path(rel)
    except Exception:
        return False
    if _is_protected_infra_path(clean):
        return False
    if _is_shared_registry_path(clean):
        return True
    parts = clean.split("/")
    name = parts[-1]
    if any(seg in ("__tests__", "test", "e2e", "__mocks__") for seg in parts[:-1]):
        return True
    if name.endswith((".spec.ts", ".spec.tsx", ".test.ts", ".test.tsx", ".e2e-spec.ts", "_test.go", ".module.ts", ".p02-rows.ts", ".expected-indexes.ts")):
        return True
    if clean in SAFE_WIDENABLE_EXACT or any(clean.startswith(p) for p in SAFE_WIDENABLE_PREFIXES):
        return True
    return False


def _evidence_out_glob(worktree: Path, norm: str) -> str | None:
    """Return `<out_root>/**` when `norm` names a `.out` evidence dir inside test/e2e/__tests__."""
    parts = [p for p in norm.strip("/").split("/") if p]
    if ".out" not in parts:
        return None
    idx = parts.index(".out")
    if idx < 1:
        return None
    if not any(seg in ("test", "e2e", "__tests__") for seg in parts[:idx]):
        return None
    out_root = "/".join(parts[: idx + 1])
    if _is_protected_infra_path(out_root):
        return None
    wt_resolved = worktree.resolve()
    target = wt_resolved / out_root
    try:
        if target.is_symlink() or target.is_file():
            return None
        if target.is_dir():
            return f"{out_root}/**"
        parent = target.parent
        if parent.is_symlink():
            return None
        if parent.is_dir():
            return f"{out_root}/**"
        grandparent = parent.parent
        if (
            not parent.exists()
            and grandparent != wt_resolved
            and grandparent.is_dir()
            and not grandparent.is_symlink()
            and grandparent.name in ("test", "e2e", "__tests__")
        ):
            return f"{out_root}/**"
    except OSError:
        return None
    return None


def _is_ignored_out_glob(worktree: Path | None, norm: str) -> bool:
    """True when `norm` is `<folder>/.out/**`, git ignores the folder, and it holds no tracked file.

    Nothing below it can enter a commit, so its grant spends no slot of the cap (2027-01-01: W03-B8b)."""
    if worktree is None or not norm.endswith("/.out/**") or any(ch in norm[:-3] for ch in "*?["):
        return False
    folder = norm[:-3]
    if {"..", ".git", ".jbi", "node_modules"} & set(folder.split("/")):
        return False
    try:
        return (bool(Supervisor._git_ignored_paths(worktree, [f"{folder}/_probe"]))
                and not wt.git(worktree, "--literal-pathspecs", "ls-files", "--", folder))
    except (wt.GitError, OSError):
        return False


def _widen_slots_left(auto_widened: Iterable[str], worktree: Path | None) -> int:
    """The slots of the cap that `auto_widened` leaves. An ignored `.out/**` folder spends none."""
    return max(0, AUTO_WIDEN_MAX_PATHS - sum(not _is_ignored_out_glob(worktree, p) for p in auto_widened))


def _path_or_dir_owned(path: str, owns_list: list[str]) -> bool:
    """True if `path` is owned directly or covered as a directory prefix by a glob in `owns_list`."""
    if wt.path_owned(path, owns_list):
        return True
    stripped = path.rstrip("/")
    return bool(stripped and wt.path_owned(f"{stripped}/_probe", owns_list))


def _is_widenable_worktree_target(worktree: Path, norm: str) -> bool:
    """True for an existing non-symlink file, or a non-existent source/test file in an existing subdirectory."""
    wt_resolved = worktree.resolve()
    target = wt_resolved / norm
    try:
        if target.is_symlink():
            return False
        if target.is_file():
            return True
        if "/" not in norm or target.exists() or not norm.endswith(_CREATABLE_SOURCE_SUFFIXES):
            return False
        parent = target.parent
        if parent.is_symlink():
            return False
        if parent.is_dir():
            return True
        if parent.name in ("__tests__", "test", "e2e", "__mocks__") and not parent.exists():
            grandparent = parent.parent
            return grandparent != wt_resolved and grandparent.is_dir() and not grandparent.is_symlink()
        return False
    except OSError:
        return False


_SUITE_RESULT_RE = re.compile(r"^[\s>|-]*(PASS|FAIL)\s+(?:[\w-]+\s+)?(\S+\.[cm]?[jt]sx?)\b", re.M)
# Matches agent output headings that ask a person to choose (never the fleet CLI; see dag_template.CHOICE_KEY).
_CHOICE_WORD = "deci" + "sion"
_DECISION_ASKED_RE = re.compile(
    rf"^[\s>#*-]*(?:decisions? needed|permission needed|needs? a {_CHOICE_WORD})\b(?![\s:*-]*(?:none|no)\b)",
    re.I | re.M,
)


def _passed_suites(text: str) -> tuple[str, ...]:
    """The test files that a runner reports as passed and never as failed."""
    rows = _SUITE_RESULT_RE.findall(text)
    failed = {path for verdict, path in rows if verdict == "FAIL"}
    return tuple({path.removeprefix("./") for verdict, path in rows if verdict == "PASS" and path not in failed})


AUTO_WIDEN_MAX_PATHS = 6
AUTO_WIDEN_MAX_LINES = 2500
_TEST_DIR_SEGS = frozenset({"test", "tests", "e2e", "__tests__", "__mocks__"})
_SRC_ROOT_SEGS = frozenset({"src", "app", "lib"})
_EXTENSIONLESS_FILENAMES = frozenset({
    "Makefile", "Dockerfile", "Jenkinsfile", "Procfile", "Gemfile", "Rakefile",
    "ci-tier2-paths", "CODEOWNERS", "LICENSE", "README",
})


def _file_exceeds_line_limit(worktree: Path, norm: str, max_lines: int) -> bool:
    """True when `worktree / norm` is an existing regular file with more than `max_lines` lines.

    The host reads no link and no file outside the worktree."""
    if max_lines <= 0:
        return False
    target = Path(worktree).resolve() / norm
    try:
        if target.is_symlink() or not wt.inside(Path(worktree), target) or not target.is_file():
            return False
        lines = 0
        with target.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                lines += chunk.count(b"\n")
                if lines > max_lines:
                    return True
        if lines == max_lines and target.stat().st_size > 0:
            with target.open("rb") as fh:
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    return True
        return lines > max_lines
    except OSError:
        return False


def _path_module_scope(path: str, worktree: Path | None = None) -> tuple[str, str | None]:
    """Return `(package_root, module_root)` for a repo-relative path.

    Normalized directory owns keep their trailing directory segment. Direct child files of the
    repository root (such as `tsconfig.json` and `jest.config.ts`) receive `(".", ".")`, so the
    cap treats them as cross-module for tasks outside the root and as a bounded root scope for
    tasks that own a root file. Direct child files of `<pkg>/src` (such as
    `src/mikro-orm.config.ts`) receive `<pkg>/src/.` so they do not match submodules under
    `<pkg>/src/*`. Paths under `<pkg>/test` receive a concrete test scope so a `test/` own never
    disables cross-module limits across `<pkg>/src/*`.
    """
    raw_text = str(path or "").strip().replace("\\", "/")
    clean = wt._strip_dot_slash(raw_text).rstrip("/")
    if not clean or clean == ".":
        return "", None
    raw_parts = [p for p in clean.split("/") if p]
    had_glob = False
    while raw_parts and any(ch in raw_parts[-1] for ch in "*?["):
        raw_parts.pop()
        had_glob = True
    if not raw_parts:
        if not raw_text.endswith("/") and "/" not in clean and clean not in ("*", "**"):
            return ".", "."
        return "", None
    is_dir = raw_text.endswith("/") or had_glob
    if not is_dir:
        last = raw_parts[-1]
        if worktree is not None:
            target = Path(worktree) / clean
            if target.is_dir():
                is_dir = True
            elif target.is_file():
                is_dir = False
            else:
                is_dir = "." not in last and last not in _EXTENSIONLESS_FILENAMES and not last.endswith("-paths")
        else:
            is_dir = "." not in last and last not in _EXTENSIONLESS_FILENAMES and not last.endswith("-paths")
    dirs = raw_parts if is_dir else raw_parts[:-1]
    if not dirs:
        return ".", "."
    for idx, seg in enumerate(dirs):
        if seg in _SRC_ROOT_SEGS:
            pkg = "/".join(dirs[:idx])
            rest = dirs[idx + 1:]
            if not rest:
                if not is_dir:
                    return pkg, "/".join([*dirs[:idx + 1], "."])
                return pkg, "/".join(dirs[:idx + 1])
            if rest[0] in _TEST_DIR_SEGS:
                return pkg, "/".join([*dirs[:idx + 1], "."])
            if rest[0] == "modules":
                if len(rest) >= 2 and rest[1] not in _TEST_DIR_SEGS:
                    return pkg, "/".join([*dirs[:idx + 1], "modules", rest[1]])
                if not is_dir:
                    return pkg, "/".join([*dirs[:idx + 1], "modules", "."])
                return pkg, "/".join([*dirs[:idx + 1], "modules"])
            if seg == "app" and rest[0].startswith("(") and rest[0].endswith(")"):
                if len(rest) >= 2 and rest[1] not in _TEST_DIR_SEGS:
                    return pkg, "/".join([*dirs[:idx + 1], rest[0], rest[1]])
                if not is_dir:
                    return pkg, "/".join([*dirs[:idx + 1], rest[0], "."])
                return pkg, "/".join([*dirs[:idx + 1], rest[0]])
            return pkg, "/".join([*dirs[:idx + 1], rest[0]])
    for idx, seg in enumerate(dirs):
        if seg in _TEST_DIR_SEGS:
            pkg = "/".join(dirs[:idx])
            rest = dirs[idx + 1:]
            if rest and rest[0] != ".out":
                return pkg, "/".join([*dirs[:idx + 1], rest[0]])
            if not is_dir:
                return pkg, "/".join([*dirs[:idx + 1], "."])
            return pkg, "/".join(dirs[:idx + 1])
    return dirs[0], ("/".join(dirs[:2]) if len(dirs) >= 2 else dirs[0])


def _is_cross_module(
    candidate: str,
    current_owns: Iterable[str],
    *,
    worktree: Path | None = None,
) -> bool:
    """True when `candidate` sits in a different package or module from every path in `current_owns`.

    Host-refreshed pin paths (`HOST_REFRESHED_PIN_PATHS`) sit in another module for every task:
    agents never widen them without diagnosis, and a host-refreshed pin in `current_owns` never
    opens its directory or module to cross-module agent widening. Direct child files of the
    repository root carry scope `(".", ".")`, so tasks outside the root cannot widen them and
    tasks owning a root file cannot widen into repository subdirectories without diagnosis.
    """
    cand_clean = wt._strip_dot_slash(str(candidate or "").strip().replace("\\", "/")).rstrip("/")
    if not cand_clean:
        return False
    if cand_clean in HOST_REFRESHED_PIN_PATHS:
        return True
    raw_owns = [str(p).strip() for p in current_owns if isinstance(p, str) and str(p).strip()]
    non_pin_owns = [
        p for p in raw_owns
        if wt._strip_dot_slash(p.replace("\\", "/")).rstrip("/") not in HOST_REFRESHED_PIN_PATHS
    ]
    if not non_pin_owns:
        return bool(raw_owns)
    own_scopes = [_path_module_scope(p, worktree=worktree) for p in non_pin_owns]
    bounded = [(pkg, mod) for pkg, mod in own_scopes if pkg or mod]
    if not bounded:
        return False
    cand_pkg, cand_mod = _path_module_scope(candidate, worktree=worktree)
    if not cand_pkg and not cand_mod:
        return False
    cand_is_evidence_out = ".out" in Path(cand_clean).parts and cand_clean.endswith("/**")
    all_root_tests_glob = bool(non_pin_owns) and all(
        wt._strip_dot_slash(p.replace("\\", "/")) in ("tests/**", "test/**")
        for p in non_pin_owns
    )
    if all_root_tests_glob and cand_pkg == "" and cand_mod in ("src/.", "app/.", "lib/."):
        return False
    for own_pkg, own_mod in bounded:
        if own_pkg != cand_pkg:
            continue
        if cand_is_evidence_out:
            return False
        if own_mod is None or cand_mod is None:
            continue
        if own_mod == cand_mod or cand_mod.startswith(own_mod + "/"):
            return False
    return True


def _format_widen_refusals(paths: Iterable[str], reasons: dict[str, str] | None = None) -> str:
    """Format refused paths together with the widening rule that refused each path."""
    reason_map = reasons or {}
    parts: list[str] = []
    for path in list(paths)[:6]:
        rule = reason_map.get(path)
        parts.append(f"{path} ({rule})" if rule else path)
    return ", ".join(parts)


def _normalize_pruned_set(pruned_owns: Iterable[str]) -> set[str]:
    """Return normalized exact paths from `pruned_owns`."""
    out: set[str] = set()
    for raw in pruned_owns:
        if isinstance(raw, str) and raw.strip():
            try:
                out.add(tracking_mod.normalize_path(raw.strip()))
            except Exception:
                pass
    return out


def _is_restorable_pruned_target(worktree: Path, norm: str) -> bool:
    """True when a pruned plain file path can safely be restored inside `worktree`."""
    parts = norm.split("/")
    if not norm or _is_protected_infra_path(norm) or ".." in parts or "node_modules" in parts:
        return False
    wt_resolved = Path(worktree).resolve()
    target = wt_resolved / norm
    try:
        if target.is_symlink():
            return False
        if target.is_file():
            return True
        if target.exists():
            return False
        parent = target.parent
        return parent.is_dir() and not parent.is_symlink() and wt_resolved in (parent, *parent.parents)
    except OSError:
        return False


def _filter_auto_widen_candidates(
    candidates: Iterable[str],
    worktree: Path | None,
    current_owns: Iterable[str],
    *,
    max_paths: int | None = AUTO_WIDEN_MAX_PATHS,
    max_lines: int = AUTO_WIDEN_MAX_LINES,
    has_diagnosis: bool = False,
    pruned_owns: Iterable[str] = (),
    reads: Iterable[str] = (),
    name_owned: bool = False,
    out_reasons: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split agent widening `candidates` into `(allowed, refused)` using the agent cap rules.

    Refuses protected infrastructure paths and `reads` paths. Skips paths already covered by
    `current_owns` without spending a slot or triggering line or module refusals. When
    `name_owned=True`, an unlisted companion already covered by `current_owns` is allowed with
    zero cap slots spent. Previously pruned plain files (`pruned_owns`) return free: they spend
    no cap slot and get no cap, line-limit, or cross-module refusal. An ignored `.out/**` folder
    spends no slot, but it obeys each other rule. Without a diagnosis, all other paths obey
    `max_paths` (6), `max_lines` (2,500), and the module limit. No host-pin or additive
    exemption applies here.
    """
    owns_list = [str(p).strip() for p in current_owns if isinstance(p, str) and str(p).strip()]
    reads_list = [str(p).strip() for p in reads if isinstance(p, str) and str(p).strip()]
    pruned_set = _normalize_pruned_set(pruned_owns)
    allowed: list[str] = []
    refused: list[str] = []
    seen: set[str] = set()
    new_count = 0

    def _refuse(path: str, rule: str) -> None:
        refused.append(path)
        if out_reasons is not None and path not in out_reasons:
            out_reasons[path] = rule

    for raw in candidates:
        try:
            norm = tracking_mod.normalize_path(str(raw).strip())
        except Exception:
            if isinstance(raw, str) and raw.strip():
                _refuse(raw.strip(), "invalid path")
            continue
        if norm in seen:
            continue
        seen.add(norm)
        if _is_protected_infra_path(norm):
            _refuse(norm, "protected infrastructure path")
            continue
        if reads_list and _candidate_hits_reads(norm, owns_list, reads_list):
            _refuse(norm, "declared in reads")
            continue
        if name_owned:
            if wt._path_declared(norm, owns_list):
                continue
            already_owned_companion = (
                _path_or_dir_owned(norm[:-3], owns_list)
                if norm.endswith("/**")
                else wt.path_owned(norm, owns_list)
            )
        else:
            already_owned = (
                _path_or_dir_owned(norm[:-3], owns_list)
                if norm.endswith("/**")
                else wt.path_owned(norm, owns_list)
            )
            if already_owned:
                continue
            already_owned_companion = False
        is_pruned = norm in pruned_set
        if not already_owned_companion and not is_pruned:
            spends_slot = not _is_ignored_out_glob(worktree, norm)
            if spends_slot and max_paths is not None and new_count >= max_paths:
                _refuse(norm, f"automatic widening cap ({AUTO_WIDEN_MAX_PATHS} paths)")
                continue
            if not has_diagnosis and worktree is not None and _file_exceeds_line_limit(worktree, norm, max_lines):
                _refuse(norm, f"file exceeds {max_lines}-line limit")
                continue
            if not has_diagnosis and _is_cross_module(norm, owns_list, worktree=worktree):
                _refuse(norm, "cross-module path")
                continue
            new_count += spends_slot
        allowed.append(norm)
    return allowed, refused


def _candidate_hits_reads(norm: str, owns_list: list[str], reads_list: list[str]) -> bool:
    """True when `norm` is declared read-only or covers any read-only path in `reads_list`."""
    if not reads_list:
        return False
    if wt.is_read_only_path(norm, owns_list, reads_list):
        return True
    if norm.endswith("/**"):
        prefix = norm[:-3].rstrip("/")
        if prefix and wt.is_read_only_path(prefix, owns_list, reads_list):
            return True
    norm_clean = wt._strip_dot_slash(norm.replace("\\", "/")).rstrip("/")
    for read_pat in reads_list:
        read_clean = wt._strip_dot_slash(read_pat.replace("\\", "/")).rstrip("/")
        if not read_clean:
            continue
        read_probe = read_clean[:-3].rstrip("/") if read_clean.endswith("/**") else read_clean
        if not wt.is_read_only_path(read_clean, owns_list, reads_list) and not (
            read_probe and wt.is_read_only_path(read_probe, owns_list, reads_list)
        ):
            continue
        if wt._path_declared(read_clean, [norm]) or (
            read_probe and wt._path_declared(read_probe, [norm])
        ):
            return True
        if norm_clean and tracking_mod.paths_overlap(norm_clean, read_clean):
            return True
    return False


def _split_task_reads(store: Store, tid: str, paths: Iterable[str]) -> tuple[list[str], list[str]]:
    """Split `paths` into `(writable, read_only)` against the task's `owns` and `reads`."""
    path_list = list(paths)
    task_doc = store.read(f"/plan/tasks/{tid}")
    if not isinstance(task_doc, dict):
        return path_list, []
    cur_reads = [
        str(p).strip() for p in (task_doc.get("reads") or ())
        if isinstance(p, str) and str(p).strip()
    ]
    if not cur_reads:
        return path_list, []
    cur_owns = [
        str(p).strip() for p in (task_doc.get("owns") or ())
        if isinstance(p, str) and str(p).strip()
    ]
    writable: list[str] = []
    blocked: list[str] = []
    for raw in path_list:
        clean = wt._strip_dot_slash(str(raw).strip().replace("\\", "/")).rstrip("/")
        if clean and _candidate_hits_reads(clean, cur_owns, cur_reads):
            blocked.append(raw)
        else:
            writable.append(raw)
    return writable, blocked


def _unowned_or_read_only(
    paths: Iterable[str],
    owns: Iterable[str],
    reads: Iterable[str] = (),
    *,
    require_owns: bool = False,
) -> list[str]:
    """Return paths outside `owns` or declared read-only in `reads`."""
    owns_list = [p for p in owns if isinstance(p, str) and p.strip()]
    reads_list = [p for p in reads if isinstance(p, str) and p.strip()]
    out: list[str] = []
    for rel in paths:
        not_owned = (not wt.path_owned(rel, owns_list)) if (require_owns or owns_list) else False
        read_only = bool(reads_list and wt.is_read_only_path(rel, owns_list, reads_list))
        if not_owned or read_only:
            out.append(rel)
    return out


def _extract_widenable_paths(
    detail: str,
    worktree: Path,
    current_owns: Iterable[str],
    *,
    repo: Path | None = None,
    max_paths: int | None = AUTO_WIDEN_MAX_PATHS,
    max_lines: int = AUTO_WIDEN_MAX_LINES,
    pruned_owns: Iterable[str] = (),
    reads: Iterable[str] = (),
) -> list[str]:
    """Extract unowned, safe-widenable repo-relative file paths mentioned in `detail`.

    Applies `_filter_auto_widen_candidates` (6-path cap, 2,500-line limit, same-module rule,
    and `reads` refusal) without a diagnosis bypass; previously pruned plain files still require
    an explicit lease gap or safe-widenable path, and return without cap-slot or line/module refusal.
    """
    text = str(detail or "")
    if not text or not worktree.is_dir():
        return []
    wt_prefix = str(Path(worktree).resolve()) + "/"
    text = text.replace(wt_prefix, "")
    if repo is not None:
        repo_prefix = str(Path(repo).resolve()) + "/"
        text = text.replace(repo_prefix, "")
    owns_list = list(current_owns)
    pruned_list = [str(p).strip() for p in pruned_owns if isinstance(p, str) and str(p).strip()]
    pruned_set = _normalize_pruned_set(pruned_list)
    reads_list = [str(p).strip() for p in reads if isinstance(p, str) and str(p).strip()]
    raw_candidates: list[str] = []
    seen: set[str] = set()
    # A suite that passed can print the stack trace of an error that it provokes (2026-12-26: I04-B5d and
    # S04-B3b took a library spec from such a trace, and then waited hours for the task that changes it).
    passed = _passed_suites(text)
    for line in text.splitlines():
        # The harness quotes each agent line with "> ". A quoted "ok " line is still a passing test line.
        if re.sub(r"^(?:\s*>)+", "", line).lstrip().startswith("ok "):
            continue
        explicit_lease_gap = bool(_LINE_LEASE_GAP_RE.search(line))
        for raw_match in _PATH_TOKEN_RE.findall(line):
            variants = [raw_match]
            stripped_brackets = raw_match.strip("[]")
            if stripped_brackets and stripped_brackets != raw_match:
                variants.append(stripped_brackets)
            stripped_parens = raw_match.strip(".,;:")
            if stripped_parens.startswith("(") and stripped_parens.endswith(")"):
                variants.append(stripped_parens[1:-1])
            for cand in variants:
                cleaned = cand.strip().rstrip(".,;:")
                while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
                    cleaned = cleaned[:-1].rstrip(".,;:")
                while cleaned.startswith("(") and cleaned.count("(") > cleaned.count(")"):
                    cleaned = cleaned[1:]
                cleaned = wt._strip_dot_slash(cleaned)
                if not cleaned:
                    continue
                try:
                    norm = tracking_mod.normalize_path(cleaned)
                except Exception:
                    continue
                if norm in seen or _is_protected_infra_path(norm):
                    continue
                if reads_list and _candidate_hits_reads(norm, owns_list, reads_list):
                    continue
                out_glob = _evidence_out_glob(worktree, norm)
                if out_glob is not None:
                    if out_glob in seen or _path_or_dir_owned(out_glob[:-3], owns_list):
                        continue
                    if reads_list and _candidate_hits_reads(out_glob, owns_list, reads_list):
                        continue
                    seen.add(out_glob)
                    raw_candidates.append(out_glob)
                    break
                is_pruned = norm in pruned_set
                if not explicit_lease_gap and (
                    not _is_safe_widenable_path(norm)
                    or any(norm == p or norm.endswith(f"/{p}") for p in passed)
                ):
                    continue
                if wt.path_owned(norm, owns_list):
                    continue
                if not _is_widenable_worktree_target(worktree, norm) and not (
                    is_pruned and _is_restorable_pruned_target(worktree, norm)
                ):
                    continue
                seen.add(norm)
                raw_candidates.append(norm)
                break
    allowed, _refused = _filter_auto_widen_candidates(
        raw_candidates,
        worktree,
        owns_list,
        max_paths=max_paths,
        max_lines=max_lines,
        has_diagnosis=False,
        pruned_owns=pruned_list,
        reads=reads_list,
    )
    return allowed


AUTO_GRANT_MAX_FILES = 40


def _glob_gap_resolved(worktree: Path | None, pattern: str, owns_list: list[str]) -> bool:
    """True when `pattern` holds glob characters and every file it matches in `worktree` is owned."""
    if worktree is None or not any(ch in pattern for ch in "*?["):
        return False
    try:
        root = Path(worktree).resolve()
        hits = [c for c in root.glob(pattern) if c.is_file() and not c.is_symlink()]
    except (OSError, ValueError, NotImplementedError):
        return False
    if not hits:
        return False
    for hit in hits:
        try:
            rel = hit.resolve().relative_to(root).as_posix()
        except (OSError, ValueError):
            return False
        if not _path_or_dir_owned(rel, owns_list):
            return False
    return True


def _gap_path_patterns(
    detail: str,
    current_owns: Iterable[str],
    worktree: Path | None = None,
    *,
    reads: Iterable[str] = (),
) -> list[str]:
    """Return the path or glob tokens that out-of-scope gap lines name and `current_owns` lacks.

    Unlike `_extract_widenable_paths`, a token may hold glob characters such as
    `tangram-ui/app/(app)/**/BentoHome*`, or a bare shared-registry filename such as
    `deletion-attestation.registry.ts`.
    """
    owns_list = list(current_owns)
    reads_list = [str(p).strip() for p in reads if isinstance(p, str) and str(p).strip()]
    found: list[str] = []
    for gap in _extract_ownership_gap_findings(detail, owns_list, worktree, reads=reads_list):
        body = _STAGE_PREFIX_RE.sub("", gap, count=1).strip() if not gap.startswith(("OUT_OF_SCOPE", "BLOCKED")) else gap
        m = _OUT_OF_SCOPE_HEAD_RE.match(body)
        raw_tokens: list[str] = []
        if m and m.group(1):
            raw_tokens = _bracket_paths(m.group(1))
        else:
            raw_tokens = [t.strip("`\"'.,;:") for t in re.findall(r"[A-Za-z0-9_./@\[\]()*?-]+/[A-Za-z0-9_./@\[\]()*?-]+", body)]
            for bare in _PATH_TOKEN_RE.findall(body):
                cleaned_bare = bare.strip("`\"'.,;:()[]")
                if "/" not in cleaned_bare and cleaned_bare not in raw_tokens:
                    raw_tokens.append(cleaned_bare)
        for tok in raw_tokens:
            tok = re.sub(r":\d+(?:-\d+)?$", "", tok)
            if tok.startswith(("http://", "https://")):
                continue
            if "/" not in tok and not _is_safe_widenable_path(tok):
                continue
            try:
                norm = tracking_mod.normalize_path(tok)
            except Exception:
                continue
            if worktree is not None:
                norm = _anchor_gap_patterns(worktree, [norm], owns_list)[0]
            owned_effective = _path_or_dir_owned(norm, owns_list) and not (
                reads_list and _candidate_hits_reads(norm, owns_list, reads_list)
            )
            if norm not in found and not owned_effective:
                found.append(norm)
    return found


def _package_roots(owns: Iterable[str]) -> list[str]:
    """Package directories that the task's owned paths share, longest first.

    A reviewer works inside a package and names a gap relative to it (`src/auth/x.spec.ts`
    for `tangram-backend/nest-backend/src/auth/x.spec.ts`). The directory above the first
    `src` or `test` segment of an owned path is that package root (2026-12-04: I04-B2b and
    I04-B3c stayed blocked because the repo-root lookup missed every such path)."""
    roots: list[str] = []
    for own in owns:
        parts = [p for p in str(own).split("/") if p]
        for i, part in enumerate(parts):
            if part in ("src", "test", "tests", "app", "lib") and i > 0:
                root = "/".join(parts[:i])
                if root not in roots:
                    roots.append(root)
                break
    return sorted(roots, key=len, reverse=True)


def _find_bare_worktree_file(root: Path, filename: str, pkg_roots: list[str]) -> str | None:
    """Locate a bare safe-widenable filename inside `root`, preferring `pkg_roots`."""
    skip = {".git", "node_modules", ".next", "dist", "build", "worktrees", "__pycache__", ".turbo"}
    matches: list[str] = []
    for base, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in skip)
        if filename in files:
            cand = Path(base) / filename
            if cand.is_file() and not cand.is_symlink():
                try:
                    rel = cand.resolve().relative_to(root).as_posix()
                except (OSError, ValueError):
                    continue
                if not _is_protected_infra_path(rel):
                    matches.append(rel)
    if not matches:
        return None
    for pkg in pkg_roots:
        for rel in matches:
            if rel.startswith(pkg + "/"):
                return rel
    return matches[0]


def _anchor_gap_patterns(worktree: Path, patterns: Iterable[str], owns: Iterable[str]) -> list[str]:
    """Return each pattern anchored at the repo root.

    A pattern that already matches at the root stays as it is. Otherwise the first package
    root of the task's owned paths under which the pattern matches is prefixed to it.
    A bare safe-widenable filename (no `/`) is resolved by searching the worktree."""
    root = Path(worktree).resolve()
    roots = _package_roots(owns)
    out: list[str] = []
    for pat in patterns:
        def hit(candidate: str) -> bool:
            if any(ch in candidate for ch in "*?["):
                return any(c.is_file() for c in root.glob(candidate))
            return (root / candidate).is_file()
        chosen = pat
        if not hit(pat):
            found_pkg = False
            for pkg in roots:
                if hit(f"{pkg}/{pat}"):
                    chosen = f"{pkg}/{pat}"
                    found_pkg = True
                    break
            if not found_pkg and "/" not in pat and not any(ch in pat for ch in "*?[") and _is_safe_widenable_path(pat):
                located = _find_bare_worktree_file(root, pat, roots)
                if located:
                    chosen = located
        out.append(chosen)
    return out


def _is_new_file_path(root: Path, rel: str) -> bool:
    """True when a diagnosis may add `rel` as a new file of any type: inside an existing part of the
    repository, with no hidden directory and no symlink on the way (2026-12-26: D09-B5b needed two font files)."""
    parts = rel.split("/")
    if len(parts) < 2 or any(p in ("", "..") or p.startswith(".") for p in parts) or "node_modules" in parts:
        return False
    if (root / rel).exists() or (root / rel).is_symlink() or not (root / parts[0]).is_dir():
        return False
    return not any((root / "/".join(parts[:i])).is_symlink() or (root / "/".join(parts[:i])).is_file()
                   for i in range(1, len(parts)))


def _resolve_gap_files(
    worktree: Path,
    patterns: Iterable[str],
    owns: Iterable[str] = (),
    *,
    pruned_owns: Iterable[str] = (),
) -> tuple[list[str], list[str]]:
    """Expand gap patterns against the worktree.

    `owns` and `pruned_owns` let a package-relative pattern resolve under the task's packages.
    Returns `(files, refused)`. `files` holds repo-relative existing regular files, creatable
    source files, or restorable pruned plain files, never a symlink and never a protected
    infrastructure path. `refused` names each pattern that matched nothing safe, or that
    matched more than AUTO_GRANT_MAX_FILES files in total.
    """
    root = Path(worktree).resolve()
    files: list[str] = []
    refused: list[str] = []
    pruned_list = [str(p).strip() for p in pruned_owns if isinstance(p, str) and str(p).strip()]
    pruned_set = _normalize_pruned_set(pruned_list)
    patterns = _anchor_gap_patterns(worktree, list(patterns), [*owns, *pruned_list])
    for pattern in patterns:
        if _is_protected_infra_path(pattern):
            refused.append(pattern)
            continue
        matched: list[str] = []
        try:
            if any(ch in pattern for ch in "*?["):
                candidates = [c for c in root.glob(pattern) if c.is_file() and not c.is_symlink()]
            else:
                target = root / pattern
                candidates = [target] if target.is_file() and not target.is_symlink() else []
                if not candidates and not target.exists():
                    if pattern.endswith(_CREATABLE_SOURCE_SUFFIXES):
                        parent = target.parent
                        if parent.is_dir() and not parent.is_symlink():
                            matched.append(pattern)
                    elif pattern in pruned_set and _is_restorable_pruned_target(root, pattern):
                        matched.append(pattern)
        except (OSError, ValueError, NotImplementedError):
            refused.append(pattern)
            continue
        for cand in candidates:
            try:
                rel = cand.resolve().relative_to(root).as_posix()
            except (OSError, ValueError):
                continue
            if not _is_protected_infra_path(rel) and "node_modules" not in rel.split("/") and rel not in matched:
                matched.append(rel)
        if not matched:
            refused.append(pattern)
            continue
        for rel in matched:
            if rel not in files:
                files.append(rel)
    if len(files) > AUTO_GRANT_MAX_FILES:
        return [], [*refused, *patterns]
    return files, refused


def _extract_ownership_gap_findings(
    detail: str,
    current_owns: Iterable[str],
    worktree: Path | None = None,
    *,
    reads: Iterable[str] = (),
) -> list[str]:
    """Return receipt/finding lines declaring an unresolved out-of-scope ownership gap.

    Matches structured `OUT_OF_SCOPE [<path>]: <reason>` lines and explicit
    `BLOCKED [...]: ... outside <task> owned paths` lines. If a line names specific
    repo-relative paths and every named path is already covered by `current_owns`
    (and not declared read-only in `reads`), that line is considered resolved and omitted.
    """
    text = str(detail or "")
    if not text:
        return []
    owns_list = list(current_owns)
    reads_list = [str(p).strip() for p in reads if isinstance(p, str) and str(p).strip()]
    gaps: list[str] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        body = _gap_line_body(raw_line)
        if not body:
            continue
        m_oos = _OUT_OF_SCOPE_HEAD_RE.match(body)
        m_blk = _BLOCKED_OWNERSHIP_HEAD_RE.match(body)
        if not m_oos and not (m_blk and _OWNERSHIP_PHRASE_RE.search(body)):
            continue
        # "OUT_OF_SCOPE: none." says that there is no gap (2026-12-24: it stopped I05-B1b).
        if m_oos and not m_oos.group(1) and re.fullmatch(
                r"(?:(?:none|n/a|nothing)(?:\s*[.,;:(\u2013\u2014-][^/]*)?|no\b[^/]*)\W*", m_oos.group(2), re.I):
            continue
        named_paths: list[str] = []
        if m_oos and m_oos.group(1):
            for bracket_raw in _bracket_paths(m_oos.group(1)):
                if "/" in bracket_raw or _is_safe_widenable_path(bracket_raw):
                    try:
                        named_paths.append(tracking_mod.normalize_path(bracket_raw))
                    except Exception:
                        pass
        if not named_paths:
            for tok in _PATH_TOKEN_RE.findall(body):
                cleaned = tok.strip("`\"'.,;:()[]")
                if not cleaned or cleaned.startswith(("http://", "https://")):
                    continue
                if "/" not in cleaned and not _is_safe_widenable_path(cleaned):
                    continue
                if any(c in cleaned for c in "*?["):
                    continue
                try:
                    named_paths.append(tracking_mod.normalize_path(cleaned))
                except Exception:
                    continue
        anchored = (_anchor_gap_patterns(worktree, named_paths, owns_list)
                    if worktree is not None and named_paths else list(named_paths))
        if named_paths and all(
            (
                (
                    _path_or_dir_owned(p, owns_list)
                    and not (reads_list and _candidate_hits_reads(p, owns_list, reads_list))
                )
                or p.startswith((".github/workflows-parked/", ".planning/"))
                or (
                    _glob_gap_resolved(worktree, p, owns_list)
                    and not (reads_list and _candidate_hits_reads(p, owns_list, reads_list))
                )
            )
            for p in anchored
        ):
            continue
        if body not in seen:
            seen.add(body)
            gaps.append(body)
    return gaps


def _split_optional_gaps(detail: str) -> tuple[str, str]:
    """`detail` without its `OUT_OF_SCOPE [<path>]: OPTIONAL: <reason>` lines, and those lines."""
    rest: list[str] = []
    optional: list[str] = []
    for line in str(detail or "").splitlines():
        (optional if _OPTIONAL_GAP_RE.match(_gap_line_body(line)) else rest).append(line)
    return "\n".join(rest), "\n".join(optional)


def _bracket_paths(bracket: str | None) -> list[str]:
    """Return each path of `OUT_OF_SCOPE [<a>, and probably <b>]`, without words, quotes and line numbers."""
    out: list[str] = []
    # An agent shortens a list as `v{2-21,31}.spec.ts`. A comma in it is not a separator, and `2-21` is no
    # shell range, so the group becomes a wildcard (2026-12-25: R02-B1b got `35}.spec.ts` as an owned path).
    text = re.sub(r"\{[^{}]*\}", "*", bracket or "")
    for part in re.split(r",|\s+(?:and|or|plus)\s+", text):
        words = [w.strip("`\"'") for w in part.split()]
        # A path with a space stays whole. Words before a path ("probably src/b.ts") go away.
        while len(words) > 1 and "/" not in words[0] and "." not in words[0]:
            words.pop(0)
        path = re.sub(r":\d+(?:-\d+)?$", "", " ".join(words)).strip("`\"'")
        if path:
            out.append(path)
    return out


def _gap_line_body(raw_line: str) -> str:
    """Return a receipt line without its quote marks, bullets, bold marks and stage prefix."""
    bare = lambda text: re.sub(r"^(?:[-*]\s+|\*\*)+", "", re.sub(r"^(?:\s*>)+", "", text).strip()).strip()
    line = bare(raw_line)
    if not line.startswith(("OUT_OF_SCOPE", "BLOCKED")):
        line = bare(_STAGE_PREFIX_RE.sub("", line, count=1))
    return re.sub(r"^((?:OUT_OF_SCOPE|BLOCKED)\s*(?:\[[^\]]+\])?\s*)(?:\*\*\s*:|:\s*\*\*)", r"\1:", line)


def _unlisted_owned_gap_paths(
    detail: str,
    current_owns: Iterable[str],
    worktree: Path,
    *,
    reads: Iterable[str] = (),
) -> list[str]:
    """Return `OUT_OF_SCOPE [<path>]` files owned by the companion rule and not in `owns` or `reads`.

    The agent reads the owns list, not the rule, so it stops for a file that it may edit. JBI saw no
    gap and ran the same attempt again (2026-12-25: S03-B4a lost three attempts). A companion
    declared in `reads` stays read-only and is never returned here."""
    owns_list = list(current_owns)
    reads_list = [str(p).strip() for p in reads if isinstance(p, str) and str(p).strip()]
    listed = {tracking_mod.normalize_path(o) for o in owns_list if o and not any(ch in o for ch in "*?[")}
    out: list[str] = []
    for raw_line in str(detail or "").splitlines():
        match = _OUT_OF_SCOPE_HEAD_RE.match(_gap_line_body(raw_line))
        for part in _bracket_paths(match.group(1)) if match else ():
            try:
                rel = tracking_mod.normalize_path(part)
            except Exception:
                continue
            if (rel not in listed and rel not in out and not any(ch in rel for ch in "*?[")
                    and not _is_protected_infra_path(rel)
                    and not (reads_list and wt.is_read_only_path(rel, owns_list, reads_list))
                    and wt.path_owned(rel, owns_list)
                    and (Path(worktree) / rel).is_file() and not (Path(worktree) / rel).is_symlink()):
                out.append(rel)
    return out


def _extract_shared_registry_oos_paths(
    detail: str,
    worktree: Path,
    current_owns: Iterable[str],
    *,
    max_paths: int | None = AUTO_WIDEN_MAX_PATHS,
    max_lines: int = AUTO_WIDEN_MAX_LINES,
    pruned_owns: Iterable[str] = (),
    reads: Iterable[str] = (),
) -> list[str]:
    """Return allowed shared-registry/paired file paths from `OUT_OF_SCOPE` after the agent cap."""
    owns_list = list(current_owns)
    pruned_list = [str(p).strip() for p in pruned_owns if isinstance(p, str) and str(p).strip()]
    reads_list = [str(p).strip() for p in reads if isinstance(p, str) and str(p).strip()]
    patterns = _gap_path_patterns(detail, owns_list, worktree, reads=reads_list)
    if not patterns:
        return []
    gap_files, _refused = _resolve_gap_files(worktree, patterns, owns_list, pruned_owns=pruned_list)
    if not gap_files:
        return []
    if not any(_is_shared_registry_path(p) for p in gap_files):
        return []
    raw = [
        p for p in gap_files
        if _is_shared_registry_path(p) or _is_safe_widenable_path(p)
    ]
    allowed, _capped = _filter_auto_widen_candidates(
        raw,
        worktree,
        owns_list,
        max_paths=max_paths,
        max_lines=max_lines,
        has_diagnosis=False,
        pruned_owns=pruned_list,
        reads=reads_list,
    )
    if not any(_is_shared_registry_path(p) for p in allowed):
        return []
    return allowed


STANDDOWN_WAIT = 20.0
TICK = 1.0
YIELD_MAX_S = 600.0                # a ready task leaves its paths free for a higher task of a peer run for this long
MODEL_WAIT_LEASE_S = 3600.0        # a task that waits longer for a model releases its paths
CLOSE_WAIT = 10.0                 # a window close is verified within this time, not assumed
STAGE_STATUS = {"implement": "running", "merge": "queued"}
WINDOW_NAME = re.compile(r"^[a-z0-9-]+-wave\d+-task\d+-[a-z-]+$")    # REQUIREMENT 1.2


def _bounded_id(prefix: str, *parts: str) -> str:
    """Preserve readable short ids and bound longer unique task identities."""
    raw = "-".join((prefix, *parts))
    if len(raw) <= 64:
        return raw
    return prefix + "-" + hashlib.blake2s(raw.encode(), digest_size=16).hexdigest()


@dataclass(frozen=True)
class Window:
    """One tmux window: the name it shows and the id that stays unique.

    REQUIREMENT 1.2 fixes the name. The id is what a close targets, because two
    steps of one task can share a name when they share a provider.
    """
    name: str
    wid: str | None


class Tmux:
    """A private tmux server. Never touches the default server."""

    def __init__(self, socket: str, cwd: Path, parent_pid: int | None = None):
        self.socket, self.cwd = socket, cwd
        self.parent_pid = parent_pid or os.getpid()
        self.available = shutil.which("tmux") is not None
        self._started = False
        self._server_wait = 5.0         # an old watch ends its server about 1 s after its owner died
        self._start_lock = threading.Lock()

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        env = {**agents.runtime_env(), "PYTHONPATH": str(agents.PACKAGE_ROOT)}
        return subprocess.run(["tmux", "-L", self.socket, "-f", "/dev/null", *args], env=env, cwd=self.cwd,
                              capture_output=True, text=True, stdin=subprocess.DEVNULL)

    def open(self, name: str, argv: list[str]) -> "Window | None":
        """Open a detached window running `argv`. Returns its name and id, or None without tmux.

        The four reviews of one task call this at the same time (founder rule
        2026-11-16), so the first-window setup is guarded: two threads that both
        saw `_started` false would both run `new-session`, and the second fails.
        Two concurrent steps can carry the same name, because the name holds the
        provider and not the stage; the WINDOW ID is what stays unique.
        """
        if not self.available:
            return None
        with self._start_lock:
            if not self._started and not self._start_server():
                return None                 # the server under this name is not ours: the caller uses a direct child
        new_window = ("new-window", "-d", "-t", "jbi:", "-n", name, "-P", "-F", "#{window_id}", "--", *argv)
        result = self._run(*new_window)
        if result.returncode != 0:
            with self._start_lock:          # the server ended after its start: open it again, one time
                if self._run("has-session", "-t", "jbi").returncode != 0 and not self._start_server():
                    return None
            result = self._run(*new_window)
        if result.returncode != 0 or not result.stdout.strip():
            return None
        return Window(name, result.stdout.strip())

    def _start_server(self) -> bool:
        """Open the server of this process. A server that another process opened never gets our windows:
        its watch ends it when that process dies, and each session in it dies too (review, 2026-12-31)."""
        # The control window keeps the server open while the CLI lives, then ends the
        # server, so a CLI that dies without cleanup still leaves no tmux server behind.
        # It ends its own server by pid, because the next process can already have one with this name.
        watch = (f"while kill -0 {self.parent_pid} 2>/dev/null; do sleep 1; done; "
                 f"[ \"$(tmux -L {self.socket} display-message -p '#{{pid}}')\" = $PPID ] && "
                 f"rm -f {shlex.quote(str(self._socket_path()))}; kill -TERM $PPID")
        deadline = time.monotonic() + self._server_wait
        while True:
            made = self._run("new-session", "-d", "-s", "jbi", "-n", "control", "-x", "200", "-y", "50",
                             "--", "sh", "-c", watch)
            if made.returncode == 0:
                self._started = True
                return True
            if time.monotonic() >= deadline:
                self._server_wait = 0.0     # the next window asks once and does not wait again
                return False
            time.sleep(0.1)

    def window(self, name: str, argv: list[str]) -> str | None:
        """Open a window and return only its name, for a caller that names no window of its own."""
        opened = self.open(name, argv)
        return opened.name if opened else None

    def _socket_path(self) -> Path:
        return Path(os.environ.get("TMUX_TMPDIR", "/tmp")) / f"tmux-{os.getuid()}" / self.socket

    def _windows(self) -> dict[str, str]:
        """The live windows as `{window id: window name}`. Empty without tmux."""
        if not self.available:
            return {}
        result = self._run("list-windows", "-t", "jbi:", "-F", "#{window_id} #{window_name}")
        if result.returncode != 0:
            return {}
        found: dict[str, str] = {}
        for line in result.stdout.splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2:
                found[parts[0].strip()] = parts[1].strip()
        return found

    def close(self, window: "Window") -> bool:
        """Close `window` and PROVE it is gone (REQUIREMENT 1.5). True means gone.

        A request to close is not a close: the window is asked to close, then its id
        is read back from the server. A window that survives the wait is killed by
        id and read back again. The answer is what is true, never what was asked.
        """
        if not self.available or window.wid is None:
            return True
        for _attempt in (1, 2):
            if window.wid not in self._windows():
                return True
            self._run("kill-window", "-t", window.wid)
            if self._await_gone(window.wid, CLOSE_WAIT):
                return True
        return window.wid not in self._windows()

    def _await_gone(self, wid: str, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if wid not in self._windows():
                return True
            time.sleep(0.05)
        return wid not in self._windows()

    def kill_server(self) -> None:
        if self.available and self._started:        # never the server of another process under this name
            self._run("kill-server")
            self._socket_path().unlink(missing_ok=True)      # kill-server leaves the socket file behind
        self._started = False


@dataclass
class Session:
    sid: str
    task: str
    role: str
    status_path: Path
    window: str | None
    window_id: str | None = None
    direct: subprocess.Popen | None = None
    status: dict = field(default_factory=dict)
    finished: bool = False

    def read(self) -> dict:
        try:
            self.status = json.loads(self.status_path.read_text())
        except (OSError, ValueError):
            pass
        return self.status

    def done(self) -> bool:
        # Reclaim removes the status file (REQUIREMENT 1.6), so an ended step must
        # remember that it ended; a missing file is not a running step.
        return self.finished or self.read().get("ended") is not None


OPERATOR_FIELDS = ("owns", "reads", "services", "service_overrides", "goal", "done_criteria", "invariants",
                   "spec_details", "acceptance")


class TaskChanged(Exception):
    """The operator changed the task after its brief was written and before its session started."""


class TaskHalted(Exception):
    """A pause, a skip, a merge or a request came during a wait, so the session does not start."""


def _command_hash(command: object) -> str:
    return hashlib.sha256(str(command or "").encode("utf-8", "surrogateescape")).hexdigest()


def _acceptance_changed(task: dict) -> bool:
    """True when the acceptance command is not the one that passed. Without a hash (older JBI), an amendment counts."""
    if task.get("acceptance_hash"):
        return task["acceptance_hash"] != _command_hash(task.get("acceptance"))
    return any("acceptance" in (a.get("after") or {}) for a in task.get("amendments") or [])


class Supervisor:
    _briefed: dict[str, dict] = {}              # session id -> the operator fields that its brief holds
    _gate_paused: set[str] | frozenset = frozenset()    # tasks whose start a new status refused
    _keyed: dict[str, dict] = {}                # task -> the cache key of its implement stage, and what the key describes
    _stage_slots: dict[tuple[str, str], model_slots.ModelSlotLease] = {}     # (task, stage) -> the slot that the stage holds
    _model_wait_from: dict[str, float] = {}     # task -> when this process first saw it wait for a model

    def __init__(self, store: Store, hooks: Hooks, run_dir: Path, repo: Path | None = None, *,
                 parent_pid: int | None = None, use_tmux: bool = True,
                 ci_service: str = "ci-conductor", ci_adapter: ci_mod.CIAdapter | None = None,
                 tracking: Tracking | None = None):
        """`repo` pins the repository for tests. A real run reads `state.run.target`."""
        self.store, self.hooks = store, hooks
        self.run_dir, self._repo = Path(run_dir), Path(repo) if repo else None
        wt.know_repository(self._repo)
        self.parent_pid = parent_pid or os.getpid()
        self.tracking = tracking or Tracking(self.run_dir / "fleet.db")
        self.ci_service = ci_service
        self.ci_adapter = ci_adapter or ci_mod.CIAdapter()
        self.active_dispatch: dict[str, int] = {}
        run_id = store.read("/run/id")
        # The CI service learns this run's identity on every service call, so its
        # completion notices route to this run (and never to the caller's pane).
        self.ci_adapter.env = {
            "ILLM_SLOT": str(store.read("/config/ci_notice_slot") or f"jbi-{run_id or 'run'}"),
            "JBI_RUN_ID": str(run_id or ""),
        }
        notice_url = str(store.read("/config/ci_notice_url") or "").strip()
        if notice_url:
            self.ci_adapter.env["JBI_CI_NOTICE_URL"] = notice_url
        self.tmux = Tmux(f"jbi-{run_id}", self.run_dir, self.parent_pid)
        self.tmux.available = self.tmux.available and use_tmux
        self.groups = Groups()
        self.sessions: dict[str, Session] = {}
        self.recorded_pids: set[int] = set()
        self.identities: dict[str, dict[int, str]] = {}   # sid -> {pid: start time} at spawn
        self.branch: str = wt.MAIN
        # --base: what every task branch cuts from. --branch: where verified work lands.
        # Both are set once at start and never reassigned. They may differ; the landing
        # branch alone advances (fast_forward_main), the base stays pinned.
        self.base_branch: str = wt.MAIN
        self._lock = threading.RLock()
        self.cooldowns = models.ProviderCooldowns()
        saved_cooldowns = store.read("/config/cooldowns")
        if isinstance(saved_cooldowns, dict):
            self.cooldowns.restore(saved_cooldowns)
        self.cooldowns.restore_refused(store.read("/config/refused_lanes"))
        self._persisted_cooldowns_sig: str = ""
        self.model_slots = model_slots.ModelSlotPool()
        self._reserved_slots: dict[str, tuple[str, models.Choice, model_slots.ModelSlotLease]] = {}
        self._stage_slots = {}
        raw_pool = store.read("/config/provider_pool") or []
        self.provider_pool = models.ProviderPool(
            (item.get("provider"), item.get("model"))
            for item in raw_pool if isinstance(item, dict) and item.get("provider")
        ) if raw_pool else None
        self._task_cache = taskkey.WorkCache(self.run_dir, str(run_id or "run"))
        self._peer_monitor = peer_coordination.PeerFleetMonitor(self.run_dir.parent, self.run_dir, self.repo)
        self._peer_lease_logged: set[tuple[str, str, str]] = set()
        self._priority = fleet_priority.Reader(self.run_dir.parent.parent)       # the user's order of all runs
        self._landing_line = model_slots.ModelSlotPool(self.run_dir.parent.parent / "landing-line", caps_override={})
        self._scores: dict[str, int] = {}                        # task -> its place in the order of work, high first
        self._yielded: dict[str, tuple[float, float]] = {}       # task -> (seconds of yield, time of the last one)
        self._service_up_lock = threading.Lock()
        self._gate_retry_interval: float = 20.0
        self._gate_retry_backoffs: tuple[float, ...] = GATE_RETRY_BACKOFFS
        self._gate_release_after: float = GATE_RELEASE_AFTER_S
        self._gate_log_interval: float = GATE_LOG_INTERVAL_S
        self._gate_wait_logs: dict[str, tuple[str, float]] = {}
        self._gate_deferred: dict[str, str] = {}
        self._gate_reasons: dict[str, set[str]] = {}    # task in a GATE wait -> the other reasons that it told
        self._gate_paused: set[str] = set()
        self._wake = threading.Event()
        self._stopping: str | None = None
        self._stopped: bool = False
        saved_op_pause = store.read("/run/operator_pause")
        self._operator_paused: bool = bool(isinstance(saved_op_pause, dict) and saved_op_pause.get("paused"))
        self._paused_interrupting: set[str] = set()
        self._pause_stops: set[str] = set()     # tasks whose live session `task.pause` with `stop` ends now
        self._in_merge: set[str] = set()        # tasks from the start of their merge stage to the record of its result
        self._turns: dict[str, Any] = {}             # task -> the open lock file of its landing turn
        wt.OWED[(self.run_dir / "worktrees").resolve()] = store
        self._stage_position: dict[str, tuple[str, str | None]] = {}   # the last stage that each task passed
        self._model_switch_preempted: set[str] = set()
        self._suspended_targets: list[tuple[int, str, bool]] = []
        self._running: dict[str, threading.Thread] = {}
        self._waiting_for_lease: set[str] = set()
        self._lease_waits: dict[str, dict[str, str]] = {}   # waiting task -> {wanted path: holder}
        self._lease_keep_logged: dict[str, str] = {}        # task -> last logged kept-lease reason
        self._merge_done: dict[str, threading.Event] = {}
        self._merge_ok: dict[str, bool] = {}
        self._merge_notes: dict[str, list[str]] = {}
        # Tasks whose last stage failed on a worktree guard. A guard text holds file names that the agent
        # chose, so it is never a provider verdict (verify4-B LOW-1).
        self._guard_failed: set[str] = set()
        self._zero_work_reroute: set[str] = set()
        self._waves_done: set[int] = set()
        self._all_merged = False
        self._scheduler: threading.Thread | None = None
        self._handovers: dict[str, ci_mod.HandoverResult | None] = {}      # None: the push runs
        self._lane_keys: set[str] = set()       # keys of tasks with an earlier stage due, while a lane tests the old head
        self._lane_keys_read = 0.0
        self._withdrawn_read = 0.0
        self._handover_lock = threading.Lock()
        self.ci_poll_interval = 1.0
        self._base_conflict: set[str] = set()       # tasks that go from the merge step back to acceptance
        self.sibling_lease_poll_interval = 1.0
        self._ci_lock = threading.Lock()
        self.session_dispatches: dict[str, int] = {}
        # On-demand services (jbi.services). Validated at run start and reloaded on file change.
        self.services_config: services_mod.ServicesConfig | None = None
        self._loaded_services_config: services_mod.ServicesConfig | None = None
        self.services = services_mod.ServiceManager(self.run_dir, run_id=str(run_id or "run"),
                                                    record=self._record_gate_jobs)
        self._service_channels: dict[str, services_mod.ControlServer] = {}
        self.metrics = metrics_mod.RunMetrics(self.run_dir)
        self._last_gate_results: dict[str, dict[str, tuple[bool, str]]] = {}
        self._merge_retry_backoffs: tuple[float, ...] = MERGE_TRANSIENT_BACKOFFS
        self._folded_methodology: dict[str, bool] = {}
        self._shared_diff_cache: dict[tuple[str, str, str], str] = {}
        self._shared_diff_lock = threading.Lock()
        self._briefed, self._keyed = {}, {}
        self._conflict_resolver_attempts: dict[tuple[str, str], int] = {}

    _summarize_findings = staticmethod(_summarize_findings)

    def _additive_paths(self) -> tuple[str, ...]:
        """The shared-hub paths of the repo, and each file that two live tasks share to end a wait loop."""
        shared = self._shared_files()
        return (*self._configured_additive_paths(), *shared) if shared else self._configured_additive_paths()

    def _shared_files(self) -> list[str]:
        """Files from `_end_lease_loop` while both of their tasks are still open. A restart keeps the record."""
        try:
            rows = json.loads((self.run_dir / "shared-files.json").read_text())
        except (OSError, ValueError):
            return []
        closed = ("merged", "skipped", None)
        return sorted({row["path"] for row in rows
                       if all(self.store.read(f"/plan/tasks/{t}/status") not in closed for t in row["tasks"])})

    def _end_lease_loop(self, tid: str, holders: dict[str, str]) -> bool:
        """Tasks that wait for the files of each other wait for ever (2026-12-27: S04-FX1 and S04-FX3).
        The task that closes the loop shares the file. The later one to land merges both changes."""
        with self._lock:
            self._lease_waits[tid] = holders

            def leads_back(task: str, seen: set[str]) -> bool:
                return task == tid or (task not in seen and any(
                    leads_back(h, seen | {task}) for h in self._lease_waits.get(task, {}).values()))

            loop = {path: holder for path, holder in holders.items() if leads_back(holder, set())}
            # Share only a file that the share makes free. A holder of the whole directory still blocks it, and
            # the caller tried again at once, 10,000 times in 16 minutes (2026-12-29: PST-B2).
            additive = (*self._additive_paths(), *loop)
            held = [own for row in self.tracking.fleet()["leases"]
                    if row.get("released_at") is None and row.get("task_id") != tid for own in row.get("owns") or []]
            loop = {path: holder for path, holder in loop.items()
                    if not any(tracking_mod.paths_conflict(path, own, additive) for own in held)}
            if not loop:
                return False
            record = self.run_dir / "shared-files.json"
            try:
                rows = json.loads(record.read_text())
            except (OSError, ValueError):
                rows = []
            rows += [{"path": path, "tasks": [tid, holder]} for path, holder in loop.items()]
            temp = record.with_suffix(".tmp")
            temp.write_text(json.dumps(rows, indent=1))
            temp.replace(record)
            del self._lease_waits[tid]
        self.store.log("lease", f"{tid}: ends a wait loop; it shares "
                       + ", ".join(f"{path} with {holder}" for path, holder in loop.items()), task=tid)
        return True

    def _warn_policy(self, message: str) -> None:
        """Record one policy reload warning in run.db, or on stderr when no store exists."""
        store = getattr(self, "store", None)
        if store is not None and callable(getattr(store, "log", None)):
            store.log("policy", message)
        else:
            print(f"[jbi.policy] {message}", file=sys.stderr, flush=True)

    def _reload_services_config(self) -> services_mod.ServicesConfig | None:
        """Reload `.jbi/services.json` when changed on disk; leave manually injected configs alone."""
        loaded = getattr(self, "_loaded_services_config", None)
        current = getattr(self, "services_config", None)
        if current is not loaded:
            return current
        try:
            repo = self.repo
        except Exception:
            return current
        if repo is None:
            return current
        updated = services_mod.reload_config(repo, warn=getattr(self, "_warn_policy", None))
        if updated is not current:
            self.services_config = updated
            self._loaded_services_config = updated
            svc_mgr = getattr(self, "services", None)
            if updated is not None and svc_mgr is not None and hasattr(svc_mgr, "home_allow"):
                svc_mgr.home_allow = updated.home_allow
        return self.services_config

    def _reload_policies(self) -> None:
        """Ask the policy loader to refresh changed policy files on each scheduler pass."""
        warn = getattr(self, "_warn_policy", None)
        configured_additive = getattr(self, "_configured_additive_paths", None)
        if callable(configured_additive):
            configured_additive()
        reload_services = getattr(self, "_reload_services_config", None)
        if callable(reload_services):
            reload_services()
        try:
            repo = self.repo
        except Exception:
            repo = None
        if repo is not None:
            registry_tests.load(repo, warn=warn)
        models.catalog(warn=warn)
        slots = getattr(self, "model_slots", None)
        if slots is not None and callable(getattr(slots, "reload", None)):
            slots.reload(warn=warn)

    def _configured_additive_paths(self) -> tuple[str, ...]:
        """Return cached additive shared-hub paths from `<repo>/.jbi/additive-paths.json`."""
        try:
            repo = self.repo
        except Exception:
            return ()
        return tracking_mod.load_additive_paths(repo, warn=getattr(self, "_warn_policy", None))

    def _needs_llm_dry_run(self, task: dict) -> bool:
        """True when a task requires an LLM dry-run stage (UI/browser service or explicit opt-in)."""
        config = self.store.read("/config") or {}
        merged_task = dict(task or {})
        merged_task["services"] = self._task_services(task or {})
        return rigor.needs_llm_dry_run(merged_task, config=config)

    def _active_service_ports(self, tid: str, task: dict) -> tuple[int | tuple[str, int] | Path, ...]:
        """Collect active TCP ports or Unix sockets declared or running for `tid`."""
        endpoints: list[int | tuple[str, int] | Path] = []
        raw_ports = (task or {}).get("service_ports") or ()
        for item in raw_ports:
            if isinstance(item, int) and not isinstance(item, bool) and 0 < item < 65536:
                endpoints.append(item)
            elif (
                isinstance(item, (list, tuple))
                and len(item) == 2
                and isinstance(item[0], str)
                and isinstance(item[1], int)
                and not isinstance(item[1], bool)
                and 0 < item[1] < 65536
            ):
                endpoints.append((item[0], item[1]))
            elif isinstance(item, str) and item.strip():
                if item.strip().isdigit():
                    endpoints.append(int(item.strip()))
                else:
                    endpoints.append(Path(item.strip()))
        svc_mgr = getattr(self, "services", None)
        leases = getattr(svc_mgr, "leases", None) if svc_mgr is not None else None
        if isinstance(leases, dict):
            lease = leases.get(tid)
            running_map = getattr(lease, "running", None) if lease is not None else None
            if isinstance(running_map, dict):
                for r in running_map.values():
                    sock = getattr(r, "socket", None)
                    if isinstance(sock, Path):
                        endpoints.append(sock)
        return tuple(endpoints)

    @property
    def repo(self) -> Path:
        repo = self._repo or Path(self.store.read("/run/target"))
        wt.know_repository(repo)            # each caller gets the record, also before the first pin
        return repo

    # ---- sessions --------------------------------------------------------------------

    def _lane_window(self, name: str, log: Path) -> str | None:
        return self.tmux.window(name, ["tail", "-n", "+1", "-F", str(log)])

    # REQUIREMENT 1.2 and 1.3: the name is
    # `<dagName>-wave<n>-task<n>-<provider>`. The wave is the task's compiled wave
    # index and the task number is its ordinal in that wave; both count from 1.

    def _restore_handovers(self) -> None:
        """Recover queued work whose PR and exact head still match the task."""
        if not hasattr(self.tracking, "pending_ci"):
            return
        for tid, task in (self.store.read("/plan") or {}).get("tasks", {}).items():
            records = self.tracking.pending_ci(tid)
            if not records or task.get("commit") is None:
                continue
            matching = [r for r in records if r["head_sha"] == task["commit"]]
            if not matching:
                continue
            record = matching[-1]
            reply = record["service_reply"]
            bound = reply.get("bound") if isinstance(reply, dict) else None
            if not bound or bound.get("task") != tid or bound.get("head_sha") != record["head_sha"]:
                raise RuntimeError(f"task {tid} has no bound handover")
            if int(bound.get("pr_number", 0)) != record["pr_number"]:
                raise RuntimeError(f"task {tid} has a PR mismatch")
            if not isinstance(reply.get("job"), str) or not reply["job"].strip():
                raise RuntimeError(f"task {tid} has no direct CI job id")
            self._handovers[tid] = ci_mod.HandoverResult(
                task=tid, branch=task["branch"], pr_number=record["pr_number"],
                head_sha=record["head_sha"], reply=reply, base_commit=record["base_commit"])

    # ---- services --------------------------------------------------------------------

    def _record_gate_jobs(self, jobs: list[dict]) -> None:
        """Keep every live service GATE id in state, so a resume can stop it (resume 2.4)."""
        ids = [str(job["id"]) for job in jobs]
        self.store.commit("services.gate", Changes().set("gate_jobs", ids).set("service_jobs", jobs),
                          {"gate_jobs": len(ids)})

    def _service_catalog(self, tid: str) -> dict[str, dict]:
        """Per service of `tid`: its image, build context, address env names and feature flags."""
        cfg = self._services_for(tid)
        if cfg is None:
            return {}
        return {name: {"image": spec.image, "build_context": spec.build_context,
                       "env": [e for e, _t in spec.export],
                       "features": {k: v for k, v in spec.env if k.endswith("TG_FEATURES")}}
                for name, spec in cfg.services.items()}

    def load_services_config(self) -> None:
        """Read and validate `.jbi/services.json` and every task's `services` list. A bad file
        fails the run start loudly; it is never ignored."""
        config = services_mod.load_config(self.repo)
        tasks = (self.store.read("/plan") or {}).get("tasks") or {}
        for tid, task in tasks.items():
            names = (task or {}).get("services")
            if names and not (isinstance(names, list) and all(isinstance(n, str) and n for n in names)):
                raise services_mod.ServicesConfigError(f"task {tid!r} field 'services' must be a list of names")
            # A name that the file does not declare is a missing capability. The task pauses
            # with one request when it starts (row H); the rest of the run still starts.
            missing = services_mod.missing_capabilities(config, names or ())
            if missing:
                self.store.log("services", f"{tid}: capability missing: {', '.join(missing)}", task=tid)
            elif names:
                config.order(names)
        self.services_config = config
        self._loaded_services_config = config
        if config is not None:
            self.services.home_allow = config.home_allow
            self.store.log("run", f"Services: {', '.join(sorted(config.services))} "
                                  f"(idle TTL {config.idle_ttl_s:g}s)")

    def _grantable_services(self, tid: str, held: list[str], wanted: list[str]) -> list[str]:
        """The names of `wanted` that can run next to the services that the task holds."""
        grant: list[str] = []
        known = [n for n in held if n in self.services_config.services]
        for name in wanted:
            clash = services_mod.port_clash(self.services_config, [*known, *grant, name])
            if clash:
                self.store.log("services", f"{tid}: {name} is not granted: {clash[0]} and {clash[1]} use one port",
                               task=tid)
            else:
                grant.append(name)
        return grant

    def _task_services(self, task: dict) -> list[str]:
        return [str(n) for n in (task.get("services") or [])]

    def _services_for(self, tid: str) -> services_mod.ServicesConfig | None:
        """The services config of one task: the shared file, then the run's changes, then the task's."""
        reload_services = getattr(self, "_reload_services_config", None)
        if callable(reload_services):
            reload_services()
        if self.services_config is None or getattr(self, "store", None) is None:
            return self.services_config
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        # The run's defaults apply only to the services that this repository declares.
        shared = {name: change for name, change in (self.store.read("/config/service_overrides") or {}).items()
                  if name in self.services_config.services}
        return services_mod.with_overrides(self.services_config, shared, task.get("service_overrides"),
                                           node=str(task.get("node") or ""))

    def _open_service_channel(self, tid: str, worktree: Path, names: list[str]) -> tuple[str, str] | None:
        """One control socket per task. It grants only the services that the task lists."""
        if not names or self.services_config is None:
            return None
        with self._lock:
            channel = self._service_channels.get(tid)
            if channel is None:
                sock = Path(tempfile.mkdtemp(prefix="jbictl-", dir=str(self.services.socket_root))) / "ctl.sock"
                channel = services_mod.ControlServer(self.services, tid, sock, config=self._services_for(tid),
                                                     worktree=worktree, allowed=self._services_for(tid).order(names))
                self._service_channels[tid] = channel
            else:
                # A task.override of `services` takes effect here, at the next session.
                channel.config = self._services_for(tid)
                channel.allowed = set(channel.config.order(names))
        # The lease directory exists before the agent starts, so the path in its spec is fixed.
        return str(channel.path), str(self.services.pin(tid))

    @staticmethod
    def _unresolved_conflict_files(worktree: Path) -> list[str]:
        """Tracked files whose committed content still holds a git conflict block.

        `git grep` reads the files at HEAD and in the work tree, so the answer survives a
        restart and needs no stored flag. A block needs all three markers at line start."""
        if not (Path(worktree) / ".git").exists():
            return []
        try:
            # An agent can write the `.git` file, and the config that it names can hold a command.
            proc = subprocess.run(
                ["git", *wt.HOST_CONFIG, "-C", str(worktree), "grep", "-l", "-I", "-E", "^<<<<<<< "],
                env=wt.task_env(worktree), capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return []
        found = []
        for rel in (proc.stdout or "").splitlines():
            rel = rel.strip()
            try:
                if not wt.inside(worktree, Path(worktree) / rel):
                    continue
                text = (Path(worktree) / rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if re.search(r"^=======$", text, re.M) and re.search(r"^>>>>>>> ", text, re.M):
                found.append(rel)
        return found

    def _service_room(self, tid: str, names: list[str], *, rebuild: bool = False):
        """Room in GATE for the whole start. `up` itself reports a service that the config does not hold."""
        config = self._services_for(tid)
        if not hasattr(self.services, "room") or any(n not in config.services for n in names):
            return contextlib.nullcontext()
        return self.services.room(tid, names, config=config, rebuild=rebuild)

    def _start_task_services(self, tid: str, worktree: Path) -> str | None:
        """Start every service that `tid` lists, before an agent stage runs (row I).

        The source is the commit that the worktree is on now. A service that already runs
        stays up. The services start one by one in dependency order, so a failure names its
        service. Return None on success, else the name and the first line of the error.
        One timeline line names what started."""
        names = self._task_services(self.store.read(f"/plan/tasks/{tid}") or {})
        if not names or self.services_config is None:
            return None
        head = wt.head(worktree, "HEAD")
        before = set(self.services.running().get(tid) or ())
        failed: str | None = None
        lock = getattr(self, "_service_up_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            name = "services"
            try:
                with self._service_room(tid, names):
                    for name in self._services_for(tid).order(names):
                        if not head:
                            raise services_mod.ServiceError("the task worktree has no commit to build services from")
                        self.services.up(tid, [name], f"commit:{head}", config=self._services_for(tid), worktree=worktree)
            except (services_mod.ServiceError, services_mod.ServicesConfigError) as error:
                failed = f"{name}: {str(error).strip() or type(error).__name__}"
            if failed is not None and self._is_transient_gate_refusal(failed):
                # Roll back partially-started containers before sleeping so waiting tasks
                # never deadlock GATE CPUs or starve higher-priority CI trains.
                try:
                    self.services.end_task(tid)
                except Exception:
                    pass
        started = [n for n in self.services.running().get(tid) or () if n not in before]
        if started:
            self.store.log("services", f"{tid}: services up: {', '.join(started)}", task=tid)
        if failed is None:
            self._services_started(tid)
        return failed

    def _services_started(self, tid: str) -> None:
        """The wait for GATE ended, so the next one has the full time again."""
        if self.store.read(f"/plan/tasks/{tid}/gate_keeps_files"):
            self._task_update(tid, gate_keeps_files=None)

    def _gate_backoff(self, retry_index: int) -> float:
        """Return the wait before the next GATE capacity retry: 20 s, 40 s, 60 s, then 120 s.

        Tests that lower `_gate_retry_interval` without replacing `_gate_retry_backoffs`
        receive the same progression scaled from `_gate_retry_interval`."""
        backoffs = tuple(getattr(self, "_gate_retry_backoffs", GATE_RETRY_BACKOFFS))
        interval = float(getattr(self, "_gate_retry_interval", 20.0))
        if not backoffs:
            backoffs = (interval,)
        elif backoffs == GATE_RETRY_BACKOFFS and interval != 20.0:
            scale = interval / 20.0
            backoffs = tuple(step * scale for step in backoffs)
        return float(backoffs[min(max(retry_index, 0), len(backoffs) - 1)])

    def _gate_free(self) -> tuple[float, float] | None:
        """Read free memory (GB) and free CPUs from GATE, or None when GATE is unreadable."""
        gate = getattr(getattr(self, "services", None), "gate", None)
        if gate is None or not callable(getattr(gate, "free", None)):
            return None
        free = gate.free()
        if not (isinstance(free, tuple) and len(free) == 2
                and isinstance(free[0], (int, float)) and isinstance(free[1], (int, float))):
            return None
        return float(free[0]), float(free[1])

    def _task_service_needs(self, tid: str, task: dict) -> tuple[float, float]:
        """Return `(memory_gb, cpus)` required by the services of `tid` from `.jbi/services.json`."""
        names = self._task_services(task)
        config = self._services_for(tid)
        if not names or config is None:
            return 0.0, 0.0
        try:
            ordered = config.order(names)
        except services_mod.ServicesConfigError:
            return 0.0, 0.0
        specs = [config.services[n] for n in ordered]
        warm = getattr(getattr(self, "services", None), "_warm_pool", None)
        if isinstance(warm, dict):
            specs = [s for s in specs if not (services_mod._is_poolable(s) and warm.get(s.name))]
        return sum(s.memory_gb for s in specs), sum(s.cpus for s in specs)

    def _log_gate_wait(self, tid: str, detail: str, *, prefix: str = "waiting for GATE capacity",
                       periodic_only: bool = False) -> bool:
        """Log a GATE wait line only when the refusal text changes or 5 minutes passed."""
        reason = " ".join(str(detail or "").split())[:160]
        logs = self.__dict__.setdefault("_gate_wait_logs", {})
        interval = float(getattr(self, "_gate_log_interval", GATE_LOG_INTERVAL_S))
        now_m = time.monotonic()
        prev = logs.get(tid)
        if prev is not None:
            elapsed = now_m - prev[1]
            if periodic_only:
                if elapsed < interval:
                    return False
            elif prev[0] == reason and elapsed < interval:
                return False
        logs[tid] = (reason, now_m)
        self.__dict__.setdefault("_gate_reasons", {}).pop(tid, None)        # after this line another reason is news again
        self.store.log("services", f"{tid}: {prefix} ({reason})", task=tid)
        return True

    def _sleep_gate_backoff(self, tid: str, delay: float) -> float:
        """Sleep up to `delay` seconds between GATE retries; stop at once on run stop or task pause."""
        waited = 0.0
        while waited < delay and not self._stopping and not self._paused_before_agent(tid):
            step = min(0.25, delay - waited)
            time.sleep(step)
            waited += step
        return waited

    def _defer_for_gate_capacity(self, tid: str, stage_name: str | None, detail: str, worktree: Path) -> None:
        """Release services and claim after a prolonged GATE refusal while keeping the worktree and commits.

        A task whose work was in the merge stage keeps its files for GATE_KEEPS_FILES_S, counted from the first time
        here until its services start (2027-01-02: S04-F1b gave its files back, and R01-FX5 took them one second later)."""
        self._end_task_services(tid)
        head = (wt.head(worktree, "HEAD") if (worktree / ".git").exists()
                and wt.current_branch_or_none(worktree) == f"jbi/{tid}" else None)
        updates: dict[str, Any] = {"status": "ready", "resume_after": stage_name, "gate_wait": True}
        if head:
            updates["commit"] = head
        with self._lock:
            task = self.store.read(f"/plan/tasks/{tid}") or {}
            if self._halted(tid):               # a pause or a skip came during the stop of the services, and it stays
                del updates["status"], updates["gate_wait"]
            elif (task.get("stage") == "merge" or task.get("pr_number")) and not self._stopping and not self._operator_paused:
                updates["gate_keeps_files"] = task.get("gate_keeps_files") or time.time() + peer_coordination.GATE_KEEPS_FILES_S
            self._task_update(tid, **updates)
        released = self._release_paused_lease(tid, gate_wait=True, log=False)
        reason = " ".join(str(detail or "").split())[:160]
        self.__dict__.setdefault("_gate_wait_logs", {})[tid] = (reason, time.monotonic())
        self.__dict__.setdefault("_gate_reasons", {}).pop(tid, None)
        if released:
            why = reason if service_hold.is_hold(detail) else "waiting for GATE capacity"
            self.store.log(
                "services",
                f"{tid}: {why}; lease released, resumes after {stage_name or 'start'}",
                task=tid,
            )

    def _reserve_model_slot(self, tid: str, stage: rigor.Stage) -> None:
        """Take the model slot of the next agent stage BEFORE its services start.

        A task that waits for a slot holds no service. On 2026-12-26 one model served every run, and
        the waiting tasks held up to 14 GB of GATE memory each while CI waited for memory.
        `_agent_stage` takes the reserved slot. A task with no services waits there as before."""
        self._drop_reserved_slot(tid)
        if self.services_config is None or not self._task_services(self.store.read(f"/plan/tasks/{tid}") or {}):
            return
        told = False
        while not self._stopping and not self._paused_before_agent(tid):
            state = self.store.snapshot()[1]
            task = ((state.get("plan") or {}).get("tasks") or {}).get(tid) or {}
            candidates = models.ordered_candidates(
                state, stage.role, stage=stage.name, task=task, attempts=task.get("attempts", 0),
                pool=self.provider_pool, cooldowns=self.cooldowns,
            )
            if not candidates:
                return                      # `_agent_stage` reports a cascade with no healthy model
            acquired = self.model_slots.try_acquire_priority(
                [(c.provider, c.model) for c in candidates], task_id=tid,
                run_id=str((state.get("run") or {}).get("id") or ""), role=stage.role, score=self._score_of(tid),
            )
            if acquired is not None:
                self._reserved_slots[tid] = (stage.name, candidates[acquired[0]], acquired[1])
                return
            if not told:
                told = True
                self.store.log("services", f"{tid}: waits for a free model slot with no services up", task=tid)
                # The last stage is over. A task that still showed `verifying` here looked busy, and it held back
                # a restart of its wave for five hours (2026-12-26).
                if task.get("status") not in ("paused", "failed"):
                    self._task_update(tid, stage=stage.name, status=STAGE_STATUS.get(stage.role, "verifying"))
                self._end_task_services(tid)
            time.sleep(max(0.02, float(self._slot_poll_interval)))

    def _drop_reserved_slot(self, tid: str) -> None:
        reserved = getattr(self, "_reserved_slots", {}).pop(tid, None)
        if reserved is not None:
            reserved[2].release()

    def _own_code_stops_service(self, tid: str, worktree: Path, failed: str) -> bool:
        """True when a service process ended by itself at start and the branch of the task holds changes.

        A signal (rc 128 and more, a memory kill) and a refused start stay infrastructure faults
        (2026-12-25: the backend of I04-B6a ended with rc 1 four times and no agent could repair it)."""
        ended = re.search(r"exited before listening on port \d+ \(rc=(\d+)\)", failed)
        if not ended or not 0 < int(ended.group(1)) < 128:
            return False
        base = self._sync_base_branch()
        for ref in (f"origin/{base}", base):
            if ref and wt.git(worktree, "rev-parse", "-q", "--verify", f"{ref}^{{commit}}", check=False):
                return bool(wt.git(worktree, "diff", "--name-only", f"{ref}...HEAD", check=False).strip())
        return False

    def _review_method(self, tid: str, task: dict, worktree: Path, resume_after: str | None) -> list[str] | None:
        """Ask one fresh session why the review rounds do not converge. Return its first line for the findings.

        None means that the task stops here: a pause, a stop, or a provider that did not answer. The mark
        "due" stays then, so the next start asks again."""
        rounds = _review_rounds_that_failed(task.get("attempt_history") or [])
        evidence = _round_evidence(rounds, f"{self.run_dir / 'receipts'}/{tid}-<gate>-<attempt>.txt")
        started = time.time()       # an amendment after this can be unknown to the reviewer
        _ok, detail, model = self._agent_stage(task, rigor.METHOD_REVIEW, worktree, evidence)
        if (self._stopping in ("quit", "kill", "standdown") or self._is_task_interrupted_by_pause(tid)
                or tid in self._gate_paused):
            self._task_update(tid, resume_after=resume_after)
            return None
        if not detail.strip() or _SESSION_FAULT_RE.search(detail):
            self._defer_infra_fault(tid, resume_after, rigor.METHOD_REVIEW.name, _review_fault(detail), detail)
            return None
        # The brief of the implementer reads the whole review from `result`. The findings get only its first line:
        # their limits cut each review to 20 lines, and a long review would push out the findings themselves.
        result = [line.strip() for line in detail.splitlines() if line.strip()]
        lines = [f"{briefs.METHOD_REVIEW_PREFIX}{line}" for line in result[:1]]
        findings = [*lines, *(task.get("findings") or [])]
        # `attempt` marks the implement attempt that starts with no history of the earlier sessions.
        self._task_update(tid, method_review={"attempt": int(task.get("attempts") or 0), "model": model, "at": started,
                                              "rounds": len(rounds), "result": result}, findings=findings)
        self.store.log("task", f"{tid}: method review done; a fresh implementer starts", task=tid)
        return lines

    def _diagnosis_due(self, tid: str, reason: str, findings: list[str]) -> bool:
        """Send a stopped task to one diagnosis session before a person must answer (founder, 2026-12-25).

        False means that a person must answer: the diagnoses are used up, or the last one changed nothing."""
        doc = self.store.read(f"/plan/tasks/{tid}") or {}
        state = doc.get("diagnosis") or {}
        signature = re.sub(r"\d+", "<n>", re.sub(r"\b[0-9a-f]{7,40}\b", "<sha>", _signature_line(findings)))[:160]
        done = int(state.get("count") or 0)
        # 2026-12-28: D06-B4h had 11 diagnoses, because each answer started the count again. Nobody was asked
        # to split it. This total stays after an answer.
        if int(doc.get("diagnoses_total") or 0) >= rigor.DIAGNOSIS_LIFETIME_MAX:
            return False
        if state.get("ask") or done >= rigor.DIAGNOSIS_MAX or (done and signature and signature == state.get("signature")):
            return False
        self._task_update(tid, resume_after=None, findings=findings, diagnosis={
            "due": True, "count": done, "signature": signature, "reason": reason[:300]})
        with self._lock:                        # a pause, a skip or a park can come after the first read
            if self.store.read(f"/plan/tasks/{tid}/status") not in ("paused", "skipped", "merged"):
                self._task_update(tid, status="ready")
        self.store.log("task", f"{tid}: stopped ({reason[:160]}); a diagnosis runs before a person is asked", task=tid)
        self.wake()
        return True

    def _diagnose_open_requests(self) -> list[str]:
        """At the start of a run, send each open defect or ownership request to a diagnosis first."""
        moved = []
        for rid, request in (self.store.read("/requests") or {}).items():
            tid = request.get("task")
            doc = self.store.read(f"/plan/tasks/{tid}") or {}
            if (request.get("status") != "open" or request.get("kind") not in ("defect", "ownership_gap")
                    or doc.get("status") != "request"):
                continue
            body = [line for line in str(request.get("body") or "").splitlines() if line not in DEFECT_CHOICES.values()]
            findings = list(doc.get("findings") or []) or body
            if self._diagnosis_due(tid, str(request.get("reason") or "open request"), findings):
                self.store.commit("request.closed", Changes().set("requests", rid, {
                    **request, "status": "superseded", "closed_reason": "a diagnosis runs first"}), {"request": rid})
                self._task_update(tid, hold=None)
                moved.append(tid)
        return moved

    def _diagnose(self, tid: str, task: dict, worktree: Path) -> None:
        """Run the due diagnosis (including any open review findings) and act on it: retry with guidance and the missing files, or ask one question."""
        state = dict(task.get("diagnosis") or {})
        findings = list(task.get("findings") or [])
        # An attempt that ends before acceptance never ran these tests, so their red came only after the last
        # hard problem was closed (2026-12-28: D06-B4h, attempt 29).
        if not any("registry tests failed" in f for f in findings):
            clean, notes = self._run_registry_tests(tid, worktree, self._sync_base_branch())
            broken = _host_fault_of(notes)
            if broken:
                self._defer_infra_fault(tid, None, rigor.DIAGNOSIS.name, str(_infra_fault("acceptance", broken)), broken)
                return
            if not clean:
                findings = [*findings[:60], REGISTRY_ALSO_RED, *notes][:100]
        diag_findings = _diagnosis_findings(findings, task.get("open_review_findings"))
        _ok, detail, model = self._agent_stage(task, rigor.DIAGNOSIS, worktree,
                                               [f"Stop reason: {state.get('reason')}", *diag_findings])
        if (self._stopping in ("quit", "kill", "standdown") or self._is_task_interrupted_by_pause(tid)
                or tid in self._gate_paused):
            self._task_update(tid, resume_after=None)       # "due" stays, so the next start asks again
            return
        if not detail.strip() or _SESSION_FAULT_RE.search(detail):
            self._defer_infra_fault(tid, None, rigor.DIAGNOSIS.name, _review_fault(detail), detail)
            return
        state.update(due=False, count=int(state.get("count") or 0) + 1, model=model)
        self._task_update(tid, diagnoses_total=int(task.get("diagnoses_total") or 0) + 1)
        declared = self._declared_names(tid, task)
        detail = briefs.person_text(detail, declared, briefs.receipt_path(
            self.run_dir, tid, rigor.DIAGNOSIS.name, int(task.get("attempts") or 0)), passed=_ok)
        if briefs.needs_human_lines(detail, declared):
            self._task_update(tid, diagnosis=state)
            level = rigor.effective(task, self.store.read("/config") or {})[0]
            if self._input_case(tid, rigor.DIAGNOSIS, False, detail, level):
                return
        lines = [line.strip().lstrip("-* ").replace("**", "") for line in detail.splitlines() if line.strip()]
        guidance = [line for line in lines if re.match(r"GUIDANCE:\s*\S", line)][:20]
        if not guidance or not any(re.match(r"ACTION:\s*`?fix\b", line) for line in lines):
            self._task_update(tid, diagnosis={**state, "ask": True})
            asked = [line for line in lines if re.match(r"(?:QUESTION|CHOICE)\b.*:", line)] or lines[:10]
            self._open_request(tid, int(task.get("attempts") or 0), [*asked, *findings][:10],
                               reason=outlet.CHOICE_REASON)
            return
        wanted = [m.group(1).strip("` ") for line in lines if (m := re.match(r"OWNS\s*\[([^\]]+)\]", line))]
        exact = [p for p in wanted if p and not re.search(r"[*?{}\s]", p) and not p.endswith("/")]
        task_owns = list(task.get("owns") or [])
        task_reads = [str(p).strip() for p in (task.get("reads") or ()) if isinstance(p, str) and str(p).strip()]
        files, refused = _resolve_gap_files(worktree, exact, task_owns)
        refused += [p for p in wanted if p not in exact]
        later = self._created_by_other_tasks(tid, worktree, refused)
        refused = [p for p in refused if p not in later]
        created = [p for p in refused if not _is_protected_infra_path(p) and "*" not in p
                   and _is_new_file_path(Path(worktree).resolve(), p)]
        files, refused = [*files, *created], [p for p in refused if p not in created]
        reads_blocked = [p for p in files if task_reads and _candidate_hits_reads(p, task_owns, task_reads)]
        if reads_blocked:
            files = [p for p in files if p not in set(reads_blocked)]
            refused = [*refused, *reads_blocked]
        guidance += [f"GUIDANCE: do not create {p}: task {other} creates it. Leave it out." for p, other in later.items()]
        if refused:
            # The request shows ten lines. The task keeps every guidance line for the next attempt.
            self._task_update(tid, diagnosis={**state, "ask": True},
                              findings=[*(f"Diagnosis {g}" for g in guidance), *findings][:100])
            self._open_request(tid, int(task.get("attempts") or 0),
                               [f"JBI cannot add these paths by itself: {', '.join(refused[:10])}", *guidance, *findings][:10],
                               reason="the fix needs a path that JBI must not add by itself")
            return
        self._grant_diagnosed_services(tid, [m.group(1).strip("` ") for line in lines
                                             if (m := re.match(r"SERVICE\s*\[([^\]]+)\]", line))])
        self._add_diagnosed_features(tid, [m.group(1) for line in lines
                                           if (m := re.match(r"FEATURES\s*\[([^\]]+)\]", line))])
        granted, held = self._widen_unleased_or_collect_conflicts(tid, files)
        waits = "".join(f"; waits for {path}, which {holder} holds" for path, holder in held)
        self.store.log("task", f"{tid}: diagnosis {state['count']}/{rigor.DIAGNOSIS_MAX} by {model}: "
                       f"{len(guidance)} cause(s), {len(granted) + len(held)} file(s) added; retry{waits}", task=tid)
        with self._lock:
            # A wait here kept the files of the task for 86 minutes (2027-01-02). The task now owns the held
            # files in the plan only. Its thread ends and frees its lease, and the scheduler starts it when they are free.
            doc = self.store.read(f"/plan/tasks/{tid}") or {}
            values: dict[str, Any] = {"status": "ready", "paused_by": None, "paused_from": None, "hold": None, "gate_wait": None}
            if held:
                owns = tracking_mod.normalize_owns([*(doc.get("owns") or []), *(path for path, _ in held)])
                values.update(owns=owns, pruned_owns=[p for p in doc.get("pruned_owns") or [] if p not in owns])
            # A pause, a skip or a park that came during the diagnosis stays. One write holds all: the process can end after each.
            stopped = ({k: doc.get(k) for k in ("status", "paused_by", "paused_from", "hold")}
                       if doc.get("status") in ("paused", "skipped") else {})
            self._task_update(tid, **{**self._retry_values(tid, doc), **values, **stopped, "diagnosis": state, "findings": [
                *(f"Diagnosis {g}" for g in guidance), *_diagnosis_details(lines, guidance), *findings][:100]})
        self._parks_in_wait(tid)                # the task got an open input, so it stays parked with this guidance
        self.wake()

    def _grant_diagnosed_services(self, tid: str, wanted: list[str]) -> None:
        """Give the task each declared service that its diagnosis names. A service on the same port leaves.

        2026-12-26: S01-B6b asked a person for `ui-prod`, which the host declares on the port of `ui`."""
        if self.services_config is None:
            return
        held = self._task_services(self.store.read(f"/plan/tasks/{tid}") or {})
        names = list(held)
        for name in wanted:
            if name in self.services_config.services and name not in names:
                names = [n for n in names if not services_mod.port_clash(self.services_config, [name, n])] + [name]
        if names != held:
            self._task_update(tid, services=names)
            self.store.log("services", f"{tid}: a diagnosis changed the services: {', '.join(names)}", task=tid)

    def _add_diagnosed_features(self, tid: str, wanted: list[str]) -> None:
        """Add the feature flags that a diagnosis names to the services of this task. No flag is removed.

        2026-12-28: S03-B6b needed `w03` next to its own flag. JBI reads service settings on the host, so
        three attempts that edited `.jbi/services.json` changed nothing."""
        flags = [f for text in wanted for f in re.split(r"[,\s`]+", text) if re.fullmatch(r"[a-z][a-z0-9-]{1,30}", f)]
        config = self._services_for(tid) if flags else None
        if config is None:
            return
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        overrides = {name: dict(change) for name, change in (task.get("service_overrides") or {}).items()}
        for name, spec in config.services.items():
            for key, value in spec.env:
                if key.endswith("TG_FEATURES"):
                    merged = ",".join(dict.fromkeys([*(v for v in value.split(",") if v), *flags]))
                    if merged != value:
                        change = overrides.setdefault(name, {})
                        change["env"] = {**(change.get("env") or {}), key: merged}
        if overrides != (task.get("service_overrides") or {}):
            self._task_update(tid, service_overrides=overrides)
            self.store.log("services", f"{tid}: a diagnosis added the feature flags: {', '.join(flags)}", task=tid)

    def _created_by_other_tasks(self, tid: str, worktree: Path, paths: Iterable[str]) -> dict[str, str]:
        """Each absent path that another unmerged task `creates`, with the id of that task.

        2026-12-25: W05-B4 asked a person for test/w05/cases.json, and W05-B7 creates that file later."""
        makers = {str(p): other for other, doc in (self.store.read("/plan/tasks") or {}).items()
                  if other != tid and isinstance(doc, dict) and doc.get("status") not in ("merged", "skipped")
                  for p in doc.get("creates") or []}
        return {p: makers[p] for p in paths if p in makers and not (worktree / p).exists()}

    def _stage_fault(self, tid: str, role: str, detail: str, gates: dict | None) -> str | None:
        """`_infra_fault`, and the worktree that JBI could not repair: a flag of the host, never the text of an agent."""
        if tid in self.__dict__.get("_tree_faults", ()):
            self._tree_faults.discard(tid)
            return "worktree not repaired"
        return _infra_fault(role, detail, gates)

    def _defer_infra_fault(self, tid: str, resume_after: str | None, stage: str, fault: str, detail: str) -> None:
        """Retry a stage later, because the infrastructure failed and not the work (audit R5).

        The attempt count, the findings and the stage position stay. The delay doubles with each fault in a
        row. From INFRA_FAULT_LIMIT on, a request shows the fault; code answers it at the same time."""
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        faults = int(task.get("infra_faults") or 0) + 1
        delay = rigor.infra_retry_delay(faults)
        first = next((line.strip() for line in detail.splitlines() if line.strip()), "no detail")
        entry = {"at": now(), "stage": stage, "fault": fault, "detail": first[:300]}
        values = dict(infra_faults=faults, infra_retry_at=time.time() + delay, resume_after=resume_after,
                      infra_history=[*(task.get("infra_history") or []), entry][-20:])
        self.store.log("task", f"{tid}: infrastructure fault {faults} at {stage}: {fault}; retry in {delay:.0f}s; "
                       f"no attempt counted: {first[:200]}", task=tid)
        # A short wait keeps the files (2026-12-31: W05-B7c took the file of C01-B3b in a wait of 60 s).
        keeps = (delay <= peer_coordination.SHORT_RETRY_S and stage != "merge"
                 and not wt.merge_in_progress(self.run_dir / "worktrees" / tid))
        with self._lock:                # a pause or a stop of the run sets its mark first, then ends each claim
            if self._halted(tid):       # a pause or a skip of the task came first, and it stays
                self._task_update(tid, **values)
            elif faults < rigor.INFRA_FAULT_LIMIT:
                keeps = keeps and not self._stopping and not self._operator_paused
                self._task_update(tid, status="ready", **values,
                                  retry_keeps_files=values["infra_retry_at"] if keeps else None)
            else:
                self._task_update(tid, **values)
                self._post_request(tid, f"r-{tid}-infra-{faults}", f"{tid}: {fault} {faults} times in a row at {stage}",
                                   _clip_middle(detail), kind="infrastructure", reason=fault,
                                   options=["retry", "skip", "pause"])
                self._release_paused_lease(tid)

    def _retry_due_infra_requests(self) -> None:
        """Answer each infrastructure request whose delay has passed. No human is needed (audit R6).

        This is no operator retry: the counters stay, so the attempt and dispatch limits still hold."""
        tasks = self.store.read("/plan/tasks") or {}
        for rid, request in (self.store.read("/requests") or {}).items():
            tid = request.get("task")
            task = tasks.get(tid) or {}
            if (request.get("status") == "open" and request.get("kind") == "infrastructure"
                    and task.get("status") == "request" and time.time() >= float(request.get("auto_retry_at") or 0)):
                self.store.log("request", f"{rid}: the delay has passed; code retries {tid}", task=tid)
                self._task_update(tid, status="ready")

    def _post_request(self, tid: str, rid: str, title: str, body: str, *, kind: str, reason: str,
                      options: list[str]) -> None:
        """Open one request and set the task to wait on it. `kind` and `reason` tell why it exists."""
        requests, base, n = self.store.read("/requests") or {}, rid, 1
        while rid in requests:
            n += 1
            rid = f"{base}-{n}"
        doc = {"title": title[:300], "body": body, "options": options, "status": "open", "owner": "runtime",
               "task": tid, "kind": kind, "reason": reason[:300]}
        if kind == "infrastructure":
            doc["auto_retry_at"] = self.store.read(f"/plan/tasks/{tid}/infra_retry_at")
        self.store.commit("request.opened", Changes().set("requests", rid, doc), {"request": rid, "task": tid})
        self._task_update(tid, status="request")

    def _pause_for_environment(self, tid: str, title: str, body: str, *, retry: bool = False) -> None:
        """Pause `tid` with ONE request whose title names the environment problem (row H).
        No attempt is counted. A missing capability waits for a human, because a retry cannot add it.
        With `retry`, the environment can recover, so code retries after a delay."""
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        attempts = int(task.get("attempts", 0) or 0)
        values: dict[str, Any] = {"resume_after": None}
        if retry:
            faults = max(int(task.get("infra_faults") or 0) + 1, rigor.INFRA_FAULT_LIMIT)
            values.update(infra_faults=faults, infra_retry_at=time.time() + rigor.infra_retry_delay(faults))
        self._task_update(tid, **values)
        self._post_request(tid, f"r-{tid}-env-{attempts}", title, _clip_middle(body),
                           kind="infrastructure" if retry else "environment", reason=title,
                           options=["retry", "skip", "pause"])
        self.store.log("task", f"{tid} paused: {title[:300]}", task=tid)

    # ---- input that only a person can supply (founder, 2026-12-31) --------------------

    def _service_names(self, tid: str) -> tuple[set[str], set[str]]:
        """The names that the services of this task give to its acceptance command, and the names that only a service gets."""
        try:
            task = self.store.read(f"/plan/tasks/{tid}") or {}
            changed = task.get("service_overrides") or self.store.read("/config/service_overrides")
            config = self._services_for(tid) if changed else self.services_config
            names = services_mod.ServicesConfig.order(config, self._task_services(task)) if config else []
        except services_mod.ServicesConfigError:
            return set(), set()                 # the capability check reports it
        specs = [config.services[n] for n in names]
        keys = [n.upper().replace("-", "_") for n in names]
        return ({k for spec in specs for k, _ in getattr(spec, "export", ())} | {f"JBI_SVC_{k}_{end}" for k in keys for end in ("URI", "PORT")},
                {k for spec in specs for k, _ in getattr(spec, "env", ())})

    def _declared_names(self, tid: str, task: Mapping) -> set[str]:
        """Each variable name that JBI can store from the text of an agent."""
        return briefs.declared_names(task).union(*self._service_names(tid))

    @staticmethod
    def _open_input(task: Mapping) -> list[tuple[str, str]]:
        """Each name or act that the task still waits for, as (name, what a person must do).

        `needs_env` holds names only. A person or main must act for each one, and only an answer confirms it. JBI does not
        look for the variable in its own environment and gives no value to a command (main, 2026-12-31)."""
        confirmed = set(task.get("input_confirmed") or ())
        out = [(n, "a person or main must supply it for the live case, which main runs outside JBI")
               for n in dict.fromkeys(map(str, task.get("needs_env") or ()))]
        out += [(a["what"], a["how"]) for a in (task.get("needs_input") or {}).get("acts") or ()]
        attended = briefs.attended_sentence(task)
        if attended:
            out = [(n, how) for n, how in out if n != ATTENDED_ACT] + [(ATTENDED_ACT, f"the specification says: {attended}")]
        return [(n, how) for n, how in out if n not in confirmed]

    @staticmethod
    def _waits_for_input(task: Mapping) -> bool:
        """True for a parked task, also for one that a version with no `needs_input` field parked."""
        return bool(task.get("needs_input")) or (task.get("status") == "paused" and task.get("paused_by") == "needs-input")

    def input_refusal(self, tid: str) -> str | None:
        """Why a parked task cannot start now, or None. Only the input releases it, never a command."""
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        still = self._open_input(task) if self._waits_for_input(task) else []
        if not still or task.get("status") == "skipped":        # a retry of a skipped task parks it and asks again
            return None
        return (f"{tid} waits for input that only a person can supply: " + "; ".join(f"{n} ({how[:160]})" for n, how in still)
                + f". A command does not release it. {INPUT_RELEASE}")

    def amend_refusal(self, tid: str, fields: dict) -> str | None:
        """Why this change needs a confirmation, or None. It must not drop an input that nobody confirmed.

        The content of the task decides, not its park: a task that is blocked, ready, running or paused by a command
        can lose its input too, and then it starts (review of 270eced)."""
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        if task.get("status") == "merged":              # a skipped task can start again: `task.retry`
            return None
        after = {n for n, _ in self._open_input({**task, **fields})}
        dropped = [n for n, _ in self._open_input(task) if n not in after]
        return (f"{tid} needs {', '.join(dropped)} from a person, and this change drops it. Send confirmed_by, and founder_words or "
                "card, with the change.") if dropped else None

    def confirm_input(self, tid: str, proof: dict | None, *, confirms: bool, seen: tuple[str, str] | None = None) -> None:
        """Accept the answer to a needs-input request, or raise. Only `done` with a proof confirms the open names and acts.

        `seen` is the request and its revision that the person answered. A name that arrived later is not confirmed."""
        with self._lock:                        # an agent can ask for one more name at the same moment
            task = self.store.read(f"/plan/tasks/{tid}") or {}
            names = [n for n, _ in self._open_input(task)]
            if not confirms or not proof:
                raise ProtocolError("conflict", self.input_refusal(tid) or f"{tid}: answer `done` with a confirmation, or `skip`", task=tid)
            if seen:
                request = self.store.read(f"/requests/{seen[0]}") or {}
                asked = {n["name"] for n in request["needs"]} if request.get("needs") else set(names)
                if request.get("status") != "open" or outlet.revision(request) != seen[1] or not asked.issuperset(names):
                    raise ProtocolError("conflict", "The request changed after this question. Read it again.", request=seen[0])
            self._task_update(tid, input_confirmed=list(dict.fromkeys([*(task.get("input_confirmed") or ()), *names])))
            self.store.log("request", f"{tid}: {proof['by']} confirmed: {', '.join(names)}", task=tid)

    def _needs_env_preflight(self, tid: str, task: dict, **values: object) -> bool:
        """True when the task waits for no person. Otherwise it parks before a session starts: no attempt is
        counted, and one request names each value or act. Only an answer or a confirmed amendment releases it.

        2026-12-04: one task failed 5 times for six absent variables, and another for one absent key."""
        return not self._open_input(task) or not self._park_for_input(tid, **values)

    def _parks_in_wait(self, tid: str, state: dict | None = None) -> bool:
        """Park a task that got an open input after its thread began a wait. True when no work of it may start.

        The snapshot `state` only starts the park: `_park_for_input` decides on the present record."""
        doc = (self.store.read(f"/plan/tasks/{tid}") if state is None
               else ((state.get("plan") or {}).get("tasks") or {}).get(tid))
        return bool(tid) and not self._needs_env_preflight(tid, doc or {})

    def _park_for_input(self, tid: str, *, asked: Iterable[str] = (), acts: Iterable[dict] = (), **values: object) -> bool:
        """Stop the task until a person answers. The commit, the findings and the stage position stay.

        `asked` are the names and acts that this result asks for. An older confirmation of one of them is not sufficient.
        False means that nothing is open: a person answered after the caller read the task."""
        slow = self._change_park(tid, "park", asked=asked, acts=acts, values=lambda _task: values)
        if slow is not None:
            slow()
        return slow is not None

    def _change_park(self, tid: str, act: str, *, asked: Iterable[str] = (), acts: Iterable[dict] = (), only: tuple | None = None,
                     values: Callable[[dict], dict] = lambda _task: {}) -> Callable[[], None] | None:
        """The only code that writes `needs_input` or takes a task out of a park.

        `act` is park, pause, skip, resume, retry, answer or release (by the scheduler). `only` names the pause that a resume
        of the run ends (`_pause_of`): a later pause or skip stays. Under the run lock it reads the
        present task, decides, and writes the status and the open input together, so no act loses what another act wrote.
        It returns the slow work (service stop, lease). Do that work after the lock. None means: nothing to do."""
        asked = set(asked)
        with self._lock:
            task = self.store.read(f"/plan/tasks/{tid}") or {}
            status, by, old = task.get("status"), task.get("paused_by"), task.get("needs_input") or {}
            if only is not None and self._pause_of(task) != only:
                return None
            ended, new = status in ("skipped", "merged"), dict(values(task))
            parked = bool(asked or acts) or self._waits_for_input(task)
            if asked:
                known = {"needs_env": list(dict.fromkeys([*map(str, task.get("needs_env") or ()),
                                                          *(n for n in asked if briefs.ENV_NAME.fullmatch(n))])),
                         "input_confirmed": [n for n in task.get("input_confirmed") or () if n not in asked]}
                new = known if ended else {**new, **known}      # a skipped task takes no other value of a late result
            park = {"acts": list({a["what"]: a for a in [*(old.get("acts") or ()), *acts]}.values()), "since": old.get("since") or now()}
            still = self._open_input({**task, **new, "needs_input": park})
            parked = parked or act == "park" and bool(still)
            if (act == "park" and not still or act == "release" and (status, by) != ("paused", "needs-input")
                    or act == "answer" and not (parked and status == "paused")):
                return None
            if act == "park" and ended:                         # a park must not open it again; a later retry asks
                if status == "skipped" and parked:
                    self._task_update(tid, **new, needs_input=park)
                return lambda: None
            refusal = self.input_refusal(tid) if act in ("resume", "retry") else None
            if refusal:
                raise ProtocolError("conflict", refusal, task=tid)
            if act == "skip":                                   # `needs_input` stays for a later retry
                self._task_update(tid, **new, status="skipped", **({"needs_input": task.get("needs_input")} if parked else {}))
                self._block_dependents(tid)                     # it writes from the plan that it reads
            elif act == "pause":
                first = task.get("paused_from") if status == "paused" else None     # a second pause hides no merge
                self._task_update(tid, **{"paused_from": first or status, **new, "status": "paused", "paused_by": "user"},
                                  **({"needs_input": park} if parked else {}))
            elif act == "park" or parked and still:
                names = ", ".join(n for n, _ in still)
                if act not in ("release", "answer") or not old or task.get("hold") != f"needs input: {names}":    # else a write on each pass
                    ordered = status == "paused" and sent_pause(by)         # an order to pause stays an order to pause
                    self._task_update(tid, **{**new, "status": "paused", "needs_input": park, "hold": f"needs input: {names}",
                                              "paused_by": by if ordered else "needs-input"})
                    self.store.log("task", f"{tid} parked: a person must supply {names}; no session starts until then", task=tid)
            elif act == "answer" and status == "paused" and sent_pause(by):
                self._task_update(tid, needs_input=None, hold=None)         # the ordered pause stays
                self._close_stale_requests(tid, "no input is open")
            else:
                tasks = self.store.read("/plan/tasks") or {}
                ready = all((tasks.get(d) or {}).get("status") == waves.DONE for d in task.get("deps") or [])
                reviews = ready and (task.get("paused_from") == "awaiting_review" or bool(task.get("awaiting_review_commit")))
                goes = "ready" if ready else "blocked"
                goes = (("awaiting_review" if status == "awaiting_review" else "ready") if act == "retry"
                        else "awaiting_review" if reviews else goes)
                self._task_update(tid, **new, status=goes, paused_by=None, paused_from=None, hold=None, gate_wait=None,
                                  **({"needs_input": None} if parked else {}))
                if act == "release":
                    self.store.log("task", f"{tid}: no input is open; it continues from {str(task.get('commit') or 'the base')[:12]}", task=tid)
                if act != "retry" and reviews and (self.repo / ".git").exists():
                    return lambda: self._ensure_awaiting_review_lease(tid, self.store.read(f"/plan/tasks/{tid}") or task)
                return lambda: None
            if act != "skip" and parked:
                self._sync_input_request(tid)

        def slow() -> None:
            if act == "pause":
                self._release_paused_lease(tid)
            self._end_idle_task_services(tid)
            if act != "pause":
                self._release_paused_lease(tid, include_skipped=act == "skip")
        return slow

    @staticmethod
    def _pause_of(task: Mapping) -> tuple:
        """The pause that holds a task now. Each `task.pause` writes a new record, so a second pause is not equal."""
        return task.get("status"), task.get("paused_by"), task.get("pause_record")

    def amended(self, tid: str) -> None:
        """An amendment can close an input or add one: the hold text and the request of a parked task follow it."""
        slow = self._change_park(tid, "answer")
        if slow is not None:
            slow()

    def _person_steps(self, task: Mapping, still: list[tuple[str, str]]) -> list[str]:
        """What the person must do and where, in at most three short lines. JBI writes them from fields, not from agent text."""
        names = [n for n, _ in still if briefs.ENV_NAME.fullmatch(n)]
        acts = [n for n, _ in still if n not in names]
        supply, consent = briefs.supply_list(task)
        live = bool(names) or bool({ATTENDED_ACT, briefs.CREDENTIAL_ACT} & set(acts))
        what = (", ".join(names) if 0 < len(names) < 4 else supply or (f"the {len(names)} variables in Details" if names else
                "the credential that the receipt names" if briefs.CREDENTIAL_ACT in acts else ""))
        steps = [f"Prepare for main: {what}."] if live and what else []
        if briefs.CONSENT_ACT in acts or (live and consent):
            steps.append("Do the consent step" + (" when main asks for it." if live else "."))
        rest = [n for n in acts if n not in (ATTENDED_ACT, briefs.CREDENTIAL_ACT, briefs.CONSENT_ACT)]
        if rest:
            steps.append(f"Do this: {', '.join(rest)}. Details names the receipt.")
        steps.append("Main runs the live case outside JBI. Confirm below after it passes." if live else "Then confirm below.")
        return steps if len(steps) < 4 else [*steps[:2], "Do the other steps in Details. Then confirm below."]

    def _sync_input_request(self, tid: str) -> None:
        """Keep ONE open request that names each value or act of a parked task."""
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        still = self._open_input(task)
        requests = self.store.read("/requests") or {}
        rid = next((r for r, q in requests.items() if q.get("task") == tid and q.get("status") == "open"
                    and q.get("kind") == "needs-input"), None)
        rid = rid or f"r-{tid}-input-{1 + sum(q.get('task') == tid and q.get('kind') == 'needs-input' for q in requests.values())}"
        names = ", ".join(n for n, _ in still)
        values = [n for n, _ in still if briefs.ENV_NAME.fullmatch(n)] or list(map(str, task.get("needs_env") or ()))
        says = briefs.supply_sentences(task)
        needs = ", ".join(values) or ("what these sentences of the specification name" if says
                                     else "each value, account or consent that the specification or the receipt names")
        details = "\n".join([*(f"{n}: {how}" for n, how in still),
                          *(["The specification says what a person must supply:", *(f"- {line}" for line in says)] if says else []), LIVE_RUN.format(needs=needs),
                          f"Attempts so far: {int(task.get('attempts') or 0)}. Kept commit: {str(task.get('commit') or 'none')[:12]}. "
                          "No session of this task runs until the answer. The other tasks continue.", INPUT_RELEASE])
        doc = {"title": f"{tid} needs input from a person: {names}"[:300], "body": "\n".join(self._person_steps(task, still)), "details": details,
               "options": ["skip"], "status": "open", "owner": "runtime", "task": tid, "kind": "needs-input",
               "needs": [{"name": n, "how": how} for n, how in still],
               "reason": f"needs input: {names}"[:300]}
        if still and requests.get(rid) != doc:
            self.store.commit("request.opened", Changes().set("requests", rid, doc), {"request": rid, "task": tid})

    def _reconcile_needs_env(self, plan: dict, later: list | None = None) -> None:
        """Park each task that is due and waits for a person, and release each parked task with nothing open.

        `later` gets the slow work of a caller that holds the run lock."""
        tasks, work = plan.get("tasks") or {}, []
        for tid, doc in tasks.items():
            if not isinstance(doc, dict):
                continue
            act = "release" if doc.get("status") == "paused" and doc.get("paused_by") == "needs-input" else None
            if doc.get("status") in ("ready", "blocked", "waiting-model") and self._open_input(doc) and all(
                    (tasks.get(d) or {}).get("status") == "merged" for d in doc.get("deps") or []):
                thread = self._running.get(tid)
                act = "park" if thread is None or not thread.is_alive() else None
            work.append(self._change_park(tid, act) if act else None)
        work = [w for w in work if w is not None]
        if later is not None:
            later.extend(work)
            return
        for slow in work:
            slow()

    def _input_case(self, tid: str, stage: rigor.Stage, ok: bool, detail: str, level: str) -> bool:
        """True when the result of this stage asks for input that only a person can supply. The task is then parked."""
        acceptance = stage.role == "acceptance"
        if acceptance and detail.startswith(registry_tests.NEAR_FAILED):
            return False                        # the text of an older suite asks for nothing
        if ok or (stage.role not in ("implement", "acceptance") and stage.name != rigor.DIAGNOSIS.name):
            return False                        # a line counts only in a FAIL receipt
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        # The words of the agent stay in its receipt: they can hold a value.
        asked = briefs.absent_credentials(detail, task) if acceptance else briefs.needs_human_lines(detail, self._declared_names(tid, task))
        exported = self._service_names(tid)[0] if asked else set()
        asked = [n for n in asked if n not in exported]
        if not asked:
            return False
        said = re.search(r"Receipt: (\S.*)", detail)
        receipt = said.group(1) if said else task.get("receipt") or "none"
        names = [n for n in asked if briefs.ENV_NAME.fullmatch(n)]
        acts = [{"what": n, "how": f"a person must do this. Read the receipt: {receipt}"
                 + (". For an environment variable, add its name with task.amend needs_env" if n == briefs.CREDENTIAL_ACT else "")}
                for n in asked if n not in names]
        findings = _summarize_findings(detail)
        history = [*(task.get("attempt_history") or []), {"stage": stage.name, "findings": findings, "needs_input": True}]
        counted = stage.name != rigor.DIAGNOSIS.name
        self._park_for_input(
            tid, asked=asked, acts=acts, findings=findings,
            # The kept commit goes to the acceptance command. Without that stage, only a new attempt can prove it.
            resume_after="implement" if self._has_acceptance(level) else None,
            **({"attempts": int(task.get("attempts") or 0) + 1, "attempt_history": history[-20:]} if counted else {}))
        return True

    def _ask_for_unnamed_credential(self, tid: str, stage: str) -> bool:
        """Ask a person after two failures at one stage of a task that needs a real credential. JBI asks this one time.

        2026-12-04: a task said in other words each time that the values were absent. No rule for the words sees that."""
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        answered = {UNKNOWN_ACT, ATTENDED_ACT, briefs.CREDENTIAL_ACT, *map(str, task.get("needs_env") or ())}
        if answered & set(task.get("input_confirmed") or ()) or not briefs.needs_real_credential(task):
            return False                        # after such an answer, a failure is a failure of the code
        self._park_for_input(tid, resume_after=None, acts=[{"what": UNKNOWN_ACT, "how": (
            f"the task failed two times at {stage} with no progress, and its specification says that it needs a real credential. "
            "Read the receipt. Name each absent variable with task.amend needs_env. If the acceptance command needs a value, "
            "main runs that case outside JBI and amends the acceptance. Then confirm that the check is done. "
            f"Receipt: {task.get('receipt') or 'none'}")}])
        return True

    @staticmethod
    def _has_acceptance(level: str) -> bool:
        return any(stage.role == "acceptance" for stage in rigor.pipeline(level))

    def _capability_preflight(self, tid: str) -> bool:
        """True when every listed service has an entry in `.jbi/services.json`. Otherwise the task
        pauses with one request "capability missing: <name>" and no attempt is counted."""
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        if not self._needs_env_preflight(tid, task):
            return False
        names = self._task_services(task)
        missing = services_mod.missing_capabilities(self.services_config, names)
        if not missing:
            return self._unlisted_service_preflight(tid, task)
        where = (f"{services_mod.SERVICES_FILE} is absent" if self.services_config is None
                 else f"{services_mod.SERVICES_FILE} declares {', '.join(sorted(self.services_config.services))}")
        self._pause_for_environment(tid, f"capability missing: {', '.join(missing)}",
                                    f"The task lists services {', '.join(names)}, but {where}. Add the entry "
                                    "or change the task's services list, then retry.")
        return False

    def _unlisted_service_preflight(self, tid: str, task: dict) -> bool:
        """The run-time half of dag-lint L016 (row H, 2026-11-30). When the acceptance command or a
        test file the task names reads a variable that a service exports, and the task does not list
        that service, acceptance cannot pass: pause once with "capability missing: <service>" and
        count no attempt. This reads files at the base tip, never failure output, so a test title or
        a code frame that mentions a variable can never trigger it. A lint error never stops a task."""
        from . import dag_lint
        try:
            tree = dag_lint.Tree(self.repo, self.store.read("/bootstrap/base_branch") or self.base_branch)
            found = dag_lint.unlisted_services(task, tree, tree.exports())
        except Exception as error:                      # a lint defect must never strand a task
            self.store.log("services", f"{tid}: service check did not run: {type(error).__name__}", task=tid)
            return True
        if not found:
            return True
        services = sorted({f.message.split("service '", 1)[1].split("'", 1)[0] for f in found})
        self._pause_for_environment(tid, f"capability missing: {', '.join(services)}",
                                    "\n".join(f.line() for f in found[:10]) + "\nAdd the service to the "
                                    "task's services list (task.override), then retry.")
        return False

    def _end_task_services(self, tid: str) -> None:
        """Stop every service lease of `tid` and close its channel. Never raises."""
        try:
            stopped = self.services.end_task(tid)
            if stopped:
                self.store.log("services", f"{tid}: services down: {', '.join(stopped)}", task=tid)
        except Exception as error:
            self.store.log("services", f"{tid}: service stop failed: {error}", task=tid)
        with self._lock:
            channel = self._service_channels.pop(tid, None)
        if channel is not None:
            channel.close()
            shutil.rmtree(channel.path.parent, ignore_errors=True)

    @staticmethod
    def _slug(text: str, fallback: str = "dag") -> str:
        words = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
        return words or fallback

    def dag_name(self) -> str:
        """The plan's name, lowercased with hyphens. `dag` when the plan names none."""
        name = self.store.read("/plan/prd/name") or self.store.read("/run/name") or "dag"
        return self._slug(name)

    def placement(self, task: str) -> tuple[int, int]:
        """(wave, task ordinal within that wave), both 1-based. (1, 1) for no plan task."""
        plan = self.store.read("/plan") or {}
        task_doc = (plan.get("tasks") or {}).get(task) or {}
        waves_of_plan = plan.get("waves") or []
        wave = int(task_doc.get("wave") or 1)
        group = waves_of_plan[wave - 1] if 0 < wave <= len(waves_of_plan) else []
        return wave, (list(group).index(task) + 1 if task in group else 1)

    def window_name(self, task: str, provider: str) -> str:
        """The window name for one step of `task` on `provider` (REQUIREMENT 1.2)."""
        wave, ordinal = self.placement(task)
        return f"{self.dag_name()}-wave{wave}-task{ordinal}-{self._slug(provider, 'none')}"

    def _task_lease(self, task_id: str, cwd: Path | None = None) -> dict:
        """Register the task before agent execution. Return its one live lease."""
        with self._lock:
            task = self.store.read(f"/plan/tasks/{task_id}") or {}
            worktree = cwd or self.run_dir / "worktrees" / task_id
            owns = list(task.get("owns") or [])
            if task_id == "bootstrap":
                owns = ["*"]
            existing = self.tracking.get_task(task_id)
            base = (existing or {}).get("base_commit")
            if existing is None:
                base = wt.head(self.repo, self.store.read("/bootstrap/base_branch") or self.base_branch)
            if base is None:
                raise ValueError(f"task {task_id} needs a base commit")
            branch = f"jbi/{task_id}"
            self.tracking.ensure_task(task_id=task_id, title=str(task.get("title") or task_id),
                                      goal=str(task.get("goal") or ""), owns=owns, branch=branch,
                                      worktree=worktree, base_commit=base, node=self.dag_name())
            for lease in self.tracking.fleet()["leases"]:
                if lease["task_id"] == task_id and lease["released_at"] is None:
                    return lease
            current_task = self.tracking.get_task(task_id)
            if current_task is not None and current_task["state"] not in ("created", "abandoned", "merged"):
                self.tracking.mark_task_state(task_id, "abandoned")
            session_id = _bounded_id("s", self.dag_name(), task_id)
            grant = self.tracking.dispatch(task_id, session_id=session_id, owns=owns,
                                           branch=branch, worktree=worktree,
                                           additive=self._additive_paths())
            return grant["lease"]

    def _stage_dispatch(self, sid: str, task_id: str, cwd: Path, model: str,
                        brief: Path | None = None, attempt: int = 0, provider: str = "") -> dict:
        """Renew a dispatch. Only a prior dispatch in this same task supplies history."""
        with self._lock:
            lease = self._task_lease(task_id, cwd)
            stage_key = re.sub(r"-\d+$", "", sid)
            # The history key names the provider: a cross-provider failover starts a fresh
            # transcript, because one provider's content blocks never replay into another's.
            history_key = f"h-{lease['session_id']}-{stage_key}-{provider}"
            if len(history_key) > 64:
                digest = hashlib.sha256(
                    f"{lease['session_id']}\0{stage_key}\0{provider}".encode()).hexdigest()
                history_key = f"h-{digest[:32]}-{lease['task_id'][-12:]}-{stage_key[-12:]}"
            self.tracking.start_history_session(history_key, node=self.dag_name())
            is_implement = stage_key == "implement" or stage_key.endswith("-implement")
            method = self.store.read(f"/plan/tasks/{task_id}/method_review")
            fresh = isinstance(method, dict) and method.get("attempt") == attempt
            history = self.tracking.session_history(history_key) if (attempt > 0 and is_implement and not fresh) else []
            digest = hashlib.sha256(brief.read_bytes()).hexdigest() if brief else None
            continuation = bool(history)
            role_label = stage_key.removeprefix(f"s-{task_id}-") if stage_key.startswith(f"s-{task_id}-") else stage_key
            dispatch = self.tracking.renew_dispatch(task_id, model=model, brief_digest=digest,
                                                    continuation=continuation,
                                                    role=role_label or None,
                                                    provider=provider or None)
            self.active_dispatch[sid] = dispatch["dispatch_id"]
            return {**dispatch, "continuation": continuation,
                    "history": history, "history_session_id": history_key,
                    "session_id": lease["session_id"]}

    def _store_lite_spec(self, task_id: str, role: str, cwd: Path, model: str, attempt: int,
                         brief: Path, receipt: Path, base: Path, timeout_sec: float, *,
                         provider: str = "") -> Path:
        dispatch = self._stage_dispatch(f"s-{task_id}-{role}-{attempt + 1}", task_id, cwd, model, brief,
                                        attempt=attempt, provider=provider)
        with self._lock:
            task = self.store.read(f"/plan/tasks/{task_id}") or {}
            owns = self._task_lease(task_id, cwd)["owns"]
            briefed = self._briefed.get(f"s-{task_id}-{role}-{attempt + 1}")
            if briefed not in (None, self._operator_fields(task_id)):       # the spec says what the brief says
                task, owns = {**task, **briefed}, tracking_mod.normalize_owns(briefed.get("owns") or [])
        writes = role in ("implement", "bootstrap")    # a reviewer reads; four of them share one worktree
        raw_max_turns = int(rigor.task_timeouts(task)["max_turns"])
        max_turns = (raw_max_turns if role == "implement" else min(raw_max_turns, 16)) if raw_max_turns > 0 else 0
        is_local = str(model or "").startswith("anthropic-local-")
        eff_timeout = float(timeout_sec) if (timeout_sec is not None and float(timeout_sec) > 0) else 0.0
        spec = {"tracking": str(self.tracking.path), "workdir": str(cwd), "model": model,
                "task_id": task_id, "role": role, "owns": owns if writes else [],
                "check_sections": role != "bootstrap", "session_id": dispatch["session_id"],
                "history_session_id": dispatch["history_session_id"],
                "dispatch_id": dispatch["dispatch_id"], "continuation": dispatch["continuation"],
                "receipt": str(receipt), "checkpoint": str(base / "checkpoint.json"),
                "timeout_sec": eff_timeout, "max_turns": max_turns,
                "max_output_tokens": 65536,
                "effort": rigor.effort_for(role, task=task, attempts=attempt, model=model), "brief": brief.read_text(encoding="utf-8"),
                "repo_context": json.dumps(self.store.read("/plan/prd") or {}, sort_keys=True),
                "frozen_contracts": json.dumps(task.get("contracts") or [], sort_keys=True),
                "usage_path": str(base / "usage.json")}
        if own := wt.task_git(cwd):
            spec["git_record"] = [str(p) for p in own]          # the session is a new process: it has no pin
        if provider:
            spec["provider"] = provider
        if small := rigor.rewrite_model(provider, model):
            spec["rewrite_model"] = small
        task_reads = [str(p).strip() for p in (task.get("reads") or ()) if isinstance(p, str) and str(p).strip()]
        if task_reads:
            spec["reads"] = task_reads
        if role == "implement" and (cwd / ".git").exists():
            branch = self._sync_base_branch(rigor.effective(task, self.store.read("/config") or {})[0])
            # The implementer's own session runs the host rules on its receipt, against this commit.
            spec["quality_base"] = wt.head(cwd, f"origin/{branch}") or wt.head(cwd, branch)
        if str(task.get("acceptance") or "").strip():
            # The agent fence lets this exact command run its interpreter script files (row G).
            spec["acceptance"] = str(task["acceptance"])
        if self.services_config is not None and self.services_config.home_allow:
            spec["home_allow"] = list(self.services_config.home_allow)
        channel = self._open_service_channel(task_id, cwd, self._task_services(task))
        if channel is not None:
            # The services that JBI started before the stage (row I) are in this lease. The fence
            # prelude exports their env (JBI_SVC_* and each export map) from the lease manifest.
            spec["services_channel"], spec["services_dir"] = channel
        base.mkdir(parents=True, exist_ok=True)
        path = base / "spec.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        return path

    def run_session(self, task: str, role: str, cmd: list[str], cwd: Path, provider: str,
                    model: str, attempt: int, *, timeout_sec: float = 0.0,
                    idle_timeout_sec: float = 0.0) -> Session:
        """Start one agent under the shim, wait until it ends, then reclaim its window.

        REQUIREMENT 1.1 to 1.6: the step owns a window of its own, named by
        `window_name`. The window is closed and its process tree and temp files are
        reclaimed before this call returns; the close is verified, not requested.
        Only the stage receipt survives.
        """
        sid = f"s-{task}-{role}-{attempt + 1}"
        base = self.run_dir / "sessions" / sid
        base.parent.mkdir(parents=True, exist_ok=True)
        spec = {"cmd": cmd, "cwd": str(cwd), "provider": provider, "env": agents.extra_env(provider),
                "parent_pid": self.parent_pid, "parent_start": process_start(self.parent_pid),
                "nofile": open_files.before(),
                # The name has this process: after a kill, the shim of the old process still writes its own end.
                "status": f"{base}.{os.getpid()}.status.json", "log": f"{base}.log"}
        lite_usage_path = base / "usage.json"
        if provider != "simulator":
            if cmd[:3] != [sys.executable, "-m", "claude_mux_lite"] or len(cmd) != 4:
                raise ValueError("a neutral agent needs its claude_mux_lite spec path")
            # The shim maps stored credentials to its inherited environment. None enters this spec.
            spec["env"] = {"PYTHONPATH": str(agents.PACKAGE_ROOT)}
        if timeout_sec > 0:
            spec["timeout_sec"] = float(timeout_sec)
        if idle_timeout_sec > 0:
            spec["idle_timeout_sec"] = float(idle_timeout_sec)
        Path(f"{base}.spec.json").write_text(json.dumps(spec))
        argv = [sys.executable, "-m", "jbi.shim", f"{base}.spec.json"]
        session = Session(sid, task, role, Path(spec["status"]), None, None)
        with self._lock:            # `task.override` and `task.amend` write under this lock
            briefed = self._briefed.pop(sid, None)
            # `_refuse_start` parks after the lock: a park ends services, and that can take seconds.
            if briefed is not None and (self._stopped_in_wait(task) or self._open_input(self.store.read(f"/plan/tasks/{task}") or {})):
                raise TaskHalted(sid)
            if briefed not in (None, self._operator_fields(task)):
                raise TaskChanged(sid)
            keyed = self._keyed.get(task)
            if keyed and briefed not in (None, keyed["fields"]):
                keyed.update(fields=briefed, key=self._taskkey(*keyed["args"]))     # the store equals the brief here
            self.sessions[sid] = session        # live from here: a later message waits for the agent in its inbox
        try:
            opened = self.tmux.open(self.window_name(task, provider), argv)
            window = opened.name if opened else None
            session.window, session.window_id = window, opened.wid if opened else None
            if window is None:
                session.direct = subprocess.Popen(argv, cwd=self.run_dir, start_new_session=True,
                                                  env={**agents.runtime_env(), **agents.extra_env("simulator")},
                                                  stdin=subprocess.DEVNULL)
        except BaseException:
            session.finished = True             # nothing started
            raise
        self.store.commit("session.status", Changes().set("sessions", sid, {
            "task": task, "role": role, "provider": provider, "model": model,
            "window": window, "window_id": session.window_id,
            "status": "running", "started": now(),
            "note": None if window else "tmux is missing; the shim runs as a direct child"}),
            {"session": sid, "task": task})
        ident: dict[int, str] = {}
        last_beat = time.monotonic()
        try:
            while not session.done():
                if self._stopping in ("quit", "kill", "standdown") or self._is_task_interrupted_by_pause(task):
                    break
                self._record(session)
                if provider != "simulator" and (time.monotonic() - last_beat) >= 15.0:
                    last_beat = time.monotonic()
                    self.store.commit("telemetry.sample",
                                      Changes().set("sessions", sid, "heartbeat", now()),
                                      {"session": sid, "task": task, "heartbeat": True})
                time.sleep(0.1)
            self._record(session)
            if lite_usage_path.is_file():
                try:
                    session.status.update(json.loads(lite_usage_path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    pass
            log_path = Path(f"{base}.log")
            if log_path.is_file():
                try:
                    from . import providers as _providers
                    raw_log = log_path.read_text(encoding="utf-8", errors="replace").strip()
                    cleaned_log = _clean_stderr_excerpt(raw_log, max_chars=2000)
                    if cleaned_log:
                        session.status["stderr_excerpt"] = _providers.redact(cleaned_log)
                except OSError:
                    pass
        finally:
            with self._lock:
                ident = self.identities.pop(sid, {})        # an ended session leaves the kill set
            session.finished = True
            try:
                self._end_session(session)
            except Exception:
                pass
            try:
                self._record_lite_usage(sid, session)
            except Exception:
                pass
            try:
                self._sync_fleet_session(session)
            except Exception:
                pass
            self._reclaim_window(session)
            self._stop_tree(ident)
            if session.direct is not None:
                try:
                    session.direct.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    session.direct.kill()
                    session.direct.wait(timeout=5)
            self._remove_session_files(base)
            if provider != "simulator" and base.parent.name == "sessions" and base.is_dir():
                shutil.rmtree(base, ignore_errors=True)
        return session

    def _reclaim_window(self, session: Session) -> None:
        """Close the step's window and prove it is gone (REQUIREMENT 1.5)."""
        if session.window_id is None:
            return
        if not self.tmux.close(Window(session.window or "", session.window_id)):
            self.store.log("session", f"{session.task}/{session.role}: window {session.window_id} "
                                      f"did not close within {CLOSE_WAIT:.0f}s", task=session.task)

    def _stop_tree(self, ident: dict[int, str]) -> None:
        """Stop every process recorded for the step, group first (REQUIREMENT 1.5)."""
        for pid, start in ident.items():
            self._verified_signal(pid, start, signal.SIGTERM, group=True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and any(alive(pid, start) for pid, start in ident.items()):
            time.sleep(0.05)
        for pid, start in ident.items():
            self._verified_signal(pid, start, signal.SIGKILL, group=True)
            self._verified_signal(pid, start, signal.SIGKILL, group=False)

    @staticmethod
    def _parse_partial_usage_from_log(log_path: Path) -> dict[str, int]:
        """Extract any partial token usage from a session stdout/stderr log file."""
        if not log_path.is_file():
            return {}
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {}
        usage_obj = agents.Usage()
        raw_in = 0
        raw_out = 0
        raw_cr = 0
        raw_cw = 0
        found_raw = False
        for line in text.splitlines():
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                ev = json.loads(s)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            kind = ev.get("type")
            if kind == "result":
                agents.parse_usage("claude", s, usage_obj)
                continue
            if kind == "turn.completed":
                agents.parse_usage("codex", s, usage_obj)
                continue
            # Also handle partial/streaming assistant/message_delta/usage objects or flat usage JSON
            data = ev.get("usage") or ev.get("stats")
            if not isinstance(data, dict):
                msg = ev.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("usage"), dict):
                    data = msg["usage"]
                elif any(k in ev for k in ("input_tokens", "output_tokens", "tokens_in", "tokens_out")):
                    data = ev
            if isinstance(data, dict):
                in_v = data.get("input_tokens") if data.get("input_tokens") is not None else data.get("tokens_in")
                out_v = data.get("output_tokens") if data.get("output_tokens") is not None else data.get("tokens_out")
                cr_v = data.get("cache_read_input_tokens") if data.get("cache_read_input_tokens") is not None else (
                    data.get("cache_read") if data.get("cache_read") is not None else data.get("cached_input_tokens")
                )
                cw_v = data.get("cache_creation_input_tokens") if data.get("cache_creation_input_tokens") is not None else data.get("cache_write")
                if any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (in_v, out_v, cr_v, cw_v)):
                    found_raw = True
                    if isinstance(in_v, (int, float)) and not isinstance(in_v, bool):
                        raw_in += int(in_v)
                    if isinstance(out_v, (int, float)) and not isinstance(out_v, bool):
                        raw_out += int(out_v)
                    if isinstance(cr_v, (int, float)) and not isinstance(cr_v, bool):
                        raw_cr += int(cr_v)
                    if isinstance(cw_v, (int, float)) and not isinstance(cw_v, bool):
                        raw_cw += int(cw_v)
        parsed = usage_obj.as_dict() or {}
        out: dict[str, int] = {}
        if parsed.get("tokens_in") is not None:
            out["input_tokens"] = int(parsed["tokens_in"])
        elif found_raw and raw_in:
            out["input_tokens"] = raw_in
        if parsed.get("tokens_out") is not None:
            out["output_tokens"] = int(parsed["tokens_out"])
        elif found_raw and raw_out:
            out["output_tokens"] = raw_out
        if parsed.get("cache_read") is not None:
            out["cache_read"] = int(parsed["cache_read"])
        elif found_raw and raw_cr:
            out["cache_read"] = raw_cr
        if parsed.get("cache_write") is not None:
            out["cache_write"] = int(parsed["cache_write"])
        elif found_raw and raw_cw:
            out["cache_write"] = raw_cw
        return out

    def _extract_partial_usage(self, sid: str, session: Session | None = None) -> dict[str, Any]:
        """Collect token usage from usage.json, session.status, or the session log file."""
        base = self.run_dir / "sessions" / sid
        usage_path = base / "usage.json"
        if usage_path.is_file():
            try:
                loaded = json.loads(usage_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return loaded
            except (OSError, ValueError):
                pass
        if session is not None and isinstance(session.status, dict):
            st_usage = session.status.get("usage")
            if isinstance(st_usage, dict):
                mapped: dict[str, Any] = {}
                in_v = st_usage.get("input_tokens") if st_usage.get("input_tokens") is not None else st_usage.get("tokens_in")
                out_v = st_usage.get("output_tokens") if st_usage.get("output_tokens") is not None else st_usage.get("tokens_out")
                cr_v = st_usage.get("cache_read") if st_usage.get("cache_read") is not None else st_usage.get("cache_read_input_tokens")
                cw_v = st_usage.get("cache_write") if st_usage.get("cache_write") is not None else st_usage.get("cache_creation_input_tokens")
                if in_v is not None:
                    mapped["input_tokens"] = int(in_v)
                if out_v is not None:
                    mapped["output_tokens"] = int(out_v)
                if cr_v is not None:
                    mapped["cache_read"] = int(cr_v)
                if cw_v is not None:
                    mapped["cache_write"] = int(cw_v)
                if mapped:
                    return mapped
        return self._parse_partial_usage_from_log(Path(f"{base}.log"))

    def _record_lite_usage(self, sid: str, session: Session | None = None) -> None:
        did = self.active_dispatch.pop(sid, None)
        if did is None:
            return
        usage = self._extract_partial_usage(sid, session)
        has_tokens = any(
            usage.get(k) is not None
            for k in ("input_tokens", "output_tokens", "cache_read", "cache_write")
        )
        if has_tokens:
            self.tracking.record_cost(
                did,
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                cache_read=usage.get("cache_read"),
                cache_write=usage.get("cache_write"),
            )
        code = usage.get("exit_code") if "exit_code" in usage else (session.status.get("exit_code") if session else None)
        t_name = session.task if session else None
        if (self._stopping in ("quit", "kill", "standdown") or self._is_task_interrupted_by_pause(t_name)) and code != 0:
            phase = "interrupted"
        else:
            phase = "passed" if code == 0 else "failed"
        self.tracking.finish_dispatch(did, verdict=phase)
        target = session or self.sessions.get(sid)
        if target and usage and isinstance((self.store.read("/sessions") or {}).get(sid), dict):
            self.store.commit("session.status", Changes().set("sessions", sid, "usage", usage),
                              {"session": sid, "task": target.task})

    def _sync_fleet_session(self, session: Session) -> None:
        """Update the task's fleet.db session row so finished/failed agents never stay 'busy'."""
        lease = next((row for row in self.tracking.fleet()["leases"]
                      if row["task_id"] == session.task and row["released_at"] is None), None)
        if lease is None:
            return
        code = session.status.get("exit_code")
        target_status = "idle" if code == 0 else "failed"
        self.tracking.mark_session_status(lease["session_id"], target_status)

    def _session_backed(self, sid: str) -> bool:
        """True only when `sid` maps to a live, non-finished session owned by this supervisor."""
        with self._lock:
            sess = self.sessions.get(sid)
            ident = dict(self.identities.get(sid, {}))
        if sess is None or sess.finished:
            return False
        if sess.read().get("ended") is not None:
            return False
        if sess.direct is not None and sess.direct.poll() is not None:
            return False
        if ident and not any(alive(pid, start) for pid, start in ident.items()):
            return False
        return True

    def reconcile_sessions(self) -> list[str]:
        """Mark any store session stuck as 'running' with no live backing as 'lost'."""
        recorded = self.store.read("/sessions") or {}
        lost: list[str] = []
        changes = Changes()
        for sid, entry in recorded.items():
            if not isinstance(entry, dict) or entry.get("status") != "running":
                continue
            if not self._session_backed(sid):
                changes.replace("sessions", sid, "status", "lost")
                lost.append(sid)
        if changes:
            self.store.commit("session.status", changes, {"reconciled": lost})
        return lost

    @staticmethod
    def _remove_session_files(base: Path) -> None:
        """Drop the step's scratch files (REQUIREMENT 1.6). The receipt is not here: it lives in `receipts/`."""
        for suffix in (".spec.json", f".{os.getpid()}.status.json", ".log"):
            Path(f"{base}{suffix}").unlink(missing_ok=True)
        for file_name in ("spec.json", "checkpoint.json"):
            (base / file_name).unlink(missing_ok=True)

    def _record(self, session: Session) -> None:
        ident = self.identities.setdefault(session.sid, {})
        for key, start_key in (("pid", "start"), ("shim_pid", "shim_start")):
            pid = session.status.get(key)
            if pid and pid not in ident:
                start = session.status.get(start_key) or process_start(pid)
                if start:
                    ident[pid] = start
                    self.recorded_pids.add(pid)

    @staticmethod
    def _verified_signal(pid: int, start: str, sig: int, group: bool) -> None:
        """Signal `pid` (or its group) only when it still is the process recorded at spawn."""
        if not pid or pid in (os.getpid(), os.getpgrp()) or process_start(pid) != start:
            return
        try:
            (os.killpg if group else os.kill)(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def _end_session(self, session: Session) -> None:
        status, usage = session.status, session.status.get("usage") or {}
        changes = (Changes().replace("sessions", session.sid, "status",
                                     "ended" if status.get("exit_code") == 0 else "failed")
                   .set("sessions", session.sid, "exit_code", status.get("exit_code")))
        totals = self.store.read("/telemetry")
        for key in ("tokens_in", "tokens_out"):
            if usage.get(key) is not None:
                changes.replace("telemetry", key, (totals.get(key) or 0) + usage[key])
        if usage.get("cost_usd") is not None:
            changes.replace("telemetry", "cost_usd", (totals.get("cost_usd") or 0.0) + usage["cost_usd"])
        changes.replace("telemetry", "samples", totals.get("samples", 0) + 1)
        self.store.commit("telemetry.sample", changes, {"session": session.sid, "task": session.task})

    # ---- bootstrap -------------------------------------------------------------------

    def start_bootstrap(self) -> None:
        threading.Thread(target=self._bootstrap_safe, name="jbi-bootstrap", daemon=True).start()

    def retry_bootstrap(self) -> None:
        """Run bootstrap again in the same target, after a failure."""
        self.store.commit("bootstrap.status", Changes().replace("bootstrap", "status", "running")
                          .replace("bootstrap", "detail", "retrying"))
        self.start_bootstrap()

    def _bootstrap_safe(self) -> None:
        try:
            self._bootstrap()
        except Exception as error:              # never leave bootstrap "running"
            detail = f"{type(error).__name__}: {error}"
            try:
                self.store.commit("bootstrap.status", Changes().replace("bootstrap", "status", "failed")
                                  .replace("bootstrap", "detail", detail[:2000]))
            finally:
                try:
                    self.hooks.bootstrap_finished(False, detail, None)
                except Exception:
                    pass

    def _bootstrap(self) -> None:
        from . import bootstrap
        state = self.store.snapshot()[1]
        current = wt.init_repo(self.repo)
        # A named --base or --branch was stored at start. Bootstrap runs on whatever
        # branch the repository is on, but it must never overwrite that stored choice
        # with the repository's current branch.
        self.branch = self.store.read("/bootstrap/branch") or current
        self.base_branch = self.store.read("/bootstrap/base_branch") or self.branch
        if wt.missing_branch(self.repo, self.base_branch):
            raise wt.GitError(f"base branch {self.base_branch!r} does not exist in {self.repo}; "
                              "every task branch would cut from nothing")
        if wt.missing_branch(self.repo, self.branch) and wt.ensure_branch(self.repo, self.branch,
                                                                          self.base_branch):
            self.store.log("bootstrap", f"created branch {self.branch} from base {self.base_branch}",
                           etype="bootstrap.status")
        self.store.commit("bootstrap.status", Changes()
                          .set("bootstrap", "branch", self.branch)
                          .set("bootstrap", "base_branch", self.base_branch))
        task = {"id": "bootstrap", "title": "Bootstrap", "goal": "configure the target repository",
                "owns": ["*"], "acceptance": "build and lint exit 0"}
        base = wt.head(self.repo, self.branch)
        if base is None:
            wt.git(self.repo, "commit", "--allow-empty", "-m", "Initialize the repository base")
        self._task_lease("bootstrap", self.repo)
        if wt.git(self.repo, "symbolic-ref", "-q", "--short", "HEAD", check=False) != "jbi/bootstrap":
            if wt.head(self.repo, "jbi/bootstrap") is None:
                # Cut jbi/bootstrap at the named base, never at HEAD: the lease
                # records base_branch as the base the bootstrap work sits on.
                wt.git(self.repo, "checkout", "-q", "-b", "jbi/bootstrap", self.base_branch)
            else:
                wt.git(self.repo, "checkout", "-q", "jbi/bootstrap")
        brief, receipt = briefs.write(self.run_dir, task=task, role="bootstrap", stage="bootstrap", attempt=0)
        brief.write_text(bootstrap.render_brief(state, receipt), encoding="utf-8")
        try:
            choice = models.select(state, "implement")
            job = agents.AgentJob(choice.provider, choice.model, "bootstrap", "bootstrap", self.repo, brief, receipt)
            if choice.provider != "simulator":
                path = self._store_lite_spec("bootstrap", "bootstrap", self.repo, choice.model, 0, brief, receipt,
                                             self.run_dir / "sessions" / "s-bootstrap-bootstrap-1", 1800,
                                             provider=choice.provider)
                job = agents.AgentJob(**{**job.__dict__, "spec_path": path})
            self.run_session("bootstrap", "bootstrap", agents.command(job), self.repo, choice.provider,
                             choice.model, 0)
            ok, detail = bootstrap.check(self.repo, parent_pid=self.parent_pid, groups=self.groups,
                                         home_allow=self.services_config.home_allow if self.services_config else None)
            sha = wt.commit_all(self.repo, "Bootstrap the repository") or wt.head(self.repo)
            self.store.commit("bootstrap.status", Changes().replace("bootstrap", "detail", detail)
                              .replace("bootstrap", "commit", sha))
        finally:
            lease = next((row for row in self.tracking.fleet()["leases"]
                          if row["task_id"] == "bootstrap" and row["released_at"] is None), None)
            if lease is not None:
                head = wt.head(self.repo, "jbi/bootstrap")
                if head:
                    self.tracking.record_commit("bootstrap", head)
                self.tracking.release("bootstrap", reason="abandon", abandon=True, repository=self.repo)
        self.hooks.bootstrap_finished(ok, detail, sha)

    # ---- the scheduler ---------------------------------------------------------------

    def _refresh_base_from_origin(self) -> None:
        """Fast-forward the local base from origin before any worktree is cut.

        A stale base cuts every task branch from yesterday's commit. A failed fetch
        keeps the current base: an offline host still starts, and a rewritten origin
        never moves this host's branch."""
        before = wt.head(self.repo, self.base_branch)
        fetched = wt.fetch_branch(self.repo, self.base_branch, update_local=True)
        if fetched is None:
            self.store.log("run", f"could not refresh base {self.base_branch} from origin; "
                                  "the run starts from the local base")
        elif fetched != before:
            self.store.log("run", f"base {self.base_branch} fast-forwarded to {fetched[:10]}")
        elif before:
            self.store.log("run", f"origin holds no fast-forward for {self.base_branch}; "
                                  "the run starts from the local base")

    def _preflight_models(self) -> None:
        """Probe every provider the run's named models depend on before dispatch (H1).

        A provider whose probe fails loses its account now, so the first task never
        burns an attempt discovering a dead lane. A cascade, pin, or preference model
        the provider no longer lists cools for the whole run: a retired model never
        starts an agent. A stored mark of an earlier preflight goes when the provider
        lists the model now; a mark with another reason stays."""
        state = self.store.snapshot()[1]
        wanted: dict[str, set[str]] = {}
        cfg = state.get("config") or {}
        for entry in cfg.get("provider_cascade") or []:
            if isinstance(entry, dict) and entry.get("provider") and entry.get("model"):
                wanted.setdefault(str(entry["provider"]).strip().lower(), set()).add(str(entry["model"]))
        rc = cfg.get("role_cascades")
        if isinstance(rc, dict):
            for entries in rc.values():
                if isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, dict) and entry.get("provider") and entry.get("model"):
                            wanted.setdefault(str(entry["provider"]).strip().lower(), set()).add(str(entry["model"]))
        for task in ((state.get("plan") or {}).get("tasks") or {}).values():
            override = task.get("override") or {}
            pin = override.get("pin")
            if isinstance(pin, dict) and pin.get("provider") and pin.get("model"):
                wanted.setdefault(str(pin["provider"]).strip().lower(), set()).add(str(pin["model"]))
            for want in override.get("prefer") or []:
                if isinstance(want, dict) and want.get("provider") and want.get("model"):
                    wanted.setdefault(str(want["provider"]).strip().lower(), set()).add(str(want["model"]))
        # A reviewer provider runs only when its account is enabled (seeding and
        # resume enable it), so only an enabled one needs the preflight probe.
        accounts = state.get("accounts") or {}
        for provider, model in models.reviewer_overrides().values():
            if (accounts.get(provider) or {}).get("enabled"):
                wanted.setdefault(provider, set()).add(model)
        retired = {lane: mark["reason"] for lane, mark in self.cooldowns.snapshot().items() if mark["retired"]}
        # A stored mark is checked again also when no cascade names its model now.
        for lane, reason in retired.items():
            provider, _, model = lane.partition("/")
            if reason == models.NOT_LISTED and (accounts.get(provider) or {}).get("enabled"):
                wanted.setdefault(provider, set()).add(model)
        for provider, named in wanted.items():
            if provider not in providers.catalog()["providers"]:
                continue
            result = providers.probe(provider)
            if result.status in ("failed", "missing"):
                account = self.store.read(f"/accounts/{provider}") or providers.blank_account(provider)
                account.update(status=result.status, detail=result.detail)
                self.store.commit("account.status", Changes().set("accounts", provider, account),
                                  {"provider": provider})
                if result.status == "failed" and account.get("enabled"):
                    self.cooldowns.mark(
                        provider,
                        exhaustion_mod.AUTH_REPROBE_COOLDOWN_S,
                        exhausted=False,
                        reason=result.detail,
                        scope="provider",
                        reprobe=True,
                    )
                self.store.log("account", f"preflight: {provider} probe failed, the account is "
                                          f"disabled until a probe passes: {result.detail}")
                continue
            live = set(result.models or ())
            for model in sorted(named):
                lane = f"{provider}/{model}"
                if model in live and retired.get(lane) == models.NOT_LISTED:
                    self.cooldowns.clear([lane])
                    if not self.cooldowns.cooling(lane):         # an operator pause on the lane stays
                        self.store.log("cascade", f"preflight: {lane} is in the provider's live model "
                                                  "list now; the stored mark is removed")
                elif retired.get(lane, models.NOT_LISTED) != models.NOT_LISTED:
                    continue                                     # keep the first reason of the mark
                elif live and model not in live and not str(model).startswith("anthropic-local-"):
                    self.cooldowns.mark(lane, math.inf, reason=models.NOT_LISTED, scope="lane")
                    self.store.log("cascade", f"preflight: {lane} is not in the provider's live "
                                              "model list; the lane cools for the whole run")
        self._persist_cooldowns()

    def _persist_cooldowns(self) -> None:
        """Persist active cooldowns/exhaustions into `/config/cooldowns` so restarts remember reset times."""
        snap = self.cooldowns.snapshot()
        sig_payload = {
            k: (
                v.get("until_epoch"),
                v.get("exhausted"),
                v.get("retired"),
                v.get("scheduled"),
                v.get("reason"),
                v.get("scope"),
                v.get("reprobe"),
            )
            for k, v in snap.items()
        }
        refused = self.cooldowns.refused()
        sig = json.dumps([sig_payload, refused], sort_keys=True)
        if sig == getattr(self, "_persisted_cooldowns_sig", ""):
            return
        try:
            changes = Changes().set("config", "cooldowns", snap)
            if refused or self.store.read("/config/refused_lanes"):
                changes.set("config", "refused_lanes", refused)
            self.store.commit("run.config", changes, {})
            self._persisted_cooldowns_sig = sig
        except Exception:
            pass

    def _implement_ahead_enabled(self, config: dict | None = None) -> bool:
        cfg = config if isinstance(config, dict) else (self.store.read("/config") or {})
        return cfg.get("implement_ahead") is not False

    def _review_stages_for_task(
        self, task: dict, level: str, *, worktree: Path | None = None
    ) -> list[rigor.Stage]:
        """Return the LLM review-gate stages required by `task` at rigor `level`."""
        stages: list[rigor.Stage] = []
        base_branch = self._sync_base_branch(level)
        touches_t2 = (
            self._task_touches_tier2(worktree, task, base_branch)
            if (worktree is not None and (worktree / ".git").exists())
            else False
        )
        parallel_names = {
            s.name for s in rigor.parallel_gate_stages(level, task=task, touches_tier2=touches_t2)
        }
        for st in rigor.pipeline(level):
            if st.role not in ("review", "security", "verify"):
                continue
            if st.name == rigor.DRY_RUN_STAGE and not self._needs_llm_dry_run(task):
                continue
            if level in ("high", "xhigh") and st.name != rigor.DRY_RUN_STAGE and st.name not in parallel_names:
                continue
            stages.append(st)
        return stages

    def _review_blocked(
        self,
        state: dict,
        task: dict,
        config: dict | None = None,
        *,
        worktree: Path | None = None,
    ) -> str | None:
        """Return why any required review-gate model for `task` is unavailable, or None when ready."""
        cfg = config if isinstance(config, dict) else (state.get("config") or {})
        level, _ = rigor.effective(task, cfg)
        attempts = int(task.get("attempts") or 0)
        for st in self._review_stages_for_task(task, level, worktree=worktree):
            reason = models.blocked(
                state,
                task,
                cooldowns=self.cooldowns,
                role=st.role,
                stage=st.name,
                attempts=attempts,
            )
            if reason:
                return reason
        return None

    def _reprobe_expired_providers(self, expired_keys: list[str]) -> None:
        """Re-probe failed enabled providers whose auth/sign-in cooldown window expired."""
        if self.store.read("/config/dry_run"):
            return
        seen: set[str] = set()
        known = providers.catalog()["providers"]
        for key in expired_keys:
            prov = str(key).split("/", 1)[0].strip().lower()
            if not prov or prov in seen or prov not in known or prov == "simulator":
                continue
            seen.add(prov)
            account = self.store.read(f"/accounts/{prov}")
            if not isinstance(account, dict) or not account.get("enabled"):
                continue
            if account.get("status") not in ("failed", "missing"):
                continue
            result = providers.probe(prov)
            updated = {
                **account,
                "status": result.status,
                "detail": result.detail,
                "models": result.models or account.get("models") or [],
            }
            self.store.commit("account.status", Changes().set("accounts", prov, updated), {"provider": prov})
            if result.status == "ok":
                self.cooldowns.clear([prov])
                self.store.log("account", f"{prov} re-probe succeeded ({result.detail}); resuming waiting reviews")
            else:
                self.cooldowns.mark(
                    prov,
                    exhaustion_mod.AUTH_REPROBE_COOLDOWN_S,
                    exhausted=False,
                    reason=result.detail,
                    scope="provider",
                    reprobe=True,
                )

    def _reconcile_quota_pause(self) -> bool:
        """Maintain run-level quota pause when no active role cascade can dispatch work.

        With `implement_ahead` enabled (default True), `implement` availability comes strictly
        from the `implement` role cascade and review availability from the review-family
        cascades. Ready tasks keep running `implement` while review cools, and parked
        `awaiting_review` tasks drain through review even when `implement` cools. The run
        pauses globally only when neither `implement` nor runnable `awaiting_review` work
        can proceed (or under `implement_ahead=False` when either cascade is exhausted).
        """
        expired = self.cooldowns.prune()
        reprobes = self.cooldowns.pop_expired_reprobes()
        if reprobes:
            self._reprobe_expired_providers(reprobes)
        if expired or reprobes:
            self._persist_cooldowns()
            if expired:
                self.store.log("cascade", f"Quota/cooldown refreshed for: {', '.join(expired)}")
                self.wake()
        state = self.store.snapshot()[1]
        config = state.get("config") or {}
        implement_ahead = self._implement_ahead_enabled(config)
        tasks = ((state.get("plan") or {}).get("tasks") or {})
        run_level = str(config.get("rigor") or "high")
        if tasks:
            any_needs_review = any(
                bool(self._review_stages_for_task(td, rigor.effective(td, config)[0]))
                for td in tasks.values()
                if isinstance(td, dict) and td.get("status") not in ("merged", "skipped")
            )
        else:
            any_needs_review = run_level not in ("vibe", "wave-epic")

        cs_impl = models.cascade_status(state, self.cooldowns, role="implement")
        cs_rev = models.review_family_status(state, self.cooldowns)
        impl_exhausted = cs_impl.configured and cs_impl.all_exhausted
        rev_exhausted = any_needs_review and cs_rev.configured and cs_rev.all_exhausted
        has_runnable_reviews = (not rev_exhausted) and any(
            isinstance(td, dict)
            and (
                td.get("status") == "awaiting_review"
                or (td.get("status") == "waiting-model" and td.get("resume_after") not in (None, ""))
            )
            for td in tasks.values()
        )

        if not implement_ahead:
            should_pause = impl_exhausted or rev_exhausted
        else:
            should_pause = (impl_exhausted and rev_exhausted) or (impl_exhausted and not has_runnable_reviews)

        current_pause = (state.get("run") or {}).get("quota_pause")
        was_paused = isinstance(current_pause, dict) and bool(current_pause.get("paused"))
        if should_pause:
            epochs: list[float] = []
            rungs: list[dict] = []
            seen_rungs: set[tuple[str, str]] = set()
            for active_flag, cs_item in ((impl_exhausted, cs_impl), (rev_exhausted, cs_rev)):
                if not active_flag:
                    continue
                if isinstance(cs_item.earliest_reset_epoch, (int, float)):
                    epochs.append(float(cs_item.earliest_reset_epoch))
                for r in cs_item.rungs:
                    key = (str(r.get("provider") or ""), str(r.get("model") or ""))
                    if key not in seen_rungs:
                        seen_rungs.add(key)
                        rungs.append(r)
            earliest_ep = min(epochs) if epochs else None
            resume_at = models._iso_utc(earliest_ep) if earliest_ep is not None else None
            note = models.refused_note(self.cooldowns, [f"{r.get('provider')}/{r.get('model')}" for r in rungs])
            pause_doc = {
                "paused": True,
                "reason": (
                    f"All cascade models exhausted; paused until {resume_at}{note}"
                    if resume_at else
                    "All cascade models exhausted or unavailable; update cascade with 'jbi model'"
                ),
                "resume_at": resume_at,
                "resume_at_epoch": earliest_ep,
                "rungs": rungs,
            }
            changed = (
                not was_paused
                or current_pause.get("resume_at_epoch") != pause_doc["resume_at_epoch"]
                or current_pause.get("reason") != pause_doc["reason"]
            )
            if changed:
                self.store.commit("run.config", Changes().set("run", "quota_pause", pause_doc), {})
                if not was_paused:
                    self.store.log("cascade", f"JBI paused: {pause_doc['reason']}")
            return True
        if was_paused:
            self.store.commit("run.config", Changes().set("run", "quota_pause", None), {})
            active_choice = cs_impl.active or cs_rev.active
            if active_choice is not None:
                self.store.log("cascade", f"Quota pause cleared: {active_choice.provider}/{active_choice.model} is available; resuming queued work")
            else:
                self.store.log("cascade", "Quota pause cleared; resuming queued work")
        return False

    def _refresh_refused_reason(self, state: dict, tid: str, task: dict, config: dict) -> None:
        """Keep the reason and the time of the next try of a waiting task true after each refusal."""
        if task.get("status") not in ("awaiting_review", "waiting-model") or not self.cooldowns.refused():
            return
        due = rigor.next_stage(rigor.effective(task, config)[0], task.get("resume_after"))
        if task["status"] == "waiting-model" and due is not None and due.role in ("implement", "acceptance"):
            why = models.blocked(state, task, cooldowns=self.cooldowns, role="implement",
                                 attempts=int(task.get("attempts") or 0))
        else:
            why = self._review_blocked(state, task, config)
        if why and models.REFUSED in why and why != task.get("waiting_reason"):
            self._task_update(tid, waiting_reason=why)

    def _stuck_on_refused_lanes(self, state: dict, statuses: Iterable[str] | None) -> tuple[list[str], list[str]]:
        """The tasks with a stage whose every lane stays refused for too long, and those lanes.

        `statuses` limits the tasks; None means each open task. A disabled or retired lane cannot
        help, so it does not stop the question."""
        refused = self.cooldowns.refused()
        old = {lane for lane, rec in refused.items() if time.time() - rec["since"] > models.REFUSED_ASK_S}
        stuck: list[str] = []
        lanes: set[str] = set()
        if not old:
            return stuck, []
        config = state.get("config") or {}
        for tid, task in ((state.get("plan") or {}).get("tasks") or {}).items():
            if task.get("status") in ("merged", "skipped") or (statuses and task.get("status") not in statuses):
                continue
            level, attempts = rigor.effective(task, config)[0], int(task.get("attempts") or 0)
            due = rigor.next_stage(level, task.get("resume_after"))
            stages = ([("implement", None)] if due is not None and due.role in ("implement", "acceptance")
                      and task.get("status") != "awaiting_review"
                      else [(s.role, s.name) for s in self._review_stages_for_task(task, level)])
            pin = (task.get("override") or {}).get("pin")
            for role, name in stages:
                if isinstance(pin, dict) and pin.get("provider"):
                    rungs = [(f"{str(pin['provider']).strip().lower()}/{pin.get('model')}", "")]
                else:
                    rungs = [(f"{r['provider']}/{r['model']}", r["state"]) for r in models.cascade_status(
                        state, self.cooldowns, role=role, stage=name, task=task, attempts=attempts).rungs]
                named = {lane for lane, _state in rungs if lane in old}
                if named and all(lane in old or how in ("disabled", "retired") for lane, how in rungs):
                    lanes |= named
                    if tid not in stuck:
                        stuck.append(tid)
        return stuck, sorted(lanes)

    def _ask_about_refused_lanes(self) -> None:
        """Open one request for the run when work waits and each of its lanes stays refused for more than 4 hours.

        The request names no task, so each task still starts by itself when a lane comes back. Then it closes."""
        requests = self.store.read("/requests") or {}
        is_open = [rid for rid, r in requests.items() if r.get("kind") == "refused_lanes" and r.get("status") == "open"]
        refused = self.cooldowns.refused()
        if not is_open and not refused:
            return
        state = self.store.snapshot()[1]
        if is_open:
            # A task that tries a lane now is not waiting, but the question stays until a lane passes a session.
            if not self._stuck_on_refused_lanes(state, None)[0]:
                changes = Changes()
                for rid in is_open:
                    changes.replace("requests", rid, "status", "superseded")
                    changes.set("requests", rid, "closed_reason", "a lane is free again")
                self.store.commit("request.closed", changes, {"requests": is_open})
            return
        tasks, lanes = self._stuck_on_refused_lanes(state, ("awaiting_review", "waiting-model"))
        rid = f"r-refused-lanes-{int(min((refused[lane]['since'] for lane in lanes if lane in refused), default=0))}"
        if not tasks or rid in requests:            # one question for one outage, also after an answer
            return
        reason = f"{models.REFUSED} for more than {int(models.REFUSED_ASK_S // 3600)} hours: {', '.join(lanes)}"
        self.store.commit("request.opened", Changes().set("requests", rid, {
            "title": f"No model is left for {len(tasks)} task(s)"[:300],
            "body": "\n".join([
                f"Reason: {reason}",
                *(f"LANE {lane}: refused {rec['count']} times in a row since {models._iso_utc(rec['since'])}, next try "
                  f"{models._iso_utc(rec['until'])}." for lane, rec in refused.items() if lane in lanes),
                f"Waiting: {', '.join(tasks[:20])}", "Name other models with `jbi model`.",
                "retry: try these lanes now.", "wait: keep the times above."]),
            "options": ["retry", "wait"], "status": "open", "owner": "runtime", "kind": "refused_lanes",
            "reason": reason[:300], "lanes": lanes}), {"request": rid})
        self.store.log("cascade", f"asked a person: {reason}")

    def _park_awaiting_review(
        self,
        tid: str,
        worktree: Path,
        stage_name: str | None,
        next_stage_name: str | None,
        reason: str,
    ) -> None:
        """Commit verified edits on `jbi/<tid>`, hold the `owns` lease, and exit into `awaiting_review`."""
        self._end_task_services(tid)
        if tid in self._stage_position:         # a save that fails below must not send the task back to implement
            self._stage_position[tid] = (self._stage_position[tid][0], stage_name)
        task_doc = self.store.read(f"/plan/tasks/{tid}") or {}
        owns = task_doc.get("owns") or []
        reads = task_doc.get("reads") or []
        if (worktree / ".git").exists():
            dirty = wt.dirty_paths(worktree)
            if dirty:
                if not _unowned_or_read_only(dirty, owns, reads, require_owns=True):
                    wt.commit_all(worktree, f"{tid}: implement verified")
                else:
                    wt.discard_changes(worktree)
        head_sha = wt.head(worktree, "HEAD") if (worktree / ".git").exists() else task_doc.get("commit")
        if head_sha:
            try:
                self.tracking.record_commit(tid, head_sha)
            except Exception:
                pass
        prev_sha = task_doc.get("awaiting_review_commit")
        prev_since = task_doc.get("awaiting_review_since")
        since_iso = (
            str(prev_since)
            if (prev_since and prev_sha and prev_sha == head_sha)
            else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        self._task_update(
            tid,
            status="awaiting_review",
            stage=next_stage_name,
            resume_after=stage_name,
            commit=head_sha,
            awaiting_review_commit=head_sha,
            awaiting_review_since=since_iso,
            waiting_reason=reason,
        )
        self.store.log(
            "cascade",
            f"{tid}: parked in awaiting_review at {(head_sha or '')[:10]} ({reason}); lease preserved, 0 sessions held",
            task=tid,
        )
        self._reconcile_quota_pause()

    def _ensure_awaiting_review_lease(self, tid: str, task: dict) -> None:
        """Ensure an `awaiting_review` task holds its worktree and live `owns` lease after restart."""
        with self._lock:
            if self.store.read(f"/plan/tasks/{tid}/status") != "awaiting_review":
                return                          # a pause or a skip came after the resume
            if any(row["task_id"] == tid and row["released_at"] is None for row in self.tracking.fleet()["leases"]):
                return
            base = wt.head(self.repo, self.store.read("/bootstrap/base_branch") or self.base_branch)
            existing = self.tracking.get_task(tid)
            if existing is not None and existing.get("base_commit"):
                base = existing["base_commit"]
            if base is None:
                return
            expected = task.get("awaiting_review_commit") or (existing or {}).get("head_commit")
            try:
                worktree = wt.restore_worktree(
                    self.repo, tid, base, self.run_dir / "worktrees", expected_head=expected
                )
                self._task_lease(tid, worktree)
                head_now = wt.head(worktree, "HEAD")
                if head_now:
                    self.tracking.record_commit(tid, head_now)
            except Exception as error:
                self.store.log("lease", f"{tid}: awaiting_review lease restore warning: {error}", task=tid)

    def _pause_task_for_quota(self, tid: str, stage_name: str | None, reason: str) -> None:
        """Park a task cleanly in `waiting-model` while preserving stage progress and attempt count."""
        self._end_task_services(tid)
        self._task_update(tid, status="waiting-model", waiting_reason=reason, resume_after=stage_name)
        self.store.log("cascade", f"{tid}: paused ({reason}); progress kept at stage {stage_name or 'start'}", task=tid)
        self._reconcile_quota_pause()

    def on_cascade_updated(
        self,
        entries: list[dict],
        *,
        clear_cooldowns: bool = True,
        drain: bool = True,
        only: bool = False,
        cooldowns_snapshot: dict | None = None,
    ) -> list[str]:
        """React to a runtime `model.set` cascade update: sync cooldowns, re-probe failed
        providers, losslessly drain sessions on deselected/paused models, and wake scheduler."""
        if isinstance(cooldowns_snapshot, dict):
            self.cooldowns.restore(cooldowns_snapshot)
        elif clear_cooldowns:
            lanes: list[str] = []
            for entry in entries:
                prov = str(entry.get("provider") or "").strip().lower()
                if prov:
                    lanes.append(prov)
                    if entry.get("model"):
                        lanes.append(f"{prov}/{entry['model']}")
            self.cooldowns.clear(lanes)
        if not self.store.read("/config/dry_run"):
            seen: set[str] = set()
            for entry in entries:
                prov = str(entry.get("provider") or "").strip().lower()
                if not prov or prov in seen or prov not in providers.catalog()["providers"]:
                    continue
                seen.add(prov)
                account = self.store.read(f"/accounts/{prov}") or providers.blank_account(prov)
                if account.get("status") in ("failed", "missing"):
                    result = providers.probe(prov)
                    updated = {**account, "enabled": True, "status": result.status, "detail": result.detail,
                               "models": result.models or account.get("models") or []}
                    self.store.commit("account.status", Changes().set("accounts", prov, updated), {"provider": prov})
                    self.store.log("account", f"cascade update re-probed {prov}: {result.status} ({result.detail})")
        self._persist_cooldowns()
        self._reconcile_quota_pause()
        drained: list[str] = []
        if drain and self.store.read("/run/phase") == "execute":
            allowed_exact: set[str] | None = None
            if only:
                allowed_exact = set()
                for entry in entries:
                    prov = str(entry.get("provider") or "").strip().lower()
                    mod = str(entry.get("model") or "").strip()
                    if prov and mod:
                        allowed_exact.add(f"{prov}/{mod}")
                    elif prov:
                        allowed_exact.add(prov)
            drained = self.preempt_disallowed_sessions(
                allowed_lanes=allowed_exact,
                reason="live model update",
            )
        if self.store.read("/run/phase") == "execute":
            self.wake()
        return drained

    def schedule_provider_pause(
        self,
        target: str,
        until_epoch: float,
        *,
        reason: str = "",
        drain: bool = True,
    ) -> dict:
        """Apply an operator-scheduled pause on `target` until `until_epoch`, optionally draining live sessions on `target` losslessly."""
        info = self.cooldowns.schedule_pause(target, until_epoch, reason=reason)
        self._persist_cooldowns()
        self._reconcile_quota_pause()
        drained: list[str] = []
        if drain and self.store.read("/run/phase") == "execute":
            drained = self.preempt_disallowed_sessions(reason=f"provider pause ({target})")
        if self.store.read("/run/phase") == "execute":
            self.wake()
        return {**info, "drained_tasks": drained}

    def _signal_single_session(self, session: Session, sig: int, *, groups_too: bool) -> None:
        """Signal one live session without disturbing sibling task sessions."""
        self._record(session)
        with self._lock:
            ident = dict(self.identities.get(session.sid, {}))
        shim, pid = session.status.get("shim_pid"), session.status.get("pid")
        if shim in ident:
            self._verified_signal(shim, ident[shim], sig, group=False)
        if groups_too:
            if pid in ident:
                self._verified_signal(pid, ident[pid], sig, group=True)
            for kpid, kstart in ident.items():
                self._verified_signal(kpid, kstart, sig, group=True)

    def _session_model_disallowed(
        self,
        session: Session,
        state: dict,
        *,
        allowed_lanes: set[str] | None = None,
    ) -> bool:
        """Return True if `session`'s provider/model is paused or excluded from the active model config."""
        sess_doc = ((state.get("sessions") or {}).get(session.sid) or {})
        prov = str(sess_doc.get("provider") or "").strip().lower()
        mod = str(sess_doc.get("model") or "").strip()
        if not prov:
            return False
        lane = f"{prov}/{mod}" if mod else prov
        if self.cooldowns.cooling(prov) or (mod and self.cooldowns.cooling(lane)):
            return True
        if allowed_lanes is not None:
            return prov not in allowed_lanes and lane not in allowed_lanes
        tasks = ((state.get("plan") or {}).get("tasks") or {})
        task_doc = tasks.get(session.task) or {}
        pin = ((task_doc.get("override") or {}).get("pin") or {})
        if isinstance(pin, dict) and pin.get("provider"):
            pin_prov = str(pin.get("provider") or "").strip().lower()
            pin_mod = str(pin.get("model") or "").strip()
            if prov == pin_prov and (not pin_mod or mod == pin_mod):
                return False
        stage_name = str(session.role or "").strip().lower()
        config = state.get("config") or {}
        level, _ = rigor.effective(task_doc, config)
        stage_obj = next((s for s in rigor.pipeline(level) if s.name == stage_name), None)
        role_name = stage_obj.role if stage_obj is not None else "implement"
        if role_name == "implement" and task_doc.get("frontier_escalate") and _is_frontier_model(mod):
            return False
        cascade = models.cascade_for_role(state, role_name, stage=stage_name)
        if not cascade:
            return False
        for entry in cascade:
            ep = str(entry.get("provider") or "").strip().lower()
            em = str(entry.get("model") or "").strip()
            if ep == prov and (not em or em == mod):
                return False
        return True

    def preempt_disallowed_sessions(
        self,
        *,
        allowed_lanes: set[str] | None = None,
        reason: str = "live model switch",
    ) -> list[str]:
        """Interrupt ONLY live sessions running on paused/deselected models, save WIP commits without burning
        attempts or dispatches, and immediately re-queue those tasks onto active models."""
        with self._lock:
            state = self.store.snapshot()[1]
            victims = [
                s for s in self._live_sessions()
                if self._session_model_disallowed(s, state, allowed_lanes=allowed_lanes)
            ]
            if not victims:
                return []
            victim_tids = sorted({s.task for s in victims if s.task})
            victim_threads = {
                tid: self._running.get(tid)
                for tid in victim_tids
                if self._running.get(tid) is not None
            }
            self._paused_interrupting.update(victim_tids)
            self._model_switch_preempted.update(victim_tids)

        try:
            for s in victims:
                self._signal_single_session(s, signal.SIGINT, groups_too=False)
            deadline_int = time.monotonic() + 1.2
            while time.monotonic() < deadline_int and any(not s.done() for s in victims):
                time.sleep(0.08)
            still_alive = [s for s in victims if not s.done()]
            for s in still_alive:
                self._signal_single_session(s, signal.SIGTERM, groups_too=True)
            deadline_term = time.monotonic() + 3.0
            while time.monotonic() < deadline_term and any(not s.done() for s in still_alive):
                time.sleep(0.08)
            join_deadline = time.monotonic() + 6.0
            for th in victim_threads.values():
                if th is not None and th is not threading.current_thread():
                    th.join(timeout=max(0.05, join_deadline - time.monotonic()))

            with self._lock:
                state_after = self.store.snapshot()[1]
                cfg_after = state_after.get("config") or {}
                frontier_ok = self._frontier_escalation_available()
                for tid in victim_tids:
                    td = dict(self.store.read(f"/plan/tasks/{tid}") or {})
                    cur_status = td.get("status")
                    if cur_status in ("merged", "skipped", "paused", "awaiting_review", "waiting-model"):
                        continue
                    worktree = self.run_dir / "worktrees" / tid
                    if (worktree / ".git").exists():
                        owns = td.get("owns") or []
                        reads = td.get("reads") or []
                        dirty_all = wt.dirty_paths(worktree)
                        unsafe = _unowned_or_read_only(dirty_all, owns, reads)
                        if dirty_all and not unsafe:
                            try:
                                sha = wt.commit_all(worktree, f"{tid}: work in progress ({reason})") or wt.head(worktree, "HEAD")
                                if sha:
                                    self._task_update(tid, commit=sha)
                                    try:
                                        self.tracking.record_commit(tid, sha)
                                    except Exception:
                                        pass
                            except wt.GitError:
                                pass
                    updates: dict[str, Any] = {"status": "ready"}
                    if td.get("frontier_escalate") and not frontier_ok:
                        updates["frontier_escalate"] = False
                    level_t, _ = rigor.effective(td, cfg_after)
                    nxt_st = rigor.next_stage(level_t, td.get("resume_after"))
                    if (
                        nxt_st is not None
                        and nxt_st.role in ("review", "security", "verify")
                        and self._implement_ahead_enabled(cfg_after)
                        and self._review_blocked(
                            state_after,
                            td,
                            cfg_after,
                            worktree=worktree if (worktree / ".git").exists() else None,
                        )
                    ):
                        self._park_awaiting_review(
                            tid,
                            worktree,
                            td.get("resume_after"),
                            nxt_st.name,
                            f"review models paused ({reason})",
                        )
                    else:
                        self._task_update(tid, **updates)
                self.store.log(
                    "cascade",
                    f"Live model switch migrated {len(victim_tids)} in-flight task(s) with zero work loss: "
                    f"{', '.join(victim_tids)} ({reason})",
                )
        finally:
            with self._lock:
                self._paused_interrupting.difference_update(victim_tids)
                self._model_switch_preempted.difference_update(victim_tids)
        self.wake()
        return victim_tids

    def resume_provider_pause(self, target: str) -> list[str]:
        """Clear scheduled and transient cooldowns on `target` and wake parked tasks immediately."""
        cleared = self.cooldowns.resume_target(target)
        self._persist_cooldowns()
        self._reconcile_quota_pause()
        if self.store.read("/run/phase") == "execute":
            self.wake()
        return cleared

    def start_execution(self) -> None:
        self.branch = self.store.read("/bootstrap/branch") or self.branch
        self.base_branch = self.store.read("/bootstrap/base_branch") or self.branch
        if (self.repo / ".git").exists():
            self.load_services_config()        # a bad services file fails the start loudly
        if not self.store.read("/config/dry_run") and (self.repo / ".git").exists():
            self._preflight_models()
            self._refresh_base_from_origin()
            from . import resume as resume_mod
            runs_root = Path(os.environ.get("JBI_HOME", Path.home() / ".just-build-it")) / "runs"
            reclaimed = resume_mod.reclaim_start_orphans(self.repo, current_run_dir=self.run_dir,
                                                         runs_root=runs_root)
            for kept in filter(lambda row: row.get("unsaved"), reclaimed.worktrees_kept):
                self.store.log("run", f"JBI kept the folder {kept['path']} of a dead run: {kept['reason']}. It holds the branch "
                               f"{kept['unsaved']}, so a task of that name cannot start. Copy its files, then delete the folder")
            if reclaimed.worktrees_removed or reclaimed.branches_removed:
                self.store.log(
                    "run",
                    f"Reclaimed {len(reclaimed.worktrees_removed)} orphan worktree(s) and "
                    f"{len(reclaimed.branches_removed)} jbi/* branch(es) before dispatch",
                )
        self._restore_handovers()
        self._close_stale_requests(None, "start sweep: task does not wait on it")
        for tid, task in ((self.store.read("/plan") or {}).get("tasks") or {}).items():
            if not isinstance(task, dict):
                continue
            if task.get("status") == "ready" and task.get("infra_retry_at"):
                self._task_update(tid, infra_retry_at=None)     # a start tries at once; the fault count stays
            self._note_lease_wait(tid, {})      # the thread that waited ended with the last process
            if task.get("status") in ("paused", "request", "ready"):
                self._release_paused_lease(tid)   # a restart leaves no session behind a paused, request, or ready task
            elif task.get("status") == "awaiting_review" and (self.repo / ".git").exists():
                self._ensure_awaiting_review_lease(tid, task)
        self._diagnose_open_requests()
        outlet.Outlet(self.store, self.run_dir).start()
        self._scheduler = threading.Thread(target=self._schedule, name="jbi-scheduler", daemon=True)
        self._scheduler.start()
        threading.Thread(target=self._watch_base, name="jbi-base-watch", daemon=True).start()

    def _watch_base(self) -> None:
        """Tell each running implementer when the base branch moves (founder, 2026-12-25).

        The task threads read the new local ref between two stages and in the CI queue."""
        if bool(self.store.read("/config/dry_run")) or not (self.repo / ".git").exists():
            return
        seen = None
        while not self._stopping:
            try:
                branch = self._sync_base_branch()
                seen = seen or wt.head(self.repo, f"origin/{branch}")
                time.sleep(BASE_WATCH_S)
                if self._stopping:
                    return
                self._watch_withdrawn()
                tip = (wt.git(self.repo, "ls-remote", "origin", f"refs/heads/{branch}", check=False).split() or [None])[0]
                if not tip or tip == seen:
                    continue
                wt.git(self.repo, "fetch", "--quiet", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}")
                self._base_moved(branch, seen, tip)
                seen = tip
            except Exception as error:                  # a network fault must never end the watch
                if self._stopping:
                    return
                print(f"[jbi.supervisor] base watch: {type(error).__name__}: {error}", file=sys.stderr, flush=True)

    def _base_moved(self, branch: str, old: str | None, new: str) -> list[str]:
        """Send one message to each live implementer whose files changed on the base. Return the told tasks."""
        changed = wt.git(self.repo, "diff", "--name-only", f"{old}..{new}", check=False).splitlines() if old else []
        titles = wt.git(self.repo, "log", "--format=%s", "-5", f"{old}..{new}", check=False).splitlines() if old else []
        told = []
        for session in self._live_sessions():
            tid, stage = session.task, session.role
            owns = self.store.read(f"/plan/tasks/{tid}/owns") or []
            shared = [path for path in changed if owns and wt.path_owned(path, owns)]
            lease = next((row for row in self.tracking.fleet()["leases"]
                          if row["task_id"] == tid and row["released_at"] is None), None)
            if stage != "implement" or not shared or lease is None or tid in told:
                continue
            self.tracking.send(lease["session_id"], (
                f"origin/{branch} moved to {new[:10]} while you work ({'; '.join(titles)}). It changed these files of "
                f"your task: {', '.join(shared[:20])}. Read a new version with `git show origin/{branch}:<path>` and "
                "make your change fit it. Do not fetch or merge, and do not copy whole files: the host merges "
                f"{branch} when your session ends."), sender="jbi")
            told.append(tid)
        self.store.log("git", f"origin/{branch} moved to {new[:10]}; told {', '.join(told) or 'no running implementer'}")
        self.wake()
        return told

    def _ci_place(self, number: int | None) -> str | None:
        """The place of a pull request in CI. An unreadable service counts as "lane": then nothing changes."""
        if not number:
            return None
        try:
            return self.ci_adapter.place(self.repo, int(number))
        except (ci_mod.CIAdapterError, OSError, ValueError):
            return "lane"

    def _leave_queue(self, tid: str) -> None:
        """Take the pull request of `tid` out of the CI queue before an agent changes its code.

        The old head stayed queued, and CI tried it first again and again (2026-12-25: C01-B2d, #1385).
        A pull request that a lane tests now stays there. The next handover queues the new head."""
        number = self.store.read(f"/plan/tasks/{tid}/pr_number")
        if self._ci_place(number) != "queue":
            return
        try:
            self._withdraw_own(tid, int(number))
            self.store.log("ci", f"{tid}: PR #{number} left the queue; an agent changes its code", task=tid)
            for row in self.tracking.pending_ci(tid):
                self._record_ci_failure(ci_mod.HandoverResult(tid, f"jbi/{tid}", row["pr_number"], row["head_sha"],
                                                              row["service_reply"], row["base_commit"]), "JBI took it out of the queue")
        except (ci_mod.CIAdapterError, OSError, ValueError) as error:
            self.store.log("ci", f"{tid}: the queue kept PR #{number}: {error}"[:300], task=tid)

    def _withdraw_own(self, tid: str, number: int) -> None:
        """Take a pull request out of CI with no order of a person: the same work can go to CI again.

        The note comes first. A crash after the command must not look like an order of a person."""
        before = self.store.read(f"/plan/tasks/{tid}/ci_resubmit")
        self._task_update(tid, ci_resubmit=self.store.read(f"/plan/tasks/{tid}/commit") or True)
        try:
            self.ci_adapter.withdraw(self.repo, number)
        except BaseException:
            self._task_update(tid, ci_resubmit=before)
            raise

    def _drop_ended_lane_keys(self) -> None:
        """Free the files of each task whose key stayed only for a lane, after that lane ended."""
        if not self._lane_keys or time.monotonic() - self._lane_keys_read < LANE_KEYS_READ_S and self._lane_keys_read:
            return
        self._lane_keys_read = time.monotonic()
        for tid in sorted(self._lane_keys):
            bound = self._handovers.get(tid)
            if bound is not None and self._ci_place(bound.pr_number) == "lane":
                continue
            with self._lock:
                if tid not in self._lane_keys:          # the merge step took the key
                    continue
                self._lane_keys.discard(tid)
                self._handovers.pop(tid, None)
            self._release_paused_lease(tid)

    def _take_turn(self, tid: str, worktree: Path, base_branch: str, *, wait: bool = True) -> bool:
        """Let one approved task at a time merge, test and land a change of a `one_at_a_time` file.

        Each landing took the next version number, so every other finished pull request conflicted again
        and paid for one more resolver (2026-12-25: #1391, #1399 and #1400 all claimed version 39).
        The lock is a file lock that all runs of the repository share; the end of a process frees it.
        False says that a stop or a pause ended the wait: the caller does no more work."""
        paths = tracking_mod.load_turn_paths(self.repo, warn=getattr(self, "_warn_policy", None))
        if tid in self._turns or not paths or not (worktree / ".git").exists():
            return True
        if not wt.git(worktree, "diff", "--name-only", f"origin/{base_branch}...HEAD", "--", *paths,
                      check=False).strip():
            return True
        name = hashlib.sha256(self._peer_monitor.repo_id.encode()).hexdigest()[:12]
        handle = open(self.run_dir.parent / f".landing-turn-{name}.lock", "a+", encoding="utf-8")
        waited = False
        line, place = getattr(self, "_landing_line", None) if wait else None, (name, self.run_dir.name, tid)
        while True:
            # The order of work decides who lands next. Each task here is finished, so the merge part does not count.
            if line is None or line.may_go(*place, getattr(self, "_scores", {}).get(tid, 0) % waves.MERGE_FIRST):
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    pass
            # A run in `finish` still lands its running tasks, so they keep their wait.
            doc = self.store.read(f"/plan/tasks/{tid}") or {}
            asked = wait and bool(Supervisor._open_input(doc))
            if not wait or self._stopping in ("quit", "kill", "standdown") or doc.get("status") == "paused" or asked:
                if line is not None:
                    line.leave(*place)
                handle.close()
                if asked:
                    self._refuse_start(tid)
                return not wait
            if not waited:
                waited = True
                handle.seek(0)
                self.store.log("lease", f"{tid}: waits for its landing turn; {handle.read(80).strip() or 'another task'} "
                               f"lands a change of {paths[0]} first", task=tid)
                self._release_services_for_wait(tid)
            self.store.wait(self.store.seq, self.sibling_lease_poll_interval)
        if line is not None:
            line.leave(*place)
        handle.seek(0)
        handle.truncate()
        handle.write(tid)
        handle.flush()
        self._turns[tid] = handle
        if waited:
            self.store.log("lease", f"{tid}: has the landing turn", task=tid)
        return True

    def _drop_turn(self, tid: str) -> None:
        handle = self._turns.pop(tid, None)
        if handle is not None:
            handle.close()

    def _still_in_ci(self, tid: str, task: dict, worktree: Path, base_branch: str) -> bool:
        """True when a restart finds the exact head of the task in CI. A new commit would void that run
        (2026-12-25: a restart merged develop into S03-B3a and voided two groups of #1379)."""
        if task.get("resume_after") is None:
            return False                        # an implement attempt is due
        mine = wt.head(worktree, "HEAD")
        row = next((r for r in self.tracking.pending_ci(tid) if r["head_sha"] == mine), None)
        if row is None:                 # a closed record: a person can have merged the pull request since
            last = self._last_row(tid)
            try:
                return last is not None and last["head_sha"] == mine and self._merged_outside(tid) is not None
            except ci_mod.CIAdapterError as error:
                self.store.log("ci", f"{tid}: {str(error)[:200]}", task=tid)
                return False
        place = self._ci_place(row["pr_number"]) if row else None
        if row and place is None:       # it can merge while the run is down; a new commit then has no pull request
            try:
                return self.ci_adapter.merged_at(self.repo, row["pr_number"], mine)
            except (ci_mod.CIAdapterError, OSError, ValueError) as error:
                self.store.log("ci", f"{tid}: GitHub gave no state of PR #{row['pr_number']}: {str(error)[:160]}", task=tid)
        return place == "lane" or (place == "queue" and not wt.base_conflicts(worktree, f"origin/{base_branch}"))

    def wake(self) -> None:
        self._wake.set()

    def set_branch(self, branch: str) -> None:
        self.branch = branch

    def _schedule(self) -> None:
        seq = self.store.seq
        while (
            self._stopping not in ("quit", "kill", "standdown")
            and not getattr(self, "_stopped", False)
            and not getattr(self.store, "_closed", False)
        ):
            try:
                self.reconcile_sessions()
                self._drop_ended_lane_keys()
                self._admit()
            except Exception as error:
                try:
                    self.store.log("scheduler", f"scheduler tick error: {type(error).__name__}: {error}")
                except Exception:
                    print(f"[jbi.supervisor] scheduler tick error: {type(error).__name__}: {error}",
                          file=sys.stderr, flush=True)
            seq = self.store.wait(seq, TICK)
            self._wake.clear()

    def _is_merge_only(self, tid: str, task: dict, config: dict) -> bool:
        """True when a task only needs to finish a pending CI merge (requires no LLM)."""
        if tid not in self._handovers:
            return False
        level, _ = rigor.effective(task, config)
        nxt = rigor.next_stage(level, task.get("resume_after"))
        return nxt is None or nxt.role == "merge"

    def _reconcile_peer_holds(self, plan: dict) -> peer_coordination.PeerSnapshot:
        """Auto-release paused `hold` tasks once every upstream task has merged in a peer run."""
        monitor = getattr(self, "_peer_monitor", None)
        if monitor is None:
            return peer_coordination.PeerSnapshot()
        snap = monitor.snapshot()
        if not snap.merged_ids:
            return snap
        released: list[tuple[str, list[str]]] = []
        changes = Changes()
        tasks = plan.get("tasks") or {}
        for tid, task_doc in tasks.items():
            if not isinstance(task_doc, dict) or task_doc.get("status") != "paused":
                continue
            hold = task_doc.get("hold")
            if not hold or self._waits_for_input(task_doc):
                continue
            waits = peer_coordination.parse_hold_deps(hold)
            if waits and all(w in snap.merged_ids for w in waits):
                in_run_deps = task_doc.get("deps") or []
                deps_ready = all((tasks.get(d) or {}).get("status") == "merged" for d in in_run_deps)
                changes.set("plan", "tasks", tid, "status", "ready" if deps_ready else "blocked")
                changes.set("plan", "tasks", tid, "hold", None)
                if task_doc.get("paused_by") is not None:
                    changes.set("plan", "tasks", tid, "paused_by", None)
                released.append((tid, waits))
        if released:
            self.store.commit("task.status", changes, {"peer_unhold": [tid for tid, _ in released]})
            for tid, waits in released:
                self.store.log("peer", f"{tid}: released cross-run hold (merged upstream: {', '.join(waits)})", task=tid)
        return snap

    def _is_task_interrupted_by_pause(self, tid: str | None = None) -> bool:
        return bool(
            getattr(self, "_operator_paused", False)
            or (tid is not None and tid in getattr(self, "_paused_interrupting", ()))
            or (tid is not None and tid in getattr(self, "_pause_stops", ()))
        )

    def _paused_before_agent(self, tid: str) -> bool:
        """True when a task that waits for a model slot must stop: no agent runs, so the pause takes effect now.

        2026-12-27: C01-B3a and R02-B2a stayed in the wait after a pause and kept the paths of S04-B3b."""
        return self._stopped_in_wait(tid) or self._parks_in_wait(tid)

    def _stopped_in_wait(self, tid: str) -> bool:
        """True when a pause, a skip or a request stops the task. Acceptance asks only this: it starts no session."""
        return self._is_task_interrupted_by_pause(tid) or bool(tid) and self._halted(tid)

    def _halted(self, tid: str, state: dict | None = None) -> bool:
        """True when the record (or the snapshot `state`) says that no work of `tid` may start."""
        status = (self.store.read(f"/plan/tasks/{tid}/status") if state is None
                  else (((state.get("plan") or {}).get("tasks") or {}).get(tid) or {}).get("status"))
        return status in ("paused", "skipped", "merged", "request")

    def _refuse_start(self, tid: str) -> str:
        """Mark a start that a new status refused. `_run_task_body` then returns with no failed attempt."""
        if not self._halted(tid):
            self._parks_in_wait(tid)
        self.__dict__.setdefault("_gate_paused", set()).add(tid)
        return "not started: the task was stopped during a wait"

    def _leave_refused(self, tid: str, resume_after: str | None) -> bool:
        """True when `_refuse_start` refused a start of the task, also when an answer came since. It counts no attempt."""
        if tid not in self._gate_paused:
            return False
        self._gate_paused.discard(tid)
        with self._lock:            # a pause of the run keeps the status, so its resume must find the task
            working = self.store.read(f"/plan/tasks/{tid}/status") in ("running", "verifying", "queued", "merging")
            self._task_update(tid, resume_after=resume_after, **({"status": "ready"} if working else {}))
        return True

    def _score_of(self, tid: str) -> int:
        """The place of `tid` in the order of work of all runs. Each scheduler pass computes it again."""
        return getattr(self, "_scores", {}).get(tid, 0)

    def _priority_entries(self, plan: dict) -> list[fleet_priority.Entry]:
        """Read the user's order. The entry of an ended task of this run goes away."""
        reader = getattr(self, "_priority", None)
        entries = reader.entries(lambda text: self.store.log("order", text)) if reader is not None else []
        ended = {(e.run, e.task) for e in entries if e.run == self.run_dir.name
                 and (plan["tasks"].get(e.task) or {}).get("status") in ("merged", "skipped")}
        fault = fleet_priority.drop_ended(reader.path.parent, ended) if ended else ""
        if fault and fault != self.__dict__.get("_priority_fault"):
            self.store.log("order", fault)
        self._priority_fault = fault
        return entries

    def _order_of_work(self, state: dict, plan: dict, peer_snap: peer_coordination.PeerSnapshot,
                       fleet_leases: list[dict]) -> list[peer_coordination.StartClaim]:
        """Give each open task of this run its score, and return the tasks of all runs that others leave a file to."""
        name, additive, lease = self.run_dir.name, self._additive_paths(), peer_coordination.PeerLease
        runs = [peer_coordination.run_view(name, {**state, "plan": plan}), *peer_snap.runs]
        leases = [*peer_snap.active_leases,
                  *(lease(name, t, tuple((plan["tasks"].get(t) or {}).get("owns") or ()))
                    for t, thread in list(self._running.items()) if thread.is_alive() and t not in self._waiting_for_lease),
                  *(lease(name, str(row.get("task_id") or ""), tuple(row.get("owns") or ())) for row in fleet_leases
                    if row.get("released_at") is None)]
        scores, _ranks, _marks = peer_coordination.work_order(
            runs, peer_snap.merged_in, leases, self._priority_entries(plan), additive=additive,
            more_paths={(name, tid): tuple(paths) for tid, paths in list(self._lease_waits.items())})
        # A stopped task that still waits in a line keeps only its wait there, whoever stopped it.
        self._scores = {tid: score for (run, tid), score in scores.items() if run == name
                        and plan["tasks"][tid].get("status") not in ("paused", "request")}
        return peer_coordination.start_claims(runs, scores, leases, additive=additive) if peer_snap.runs else []

    def _may_yield(self, tid: str) -> bool:
        """Count the time that `tid` yields. False after YIELD_MAX_S: a peer that never starts blocks nobody.

        One wait of `tid` for its start has one total, and only `_take_lease` clears it."""
        now_s = time.monotonic()
        spent, last = self._yielded.get(tid, (0.0, now_s))
        spent += min(now_s - last, 60.0)            # a longer gap was mostly another wait
        self._yielded[tid] = (spent, now_s)
        return spent < YIELD_MAX_S

    def _admit(self) -> None:
        later: list[Callable[[], None]] = []
        try:
            self._admit_pass(later)
        finally:
            for slow in later:              # a service stop can take seconds, so it waits for the end of the run lock
                slow()

    def _admit_pass(self, later: list) -> None:
        if self._stopping == "finish" and not self._operator_paused:
            with self._lock:                        # no task starts, but the order for slots and merges must change
                state = self.store.snapshot()[1]
                self._order_of_work(state, state["plan"], self._peer_monitor.snapshot(), self.tracking.fleet()["leases"])
        if self._stopping or self._operator_paused:
            return
        with self._lock:
            reload_policies = getattr(self, "_reload_policies", None)
            if callable(reload_policies):
                reload_policies()
            quota_paused = self._reconcile_quota_pause()
            self._ask_about_refused_lanes()
            plan, config = self.store.read("/plan"), self.store.read("/config")
            peer_snap = self._reconcile_peer_holds(plan)
            self._reconcile_needs_env(plan, later)
            self._retry_due_infra_requests()
            plan = self.store.read("/plan")
            state = self.store.snapshot()[1]
            admit_err = wt.host_admission_check(
                max_load_per_cpu=float(config.get("max_load_per_cpu") or 0.0),
                min_free_mem_mb=int(config.get("min_free_mem_mb") or 0),
            )
            self._release_long_model_waits(plan)
            if admit_err:
                self._record_not_started(plan, dict.fromkeys(waves.ready_tasks(plan), "the host has no free capacity"))
                return
            waits: dict[str, str] = {}      # task -> why this pass does not start it
            running = [t for t, th in self._running.items() if th.is_alive()]
            active_running = [
                t for t in running
                if t not in self._waiting_for_lease
                and (plan["tasks"].get(t) or {}).get("status") not in ("merging", "queued")
            ]
            fleet_leases = self.tracking.fleet()["leases"]
            live_lease_tasks = [
                str(row["task_id"])
                for row in fleet_leases
                if row.get("released_at") is None and str(row.get("task_id") or "") in plan["tasks"]
            ]
            active_merge_handovers = [tid for tid in self._handovers if tid in plan["tasks"]]
            live_session_tasks = {
                s.task for s in (getattr(self, "sessions", None) or {}).values()
                if not s.done()
            }
            active_lease_owners = set(running) | set(active_merge_handovers) | live_session_tasks
            released_any = False
            for tid in list(live_lease_tasks):
                if (plan["tasks"].get(tid) or {}).get("status") == "ready" and tid not in active_lease_owners:
                    if self._release_paused_lease(tid):
                        live_lease_tasks.remove(tid)
                        released_any = True
            awaiting_all = [
                tid for tid, td in (plan.get("tasks") or {}).items()
                if isinstance(td, dict) and td.get("status") == "awaiting_review"
            ]
            for aw_tid in awaiting_all:
                if aw_tid not in live_lease_tasks and (self.repo / ".git").exists():
                    self._ensure_awaiting_review_lease(aw_tid, plan["tasks"][aw_tid])
                    released_any = True
                    if any(
                        row.get("released_at") is None and str(row.get("task_id") or "") == aw_tid
                        for row in self.tracking.fleet()["leases"]
                    ):
                        live_lease_tasks.append(aw_tid)
            if released_any:
                fleet_leases = self.tracking.fleet()["leases"]
            non_waiting_running = [t for t in running if t not in self._waiting_for_lease]
            active_holders = list(dict.fromkeys([*non_waiting_running, *active_merge_handovers, *live_lease_tasks, *awaiting_all]))
            additive = self._additive_paths()
            implement_ahead = self._implement_ahead_enabled(config)
            awaiting_ids = waves.awaiting_review_tasks(plan)
            ready_ids = waves.ready_tasks(plan)
            lease_waiters = self._count_lease_waiters(
                plan, [*awaiting_ids, *ready_ids], peer_snap, additive=additive, live_leases=fleet_leases
            )
            awaiting_candidates = waves.prioritize_ready(
                plan, awaiting_ids, config=config, lease_waiters=lease_waiters
            )
            ready_candidates = waves.prioritize_ready(
                plan, ready_ids, config=config, lease_waiters=lease_waiters
            )
            claims = self._order_of_work(state, plan, peer_snap, fleet_leases)
            # The score decides. For equal scores the order above stays: a review first, then the ready tasks.
            candidates = sorted(dict.fromkeys([*awaiting_candidates, *ready_candidates]), key=lambda t: -self._score_of(t))
            for tid in ready_ids:
                if tid not in candidates:
                    waits[tid] = "an earlier wave is not finished"
            gate_free: list[float] | None = None
            gate_checked = False
            start_hold = service_hold.active()
            for tid in candidates:
                if tid in running:
                    continue
                task_doc = plan["tasks"][tid]
                if time.time() < float(task_doc.get("infra_retry_at") or 0):
                    waits[tid] = "an infrastructure fault: a retry is scheduled"
                    continue
                is_awaiting_review = task_doc.get("status") == "awaiting_review"
                merge_only = self._is_merge_only(tid, task_doc, config)
                if not merge_only and len(active_running) >= config["max_sessions"]:
                    waits[tid] = f"all {config['max_sessions']} session places are in use"
                    continue
                if not merge_only:
                    self._refresh_refused_reason(state, tid, task_doc, config)
                if quota_paused and not merge_only:
                    waits[tid] = "no model has quota"
                    continue
                if not merge_only and is_awaiting_review:
                    wt_cand = self.run_dir / "worktrees" / tid
                    if self._review_blocked(
                        state,
                        task_doc,
                        config,
                        worktree=wt_cand if (wt_cand / ".git").exists() else None,
                    ):
                        waits[tid] = "no review model is free"
                        continue
                others = [h for h in active_holders if h != tid]
                holder = waves.owns_conflict(plan, tid, others, additive=additive)
                if holder:                      # a lease names the file; the rows of this pass save a read for each task
                    leased = self._lease_conflicts_in(fleet_leases, tid, task_doc.get("owns") or [], additive)
                    waits[tid] = f"{leased[0][1]} holds {leased[0][0]}" if leased else f"{holder} holds a path that this task owns"
                    continue
                leased = self._initial_lease_conflicts(tid, task_doc.get("owns") or [])
                if leased:
                    waits[tid] = f"{leased[0][1]} holds {leased[0][0]}"
                    continue
                if not merge_only and peer_snap.active_leases:
                    peer_hit = peer_coordination.find_peer_lease_conflict(
                        task_doc.get("owns") or [],
                        peer_coordination.blocking_leases(
                            peer_snap.active_leases, run_name=self.run_dir.name, task_id=tid,
                            awaiting_review=is_awaiting_review,
                        ),
                        additive=additive,
                    )
                    if peer_hit is not None:
                        lease, want, held = peer_hit
                        sig = (tid, lease.run_name, lease.task_id)
                        if sig not in self._peer_lease_logged:
                            self._peer_lease_logged.add(sig)
                            self.store.log(
                                "peer",
                                f"{tid}: deferred — peer {lease.run_name}:{lease.task_id} holds {held!r} (overlaps {want!r})",
                                task=tid,
                            )
                        waits[tid] = f"{lease.run_name}:{lease.task_id} holds {held}"
                        continue
                ahead = None if merge_only else peer_coordination.yields_to(
                    claims, task_doc.get("owns") or [], self._score_of(tid), additive=additive, not_run=self.run_dir.name)
                if ahead is not None and self._may_yield(tid):
                    waits[tid] = (f"{peer_coordination.YIELD_REASON}{ahead[1]} to {ahead[0].run_name}:{ahead[0].task_id}, "
                                  "which goes first")
                    continue
                if not merge_only and not is_awaiting_review:
                    level_cand, _ = rigor.effective(task_doc, config)
                    nxt_cand = rigor.next_stage(level_cand, task_doc.get("resume_after"))
                    att_cand = int(task_doc.get("attempts") or 0)
                    if nxt_cand is not None and nxt_cand.role in ("implement", "acceptance"):
                        impl_reason = models.blocked(
                            state, task_doc, cooldowns=self.cooldowns, role="implement", attempts=att_cand
                        )
                        if impl_reason:
                            if (
                                task_doc.get("status") != "waiting-model"
                                or task_doc.get("waiting_reason") != impl_reason
                            ):
                                self._task_update(tid, status="waiting-model", waiting_reason=impl_reason)
                            waits[tid] = "no implement model is free"
                            continue
                        if task_doc["status"] == "waiting-model":
                            if not implement_ahead and self._review_blocked(state, task_doc, config):
                                waits[tid] = "no review model is free"
                                continue
                    elif nxt_cand is not None and nxt_cand.role in ("review", "security", "verify"):
                        if task_doc["status"] == "waiting-model" and self._review_blocked(state, task_doc, config):
                            waits[tid] = "no review model is free"
                            continue
                if start_hold and not merge_only and not is_awaiting_review and self._task_services(task_doc):
                    waits[tid] = start_hold.text
                    continue
                if not merge_only and not is_awaiting_review and task_doc.get("gate_wait"):
                    needs_fn = getattr(self, "_task_service_needs", None)
                    need_gb, need_cpus = needs_fn(tid, task_doc) if callable(needs_fn) else (0.0, 0.0)
                    if need_gb > 0 or need_cpus > 0:
                        if not gate_checked:
                            gate_checked = True
                            gate_free_fn = getattr(self, "_gate_free", None)
                            free_now = gate_free_fn() if callable(gate_free_fn) else None
                            gate_free = [free_now[0], free_now[1]] if free_now is not None else None
                        if gate_free is not None:
                            if need_gb > max(gate_free[0], 0.0) + 1e-6 or need_cpus > max(gate_free[1], 0.0) + 1e-6:
                                reason = (f"needs {need_gb:g}G and {need_cpus:g} CPUs, GATE has "
                                          f"{max(gate_free[0], 0.0):.1f}G and {max(gate_free[1], 0.0):.1f} CPUs free")
                                log_gate_wait = getattr(self, "_log_gate_wait", None)
                                if callable(log_gate_wait):
                                    log_gate_wait(tid, reason, periodic_only=True)
                                waits[tid] = "waiting for GATE capacity"
                                continue
                            gate_free[0] -= need_gb
                            gate_free[1] -= need_cpus
                if task_doc.get("gate_wait"):
                    self._task_update(tid, gate_wait=None)
                    self.__dict__.setdefault("_gate_wait_logs", {}).pop(tid, None)
                thread = threading.Thread(target=self._run_task, args=(tid,), name=f"jbi-{tid}", daemon=True)
                self._running[tid] = thread
                running.append(tid)
                if not merge_only:
                    active_running.append(tid)
                if tid not in active_holders:
                    active_holders.append(tid)
                thread.start()
            self._record_not_started(plan, waits)
            for tid, why in waits.items():      # a task never keeps files while it waits for a file: two could wait for ever
                if peer_coordination.gate_keeps_files_until(plan["tasks"][tid]) and peer_coordination.waits_for_files(why):
                    self._end_gate_claim(tid)
                    self._release_paused_lease(tid)

    def _count_lease_waiters(
        self,
        plan: dict,
        candidates: Iterable[str],
        peer_snap: peer_coordination.PeerSnapshot | None,
        *,
        additive: Iterable[str] = (),
        live_leases: Iterable[dict] | None = None,
    ) -> dict[str, int]:
        """Count distinct in-run and peer tasks that wait for a path owned by each candidate."""
        tasks = plan.get("tasks") or {}
        cand_list = list(dict.fromkeys(candidates))
        if not cand_list:
            return {}
        this_run = self.run_dir.name if getattr(self, "run_dir", None) else ""
        additive_t = tuple(additive)
        lease_waits = getattr(self, "_lease_waits", None) or {}
        waiting_for_lease = getattr(self, "_waiting_for_lease", None) or set()

        live_owns_by_task: dict[str, list[str]] = {}
        for row in live_leases or ():
            if row.get("released_at") is None:
                tid_l = str(row.get("task_id") or "")
                if tid_l:
                    live_owns_by_task.setdefault(tid_l, []).extend(
                        str(p).strip() for p in (row.get("owns") or ()) if str(p).strip()
                    )

        in_run_waiters: list[tuple[str, set[str], tuple[str, ...]]] = []
        for other_id, other_doc in tasks.items():
            if not isinstance(other_doc, dict):
                continue
            holders: set[str] = set()
            paths: list[str] = []
            live_wait = lease_waits.get(other_id)
            if isinstance(live_wait, dict) and live_wait:
                paths.extend(str(p).strip() for p in live_wait if str(p).strip())
                holders.update(str(h).strip() for h in live_wait.values() if str(h).strip())
            if other_id in waiting_for_lease:
                paths.extend(str(p).strip() for p in (other_doc.get("owns") or ()) if str(p).strip())
            extracted = peer_coordination.extract_lease_wait(other_doc, tasks, additive=additive_t)
            if extracted is not None:
                holder_ref, wait_paths = extracted
                if holder_ref:
                    holders.add(holder_ref)
                paths.extend(wait_paths)
            if holders or paths:
                in_run_waiters.append((other_id, holders, tuple(dict.fromkeys(paths))))

        peer_waiters = getattr(peer_snap, "waiting_tasks", ()) if peer_snap is not None else ()
        counts: dict[str, int] = {}
        for tid in cand_list:
            cand_owns = tuple(dict.fromkeys([
                *(str(p).strip() for p in ((tasks.get(tid) or {}).get("owns") or ()) if str(p).strip()),
                *live_owns_by_task.get(tid, ()),
            ]))
            seen: set[tuple[str, str]] = set()
            qualified = f"{this_run}:{tid}" if this_run else ""
            for other_id, holders, wait_paths in in_run_waiters:
                if other_id == tid:
                    continue
                named_holder = tid in holders or (bool(qualified) and qualified in holders)
                if named_holder and (not wait_paths or any(not tracking_mod.is_additive_path(w, additive_t) for w in wait_paths)):
                    seen.add((this_run, other_id))
                elif cand_owns and wait_paths and any(
                    tracking_mod.paths_conflict(w, c, additive_t) for w in wait_paths for c in cand_owns
                ):
                    seen.add((this_run, other_id))
            for pw in peer_waiters:
                named_holder = bool(qualified) and pw.holder == qualified
                if named_holder and (not pw.paths or any(not tracking_mod.is_additive_path(w, additive_t) for w in pw.paths)):
                    seen.add((pw.run_name, pw.task_id))
                elif cand_owns and pw.paths and any(
                    tracking_mod.paths_conflict(w, c, additive_t) for w in pw.paths for c in cand_owns
                ):
                    seen.add((pw.run_name, pw.task_id))
            counts[tid] = len(seen)
        return counts

    def _record_not_started(self, plan: dict, waits: dict[str, str]) -> None:
        """Write why each ready task did not start (audit R9 d). A write wakes the scheduler, so only a
        changed reason is written, and a reason holds no number that changes by itself. Keep the first
        wait timestamp across reason changes so ready aging never resets.

        The timeline of a task in a GATE wait says "waiting for GATE capacity". When another reason keeps it from
        the start, one line tells that reason, one time until the next line about GATE."""
        changes, new = Changes(), {}
        for tid, task in (plan.get("tasks") or {}).items():
            existing = task.get("not_started")
            before = existing.get("reason") if isinstance(existing, dict) else None
            if waits.get(tid) != before:
                new[tid] = waits.get(tid)
                since = (existing.get("since") if isinstance(existing, dict) else None) or now()
                changes.set("plan", "tasks", tid, "not_started",
                            {"reason": waits[tid], "since": since} if tid in waits else None)
        if new:
            self.store.commit("task.not_started", changes, {"reasons": new})
        for tid, reason in new.items():
            told = self.__dict__.setdefault("_gate_reasons", {}).setdefault(tid, set())
            if (reason and plan["tasks"][tid].get("gate_wait") and reason not in told
                    and reason != "waiting for GATE capacity" and not service_hold.is_hold(reason)):
                told.add(reason)
                self.store.log("services", f"{tid}: does not wait for GATE now: {reason}", task=tid)

    def _release_long_model_waits(self, plan: dict) -> None:
        """Release the paths of a task that waits for a model for more than one hour.

        `Tracking.release` refuses a dirty worktree and a branch that is not at the recorded commit, and it
        parks the branch; `restore_worktree` attaches that commit again when the task continues. A refusal
        keeps the lease, and the next try comes one hour later. A task that waits for a human has released
        its lease already. A task in `awaiting_review` keeps its lease: the scheduler takes it back."""
        tasks = plan.get("tasks") or {}
        waiting = {tid for tid, t in tasks.items() if t.get("status") == "waiting-model"}
        self._model_wait_from = {tid: self._model_wait_from.get(tid, time.monotonic()) for tid in waiting}
        for tid, start in list(self._model_wait_from.items()):
            if time.monotonic() - start > MODEL_WAIT_LEASE_S:
                self._model_wait_from[tid] = time.monotonic()
                self._release_paused_lease(tid, model_wait=True)

    # ---- one task --------------------------------------------------------------------

    def _operator_fields(self, tid: str) -> dict:
        """The fields that `task.override`, `task.amend` and a change of ownership write, as they are now."""
        doc = self.store.read(f"/plan/tasks/{tid}")
        return {k: doc[k] for k in OPERATOR_FIELDS if k in doc} if isinstance(doc, dict) else {}

    def _fresh(self, task: dict) -> dict:
        """`task` with the present operator fields. The findings and the attempts of the thread stay.

        A thread waits for services, a model or GATE after it read the record (2026-12-31: W04-B8 got a brief
        without two files that it owned for two minutes)."""
        return {**task, **self._operator_fields(task["id"])}

    def _end_gate_claim(self, tid: str) -> bool:
        """Mark the claim of `tid` as ended. The same wait for GATE gets no new one: `_services_started` clears the mark."""
        if self.store.read(f"/plan/tasks/{tid}/gate_keeps_files") in (None, GATE_CLAIM_ENDED):
            return False
        self.store.commit("task.status", Changes().set("plan", "tasks", tid, "gate_keeps_files", GATE_CLAIM_ENDED),
                          {"task": tid})
        return True

    def _end_retry_claim(self, tid: str) -> None:
        """End the claim of a task that kept its files for a short retry or for GATE, and release its lease as before."""
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        if task.get("retry_keeps_files"):
            self.store.commit("task.status", Changes().set("plan", "tasks", tid, "retry_keeps_files", None), {"task": tid})
        if self._end_gate_claim(tid) or task.get("retry_keeps_files"):
            self._release_paused_lease(tid)

    def _task_update(self, tid: str, etype: str = "task.status", **values: object) -> None:
        if values.get("status") in ("ready", "paused", "request", "waiting-model", "failed", "blocked", "skipped"):
            self._end_retry_claim(tid)          # the task still says `ready` here
        with self._lock if "status" in values else contextlib.nullcontext():
            task = self.store.read(f"/plan/tasks/{tid}") or {}
            if (values.get("status") not in (None, "paused", "merged") and "needs_input" not in values
                    and task.get("status") == "paused" and self._waits_for_input(task)):
                # A late result of a task thread. Only `_change_park` takes a task out of a park.
                values["status"] = "paused"
            elif (values.get("status") not in (None, "paused", "merged", "skipped", "failed") and "paused_by" not in values
                    and task.get("status") == "paused" and sent_pause(task.get("paused_by")) and not self._open_input(task)):
                # Only an order ends an ordered pause (2027-01-02: I04-FX1). An open input parks the task itself.
                values["status"] = "paused"
            changes = Changes()
            for key, value in values.items():
                changes.set("plan", "tasks", tid, key, value)
            self.store.commit(etype, changes, {"task": tid})
        state = values.get("status")
        if state is not None and state != "request":
            self._close_stale_requests(tid, f"task is now {state}")
        if state not in ("skipped", "waiting-model"):
            target = {"request": "blocked", "ready": "queued"}.get(state, state)
            states = {r["id"]: r for r in self.tracking.fleet()["tasks"]}
            if tid in states and target in ("running", "verifying", "awaiting_review", "queued", "merging", "failed", "paused", "blocked", "abandoned"):
                if not (states[tid]["state"] == "merged" and target != "merged"):
                    if states[tid]["state"] == "abandoned" and target == "paused":
                        return
                    self.tracking.mark_task_state(tid, target)

    def _close_stale_requests(self, tid: str | None = None, reason: str = "task moved on") -> list[str]:
        """Close every open runtime request whose task no longer waits on it.

        A request is a wait state of one task. When the task leaves `request` (retried,
        merged, skipped, paused), nothing else closes the request, so it stays open
        and blocks wave checks and dashboards forever (2026-12-04: 9 open requests on
        four merged Wave 5 tasks). Every status change calls this with the task id, and
        the start sweep calls it with no id. A request in an ownership or env wait keeps
        its task in `request`, so it is never closed here. Return the closed ids."""
        with self._lock:
            plan = self.store.read("/plan") or {}
            tasks = plan.get("tasks") or {}
            closed: list[str] = []
            changes = Changes()
            for rid, req in (self.store.read("/requests") or {}).items():
                if not isinstance(req, dict) or req.get("status") != "open" or req.get("owner") != "runtime":
                    continue
                target = req.get("task")
                if not target or (tid is not None and target != tid):
                    continue
                task = tasks.get(target)
                if task is not None and task.get("status") == "request":
                    continue
                if (task is not None and req.get("kind") == "needs-input" and task.get("status") == "paused"
                        and task.get("needs_input")):
                    continue                    # a parked task waits on this request until its input exists
                changes.replace("requests", rid, "status", "superseded")
                changes.set("requests", rid, "closed_reason", reason)
                closed.append(rid)
            if closed:
                self.store.commit("request.answered", changes, {"requests": closed})
                self.store.log("request", f"closed {len(closed)} stale request(s): {', '.join(closed[:6])} ({reason})")
            return closed

    def _run_task(self, tid: str) -> None:
        self.__dict__.setdefault("_pause_stops", set()).discard(tid)    # a stop that came too late for the last thread
        try:
            self._run_task_body(tid)
            if hasattr(self, "_infra_retries"):
                self._infra_retries.pop(tid, None)
        except wt.SaveError as error:           # nothing was deleted: the same stage runs again later
            self._save_failed(tid, error)
        except (tracking_mod.LeaseError, wt.GitError) as error:
            note = f"{type(error).__name__}: {error}"
            if self._stopping in ("quit", "kill", "standdown"):     # the signal of a stop ends each git command too
                self.store.log("task", f"{tid}: a stop ended its work: {note[:300]}", task=tid)
                return
            if not hasattr(self, "_infra_retries"):
                self._infra_retries: dict[str, int] = {}
            retries = self._infra_retries.get(tid, 0) + 1
            self._infra_retries[tid] = retries
            try:
                now_task = self.store.read(f"/plan/tasks/{tid}") or {}
                # Keep the review findings: the next attempt still needs them.
                kept = [f for f in now_task.get("findings") or [] if not str(f).startswith("self-heal infra retry")]
                if self._halted(tid):       # a git error must not cancel a pause (2026-12-25: S03-F1a) or a skip
                    self._infra_retries.pop(tid, None)
                    self.store.log("task", f"{tid} stays {now_task.get('status')} after an infra error: {note[:300]}", task=tid)
                elif retries <= 3:
                    self._task_update(tid, status="ready",
                                      findings=[f"self-heal infra retry {retries}/3: {note[:1800]}", *kept][:100])
                    self.store.log("task", f"{tid} infra error (retry {retries}/3): {note[:300]}", task=tid)
                else:
                    self._task_update(tid, status="failed", findings=[note[:2000]])
                    self.store.log("task", f"{tid} failed after {retries - 1} infra retries: {note[:300]}", task=tid)
            except Exception:
                pass
        except Exception as error:              # a failed task is marked, never re-admitted in a loop
            note = f"{type(error).__name__}: {error}"
            try:
                self._task_update(tid, status="failed", findings=[note[:2000]])
                self.store.log("task", f"{tid} failed: {note[:300]}", task=tid)
            except Exception:
                pass
        finally:
            self.__dict__.setdefault("_in_merge", set()).discard(tid)
            self._drop_turn(tid)
            self._end_task_services(tid)        # a lease never outlives its task
            if tid in self._pause_stops:
                self._end_pause_stop(tid)
            self._release_paused_lease(tid, include_skipped=True)   # no lease once the session ends
            if not self._stopping:
                self.wake()

    def _end_pause_stop(self, tid: str) -> None:
        """Keep the work of a session that `task.pause` with `stop` ended, so that its lease can go.

        The branch gets the edits of owned files. A saved ref gets an open merge and each other edit."""
        worktree = self.run_dir / "worktrees" / tid
        try:
            if (worktree / ".git").exists() and wt.current_branch_or_none(worktree) == f"jbi/{tid}":
                wt.abort_merge(worktree, interrupted=True)
                if wt.dirty_paths(worktree):
                    task = self.store.read(f"/plan/tasks/{tid}") or {}
                    sha = wt.commit_owned(worktree, f"{tid}: work in progress (operator pause)",
                                          task.get("owns") or [], reads=task.get("reads") or [])
                    if sha:
                        self._task_update(tid, commit=sha)
                        self.tracking.record_commit(tid, sha)
                    wt.discard_changes(worktree)
        except Exception as error:              # the edits stay in the worktree, and so does the lease
            self.store.log("task", f"{tid}: uncommitted work preserved: {error}", task=tid)
        with self._lock:
            self._pause_stops.discard(tid)
            # A resume can come before the thread ends, and a stage then wrote its own status.
            working = ("running", "verifying") if tid in self._handovers else ("running", "verifying", "queued", "merging")
            if self.store.read(f"/plan/tasks/{tid}/status") in working:
                self._task_update(tid, status="ready")

    def _save_failed(self, tid: str, error: wt.SaveError) -> None:
        """Try later: `save_faults` makes the next run prove a save before a session starts (`_finish_reverts`).
        After SAVE_PROBES failed tries, or at the limit of sessions, one request opens and no code answers it."""
        self._drop_reserved_slot(tid)
        self._owe_revert(tid, error)
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        passed = self._stage_position.get(tid, (None, task.get("resume_after")))[1]
        faults, sessions = int(task.get("save_faults") or 0) + 1, self._task_dispatch_count(tid, task)
        self._task_update(tid, save_faults=faults, resume_after=passed)
        if faults <= SAVE_PROBES and sessions < rigor.MAX_TOTAL_DISPATCHES:
            return self._defer_infra_fault(tid, passed, passed or "start", "work could not be saved", str(error))
        with self._lock:
            if not self._halted(tid):
                self._post_request(tid, f"r-{tid}-save", f"{tid}: JBI cannot save the work in {self.run_dir / 'worktrees' / tid}",
                                   f"{error}\n{faults} failures in a row, {sessions} model sessions. No file was deleted. Repair "
                                   "the folder or the disk, then resume.", kind="environment", reason="work could not be saved",
                                   options=["resume", "retry", "skip", "pause"])

    def _stage_provider(self, tid: str, stage: str, attempt: int) -> str | None:
        """The provider that ran one stage, read from its session record.

        The stage record names the provider so a reader can see which one ran each
        stage. The session record already holds it, so the stage tuple that
        `_run_stage` returns keeps its shape.
        """
        return self.store.read(f"/sessions/s-{tid}-{stage}-{attempt + 1}/provider")

    def _run_task_body(self, tid: str) -> None:
        self._stage_position.pop(tid, None)
        for name in ("_gate_paused", "_in_merge"):
            self.__dict__.setdefault(name, set()).discard(tid)
        stops = self.__dict__.setdefault("_pause_stops", set())
        task = self.store.read(f"/plan/tasks/{tid}")
        # A PINNED task waits for its model. FOUNDER ORDER 2026-11-17: a pin is a
        # hard rule, so a task that pins a model runs on that model or waits. It
        # never falls back to the cascade. The check sits before the worktree is
        # made and before the first stage runs, so a waiting task starts no agent
        # and leaves nothing behind. The task is not failed: the scheduler admits
        # it again on a later pump, once the provider is usable.
        config_now = self.store.read("/config") or {}
        state_now = self.store.snapshot()[1]
        implement_ahead_now = self._implement_ahead_enabled(config_now)
        was_awaiting_review = task.get("status") == "awaiting_review"
        parked_sha = str(task.get("awaiting_review_commit") or "").strip() or None
        if not self._is_merge_only(tid, task, config_now):
            if was_awaiting_review:
                wt_existing = self.run_dir / "worktrees" / tid
                rev_reason = self._review_blocked(
                    state_now,
                    task,
                    config_now,
                    worktree=wt_existing if (wt_existing / ".git").exists() else None,
                )
                if rev_reason:
                    if task.get("waiting_reason") != rev_reason:
                        self._task_update(tid, waiting_reason=rev_reason)
                    return
            else:
                level_now, _ = rigor.effective(task, config_now)
                nxt_now = rigor.next_stage(level_now, task.get("resume_after"))
                att_now = int(task.get("attempts") or 0)
                reason: str | None = None
                if nxt_now is not None and nxt_now.role in ("implement", "acceptance"):
                    reason = models.blocked(
                        state_now, task, cooldowns=self.cooldowns, role="implement", attempts=att_now
                    )
                    if reason is None and not implement_ahead_now:
                        reason = self._review_blocked(state_now, task, config_now)
                elif nxt_now is not None and nxt_now.role in ("review", "security", "verify"):
                    reason = self._review_blocked(state_now, task, config_now)
                if reason:
                    # Write only on a change. The scheduler offers a waiting task again on
                    # every pump, and a write on each pump would wake the scheduler again
                    # and spin. An unchanged wait is silent.
                    if task.get("status") != "waiting-model" or task.get("waiting_reason") != reason:
                        self._task_update(tid, status="waiting-model", waiting_reason=reason)
                        self.store.log("task", f"{tid} waits: {reason}", task=tid)
                    return
        base = wt.head(self.repo, self.base_branch)
        if base is None:
            raise wt.GitError(f"base branch {self.base_branch} has no commit")
        existing = self.tracking.get_task(tid)
        if existing is not None:
            if existing.get("state") == "merged":
                merges = [m for m in self.tracking.fleet()["merges"] if m["task_id"] == tid]
                squash_sha = merges[-1]["squash_sha"] if merges else (existing.get("head_commit") or "")
                stages = dict(task.get("stages") or {})
                stages.setdefault("merge", {"status": "passed", "detail": f"merged {squash_sha[:12]}", "model": None})
                merged_ch = (Changes()
                             .set("plan", "tasks", tid, "status", "merged")
                             .set("plan", "tasks", tid, "commit", squash_sha)
                             .set("plan", "tasks", tid, "stages", stages)
                             .set("plan", "tasks", tid, "findings", []))
                if _has_open_review_findings(task.get("open_review_findings")):
                    merged_ch.set("plan", "tasks", tid, "open_review_findings", {})
                self.store.commit("task.merged", merged_ch, {"task": tid})
                self._progress()
                return
            base = existing["base_commit"]
        if not self._capability_preflight(tid):
            return
        wt_target = self.run_dir / "worktrees" / tid
        wt_existed_before = (wt_target / ".git").exists()
        branch_name = f"jbi/{tid}"
        parked_refs_before = [
            ref for ref in wt.git(self.repo, "for-each-ref", "--format=%(refname)", "refs/heads/jbi-parked/", check=False).splitlines()
            if ref.removeprefix("refs/heads/jbi-parked/").startswith(f"{tid}-")
        ]
        branch_existed_before = (
            wt.head(self.repo, branch_name) is not None
            or bool(parked_refs_before)
            or (wt_existed_before and wt.current_branch_or_none(wt_target) == branch_name)
        )
        expected_restore_head = (
            None
            if (was_awaiting_review and not branch_existed_before)
            else (existing or {}).get("head_commit")
        )
        planned = str(task.get("commit") or "")
        heads = [wt.head(self.repo, ref) for ref in parked_refs_before]
        if (expected_restore_head == base and wt.head(self.repo, branch_name) is None
                and planned and planned != base and heads.count(planned) == 1 and base not in heads):
            # The record names the empty base, and one parked branch holds the commit of the plan.
            self.store.log("task", f"{tid}: the parked branch at {planned[:10]} holds the work; the record named the base",
                           task=tid)
            expected_restore_head = planned
        worktree = wt.restore_worktree(self.repo, tid, base, self.run_dir / "worktrees",
                                       expected_head=expected_restore_head)
        wt.pin_git_metadata(worktree, self.repo)
        wt.abort_merge(worktree, interrupted=True)          # a killed run leaves its merge open
        setup_cmds = self.store.read("/config/worktree_setup_commands") or ()
        wt.prepare_worktree(worktree, repo=self.repo, setup_commands=setup_cmds, cache_key=base,
                            log=self._tool_log(tid))
        if not self._acquire_task_lease_or_wait(tid, worktree):
            return
        self._recover_lost_commit(tid, worktree, base, str(task.get("commit") or ""))
        head_now = wt.head(worktree, "HEAD")
        if head_now:
            self.tracking.record_commit(tid, head_now)
        findings: list[str] = task.get("findings") or []
        stage_name: str | None = task.get("resume_after")
        permanent_reroutes = 0
        transient_reroutes = 0
        exhaustion_reroutes = 0
        last_synced_attempt = -1
        tried_base: str | None = None
        last_implement_model: str | None = None
        implement_commits: set[str] = set()   # commits the implement stage made or a hit restored
        if was_awaiting_review:
            level_resume, _ = rigor.effective(task, self.store.read("/config") or {})
            pipe_names = [s.name for s in rigor.pipeline(level_resume)]
            has_acceptance = "acceptance" in pipe_names
            branch_lost = (
                not branch_existed_before
                or head_now is None
                or (parked_sha is not None and head_now == base and parked_sha != base)
            )
            if branch_lost:
                stage_name = None
                self._task_update(
                    tid,
                    status="running",
                    resume_after=None,
                    awaiting_review_commit=None,
                    awaiting_review_since=None,
                    waiting_reason=None,
                )
                self.store.log("task", f"{tid}: branch lost while awaiting_review; re-running implement", task=tid)
            elif wt_existed_before and parked_sha and head_now == parked_sha:
                stage_name = "acceptance" if has_acceptance else "implement"
                last_synced_attempt = int(task.get("attempts", 0) or 0)
                self._task_update(
                    tid,
                    status="verifying",
                    resume_after=stage_name,
                    waiting_reason=None,
                )
                self.store.log(
                    "task",
                    f"{tid}: resuming from awaiting_review directly to review gates at {head_now[:10]}",
                    task=tid,
                )
            else:
                stage_name = "implement" if has_acceptance else None
                last_synced_attempt = int(task.get("attempts", 0) or 0)
                self._task_update(
                    tid,
                    status="verifying",
                    commit=head_now,
                    resume_after=stage_name,
                    awaiting_review_commit=None,
                    awaiting_review_since=None,
                    waiting_reason=None,
                )
                why_rerun = "worktree recreated" if not wt_existed_before else "worktree HEAD moved"
                self.store.log(
                    "task",
                    f"{tid}: {why_rerun} while awaiting_review; re-running acceptance at {(head_now or '')[:10]}",
                    task=tid,
                )
        while not self._stopping or self._stopping == "finish":
            self._in_merge.discard(tid)
            task = self.store.read(f"/plan/tasks/{tid}")
            if self._halted(tid):     # stop after the current stage; keep progress
                self._task_update(tid, resume_after=stage_name)
                return
            level, profile = rigor.effective(task, self.store.read("/config"))
            self._stage_position[tid] = (level, stage_name)
            self._finish_reverts(tid, worktree)
            cur_attempts = int(task.get("attempts", 0) or 0)
            base_now = self._sync_base_branch(level)
            if last_synced_attempt == -1 and self._still_in_ci(tid, task, worktree, base_now):
                last_synced_attempt, stage_name = cur_attempts, rigor.pipeline(level)[-2].name
                self.store.log("ci", f"{tid}: CI still holds this head; the task waits for it with no new commit", task=tid)
            elif last_synced_attempt == -1 and (due := rigor.next_stage(level, stage_name)) and due.role != "merge":
                # `_restore_handovers` made a key, but an earlier stage is due. The key would keep the files of the
                # task for ever. The merge step reads the open record and makes the key again.
                # While a lane tests the pull request it can still merge, so the key stays until the lane ends.
                bound = self._handovers.get(tid)
                if bound is not None and self._ci_place(bound.pr_number) == "lane":
                    self._lane_keys.add(tid)
                else:
                    self._handovers.pop(tid, None)
            elif cur_attempts == last_synced_attempt:
                # The base can move during a long stage. The merge step has its own check.
                due = rigor.next_stage(level, stage_name)
                why = (wt.base_change_matters(worktree, f"origin/{base_now}", task.get("owns") or [])
                       if due is not None and due.role != "merge" and (worktree / ".git").exists() else None)
                tip = wt.head(worktree, f"origin/{base_now}") if why else None
                if why and tip != tried_base:
                    self.store.log("git", f"{tid}: {base_now} moved and {why}; merge it before {due.name}", task=tid)
                    tried_base = tip            # a merge that fails is tried one time for each tip
                    last_synced_attempt = -2
                    if due.role != "implement":
                        stage_name = "implement"        # acceptance runs again on the merged tree
            if cur_attempts != last_synced_attempt:
                last_synced_attempt = cur_attempts
                # Only finished and approved code takes a turn. Other work would hold it for hours.
                # Approved code with no finding is finished too: a stop during its merge clears the stage.
                finished = task.get("full_review_passed") and (stage_name is not None or not findings)
                if finished and not self._take_turn(tid, worktree, base_now):
                    if not self._leave_refused(tid, stage_name):
                        self._task_update(tid, resume_after=stage_name)
                    return
                synced, sync_findings = self._sync_with_origin_base(
                    tid, worktree, self._sync_base_branch(level)
                )
                # A pause can come during the sync. Without this check the next stage started an agent for
                # the paused task, and that agent held the paths of a waiting task (2026-12-25: S03-B1b).
                # A stop of the session can end the sync too, also when a resume came after it: a new thread starts here.
                if self._leave_refused(tid, stage_name):
                    return
                if self._halted(tid) or tid in stops:
                    self._task_update(tid, resume_after=stage_name)
                    return
                broken = "" if synced else _host_fault_of(sync_findings)
                if broken:
                    self._defer_infra_fault(tid, stage_name, "sync", str(_infra_fault("merge", broken)), broken)
                    return
                if not synced:
                    findings = [*sync_findings, *[f for f in findings if f not in sync_findings]][:100]
                    stage_name = None
                    if self._stopping in (None, "finish"):      # a stop ended the sync: the restart does it again
                        # A crash after this line must not start at the old position. An implement session is due.
                        self._task_update(tid, resume_after=None, stage=None, findings=findings)
                else:
                    task = self.store.read(f"/plan/tasks/{tid}") or task
            stage = rigor.next_stage(level, stage_name)
            self._stage_position[tid] = (level, stage_name)
            self._finish_reverts(tid, worktree)         # the sync can owe one
            if stage is None and tid in self._handovers:
                if self._merge(tid, level, worktree):
                    self._reclaim_worktree(tid, worktree)
                    self._progress()
                elif tid in self._base_conflict:
                    self._base_conflict.discard(tid)
                    if not self._back_to_acceptance(tid):
                        return
                    stage_name, last_synced_attempt = "implement", -2
                    continue
                self._leave_refused(tid, rigor.pipeline(level)[-2].name)
                return
            if stage is None:
                self._reclaim_worktree(tid, worktree)
                return
            if not self._needs_env_preflight(
                    tid, self.store.read(f"/plan/tasks/{tid}") or task, resume_after=stage_name):
                return                      # a command named the input while the task ran
            if (task.get("diagnosis") or {}).get("due"):        # also when a restart kept a later stage position
                self._diagnose(tid, task, worktree)
                return
            if stage.role == "implement" and task.get("method_review") == "due":
                method = self._review_method(tid, task, worktree, stage_name)
                if method is None:
                    return
                findings = [*method, *findings]
                task = self.store.read(f"/plan/tasks/{tid}") or task
            if stage.role in ("review", "security", "verify"):
                cfg_cur = self.store.read("/config") or {}
                state_cur = self.store.snapshot()[1]
                rev_block = self._review_blocked(state_cur, task, cfg_cur, worktree=worktree)
                if rev_block:
                    if self._implement_ahead_enabled(cfg_cur):
                        self._park_awaiting_review(tid, worktree, stage_name, stage.name, rev_block)
                        return
                    self._pause_task_for_quota(tid, stage_name, rev_block)
                    return
            if stage.role == "merge" and not self._work_was_checked(tid, level, worktree):
                if not self._back_to_acceptance(tid):
                    return
                stage_name, findings, last_synced_attempt = "implement", [], -2
                continue
            if stage.role == "merge" and not task.get("full_review_passed"):
                head_rev = wt.head(worktree, "HEAD") or task.get("commit")
                self._task_update(
                    tid,
                    full_review_passed=True,
                    full_review_commit=head_rev,
                    awaiting_review_commit=None,
                    awaiting_review_since=None,
                )
                task = self.store.read(f"/plan/tasks/{tid}") or task
            key = self._taskkey(tid, stage, base, findings)
            escalated_implement = bool(stage.role == "implement" and task.get("frontier_escalate"))
            hit = None if escalated_implement else taskkey.consult(self._task_cache, key, stage, repo=self.repo, worktree=worktree)
            stage_t0 = time.monotonic()
            gate_res: dict[str, tuple[bool, str]] | None = None
            if hit is not None:
                ok, detail, model, stage_head = True, hit.detail, hit.model, hit.commit
                if stage.name == "implement":
                    # Cache restoration changes the leased branch. Record its exact head.
                    self._task_update(tid, commit=hit.commit)
                    self.tracking.record_commit(tid, hit.commit)
                    if hit.commit:
                        implement_commits.add(str(hit.commit))
                elif stage.name == rigor.REVIEW_CASCADE_STAGE:      # the merge step reads the record of each gate
                    self._task_update(tid, failed_gates=[], gate_base_commit=hit.commit, passed_gates={
                        gate.name: hit.commit for gate in self._required_gates(task, level, worktree)})
                self.store.log("task", f"{tid}: {detail}", task=tid)
            else:
                diff_only_stage = (
                    stage.role in ("review", "security")
                    and (stage.name != rigor.DRY_RUN_STAGE or not self._needs_llm_dry_run(task))
                )
                if stage.role == "merge" or diff_only_stage:
                    self._end_task_services(tid)        # diff-only reviews and merge hold no service
                elif stage.role == "implement" and self._unresolved_conflict_files(worktree):
                    # A host sync committed conflict markers for the agent to resolve. A service
                    # built from that tree cannot start, so it must never gate the resolver.
                    self._end_task_services(tid)
                    self.store.log("services", f"{tid}: services held until the conflict markers "
                                   f"are resolved: {', '.join(self._unresolved_conflict_files(worktree)[:5])}",
                                   task=tid)
                elif stage.role != "acceptance":
                    self._reserve_model_slot(tid, stage)
                    if not self._stopping and self._paused_before_agent(tid):
                        self._drop_reserved_slot(tid)
                        self._task_update(tid, resume_after=stage_name)
                        return
                    failed = self._start_task_services(tid, worktree)
                    gate_retry = 0
                    gate_waited = 0.0
                    gate_t0: float | None = None
                    while failed and self._is_transient_gate_refusal(failed) and not self._stopping and not self._paused_before_agent(tid):
                        self._drop_reserved_slot(tid)       # another task can use the model during this wait
                        now_m = time.monotonic()
                        if gate_t0 is None:
                            gate_t0 = now_m
                        release_after = float(getattr(self, "_gate_release_after", GATE_RELEASE_AFTER_S))
                        if service_hold.is_hold(failed) or (
                                gate_retry > 0 and max(gate_waited, now_m - gate_t0) >= release_after):
                            self._defer_for_gate_capacity(tid, stage_name, failed, worktree)
                            return
                        self._log_gate_wait(tid, failed)
                        gate_backoff = getattr(self, "_gate_backoff", None)
                        delay = (gate_backoff(gate_retry) if callable(gate_backoff)
                                 else float(getattr(self, "_gate_retry_interval", 20.0)))
                        gate_retry += 1
                        gate_waited += self._sleep_gate_backoff(tid, delay)
                        if self._stopping:
                            return
                        if self._paused_before_agent(tid):
                            self._task_update(tid, resume_after=stage_name)
                            return
                        self._reserve_model_slot(tid, stage)
                        if self._stopping:
                            self._drop_reserved_slot(tid)
                            return
                        if self._paused_before_agent(tid):
                            self._drop_reserved_slot(tid)
                            self._task_update(tid, resume_after=stage_name)
                            return
                        failed = self._start_task_services(tid, worktree)
                    if not failed:
                        self.__dict__.setdefault("_gate_wait_logs", {}).pop(tid, None)
                    if failed and self._paused_before_agent(tid):
                        self._drop_reserved_slot(tid)
                        self._task_update(tid, resume_after=stage_name)
                        return
                    if failed and (self._stopping or "the run is stopping" in failed):
                        self._drop_reserved_slot(tid)
                        return      # the stop refused the service, not the host; the next start runs the stage again
                    if failed and stage.role == "implement" and self._own_code_stops_service(tid, worktree, failed):
                        # Only the agent can repair its own code, so a retry of the start never helps.
                        self.store.log("services", f"{tid}: the code of the task stops a service at start; the agent "
                                       f"gets the error: {failed.splitlines()[0][:200]}", task=tid)
                        findings = [f"A service does not start from your present code. Repair this first, then start it "
                                    f"with the `services` tool: {_clip_middle(failed)}", *findings][:100]
                        failed = None
                    if failed:
                        self._drop_reserved_slot(tid)
                        self._defer_infra_fault(tid, stage_name, stage.name, "service did not start", failed)
                        return
                fresh = self._fresh(task)
                if fresh != task:
                    task, key = fresh, self._taskkey(tid, stage, base, findings)    # the old key names the old task
                if stage.role == "implement":
                    self._keyed[tid] = {"key": key, "args": (tid, stage, base, findings),
                                        "fields": {k: task[k] for k in OPERATOR_FIELDS if k in task}}
                stage_head = wt.head(worktree, "HEAD")
                try:
                    ok, detail, model = self._run_stage(task, stage, level, worktree, findings)
                finally:
                    key = self._keyed.pop(tid, {"key": key})["key"]     # of the record that the session used
                    self._drop_reserved_slot(tid)           # a stage that ran no agent did not take it
                    if stage.name == rigor.REVIEW_CASCADE_STAGE:
                        gate_res = self.__dict__.setdefault("_last_gate_results", {}).pop(tid, None)
            if stage.role == "implement":
                now_doc = self.store.read(f"/plan/tasks/{tid}") or task
                detail = briefs.person_text(detail, self._declared_names(tid, now_doc), now_doc.get("receipt") or "none", passed=ok)
            deferred_gate = getattr(self, "_gate_deferred", {}).pop(tid, None)
            if deferred_gate is not None:
                self._defer_for_gate_capacity(tid, stage_name, deferred_gate, worktree)
                return
            if self._leave_refused(tid, stage_name):
                return
            if tid in self._base_conflict:
                self._base_conflict.discard(tid)
                if not ok:
                    if not self._back_to_acceptance(tid):
                        return
                    stage_name, findings, last_synced_attempt = "implement", [], -2
                    continue
            if stage.role == "implement" and model:
                last_implement_model = model
            stage_dt = time.monotonic() - stage_t0
            if self._stopping in ("quit", "kill", "standdown"):
                return
            if not ok:
                self._stage_position[tid] = (level, None)      # a failed stage can need a new implement attempt
                self._drop_turn(tid)
            if self._is_task_interrupted_by_pause(tid):
                if tid in getattr(self, "_model_switch_preempted", ()):
                    updates_sw: dict[str, Any] = {"status": "ready", "resume_after": stage_name}
                    if not self._frontier_escalation_available():
                        updates_sw["frontier_escalate"] = False
                    self._task_update(tid, **updates_sw)
                else:
                    self._task_update(tid, resume_after=stage_name)
                return
            try:
                self.metrics.record_stage(
                    tid, stage.name, role=stage.role, attempt=int(task.get("attempts", 0) or 0),
                    ok=ok, duration_s=stage_dt, detail=detail, model=model,
                    provider="cache" if hit is not None else self._stage_provider(tid, stage.name, task.get("attempts", 0)),
                    cache_hit=hit is not None, gate_results=gate_res,
                )
            except Exception:
                pass
            if stage.name != rigor.REVIEW_CASCADE_STAGE:
                # The start of a run reads this commit: without it, a restart sent a commit that CI had
                # refused back to the merge step and skipped the fix (2026-12-25: S03-B3a).
                refused = {} if stage.role == "implement" or ok and stage.name != "review-1" else {
                    "reviewed_commit": stage_head if ok else wt.head(worktree, "HEAD")}
                stage_ch = Changes().set(
                    "plan", "tasks", tid, "stages",
                    {**(task.get("stages") or {}),
                     stage.name: {"status": "passed" if ok else "failed",
                                  "detail": detail[:2000], "model": model, **refused,
                                  "provider": self._stage_provider(
                                      tid, stage.name, task.get("attempts", 0))}},
                )
                if stage.role in ("review", "security") and stage.name != rigor.DRY_RUN_STAGE:
                    if ok:
                        if _has_open_review_findings(task.get("open_review_findings")):
                            cur_open = _read_open_review_findings(
                                self.store.read(f"/plan/tasks/{tid}/open_review_findings")
                            )
                            next_open = _apply_gate_outcomes(cur_open, {stage.name: ("passed", detail)})
                            if next_open != cur_open:
                                stage_ch.set("plan", "tasks", tid, "open_review_findings", next_open)
                    elif _is_review_findings_verdict(stage, [detail], model=model):
                        raw_cur = (
                            self.store.read(f"/plan/tasks/{tid}/open_review_findings")
                            if _has_open_review_findings(task.get("open_review_findings"))
                            else {}
                        )
                        cur_open = _read_open_review_findings(raw_cur)
                        next_open = _apply_gate_outcomes(cur_open, {stage.name: ("verdict", detail)})
                        if next_open != cur_open:
                            stage_ch.set("plan", "tasks", tid, "open_review_findings", next_open)
                self.store.commit("task.stage", stage_ch, {"task": tid})
            if tid not in self._guard_failed and self._input_case(tid, stage, ok, detail, level):
                self._emit_task_terminal_metrics(tid, "request")
                return
            if ok:
                if task.get("infra_faults"):
                    self._task_update(tid, infra_faults=0, infra_retry_at=None)
                if stage.role == "merge":
                    self._reclaim_worktree(tid, worktree)
                    self._progress()
                    return
                if stage.name == "implement" and not hit and (worktree / ".git").exists():
                    pinned_impl = wt.task_git(worktree)
                    refreshed_after = self._maybe_refresh_derived_pins(tid, worktree, pinned_impl)
                    if refreshed_after:
                        self._note_host_touched(tid, refreshed_after)
                self._record_hit(tid, key, stage, ok, detail, model, worktree)
                if stage.name == "implement" and not hit:
                    made = wt.head(worktree, "HEAD")
                    if made:
                        implement_commits.add(made)
                if stage.name == "implement" and (worktree / ".git").exists():
                    prune_fn = getattr(self, "_prune_unedited_owns", None)
                    if callable(prune_fn):
                        prune_fn(tid, worktree, level)
                # Parallel post-acceptance gates run together inside the review-cascade
                # barrier, so advance past the whole parallel group on pass.
                stage_name, findings = stage.name, []
                if stage.name == rigor.REVIEW_CASCADE_STAGE:
                    gate_stages = rigor.parallel_gate_stages(level)
                    if gate_stages:
                        stage_name = gate_stages[-1].name
                cur_doc = self.store.read(f"/plan/tasks/{tid}") or task
                if (
                    hit is not None
                    and stage.name == rigor.REVIEW_CASCADE_STAGE
                    and _has_open_review_findings(cur_doc.get("open_review_findings"))
                ):
                    self._task_update(tid, open_review_findings={})
                    cur_doc = self.store.read(f"/plan/tasks/{tid}") or cur_doc
                esc_count = int(cur_doc.get("frontier_escalation_count", 0) or 0)
                esc_stage = cur_doc.get("frontier_escalation_stage")
                esc_flag = bool(cur_doc.get("frontier_escalate"))
                if esc_count > 0 or esc_flag:
                    cur_idx = rigor.stage_index(level, stage.name)
                    esc_idx = rigor.stage_index(level, str(esc_stage or "")) if esc_stage else -1
                    if esc_stage is None or esc_idx < 0 or cur_idx >= esc_idx:
                        self._task_update(
                            tid,
                            frontier_escalation_count=0,
                            frontier_escalate=False,
                            frontier_escalation_stage=None,
                        )
                    elif esc_flag and stage.role == "implement":
                        self._task_update(tid, frontier_escalate=False)
                if cur_doc.get("full_review_passed") and len(rigor.pipeline(level)) >= 2:
                    pre_merge_name = rigor.pipeline(level)[-2].name
                    if stage.name in ("acceptance", "verify"):
                        head_rev = wt.head(worktree, "HEAD")
                        if (head_rev and head_rev == cur_doc.get("full_review_commit")
                                and self._work_was_checked(tid, level, worktree)):
                            stage_name = pre_merge_name
                            self.store.log(
                                "task",
                                f"{tid}: HEAD matches full_review_commit ({head_rev[:9]}); advancing from {stage.name} to merge",
                                task=tid,
                            )
                    elif stage.name == rigor.REVIEW_CASCADE_STAGE:
                        head_rev = wt.head(worktree, "HEAD") or cur_doc.get("commit")
                        self._task_update(tid, full_review_commit=head_rev)
                        if not self._dry_run_is_red(tid, level, worktree):      # else the dry run comes next
                            stage_name = pre_merge_name
                        self.store.log(
                            "task",
                            f"{tid}: post-review delta passed parallel gates; advancing to merge",
                            task=tid,
                        )
                if self.store.read(f"/plan/tasks/{tid}/status") == "paused":
                    self._task_update(tid, resume_after=stage_name)
                    return
                continue
            guard_failed = tid in self._guard_failed
            self._guard_failed.discard(tid)
            max_dispatches = int(getattr(rigor, "MAX_TOTAL_DISPATCHES", 25))
            cur_doc_cap = self.store.read(f"/plan/tasks/{tid}") or task
            total_dispatches = self._task_dispatch_count(tid, cur_doc_cap)
            if total_dispatches > max_dispatches:
                cap_attempts = int(cur_doc_cap.get("attempts", 0) or 0)
                cap_findings = _summarize_findings(detail)
                self.store.log(
                    "task",
                    f"{tid}: hard dispatch cap exceeded ({total_dispatches} > {max_dispatches}); escalating to request",
                    task=tid,
                )
                self._open_request(
                    tid,
                    cap_attempts,
                    [f"hard dispatch cap exceeded ({total_dispatches} > {max_dispatches})", *cap_findings[:9]],
                    reason=f"{total_dispatches} model sessions (limit {max_dispatches})",
                )
                self._emit_task_terminal_metrics(tid, "request")
                return
            if not guard_failed and _permanent_model_error(detail) and permanent_reroutes < PERMANENT_REROUTE_LIMIT:
                # A retired model is a run defect, not task work: `_maybe_cool_lane`
                # already cooled the lane for the whole run, so the same stage re-runs
                # on the next lane. The attempt budget, the findings, and the resume
                # point stay untouched, because the failover must never read as task
                # failure. Past the bound the failure counts like any other, so a run
                # whose every lane is retired still escalates.
                permanent_reroutes += 1
                continue
            if not guard_failed:
                exhausted_ev = exhaustion_mod.detect_exhaustion(detail, now=datetime.now(timezone.utc))
                if exhausted_ev is not None:
                    cur_state = self.store.snapshot()[1]
                    cur_cfg = cur_state.get("config") or {}
                    cur_task = self.store.read(f"/plan/tasks/{tid}") or task
                    block_reason = (
                        self._review_blocked(cur_state, cur_task, cur_cfg, worktree=worktree)
                        if stage.role in ("review", "security", "verify")
                        else models.blocked(
                            cur_state, cur_task, cooldowns=self.cooldowns,
                            role=stage.role, stage=stage.name, attempts=cur_attempts,
                        )
                    )
                    if block_reason:
                        if stage.role in ("review", "security", "verify") and self._implement_ahead_enabled(cur_cfg):
                            self._park_awaiting_review(tid, worktree, stage_name, stage.name, block_reason)
                            return
                        # Every model in the cascade (or the pinned model) is exhausted:
                        # pause JBI until the earliest limit refreshes without burning an attempt.
                        self._pause_task_for_quota(tid, stage_name, block_reason)
                        return
                    cascade_len = len(models.cascade_for_role(cur_state, stage.role, stage=stage.name) or ())
                    if exhaustion_reroutes < max(cascade_len + 2, 6):
                        exhaustion_reroutes += 1
                        continue
            zero_work_failed = tid in self._zero_work_reroute
            self._zero_work_reroute.discard(tid)
            if not guard_failed and (_transient_provider_error(detail) or zero_work_failed):
                cur_state = self.store.snapshot()[1]
                cur_cfg = cur_state.get("config") or {}
                cur_task = self.store.read(f"/plan/tasks/{tid}") or task
                block_reason = (
                    self._review_blocked(cur_state, cur_task, cur_cfg, worktree=worktree)
                    if stage.role in ("review", "security", "verify")
                    else models.blocked(
                        cur_state, cur_task, cooldowns=self.cooldowns,
                        role=stage.role, stage=stage.name, attempts=cur_attempts,
                    )
                )
                if block_reason:
                    if stage.role in ("review", "security", "verify") and self._implement_ahead_enabled(cur_cfg):
                        self._park_awaiting_review(tid, worktree, stage_name, stage.name, block_reason)
                        return
                    self._pause_task_for_quota(tid, stage_name, block_reason)
                    return
                cascade_len = len(models.cascade_for_role(cur_state, stage.role, stage=stage.name) or ())
                if transient_reroutes < max(3, cascade_len):
                    # Rate limits (HTTP 429 / 529 / 503) already cooled the failing lane in
                    # `_maybe_cool_lane`; fall through to the next cascade rung without
                    # burning the task's attempt budget or halting on a request.
                    transient_reroutes += 1
                    continue
            fault = None if guard_failed else self._stage_fault(tid, stage.role, detail, gate_res)
            if fault:
                self._defer_infra_fault(tid, stage_name, stage.name, fault, detail)
                return
            _cur_task_snap = self.store.read(f"/plan/tasks/{tid}") or task
            _prior_w01_flake = any(
                (h or {}).get("w01_flake_retry") for h in (_cur_task_snap.get("attempt_history") or [])
            )
            w01_flake_retry = (
                stage.role == "merge"
                and not _prior_w01_flake
                and _is_suspected_unrelated_w01_flake(detail, _cur_task_snap.get("owns") or [])
            )
            transient_merge_infra = stage.role == "merge" and (
                _is_transient_merge_infra_error(detail) or w01_flake_retry
            )
            if task.get("infra_faults"):
                self._task_update(tid, infra_faults=0, infra_retry_at=None)     # a verdict ends the row of faults
            if not transient_merge_infra:
                self._evict_failed_commits(tid, stage, worktree, implement_commits)
                # Store the verdict before any wait for a sibling lease. A stop in that wait lost the review
                # findings, and the next implementer changed nothing (2026-12-25: W04-FX1).
                self._task_update(tid, findings=_summarize_findings(detail))
            near_red = stage.role == "acceptance" and detail.startswith(registry_tests.NEAR_FAILED)

            def asks(text: str, silent: bool = near_red) -> str:
                """The text that can ask for a file or a service. An older suite prints what it likes, so its text asks
                for nothing (2026-12-31). The worker asks in its receipt."""
                return "" if silent else text
            # A FAIL receipt of the implementer says that the task is not done without each file that it names, except
            # an OPTIONAL one (2027-01-02: S04-B5a passed with an unmet invariant, because JBI told it to). The text of
            # a guard or of a session with no receipt is no verdict: it repeats older findings.
            own_verdict = stage.role == "implement" and not guard_failed and not detail.startswith(NO_RECEIPT)

            def needs(text: str) -> str:
                """`asks` without the OPTIONAL lines of the implementer. Each step offers these files first, because an
                optional file could take the last slot of the widening cap. The gap step offers the others last."""
                return _split_optional_gaps(text)[0] if own_verdict else asks(text)
            task_pre_snap = self.store.read(f"/plan/tasks/{tid}") or {}
            current_owns_pre = list(task_pre_snap.get("owns") or [])
            pruned_owns_pre = list(task_pre_snap.get("pruned_owns") or [])
            reads_pre = list(task_pre_snap.get("reads") or [])
            auto_widened_pre = list(task_pre_snap.get("auto_widened_owns") or [])
            pre_remaining = _widen_slots_left(auto_widened_pre, worktree)
            shared_oos_files = _extract_shared_registry_oos_paths(
                needs(detail),
                worktree,
                current_owns_pre,
                max_paths=pre_remaining,
                pruned_owns=pruned_owns_pre,
                reads=reads_pre,
            )
            if not shared_oos_files:
                pre_gap_patterns = _gap_path_patterns(needs(detail), current_owns_pre, worktree, reads=reads_pre)
                if pre_gap_patterns and any(_is_shared_registry_path(p) for p in pre_gap_patterns):
                    _pre_files, pre_refused = _resolve_gap_files(
                        worktree, pre_gap_patterns, current_owns_pre, pruned_owns=pruned_owns_pre
                    )
                    if pre_refused:
                        synced, _sync_findings = self._sync_with_origin_base(
                            tid, worktree, self._sync_base_branch(level)
                        )
                        if synced:
                            shared_oos_files = _extract_shared_registry_oos_paths(
                                needs(detail),
                                worktree,
                                current_owns_pre,
                                max_paths=pre_remaining,
                                pruned_owns=pruned_owns_pre,
                                reads=reads_pre,
                            )
            if shared_oos_files and self._frontier_resolver_available():
                shared_widened, shared_conflicts = self._widen_unleased_or_collect_conflicts(
                    tid, shared_oos_files, enforce_agent_cap=True, worktree=worktree
                )
                allowed_shared_oos = [*shared_widened, *(p for p, _ in shared_conflicts)]
                if allowed_shared_oos:
                    self._finish_reverts(tid, worktree)         # the sync above can owe one
                    res_ok, res_findings = self._run_conflict_resolver_subagent(
                        tid,
                        worktree,
                        allowed_shared_oos,
                        f"origin/{self._sync_base_branch(level)}",
                        "out_of_scope_shared_registry",
                        detail=detail,
                    )
                    if shared_conflicts:
                        self._record_agent_auto_widened(
                            tid,
                            [p for p, _ in shared_conflicts],
                            current_owns_pre,
                            exempt_paths=pruned_owns_pre,
                        )
                    if self._stopping in ("quit", "kill", "standdown") or self._is_task_interrupted_by_pause(tid):
                        return
                    # The resolver changed the code, so after an input acceptance and each review run again.
                    after = stage_name and "implement"
                    doc = self.store.read(f"/plan/tasks/{tid}") or {}       # one read decides: an answer can come at any time
                    if self._halted(tid, {"plan": {"tasks": {tid: doc}}}):
                        self._gate_paused.discard(tid)
                        self._task_update(tid, resume_after=after if self._waits_for_input(doc) else None)      # None: as before for a pause
                        return
                    if self._leave_refused(tid, after):
                        return
                    if res_ok:
                        updated_owns_res = list(self.store.read(f"/plan/tasks/{tid}/owns") or [])
                        remaining_gaps = _extract_ownership_gap_findings(
                            needs(detail), updated_owns_res, worktree, reads=reads_pre
                        )
                        if not remaining_gaps:
                            pipe_names = [s.name for s in rigor.pipeline(level)]
                            cur_t = self.store.read(f"/plan/tasks/{tid}") or task
                            has_acc = "acceptance" in pipe_names and bool(str(cur_t.get("acceptance") or "").strip())
                            stage_name = "acceptance" if has_acc and not cur_t.get("acceptance_owed") else "implement"
                            findings = []
                            self._task_update(
                                tid,
                                findings=[],
                                resume_after=stage_name,
                                frontier_escalation_count=0,
                                frontier_escalate=False,
                                frontier_escalation_stage=None,
                            )
                            continue
                        detail = "\n".join(remaining_gaps)
                    if res_findings:
                        detail = "\n".join([*res_findings, detail])
            task_widen_snap = self.store.read(f"/plan/tasks/{tid}") or {}
            current_owns_widen = list(task_widen_snap.get("owns") or [])
            pruned_owns_widen = list(task_widen_snap.get("pruned_owns") or [])
            reads_widen = list(task_widen_snap.get("reads") or [])
            auto_widened_so_far = list(task_widen_snap.get("auto_widened_owns") or [])
            widen_remaining = _widen_slots_left(auto_widened_so_far, worktree)
            candidates = _extract_widenable_paths(
                needs(detail),
                worktree,
                current_owns_widen,
                repo=self.repo,
                max_paths=widen_remaining,
                pruned_owns=pruned_owns_widen,
                reads=reads_widen,
            )
            pruned_set_widen = _normalize_pruned_set(pruned_owns_widen)
            widened_any = False
            later: dict[str, str] = {}      # a file that this task cannot get now -> the reason

            def goes_on(paths: list[str], granted: list[str] | None = None) -> bool:
                """True when work remains that needs none of `paths`, so the next attempt starts without them."""
                return bool(widened_any or granted) or (stage.role in ("review", "security") and _owned_repairs_remain(
                    asks(detail), [*later, *paths], self.store.read(f"/plan/tasks/{tid}/owns") or [], worktree))

            def optional_of(paths: Iterable[str]) -> set[str]:
                """Those of `paths` that the FAIL receipt of the implementer names only as OPTIONAL."""
                if not own_verdict:
                    return set()
                owned = self.store.read(f"/plan/tasks/{tid}/owns") or []

                def named(text: str) -> set[str]:
                    patterns = _gap_path_patterns(text, owned, worktree, reads=reads_widen)
                    found, absent = _resolve_gap_files(worktree, patterns, owned, pruned_owns=pruned_owns_widen)
                    return {*patterns, *found, *absent}

                rest, optional = _split_optional_gaps(detail)
                return set(paths) & (named(optional) - named(rest)) if optional else set()

            def needed_file_refused() -> bool:
                """True when JBI must refuse a file that the FAIL receipt of the implementer needs.

                The task then does not wait for a held file first. The gap step syncs the base for an absent file and
                decides: it makes the request, or it waits."""
                if not own_verdict:
                    return False
                doc = self.store.read(f"/plan/tasks/{tid}") or {}
                owned, text = list(doc.get("owns") or []), needs(detail)
                files, absent = _resolve_gap_files(
                    worktree, _gap_path_patterns(text, owned, worktree, reads=reads_widen), owned,
                    pruned_owns=pruned_owns_widen)
                return bool(absent or _filter_auto_widen_candidates(
                    files, worktree, owned, pruned_owns=pruned_owns_widen, reads=reads_widen,
                    max_paths=_widen_slots_left(list(doc.get("auto_widened_owns") or []), worktree))[1])

            unlisted = _unlisted_owned_gap_paths(
                asks(detail), current_owns_widen, worktree, reads=reads_widen
            )
            if unlisted:
                named, _held = self._widen_unleased_or_collect_conflicts(
                    tid, unlisted, name_owned=True, enforce_agent_cap=True, worktree=worktree
                )
                widened_any = bool(named)
            if candidates:
                _widened, sibling_conflicts = self._widen_unleased_or_collect_conflicts(
                    tid, candidates, enforce_agent_cap=True, worktree=worktree
                )
                fresh_widened = [p for p in _widened if p not in pruned_set_widen]
                if sibling_conflicts and needed_file_refused():
                    sibling_conflicts = []          # the gap step below names these files again, in the request
                if sibling_conflicts and goes_on([p for p, _ in sibling_conflicts], fresh_widened):
                    later.update({p: f"task {holder} holds it" for p, holder in sibling_conflicts})
                    sibling_conflicts = []
                if sibling_conflicts:
                    if not self._wait_for_sibling_leases(tid, sibling_conflicts):
                        if self.store.read(f"/plan/tasks/{tid}/status") == "paused":
                            self._task_update(tid, resume_after=None)
                        return
                    self._record_agent_auto_widened(
                        tid,
                        [p for p, _ in sibling_conflicts],
                        current_owns_widen,
                        exempt_paths=pruned_owns_widen,
                    )
                    synced, sync_findings = self._sync_with_origin_base(
                        tid, worktree, self._sync_base_branch(level)
                    )
                    fresh_conflicts = [p for p, _ in sibling_conflicts if p not in pruned_set_widen]
                    if fresh_widened or fresh_conflicts:
                        findings = _summarize_findings(detail)
                        if not synced:
                            findings = [*sync_findings, *[f for f in findings if f not in sync_findings]][:100]
                        self._task_update(tid, findings=findings, resume_after=None)
                        stage_name = None
                        continue
                    if not synced and sync_findings:
                        detail = "\n".join([*sync_findings, detail])
                elif fresh_widened:
                    widened_any = True
            task_gap_snap = self.store.read(f"/plan/tasks/{tid}") or {}
            current_owns_after = list(task_gap_snap.get("owns") or [])
            pruned_owns_after = list(task_gap_snap.get("pruned_owns") or [])
            pruned_set_after = _normalize_pruned_set(pruned_owns_after)
            reads_after = list(task_gap_snap.get("reads") or [])

            def named_files() -> tuple[list[str], list[str]]:
                """The files that the gap lines name, and the paths that JBI cannot add. The needed ones come first.

                The optional ones have their own limit of files, so a wide optional pattern refuses no needed file."""
                files: list[str] = []
                absent: list[str] = []
                for text in (needs(detail), _split_optional_gaps(detail)[1] if own_verdict else ""):
                    found, missing = _resolve_gap_files(
                        worktree, _gap_path_patterns(text, current_owns_after, worktree, reads=reads_after),
                        current_owns_after, pruned_owns=pruned_owns_after)
                    files += [p for p in found if p not in files]
                    absent += [p for p in missing if p not in absent]
                return files, absent

            refused_files: dict[str, str] = {}
            gap_files, gap_refused = named_files()
            if gap_files or gap_refused:
                if gap_refused:
                    # A gap path added on origin/<base> after the worktree branched (e.g. a new
                    # expected-indexes or census file) does not exist in the stale worktree yet.
                    # Sync origin/<base> once and re-resolve before giving up on auto-grant.
                    synced, _sync_findings = self._sync_with_origin_base(
                        tid, worktree, self._sync_base_branch(level)
                    )
                    if synced:
                        gap_files, gap_refused = named_files()
                refused_files = {p: "JBI cannot add it by itself (absent or protected)" for p in gap_refused}
                _granted: list[str] = []
                gap_conflicts: list[tuple[str, str]] = []
                if gap_files:
                    capped_refused: list[str] = []
                    refused_rules: dict[str, str] = {}
                    _granted, gap_conflicts = self._widen_unleased_or_collect_conflicts(
                        tid, gap_files, enforce_agent_cap=True, worktree=worktree, out_refused=capped_refused,
                        out_reasons=refused_rules,
                    )
                    holders = self._holders_of(tid, capped_refused) if capped_refused else {}
                    refused_files.update({
                        p: f"JBI did not add it ({refused_rules.get(p, 'refused')}); "
                           + (f"task {holders[p]} holds it" if p in holders else "no task holds it")
                        for p in capped_refused})
                stuck = [*(p for p, _ in gap_conflicts), *refused_files]
                spare = optional_of(stuck)
                later.update({p: f"task {holder} holds it" for p, holder in gap_conflicts if p in spare})
                later.update({p: why for p, why in refused_files.items() if p in spare})
                gap_conflicts = [(p, holder) for p, holder in gap_conflicts if p not in spare]
                refused_files = {p: why for p, why in refused_files.items() if p not in spare}
                stuck = [p for p in stuck if p not in spare]
                if own_verdict and refused_files:
                    # Only a diagnosis or a person can add this file, so a wait for a held file helps nothing.
                    refused_files.update({p: f"task {holder} holds it" for p, holder in gap_conflicts})
                    gap_conflicts = []
                elif stuck and goes_on(stuck, [p for p in _granted if p not in pruned_set_after]):
                    later.update({p: f"task {holder} holds it" for p, holder in gap_conflicts})
                    later.update(refused_files)
                    gap_conflicts, refused_files = [], {}
                if gap_files:
                    if gap_conflicts:
                        self.store.log(
                            "lease",
                            f"{tid}: ownership gap waits on {', '.join(sorted({h for _p, h in gap_conflicts}))}",
                            task=tid,
                        )
                        if not self._wait_for_sibling_leases(tid, gap_conflicts):
                            if self.store.read(f"/plan/tasks/{tid}/status") == "paused":
                                self._task_update(tid, resume_after=None)
                            return
                        self._record_agent_auto_widened(
                            tid,
                            [p for p, _ in gap_conflicts],
                            current_owns_after,
                            exempt_paths=pruned_owns_after,
                        )
                    granted_all = [*_granted, *(p for p, _ in gap_conflicts)]
                    if granted_all:
                        self.store.log(
                            "lease", f"{tid}: auto-granted ownership gap: {', '.join(granted_all[:8])}", task=tid
                        )
                        if any(p not in pruned_set_after for p in granted_all):
                            widened_any = True
                    current_owns_after = self.store.read(f"/plan/tasks/{tid}/owns") or []
            ownership_gaps = _extract_ownership_gap_findings(
                needs(detail), [*current_owns_after, *later], worktree, reads=reads_after)
            later_notes = [f"NOT IN THIS ATTEMPT: {path}: {why}. Do not edit it. {briefs.LATER_NOTE_END}"
                           for path, why in later.items()]
            if later:
                self.store.log("lease", f"{tid}: the next attempt starts without {', '.join([*later][:6])}; "
                               "other findings remain", task=tid)
            granted_services: list[str] = []
            if self.services_config is not None:
                cur_svcs = list((self.store.read(f"/plan/tasks/{tid}") or {}).get("services") or [])
                missing_svcs = _extract_missing_declared_services(
                    asks(detail), cur_svcs, self.services_config.services.keys()
                )
                missing_svcs = self._grantable_services(tid, cur_svcs, missing_svcs)
                if missing_svcs:
                    merged_svcs = list(dict.fromkeys([*cur_svcs, *missing_svcs]))
                    self._task_update(tid, services=merged_svcs)
                    self.store.log(
                        "services",
                        f"{tid}: auto-granted declared services: {', '.join(missing_svcs)}",
                        task=tid,
                    )
                    granted_services = missing_svcs
                    ownership_gaps = [g for g in ownership_gaps if not _SERVICE_GAP_RE.search(g)]
                held_svcs = list((self.store.read(f"/plan/tasks/{tid}") or {}).get("services") or [])
                held_gaps = [g for g in ownership_gaps
                             if _gap_names_held_service(g, held_svcs, self.services_config.services)]
                if held_gaps:
                    ownership_gaps = [g for g in ownership_gaps if g not in held_gaps]
                    self.store.log("services", f"{tid}: gap names a service the task already holds; "
                                   f"retrying with the service catalog in the brief", task=tid)
                    if self._first_held_gap(tid):
                        granted_services = granted_services or ["(held)"]
            if (widened_any or granted_services) and not ownership_gaps:
                findings = [*later_notes, *_summarize_findings(detail)][:100]
                self._task_update(tid, findings=findings, resume_after=None)
                stage_name = None
                continue
            latest_task = self.store.read(f"/plan/tasks/{tid}") or task
            prev_attempts = int(latest_task.get("attempts", 0) or 0)
            prev_history = list(latest_task.get("attempt_history") or [])
            non_code_churn = _is_non_code_merge_churn(detail) and not ownership_gaps
            recent_churn = sum(1 for h in prev_history[-3:] if (h or {}).get("non_code_churn"))
            preserve_budget = non_code_churn and recent_churn < 3
            attempts = prev_attempts if preserve_budget else prev_attempts + 1
            anchor = int(latest_task.get("retry_attempts_anchor", 0) or 0)
            findings = _summarize_findings(detail)
            stage_stall_count = (
                int(latest_task.get("stage_stall_count", 0) or 0)
                if preserve_budget
                else _compute_stage_stall(
                    level, prev_history, latest_task.get("stage_stall_count"), stage.name
                )
            )
            # Variable forms are read only from the acceptance command's own output; an agent stage's
            # text is free prose and gives only JBI's own phrases and a refused local connection (F1).
            env_reason = services_mod.environment_reason(asks(detail), services_mod.env_names(self.services_config),
                                                         acceptance_output=stage.role == "acceptance")
            # The method review compares the rounds, so it needs each finding of a round, not the 100-line summary.
            entry = {"stage": stage.name,
                     "findings": detail.splitlines() if stage.name == rigor.REVIEW_CASCADE_STAGE else findings}
            if w01_flake_retry:
                entry["w01_flake_retry"] = True
            if preserve_budget:
                entry["non_code_churn"] = True
                self.store.log("git", f"{tid}: mechanical merge-conflict retry (attempt budget preserved)", task=tid)
            if env_reason:
                entry["env_reason"] = env_reason
            if ownership_gaps:
                entry["ownership_gaps"] = ownership_gaps[:10]
            raw_sig = _signature_line(findings) if stage.role != "implement" else (findings[0] if findings else "").strip()
            failure_sig = (
                re.sub(r"\d+", "<n>", re.sub(r"\b[0-9a-f]{7,40}\b", "<sha>", raw_sig))[:160]
                if raw_sig
                else ""
            )
            if failure_sig:
                entry["failure_sig"] = failure_sig
            findings = [*later_notes, *findings][:100]
            history = [*prev_history, entry]
            self._task_update(tid, attempts=attempts, stage_stall_count=stage_stall_count,
                              findings=findings, attempt_history=history[-20:],
                              resume_after=stage_name if transient_merge_infra else None,
                              awaiting_review_commit=None if not transient_merge_infra else latest_task.get("awaiting_review_commit"),
                              awaiting_review_since=None if not transient_merge_infra else latest_task.get("awaiting_review_since"))
            if (stage.role in ("implement", "acceptance") and not ownership_gaps and not preserve_budget
                    and not env_reason and stage_stall_count >= 2 and (prev_history[-1:] or [{}])[0].get("stage") == stage.name
                    and self._ask_for_unnamed_credential(tid, stage.name)):
                self._emit_task_terminal_metrics(tid, "request")
                return
            if not transient_merge_infra:
                stage_name = None
            else:
                self.store.log(
                    "lane",
                    f"{tid}: transient merge infra failure preserved stage position ({stage_name}); not resetting to implement",
                    task=tid,
                )
            if ownership_gaps:
                # Unresolvable out-of-scope ownership gap (cannot be safely auto-widened):
                # pause immediately with a targeted request instead of burning retries.
                self._open_ownership_gap_request(
                    tid, stage.name, attempts, ownership_gaps, findings,
                    files=[f"FILE {path}: {why}." for path, why in refused_files.items()])
                self._emit_task_terminal_metrics(tid, "request")
                return
            if stage.role == "implement" and _DECISION_ASKED_RE.search(detail):
                # The same brief gives the same question (2026-12-26: L02-FX5 asked twice, and nobody read it).
                self._open_request(tid, attempts, findings, reason=f"the implementer asks for a {_CHOICE_WORD}")
                self._emit_task_terminal_metrics(tid, "request")
                return
            if env_reason and prev_history and (prev_history[-1] or {}).get("env_reason") == env_reason:
                # Two failed attempts in a row with the same environment reason: a third
                # attempt meets the same environment, so ask instead of retrying (row H).
                self._pause_for_environment(tid, f"environment failure repeated: {env_reason}",
                                            "\n".join(findings[:10]), retry=attempts < rigor.MAX_CUMULATIVE_ATTEMPTS)
                self._emit_task_terminal_metrics(tid, "request")
                return
            if stage.name == rigor.REVIEW_CASCADE_STAGE and attempts < rigor.MAX_CUMULATIVE_ATTEMPTS:
                rounds = len(_review_rounds_that_failed(history))
                if latest_task.get("method_review"):
                    self._open_request(tid, attempts, findings,
                                       reason="the review failed again after a review of the method")
                    self._emit_task_terminal_metrics(tid, "request")
                    return
                if rounds >= rigor.METHOD_REVIEW_AFTER:
                    self.store.log("task", f"{tid}: {rounds} failed review rounds; a fresh session reviews the method", task=tid)
                    self._task_update(tid, method_review="due", stage_stall_count=0)
                    if self.store.read(f"/plan/tasks/{tid}/status") == "paused":
                        return
                    continue
            repeat_sig = bool(
                not transient_merge_infra
                and failure_sig
                and prev_history
                and (prev_history[-1] or {}).get("stage") == stage.name
                and (prev_history[-1] or {}).get("failure_sig") == failure_sig
            )
            frontier_count = int(latest_task.get("frontier_escalation_count", 0) or 0)
            frontier_stage = latest_task.get("frontier_escalation_stage")
            in_frontier_escalation = bool(
                not transient_merge_infra
                and frontier_count > 0
                and (frontier_stage is None or frontier_stage == stage.name or stage.role == "implement")
            )
            blocked_desc = waves.transitive_dependents(self.store.read("/plan") or {}).get(tid, 0)
            frontier_avail = self._frontier_escalation_available()
            high_fanout_blocker = not transient_merge_infra and frontier_avail and blocked_desc >= 5 and (attempts - anchor) >= 2
            # One stall before DECISION_AFTER, so that a stalled task gets its one frontier attempt
            # and then stops (2026-12-24: the stop moved from 5 to 3, and the trigger moved with it).
            same_stage_stall = bool(
                not transient_merge_infra
                and frontier_avail
                and stage_stall_count >= max(1, rigor.DECISION_AFTER - 1)
            )
            if frontier_avail and (repeat_sig or same_stage_stall or in_frontier_escalation or high_fanout_blocker):
                impl_model = (
                    model if stage.role == "implement"
                    else (
                        last_implement_model
                        or ((latest_task.get("stages") or {}).get("implement") or {}).get("model")
                        or model
                    )
                )
                can_escalate_to_frontier = (
                    frontier_count < rigor.FRONTIER_ESCALATION_ATTEMPTS
                    and stage_stall_count < rigor.DECISION_AFTER
                    # Total failed attempts: an operator retry does not open a new window (2026-12-24).
                    and attempts < rigor.MAX_CUMULATIVE_ATTEMPTS
                    and (in_frontier_escalation or not _is_frontier_model(impl_model))
                )
                if can_escalate_to_frontier:
                    next_frontier = frontier_count + 1
                    frontier_choice = self._select_frontier_choice(self.store.snapshot()[1])
                    self._task_update(
                        tid,
                        frontier_escalation_count=next_frontier,
                        frontier_escalate=True,
                        frontier_escalation_stage=frontier_stage or stage.name,
                    )
                    reason_label = (
                        f"repeat failure signature at {stage.name}"
                        if repeat_sig
                        else (
                            f"high-fanout blocker ({blocked_desc} downstream) at {stage.name}"
                            if high_fanout_blocker
                            else f"consecutive stall ({stage_stall_count}) at {stage.name}"
                        )
                    )
                    self.store.log(
                        "task",
                        f"{tid}: {reason_label} on {impl_model or 'non-frontier'}; "
                        f"escalating implement to {frontier_choice.provider}/{frontier_choice.model} "
                        f"({next_frontier}/{rigor.FRONTIER_ESCALATION_ATTEMPTS})",
                        task=tid,
                    )
                    if self.store.read(f"/plan/tasks/{tid}/status") == "paused":
                        self._task_update(tid, resume_after=None)
                        return
                    continue
                if frontier_count > 0 and (
                    repeat_sig or high_fanout_blocker or stage_stall_count >= rigor.DECISION_AFTER
                ):
                    self._task_update(tid, frontier_escalate=False)
                    self.store.log(
                        "task",
                        f"{tid}: all {frontier_count} frontier escalation attempts failed at {stage.name}; escalating to request",
                        task=tid,
                    )
                    self._open_request(
                        tid,
                        attempts,
                        [
                            f"repeat failure signature ({stage.name}) after {frontier_count} frontier escalations: {raw_sig[:200]}",
                            *findings[:9],
                        ],
                        reason=f"the frontier model failed too at {stage.name}",
                    )
                    self._emit_task_terminal_metrics(tid, "request")
                    return
                if repeat_sig:
                    # Repeat-signature circuit breaker on an already-frontier implementer: stop early.
                    self.store.log("task", f"{tid}: repeat failure signature at {stage.name}; stopping early to save tokens", task=tid)
                    self._open_request(tid, attempts, [f"repeat failure signature ({stage.name}): {raw_sig[:200]}", *findings[:9]],
                                       reason=f"the same finding two times in a row at {stage.name}")
                    self._emit_task_terminal_metrics(tid, "request")
                    return
            # The hard breaker counts every failed attempt of the task. An operator retry opens no
            # new window (founder order 2026-12-24), so a retry past the cap gives one attempt.
            # A mechanical merge conflict is not a failed attempt, so it never trips the breaker.
            if not preserve_budget and (
                stage_stall_count >= rigor.DECISION_AFTER or attempts >= rigor.MAX_CUMULATIVE_ATTEMPTS
            ):
                self._open_request(tid, attempts, findings, reason=(
                    f"{attempts} failed attempts in total" if attempts >= rigor.MAX_CUMULATIVE_ATTEMPTS
                    else f"{stage_stall_count} failed attempts in a row with no new stage passed"))
                self._emit_task_terminal_metrics(tid, "request")
                return
            if self.store.read(f"/plan/tasks/{tid}/status") == "paused":
                self._task_update(tid, resume_after=stage_name if transient_merge_infra else None)
                return

    def _raw_llm_dispatch_count(self, tid: str, task: dict | None = None) -> int:
        """Return cumulative LLM dispatches recorded for `tid`."""
        count = 0
        tracking = getattr(self, "tracking", None)
        if tracking is not None and hasattr(tracking, "count_dispatches"):
            try:
                count = max(count, int(tracking.count_dispatches(tid) or 0))
            except Exception:
                pass
        if isinstance(task, dict):
            count = max(count, int(task.get("total_dispatches") or 0))
        return count

    def _task_dispatch_count(self, tid: str, task: dict | None = None) -> int:
        """Return LLM dispatches for `tid` since the last operator retry anchor."""
        raw = self._raw_llm_dispatch_count(tid, task)
        anchor = int((task or {}).get("retry_dispatches_anchor", 0) or 0) if isinstance(task, dict) else 0
        return max(0, raw - anchor)

    def _reclaim_worktree(self, tid: str, worktree: Path) -> None:
        """Release a clean lease. Its detached worktree remains at the base.

        A dirty worktree cannot release. Its lease and uncommitted files remain.
        """
        dry_run = bool(self.store.read("/config/dry_run"))
        merged = not dry_run and self.store.read(f"/plan/tasks/{tid}/status") == "merged"
        if not merged:
            if (self.tracking.get_task(tid) or {}).get("state") != "abandoned":
                self.tracking.mark_task_state(tid, "paused")
        if not any(row["task_id"] == tid and row["released_at"] is None
                   for row in self.tracking.fleet()["leases"]):
            return
        try:
            self.tracking.release(tid, reason="merged" if merged else "abandon", abandon=not merged, repository=self.repo)
        except Exception as error:
            self.store.log("lease", f"{tid}: cannot release lease: {error}", task=tid)
            self._task_update(tid, status="paused" if not merged else "merged",
                              lease_state="held", release_error=str(error))
            return
        if merged and self.repo is not None:
            try:
                wt.remove_worktree(self.repo, worktree)
            except Exception as error:
                self.store.log("lease", f"{tid}: merged worktree cleanup warning: {error}", task=tid)

    def _taskkey(self, tid: str, stage: rigor.Stage, base: str,
                 findings: list[str]) -> str | None:
        """The key of one stage of `tid` (REQUIREMENT-task-keys 2.1).

        The pool and the cooldowns ride along, so the key's model input is the same
        choice the dispatch will make: a cooled lane hashes to its own key instead of
        reading a hit recorded by a different lane. For an implement stage, any open
        review findings on the task ride in their own field so distinct brief layouts
        never share one cache key while tasks with no open finding keep the same key."""
        tasks = (self.store.read("/plan") or {}).get("tasks") or {}
        open_review = (
            _read_open_review_findings((tasks.get(tid) or {}).get("open_review_findings"))
            if stage.role == "implement"
            else {}
        )
        extra = {"open_review_findings": open_review} if open_review else {}
        return self._task_cache.key_for(self.repo, tasks, tid, stage, base=base,
                                        state=self.store.snapshot()[1], findings=findings,
                                        pool=self.provider_pool, cooldowns=self.cooldowns,
                                        **extra)

    def _evict_failed_commits(self, tid: str, stage: rigor.Stage, worktree: Path,
                              implement_commits: set[str]) -> None:
        """A stage after implement judged this work bad: drop every implement entry for it.

        Without this, the next attempt with the same findings repeats the key, the hit
        restores the same failing commit and the task loops with no agent run."""
        if stage.name == "implement":
            return
        commits = set(implement_commits)
        head = wt.head(worktree, "HEAD")
        if head:
            commits.add(head)
        for commit in sorted(commits):
            for key in self._task_cache.evict_commit(tid, commit):
                self.store.log("task", f"{tid}: cache entry {key[:12]} evicted: "
                                       f"{stage.name} failed on {commit[:10]}", task=tid)

    def _record_hit(self, tid: str, key: str | None, stage: rigor.Stage, ok: bool,
                    detail: str, model: str | None, worktree: Path) -> None:
        """Record a PASSED stage under its key (4.1, 4.3). A gate role is never recorded (4.2)."""
        taskkey.remember(self._task_cache, key, stage, task=tid, worktree=worktree,
                         ok=ok, detail=detail, model=model)

    def _accept_unless_parked(self, task: dict, worktree: Path) -> tuple[bool, str]:
        """The acceptance of a merge step or a resolver. An input that came since the stage started stops it."""
        if self._parks_in_wait(task["id"]):
            return False, f"exit 1\n{self._refuse_start(task['id'])}"
        return self._run_acceptance_command(task, worktree)

    def _run_acceptance_command(self, task: dict, worktree: Path) -> tuple[bool, str]:
        tid = task["id"]
        before = self._open_input(self.store.read(f"/plan/tasks/{tid}") or {})
        wt.refresh_linked_workspace_dists(worktree, source_root=wt.deps_source_root(self.repo), log=self._tool_log(tid))
        wt.purge_tsbuildinfo(worktree)
        self._task_lease(tid, worktree)
        acc_timeout = rigor.acceptance_timeout(task) or ACCEPTANCE_TIMEOUT

        def halted() -> bool:                   # also for an input that came during a wait of this command
            return self._stopped_in_wait(tid) or self._open_input(self.store.read(f"/plan/tasks/{tid}") or {}) != before
        sid = f"s-{tid}-acceptance-{task.get('attempts', 0) + 1}"
        self._stage_dispatch(sid, tid, worktree, "acceptance", attempt=task.get("attempts", 0))
        try:
            from claude_mux_lite.sandbox import acceptance_argv
            names = self._task_services(task)
            services_dir: Path | None = None
            extra: dict[str, str] = {}
            lease = None
            if names:
                if self.services_config is None:
                    return False, "exit 1\nthe task lists services but .jbi/services.json is absent"
                head = wt.head(worktree, "HEAD")
                if not head:
                    return False, "exit 1\nacceptance needs a committed head to build services from"
                lock = getattr(self, "_service_up_lock", None)
                gate_retry = 0
                gate_waited = 0.0
                gate_t0: float | None = None
                while True:
                    try:
                        names = self._task_services(self._fresh(task))
                        if not names:
                            break
                        # Acceptance tests the committed head, never the agent's live files: stop
                        # code-backed services (process / build_context) so they rebuild from
                        # commit:<head>, while reusing already-running image containers (mongo,
                        # redis, minio) to avoid GATE re-admission thrash.
                        with lock if lock is not None else contextlib.nullcontext():
                            # The room comes first: between the stop and the start no other task takes it.
                            with self._service_room(tid, names, rebuild=True):
                                if hasattr(self.services, "stop_code_backed"):
                                    self.services.stop_code_backed(tid, config=self.services_config)
                                else:
                                    self.services.end_task(tid)
                                lease = self.services.up(tid, names, f"commit:{head}",
                                                         config=self._services_for(tid), worktree=worktree)
                        self._services_started(tid)
                        self.__dict__.setdefault("_gate_wait_logs", {}).pop(tid, None)
                        break
                    except (services_mod.ServiceError, services_mod.ServicesConfigError) as error:
                        # Release any partial containers and idle pooled containers immediately
                        # before sleeping so waiting tasks never hold capacity in GATE and livelock
                        # sibling tasks or CI.
                        try:
                            self.services.end_task(tid, recycle=False)
                        except Exception:
                            pass
                        if hasattr(self.services, "evict_warm_pool"):
                            try:
                                self.services.evict_warm_pool()
                            except Exception:
                                pass
                        msg = str(error)
                        if not self._is_transient_gate_refusal(msg) or self._stopping:
                            return False, f"exit 1\nservices did not start: {msg}"
                        if halted():
                            self._refuse_start(tid)
                            return False, f"exit 1\nservices did not start: {msg}"
                        now_m = time.monotonic()
                        if gate_t0 is None:
                            gate_t0 = now_m
                        release_after = float(getattr(self, "_gate_release_after", GATE_RELEASE_AFTER_S))
                        if service_hold.is_hold(msg) or (
                                gate_retry > 0 and max(gate_waited, now_m - gate_t0) >= release_after):
                            self.__dict__.setdefault("_gate_deferred", {})[tid] = msg
                            return False, f"exit 1\nwaiting for GATE capacity: {msg}"
                        self._log_gate_wait(tid, msg, prefix="acceptance waiting for GATE capacity")
                        gate_backoff = getattr(self, "_gate_backoff", None)
                        delay = (gate_backoff(gate_retry) if callable(gate_backoff)
                                 else float(getattr(self, "_gate_retry_interval", 20.0)))
                        gate_retry += 1
                        gate_waited += self._sleep_gate_backoff(tid, delay)
                        if self._stopping:
                            return False, f"exit 1\nservices did not start: {msg}"
                        if halted():
                            self._refuse_start(tid)
                            return False, f"exit 1\nservices did not start: {msg}"
                if lease is not None:
                    lease.in_use = True
                    services_dir, extra = lease.sock_dir, lease.env()
            from claude_mux_lite import heavy
            result = began_at = None
            while result is None:
                command = self._fresh(task)["acceptance"]
                acc_argv = tool_fence.guarded(acceptance_argv(
                    command, worktree, services_dir=services_dir,
                    home_allow=self.services_config.home_allow if self.services_config else None))
                with heavy.slot(command, stopped=lambda: bool(self._stopping) or halted()) as ready:
                    if not ready and self._stopping:
                        return False, "exit 1\nthe run stopped before acceptance started"
                    if not ready or halted():
                        return False, f"exit 1\n{self._refuse_start(tid)}"
                    if self._fresh(task)["acceptance"] == command:      # else it changed during the wait
                        began_at = wt.head(worktree, "HEAD")
                        result = run_command(acc_argv, cwd=worktree, env=agents.child_env(None, extra=extra),
                                             timeout=acc_timeout, parent_pid=self.parent_pid, groups=self.groups,
                                             life=True)
                        tool_fence.require_start(result)
            problems: list[str] = []
            if names and result.returncode != 0:
                said = self.services.problem_lines(tid)
                problems = ["Last warnings of the test servers:", *said] if isinstance(said, list) and said else []
                # A test cannot pass when its server is gone. This is not a failed attempt of the task
                # (2026-12-25: the UI server of W03-B7b, killed after five of six cases passed).
                killed = self.services.memory_killed(tid)
                if killed:
                    return False, (f"exit {result.returncode}\n{SERVICE_MEMORY_KILL}: {', '.join(killed)}\n"
                                   f"{_acceptance_output(result.output)}")
        except SandboxError as error:
            return False, f"{HOST_CHECK_FAULT}{error}"
        finally:
            if lease is not None:
                lease.in_use = False
            if self._task_services(task):
                try:
                    if hasattr(self.services, "release_after_acceptance"):
                        self.services.release_after_acceptance(tid, config=self.services_config)
                    elif hasattr(self.services, "stop_code_backed"):
                        self.services.stop_code_backed(tid, config=self.services_config)
                    else:
                        self.services.end_task(tid)
                except Exception as error:
                    self.store.log("services", f"{tid}: acceptance service stop failed: {error}", task=tid)
            did = self.active_dispatch.pop(sid, None)
            if did is not None:
                self.tracking.finish_dispatch(did, verdict="ended")
            wt.discard_changes(worktree)        # the last step, because it can raise
        code, out = result.returncode, result.output
        if code is None:
            return False, (f"exit timeout\nJBI stopped the acceptance command at its limit of {acc_timeout:g} s. The step "
                           "that ran at that moment did not finish. The lines below are the last output before the stop: "
                           f"they are not a failure by themselves.\n{_acceptance_output(out)}")
        # A stop can commit while the command runs. The command did not test that commit.
        if code == 0 and self.store.read(f"/plan/tasks/{tid}") is not None and wt.head(worktree, "HEAD") == began_at:
            self._task_update(tid, acceptance_head=began_at, acceptance_hash=_command_hash(command))
        return code == 0, "\n".join([f"exit {code}", *problems, _acceptance_output(out)])

    def _back_to_acceptance(self, tid: str) -> bool:
        """Send a task from the merge step back to acceptance, with no failed attempt. False: a stop or a pause ends the work.

        The stored position goes in the same write. A restart read the old one, and began at the merge again."""
        with self._lock:            # a pause or a skip that came during the merge step stays
            if self._stopping in ("quit", "kill", "standdown"):
                return False
            if self._halted(tid) or self._is_task_interrupted_by_pause(tid):
                working = self.store.read(f"/plan/tasks/{tid}/status") in ("running", "verifying", "queued", "merging")
                self._task_update(tid, resume_after="implement", **({"status": "ready"} if working else {}))
                return False
            head, last = wt.head(self.repo, f"jbi/{tid}"), self.store.read(f"/plan/tasks/{tid}/sent_back") or {}
            count = int(last.get("count") or 0) + 1 if last.get("head") == head else 1
            if count > SENT_BACK_MAX:       # the checks pass and the merge still refuses: a repeat changes nothing
                self._task_update(tid, resume_after="implement", sent_back=None)
                title = f"{tid}: the merge step sent the same commit back {SENT_BACK_MAX} times"
                self._post_request(tid, f"r-{tid}-sent-back", title, f"Commit {head}. Acceptance and the reviews ran again each "
                                   "time, and the merge step still found no full record of a pass. Read the log lines "
                                   "`no merge yet`. This is a fault of JBI or of a gate, not of the task. No attempt was counted.",
                                   kind="environment", reason="no full record of a pass", options=["retry", "skip", "pause"])
                return False
            self._task_update(tid, status="verifying", findings=[], resume_after=None, sent_back={"head": head, "count": count})
            return True

    def _required_gates(self, task: dict, level: str, worktree: Path) -> tuple[rigor.Stage, ...]:
        base = self._sync_base_branch(level)
        # A sync brings tier-2 files of other tasks. They need no gate that the reviews of this task did not need.
        tier2 = self._task_touches_tier2(worktree, task, base) and (
            not wt.head(worktree, f"origin/{base}") or self._task_touches_tier2(worktree, task, f"origin/{base}"))
        return rigor.parallel_gate_stages(level, task=task, touches_tier2=tier2)

    def _reviewed_heads(self, tid: str, level: str, worktree: Path) -> list[str | None] | None:
        """The head that each required review passed on. None: a required review has no pass. [None]: an old run, no record."""
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        stages, passed = task.get("stages") or {}, task.get("passed_gates") or {}
        if not rigor.has_review_record(task):
            return [None]
        gates = self._required_gates(task, level, worktree)
        if gates:
            heads = [None] if task.get("failed_gates") else [passed.get(gate.name) for gate in gates]
        else:
            # An older JBI wrote no commit for a passed `review-1`. The head that it gave to CI after that review stands in.
            sent = next((row["head_sha"] for row in reversed(self.tracking.fleet()["ci_submissions"])
                         if row["task_id"] == tid and row["state"] in ("submitted", "green")), None)
            records = [stages.get(s.name) or {} for s in rigor.pipeline(level) if s.role == "review"]
            heads = [(one.get("reviewed_commit") or sent) if one.get("status") == "passed" else None for one in records]
        return heads if all(heads) else None

    def _work_was_checked(self, tid: str, level: str, worktree: Path) -> bool:
        """True when acceptance and each required review saw each commit of task work in HEAD.

        A stop, a pause or a model switch commits work in progress, and that commit reached a merge with no review
        (W03-B4c, L02-B6b, S02-B1b). Git and the records of the passed heads decide, so a crash changes nothing.
        The commits that JBI makes for a merge are no task work: a sync, a pin, the edits of the resolver."""
        if not (worktree / ".git").exists():
            return True
        task, roles = self.store.read(f"/plan/tasks/{tid}") or {}, {s.role for s in rigor.pipeline(level)}
        heads: list[tuple[str | None, bool]] = []
        if "acceptance" in roles and str(task.get("acceptance") or "").strip():
            heads.append((task.get("acceptance_head"), False))      # the merge step tests each new head again
        if "review" in roles:
            reviewed = self._reviewed_heads(tid, level, worktree)
            if reviewed is None:
                self.store.log("task", f"{tid}: no merge yet: a required review has no pass", task=tid)
                return False
            heads += [(head, True) for head in dict.fromkeys(reviewed)]
            if self._dry_run_is_red(tid, level, worktree):
                self.store.log("task", f"{tid}: no merge yet: the dry run is red on this work", task=tid)
                return False
        for head, each in heads:
            title = self._unseen_work(tid, level, worktree, head, each)
            if title:
                self.store.log("task", f"{tid}: no merge yet: acceptance and the reviews did not see {title[:200]!r}", task=tid)
                return False
        return True

    def _dry_run_is_red(self, tid: str, level: str, worktree: Path) -> bool:
        """True when the last dry run failed and no task work came after it."""
        last = self.store.read(f"/plan/tasks/{tid}/stages/{rigor.DRY_RUN_STAGE}") or {}
        if last.get("status") != "failed" or rigor.stage_index(level, rigor.DRY_RUN_STAGE) < 0:
            return False
        head = last.get("reviewed_commit")
        return not head or not self._unseen_work(tid, level, worktree, head, True)

    def _unseen_work(self, tid: str, level: str, worktree: Path, head: str | None, each: bool, tip: str = "HEAD") -> str | None:
        """The title of a commit of task work after `head`, or None. `each`: also a commit with no task name."""
        # An old run can have no record. Then only work in progress is certain.
        start = head or (self.tracking.get_task(tid) or {}).get("base_commit") or self.base_branch
        # A lost commit proves nothing: git then lists the whole history. A git fault raises, and the run tries again.
        # The hash comes first: `wt.git` strips its output, and a commit with no parent lost its empty first field.
        rows = wt.git(worktree, "log", "--first-parent", "--ignore-missing", "--format=%H%x09%P%x09%s",
                      tip, f"^{start}", f"^origin/{self._sync_base_branch(level)}").split("\n")
        for row in filter(None, rows):
            parents, _, title = row.partition("\t")[2].partition("\t")
            own = title.startswith(f"{tid}: ") and title != f"{tid}: edits of the conflict resolver"
            if (own or each and " " not in parents and not title.startswith(("chore(jbi): ", f"{tid}: edits"))) and (
                    head or title.startswith(f"{tid}: work in progress (")):
                return title or "(no title)"
        return None

    def _ci_refused_head(self, tid: str, worktree: Path) -> str | None:
        """Ask CI for the result of this exact head. Return the red record, or None.

        A restart sends a task back to acceptance while its pull request stays in CI. No merge step waits
        then, so a red notice was lost and the reviews ran again on a refused head (2026-12-25: S03-B3a).
        The question goes to CI each time, so a stopped or restarted run loses nothing."""
        head = wt.head(worktree, "HEAD") if (worktree / ".git").exists() else None
        row = next((r for r in reversed(self.tracking.fleet()["ci_submissions"])
                    if head and r["task_id"] == tid and r["head_sha"] == head and r["state"] != "green"), None)
        if row is None:
            return None
        try:
            return self.ci_adapter.red_record(self.repo, row["service_reply"].get("job"), row["pr_number"], head)
        except (ci_mod.CIAdapterError, OSError, ValueError) as error:
            self.store.log("ci", f"{tid}: CI gave no result before the gate: {str(error)[:160]}", task=tid)
            return None         # the merge step reads the same record again before it can land

    def _run_stage(self, task: dict, stage: rigor.Stage, level: str, worktree: Path,
                   findings: list[str]) -> tuple[bool, str, str | None]:
        tid = task["id"]
        self.__dict__.setdefault("_last_gate_results", {}).pop(tid, None)
        self.__dict__.setdefault("_gate_paused", set()).discard(tid)
        stops = self.__dict__.setdefault("_pause_stops", set())
        self.__dict__.setdefault("_gate_deferred", {}).pop(tid, None)      # an old mark says nothing about this stage
        with self._lock:            # a command cannot change the status between this check and the write
            doc = self.store.read(f"/plan/tasks/{tid}") or {}
            ends = (self._halted(tid) or bool(self._open_input(doc))) and not (stage.role == "merge" and doc.get("status") == "merged")
            if stage.role != "merge":
                ends = ends or tid in stops
            elif not ends:                  # a resume came after the stop, and a stop never touches a merge
                stops.discard(tid)
                self.__dict__.setdefault("_in_merge", set()).add(tid)
            if not ends:
                self._task_update(tid, "task.stage", stage=stage.name, error=None,
                                  status=STAGE_STATUS.get(stage.role, "verifying"))
        if ends:
            return False, self._refuse_start(tid), None
        if stage.role == "implement":
            self._leave_queue(tid)
        if stage.role not in ("implement", "merge"):
            red = self._ci_refused_head(tid, worktree)
            if red:
                self.store.log("ci", f"{tid}: CI already refused this head; {stage.name} does not run", task=tid)
                head = wt.head(worktree, "HEAD")
                for row in self.tracking.pending_ci(tid):       # an open record makes the key again at each restart
                    if row["head_sha"] == head:
                        self._record_ci_failure(ci_mod.HandoverResult(tid, f"jbi/{tid}", row["pr_number"], head,
                                                                      row["service_reply"], row["base_commit"]), red)
                return False, red, None
        if stage.role == "acceptance":
            began = time.time()

            def judged(detail: str) -> str:
                # A test that the host stopped is no failed attempt (2026-12-28: S03-B6a, W04-FX4 and W05-B7).
                stopped = _host_memory_kills(worktree, began)
                first, _, rest = detail.partition("\n")
                return f"{first}\n{HOST_MEMORY_KILL} ({stopped})\n{rest}" if stopped else detail

            ok, detail = self._run_acceptance_command(task, worktree)
            if ok:
                tested = wt.head(worktree, "HEAD")
                ok, notes = self._run_registry_tests(tid, worktree, self._sync_base_branch(level))
                if _host_fault_of(notes):
                    return False, _host_fault_of(notes), None
                if not ok:
                    passed = (f"The acceptance command passed on this commit ({str(tested)[:10]}). Only these registry tests "
                              "are red. Change only what they name, and leave the code that passed as it is.")
                    return False, judged("\n".join([*notes, passed])), None
                if wt.head(worktree, "HEAD") != tested:      # a refreshed pin moved the head
                    if self._paused_before_agent(tid):
                        return False, self._refuse_start(tid), None
                    ok, detail = self._run_acceptance_command(self.store.read(f"/plan/tasks/{tid}") or task, worktree)
                if ok:
                    ok, notes = self._run_near_tests(tid, worktree, self._sync_base_branch(level))
                    if not ok:
                        return False, judged("\n".join(notes)), None
                    first, _, rest = detail.partition("\n")
                    detail = "\n".join([first, *notes, *([rest] if rest else [])])
            if ok:
                return ok, detail, None
            if tid in getattr(self, "_gate_deferred", ()) or tid in getattr(self, "_gate_paused", ()):
                return False, detail, None
            detail = judged(detail)
            if not self._stopping and _infra_fault("acceptance", detail) is None:
                clean, notes = self._run_registry_tests(tid, worktree, self._sync_base_branch(level))
                if not clean and not _host_fault_of(notes):      # the red acceptance is the verdict
                    detail = "\n".join([detail, REGISTRY_ALSO_RED, *notes])
            return False, detail, None
        if stage.role == "merge":
            ok = self._merge(tid, level, worktree)
            notes = self._merge_notes.pop(tid, None)
            return ok, "merged" if ok else ("\n".join(notes) if notes else "merge failed"), None
        if stage.name == rigor.REVIEW_CASCADE_STAGE:
            return self._parallel_gate_fanout(task, level, worktree, findings)
        if stage.name == rigor.DRY_RUN_STAGE and not self._needs_llm_dry_run(task):
            base_branch = self._sync_base_branch(level)
            wt_root = Path(worktree)
            mech_findings: list[str] = []
            if (wt_root / ".git").exists():
                repo_root = Path(self.repo).resolve() if self.repo else None
                same_base_repo = (
                    repo_root is not None
                    and wt_root.resolve() == repo_root
                    and not task.get("owns")
                    and wt.current_branch_or_none(wt_root) == base_branch
                )
                if same_base_repo:
                    dirty = [
                        p for p in wt.dirty_paths(wt_root)
                        if p != ".yarn/install-state.gz" and not p.endswith("/.yarn/install-state.gz")
                    ]
                    if dirty:
                        mech_findings.append(f"working tree is not clean: {', '.join(dirty[:10])}")
                    markers = wt.has_conflict_markers(wt_root)
                    if markers:
                        mech_findings.append(f"unresolved conflict markers in {', '.join(markers[:10])}")
                    if not wt.head(wt_root, "HEAD"):
                        mech_findings.append("missing valid HEAD commit")
                else:
                    mech_findings = guards.check_mechanical_methodology(
                        wt_root,
                        task,
                        task.get("owns") or (),
                        base_branch=base_branch,
                    )
            if mech_findings:
                detail = "dry-run (host): " + "; ".join(mech_findings)
                self.store.log("task", f"{tid}: deterministic host dry-run failed — {detail}", task=tid)
                return False, detail, None
            self.store.log(
                "task",
                f"{tid}: skipping LLM dry-run on non-UI task (deterministic host mechanical checks passed)",
                task=tid,
            )
            return True, "dry-run skipped: deterministic host mechanical checks passed", None
        if stage.name == rigor.METHODOLOGY_AUDIT_STAGE:
            base_branch = self._sync_base_branch(level)
            wt_root = Path(worktree)
            if (wt_root / ".git").exists():
                mech_findings = guards.check_mechanical_methodology(
                    wt_root,
                    task,
                    task.get("owns") or (),
                    base_branch=base_branch,
                )
                if mech_findings:
                    detail = "methodology-audit (host): " + "; ".join(mech_findings)
                    self.store.log("task", f"{tid}: deterministic host methodology-audit failed — {detail}", task=tid)
                    return False, detail, None
            touches_tier2 = self._task_touches_tier2(wt_root, task, base_branch)
            if not rigor.needs_llm_methodology_audit(task, touches_tier2=touches_tier2):
                self.store.log(
                    "task",
                    f"{tid}: deterministic host methodology-audit passed (LLM skipped on non-tier-2 task)",
                    task=tid,
                )
                return True, "methodology-audit (host): deterministic mechanical checks passed", None
        if stage.role == "implement" and not bool(self.store.read("/config/dry_run")):
            repo_path = self.repo if self.repo and (Path(self.repo) / ".git").exists() else None
            if repo_path is not None or (Path(worktree) / ".git").exists():
                pre_ok, pre_notes = wt.preflight_worktree(
                    worktree,
                    repo_path,
                    service_ports=self._active_service_ports(tid, task),
                    log=self._tool_log(tid),
                    task=tid,
                    base=self._sync_base_branch(level),
                    expected_head=task.get("commit"),
                )
                if not pre_ok:
                    detail = "worktree preflight failed: " + "; ".join(pre_notes)
                    self.store.log("task", f"{tid}: {detail}", task=tid)
                    if pre_notes[0].startswith(wt.NOT_REPAIRED):
                        self.__dict__.setdefault("_tree_faults", set()).add(tid)        # no fault of the task
                    return False, detail, None
                if pre_notes:
                    self.store.log("task", f"{tid}: worktree preflight: {'; '.join(pre_notes)}", task=tid)
        if stage.role == "implement" and task.get("frontier_escalate") and self._frontier_escalation_available():
            frontier_choice = self._select_frontier_choice(self.store.snapshot()[1])
            return self._agent_stage(task, stage, worktree, findings, forced_choice=frontier_choice)
        return self._agent_stage(task, stage, worktree, findings)

    @staticmethod
    def _is_transient_gate_refusal(detail: str) -> bool:
        return services_mod.gate_is_full(detail)

    def _commit_exists(self, worktree: Path, sha: str | None) -> bool:
        if not sha:
            return False
        try:
            wt.git(worktree, "cat-file", "-e", f"{sha}^{{commit}}")
            return True
        except Exception:
            return False

    @staticmethod
    def _is_test_path(path: str) -> bool:
        norm = str(path or "").replace("\\", "/").lower()
        name = norm.rsplit("/", 1)[-1]
        if "/__tests__/" in norm or norm.startswith("__tests__/") or "/tests/" in norm or norm.startswith("tests/"):
            return True
        return ".spec." in name or ".test." in name or name.startswith("test_") or name.endswith("_test.go")

    def _delta_touches_tests(self, worktree: Path, gate_base: str) -> bool:
        changed = self._delta_changed_files(worktree, gate_base)
        if changed is None:
            return True
        return any(self._is_test_path(p) for p in changed)

    def _has_empty_diff(self, worktree: Path, base_branch: str) -> bool:
        """True when `worktree` is a real git repo with zero committed or uncommitted diff vs `base_branch`."""
        if not base_branch or not self._commit_exists(worktree, base_branch):
            return False
        try:
            diff_names = wt.git(worktree, "diff", "--name-only", f"{base_branch}...HEAD").strip()
            if diff_names:
                return False
            status_out = wt.git(worktree, "status", "--porcelain").strip()
            return not bool(status_out)
        except Exception:
            return False

    def _parallel_gate_fanout(self, task: dict, level: str, worktree: Path,
                              findings: list[str]) -> tuple[bool, str, str | None]:
        """FOUNDER RULE 2026-12-01: run all read-only post-acceptance gates in parallel,
        and on retry re-run only failed gates plus a delta review.

        For `high`/`xhigh`, `review-cascade`, `security`, `test-audit`, and
        `methodology-audit` run at the same time right after `acceptance`. Every
        gate must pass; failing findings are returned together so `implement` fixes
        all defect classes in one round.

        On retry after a fix commit, any gate that already passed at `gate_base_commit`
        is reused unless it failed previously (or is `security` and the fix delta
        touched tier-2 paths, or is `test-audit` and the fix delta touched test files).
        `review-cascade` runs in delta mode against `gate_base_commit..HEAD` when it
        already passed at `gate_base_commit`, and re-runs on the same commit when
        `methodology-audit` folds into it while an earlier methodology failure or open
        finding remains unresolved.

        The `task.stage` commit writes `stages`, `passed_gates`, `failed_gates`, and
        `open_review_findings` atomically, or skips all of them together when the task
        is interrupted by a pause.
        """
        base_branch = self._sync_base_branch(level)
        state = self.store.snapshot()[1]
        tid = task["id"]
        self.__dict__.setdefault("_last_gate_results", {}).pop(tid, None)
        attempt = task.get("attempts", 0)
        head_rev = wt.head(worktree, "HEAD") or task.get("commit") or ""
        if self._has_empty_diff(worktree, base_branch):
            detail = (
                f"empty diff against {base_branch}: worktree HEAD "
                f"({head_rev[:9] or 'HEAD'}) has no committed or uncommitted changes"
            )
            self.store.log("task", f"{tid}: pre-review host check failed — {detail}", task=tid)
            return False, detail, None

        task_touches_tier2 = self._task_touches_tier2(worktree, task, base_branch)
        needs_llm_methodology = rigor.needs_llm_methodology_audit(task, touches_tier2=task_touches_tier2)
        stages = rigor.parallel_gate_stages(level, task=task, touches_tier2=task_touches_tier2)
        if not stages:
            stages = rigor.review_stages()
        folded_methodology = (
            level in ("high", "xhigh")
            and all(s.name != rigor.METHODOLOGY_AUDIT_STAGE for s in stages)
        )

        # Deterministic host mechanical checks run for methodology-audit on every real git worktree.
        mech_checked = level in ("high", "xhigh") and (Path(worktree) / ".git").exists()
        mech_findings: list[str] = (
            guards.check_mechanical_methodology(
                worktree,
                task,
                task.get("owns") or (),
                base_branch=base_branch,
            )
            if mech_checked
            else []
        )
        mech_failed = bool(mech_findings)
        prev_passed: dict[str, str] = dict(task.get("passed_gates") or {})
        if mech_failed:
            mech_detail = "methodology-audit (host): " + "; ".join(mech_findings)
            preserved_passed = {
                k: v for k, v in prev_passed.items()
                if head_rev and v == head_rev and k != rigor.METHODOLOGY_AUDIT_STAGE
            }
            review_rounds = int(task.get("review_rounds", 0) or 0)
            if self._stopping not in ("quit", "kill", "standdown"):
                recorded = dict(self.store.read(f"/plan/tasks/{tid}/stages") or {})
                recorded[rigor.METHODOLOGY_AUDIT_STAGE] = {
                    "status": "failed",
                    "detail": mech_detail[:briefs.MAX_REVIEW_DETAIL],
                    "model": None,
                    "provider": "host",
                }
                ch = (
                    Changes()
                    .set("plan", "tasks", tid, "stages", recorded)
                    .set("plan", "tasks", tid, "passed_gates", preserved_passed)
                    .set("plan", "tasks", tid, "failed_gates", [rigor.METHODOLOGY_AUDIT_STAGE])
                    .set("plan", "tasks", tid, "review_rounds", review_rounds)
                )
                self.store.commit("task.stage", ch, {"task": tid})
                if not self._is_task_interrupted_by_pause(tid):
                    self.__dict__.setdefault("_last_gate_results", {})[tid] = {
                        rigor.METHODOLOGY_AUDIT_STAGE: (False, mech_detail)
                    }
            self.store.log("task", f"{tid}: mechanical check failed; skipping LLM gates — {mech_detail}", task=tid)
            return False, f"{rigor.METHODOLOGY_AUDIT_STAGE}: {mech_detail}", None

        host_results: dict[str, tuple[bool, str, str | None]] = {}
        if any(s.name == rigor.METHODOLOGY_AUDIT_STAGE for s in stages) and not needs_llm_methodology:
            host_results[rigor.METHODOLOGY_AUDIT_STAGE] = (
                True,
                "methodology-audit (host): deterministic mechanical checks passed",
                None,
            )

        prev_failed: set[str] = set(task.get("failed_gates") or ())
        gate_base = str(task.get("gate_base_commit") or "")
        smart_retry = bool(prev_failed or prev_passed) and self._commit_exists(worktree, gate_base)
        delta_touches_tier2 = smart_retry and self._delta_touches_tier2(worktree, gate_base)
        delta_touches_tests = smart_retry and self._delta_touches_tests(worktree, gate_base)
        if smart_retry and not prev_failed and not delta_touches_tier2 and (not head_rev or head_rev != gate_base):
            # Safe fallback: if changed files between gate_base..HEAD cannot be determined,
            # run security in delta mode rather than skipping it blindly.
            if self._delta_changed_files(worktree, gate_base) is None:
                delta_touches_tier2 = True

        folded_needs_review = False
        if folded_methodology and smart_retry and head_rev and head_rev == gate_base:
            if rigor.METHODOLOGY_AUDIT_STAGE in prev_failed:
                folded_needs_review = True
            else:
                raw_open_pre = self.store.read(f"/plan/tasks/{tid}/open_review_findings")
                prior_open_pre = _read_open_review_findings(
                    raw_open_pre if isinstance(raw_open_pre, Mapping) else task.get("open_review_findings")
                )
                folded_needs_review = rigor.METHODOLOGY_AUDIT_STAGE in prior_open_pre

        run_stages: list[rigor.Stage] = []
        delta_for: dict[str, str | None] = {}
        prior_for: dict[str, list[str] | None] = {}
        reused: dict[str, str] = {}
        for stage in stages:
            if stage.name in host_results:
                continue
            if (
                smart_retry
                and stage.name not in prev_failed
                and prev_passed.get(stage.name) == gate_base
                and not (folded_needs_review and stage.name == rigor.REVIEW_CASCADE_STAGE)
            ):
                if head_rev and head_rev == gate_base:
                    reused[stage.name] = f"reused from {gate_base[:9]} (same commit)"
                elif stage.name == rigor.REVIEW_CASCADE_STAGE:
                    run_stages.append(stage)
                elif stage.name == rigor.SECURITY_STAGE and delta_touches_tier2:
                    run_stages.append(stage)
                elif stage.name == rigor.TEST_AUDIT_STAGE and delta_touches_tests:
                    run_stages.append(stage)
                else:
                    reused[stage.name] = f"reused from {gate_base[:9]} (unchanged)"
            else:
                run_stages.append(stage)

        def _is_stage_outage(detail: str, model: str | None = "ok") -> bool:
            return not model or _is_session_outage(detail)

        use_delta = bool(smart_retry and head_rev != gate_base)
        stages_rec = task.get("stages") or {}
        for stage in run_stages:
            stage_rec = stages_rec.get(stage.name) or {}
            raw_detail = str(stage_rec.get("detail") or "")
            passed_at_base = prev_passed.get(stage.name) == gate_base
            failed_with_real_review = (
                stage.name in prev_failed
                and stage_rec.get("reviewed_commit") == gate_base
                and not _is_stage_outage(raw_detail)
            )
            if use_delta and (passed_at_base or failed_with_real_review):
                delta_for[stage.name] = gate_base
                trimmed_lines = [ln.strip() for ln in raw_detail.splitlines() if ln.strip()]
                prior_for[stage.name] = trimmed_lines or None
            else:
                delta_for[stage.name] = None
                prior_for[stage.name] = None

        choices: dict[str, models.Choice] = {}
        for stage in run_stages:
            choices[stage.name] = models.select(
                state, stage.role, stage=stage.name, task=task, attempts=attempt,
                pool=self.provider_pool, cooldowns=self.cooldowns,
            )

        results: dict[str, tuple[bool, str, str | None]] = {}
        gate_exceptions: set[str] = set()
        lock = threading.Lock()
        self._folded_methodology[tid] = folded_methodology

        def one(stage: rigor.Stage) -> None:
            try:
                prior_kw = (
                    {"prior_review_findings": prior_for[stage.name]}
                    if prior_for.get(stage.name)
                    else {}
                )
                got = self._agent_stage(
                    task, stage, worktree, findings, discard=False,
                    forced_choice=choices[stage.name],
                    delta_from=delta_for.get(stage.name),
                    **prior_kw,
                )
            except Exception as error:          # one gate failing never hides the others
                with lock:
                    gate_exceptions.add(stage.name)
                got = (False, f"{type(error).__name__}: {error}", None)
            with lock:
                results[stage.name] = got

        try:
            threads = [threading.Thread(target=one, args=(s,), name=f"jbi-{tid}-{s.name}",
                                        daemon=True) for s in run_stages]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            self._folded_methodology.pop(tid, None)
        wt.discard_changes(worktree)

        ordered: list[tuple[bool, str, str | None]] = []
        new_passed: dict[str, str] = {}
        new_failed: list[str] = []
        for s in stages:
            if s.name in host_results:
                res = host_results[s.name]
            elif s.name in reused:
                res = (True, reused[s.name], None)
            else:
                res = results.get(s.name, (False, f"{s.name} did not report", None))
            ordered.append(res)
            if res[0]:
                if head_rev:
                    new_passed[s.name] = head_rev
            else:
                new_failed.append(s.name)

        gate_result_map = {
            s.name: (ok, d) for s, (ok, d, _m) in zip(stages, ordered)
        }
        if folded_methodology and mech_failed:
            mech_detail = "methodology-audit (host): " + "; ".join(mech_findings)
            gate_result_map[rigor.METHODOLOGY_AUDIT_STAGE] = (False, mech_detail)
            new_failed.append(rigor.METHODOLOGY_AUDIT_STAGE)
        passed = all(ok for ok, _detail, _model in ordered) and not (folded_methodology and mech_failed)
        failing_details = [d for ok, d, _m in ordered if not ok]
        if folded_methodology and mech_failed:
            failing_details.append("methodology-audit (host): " + "; ".join(mech_findings))
        provider_outage = (
            not passed
            and bool(failing_details)
            and any(_is_stage_outage(d) for d in failing_details)
        )
        if provider_outage and head_rev:
            preserved_passed = {
                k: v for k, v in prev_passed.items()
                if v == head_rev and k not in new_failed
            }
            preserved_passed.update(new_passed)
            new_passed = preserved_passed
        prev_rounds = int(task.get("review_rounds", 0) or 0)
        review_rounds = prev_rounds if provider_outage else (prev_rounds + 1)
        advisory_capped = False
        if not passed and not provider_outage and not mech_failed and review_rounds >= 2:
            if failing_details and not any(_has_blocking_severity(d) for d in failing_details):
                passed = True
                advisory_capped = True
                self.store.log(
                    "task",
                    f"{tid}: review cap reached (round {review_rounds}) with no CRITICAL/HIGH findings; passing with advisory notes",
                    task=tid,
                )

        gate_outcomes: dict[str, tuple[str, str]] = {}
        for s, (s_ok, s_detail, s_model) in zip(stages, ordered):
            if s_ok or advisory_capped:
                gate_outcomes[s.name] = ("passed", s_detail)
            else:
                is_real = (
                    s.name not in gate_exceptions
                    and s.name in results
                    and s.name not in host_results
                    and _is_review_findings_verdict(s, [s_detail], model=s_model)
                )
                gate_outcomes[s.name] = ("verdict" if is_real else "non_verdict", s_detail)
        if folded_methodology and not mech_failed:
            rev_ran = rigor.REVIEW_CASCADE_STAGE in results
            rev_status = (gate_outcomes.get(rigor.REVIEW_CASCADE_STAGE) or ("non_verdict", ""))[0]
            gate_outcomes[rigor.METHODOLOGY_AUDIT_STAGE] = (
                ("passed", "")
                if (rev_ran and (passed or rev_status in ("passed", "verdict")))
                else ("non_verdict", "")
            )

        paused = self._is_task_interrupted_by_pause(tid) or tid in self._gate_paused
        if self._stopping not in ("quit", "kill", "standdown") and not paused:
            recorded = dict(self.store.read(f"/plan/tasks/{tid}/stages") or {})
            for s, (s_ok, s_detail, s_model) in zip(stages, ordered):
                effective_ok = s_ok or advisory_capped
                provider_label = (
                    "host"
                    if s.name in host_results
                    else ("reused" if s.name in reused else self._stage_provider(tid, s.name, attempt))
                )
                stage_entry: dict[str, Any] = {
                    "status": "passed" if effective_ok else "failed",
                    "detail": (f"[advisory-capped round {review_rounds}] {s_detail}" if (advisory_capped and not s_ok) else s_detail)[:briefs.MAX_REVIEW_DETAIL],
                    "model": s_model,
                    "provider": provider_label,
                }
                stage_reported = (s.name in results) and (s.name not in host_results) and (s.name not in reused)
                stage_outage = (not s_ok) and _is_stage_outage(s_detail, s_model)
                if head_rev and stage_reported and not stage_outage:
                    stage_entry["reviewed_commit"] = head_rev
                recorded[s.name] = stage_entry
            if folded_methodology:
                if mech_failed:
                    recorded[rigor.METHODOLOGY_AUDIT_STAGE] = {
                        "status": "failed",
                        "detail": ("methodology-audit (host): " + "; ".join(mech_findings))[:briefs.MAX_REVIEW_DETAIL],
                        "model": None,
                        "provider": "host",
                    }
                else:
                    recorded[rigor.METHODOLOGY_AUDIT_STAGE] = {
                        "status": "passed" if passed else "failed",
                        "detail": (
                            "deterministic host mechanical checks passed (folded into review-cascade)"
                            if mech_checked
                            else "folded into review-cascade (standard task)"
                        ),
                        "model": None,
                        "provider": "host" if mech_checked else "folded",
                    }
            raw_prior_open = self.store.read(f"/plan/tasks/{tid}/open_review_findings")
            prior_open = _read_open_review_findings(
                raw_prior_open if isinstance(raw_prior_open, Mapping) else task.get("open_review_findings")
            )
            ch = (Changes()
                  .set("plan", "tasks", tid, "stages", recorded)
                  .set("plan", "tasks", tid, "passed_gates", new_passed if not advisory_capped else {s.name: head_rev for s in stages if head_rev})
                  .set("plan", "tasks", tid, "failed_gates", [] if advisory_capped else new_failed)
                  .set("plan", "tasks", tid, "review_rounds", review_rounds))
            if head_rev:
                ch.set("plan", "tasks", tid, "gate_base_commit", head_rev)
            next_open = _apply_gate_outcomes(prior_open, gate_outcomes)
            if next_open != prior_open:
                ch.set("plan", "tasks", tid, "open_review_findings", next_open)
            self.store.commit("task.stage", ch, {"task": tid})
            if not self._is_task_interrupted_by_pause(tid):
                self.__dict__.setdefault("_last_gate_results", {})[tid] = gate_result_map

        if advisory_capped:
            detail = f"review cap reached (round {review_rounds}): passed with non-blocking advisory notes"
        else:
            failure_lines = [
                "%s: %s" % (s.name, d) for s, (ok, d, _m) in zip(stages, ordered) if not ok
            ]
            if folded_methodology and mech_failed:
                failure_lines.append(
                    f"{rigor.METHODOLOGY_AUDIT_STAGE}: methodology-audit (host): {'; '.join(mech_findings)}"
                )
            detail = "\n".join(failure_lines) or "all parallel gates passed"
        gate_models = ",".join(sorted({m for _ok, _d, m in ordered if m}))
        return passed, detail, gate_models or None

    _slot_poll_interval: float = 1.0

    def _frontier_models(self) -> list[tuple[str, str]]:
        """The frontier models that may write code: all of them, less the ones that the operator blocks.

        `blocked` in model-caps.json holds the block, for example `["implement:claude/claude-opus-5-6"]`. A cap of 0
        means "no limit", so a cap cannot say "none" (2026-12-26: the resolver started Opus while the order was 0 Opus
        implement streams, and each live model switch then stopped it, so D06-B4h never finished its merge). A model
        that the implement cascade names is an order for that model, and it wins over the block.
        """
        blocked = self.model_slots.blocked()
        if not blocked:
            return list(rigor.FRONTIER_ESCALATION_MODELS)
        listed = self.store.read("/config/role_cascades/implement")
        named = {f"{e.get('provider')}/{e.get('model')}".lower() for e in listed or [] if isinstance(e, dict)}
        return [(p, m) for p, m in rigor.FRONTIER_ESCALATION_MODELS
                if f"{p}/{m}".lower() in named or f"implement:{p}/{m}".lower() not in blocked]

    def _frontier_escalation_available(self) -> bool:
        """True when a stalled task may move its implement stage to a frontier model."""
        return bool(self._frontier_models()) and self._frontier_resolver_available()

    def _resolver_choice(self) -> models.Choice | None:
        """The model for a resolver turn. None means the ordinary implement cascade, with its slots and cooldowns."""
        return self._select_frontier_choice() if self._frontier_models() else None

    def _frontier_candidates(self) -> list[models.Choice]:
        """Return ordered non-cooling frontier escalation choices (neon-high -> opus-5-5-high; never carbon)."""
        cooldowns = getattr(self, "cooldowns", None)
        healthy: list[models.Choice] = []
        for provider, model in self._frontier_models():
            if "gemini-4-carbon" in model.casefold():
                continue
            if cooldowns is not None and (
                cooldowns.cooling(f"{provider}/{model}") or cooldowns.cooling(provider)
            ):
                continue
            healthy.append(models.Choice(provider, model, "XL"))
        if healthy:
            return healthy
        provider, model = rigor.FRONTIER_ESCALATION_MODELS[0]
        return [models.Choice(provider, model, "XL")]

    def _select_frontier_choice(self, state: dict | None = None) -> models.Choice:
        """Return the top healthy frontier escalation model (neon-high, fallback opus-5-5-high; never carbon)."""
        return self._frontier_candidates()[0]

    def _select_frontier_with_slot(
        self,
        state: dict,
        *,
        task: dict | None = None,
        preferred: models.Choice | None = None,
    ) -> tuple[models.Choice, model_slots.ModelSlotLease]:
        """Acquire a concurrency slot on a frontier model without falling back to non-frontier implementers."""
        tid = str((task or {}).get("id") or "")
        while True:
            run_id = str((state.get("run") or {}).get("id") or "")
            candidates = self._frontier_candidates()
            if (
                preferred is not None
                and _is_frontier_model(preferred.model)
                and "gemini-4-carbon" not in preferred.model.casefold()
            ):
                candidates = [
                    preferred,
                    *[c for c in candidates if (c.provider, c.model) != (preferred.provider, preferred.model)],
                ]
            acquired = self.model_slots.try_acquire_priority(
                [(c.provider, c.model) for c in candidates],
                task_id=tid,
                run_id=run_id,
                role="implement",
                score=self._score_of(tid),
            )
            if acquired is not None:
                idx, lease = acquired
                return candidates[idx], lease
            last_choice = candidates[0]
            if self._stopping in ("quit", "kill", "standdown") or self._is_task_interrupted_by_pause(tid):
                return last_choice, model_slots.ModelSlotLease(provider=last_choice.provider, model=last_choice.model)
            time.sleep(max(0.02, float(getattr(self, "_slot_poll_interval", 1.0))))
            state = self.store.snapshot()[1]
            if self._halted(tid, state) or self._parks_in_wait(tid, state):
                return last_choice, None            # no slot: the caller starts nothing, also after a quick resume

    def _frontier_resolver_available(self) -> bool:
        """True when at least one uncooled resolver model is enabled or hooked."""
        if not self._frontier_models():
            return True                 # the implement cascade serves the resolver and waits for its own slot
        cooldowns = getattr(self, "cooldowns", None)
        if cooldowns is not None:
            any_uncooled = any(
                not (cooldowns.cooling(provider) or cooldowns.cooling(f"{provider}/{_model}"))
                for provider, _model in self._frontier_models()
            )
            if not any_uncooled:
                return False
        inst_dict = getattr(self, "__dict__", {})
        if (
            "_run_conflict_resolver_subagent" in inst_dict
            or "_agent_stage" in inst_dict
            or "_agent_stage_with_choice" in inst_dict
        ):
            return True
        try:
            snap = self.store.snapshot()
            state = snap[1] if isinstance(snap, tuple) and len(snap) >= 2 and isinstance(snap[1], dict) else {}
        except Exception:
            state = {}
        accounts = state.get("accounts") or {}
        for provider, _model in self._frontier_models():
            if cooldowns is not None and (
                cooldowns.cooling(provider) or cooldowns.cooling(f"{provider}/{_model}")
            ):
                continue
            acct = accounts.get(provider)
            if isinstance(acct, dict) and acct.get("enabled"):
                return True
        return False

    def _select_with_slot(self, state: dict, role: str, *, task: dict | None = None,
                          attempts: int = 0, stage: str | None = None) -> tuple[models.Choice, model_slots.ModelSlotLease]:
        """Select the first healthy cascade model with a free cross-wave concurrency slot.

        Walks the role's ordered priority queue `[rung_0, rung_1, ...]`, skipping any
        cooling/exhausted rung or any rung whose concurrency cap is currently full,
        and atomically acquires the first available slot. Only waits/blocks when
        every healthy rung in the queue is at cap.
        """
        tid = str((task or {}).get("id") or "")
        while True:
            run_id = str(state.get("run", {}).get("id") or "")
            candidates = models.ordered_candidates(
                state, role, stage=stage, task=task, attempts=attempts,
                pool=self.provider_pool, cooldowns=self.cooldowns,
            )
            acquired = self.model_slots.try_acquire_priority(
                [(c.provider, c.model) for c in candidates],
                task_id=tid,
                run_id=run_id,
                role=role,
                score=self._score_of(tid),
            )
            if acquired is not None:
                idx, lease = acquired
                return candidates[idx], lease
            last_choice = candidates[0] if candidates else models.select(
                state, role, stage=stage, task=task, attempts=attempts,
                pool=self.provider_pool, cooldowns=self.cooldowns,
            )
            if self._stopping in ("quit", "kill", "standdown") or self._is_task_interrupted_by_pause(tid):
                return last_choice, model_slots.ModelSlotLease(provider=last_choice.provider, model=last_choice.model)
            time.sleep(max(0.02, float(self._slot_poll_interval)))
            state = self.store.snapshot()[1]
            if self._halted(tid, state) or self._parks_in_wait(tid, state):
                return last_choice, None            # no slot: the caller starts nothing, also after a quick resume

    def _agent_stage(self, task: dict, stage: rigor.Stage, worktree: Path,
                     findings: list[str], *, discard: bool = True,
                     forced_choice: models.Choice | None = None,
                     delta_from: str | None = None,
                     prior_review_findings: list[str] | None = None) -> tuple[bool, str, str | None]:
        tid, attempt = task["id"], task.get("attempts", 0)
        self._finish_reverts(tid, worktree)
        state = self.store.snapshot()[1]
        run_id = str(state.get("run", {}).get("id") or "")
        slot_lease: model_slots.ModelSlotLease | None = None
        reserved = getattr(self, "_reserved_slots", {}).pop(tid, None)
        if reserved is not None and (forced_choice is not None or reserved[0] != stage.name):
            reserved[2].release()
            reserved = None
        if reserved is not None:
            _name, choice, slot_lease = reserved
        elif forced_choice is not None:
            slot_lease = self.model_slots.try_acquire(
                forced_choice.provider, forced_choice.model, task_id=tid, run_id=run_id,
                role=stage.role, score=self._score_of(tid),
            )
            if slot_lease is not None:
                choice = forced_choice
            elif stage.role == "implement" and _is_frontier_model(forced_choice.model):
                choice, slot_lease = self._select_frontier_with_slot(
                    state, task=task, preferred=forced_choice,
                )
            else:
                choice, slot_lease = self._select_with_slot(
                    state, stage.role, stage=stage.name, task=task, attempts=attempt
                )
        else:
            choice, slot_lease = self._select_with_slot(
                state, stage.role, stage=stage.name, task=task, attempts=attempt
            )
        if slot_lease is None:
            return False, self._refuse_start(tid), None
        self._stage_slots[tid, stage.name] = slot_lease
        try:
            extra_kw = (
                {"prior_review_findings": prior_review_findings}
                if prior_review_findings is not None
                else {}
            )
            runs = 0
            while runs <= REVIEW_RERUNS:
                try:
                    ok, detail, model = self._agent_stage_with_choice(
                        task, stage, worktree, findings, state=state, choice=choice,
                        discard=discard, delta_from=delta_from,
                        **extra_kw,
                    )
                except (TaskChanged, TaskHalted) as changed:
                    did = self.active_dispatch.pop(str(changed), None)
                    if did is not None:         # no model ran, so it does not count as a dispatch of the task
                        self.tracking.finish_dispatch(did, verdict="interrupted")
                    if isinstance(changed, TaskHalted):
                        return False, self._refuse_start(tid), None
                    self.store.log("task", f"{tid}: the task changed before {stage.name} started; new brief", task=tid)
                    continue
                runs += 1
                if stage.role == "implement" or not detail.startswith(REVIEW_NOT_DONE):
                    break
                self.store.log("task", f"{tid}: {stage.name} {detail[:300]}; no attempt counted", task=tid)
            return ok, detail, model
        finally:
            self._end_model_use(tid, stage.name)

    def _end_model_use(self, tid: str, stage_name: str) -> None:
        """Give the model slot of this stage back. No session of the stage runs after this call."""
        lease = self._stage_slots.pop((tid, stage_name), None)
        if lease is not None:
            lease.release()

    def _threat_model(self, stage: rigor.Stage, worktree: Path, base_branch: str) -> str | None:
        """The threat model for a review of the code. It comes from the base branch, so a task cannot edit
        the rules of its own review."""
        if stage.name not in (rigor.REVIEW_CASCADE_STAGE, rigor.SECURITY_STAGE) or not (worktree / ".git").exists():
            return None
        path = str(self.store.read("/config/threat_model") or briefs.THREAT_MODEL_PATH)
        ref = f"origin/{base_branch}" if wt.head(worktree, f"origin/{base_branch}") else base_branch
        return wt.git(worktree, "show", f"{ref}:{path}", check=False)

    def _agent_stage_with_choice(self, task: dict, stage: rigor.Stage, worktree: Path,
                                 findings: list[str], *, state: dict, choice: models.Choice,
                                 discard: bool = True,
                                 delta_from: str | None = None,
                                 prior_review_findings: list[str] | None = None) -> tuple[bool, str, str | None]:
        tid, attempt = task["id"], task.get("attempts", 0)
        self._briefed[f"s-{tid}-{stage.name}-{attempt + 1}"] = fields = self._operator_fields(tid)
        task = {**task, **fields}
        shared = briefs.discover_shared_helpers(worktree, task.get("owns")) if stage.role == "implement" else None
        limits = rigor.task_timeouts(task)
        ckpt_path = self.run_dir / "checkpoints" / f"{tid}.json"
        ckpt_note: str | None = None
        if stage.role == "implement" and ckpt_path.is_file():
            try:
                data = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    parts = [f"Resuming after {data.get('reason', 'previous attempt')}"]
                    prov, mod = data.get("provider"), data.get("model")
                    if prov and mod:
                        parts[0] += f" on {prov}/{mod}"
                    parts[0] += "."
                    if data.get("commit"):
                        parts.append(f"WIP commit {str(data['commit'])[:10]} already saved worktree edits.")
                    files = data.get("files") or []
                    if isinstance(files, list) and files:
                        shown = ", ".join(str(f) for f in files[:15])
                        extra = f" (+{len(files) - 15} more)" if len(files) > 15 else ""
                        parts.append(f"Already modified: {shown}{extra}.")
                    parts.append("Inspect git diff and continue from existing edits without redoing completed work.")
                    ckpt_note = " ".join(parts)
            except (OSError, ValueError):
                pass
        base_branch = self._sync_base_branch(state.get("config", {}).get("rigor"))
        shared_diff: str | None = None
        if stage.role in ("review", "security") and stage.name != rigor.DRY_RUN_STAGE:
            diff_base = delta_from or base_branch
            head_rev = wt.head(worktree, "HEAD") or str(task.get("commit") or "")
            cache_key = (tid, head_rev, str(diff_base or ""))
            with self._shared_diff_lock:
                cached_diff = self._shared_diff_cache.get(cache_key)
            if cached_diff is None:
                cached_diff = briefs.build_shared_diff_block(worktree, diff_base)
                with self._shared_diff_lock:
                    self._shared_diff_cache[cache_key] = cached_diff
            shared_diff = cached_diff
        review_head = wt.head(worktree, "HEAD") if stage.role != "implement" and (worktree / ".git").exists() else None
        fold_meth = bool(stage.name == rigor.REVIEW_CASCADE_STAGE and self._folded_methodology.get(tid, False))
        open_kw = (
            {"open_review_findings": task["open_review_findings"]}
            if stage.role == "implement" and _has_open_review_findings(task.get("open_review_findings"))
            else {}
        )
        # The fields of `task` are fresh here, so the amendments that changed them must be too.
        amended = {**task, "amendments": self.store.read(f"/plan/tasks/{tid}/amendments") or []}
        brief, receipt = briefs.write(self.run_dir, task=amended, role=stage.role, stage=stage.name,
                                      attempt=attempt, findings=findings if stage.role == "implement" or stage in (rigor.METHOD_REVIEW, rigor.DIAGNOSIS) else None,
                                      shared_helpers=shared, checkpoint_note=ckpt_note,
                                      base_branch=base_branch, delta_from=delta_from,
                                      service_catalog=self._service_catalog(task["id"]),
                                      shared_diff=shared_diff,
                                      fold_methodology=fold_meth,
                                      prior_review_findings=prior_review_findings,
                                      reviewed_commit=review_head,
                                      threat_model=self._threat_model(stage, worktree, base_branch),
                                      decisions=briefs.conductor_decisions(self.store.read("/requests"), tid),
                                      **open_kw)
        job = agents.AgentJob(choice.provider, choice.model, tid, stage.role, worktree, brief, receipt,
                              attempt, tuple(task.get("owns") or ()))
        if choice.provider != "simulator":
            self._task_lease(tid, worktree)
            lite_spec = self._store_lite_spec(
                tid, stage.name, worktree, choice.model, attempt, brief, receipt,
                self.run_dir / "sessions" / f"s-{tid}-{stage.name}-{attempt + 1}", limits["agent_timeout_s"],
                provider=choice.provider)
            job = agents.AgentJob(**{**job.__dict__, "spec_path": lite_spec})
        merge_active = bool(stage.role == "implement" and wt.merge_in_progress(worktree))
        pre_impl_head = (
            wt.head(worktree, "HEAD")
            if stage.role == "implement" and (worktree / ".git").exists()
            else None
        )
        pre_merge_unowned_sigs: dict[str, bytes | None] = {}
        if merge_active:
            owns_pre = task.get("owns") or []
            reads_pre = task.get("reads") or []
            for rel in _unowned_or_read_only(wt.dirty_paths(worktree), owns_pre, reads_pre, require_owns=True):
                target = worktree / rel
                try:
                    pre_merge_unowned_sigs[rel] = (
                        target.read_bytes() if target.is_file() and not target.is_symlink() else None
                    )
                except OSError:
                    pre_merge_unowned_sigs[rel] = None
        limits = rigor.task_timeouts(task)
        use_watchdog = choice.provider != "simulator" or bool(state.get("config", {}).get("enforce_timeouts"))
        if use_watchdog:
            session = self.run_session(
                tid, stage.name, agents.command(job), worktree, choice.provider, choice.model, attempt,
                timeout_sec=float(limits["agent_timeout_s"]),
                idle_timeout_sec=float(limits["idle_timeout_s"]),
            )
        else:
            session = self.run_session(tid, stage.name, agents.command(job), worktree, choice.provider,
                                       choice.model, attempt)
        if self._stopping in ("quit", "kill", "standdown"):
            return False, f"stopped by {self._stopping}", choice.model
        if self._is_task_interrupted_by_pause(tid):
            is_model_switch = tid in getattr(self, "_model_switch_preempted", ())
            pause_label = "live model switch" if is_model_switch else "operator pause"
            ckpt_reason = "live-model-switch" if is_model_switch else "operator-pause"
            if stage.role == "implement" and (worktree / ".git").exists():
                owns = task.get("owns") or []
                reads = task.get("reads") or []
                dirty_all = wt.dirty_paths(worktree)
                unsafe = _unowned_or_read_only(dirty_all, owns, reads)
                unsafe_set = set(unsafe)
                dirty = [p for p in dirty_all if p not in unsafe_set]
                wip = None
                if not unsafe and not merge_active:
                    try:
                        wip = wt.commit_all(worktree, f"{tid}: work in progress ({pause_label})") or wt.head(worktree, "HEAD")
                    except wt.GitError:
                        wip = wt.head(worktree, "HEAD")
                    if wip:
                        self._task_update(tid, commit=wip)
                        self.tracking.record_commit(tid, wip)
                try:
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    ckpt_path.write_text(json.dumps({
                        "task": tid,
                        "reason": ckpt_reason,
                        "provider": choice.provider,
                        "model": choice.model,
                        "commit": wip,
                        "files": dirty,
                        "ts": now(),
                    }), encoding="utf-8")
                except OSError:
                    pass
            elif discard and tid in self._pause_stops:
                wt.discard_changes(worktree)    # the edits of a reviewer are not the work of the task
            return False, f"interrupted by {pause_label}", choice.model
        reason = session.status.get("reason")
        declared = self._declared_names(tid, task)
        result = briefs.parse_receipt(receipt, declared)
        if result is not None and result.task != tid:       # a line in the receipt of another task asks nothing here
            result = replace(result, findings=briefs.person_text("\n".join(result.findings), (), receipt, own=False).splitlines())
        wip_sha: str | None = None
        if stage.role == "implement":
            owns = task.get("owns") or []
            reads = task.get("reads") or []
            check_syntax = choice.provider != "simulator" or bool(state.get("config", {}).get("enforce_syntax_guards"))
            if merge_active:
                dirty_after = wt.dirty_paths(worktree)
                unowned_now = _unowned_or_read_only(dirty_after, owns, reads)
                unowned_changed: list[str] = []
                for rel in unowned_now:
                    if rel not in pre_merge_unowned_sigs:
                        unowned_changed.append(rel)
                    else:
                        target = worktree / rel
                        try:
                            cur_bytes = (
                                target.read_bytes() if target.is_file() and not target.is_symlink() else None
                            )
                        except OSError:
                            cur_bytes = None
                        if cur_bytes != pre_merge_unowned_sigs[rel]:
                            unowned_changed.append(rel)
                guard_errors = [f"modified unowned path {', '.join(unowned_changed)}"] if unowned_changed else []
                if not guard_errors and check_syntax:
                    unowned_set = set(unowned_now)
                    owned_dirty = [p for p in dirty_after if p not in unowned_set]
                    for rel in wt.has_conflict_markers(worktree, owned_dirty):
                        guard_errors.append(f"unresolved conflict markers in {rel}")
                if guard_errors:
                    self._guard_failed.add(tid)
                    return False, "; ".join(guard_errors), choice.model
                if wt.merge_in_progress(worktree):
                    self._task_update(tid, receipt=str(receipt))
                    if result is not None:
                        ckpt_path.unlink(missing_ok=True)
                else:
                    if reads:
                        if owns:
                            sha = wt.commit_owned(
                                worktree, f"{tid}: implement attempt {attempt + 1}", owns, reads=reads
                            )
                        elif not _unowned_or_read_only(wt.dirty_paths(worktree), owns, reads):
                            sha = wt.commit_all(worktree, f"{tid}: implement attempt {attempt + 1}")
                        else:
                            sha = None
                    else:
                        sha = wt.commit_all(worktree, f"{tid}: implement attempt {attempt + 1}")
                    sha = sha or wt.head(worktree, "HEAD")
                    wip_sha = sha
                    self._task_update(tid, commit=sha, receipt=str(receipt))
                    if sha:
                        self.tracking.record_commit(tid, sha)
                    if result is not None:
                        ckpt_path.unlink(missing_ok=True)
            else:
                if check_syntax:
                    # The lint can take 90 s and needs no model, so another task gets the slot now.
                    self._end_model_use(tid, stage.name)
                    dirty_for_fix = wt.dirty_paths(worktree)
                    fixed_files = guards.autofix_worktree_edits(
                        worktree,
                        dirty_for_fix,
                        owns,
                        reads=reads,
                        source_root=wt.deps_source_root(self.repo),
                        log=self._tool_log(tid),
                    )
                    if fixed_files:
                        self._note_host_touched(tid, fixed_files)
                        self.store.log(
                            "task",
                            f"{tid}: host autofix formatted {len(fixed_files)} owned file(s): {', '.join(fixed_files[:5])}",
                            task=tid,
                        )
                    plain = guards.undo_reformatting(
                        worktree, self._sync_base_branch(rigor.effective(task, state.get("config") or {})[0]), owns,
                        reads=reads,
                        source_root=wt.deps_source_root(self.repo), log=self._tool_log(tid))
                    if plain:
                        self._note_host_touched(tid, plain)
                        self.store.log("task", f"{tid}: removed whole-file reformatting from {len(plain)} old "
                                       f"file(s): {', '.join(plain[:5])}", task=tid)
                    guard_errors = guards.validate_worktree_edits(worktree, owns, reads=reads, log=self._tool_log(tid))
                elif owns or reads:
                    unowned = _unowned_or_read_only(wt.dirty_paths(worktree), owns, reads)
                    guard_errors = [f"modified unowned path {', '.join(unowned)}"] if unowned else []
                else:
                    guard_errors = []
                if guard_errors:
                    if any(e.startswith("modified unowned path") for e in guard_errors):
                        kept = wt.commit_owned(
                            worktree, f"{tid}: implement draft attempt {attempt + 1}", owns, reads=reads
                        )
                        if kept:
                            self._task_update(tid, commit=kept)
                            self.tracking.record_commit(tid, kept)
                        wt.discard_changes(worktree)
                    else:
                        draft_sha = wt.commit_all(worktree, f"{tid}: implement draft attempt {attempt + 1}") or wt.head(worktree, "HEAD")
                        if draft_sha:
                            self._task_update(tid, commit=draft_sha)
                            self.tracking.record_commit(tid, draft_sha)
                    self._guard_failed.add(tid)
                    return False, "; ".join(guard_errors), choice.model
                sha = wt.commit_all(worktree, f"{tid}: implement attempt {attempt + 1}")
                sha = sha or wt.head(worktree, "HEAD")
                wip_sha = sha
                self._task_update(tid, commit=sha, receipt=str(receipt))
                if sha:
                    self.tracking.record_commit(tid, sha)
                if result is not None and result.passed and (worktree / ".git").exists():
                    pinned_impl = wt.task_git(worktree)
                    refreshed = self._maybe_refresh_derived_pins(tid, worktree, pinned_impl)
                    if refreshed:
                        self._note_host_touched(tid, refreshed)
                        refreshed_sha = wt.head(worktree, "HEAD")
                        if refreshed_sha:
                            wip_sha = refreshed_sha
                if result is not None:
                    ckpt_path.unlink(missing_ok=True)
        elif discard:
            wt.discard_changes(worktree)        # verifiers and reviewers never edit code
        if result is None:
            excerpt = str(session.status.get("final_text") or session.status.get("stderr_excerpt") or "").strip()
            excerpt = briefs.person_text(excerpt, (), receipt, own=False)
            code = session.status.get("exit_code")
            closed = reason == "sighup"         # somebody ended the tmux server: no fault of the model or its lane
            if closed:
                detail = f"{WINDOW_CLOSED} (exit {code}, {reason})"
            elif excerpt:
                suffix = f" (exit {code}, {reason})" if reason else f" (exit {code})"
                detail = f"{excerpt[:1500]}{suffix}"
            elif reason:
                detail = f"no valid receipt (exit {code}, {reason})"
            else:
                detail = f"no valid receipt (exit {code}, agent produced no stderr)"
            cooled_ev = None if closed else self._maybe_cool_lane(tid, choice, session, detail)
            refused = code not in (None, 0) and _provider_refused_model(detail)     # its lane has a longer wait already
            circuit_s = None if closed or refused else self.cooldowns.record_failure(
                choice.provider, choice.model, reason or "no valid receipt")
            if circuit_s is not None:
                if hasattr(self, "_persist_cooldowns"):
                    self._persist_cooldowns()
                self.store.log(
                    "cascade",
                    f"{tid}: {choice.provider}/{choice.model} tripped consecutive-failure circuit breaker ({int(circuit_s)}s)",
                    task=tid,
                )
            zero_work = not closed and (refused or self._is_zero_work_error(choice, session, detail))
            if zero_work:
                self._zero_work_reroute.add(tid)
            provider_reroutable = (
                _permanent_model_error(detail)
                or cooled_ev is not None
                or _transient_provider_error(detail)
                or zero_work
            )
            if stage.role == "implement":
                ckpt_reason = (
                    reason
                    or ("quota-switchover" if cooled_ev is not None else None)
                    or ("provider-switchover" if provider_reroutable else "no-receipt")
                )
                changed_files: list[str] = []
                if wip_sha:
                    try:
                        out = wt.git(worktree, "show", "--name-only", "--pretty=format:", wip_sha, check=False)
                        changed_files = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
                    except Exception:
                        changed_files = []
                try:
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    ckpt_path.write_text(json.dumps({
                        "task": tid,
                        "attempt": attempt + 1,
                        "reason": ckpt_reason,
                        "provider": choice.provider,
                        "model": choice.model,
                        "commit": wip_sha,
                        "files": changed_files[:40],
                    }), encoding="utf-8")
                except OSError:
                    pass
            if stage.role == "implement" and findings and not provider_reroutable and not closed:
                note = _no_receipt_note(code, reason, excerpt)
                preserved = [f for f in findings if not f.startswith(NO_RECEIPT)]
                detail = "\n".join([note, *preserved[:80]])
            return False, detail, choice.model
        check_noop_ci = (
            choice.provider != "simulator"
            or bool(state.get("config", {}).get("enforce_noop_ci_guard"))
        )
        if (
            stage.role == "implement"
            and check_noop_ci
            and result.passed
            and wip_sha
            and wip_sha == pre_impl_head
            and not merge_active
        ):
            cur_base_sha = (
                wt.head(self.repo, base_branch)
                if self.repo and (Path(self.repo) / ".git").exists()
                else None
            )
            prior_ci_red = any(
                row.get("task_id") == tid
                and row.get("state") == "failed"
                and row.get("head_sha") == wip_sha
                and (not cur_base_sha or row.get("base_commit") == cur_base_sha)
                for row in (self.tracking.fleet().get("ci_submissions") or [])
            )
            if prior_ci_red:
                self._guard_failed.add(tid)
                header = (
                    f"no-op implement rejected: commit {wip_sha[:9]} already failed CI RED "
                    f"on base {(cur_base_sha or '')[:9]} and implement made zero edits. "
                    "Commit a fix inside owned paths (including owned test/e2e fixtures) "
                    "or emit a FAIL receipt with OUT_OF_SCOPE [<path>]: <reason>."
                )
                preserved_ci = [
                    f for f in (findings or [])
                    if f and not f.startswith("no-op implement rejected:")
                ]
                combined = "\n".join([header, *(result.findings or ()), *preserved_ci[:80]])
                self.store.log("task", f"{tid}: {header}", task=tid)
                return False, combined, choice.model
        if stage.role != "implement" and result.passed:
            not_done = briefs.review_not_done(result, review_head)
            if not_done:
                return False, f"{REVIEW_NOT_DONE}{not_done}", choice.model
        self._record_lane_verdict(tid, stage, choice, result.passed, result.findings)
        return result.passed, "\n".join(result.findings), choice.model

    def _record_lane_verdict(self, tid: str, stage: rigor.Stage, choice: models.Choice, passed: bool,
                             findings: Iterable[str]) -> None:
        """Tell the lane circuit breaker that the model answered.

        A model that returns a valid receipt works. A FAIL verdict is about the code or the task, never
        about the model (2026-12-24: correct FAIL receipts of reviewers, and later of implementers that
        reported a missing file, paused the Opus lane). Only a session with no valid receipt counts."""
        was_refused = f"{choice.provider}/{choice.model}" in self.cooldowns.refused()
        self.cooldowns.record_success(choice.provider, choice.model)
        if was_refused:
            self._persist_cooldowns()
            self.wake()

    def _maybe_cool_lane(self, tid: str, choice: models.Choice, session: Session, detail: str) -> exhaustion_mod.ExhaustionEvent | None:
        """Cool a provider/model lane when dispatch failed before productive work or hit a provider limit.

        Detects subscription-usage exhaustion (via `jbi.exhaustion`) separately from transient
        rate-limiting, persists reset timestamps to the run store, and logs cascade failover
        or run pause status.
        """
        if choice.provider == "simulator":
            return None
        code = session.status.get("exit_code")
        permanent = code not in (None, 0) and _permanent_model_error(detail)
        if code in (None, 0) and not permanent:
            return None
        lower = detail.lower()
        # A before_run refusal ("workdir is not clean", a live lease) is the
        # environment's fault, never the provider's: cooling its lane would flip
        # the whole run onto the next rung for nothing.
        if "before_run refused" in lower or "prompt too large" in lower:
            return None
        lane_key = f"{choice.provider}/{choice.model}"
        if permanent:
            self.cooldowns.mark(lane_key, math.inf, reason="retired by provider", scope="lane")
            if hasattr(self, "_persist_cooldowns"):
                self._persist_cooldowns()
            self.store.log("cascade", f"{tid}: {lane_key} is retired by its provider; "
                                      "the lane cools for the whole run", task=tid)
            return None
        if _provider_refused_model(detail):
            wait = self.cooldowns.refuse(lane_key)
            if hasattr(self, "_persist_cooldowns"):
                self._persist_cooldowns()
            self.store.log("cascade", f"{tid}: {lane_key} cools for {int(wait)}s; {models.REFUSED}", task=tid)
            return None
        ev = exhaustion_mod.detect_exhaustion(
            detail,
            provider=choice.provider,
            model=choice.model,
            exit_code=code,
            now=datetime.now(timezone.utc),
        )
        if ev is not None:
            self.cooldowns.mark(
                lane_key,
                ev.cooldown_seconds,
                exhausted=True,
                reason=ev.reason,
                scope=ev.scope,
                reprobe=bool(ev.auth_reprobe),
            )
            if ev.scope == "provider":
                self.cooldowns.mark(
                    choice.provider,
                    ev.cooldown_seconds,
                    exhausted=True,
                    reason=ev.reason,
                    scope="provider",
                    reprobe=bool(ev.auth_reprobe),
                )
            if hasattr(self, "_persist_cooldowns"):
                self._persist_cooldowns()
            next_note = ""
            try:
                snap = self.store.snapshot()
                state = snap[1] if isinstance(snap, tuple) and len(snap) >= 2 and isinstance(snap[1], dict) else None
                if isinstance(state, dict):
                    cs = models.cascade_status(state, self.cooldowns)
                    if cs.configured:
                        if cs.active is not None:
                            next_note = f"; switching cascade to {cs.active.provider}/{cs.active.model}"
                        else:
                            next_note = "; all cascade models exhausted — pausing until limits refresh"
            except Exception:
                pass
            target_desc = f"{lane_key} and {choice.provider}" if ev.scope == "provider" else lane_key
            reset_desc = "until the stated reset" if not ev.reset_estimated else "until next refresh probe"
            self.store.log(
                "cascade",
                f"{tid}: {choice.provider} quota is spent; {target_desc} cool for {int(ev.cooldown_seconds)}s, "
                f"{reset_desc}{next_note}",
                task=tid,
            )
            return ev
        # The provider tokens come from the harness text only, never from the agent text after
        # the marker (task output never cools a lane).
        harness = _harness_text(detail)
        harness_lower = harness.lower()
        provider_error = any(tok in harness_lower for tok in (
            "429", "529", "401", "403", "502", "503", "504",
            "rate limit", "rate_limit", "quota", "overloaded", "capacity",
            "authentication_error", "transport failure", "connection refused",
            "resource_exhausted", "credential broker failed",
            "retries exhausted",
        ))
        zero_turn_error = self._is_zero_work_error(choice, session, detail)
        if provider_error or zero_turn_error:
            self.cooldowns.mark(lane_key, 120.0, exhausted=False, reason="transient dispatch error", scope="lane")
            if hasattr(self, "_persist_cooldowns"):
                self._persist_cooldowns()
            self.store.log("cascade", f"{tid}: {lane_key} cooled after dispatch error", task=tid)
        return None

    @staticmethod
    def _is_zero_work_error(choice: models.Choice, session: Session, detail: str) -> bool:
        """True when a non-simulator provider exited non-zero before consuming any tokens/turns."""
        if choice.provider == "simulator":
            return False
        code = session.status.get("exit_code")
        if code in (None, 0):
            return False
        lower = detail.lower()
        if "before_run refused" in lower or "prompt too large" in lower:
            return False
        if session.status.get("turns") == 0:
            return True
        usage = session.status.get("usage")
        if isinstance(usage, dict):
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            if in_tok == 0 and out_tok == 0:
                return True
        return False

    # ---- lease widening and base sync -------------------------------------------------

    def _sync_base_branch(self, level: str | None = None) -> str:
        if level == "wave-epic":
            epic = self.store.read("/config/epic_branch")
            if epic:
                return str(epic)
        return str(
            self.store.read("/bootstrap/branch")
            or self.store.read("/bootstrap/base_branch")
            or self.branch
            or self.base_branch
        )

    def _initial_lease_conflicts(self, tid: str, owns: Iterable[str]) -> list[tuple[str, str]]:
        """Return `[(path, holder_tid), ...]` for any live unreleased sibling lease overlapping `owns`."""
        return self._lease_conflicts_in(self.tracking.fleet()["leases"], tid, owns, self._additive_paths())

    @staticmethod
    def _lease_conflicts_in(leases: Iterable[dict], tid: str, owns: Iterable[str],
                            additive: Iterable[str]) -> list[tuple[str, str]]:
        live_leases = [row for row in leases if row.get("released_at") is None and row.get("task_id") != tid]
        conflicts: list[tuple[str, str]] = []
        for raw in owns:
            try:
                norm = "*" if str(raw).strip() == "*" else tracking_mod.normalize_path(raw)
            except Exception:
                continue
            for lease in live_leases:
                if any(tracking_mod.paths_conflict(norm, held, additive) for held in (lease.get("owns") or [])):
                    conflicts.append((norm, str(lease["task_id"])))
                    break
        return conflicts

    @contextlib.contextmanager
    def _lease_turn(self) -> Iterator[None]:
        """One run at a time compares its paths with the peer runs and takes them. The end of a process frees it."""
        monitor = getattr(self, "_peer_monitor", None)
        if monitor is None:
            yield
            return
        name = hashlib.sha256(monitor.repo_id.encode()).hexdigest()[:12]
        with open(self.run_dir.parent / f".lease-turn-{name}.lock", "a+", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _peer_holder(self, tid: str, task: dict, paths: Iterable[str]) -> tuple | None:
        """The lease of a peer run that holds one of `paths` now. Call it inside `_lease_turn`."""
        monitor = getattr(self, "_peer_monitor", None)
        return None if monitor is None else peer_coordination.find_peer_lease_conflict(
            paths,
            peer_coordination.blocking_leases(
                monitor.snapshot(force=True).active_leases, run_name=self.run_dir.name, task_id=tid,
                awaiting_review=task.get("status") == "awaiting_review"),
            additive=self._additive_paths())

    @contextlib.contextmanager
    def owns_turn(self, tid: str, owns: Iterable[str]) -> Iterator[None]:
        """The lease turn for `task.override` of owns. A new path that a peer run holds is refused, as for a sibling.

        A task with no live lease takes no path now: `_take_lease` makes it wait for the peer run."""
        with self._lease_turn():
            task = self.store.read(f"/plan/tasks/{tid}") or {}
            had = set(task.get("owns") or [])
            live = any(r["task_id"] == tid and r["released_at"] is None for r in self.tracking.fleet()["leases"])
            hit = self._peer_holder(tid, task, [p for p in owns if p not in had]) if live else None
            if hit is not None:
                raise ProtocolError("conflict", f"lease conflict: task {tid} asks for {hit[1]!r}, which overlaps "
                                    f"{hit[2]!r} held by {hit[0].run_name}:{hit[0].task_id}", task=tid)
            yield

    def _take_lease(self, tid: str, worktree: Path) -> bool:
        """Take the lease of `tid`, unless a peer run took one of its paths since the scheduler looked.

        A peer run ignores the lease of a `ready` task, so the task says `running` before the turn ends
        (2026-12-29: D06-B4h held its lease for 4 minutes as `ready`, and S03-B6b took the same file)."""
        with self._lease_turn():
            task = self.store.read(f"/plan/tasks/{tid}") or {}
            if tid not in self._handovers:
                hit = self._peer_holder(tid, task, task.get("owns") or [])
                if hit is not None:
                    self.store.log("peer", f"{tid}: does not start; {hit[0].run_name}:{hit[0].task_id} "
                                   f"took {hit[2]!r} first", task=tid)
                    return False
            self._task_lease(tid, worktree)
            self.__dict__.setdefault("_yielded", {}).pop(tid, None)
            if task.get("status") == "ready":
                self._task_update(tid, status="running")
        return True

    def _acquire_task_lease_or_wait(self, tid: str, worktree: Path) -> bool:
        """Acquire `tid`'s initial task lease, waiting cleanly if a sibling lease overlaps."""
        logged: set[tuple[str, str]] = set()
        wait_t0: float | None = None
        last_conflict: tuple[str, str] | None = None
        try:
            while not self._stopping:
                if self.store.read(f"/plan/tasks/{tid}/status") == "paused" or wait_t0 is not None and (
                        self._halted(tid) or self._parks_in_wait(tid)):
                    return False
                try:
                    if not self._take_lease(tid, worktree):
                        return False                # the scheduler starts it when the peer run is done
                    if wait_t0 is not None and last_conflict is not None:
                        try:
                            self.metrics.record_lease_wait(tid, last_conflict[1], last_conflict[0], time.monotonic() - wait_t0)
                        except Exception:
                            pass
                    return True
                except tracking_mod.LeaseError:
                    owns = list(self.store.read(f"/plan/tasks/{tid}/owns") or [])
                    conflicts = self._initial_lease_conflicts(tid, owns)
                    if not conflicts:
                        raise
                    if wait_t0 is None:
                        wait_t0 = time.monotonic()
                    last_conflict = conflicts[0]
                    with self._lock:
                        self._waiting_for_lease.add(tid)
                    self._note_lease_wait(tid, dict(conflicts))
                    for item in conflicts:
                        if item not in logged:
                            logged.add(item)
                            path, other_tid = item
                            self.store.log("lease", f"waiting on sibling lease from {other_tid} for {path}", task=tid)
                    self.store.wait(self.store.seq, self.sibling_lease_poll_interval)
            return False
        finally:
            with self._lock:
                self._waiting_for_lease.discard(tid)
            self._note_lease_wait(tid, {})

    def _record_agent_auto_widened(
        self,
        tid: str,
        paths: Iterable[str],
        prior_owns: Iterable[str],
        *,
        exempt_paths: Iterable[str] = (),
    ) -> None:
        """Record newly acquired agent-widened paths on `auto_widened_owns` after a sibling wait."""
        exempt = {str(p).strip() for p in exempt_paths if isinstance(p, str) and str(p).strip()}
        prior_list = [str(p).strip() for p in prior_owns if isinstance(p, str) and str(p).strip()]
        lock = getattr(self, "_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            task_doc = self.store.read(f"/plan/tasks/{tid}")
            if not isinstance(task_doc, dict):
                return
            cur_owns = list(task_doc.get("owns") or [])
            auto_prior = [
                str(p).strip() for p in (task_doc.get("auto_widened_owns") or ())
                if isinstance(p, str) and str(p).strip()
            ]
            fresh: list[str] = []
            for raw in paths:
                try:
                    norm = tracking_mod.normalize_path(str(raw).strip())
                except Exception:
                    continue
                if norm in exempt or norm in auto_prior or norm in fresh:
                    continue
                if wt.path_owned(norm, prior_list):
                    continue
                if wt._path_declared(norm, cur_owns) or norm in cur_owns:
                    fresh.append(norm)
            if fresh:
                self.store.commit(
                    "task.override",
                    Changes().set("plan", "tasks", tid, "auto_widened_owns", [*auto_prior, *fresh]),
                    {"task": tid},
                )

    def _widen_unleased_or_collect_conflicts(
        self,
        tid: str,
        candidates: Iterable[str],
        *,
        name_owned: bool = False,
        enforce_agent_cap: bool = False,
        worktree: Path | None = None,
        out_refused: list[str] | None = None,
        out_reasons: dict[str, str] | None = None,
    ) -> tuple[list[str], list[tuple[str, str]]]:
        """Widen `owns` for unleased paths and return `(widened, [(path, holder_tid), ...])`.

        `name_owned` also adds a path that a companion rule already covers, so that the brief names it.
        Paths declared in `reads` are refused for every caller, whether or not `enforce_agent_cap`
        is set. When `enforce_agent_cap=True`, applies the 6-path cap, 2,500-line limit, and
        same-module rule before taking `_lease_turn` and records newly widened paths on
        `auto_widened_owns`. Host pin refreshers, merge conflicts, lease waits, and diagnosis call
        this without `enforce_agent_cap`.
        """
        cand_list = list(candidates)
        wt_path = worktree
        if wt_path is None:
            run_dir = getattr(self, "run_dir", None)
            if run_dir is not None:
                cand_wt = Path(run_dir) / "worktrees" / tid
                if cand_wt.is_dir():
                    wt_path = cand_wt
            if wt_path is None:
                repo = getattr(self, "repo", None)
                if repo is not None and Path(repo).is_dir():
                    wt_path = Path(repo)

        pre_owns: list[str] = []
        pre_pruned: list[str] = []
        pre_reads: list[str] = []
        pre_auto: list[str] = []
        refused: list[str] = []
        refused_reasons: dict[str, str] = {}
        pre_needed: list[str] = []
        if enforce_agent_cap:
            pre_doc = self.store.read(f"/plan/tasks/{tid}")
            if isinstance(pre_doc, dict):
                pre_owns = list(pre_doc.get("owns") or [])
                pre_pruned = [
                    str(p).strip() for p in (pre_doc.get("pruned_owns") or ())
                    if isinstance(p, str) and str(p).strip()
                ]
                pre_reads = [
                    str(p).strip() for p in (pre_doc.get("reads") or ())
                    if isinstance(p, str) and str(p).strip()
                ]
                pre_auto = [
                    str(p).strip() for p in (pre_doc.get("auto_widened_owns") or ())
                    if isinstance(p, str) and str(p).strip()
                ]
            pre_remaining = _widen_slots_left(pre_auto, wt_path)
            pre_needed, refused = _filter_auto_widen_candidates(
                cand_list,
                wt_path,
                pre_owns,
                max_paths=pre_remaining,
                max_lines=AUTO_WIDEN_MAX_LINES,
                has_diagnosis=False,
                pruned_owns=pre_pruned,
                reads=pre_reads,
                name_owned=name_owned,
                out_reasons=refused_reasons,
            )
            if not pre_needed:
                if out_refused is not None and refused:
                    out_refused.extend(p for p in refused if p not in out_refused)
                if out_reasons is not None and refused_reasons:
                    for p, r in refused_reasons.items():
                        out_reasons.setdefault(p, r)
                if refused:
                    self.store.log(
                        "lease",
                        f"{tid}: automatic widening refused {_format_widen_refusals(refused, refused_reasons)} without diagnosis",
                        task=tid,
                    )
                return [], []

        lease_turn = getattr(self, "_lease_turn", None)
        with (lease_turn() if callable(lease_turn) else contextlib.nullcontext()):
            monitor = getattr(self, "_peer_monitor", None)
            peer_leases = monitor.snapshot(force=True).active_leases if monitor is not None else ()
            lock = getattr(self, "_lock", None)
            with lock if lock is not None else contextlib.nullcontext():
                task_doc = self.store.read(f"/plan/tasks/{tid}")
                current_owns = list((task_doc or {}).get("owns") or []) if isinstance(task_doc, dict) else list(self.store.read(f"/plan/tasks/{tid}/owns") or [])
                pruned_owns = [
                    str(p).strip() for p in ((task_doc or {}).get("pruned_owns") or ())
                    if isinstance(p, str) and str(p).strip()
                ] if isinstance(task_doc, dict) else []
                pruned_set = _normalize_pruned_set(pruned_owns)
                reads_list = [
                    str(p).strip() for p in ((task_doc or {}).get("reads") or ())
                    if isinstance(p, str) and str(p).strip()
                ] if isinstance(task_doc, dict) else []
                auto_widened_prior: list[str] = []
                if enforce_agent_cap:
                    auto_widened_prior = [
                        str(p).strip() for p in ((task_doc or {}).get("auto_widened_owns") or ())
                        if isinstance(p, str) and str(p).strip()
                    ] if isinstance(task_doc, dict) else []
                    if (
                        current_owns != pre_owns
                        or pruned_owns != pre_pruned
                        or reads_list != pre_reads
                        or auto_widened_prior != pre_auto
                    ):
                        remaining = _widen_slots_left(auto_widened_prior, wt_path)
                        extra_reasons: dict[str, str] = {}
                        needed, extra_refused = _filter_auto_widen_candidates(
                            pre_needed,
                            wt_path,
                            current_owns,
                            max_paths=remaining,
                            max_lines=AUTO_WIDEN_MAX_LINES,
                            has_diagnosis=False,
                            pruned_owns=pruned_owns,
                            reads=reads_list,
                            name_owned=name_owned,
                            out_reasons=extra_reasons,
                        )
                        refused = list(dict.fromkeys([*refused, *extra_refused]))
                        for p, r in extra_reasons.items():
                            refused_reasons.setdefault(p, r)
                    else:
                        needed = list(pre_needed)
                    if out_refused is not None and refused:
                        out_refused.extend(p for p in refused if p not in out_refused)
                    if out_reasons is not None and refused_reasons:
                        for p, r in refused_reasons.items():
                            out_reasons.setdefault(p, r)
                    if refused:
                        self.store.log(
                            "lease",
                            f"{tid}: automatic widening refused {_format_widen_refusals(refused, refused_reasons)} without diagnosis",
                            task=tid,
                        )
                else:
                    needed = []
                    reads_refused: list[str] = []
                    for raw in cand_list:
                        try:
                            norm = tracking_mod.normalize_path(raw)
                        except Exception:
                            continue
                        if _is_protected_infra_path(norm):
                            continue
                        if reads_list and _candidate_hits_reads(norm, current_owns, reads_list):
                            if norm not in reads_refused:
                                reads_refused.append(norm)
                            continue
                        if norm in current_owns if name_owned else wt.path_owned(norm, current_owns):
                            continue
                        if norm not in needed:
                            needed.append(norm)
                    if reads_refused:
                        if out_refused is not None:
                            out_refused.extend(p for p in reads_refused if p not in out_refused)
                        if out_reasons is not None:
                            for p in reads_refused:
                                out_reasons.setdefault(p, "declared in reads")
                        self.store.log(
                            "lease",
                            f"{tid}: widening refused read-only path(s) {', '.join(reads_refused[:6])} (declared in reads)",
                            task=tid,
                        )
                if not needed:
                    return [], []
                additive = self._additive_paths()
                live_leases = [
                    row for row in self.tracking.fleet()["leases"]
                    if row.get("released_at") is None and row.get("task_id") != tid
                ]
                free_paths: list[str] = []
                conflicts: list[tuple[str, str]] = []
                for path in needed:
                    holder: str | None = None
                    for lease in live_leases:
                        if any(tracking_mod.paths_conflict(path, held, additive) for held in (lease.get("owns") or [])):
                            holder = str(lease["task_id"])
                            break
                    if holder is not None:
                        conflicts.append((path, holder))
                    else:
                        free_paths.append(path)
                if peer_leases:
                    still_free: list[str] = []
                    for path in free_paths:
                        peer_hit = peer_coordination.find_peer_lease_conflict([path], peer_leases, additive=additive)
                        if peer_hit is not None:
                            conflicts.append((path, f"{peer_hit[0].run_name}:{peer_hit[0].task_id}"))
                        else:
                            still_free.append(path)
                    free_paths = still_free
                widened: list[str] = []
                if free_paths:
                    combined = tracking_mod.normalize_owns([*current_owns, *free_paths])
                    try:
                        if self.tracking.get_task(tid) is not None:
                            combined = self.tracking.widen_lease(tid, combined, additive=additive)["owns"]
                    except tracking_mod.LeaseError:
                        refreshed = [
                            row for row in self.tracking.fleet()["leases"]
                            if row.get("released_at") is None and row.get("task_id") != tid
                        ]
                        for path in free_paths:
                            for lease in refreshed:
                                if any(tracking_mod.paths_conflict(path, held, additive) for held in (lease.get("owns") or [])):
                                    conflicts.append((path, str(lease["task_id"])))
                                    break
                    else:
                        widened = list(free_paths)
                        if task_doc is not None:
                            ch = Changes().set("plan", "tasks", tid, "owns", combined)
                            if pruned_owns:
                                combined_set = set(combined)
                                remaining_pruned = [
                                    p for p in pruned_owns
                                    if p not in combined_set and not wt._path_declared(p, combined)
                                ]
                                if remaining_pruned != pruned_owns:
                                    ch.set("plan", "tasks", tid, "pruned_owns", remaining_pruned)
                            if enforce_agent_cap:
                                fresh_auto = [
                                    p for p in widened
                                    if not wt.path_owned(p, current_owns) and p not in pruned_set
                                ]
                                if fresh_auto:
                                    merged_auto = list(dict.fromkeys([*auto_widened_prior, *fresh_auto]))
                                    if merged_auto != auto_widened_prior:
                                        ch.set("plan", "tasks", tid, "auto_widened_owns", merged_auto)
                            self.store.commit("task.override", ch, {"task": tid})
                        self.store.log("lease", f"{tid}: auto-widened owns with {', '.join(widened)}", task=tid)
                return widened, conflicts

    def _note_host_touched(self, tid: str, paths: Iterable[str]) -> None:
        """Record paths changed by host autofix, formatting, or pin refresh so prune keeps them."""
        touched = self.__dict__.setdefault("_host_touched_paths", {})
        bucket = touched.setdefault(tid, set())
        for raw in paths:
            if isinstance(raw, str) and raw.strip():
                bucket.add(wt._strip_dot_slash(raw.strip().replace("\\", "/")).rstrip("/"))

    @staticmethod
    def _diff_touched_paths(worktree: Path, base_ref: str) -> set[str] | None:
        """Return every path with a non-unmodified status in `base_ref...HEAD`, or None on git error."""
        try:
            raw = wt.git(
                worktree,
                "-c", "core.quotepath=false",
                "diff", "--no-renames", "--name-status", "-z",
                f"{base_ref}...HEAD",
                check=True,
            )
        except (wt.GitError, OSError):
            return None
        touched: set[str] = set()
        tokens = raw.split("\0")
        i = 0
        while i < len(tokens):
            status = tokens[i]
            if not status:
                i += 1
                continue
            code = status[0]
            if code in ("R", "C"):
                if i + 2 < len(tokens):
                    if tokens[i + 1]:
                        touched.add(wt._strip_dot_slash(tokens[i + 1]))
                    if tokens[i + 2]:
                        touched.add(wt._strip_dot_slash(tokens[i + 2]))
                i += 3
            else:
                if i + 1 < len(tokens) and tokens[i + 1]:
                    touched.add(wt._strip_dot_slash(tokens[i + 1]))
                i += 2
        return touched

    @staticmethod
    def _git_ignored_paths(worktree: Path, paths: list[str]) -> set[str] | None:
        """Return the subset of `paths` matched by gitignore rules, or None on git error."""
        if not paths:
            return set()
        wt_root = Path(worktree).resolve()
        args = ("-C", str(wt_root), "-c", "core.quotepath=false", "check-ignore", "--no-index", "--", *paths)
        pinned = wt.task_git(wt_root)
        try:
            if pinned is not None:
                proc = wt.trusted_git(*pinned, wt_root, *args, check=False, result=True)
            else:
                proc = wt._run_git(["git", *wt.IDENTITY, *wt.HOST_CONFIG, *args], wt.task_env(wt_root))
        except (wt.GitError, OSError):
            return None
        if proc.returncode == 1:
            return set()
        if proc.returncode != 0:
            return None
        return {wt._strip_dot_slash(line.strip()) for line in proc.stdout.splitlines() if line.strip()}

    def _prune_unedited_owns(self, tid: str, worktree: Path, level: str | None = None) -> list[str]:
        """Drop plain untouched file owns after implement commits a clean HEAD, recording them on `pruned_owns`.

        A path leaves the claim only when HEAD is clean and the own is a plain file path that no
        changed file matches and no kept own covers. Keeps directory owns, glob owns, host pin
        paths, additive paths, companion files, created/modified/deleted/renamed paths
        (`--no-renames --name-status`), host-changed paths, and `.out`/gitignored outputs. Re-reads
        live `owns` once under `_lock`, drops only checked unedited paths, and commits the `owns`
        list returned by `shrink_lease` so `store` and `fleet.db` agree at every step. When HEAD
        is dirty, a merge is in progress, or the diff or ignore status fails, prunes nothing.
        Returns the sorted list of pruned paths.
        """
        if tid == "bootstrap" or not (Path(worktree) / ".git").exists():
            return []
        if wt.merge_in_progress(worktree):
            return []
        task_doc = self.store.read(f"/plan/tasks/{tid}")
        if not isinstance(task_doc, dict):
            return []
        raw_owns = [str(p).strip() for p in (task_doc.get("owns") or ()) if isinstance(p, str) and str(p).strip()]
        if len(raw_owns) <= 1 or raw_owns == ["*"]:
            return []
        sync_base = getattr(self, "_sync_base_branch", None)
        base_branch = sync_base(level) if callable(sync_base) else getattr(self, "base_branch", "")
        base_candidates: list[str] = []
        if base_branch:
            base_candidates.extend([f"origin/{base_branch}", str(base_branch)])
        tracking = getattr(self, "tracking", None)
        tracked_task = tracking.get_task(tid) if tracking is not None else None
        if isinstance(tracked_task, dict) and tracked_task.get("base_commit"):
            base_candidates.append(str(tracked_task["base_commit"]))
        base_ref = next((ref for ref in base_candidates if wt.head(worktree, ref)), None)
        if not base_ref:
            return []
        diff_touched = self._diff_touched_paths(worktree, base_ref)
        if diff_touched is None:
            return []
        try:
            dirty = wt.dirty_paths(worktree)
        except (wt.GitError, OSError):
            return []
        if dirty:
            return []
        host_map = getattr(self, "_host_touched_paths", None)
        host_touched = set(host_map.get(tid, ())) if isinstance(host_map, dict) else set()
        touched = set(diff_touched) | host_touched
        if not touched:
            return []
        add_fn = getattr(self, "_additive_paths", None)
        additive = tuple(add_fn()) if callable(add_fn) else ()
        wt_root = Path(worktree).resolve()

        kept_indices: set[int] = set()
        cleaned_owns: list[str] = []
        for idx, own in enumerate(raw_owns):
            clean = wt._strip_dot_slash(own.replace("\\", "/")).rstrip("/")
            cleaned_owns.append(clean)
            target = wt_root / clean if clean else wt_root
            is_dir_own = (
                own.endswith("/")
                or target.is_dir()
                or (not target.is_file() and not target.is_symlink() and "." not in Path(clean).name)
            )
            is_glob_own = any(ch in own for ch in "*?[{}")
            is_out_path = ".out" in Path(clean).parts
            is_host_pin = clean in HOST_REFRESHED_PIN_PATHS
            is_additive = tracking_mod.is_additive_path(clean, additive)
            is_touched = (
                any(wt.path_owned(ch, [own]) for ch in touched)
                or wt._companion_owned(clean, touched)
            )
            if is_dir_own or is_glob_own or is_out_path or is_host_pin or is_additive or is_touched:
                kept_indices.add(idx)

        remaining_pairs = [(idx, cleaned_owns[idx]) for idx in range(len(raw_owns)) if idx not in kept_indices]
        if remaining_pairs:
            ignored = self._git_ignored_paths(wt_root, [c for _i, c in remaining_pairs if c])
            if ignored is None:
                return []
            for idx, clean in remaining_pairs:
                if clean in ignored:
                    kept_indices.add(idx)

        changed_keep = True
        while changed_keep:
            changed_keep = False
            kept_raw_now = [raw_owns[i] for i in kept_indices if raw_owns[i]]
            for idx, clean in enumerate(cleaned_owns):
                if idx not in kept_indices and clean and wt.path_owned(clean, kept_raw_now):
                    kept_indices.add(idx)
                    changed_keep = True

        checked_droppable = {
            cleaned_owns[i] for i in range(len(raw_owns))
            if i not in kept_indices and cleaned_owns[i]
        }
        if not checked_droppable:
            return []
        lock = getattr(self, "_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            live_doc = self.store.read(f"/plan/tasks/{tid}")
            if not isinstance(live_doc, dict):
                return []
            live_owns = [
                str(p).strip() for p in (live_doc.get("owns") or ())
                if isinstance(p, str) and str(p).strip()
            ]
            if len(live_owns) <= 1 or live_owns == ["*"]:
                return []
            cleaned_live = [wt._strip_dot_slash(own.replace("\\", "/")).rstrip("/") for own in live_owns]
            live_kept_indices = {
                idx for idx, clean in enumerate(cleaned_live)
                if clean not in checked_droppable
            }
            changed_live = True
            while changed_live:
                changed_live = False
                live_kept_raw = [live_owns[i] for i in live_kept_indices if live_owns[i]]
                for idx, clean in enumerate(cleaned_live):
                    if idx not in live_kept_indices and clean and wt.path_owned(clean, live_kept_raw):
                        live_kept_indices.add(idx)
                        changed_live = True
            kept_raw = [live_owns[i] for i in range(len(live_owns)) if i in live_kept_indices]
            dropped_raw = [live_owns[i] for i in range(len(live_owns)) if i not in live_kept_indices]
            if not kept_raw or not dropped_raw:
                return []
            try:
                kept = tracking_mod.normalize_owns(kept_raw)
            except tracking_mod.InvalidInput:
                return []
            dropped = sorted({
                tracking_mod.normalize_path(p) if p != "*" else p
                for p in dropped_raw
            })
            if tracking is not None and tracking.get_task(tid) is not None:
                try:
                    shrunk = tracking.shrink_lease(tid, drop_owns=dropped)
                except (tracking_mod.LeaseError, tracking_mod.InvalidInput) as exc:
                    self.store.log("lease", f"{tid}: post-implement lease shrink skipped: {exc}", task=tid)
                    return []
                if isinstance(shrunk, dict) and isinstance(shrunk.get("owns"), list):
                    kept = list(shrunk["owns"])
                    if isinstance(shrunk.get("pruned"), list):
                        dropped = sorted(shrunk["pruned"])
                    if not dropped and set(kept) == set(live_owns):
                        return []
            prior_pruned = [
                str(p).strip() for p in (live_doc.get("pruned_owns") or ())
                if isinstance(p, str) and str(p).strip()
            ]
            merged_pruned = [p for p in sorted(set(prior_pruned) | set(dropped)) if p not in set(kept)]
            self.store.commit(
                "task.override",
                Changes()
                .set("plan", "tasks", tid, "owns", kept)
                .set("plan", "tasks", tid, "pruned_owns", merged_pruned),
                {"task": tid, "pruned_owns": dropped},
            )
            if dropped:
                self.store.log(
                    "lease",
                    f"{tid}: pruned {len(dropped)} unedited own(s) after implement: {', '.join(dropped[:8])}",
                    task=tid,
                )
        wake = getattr(self, "wake", None)
        if callable(wake):
            wake()
        return dropped

    def _holders_of(self, tid: str, paths: Iterable[str]) -> dict[str, str]:
        """Each of `paths` that another task holds now, here or in a peer run, with that task."""
        additive = self._additive_paths()
        rows = [(str(row["task_id"]), row.get("owns") or []) for row in self.tracking.fleet()["leases"]
                if row.get("released_at") is None and row.get("task_id") != tid]
        rows += [(f"{peer.run_name}:{peer.task_id}", peer.owns)
                 for peer in self._peer_monitor.snapshot(force=True).active_leases]
        return {path: name for path in paths for name, owns in reversed(rows)
                if any(tracking_mod.paths_conflict(path, own, additive) for own in owns)}

    def _wait_for_sibling_leases(self, tid: str, conflicts: list[tuple[str, str]]) -> bool:
        try:
            return self._sleep_until_leases_free(tid, conflicts)
        finally:
            with self._lock:
                self._lease_waits.pop(tid, None)
            self._note_lease_wait(tid, {})

    def _note_lease_wait(self, tid: str, holders: dict[str, str]) -> None:
        """Show in the record which file a live thread waits for, and which task holds it. Only a change is written."""
        with self._lock:
            task = self.store.read(f"/plan/tasks/{tid}")
            if task is not None and (task.get("lease_wait") or {}) != holders:
                self.store.commit("task.status", Changes().set("plan", "tasks", tid, "lease_wait", holders or None),
                                  {"task": tid})

    def _sleep_until_leases_free(self, tid: str, conflicts: list[tuple[str, str]]) -> bool:
        """Sleep until sibling task leases holding `conflicts` release, then widen `tid`'s lease."""
        for path, other_tid in conflicts:
            self.store.log("lease", f"waiting on sibling lease from {other_tid} for {path}", task=tid)
        wanted_paths = [path for path, _other in conflicts]
        self._drop_turn(tid)                    # the holder of the file can wait for this turn
        released = False
        while not self._stopping:
            if self._halted(tid) or self._parks_in_wait(tid):
                return False
            live_leases = [
                row for row in self.tracking.fleet()["leases"]
                if row.get("released_at") is None and row.get("task_id") != tid
            ]
            additive = self._additive_paths()
            holders = {path: str(lease["task_id"]) for path in wanted_paths for lease in live_leases
                       if any(tracking_mod.paths_conflict(path, held, additive) for held in (lease.get("owns") or []))}
            if self._end_lease_loop(tid, holders):
                continue
            peer_leases = self._peer_monitor.snapshot(force=True).active_leases
            still_held = dict(holders)
            for path in wanted_paths:
                hit = None if path in holders else peer_coordination.find_peer_lease_conflict(
                    [path], peer_leases, additive=additive)
                if hit is not None:
                    still_held[path] = f"{hit[0].run_name}:{hit[0].task_id}"
            if not still_held:
                _widened, remaining = self._widen_unleased_or_collect_conflicts(tid, wanted_paths)
                if not remaining:
                    return True
                for path, other_tid in remaining:
                    self.store.log("lease", f"waiting on sibling lease from {other_tid} for {path}", task=tid)
                wanted_paths = [path for path, _other in remaining]
                still_held = dict(remaining)
            self._note_lease_wait(tid, still_held)
            if not released:
                # The wait can take hours, and no session of `tid` runs in it. The next stage starts the
                # services again (2026-12-25: L02-FX5 held four services and 2.75 CPUs for an idle wait).
                released = True
                self._release_services_for_wait(tid)
            self.store.wait(self.store.seq, self.sibling_lease_poll_interval)
        return False

    def _release_services_for_wait(self, tid: str) -> None:
        try:
            stopped = self.services.end_task(tid)
        except Exception as error:
            self.store.log("services", f"{tid}: service stop before a lease wait failed: {error}", task=tid)
            return
        if stopped:
            self.store.log("services", f"{tid}: services down for the lease wait: {', '.join(stopped)}", task=tid)

    def _host_commit_paths(
        self,
        worktree: Path,
        pinned: tuple | None,
        paths: list[str],
        message: str,
    ) -> str | None:
        """Stage and commit ONLY `paths` on the host with `--no-verify`. Returns new HEAD or None."""
        if paths and (owed := wt.not_to_commit(worktree)):          # a refused file leaves the list of the caller
            found = {*wt.dirty_paths(worktree)} & {*wt.git(worktree, "ls-files", "-c", "-o", "-z", "--", *paths).split("\0")}
            if refused := ", ".join(sorted(found & {*owed})):
                self.store.log("git", f"{Path(worktree).name}: no commit of {refused}: the revert waits", task=Path(worktree).name)
            paths[:] = sorted(found - {*owed})
            paths = [f":(literal){p}" for p in paths]
        if not paths:
            return None
        wt_root = Path(worktree).resolve()
        if pinned is not None:
            add_proc = wt.trusted_git(*pinned, wt_root, "add", "--", *paths, check=False, result=True)
            if add_proc.returncode != 0:
                return None
            commit_proc = wt.trusted_git(
                *pinned, wt_root, "commit", "--no-verify", "--only", "-m", message, "--", *paths,
                check=False, result=True,
            )
            if commit_proc.returncode != 0:
                return None
        else:
            add_proc = subprocess.run(
                ["git", *wt.IDENTITY, *wt.HOST_CONFIG, "-C", str(wt_root), "add", "--", *paths],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, env=wt.task_env(wt_root),
            )
            if add_proc.returncode != 0:
                return None
            commit_proc = subprocess.run(
                ["git", *wt.IDENTITY, *wt.HOST_CONFIG, "-c", "commit.gpgSign=false",
                 "-C", str(wt_root), "commit", "--no-verify", "--only", "-m", message, "--", *paths],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, env=wt.task_env(wt_root),
            )
            if commit_proc.returncode != 0:
                return None
        return wt.head(wt_root, "HEAD")

    @staticmethod
    def _revert_uncommitted_paths(worktree: Path, paths: list[str]) -> None:
        """Best-effort revert of newly dirtied tracked/untracked files without touching unrelated edits."""
        wt_root = Path(worktree).resolve()
        try:
            wt.save_work(wt_root, "reverted files")
        except wt.SaveError as error:
            error.paths = list(paths)
            raise
        wt._tell_lost(wt_root, {*paths} - {*wt.git(wt_root, "ls-files", "-z").split("\0")})
        for rel in paths:
            tracked = wt.git(wt_root, "--literal-pathspecs", "ls-files", "--error-unmatch", "--", rel, check=False)
            if tracked:
                wt.git(wt_root, "--literal-pathspecs", "checkout", "--", rel, check=False)
            else:
                target = wt_root / rel
                try:
                    if (target.is_file() or target.is_symlink()) and wt.inside(wt_root, target.parent):
                        target.unlink(missing_ok=True)
                except OSError:
                    pass

    def _owe_revert(self, tid: str, error: wt.SaveError) -> None:
        """Keep the paths of a revert whose save failed. `_finish_reverts` does it before the next stage."""
        if not getattr(error, "paths", None):
            return
        self.store.log("task", f"{tid}: the revert of {', '.join(error.paths)} waits: {error}"[:400], task=tid)
        if (task := self.store.read(f"/plan/tasks/{tid}")) is not None:
            self._task_update(tid, reverts_owed=sorted({*(task.get("reverts_owed") or []), *error.paths}))

    def _finish_reverts(self, tid: str, worktree: Path) -> None:
        """Do what a failed save left open. It raises until a save works, so no session starts before that."""
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        if not (owed := task.get("reverts_owed")) and not task.get("save_faults"):
            return
        wt.save_work(worktree, f"save probe {time.time_ns()}", probe=True)      # new text: git writes the object
        if owed and ("." in owed or not wt.merge_in_progress(worktree) and set(wt.dirty_paths(worktree)) <= set(owed)):
            wt.discard_changes(worktree)        # also what somebody staged
        elif owed:
            wt.git(worktree, "--literal-pathspecs", "reset", "-q", "--", *owed, check=False)
            self._revert_uncommitted_paths(worktree, owed)
        self._task_update(tid, reverts_owed=None, save_faults=None)

    def _widen_host_additive_owns(self, tid: str, paths: list[str]) -> None:
        """Best-effort widen `owns` (and lease) for host-refreshed additive pin/registry paths outside `reads`."""
        if not paths or self.store.read(f"/plan/tasks/{tid}") is None:
            return
        writable_paths, _ro_blocked = _split_task_reads(self.store, tid, paths)
        if not writable_paths:
            return
        cur_owns = list(self.store.read(f"/plan/tasks/{tid}/owns") or [])
        additive = self._additive_paths()
        to_add = [
            p for p in writable_paths
            if not wt.path_owned(p, cur_owns) and (not additive or tracking_mod.is_additive_path(p, additive))
        ]
        if not to_add:
            return
        try:
            if self.tracking.get_task(tid) is not None:
                self._widen_unleased_or_collect_conflicts(tid, to_add)
            else:
                merged = list(dict.fromkeys([*cur_owns, *to_add]))
                self._task_update(tid, owns=merged)
        except Exception:
            pass

    @staticmethod
    def _insert_sorted_tier2_expected_indexes(content: str, missing: list[str]) -> str:
        """Insert `missing` `*.expected-indexes.ts` paths into `ci-tier2-paths` in sorted order."""
        lines = content.splitlines()
        idx_positions = [
            i for i, raw in enumerate(lines)
            if raw.split("#", 1)[0].strip().endswith(".expected-indexes.ts")
        ]
        if idx_positions and (idx_positions[-1] - idx_positions[0] + 1 == len(idx_positions)):
            start, end = idx_positions[0], idx_positions[-1] + 1
            existing_block = [lines[i].strip() for i in range(start, end)]
            merged_block = sorted(dict.fromkeys([*existing_block, *missing]))
            new_lines = [*lines[:start], *merged_block, *lines[end:]]
        elif idx_positions:
            new_lines = list(lines)
            for path in sorted(missing):
                inserted = False
                for i, raw in enumerate(new_lines):
                    val = raw.split("#", 1)[0].strip()
                    if val.endswith(".expected-indexes.ts") and val > path:
                        new_lines.insert(i, path)
                        inserted = True
                        break
                if not inserted:
                    last_idx = max(
                        i for i, raw in enumerate(new_lines)
                        if raw.split("#", 1)[0].strip().endswith(".expected-indexes.ts")
                    )
                    new_lines.insert(last_idx + 1, path)
        else:
            new_lines = list(lines)
            new_lines.extend(sorted(missing))
        return "\n".join(new_lines) + "\n"

    def _sync_ci_tier2_expected_indexes(
        self,
        tid: str,
        worktree: Path,
        pinned: tuple | None,
    ) -> list[str]:
        """Deterministically append missing `*.expected-indexes.ts` entries to `scripts/lib/ci-tier2-paths`."""
        tier2_rel = "scripts/lib/ci-tier2-paths"
        tier2_file = worktree / tier2_rel
        if not tier2_file.is_file() or tier2_file.is_symlink() or not wt.inside(worktree, tier2_file):
            return []
        if _split_task_reads(self.store, tid, [tier2_rel])[1]:
            self.store.log("git", f"{tid}: skipped {tier2_rel} sync (declared in reads)", task=tid)
            return []
        task_doc = self.store.read(f"/plan/tasks/{tid}") or {}
        owns = list(task_doc.get("owns") or [])
        additive = self._additive_paths()
        if not (wt.path_owned(tier2_rel, owns) or tracking_mod.is_additive_path(tier2_rel, additive)):
            return []

        base_candidates: list[str] = []
        base_branch = self._sync_base_branch()
        if base_branch:
            base_candidates.extend([f"origin/{base_branch}", base_branch])
        existing_task = self.tracking.get_task(tid) if hasattr(self, "tracking") and self.tracking is not None else None
        if isinstance(existing_task, dict) and existing_task.get("base_commit"):
            base_candidates.append(str(existing_task["base_commit"]))
        base_ref = next((ref for ref in base_candidates if wt.head(worktree, ref)), None)

        changed_files: list[str] = []
        if base_ref:
            raw = wt.git(worktree, "diff", "--name-only", "--diff-filter=AM", f"{base_ref}...HEAD", check=False)
            changed_files.extend(p.strip() for p in raw.splitlines() if p.strip())
        else:
            raw = wt.git(worktree, "show", "--name-only", "--diff-filter=AM", "--pretty=format:", "HEAD", check=False)
            changed_files.extend(p.strip() for p in raw.splitlines() if p.strip())
        changed_files.extend(wt.dirty_paths(worktree))

        expected_index_files = sorted({
            p.replace("\\", "/").lstrip("./")
            for p in changed_files
            if p.strip().endswith(".expected-indexes.ts") and (worktree / p.strip()).is_file()
        })
        if not expected_index_files:
            return []

        try:
            content = tier2_file.read_text(encoding="utf-8")
        except OSError:
            return []
        existing_exact = {
            raw.split("#", 1)[0].strip().rstrip("/")
            for raw in content.splitlines()
            if raw.split("#", 1)[0].strip()
        }
        missing = [p for p in expected_index_files if p not in existing_exact]
        if not missing:
            return []

        updated = self._insert_sorted_tier2_expected_indexes(content, missing)
        if updated == content:
            return []
        try:
            tier2_file.write_text(updated, encoding="utf-8")
        except OSError:
            return []
        commit_msg = f"chore(jbi): sync scripts/lib/ci-tier2-paths for {', '.join(missing[:3])}"
        new_head = self._host_commit_paths(worktree, pinned, [tier2_rel], commit_msg)
        if not new_head:
            self._revert_uncommitted_paths(worktree, [tier2_rel])
            return []
        if self.store.read(f"/plan/tasks/{tid}") is not None:
            self._task_update(tid, commit=new_head)
        if existing_task is not None:
            self.tracking.record_commit(tid, new_head)
        self._widen_host_additive_owns(tid, [tier2_rel])
        self.store.log(
            "git",
            f"{tid}: deterministically synced {tier2_rel} (+{len(missing)}: {', '.join(missing[:5])})",
            task=tid,
        )
        return [tier2_rel]

    def _refresh_scheduled_sites(self, tid: str, worktree: Path, pinned: tuple | None) -> bool:
        """Correct the line numbers of the timer list after an edit moved the timers. True on a commit.

        Two tests compare the list with the source, so each edit above a timer made them red (2026-12-25:
        four tasks). A new, removed or changed timer needs a ruling, so the host leaves that file alone."""
        census = Path(worktree) / site_census.CENSUS
        if not census.is_file() or not wt.inside(worktree, census):
            return False
        if _split_task_reads(self.store, tid, [site_census.CENSUS])[1]:
            self.store.log(
                "git",
                f"{tid}: skipped scheduled site census refresh ({site_census.CENSUS} is declared in reads)",
                task=tid,
            )
            return False
        base = self._sync_base_branch((self.store.read("/config") or {}).get("rigor"))
        ref = f"origin/{base}" if wt.head(worktree, f"origin/{base}") else base
        base_sha = wt.git(worktree, "merge-base", "HEAD", ref, check=False)
        if not base_sha or wt.merge_in_progress(worktree) or site_census.CENSUS in wt.dirty_paths(worktree):
            return False

        def before(rel: str) -> str:
            return wt.git(worktree, "show", f"{base_sha}:{rel}", check=False)

        old = census.read_text(encoding="utf-8")
        new = site_census.refresh(old, Path(worktree), before)
        if new == old:
            return False
        census.write_text(new, encoding="utf-8")
        head = self._host_commit_paths(worktree, pinned, [site_census.CENSUS],
                                       "chore(jbi): refresh the line numbers of the scheduled site census")
        if not head:
            self._revert_uncommitted_paths(worktree, [site_census.CENSUS])
            return False
        if self.store.read(f"/plan/tasks/{tid}") is not None:
            self._task_update(tid, commit=head)
        if self.tracking.get_task(tid) is not None:
            self.tracking.record_commit(tid, head)
        self._widen_host_additive_owns(tid, [site_census.CENSUS])
        self.store.log("git", f"{tid}: refreshed the line numbers in {site_census.CENSUS}", task=tid)
        return True

    def _tool_log(self, tid: str) -> Callable[[str], None]:
        return lambda line: self.store.log("task", f"{tid}: {line}", task=tid)

    def _maybe_refresh_derived_pins(self, tid: str, worktree: Path, pinned: tuple | None = None) -> list[str]:
        """`_refresh_derived_pins`. A failed save costs no session: the finished stage counts, and the revert waits."""
        done: list[str] = []
        try:
            self._refresh_derived_pins(tid, worktree, pinned, done)
        except wt.SaveError as error:
            self._owe_revert(tid, error)
        return done

    def _refresh_derived_pins(self, tid: str, worktree: Path, pinned: tuple | None, refreshed_paths: list[str]) -> None:
        """Run repo deterministic pin scripts (`scripts/lib/ops/refresh-*-pin.mjs`) and sync `ci-tier2-paths`."""
        wt_root = Path(worktree)
        if not wt_root.is_dir() or not (wt_root / ".git").exists():
            return
        try:
            if self._refresh_scheduled_sites(tid, wt_root, pinned):
                refreshed_paths.append(site_census.CENSUS)
        except (OSError, UnicodeDecodeError, wt.GitError) as error:
            self._owe_revert(tid, error)
            self.store.log("git", f"{tid}: the scheduled site census was not refreshed: {error}"[:400], task=tid)
        ops_dir = wt_root / "scripts" / "lib" / "ops"
        node_bin = shutil.which("node") or "node"
        if ops_dir.is_dir():
            for hook in sorted(ops_dir.glob("refresh-*-pin.mjs")):
                if not hook.is_file() or hook.is_symlink() or not wt.inside(wt_root, hook):
                    continue
                pre_dirty = set(wt.dirty_paths(wt_root))
                try:
                    proc = tool_fence.run([node_bin, str(hook)], wt_root, cwd=wt_root, timeout=30, env=wt._host_env(),
                                          source_root=wt.deps_source_root(self.repo))
                except tool_fence.FenceError as error:
                    self.store.log("git", f"{tid}: {hook.name} did not run: {error}", task=tid)
                    continue
                except (OSError, subprocess.TimeoutExpired):
                    new_dirty = [p for p in wt.dirty_paths(wt_root) if p not in pre_dirty]
                    if new_dirty:
                        self._revert_uncommitted_paths(wt_root, new_dirty)
                    continue
                new_dirty = [p for p in wt.dirty_paths(wt_root) if p not in pre_dirty]
                if proc.returncode != 0:
                    if new_dirty:
                        self._revert_uncommitted_paths(wt_root, new_dirty)
                    continue
                script_changed = [
                    p for p in new_dirty
                    if not _is_protected_infra_path(p)
                    and not p.endswith(".tsbuildinfo")
                    and p != ".yarn/install-state.gz"
                    and not p.endswith("/.yarn/install-state.gz")
                ]
                script_changed, ro_blocked = _split_task_reads(self.store, tid, script_changed)
                if ro_blocked:
                    self._revert_uncommitted_paths(wt_root, ro_blocked)
                    self.store.log(
                        "git",
                        f"{tid}: reverted derived pin refresh on read-only path(s) {', '.join(ro_blocked)}",
                        task=tid,
                    )
                if not script_changed:
                    continue
                syntax_bad = [p for p in script_changed
                              if not wt.inside(wt_root, wt_root / p) or guards.check_syntax(wt_root / p) is not None]
                if syntax_bad:
                    self._revert_uncommitted_paths(wt_root, script_changed)
                    continue
                commit_msg = f"chore(jbi): refresh derived pin via {hook.name} ({', '.join(script_changed[:3])})"
                new_head = self._host_commit_paths(wt_root, pinned, script_changed, commit_msg)
                if not new_head:
                    self._revert_uncommitted_paths(wt_root, script_changed)
                    continue
                if self.store.read(f"/plan/tasks/{tid}") is not None:
                    self._task_update(tid, commit=new_head)
                if hasattr(self, "tracking") and self.tracking is not None and self.tracking.get_task(tid) is not None:
                    self.tracking.record_commit(tid, new_head)
                self._widen_host_additive_owns(tid, script_changed)
                refreshed_paths.extend(script_changed)
                self.store.log(
                    "git",
                    f"{tid}: deterministically refreshed derived pin via {hook.name} ({', '.join(script_changed)})",
                    task=tid,
                )

        try:
            tier2_synced = self._sync_ci_tier2_expected_indexes(tid, wt_root, pinned)
            refreshed_paths.extend(tier2_synced)
        except Exception as error:
            self._owe_revert(tid, error)

    def _post_sync_refresh(
        self,
        tid: str,
        worktree: Path,
        pinned: tuple | None,
        head_before: str | None,
    ) -> str | None:
        """Refresh derived pins, rebuild changed workspace library `dist/` dirs, and purge tsbuildinfo after sync."""
        self._maybe_refresh_derived_pins(tid, worktree, pinned)
        head_after = wt.head(worktree, "HEAD")
        source_root = wt.deps_source_root(self.repo)
        rebuilt: list[str] = []
        if head_before and head_after and head_before != head_after:
            rebuilt = wt.rebuild_changed_workspace_dists(
                worktree,
                head_before,
                head_after,
                source_root=source_root,
                log=self._tool_log(tid),
            )
            if rebuilt:
                self.store.log(
                    "git",
                    f"{tid}: deterministically rebuilt changed workspace dist(s) after sync: {', '.join(rebuilt)}",
                    task=tid,
                )
        extra_rebuilt = wt.refresh_linked_workspace_dists(worktree, source_root=source_root, log=self._tool_log(tid))
        if extra_rebuilt:
            self.store.log(
                "git",
                f"{tid}: refreshed linked workspace dist(s): {', '.join(extra_rebuilt)}",
                task=tid,
            )
        wt.purge_tsbuildinfo(worktree)
        return wt.head(worktree, "HEAD")

    def _run_conflict_resolver_subagent(
        self,
        tid: str,
        worktree: Path,
        conflict_files: Iterable[str],
        base_ref: str,
        reason: str,
        *,
        detail: str = "",
    ) -> tuple[bool, list[str]]:
        """Autonomously resolve git merge conflicts or shared-registry OUT_OF_SCOPE gaps on a frontier model.

        Widens `owns` and the task lease via `tracking.widen_lease` (waiting cleanly if a
        sibling holds a live lease), runs a focused `agy/gemini-4-neon-high` (fallback
        `agy/claude-opus-5-5-high`, never Gemini Carbon) turn, verifies zero conflict markers
        and the task acceptance command, and finalizes the host merge commit. Bounded to
        `rigor.CONFLICT_RESOLVER_MAX_ATTEMPTS` (2) attempts per base SHA.
        """
        head_before = wt.head(worktree, "HEAD")
        base_sha = wt.head(worktree, base_ref) or head_before or str(base_ref)
        attempts_cache = getattr(self, "_conflict_resolver_attempts", None)
        if attempts_cache is None:
            attempts_cache = {}
            self._conflict_resolver_attempts = attempts_cache
        task_doc = self.store.read(f"/plan/tasks/{tid}") or {}
        stored_map = dict(task_doc.get("conflict_resolver_attempts") or {})
        used = max(
            int(stored_map.get(base_sha, 0) or 0),
            int(attempts_cache.get((tid, base_sha), 0) or 0),
        )
        max_runs = int(getattr(rigor, "CONFLICT_RESOLVER_MAX_ATTEMPTS", 2))
        if used >= max_runs:
            wt.abort_merge(worktree)
            msg = (
                f"conflict resolver attempt limit ({used}/{max_runs}) reached "
                f"for {base_ref} ({base_sha[:10]})"
            )
            self.store.log("git", f"{tid}: {msg}", task=tid)
            return False, [msg]
        prev_used = used
        used += 1
        attempts_cache[(tid, base_sha)] = used
        stored_map[base_sha] = used
        if self.store.read(f"/plan/tasks/{tid}") is not None:
            self._task_update(tid, conflict_resolver_attempts=stored_map)

        norm_files: list[str] = []
        for raw in conflict_files:
            try:
                norm = tracking_mod.normalize_path(raw)
            except Exception:
                wt.abort_merge(worktree)
                return False, [f"conflict resolver refused invalid path: {raw}"]
            if _is_protected_infra_path(norm):
                wt.abort_merge(worktree)
                return False, [f"conflict resolver refused protected infrastructure path: {norm}"]
            if norm not in norm_files:
                norm_files.append(norm)
        if not norm_files:
            wt.abort_merge(worktree)
            return False, [f"conflict resolver received no resolvable files ({reason})"]
        _writable_norm, ro_norm = _split_task_reads(self.store, tid, norm_files)
        if ro_norm:
            wt.abort_merge(worktree)
            return False, [f"conflict resolver refused read-only path (declared in reads): {', '.join(ro_norm)}"]

        _widened, sibling_conflicts = self._widen_unleased_or_collect_conflicts(tid, norm_files)
        if sibling_conflicts:
            wt.abort_merge(worktree)
            self.store.log(
                "lease",
                f"{tid}: conflict resolver waiting on sibling lease ({', '.join(f'{p}:{h}' for p, h in sibling_conflicts)})",
                task=tid,
            )
            if not self._wait_for_sibling_leases(tid, sibling_conflicts):
                wait_text = ", ".join(f"{p} ({other})" for p, other in sibling_conflicts)
                return False, [f"waiting on sibling lease before conflict resolution: {wait_text}"]

        is_merge_conflict = str(reason or "").strip().lower().startswith(("merge", "git_merge", "sync"))
        pinned = wt.task_git(worktree)

        if is_merge_conflict:
            if not wt.merge_in_progress(worktree):
                clean, materialized = wt.start_merge_no_commit(worktree, base_ref)
                if clean:
                    if wt.merge_in_progress(worktree):
                        wt.finalize_merge_commit(
                            worktree,
                            f"chore(jbi): sync {base_ref} ({base_sha[:10]})",
                        )
                        new_head = self._post_sync_refresh(tid, worktree, pinned, head_before)
                        if new_head:
                            if self.store.read(f"/plan/tasks/{tid}") is not None:
                                self._task_update(tid, commit=new_head)
                            if self.tracking.get_task(tid) is not None:
                                self.tracking.record_commit(tid, new_head)
                    return True, []
                if not materialized:
                    wt.abort_merge(worktree)
                    return False, [f"{base_ref} merge failed without conflicted files"]
                extra_norm: list[str] = []
                for p in materialized:
                    try:
                        norm = tracking_mod.normalize_path(p)
                    except Exception:
                        wt.abort_merge(worktree)
                        return False, [f"conflict resolver refused invalid path: {p}"]
                    if _is_protected_infra_path(norm):
                        wt.abort_merge(worktree)
                        return False, [f"conflict resolver refused protected infrastructure path: {norm}"]
                    if norm not in norm_files:
                        norm_files.append(norm)
                        extra_norm.append(norm)
                if extra_norm:
                    _writable_extra, ro_extra = _split_task_reads(self.store, tid, extra_norm)
                    if ro_extra:
                        wt.abort_merge(worktree)
                        return False, [f"conflict resolver refused read-only path (declared in reads): {', '.join(ro_extra)}"]
                    _w2, sib2 = self._widen_unleased_or_collect_conflicts(tid, extra_norm)
                    if sib2:
                        wt.abort_merge(worktree)
                        if not self._wait_for_sibling_leases(tid, sib2):
                            wait_text = ", ".join(f"{p} ({other})" for p, other in sib2)
                            return False, [f"waiting on sibling lease before conflict resolution: {wait_text}"]
                        clean2, _mat2 = wt.start_merge_no_commit(worktree, base_ref)
                        if clean2 and wt.merge_in_progress(worktree):
                            wt.finalize_merge_commit(
                                worktree,
                                f"chore(jbi): sync {base_ref} ({base_sha[:10]})",
                            )
                            new_head = self._post_sync_refresh(tid, worktree, pinned, head_before)
                            if new_head:
                                if self.store.read(f"/plan/tasks/{tid}") is not None:
                                    self._task_update(tid, commit=new_head)
                                if self.tracking.get_task(tid) is not None:
                                    self.tracking.record_commit(tid, new_head)
                            return True, []

            # Before invoking the frontier LLM, try deterministic additive and derived-pin merge.
            additive = tracking_mod.load_union_paths(self.repo)
            if (additive or any(p in wt.DERIVED_PIN_KEYS for p in norm_files)) and wt.merge_in_progress(worktree):
                auto_resolved, remaining_files = wt.resolve_additive_conflicts(worktree, norm_files, additive)
                if auto_resolved:
                    self.store.log(
                        "git",
                        f"{tid}: deterministically resolved {len(auto_resolved)} additive conflict file(s): "
                        f"{', '.join(auto_resolved[:5])}",
                        task=tid,
                    )
                if auto_resolved and not remaining_files:
                    try:
                        wt.finalize_merge_commit(
                            worktree,
                            f"chore(jbi): auto-merge additive conflicts with {base_ref} ({base_sha[:10]})",
                            paths=auto_resolved,
                        )
                    except wt.GitError as error:
                        wt.abort_merge(worktree)
                        return False, [f"additive merge commit finalization failed: {error}"]
                    attempts_cache[(tid, base_sha)] = prev_used
                    stored_map[base_sha] = prev_used
                    if self.store.read(f"/plan/tasks/{tid}") is not None:
                        self._task_update(tid, conflict_resolver_attempts=stored_map)
                    new_head = self._post_sync_refresh(tid, worktree, pinned, head_before)
                    if new_head:
                        if self.store.read(f"/plan/tasks/{tid}") is not None:
                            self._task_update(tid, commit=new_head)
                        if self.tracking.get_task(tid) is not None:
                            self.tracking.record_commit(tid, new_head)
                    self.store.log(
                        "git",
                        f"{tid}: finalized additive merge of {base_ref} ({base_sha[:10]}) on host with 0 LLM tokens",
                        task=tid,
                    )
                    return True, []
                if auto_resolved and remaining_files:
                    norm_files = remaining_files

            taken_back = wt.restore_interrupted_merge(worktree)
            if taken_back:
                self.store.log("git", f"{tid}: {len(taken_back)} file(s) restored from the interrupted merge", task=tid)
            self._end_task_services(tid)
            resolver_findings = [
                f"CONFLICT RESOLVER ({reason}, attempt {used}/{max_runs}): host started "
                f"`git merge --no-commit --no-ff {base_ref}` ({base_sha[:10]}) with conflict markers "
                f"materialized in: {', '.join(norm_files)}.",
                "You have full write ownership of every conflicted file listed above.",
                "Open each conflicted file, resolve every <<<<<<< / ======= / >>>>>>> conflict block "
                "preserving both branches' intent, and leave ZERO conflict markers.",
                "Do NOT run git fetch, git merge, git rebase, or git commit; the host finalizes the merge commit.",
                "Update paired store/census/registry pins if needed and verify the task acceptance command passes.",
            ]
            if detail:
                resolver_findings.extend(_summarize_findings(detail, max_lines=30))
        else:
            resolver_findings = [
                f"SCOPE-GAP RESOLVER ({reason}, attempt {used}/{max_runs}): dynamically widened write "
                f"ownership and lease to include shared registry/privacy/snapshot files: {', '.join(norm_files)}.",
                "Complete the paired update cleanly across these files and the task's owned files, "
                "and verify the task acceptance command passes.",
            ]
            if detail:
                resolver_findings.extend(_summarize_findings(detail, max_lines=40))

        frontier_choice = self._resolver_choice()
        resolver_model = f"{frontier_choice.provider}/{frontier_choice.model}" if frontier_choice else "the implement cascade"
        fresh_task = dict(self.store.read(f"/plan/tasks/{tid}") or task_doc or {"id": tid})
        fresh_task.setdefault("id", tid)
        if is_merge_conflict:
            fresh_task["method_review"] = None      # it resolves one merge; the review is about the method of the task
        fresh_task["owns"] = list(self.store.read(f"/plan/tasks/{tid}/owns") or fresh_task.get("owns") or norm_files)
        resolver_stage = rigor.Stage(
            "implement",
            "implement",
            "Conflict resolver" if is_merge_conflict else "Scope-gap resolver",
        )
        self.store.log(
            "git" if is_merge_conflict else "lease",
            f"{tid}: launching autonomous {reason} resolver on {resolver_model} "
            f"({used}/{max_runs}) for {', '.join(norm_files[:5])}",
            task=tid,
        )
        self._leave_queue(tid)
        if is_merge_conflict:
            # The merge brought new package sources. The agent runs type checks before the merge commit, so
            # build them now. A package with a conflict cannot build yet.
            packages = set(wt.WORKSPACE_LIB_PACKAGES) - {f.split("/", 1)[0] for f in norm_files}
            built = wt.refresh_linked_workspace_dists(
                worktree, source_root=wt.deps_source_root(self.repo), only_packages=packages,
                log=self._tool_log(tid))
            if built:
                self.store.log("git", f"{tid}: rebuilt for the resolver: {', '.join(built)}", task=tid)
        if is_merge_conflict and self.store.read(f"/plan/tasks/{tid}") is not None:
            self._task_update(tid, receipt=None)        # the report of an earlier stage says nothing about this merge
        if self.store.read(f"/plan/tasks/{tid}") is not None:
            self._task_update(tid, conflict_resolver_open={"base": base_sha, "used_before": prev_used})
        ok, turn_detail, model_used = self._agent_stage(
            fresh_task,
            resolver_stage,
            worktree,
            resolver_findings,
            forced_choice=frontier_choice,
        )
        if not self._stopping and self.store.read(f"/plan/tasks/{tid}") is not None:
            self._task_update(tid, conflict_resolver_open=None)

        if is_merge_conflict:
            remaining_markers = wt.has_conflict_markers(worktree, norm_files) or wt.has_conflict_markers(worktree)
            if not ok and (self._stopping or self._is_task_interrupted_by_pause(tid) or tid in self._gate_paused):
                wt.abort_merge(worktree, interrupted=True)
                attempts_cache[(tid, base_sha)] = prev_used     # a stop is not a failed attempt
                stored_map[base_sha] = prev_used
                self._task_update(tid, conflict_resolver_attempts=stored_map)
                return False, ["conflict resolver interrupted; its finished files are saved"]
            # An agent that solves the conflict and reports a red acceptance has done the merge. Keep it: the
            # acceptance below decides (2026-12-25: S03-B1b and S01-B5b lost a solved merge).
            solved = (not ok and not remaining_markers and tid not in self._guard_failed
                      and briefs.parse_receipt(self._receipt_of(tid)) is not None)
            if (not ok and not solved) or remaining_markers:
                # A merge with no marker left is finished work, also when its session failed. Save it as an
                # interrupted merge, so the next resolver gets the files back (2026-12-26: S04-B3b).
                wt.abort_merge(worktree, interrupted=not remaining_markers and tid not in self._guard_failed)
                err_msg = (
                    f"conflict resolver left unresolved markers in {', '.join(remaining_markers)}"
                    if remaining_markers
                    else (turn_detail or "conflict resolver turn failed")
                )
                self.store.log("git", f"{tid}: {err_msg}", task=tid)
                return False, _summarize_findings(err_msg)
            commit_msg = f"chore(jbi): resolve merge conflict with {base_ref} ({', '.join(norm_files[:3])})"
            try:
                if wt.merge_in_progress(worktree):
                    new_head = wt.finalize_merge_commit(worktree, commit_msg, paths=norm_files)
                else:
                    new_head = wt.commit_all(worktree, commit_msg) or wt.head(worktree, "HEAD")
                # The merge commit holds the conflicted files. Acceptance discards what is not committed, so
                # commit the paired edits and deletions of the agent too.
                new_head = wt.commit_owned(worktree, f"{tid}: edits of the conflict resolver",
                                           fresh_task["owns"], reads=fresh_task.get("reads") or ()) or new_head
            except wt.GitError as error:
                wt.abort_merge(worktree)
                self.store.log("git", f"{tid}: merge commit finalization failed: {error}", task=tid)
                return False, [f"merge commit finalization failed: {error}"]
            self.model_slots.return_to_line(str(self.store.read("/run/id") or ""), tid)
            new_head = self._post_sync_refresh(tid, worktree, pinned, head_before) or new_head
            if new_head:
                if self.store.read(f"/plan/tasks/{tid}") is not None:
                    self._task_update(tid, commit=new_head)
                if self.tracking.get_task(tid) is not None:
                    self.tracking.record_commit(tid, new_head)
            if str(fresh_task.get("acceptance") or "").strip():
                acc_ok, acc_detail = self._accept_unless_parked(fresh_task, worktree)
                if not acc_ok and not self._acceptance_waits(tid):
                    self.store.log(
                        "git",
                        f"{tid}: conflict merge finalized at {(new_head or '')[:10]} but acceptance failed",
                        task=tid,
                    )
                    if acc_detail.startswith(HOST_CHECK_FAULT):
                        self._task_update(tid, acceptance_owed=True)
                        return False, [acc_detail]
                    said = _summarize_findings(turn_detail or "") if solved else []
                    return False, [*said, *_summarize_findings(acc_detail)][:100]
            self.store.log(
                "git",
                f"{tid}: conflict resolver ({model_used or resolver_model}) cleanly merged "
                f"{base_ref} ({base_sha[:10]}) at {(new_head or '')[:10]}",
                task=tid,
            )
            return True, []

        if not ok:
            return False, _summarize_findings(turn_detail)
        if str(fresh_task.get("acceptance") or "").strip():
            acc_ok, acc_detail = self._accept_unless_parked(fresh_task, worktree)
            if not acc_ok and not self._acceptance_waits(tid):
                return False, _summarize_findings(acc_detail)
        self.store.log(
            "lease",
            f"{tid}: scope-gap resolver ({model_used or resolver_model}) completed paired update on "
            f"{', '.join(norm_files[:5])}",
            task=tid,
        )
        return True, []

    def _acceptance_waits(self, tid: str) -> bool:
        """True when acceptance after a resolver did not run, because no service could start. The work of the resolver
        stays, and the task owes the acceptance. The mark must not stay: it would end the next stage without its result."""
        if self._gate_deferred.pop(tid, None) is None:
            return False
        self._task_update(tid, acceptance_owed=True)
        return True

    def _receipt_of(self, tid: str) -> Path:
        """The receipt path of the last agent stage of `tid`. A missing file gives no receipt."""
        return Path(str(self.store.read(f"/plan/tasks/{tid}/receipt") or self.run_dir / "no-receipt"))

    def _sync_with_origin_base(self, tid: str, worktree: Path, base_branch: str) -> tuple[bool, list[str]]:
        """Fetch `origin <base_branch>` and merge into `worktree` when `origin/<base_branch>` advanced."""
        if bool(self.store.read("/config/dry_run")) or not (worktree / ".git").exists():
            return True, []
        fetch_proc = subprocess.run(
            ["git", *wt.IDENTITY, *wt.HOST_CONFIG, "-c", "protocol.file.allow=always",
             "-C", str(worktree), "fetch", "--quiet", "origin",
             f"+refs/heads/{base_branch}:refs/remotes/origin/{base_branch}"],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, env=wt.task_env(worktree),
        )
        if fetch_proc.returncode != 0:
            return True, []
        origin_ref = f"origin/{base_branch}"
        origin_sha = wt.head(worktree, origin_ref)
        head_sha = wt.head(worktree, "HEAD")
        if not origin_sha or not head_sha:
            return True, []
        if wt.is_ancestor(worktree, origin_sha, head_sha):
            return True, []
        pinned = wt.task_git(worktree)
        clean, conflicted = wt.start_merge_no_commit(worktree, origin_ref)
        if clean:
            if wt.merge_in_progress(worktree):
                try:
                    wt.finalize_merge_commit(
                        worktree,
                        f"chore(jbi): sync {origin_ref} ({origin_sha[:10]})",
                    )
                except wt.GitError as error:
                    wt.abort_merge(worktree)
                    msg = f"origin/{base_branch} clean merge commit failed: {error}"
                    self.store.log("git", f"{tid}: {msg}", task=tid)
                    return False, [msg]
            new_head = self._post_sync_refresh(tid, worktree, pinned, head_sha)
            if new_head:
                if self.store.read(f"/plan/tasks/{tid}") is not None:
                    self._task_update(tid, commit=new_head)
                if self.tracking.get_task(tid) is not None:
                    self.tracking.record_commit(tid, new_head)
            self.store.log(
                "git",
                f"{tid}: synced {origin_ref} ({origin_sha[:10]}) into worktree at {(new_head or '')[:10]}",
                task=tid,
            )
            return True, []
        files_text = ", ".join(conflicted) if conflicted else "(unknown files)"
        if not conflicted:
            refused = wt.MERGE_REFUSALS.get(Path(worktree).resolve(), "")
            wt.abort_merge(worktree)
            msg = f"origin/{base_branch} advanced and merge failed without file conflicts. {refused}".strip()
            self.store.log("git", f"{tid}: {msg}", task=tid)
            return False, [msg]
        norm_conflicted: list[str] = []
        protected_hit = False
        for p in conflicted:
            try:
                norm = tracking_mod.normalize_path(p)
            except Exception:
                protected_hit = True
                break
            if _is_protected_infra_path(norm):
                protected_hit = True
                break
            norm_conflicted.append(norm)
        if protected_hit:
            wt.abort_merge(worktree)
            msg = f"origin/{base_branch} conflicts on protected infrastructure paths: {files_text}."
            self.store.log("git", f"{tid}: {msg}", task=tid)
            return False, [msg]
        _writable_conf, ro_conflicted = _split_task_reads(self.store, tid, norm_conflicted)
        if ro_conflicted:
            wt.abort_merge(worktree)
            msg = (
                f"origin/{base_branch} conflicts on read-only path(s) declared in reads: "
                f"{', '.join(ro_conflicted)}."
            )
            self.store.log("git", f"{tid}: {msg}", task=tid)
            return False, [msg]
        # Deterministic additive and derived-pin merge runs BEFORE invoking any LLM conflict resolver.
        additive = tracking_mod.load_union_paths(self.repo)
        if additive or any(p in wt.DERIVED_PIN_KEYS for p in norm_conflicted):
            auto_resolved, remaining_conflicts = wt.resolve_additive_conflicts(worktree, norm_conflicted, additive)
            if auto_resolved:
                self.store.log(
                    "git",
                    f"{tid}: deterministically resolved {len(auto_resolved)} additive conflict file(s): "
                    f"{', '.join(auto_resolved[:5])}",
                    task=tid,
                )
            if auto_resolved and not remaining_conflicts:
                try:
                    wt.finalize_merge_commit(
                        worktree,
                        f"chore(jbi): auto-merge additive conflicts with {origin_ref} ({origin_sha[:10]})",
                        paths=auto_resolved,
                    )
                except wt.GitError as error:
                    wt.abort_merge(worktree)
                    msg = f"origin/{base_branch} additive auto-merge commit failed: {error}"
                    self.store.log("git", f"{tid}: {msg}", task=tid)
                    return False, [msg]
                new_head = self._post_sync_refresh(tid, worktree, pinned, head_sha)
                if new_head:
                    if self.store.read(f"/plan/tasks/{tid}") is not None:
                        self._task_update(tid, commit=new_head)
                    if self.tracking.get_task(tid) is not None:
                        self.tracking.record_commit(tid, new_head)
                self.store.log(
                    "git",
                    f"{tid}: synced {origin_ref} ({origin_sha[:10]}) via deterministic additive merge at "
                    f"{(new_head or '')[:10]} (0 LLM tokens)",
                    task=tid,
                )
                return True, []
            if auto_resolved and remaining_conflicts:
                norm_conflicted = remaining_conflicts
                conflicted = remaining_conflicts
                files_text = ", ".join(remaining_conflicts)
        if self._frontier_resolver_available():
            return self._run_conflict_resolver_subagent(
                tid, worktree, norm_conflicted, origin_ref, "merge_conflict"
            )
        _widened, sibling_conflicts = self._widen_unleased_or_collect_conflicts(tid, norm_conflicted)
        if sibling_conflicts:
            wt.abort_merge(worktree)
            if not self._wait_for_sibling_leases(tid, sibling_conflicts):
                wait_text = ", ".join(f"{p} ({other})" for p, other in sibling_conflicts)
                return False, [f"waiting on sibling lease before syncing origin/{base_branch}: {wait_text}"]
            return self._sync_with_origin_base(tid, worktree, base_branch)
        wt.not_to_commit(worktree, merge=True)
        commit_title = f"chore(jbi): sync origin/{base_branch} with conflict markers in {', '.join(conflicted[:3])}"
        if pinned is not None:
            add_proc = wt.trusted_git(
                *pinned, Path(worktree).resolve(),
                "--literal-pathspecs", "add", "--", *conflicted,
                check=False, result=True,
            )
            commit_proc = wt.trusted_git(
                *pinned, Path(worktree).resolve(),
                "commit", "--no-verify", "-m", commit_title,
                check=False, result=True,
            )
        else:
            add_proc = subprocess.run(
                ["git", *wt.IDENTITY, *wt.HOST_CONFIG, "-C", str(worktree), "--literal-pathspecs", "add", "--", *conflicted],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, env=wt.task_env(worktree),
            )
            commit_proc = subprocess.run(
                ["git", *wt.IDENTITY, *wt.HOST_CONFIG, "-c", "commit.gpgSign=false",
                 "-C", str(worktree), "commit", "--no-verify", "-m", commit_title],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, env=wt.task_env(worktree),
            )
        if add_proc.returncode != 0 or commit_proc.returncode != 0:
            wt.abort_merge(worktree)
            msg = f"origin/{base_branch} conflict stage/commit failed on: {files_text}."
            self.store.log("git", f"{tid}: {msg}", task=tid)
            return False, [msg]
        wt.purge_tsbuildinfo(worktree)
        new_head = wt.head(worktree, "HEAD")
        if new_head:
            if self.store.read(f"/plan/tasks/{tid}") is not None:
                self._task_update(tid, commit=new_head)
            if self.tracking.get_task(tid) is not None:
                self.tracking.record_commit(tid, new_head)
        msg = (
            f"Host merged origin/{base_branch} ({origin_sha[:10]}) into HEAD ({(new_head or '')[:10]}) "
            f"with conflict markers in owned files: {files_text}. "
            f"Do NOT run git fetch or git merge; open those files, resolve every <<<<<<< / ======= / >>>>>>> "
            f"conflict block preserving both branches' changes, update store/census pins, run tests, and commit."
        )
        self.store.log("git", f"{tid}: {msg}", task=tid)
        return False, [msg]

    @staticmethod
    def _delta_changed_files(worktree: Path, since_sha: str | None) -> list[str] | None:
        """Return changed paths in `since_sha..HEAD`, or None when git diff cannot determine them."""
        if not since_sha or not (worktree / ".git").exists():
            return None
        try:
            raw_changed = wt.git(worktree, "diff", "--name-only", f"{since_sha}..HEAD", check=True)
        except Exception:
            return None
        return [p.strip() for p in raw_changed.splitlines() if p.strip()]

    @staticmethod
    def _tier2_prefixes(worktree: Path) -> list[str] | None:
        """Return configured tier-2 path prefixes, [] if file absent, or None if unreadable/empty."""
        list_file = worktree / "scripts" / "lib" / "ci-tier2-paths"
        if not list_file.is_file():
            return []
        if not wt.inside(worktree, list_file):          # the careful answer: each path is tier 2
            return None
        prefixes: list[str] = []
        try:
            for raw in list_file.read_text(encoding="utf-8").splitlines():
                line = raw.split("#", 1)[0].strip().rstrip("/")
                if line:
                    prefixes.append(line)
        except OSError:
            return None
        return prefixes or None

    @classmethod
    def _task_touches_tier2(cls, worktree: Path, task: dict, base_branch: str | None) -> bool:
        """True when task owns or branch diff against `base_branch` touches tier-2 paths."""
        if not (worktree / ".git").exists():
            return False
        prefixes = cls._tier2_prefixes(worktree)
        if prefixes is None:
            return True
        if not prefixes:
            return False
        candidates: list[str] = [str(p).strip().lstrip("./") for p in (task.get("owns") or []) if str(p).strip()]
        if base_branch:
            raw = wt.git(worktree, "diff", "--name-only", f"{base_branch}...HEAD", check=False)
            candidates.extend(p.strip() for p in raw.splitlines() if p.strip())
        for path in candidates:
            for pref in prefixes:
                if path == pref or path.startswith(pref + "/"):
                    return True
        return False

    @staticmethod
    def _delta_touches_tier2(worktree: Path, since_sha: str | None) -> bool:
        """True when commits since `since_sha` touch any path in `scripts/lib/ci-tier2-paths`."""
        if not since_sha or not (worktree / ".git").exists():
            return False
        list_file = worktree / "scripts" / "lib" / "ci-tier2-paths"
        if not list_file.is_file():
            return False
        if not wt.inside(worktree, list_file):
            return True
        prefixes: list[str] = []
        try:
            for raw in list_file.read_text(encoding="utf-8").splitlines():
                line = raw.split("#", 1)[0].strip().rstrip("/")
                if line:
                    prefixes.append(line)
        except OSError:
            return True
        if not prefixes:
            return True
        try:
            raw_changed = wt.git(worktree, "diff", "--name-only", f"{since_sha}..HEAD", check=True)
        except Exception:
            return True
        changed = [p.strip() for p in raw_changed.splitlines() if p.strip()]
        for path in changed:
            for pref in prefixes:
                if path == pref or path.startswith(pref + "/"):
                    return True
        return False

    def _recover_lost_commit(self, tid: str, worktree: Path, base: str, recorded: str) -> bool:
        """Put the branch back on the recorded commit when a lost branch was made again from the base."""
        head, start = wt.head(worktree, "HEAD"), wt.head(worktree, base)
        if (not recorded or not head or head != start or recorded == head
                or not self._commit_exists(worktree, recorded) or wt.dirty_paths(worktree)
                or wt.git(worktree, "merge-base", recorded, head, check=False).strip() == wt.head(worktree, recorded)):
            return False
        wt.git(worktree, "reset", "-q", "--hard", recorded)
        self.store.log("task", f"{tid}: the branch was at its base; restored the recorded commit {recorded[:10]}",
                       task=tid)
        return True

    def _run_host_pre_merge_checks(self, tid: str, worktree: Path, merge_base: str) -> tuple[bool, list[str]]:
        """The pre-merge checks. A fence that does not start blocks the merge as an infrastructure fault, not as a red."""
        try:
            self._finish_reverts(tid, worktree)
            return self._fenced_pre_merge_checks(tid, worktree, merge_base)
        except (tool_fence.FenceError, FileNotFoundError, wt.SaveError) as error:
            self._owe_revert(tid, error)
            self.store.log("ci", f"{tid}: the pre-merge checks did not run: {error}", task=tid)
            return False, [f"{HOST_CHECK_FAULT}{error}"]

    def _fenced_pre_merge_checks(self, tid: str, worktree: Path, merge_base: str) -> tuple[bool, list[str]]:
        """Run fast deterministic host census checks, pin updates, and guard preflight before CI handover."""
        if bool(self.store.read("/config/dry_run")) or not (worktree / ".git").exists():
            return True, []
        origin_ref = f"origin/{merge_base}"
        base_ref = origin_ref if wt.head(worktree, origin_ref) else merge_base
        changed_raw = wt.git(worktree, "diff", "--name-only", f"{base_ref}...HEAD", check=False)
        changed = [p.strip() for p in changed_raw.splitlines() if p.strip()]
        owns = [str(p) for p in self.store.read(f"/plan/tasks/{tid}/owns") or []]
        if all(p in HOST_WRITTEN_PATHS for p in changed) and not (owns and all(p in HOST_WRITTEN_PATHS for p in owns)):
            # 2026-12-23: S03-B1a and W05-B3b lost their branch, merged with no change and counted as done.
            # 2026-12-14: W03-B7a, C01-B2b and I04-B5b merged with only the deployment hash that the host wrote.
            only = f" except {', '.join(changed)}, which the host writes" if changed else ""
            return False, [f"the branch has no change against {base_ref}{only}: an empty merge would mark {tid} "
                           "as done with no code on the base. Do the work of the task again."]
        backend_dir = worktree / "tangram-backend" / "nest-backend"
        if not wt.inside(worktree, backend_dir):        # the task made this link, so it is no fault of the host
            return False, ["tangram-backend/nest-backend is a link that leaves the worktree. Restore the folder."]
        node_bin = shutil.which("node")
        if backend_dir.is_dir() and node_bin and any(
            p.startswith("tangram-backend/nest-backend/src/") for p in changed
        ):
            e01_script = backend_dir / "scripts" / "e01-census.mjs"
            if e01_script.is_file():
                try:
                    proc = tool_fence.run([node_bin, str(e01_script)], worktree, cwd=backend_dir, timeout=90,
                                          env=wt.host_tool_env(), source_root=wt.deps_source_root(self.repo))
                except subprocess.TimeoutExpired:
                    self.store.log("ci", f"{tid}: pre-merge e01-census timed out after 90s; continuing", task=tid)
                    proc = None
                if proc is not None and proc.returncode != 0:
                    out = (proc.stdout + "\n" + proc.stderr).strip()
                    self.store.log("ci", f"{tid}: pre-merge e01-census failed (rc={proc.returncode})", task=tid)
                    return False, [f"pre-merge e01-census.mjs failed (rc={proc.returncode})", *_summarize_findings(out, max_lines=60)]
            repin_script = backend_dir / "scripts" / "census-repin" / "census-repin.cjs"
            if repin_script.is_file() and any(
                p.startswith("tangram-backend/nest-backend/src/platform-direct/native/") for p in changed
            ):
                try:
                    tool_fence.run([node_bin, str(repin_script), "header", "--base", base_ref, "--write"], worktree,
                                   cwd=backend_dir, timeout=120, env=wt.host_tool_env(),
                                   source_root=wt.deps_source_root(self.repo))
                except subprocess.TimeoutExpired:
                    self.store.log("ci", f"{tid}: pre-merge census-repin timed out after 120s; continuing", task=tid)
                self._commit_census_pins(tid, worktree)
        preflight = worktree / "scripts" / "lib" / "ci-guard-preflight.sh"
        bash_bin = shutil.which("bash")
        if preflight.is_file() and bash_bin:
            base_sha = wt.head(worktree, base_ref)
            head_sha = wt.head(worktree, "HEAD")
            if base_sha and head_sha and base_sha != head_sha:
                env = {**wt.host_tool_env(), "CI_PREFLIGHT_DEPS": f"{worktree} {self.repo}"}
                try:
                    # `git merge-tree` writes objects. The packages of the repository are the second choice of the script.
                    proc = tool_fence.run([bash_bin, str(preflight), str(worktree), base_sha, head_sha], worktree,
                                          cwd=worktree, env=env, timeout=120, source_root=self.repo,
                                          places=["tangram-backend/nest-backend"], new_objects=True)
                except subprocess.TimeoutExpired:
                    self.store.log("ci", f"{tid}: pre-merge guard-preflight timed out after 120s; continuing", task=tid)
                    proc = None
                if proc is not None and proc.returncode == 1:
                    out = (proc.stdout + "\n" + proc.stderr).strip()
                    self.store.log("ci", f"{tid}: pre-merge guard-preflight failed (rc=1)", task=tid)
                    return False, ["pre-merge guard-preflight failed (rc=1)", *_summarize_findings(out, max_lines=60)]
                if proc is not None and proc.returncode not in (0, 1):
                    self.store.log("ci", f"{tid}: pre-merge guard-preflight returned rc={proc.returncode}; continuing", task=tid)
        return self._run_registry_tests(tid, worktree, merge_base)

    def _refresh_p02_snapshot(self, tid: str, worktree: Path) -> bool:
        """Write the derived P02 path snapshot in the fence. True when the census passed and wrote no change."""
        group = registry_tests.Group("tangram-backend/nest-backend", "node_modules/.bin/jest --runInBand", (), (), 300.0)
        if not (worktree / group.cwd / P02_CENSUS).is_file() or not (worktree / group.cwd / "node_modules/.bin/jest").is_file():
            return False
        code, _out = registry_tests.run_fenced(worktree, group, [P02_CENSUS], prefix="P02_WRITE_PATH_SNAPSHOT=1 ",
                                               parent_pid=self.parent_pid, groups=self.groups)
        if code is None:
            self.store.log("ci", f"{tid}: p02 snapshot refresh passed {group.timeout_sec:.0f}s; continuing", task=tid)
        changed = self._commit_census_pins(tid, worktree)       # also after a red run: the pins are written first
        return code == 0 and not changed

    def _commit_census_pins(self, tid: str, worktree: Path) -> bool:
        """Commit the pins that a census tool wrote, skipping and reverting `reads` paths.

        Returns True when any census pin changed, including a read-only pin reverted because
        `reads` forbids committing it, so `_refresh_p02_snapshot` never marks a drifted pin proven.
        """
        dirty_pins = [
            p for p in wt.dirty_paths(worktree)
            if p in (
                "tangram-backend/nest-backend/src/projects/storage/project-store-paths.ts",
                "tangram-backend/nest-backend/src/platform-direct/native/__tests__/header-census.ts",
                "tangram-backend/nest-backend/src/platform-direct/native/__tests__/header-census-registration.body.ts",
                "tangram-backend/nest-backend/src/platform-direct/native/__tests__/header-census.spec.ts",
            )
        ]
        dirty_pins, ro_blocked = _split_task_reads(self.store, tid, dirty_pins)
        if ro_blocked:
            try:
                self._revert_uncommitted_paths(worktree, ro_blocked)
            except wt.SaveError as error:
                self._owe_revert(tid, error)
                raise
            self.store.log("ci", f"{tid}: reverted census pin refresh on read-only path(s) {', '.join(ro_blocked)}", task=tid)
        if dirty_pins:
            pinned = wt.task_git(worktree)
            commit_msg = f"chore(jbi): refresh deterministic census pins for {tid}"
            if not (new_head := self._host_commit_paths(worktree, pinned, dirty_pins, commit_msg)):
                raise wt.SaveError(f"the census pins of {tid} got no commit")
            if new_head:
                self._task_update(tid, commit=new_head)
                if self.tracking.get_task(tid) is not None:
                    self.tracking.record_commit(tid, new_head)
            self.store.log("ci", f"{tid}: refreshed deterministic census pins on host ({', '.join(dirty_pins)})", task=tid)
            # The host made this change, so the task owns it. The deployment hash comes from the same registry
            # (2026-12-24: #1362 was red because only the registry was new).
            self._widen_host_additive_owns(tid, dirty_pins)
            self._maybe_refresh_derived_pins(tid, worktree, pinned)
            wt.not_to_commit(worktree, merge=True)          # no swallow here: CI is the next step
        return bool(dirty_pins or ro_blocked)

    def _run_registry_tests(self, tid: str, worktree: Path, merge_base: str) -> tuple[bool, list[str]]:
        """Run the repository-wide tests of the list file (audit R4). CI runs them again."""
        if self.repo is None or bool(self.store.read("/config/dry_run")) or not (worktree / ".git").exists():
            return True, []
        base_ref = f"origin/{merge_base}" if wt.head(worktree, f"origin/{merge_base}") else merge_base
        # Compare with the commit that the branch has from the base, not with the newest base. A fix that landed
        # on develop later made each older branch look guilty (2026-12-25: four tasks after #1367).
        base_sha = wt.git(worktree, "merge-base", "HEAD", base_ref, check=False)
        changed = wt.git(worktree, "diff", "--name-only", f"{base_ref}...HEAD", check=False).split("\n")
        if not base_sha or not any(changed):
            return True, []
        was_clean = not wt.dirty_paths(worktree)
        # Acceptance and the merge step run these tests on the same commit. The second run took each approved
        # PR through the census queue again while CI was empty (2026-12-25). CI still runs all of them.
        passes = self.__dict__.setdefault("_registry_passes", set())
        no_result: list[str] = []

        def key() -> tuple[str, str, str]:
            tree = wt.git(worktree, "rev-parse", "HEAD^{tree}", check=False)
            return tree, base_sha, repr(registry_tests.load(Path(self.repo), warn=getattr(self, "_warn_policy", None)))

        def log(m: str) -> None:
            if "without a result" in m:
                no_result.append(m)
            self.store.log("ci", f"{tid}: {m}", task=tid)
        try:
            if was_clean and key() in passes:
                log("registry tests: this exact tree passed before; not run again")
                return True, []
            in_src = any(p.startswith("tangram-backend/nest-backend/src/") for p in changed)
            proven = (P02_CENSUS,) if in_src and self._refresh_p02_snapshot(tid, worktree) else ()
            ok, detail = registry_tests.check(
                Path(self.repo), worktree, base_sha, changed, proven=proven,
                log=log, parent_pid=self.parent_pid, groups=self.groups)
            if ok and was_clean and not no_result:
                passes.add(key())
        except SandboxError as error:
            self.store.log("ci", f"{tid}: registry tests did not run: {error}"[:400], task=tid)
            return False, [f"{HOST_CHECK_FAULT}{error}"]
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            if getattr(error, "errno", None) in (errno.EMFILE, errno.ENFILE):       # the host is full: no test gave a result
                return False, [f"{HOST_CHECK_FAULT}{type(error).__name__}: {error}"]
            self.store.log("ci", f"{tid}: registry tests did not run: {type(error).__name__}: {error}"[:400], task=tid)
            return True, []
        finally:
            if was_clean:                       # drop what a test wrote, never a file that was here before
                wt.discard_changes(worktree)
        if not ok:
            self.store.log("ci", f"{tid}: {detail.splitlines()[0][:400]}", task=tid)
            return ok, [*self._registry_fix_notes(tid, detail), *_summarize_findings(detail)]
        return ok, []

    @contextlib.contextmanager
    def _near_services(self, tid: str, names: list[str]) -> Iterator[tuple[Path, dict[str, str]] | None]:
        """The Mongo that the acceptance of this task used, from the warm pool. This starts no service."""
        lease = self.services.take_back(tid, names, config=self._services_for(tid))
        try:
            if lease is not None:
                lease.in_use = True             # the idle reaper leaves it
            yield (lease.sock_dir, lease.env()) if lease is not None and "mongo" in lease.running else None
        finally:
            if lease is not None:
                lease.in_use = False
                try:
                    self.services.release_after_acceptance(tid, config=self.services_config)
                except Exception as error:
                    self.store.log("services", f"{tid}: near tests: service stop failed: {error}", task=tid)

    def _run_near_tests(self, tid: str, worktree: Path, merge_base: str) -> tuple[bool, list[str]]:
        """Run the suites that directly import or name a changed file, before the reviews. (passed, lines for the record or the worker)

        Only the acceptance stage calls this. A suite that did not run never blocks, and CI runs all of them."""
        if self.repo is None or bool(self.store.read("/config/dry_run")) or not (worktree / ".git").exists():
            return True, []
        entries = registry_tests.load_near(Path(self.repo), warn=getattr(self, "_warn_policy", None))
        base_ref = f"origin/{merge_base}" if wt.head(worktree, f"origin/{merge_base}") else merge_base
        base_sha = wt.git(worktree, "merge-base", "HEAD", base_ref, check=False)
        tree = wt.git(worktree, "rev-parse", "HEAD^{tree}", check=False)
        if not entries or not base_sha or not tree:
            return True, []
        # `--no-renames` names the old path of a moved file too: a suite that still imports it is red.
        changed = [p for p in wt.git(worktree, "diff", "--name-only", "--no-renames", "-z", f"{base_sha}...HEAD",
                                     check=False).split("\0") if p]
        task = self.store.read(f"/plan/tasks/{tid}") or {}
        names = self._task_services(task)
        with contextlib.suppress(services_mod.ServicesConfigError):     # an unknown service: the acceptance reports it
            names = self._services_for(tid).order(names) if self.services_config is not None else []
        names = [n for n in names if n in ("mongo", "redis")]           # also those that `backend` brings
        has_mongo = "mongo" in names
        passes = self.__dict__.setdefault("_near_passes", set())
        was_clean = not wt.dirty_paths(worktree)
        lines: list[str] = []

        def ending() -> bool:                   # `finish` lets each running task go on
            return self._stopping in ("quit", "kill", "standdown")
        ended: list[bool] = []                  # a cut run proves nothing, also when the task continues at once

        def cut() -> bool:                      # a new input ends the suites that run; any other pause waits for their end
            if self._open_input(self.store.read(f"/plan/tasks/{tid}") or {}):
                ended.append(True)
            return bool(ended)

        def log(m: str) -> None:
            self.store.log("ci", f"{tid}: {m}"[:1000], task=tid)
        self._drop_reserved_slot(tid)           # another task can use the model during the wait for the test lock
        try:
            for entry in entries:
                key = (tree, base_sha, repr(entry), has_mongo)
                if was_clean and key in passes:
                    lines.append("near tests: this exact tree passed before; not run again")
                    continue
                done = registry_tests.near(
                    Path(self.repo), worktree, base_sha, changed, entry, log=log,
                    services=(lambda: self._near_services(tid, names)) if has_mongo else None,
                    stopped=lambda: ending() or bool(ended) or self._paused_before_agent(tid), cut=cut,
                    parent_pid=self.parent_pid, groups=self.groups)
                if done.stopped:
                    return False, ["exit 1", "the run stopped before the near tests ended" if ending()
                                   else self._refuse_start(tid)]
                if done.note:
                    log(done.note)
                    lines.append(done.note)
                if done.red:
                    return False, self._near_red_notes(task, entry, done)
                if done.complete and was_clean:
                    passes.add(key)
        except SandboxError as error:
            if ended:                           # the cut came before the fence started
                return False, ["exit 1", self._refuse_start(tid)]
            log(f"near tests did not run: {error}")
            return False, [f"{HOST_CHECK_FAULT}{error}"]
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            if ending():                        # the next start runs this stage again
                return False, ["exit 1", "the run stopped before the near tests ended"]
            if ended:
                return False, ["exit 1", self._refuse_start(tid)]
            if getattr(error, "errno", None) in (errno.EMFILE, errno.ENFILE):
                return False, [f"{HOST_CHECK_FAULT}{type(error).__name__}: {error}"]
            lines.append(f"near tests: not complete: they did not run: {type(error).__name__}: {error}"[:400])
            log(lines[-1])
        finally:
            if was_clean:
                wt.discard_changes(worktree)
        return True, lines

    def _near_red_notes(self, task: dict, entry: registry_tests.Near, done: registry_tests.NearResult) -> list[str]:
        """The names, the order and the FAIL blocks for the worker.

        `_run_task_body` reads no request in this text, so the worker gets an unowned test only after it asks for it."""
        head, _, blocks = done.detail.partition("\n")
        owns = [str(p) for p in task.get("owns") or ()]
        foreign = [n for n in done.names if not wt.path_owned(f"{entry.cwd}/{n}", owns)]
        ask = ([f"Not in your owned files, below the folder {entry.cwd}: {registry_tests._few(foreign)}",
                "Do not edit such a file now. If the repair needs it, ask for it: end with a FAIL receipt and the "
                "OUT_OF_SCOPE line of your brief, with the path from the repository root and the reason."]
               if foreign else [])
        return [head, registry_tests.NEAR_SENTENCE, *ask,
                "The acceptance command passed on this commit. Leave the code that these tests do not name as it is.",
                *blocks.splitlines()][:registry_tests.NEAR_LINES]

    def _first_held_gap(self, tid: str) -> bool:
        """True one time for each counted attempt. A free retry each time ran four sessions that all gave
        the same result, and no attempt limit saw them (2026-12-25: W02-FX2)."""
        key = (tid, int((self.store.read(f"/plan/tasks/{tid}") or {}).get("attempts") or 0))
        seen = self.__dict__.setdefault("_held_gap_retries", set())
        if key in seen:
            return False
        seen.add(key)
        return True

    def _registry_fix_notes(self, tid: str, detail: str) -> list[str]:
        """Give the task the file that repairs a known registry red, and say what to do there.

        Enforces the agent widening cap, 2,500-line limit, same-module rule, and `reads`
        without a diagnosis, and reports refusals accurately. Three tasks each used an attempt
        or a request to ask for the same file (2026-12-25: C01-B2a, C01-B2d, CAL-B1)."""
        notes = []
        for path, do in registry_tests.fixes_for(Path(self.repo), detail, warn=getattr(self, "_warn_policy", None)):
            refused: list[str] = []
            refused_reasons: dict[str, str] = {}
            _widened, held = self._widen_unleased_or_collect_conflicts(
                tid,
                [path],
                name_owned=True,
                enforce_agent_cap=True,
                out_refused=refused,
                out_reasons=refused_reasons,
            )
            task_doc = self.store.read(f"/plan/tasks/{tid}") or {}
            cur_owns = list(task_doc.get("owns") or [])
            cur_reads = [
                str(p).strip() for p in (task_doc.get("reads") or ())
                if isinstance(p, str) and str(p).strip()
            ]
            if refused:
                if cur_reads and _candidate_hits_reads(path, cur_owns, cur_reads):
                    status = "read-only; declared in reads"
                else:
                    rule = refused_reasons.get(path) or next(iter(refused_reasons.values()), "")
                    status = f"not widened ({rule}); requires diagnosis" if rule else "not widened; requires diagnosis"
            elif held:
                status = "held by " + held[0][1]
            elif wt.path_owned(path, cur_owns):
                status = "you own it"
            else:
                status = "not widened; requires diagnosis"
            notes.append(f"{do} File: {path} ({status}).")
        return notes

    # ---- merging ---------------------------------------------------------------------

    def _ensure_valid_worktree(self, tid: str, worktree: Path, base: str) -> Path:
        """Verify that `worktree` has valid git metadata; recreate it from the task branch if missing."""
        try:
            wt.git(worktree, "rev-parse", "--git-dir")
            return worktree
        except wt.GitError as error:
            task = self.store.read(f"/plan/tasks/{tid}") or {}
            expected_head = task.get("commit")
            self.store.log("ci", f"{tid}: worktree metadata invalid ({error}); restoring worktree", task=tid)
            return wt.restore_worktree(
                self.repo, tid, base, self.run_dir / "worktrees", expected_head=expected_head,
            )

    def _hand_over(self, tid: str, task: dict, base: str) -> ci_mod.HandoverResult | None:
        """The only way to CI. None means that the task is stopped or has an open input, so no pull request goes out.

        The push takes a minute, and no command waits for it. The key of `tid` in `_handovers`, still with no value, marks
        its start, in one step with the check: an input that comes later is an input after the handover. The key keeps the
        lease. A crash loses it, and no code reads it in place of the input. The caller holds `_handover_lock`."""
        with self._lock:
            if self._halted(tid) or self._open_input(self.store.read(f"/plan/tasks/{tid}") or {}):
                return None
            self._handovers[tid] = None
        try:
            self._handovers[tid] = self.ci_adapter.handover(self.repo, task, base=base, tracking=self.tracking)
            if task.get("ci_resubmit") or task.get("ci_withdrawn"):
                self._task_update(tid, ci_resubmit=None, ci_withdrawn=None)        # one order sends one time
        finally:
            if self._handovers.get(tid) is None:
                self._handovers.pop(tid, None)
        return self._handovers[tid]

    def _stop_merge(self, tid: str) -> bool:
        """End the merge step of a stopped task: no attempt, no fault. The files go free when CI holds nothing of it."""
        self._handovers.pop(tid, None)
        self._merge_notes.pop(tid, None)
        self._refuse_start(tid)
        with self._lock:
            doc = self.store.read(f"/plan/tasks/{tid}") or {}
            if doc.get("paused_from") == "merging" and not self.tracking.pending_ci(tid):
                self._task_update(tid, paused_from=None)
        return False

    def _withdrawn(self, tid: str, number: int | None) -> bool:
        check = getattr(self.ci_adapter, "withdrawn", None)
        return bool(number) and check is not None and check(self.repo, int(number)) is True

    def _worked_after(self, tid: str, old: str, new: str | None) -> bool:
        """True when an implementer made a commit after `old`. A sync of the base and a pin of JBI are no such commit."""
        if not new or old == new or wt.git(self.repo, "cat-file", "-t", old, check=False).strip() != "commit":
            return False                        # with no proof of new work, a withdrawal stays
        level = rigor.effective(self.store.read(f"/plan/tasks/{tid}") or {}, self.store.read("/config") or {})[0]
        return self._unseen_work(tid, level, self.repo, old, True, tip=new) is not None

    def _withdrawal(self, tid: str, doc: Mapping) -> dict:
        """The recorded withdrawal that still holds, or {}. It is an order about the pull request, not about one head."""
        mark = doc.get("ci_withdrawn") or {}
        return mark if mark and not self._worked_after(tid, mark["head"], doc.get("commit")) else {}

    def _last_row(self, tid: str) -> dict | None:
        return next((r for r in reversed(self.tracking.fleet()["ci_submissions"]) if r["task_id"] == tid), None)

    def _must_stay_out(self, tid: str) -> dict | None:
        """The withdrawal that keeps the pull request of `tid` out of CI, or None.

        Only an order, a notice of CI, a merge, a close or a commit of an implementer ends it. The CI row and the
        mark are on disk, so a restart changes nothing."""
        doc = self.store.read(f"/plan/tasks/{tid}") or {}
        if doc.get("ci_resubmit"):
            return None
        mark = self._withdrawal(tid, doc)
        if mark:
            return mark
        row = self._last_row(tid)
        if row is None or row["state"] == "green" or self._worked_after(tid, row["head_sha"], doc.get("commit")):
            return None
        out = self._withdrawn(tid, row["pr_number"])
        return {"pr_number": row["pr_number"], "head": row["head_sha"], "at": now()} if out else None

    def _merged_outside(self, tid: str) -> ci_mod.HandoverResult | None:
        """The last handover of `tid` when GitHub already merged it and no implementer worked since.

        It raises when GitHub gives no answer about a pull request that left CI by a command: a guess can open a
        second one for merged work. Each other task goes on, because CI then sends the notice of a merge."""
        row = self._last_row(tid)
        doc = self.store.read(f"/plan/tasks/{tid}") or {}
        asks = getattr(self.ci_adapter, "merged_at", None)
        if row is None or asks is None or self._worked_after(tid, row["head_sha"], doc.get("commit")):
            return None
        try:
            if asks(self.repo, row["pr_number"], row["head_sha"]) is not True:
                return None
        except (ci_mod.CIAdapterError, OSError, ValueError) as error:
            if ci_mod.ended_by_signal(str(error)):
                raise
            if not (doc.get("ci_withdrawn") or doc.get("ci_resubmit")):
                return None
            raise ci_mod.CIAdapterError(f"{HOST_CHECK_FAULT}GitHub gave no state of PR #{row['pr_number']}: {str(error)[:200]}") from error
        reply = {**row["service_reply"], "job": f"pr-{row['pr_number']}", "already_merged": True}
        return ci_mod.HandoverResult(tid, f"jbi/{tid}", row["pr_number"], row["head_sha"], reply, row["base_commit"])

    def _watch_withdrawn(self) -> None:
        """Ask GitHub about each withdrawn pull request: CI sends no notice when a person merges or closes it."""
        if self._withdrawn_read and time.monotonic() - self._withdrawn_read < WITHDRAWN_READ_S:
            return
        self._withdrawn_read = time.monotonic()
        for tid, doc in (self.store.read("/plan/tasks") or {}).items():
            mark = (doc or {}).get("ci_withdrawn")
            if not mark or doc.get("status") not in ("request", "paused") or not self._withdrawal(tid, doc):
                continue
            try:
                merged = self._merged_outside(tid)
            except ci_mod.CIAdapterError:
                continue
            if merged is not None:
                with self._handover_lock:
                    self._handovers.setdefault(tid, merged)     # it says that GitHub, not the last CI job, is the proof
                self.ci_notice(tid, {"verdict": "merged", "job": f"pr-{mark['pr_number']}", "pr_number": mark["pr_number"]})
            elif self.ci_adapter.closed(self.repo, mark["pr_number"]):
                with self._lock:
                    now_doc = self.store.read(f"/plan/tasks/{tid}") or {}
                    if now_doc.get("ci_withdrawn") == mark:
                        self._task_update(tid, ci_withdrawn=None, **({"status": "ready"} if now_doc.get("status") == "request" else {}))
                self.store.log("ci", f"{tid}: PR #{mark['pr_number']} was closed; the next handover opens a new one", task=tid)

    def _wait_withdrawn(self, tid: str, mark: dict, handover: ci_mod.HandoverResult | None = None) -> bool:
        """Let the task wait for an order, because a command took its pull request out of CI. It always returns False.

        2027-01-02: main took I04-FX1 and W05-FX5 out of CI, and the automatic retry put the same red head back."""
        number, head = mark["pr_number"], mark["head"]
        why = f"PR #{number} left the CI queue by a command"
        if handover is not None:
            self._record_ci_failure(handover, why)
        red = self._red_of_withdrawn(tid, {**(self.store.read(f"/plan/tasks/{tid}") or {}), "ci_withdrawn": mark})
        known = [] if not red else ["CI has a red result for this work, and the last CI job does not show it:", *red.splitlines()[:5]]
        with self._lock:
            self._task_update(tid, ci_withdrawn=mark)
            if not self._halted(tid):
                body = [f"Commit {head}. JBI does not send this pull request to CI again by itself, also after a sync of the base.",
                        *known, "`resume` sends the same work. `retry` starts at the implementer.",
                        "A notice of CI, a merge or a close of the pull request ends the wait too."]
                self._post_request(tid, f"r-{tid}-withdrawn", f"{tid}: {why}", "\n".join(body), kind="environment", reason=why,
                                   options=["resume", "retry", "skip", "pause"])
        self.store.log("ci", f"{tid}: {why}; the task waits for resume, retry or a notice of CI", task=tid)
        return self._stop_merge(tid)

    def _merge(self, tid: str, level: str, worktree: Path) -> bool:
        dry_run = bool(self.store.read("/config/dry_run"))
        if dry_run:
            task = self.store.read(f"/plan/tasks/{tid}") or {}
            head = task.get("commit") or wt.head(worktree, "HEAD") or ""
            self.store.log("ci", f"DRY RUN: {tid} would submit {head[:10]} through ci-conductor. "
                                 "Nothing was pushed or merged.", task=tid)
            clear_open = (
                {"open_review_findings": {}}
                if _has_open_review_findings(task.get("open_review_findings"))
                else {}
            )
            self._task_update(tid, status="merged", commit=head, dry_run=True, **clear_open)
            return True
        with self._lock:
            self._lane_keys.discard(tid)        # from here the key is the key of this merge step
        done = threading.Event()
        self._merge_done[tid] = done
        self._merge_ok.pop(tid, None)
        target_branch = self.store.read("/config/epic_branch") if level == "wave-epic" else None
        merge_base = target_branch or self._sync_base_branch(level)
        worktree = self._ensure_valid_worktree(tid, worktree, merge_base)
        job = MergeJob(tid, f"jbi/{tid}", level, worktree, target_branch=target_branch)
        handover: ci_mod.HandoverResult | None = None
        out: dict | None = None
        backoffs = tuple(self._merge_retry_backoffs)
        for merge_attempt in range(len(backoffs) + 1):
            handover = None
            try:
                # The handover lock covers creation, lookup, and the dict write only. The
                # CI wait below never holds it: a poll runs 20-60 minutes, and a lock held
                # across that wait serializes every other lane's merge behind it and
                # deadlocks `ci_notice`, which needs the same lock to deliver its answer.
                with self._handover_lock:
                    task = self.store.read(f"/plan/tasks/{tid}")
                    expected_head = wt.head(worktree, "HEAD") or task.get("commit")
                    handover = self._handovers.get(tid)
                    if handover is not None and expected_head and handover.head_sha != expected_head:
                        handover = None
                        self._handovers.pop(tid, None)
                    if expected_head and task.get("commit") != expected_head:
                        self._task_update(tid, commit=expected_head)
                        task = self.store.read(f"/plan/tasks/{tid}")
                    if handover is None:
                        original = self.tracking.get_task(tid) or {}
                        existing = [row for row in self.tracking.pending_ci(tid)
                                    if row["head_sha"] == task.get("commit")]
                        if len(existing) == 1:
                            row = existing[0]
                            handover = ci_mod.HandoverResult(tid, f"jbi/{tid}", row["pr_number"], row["head_sha"],
                                                             row["service_reply"], row["base_commit"])
                        elif original.get("head_commit") == task.get("commit"):
                            records = [row for row in self.tracking.fleet()["ci_submissions"]
                                       if row["task_id"] == tid and row["state"] == "green"
                                       and row["head_sha"] == task.get("commit")]
                            if len(records) == 1:
                                row = records[0]
                                handover = ci_mod.HandoverResult(tid, f"jbi/{tid}", row["pr_number"], row["head_sha"],
                                                                 row["service_reply"], row["base_commit"])
                        if handover is not None:
                            self._handovers[tid] = handover
                if handover is None:
                    if self._halted(tid):
                        return self._stop_merge(tid)
                    handover = self._merged_outside(tid)        # before the sync gives it a new head
                    if self._stopping in ("quit", "kill", "standdown"):
                        return False
                    if handover is not None:
                        self._handovers[tid] = handover
                    elif (out := self._must_stay_out(tid)) is not None:
                        return self._wait_withdrawn(tid, out)
                if not self._take_turn(tid, worktree, merge_base, wait=handover is None):
                    return False
                if handover is None:
                    head_before = wt.head(worktree, "HEAD")
                    synced, sync_findings = self._sync_with_origin_base(tid, worktree, merge_base)
                    if not synced:
                        self._merge_failed(job, sync_findings)
                        return False
                    pre_ok, pre_findings = self._run_host_pre_merge_checks(tid, worktree, merge_base)
                    # A fault of the host ends this try, and the next try sees no new head. So the task keeps the debt.
                    owed = bool((self.store.read(f"/plan/tasks/{tid}") or {}).get("acceptance_owed"))
                    if not owed and _host_fault_of(pre_findings) and wt.head(worktree, "HEAD") != head_before:
                        self._task_update(tid, acceptance_owed=True)
                    if not pre_ok:
                        self._merge_failed(job, pre_findings)
                        return False
                    head_after = wt.head(worktree, "HEAD")
                    task_for_acc = self.store.read(f"/plan/tasks/{tid}") or {}
                    # CI tests only what the diff selects. A sync before this step, a wait for GATE or a restart can
                    # leave a head that acceptance did not test, so the head that passed decides too.
                    untested = ((task_for_acc.get("acceptance_head") != head_after or _acceptance_changed(task_for_acc))
                                and any(s.role == "acceptance" for s in rigor.pipeline(level)))
                    if head_after and (owed or untested or head_after != head_before):
                        if str(task_for_acc.get("acceptance") or "").strip():
                            acc_ok, acc_detail = self._accept_unless_parked(task_for_acc, worktree)
                            if not acc_ok:
                                if acc_detail.startswith(HOST_CHECK_FAULT):
                                    self._task_update(tid, acceptance_owed=True)
                                self._merge_failed(job, _summarize_findings(acc_detail))
                                return False
                        if owed:
                            self._task_update(tid, acceptance_owed=None)
                    with self._handover_lock:
                        task = self.store.read(f"/plan/tasks/{tid}")
                        expected_head = wt.head(worktree, "HEAD") or task.get("commit")
                        if expected_head and task.get("commit") != expected_head:
                            self._task_update(tid, commit=expected_head)
                            task = self.store.read(f"/plan/tasks/{tid}")
                        handover = self._handovers.get(tid)
                        if handover is None or (expected_head and handover.head_sha != expected_head):
                            # The first try only: a retry after a broken CI host sends the same head on purpose.
                            red = self._ci_refused_head(tid, worktree) if merge_attempt == 0 else None
                            if red:
                                self._merge_failed(job, red.splitlines())
                                return False
                            if not self._work_was_checked(tid, level, worktree):       # a stop can commit during this step
                                self._base_conflict.add(tid)
                                return False
                            if self.store.read(f"/plan/tasks/{tid}/reverts_owed"):
                                self._merge_failed(job, [f"{HOST_CHECK_FAULT}a file of {tid} waits for its revert"])
                                return False
                            # The checks took minutes. It asks CI for some seconds only if the pull request left.
                            out = self._must_stay_out(tid)
                            handover = None if out else self._hand_over(tid, task, merge_base)
                    if handover is None and out:
                        return self._wait_withdrawn(tid, out)
                    if handover is None:            # the park is slow, so it waits for the end of the locks
                        self._refuse_start(tid)
                        return False
                with self._handover_lock:
                    self._task_update(tid, status="merging", pr_number=handover.pr_number,
                                      commit=handover.head_sha)
                base_seen = None
                while not done.is_set() and self._stopping not in ("quit", "kill", "standdown"):
                    if self.ci_adapter.pending(self.repo, handover):
                        tip = wt.head(worktree, f"origin/{merge_base}")
                        if tip != base_seen:
                            if not wt.base_conflicts(worktree, f"origin/{merge_base}"):
                                base_seen = tip
                            elif self._ci_place(handover.pr_number) == "queue":
                                self.store.log("ci", f"{tid}: {merge_base} moved and conflicts with queued PR "
                                               f"#{handover.pr_number}; merge it and queue the PR again", task=tid)
                                try:
                                    self._withdraw_own(tid, handover.pr_number)
                                except (ci_mod.CIAdapterError, OSError) as error:
                                    self.store.log("ci", f"{tid}: the queue kept the PR: {error}"[:300], task=tid)
                                self._handovers.pop(tid, None)
                                self._base_conflict.add(tid)
                                return False
                            else:
                                time.sleep(self.ci_poll_interval * 20)      # a run tests it: look again later
                                continue
                        time.sleep(self.ci_poll_interval)
                        continue
                    # The wait stays parallel, but the confirm and the landing
                    # serialize: two lanes confirming sibling squashes against one
                    # moving base would diverge, and the service sequences trains.
                    # Both locks are held for subprocess reads and one fast-forward.
                    with self._handover_lock, self._ci_lock:
                        if done.is_set():        # a notice answered while we polled
                            break
                        evidence = self.ci_adapter.confirm_merge(self.repo, handover, tracking=self.tracking)
                        if not self._finish_verified_merge(job, handover, evidence["squash_sha"]):
                            break
                    time.sleep(self.ci_poll_interval)
                noted = "\n".join(self._merge_notes.get(tid) or [])
                if (not self._merge_ok.get(tid) and self._halted(tid)
                        and (_is_git_merge_conflict_error(noted) or _infra_fault("merge", noted))):
                    return self._stop_merge(tid)
                if (
                    not self._merge_ok.get(tid)
                    and self._stopping not in ("quit", "kill", "standdown")
                    and _is_git_merge_conflict_error("\n".join(self._merge_notes.get(tid) or []))
                    and self._frontier_resolver_available()
                ):
                    self._handovers.pop(tid, None)
                    synced, sync_findings = self._sync_with_origin_base(tid, worktree, merge_base)
                    if synced:
                        done.clear()
                        self._merge_ok.pop(tid, None)
                        self._merge_notes.pop(tid, None)
                        continue
                    self._merge_failed(job, sync_findings)
                if (
                    not self._merge_ok.get(tid)
                    and merge_attempt < len(backoffs)
                    and self._stopping not in ("quit", "kill", "standdown")
                    and _is_transient_merge_infra_error("\n".join(self._merge_notes.get(tid) or []))
                ):
                    notice_err = "\n".join(self._merge_notes.get(tid) or [])
                    self._handovers.pop(tid, None)
                    done.clear()
                    self._merge_ok.pop(tid, None)
                    self._merge_notes.pop(tid, None)
                    delay = backoffs[merge_attempt]
                    first_line = next((ln.strip() for ln in notice_err.splitlines() if ln.strip()), notice_err)
                    self.store.log(
                        "lane",
                        f"{tid}: transient merge infra error (retry {merge_attempt + 1}/{len(backoffs)} "
                        f"in {delay:.0f}s): {first_line[:200]}",
                        task=tid,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    if self._stopping in ("quit", "kill", "standdown"):
                        return False
                    continue
                break
            except (ci_mod.CIAdapterError, OSError, ValueError, KeyError) as error:
                if self.store.read(f"/plan/tasks/{tid}/status") == "merged":
                    return True
                err_text = str(error)
                stopping = self._stopping in ("quit", "kill", "standdown")
                red = re.search(r"^\s*FAIL\s+\S|^verdict\s+RED\b", err_text, re.M)
                if handover is not None and not stopping and not red and self._withdrawn(tid, handover.pr_number):
                    if not (self.store.read(f"/plan/tasks/{tid}") or {}).get("ci_resubmit"):
                        mark = {"pr_number": handover.pr_number, "head": handover.head_sha, "at": now()}
                        return self._wait_withdrawn(tid, mark, handover)
                if not stopping and self._halted(tid) and (_is_git_merge_conflict_error(err_text) or _infra_fault("merge", err_text)):
                    if handover is not None and _CI_RESULT_RE.search(err_text):     # else CI can still hold the head
                        self._record_ci_failure(handover, err_text)
                    return self._stop_merge(tid)
                if (
                    _is_git_merge_conflict_error(err_text)
                    and self._stopping not in ("quit", "kill", "standdown")
                    and self._frontier_resolver_available()
                ):
                    bound = self._handovers.pop(tid, None)
                    if bound is not None and (self.tracking.get_task(tid) or {}).get("state") != "merged":
                        self._record_ci_failure(bound, err_text)
                    synced, sync_findings = self._sync_with_origin_base(tid, worktree, merge_base)
                    if synced:
                        done.clear()
                        self._merge_ok.pop(tid, None)
                        self._merge_notes.pop(tid, None)
                        continue
                    self._merge_failed(job, sync_findings)
                    break
                if (
                    _is_transient_merge_infra_error(err_text)
                    and merge_attempt < len(backoffs)
                    and self._stopping not in ("quit", "kill", "standdown")
                ):
                    self._handovers.pop(tid, None)
                    delay = backoffs[merge_attempt]
                    first_line = next((ln.strip() for ln in err_text.splitlines() if ln.strip()), err_text)
                    self.store.log(
                        "lane",
                        f"{tid}: transient merge infra error (retry {merge_attempt + 1}/{len(backoffs)} "
                        f"in {delay:.0f}s): {first_line[:200]}",
                        task=tid,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    if self._stopping in ("quit", "kill", "standdown"):     # no second handover: the restart does it
                        return False
                    continue
                bound = self._handovers.pop(tid, None)
                cut = self._ci_query_was_cut(tid, err_text)
                if cut and self._stopping in ("quit", "kill", "standdown"):
                    return False
                if not cut and bound is not None and (self.tracking.get_task(tid) or {}).get("state") != "merged":
                    self._record_ci_failure(bound, err_text)
                err_lines = [ln for ln in err_text.splitlines() if ln.strip()] or [err_text]
                self._merge_failed(job, err_lines)
                break
        return self._merge_ok.pop(tid, False)

    def _ci_query_was_cut(self, tid: str, text: str) -> bool:
        """True when a stop or a signal ended a CI command, and `text` holds no result of CI.

        The open CI record then stays, and the restart waits for the same head. A record that became `failed` here
        cost the task its CI run (2027-01-02: D06-B6b, W03-FX10 and I02-FX1)."""
        stopped = self._stopping in ("quit", "kill", "standdown")
        if not (stopped or ci_mod.ended_by_signal(text)) or _CI_RESULT_RE.search(text) or _is_git_merge_conflict_error(text):
            return False
        self.store.log("ci", f"{tid}: a stop, a signal or a failed fetch cut the CI command; this is no CI result: {text[:200]}", task=tid)
        return True

    def _record_ci_failure(self, handover: ci_mod.HandoverResult, detail: str) -> None:
        """Close the bound queued record without changing a verified terminal record."""
        tid = handover.task
        rows = self.tracking.pending_ci(tid)
        wanted = next((row for row in rows if row["head_sha"] == handover.head_sha
                      and row["pr_number"] == handover.pr_number), None)
        reply = {"type": "data", "text": detail, "job": handover.reply.get("job"),
                 "bound": handover.reply.get("bound")}
        self.tracking.record_ci(tid, pr_number=handover.pr_number, head_sha=handover.head_sha,
                                base_commit=handover.base_commit, state="failed", service_reply=reply)
        if wanted is not None:
            self._handovers.pop(tid, None)

    def _finish_verified_merge(self, job: MergeJob, handover: ci_mod.HandoverResult, squash: str) -> bool:
        """Release the exact branch before moving the local base to its CI squash."""
        tid = job.task
        result = self.tracking.get_task(tid)
        if self.store.read(f"/plan/tasks/{tid}/status") == "merged":
            self._merge_ok[tid] = True
            if tid in self._merge_done:
                self._merge_done[tid].set()
            return True
        if (result or {}).get("state") != "merged":
            raise ci_mod.CIAdapterError("verified task state changed before cleanup")
        live = any(row["task_id"] == tid and row["released_at"] is None
                   for row in self.tracking.fleet()["leases"])
        if live:
            try:
                self.tracking.release(tid, reason="merged", repository=self.repo)
            except Exception as error:
                self._handovers[tid] = handover
                self.store.log("lease", f"{tid}: verified CI cannot release its worktree: {error}", task=tid)
                self._merge_notes[tid] = [str(error)]
                self._task_update(tid, status="merging", lease_state="held", release_error=str(error))
                return False
        base = job.target_branch or self.branch
        current = wt.head(self.repo, base)
        if not current:
            raise ci_mod.CIAdapterError(f"base {base} has no commit")
        already_in_base = wt.is_ancestor(self.repo, squash, current)
        if not already_in_base:
            if live and not wt.is_ancestor(self.repo, handover.base_commit, current):
                raise ci_mod.CIAdapterError(f"base {base} diverged before task lease release")
            if live and current != handover.base_commit and not wt.is_ancestor(self.repo, current, squash):
                raise ci_mod.CIAdapterError(f"base {base} changed after CI verification; submit a fresh exact head")
            if current != squash and not wt.fast_forward_main(self.repo, squash, current, branch=base):
                raise ci_mod.CIAdapterError(f"base {base} changed before CI squash synchronization")
        self._handovers.pop(tid, None)
        self._merged(job, squash)
        return True

    def _merged(self, job: MergeJob, sha: str) -> None:
        cur_task = self.store.read(f"/plan/tasks/{job.task}")
        cur_doc = cur_task if isinstance(cur_task, Mapping) else {}
        if self._merge_ok.get(job.task) and cur_doc.get("commit") == sha:
            if job.task in self._merge_done:
                self._merge_done[job.task].set()
            return
        clear_open = (
            {"open_review_findings": {}}
            if _has_open_review_findings(cur_doc.get("open_review_findings"))
            else {}
        )
        self._task_update(job.task, status="merged", commit=sha, **clear_open)
        patch_file = job.worktree / ".jbi" / "architecture.patch.json"
        try:
            patch = json.loads(patch_file.read_text()) if wt.inside(job.worktree, patch_file) else None
        except (OSError, ValueError):
            patch = None
        self.hooks.task_merged(job.task, sha, patch)
        self._merge_ok[job.task] = True
        if job.task in self._merge_done:
            self._merge_done[job.task].set()
        self._emit_task_terminal_metrics(job.task, "merged")
        self._drop_merged_refs(job.task)
        self._progress()
        self.wake()

    def _drop_merged_refs(self, tid: str) -> None:
        """Remove the parked and saved refs of a merged task. A failure never undoes the merge."""
        try:
            dropped = gc_mod.drop_merged_task_refs(self.repo, tid, self.run_dir.parent, self.run_dir)
        except Exception as error:
            self.store.log("lease", f"{tid}: merged refs cleanup warning: {error}", task=tid)
            return
        if dropped:
            self.store.log("lease", f"{tid}: removed {len(dropped)} parked or saved refs after the merge", task=tid)

    def _emit_task_terminal_metrics(self, tid: str, outcome: str) -> None:
        """Fire deterministic (+ optional post-completion LLM) metrics dossier trigger for `tid`."""
        try:
            task_doc = self.store.read(f"/plan/tasks/{tid}") or {"id": tid, "status": outcome}
            fleet = self.tracking.fleet()
            dispatches = [d for d in (fleet.get("dispatches") or ()) if d.get("task_id") == tid]
            leases = [l for l in (fleet.get("leases") or ()) if l.get("task_id") == tid]
            ci_rows = [c for c in (fleet.get("ci_submissions") or ()) if c.get("task_id") == tid]
            self.metrics.on_task_terminal(
                tid, outcome, task_doc,
                fleet_dispatches=dispatches, fleet_leases=leases, fleet_ci=ci_rows,
            )
        except Exception:
            pass

    def _merge_failed(self, job: MergeJob, notes: list[str]) -> None:
        enriched = list(notes)
        joined = "\n".join(enriched)
        if ci_mod._count_failure_lines(joined) < 10:
            seen = set(enriched)
            for extra in ci_mod.extract_evidence_failures_from_text(joined, max_lines=25):
                if extra not in seen:
                    seen.add(extra)
                    enriched.append(extra)
                    if len(enriched) >= 100:
                        break
        self._merge_ok[job.task] = False
        self._merge_notes[job.task] = enriched
        self.store.log("lane", f"{job.task} failed in a lane: {enriched[0] if enriched else ''}", task=job.task)
        if job.task in self._merge_done:
            self._merge_done[job.task].set()

    def _notice_ends_wait(self, tid: str, doc: Mapping, notice: dict) -> bool:
        """A notice of CI for a withdrawn pull request ends the wait of the task, but never an ordered pause.

        A red one goes to the implementer. A void or a blocked one goes to the merge step. `green` and `merged` do
        not belong here: the caller must confirm the merge (a new handover opened a second pull request)."""
        verdict = str(notice.get("verdict") or "red")
        if verdict in ("green", "merged") or doc.get("status") not in ("request", "paused"):
            return False
        mark = self._withdrawal(tid, doc)
        if not mark or notice.get("head_sha") not in (None, "", mark["head"], doc.get("commit")):
            return False
        values: dict[str, Any] = {"ci_withdrawn": None, "ci_resubmit": doc.get("commit")}
        if verdict == "red":
            notes = ci_mod.format_failure_findings(notice)
            values = {"findings": [*notes, *(f for f in doc.get("findings") or [] if f not in notes)][:100],
                      "resume_after": None, "stage": None}
            self._evict_work(tid, doc.get("commit"))
        self._task_update(tid, **values, **({"status": "ready"} if doc.get("status") == "request" else {}))
        self.store.log("ci", f"{tid}: a notice of CI ({verdict}) ended the wait of the withdrawn pull request", task=tid)
        self.wake()
        return True

    def ci_notice(self, tid: str, notice: dict) -> None:
        self._merge_done.setdefault(tid, threading.Event())
        self._merge_ok.pop(tid, None)
        release_after = False
        # A notice cannot bypass the current-base handover lock of a concurrent poll.
        with self._handover_lock, self._ci_lock:
            existing = self.tracking.get_task(tid)
            cur_task = self.store.read(f"/plan/tasks/{tid}")
            cur_doc = cur_task if isinstance(cur_task, Mapping) else {}
            if cur_doc.get("status") == "merged" or (existing and existing.get("state") == "merged"):
                if cur_doc.get("status") != "merged":
                    merges = [m for m in self.tracking.fleet()["merges"] if m["task_id"] == tid]
                    squash_sha = merges[-1]["squash_sha"] if merges else (
                        notice.get("merge_sha") or (existing or {}).get("head_commit") or "")
                    stages = dict(cur_doc.get("stages") or {})
                    stages.setdefault("merge", {"status": "passed", "detail": f"merged {squash_sha[:12]}", "model": None})
                    merged_ch = (Changes()
                                 .set("plan", "tasks", tid, "status", "merged")
                                 .set("plan", "tasks", tid, "commit", squash_sha)
                                 .set("plan", "tasks", tid, "stages", stages)
                                 .set("plan", "tasks", tid, "findings", []))
                    if _has_open_review_findings(cur_doc.get("open_review_findings")):
                        merged_ch.set("plan", "tasks", tid, "open_review_findings", {})
                    self.store.commit("task.merged", merged_ch, {"task": tid})
                    self._progress()
                self._merge_ok[tid] = True
                self._merge_done[tid].set()
                return
            if self._notice_ends_wait(tid, cur_doc, notice):
                return
            job = MergeJob(tid, f"jbi/{tid}", self.store.read("/config/rigor") or "high",
                           self.run_dir / "worktrees" / tid)
            handover = self._handovers.get(tid)
            if handover is None and (notice.get("job") or notice.get("job_id")):
                wanted = str(notice.get("job") or notice.get("job_id"))
                rows = [row for row in self.tracking.fleet()["ci_submissions"]
                        if row["task_id"] == tid and row["service_reply"].get("job") == wanted]
                if rows:
                    row = next((r for r in reversed(rows) if r["head_sha"] == notice.get("head_sha")), rows[-1])
                    handover = ci_mod.HandoverResult(
                        task=tid, branch=f"jbi/{tid}", pr_number=row["pr_number"],
                        head_sha=row["head_sha"], reply=row["service_reply"], base_commit=row["base_commit"])
                    self._handovers[tid] = handover
            if handover is None and hasattr(self.tracking, "pending_ci"):
                rows = self.tracking.pending_ci(tid)
                if rows:
                    row = rows[-1]
                    handover = ci_mod.HandoverResult(
                        task=tid, branch=f"jbi/{tid}", pr_number=row["pr_number"],
                        head_sha=row["head_sha"], reply=row["service_reply"], base_commit=row["base_commit"])
                    self._handovers[tid] = handover
            if handover is None:
                self._merge_failed(job, ["No bound CI handover exists. Read the direct job record."])
                return
            try:
                evidence = self.ci_adapter.confirm_merge(
                    self.repo, handover,
                    job=str(notice.get("job_id") or notice.get("job") or "") or None,
                    tracking=self.tracking,
                )
            except ci_mod.CIAdapterError as error:
                notes = ci_mod.format_failure_findings(notice)
                if ci_mod._count_failure_lines("\n".join(notes)) < 10:
                    seen = set(notes)
                    for extra in str(error).splitlines():
                        stripped = extra.rstrip()
                        if stripped and stripped not in seen and ci_mod._is_ci_failure_line(stripped):
                            seen.add(stripped)
                            notes.append(stripped)
                            if len(notes) >= 100:
                                break
                # Close the handover as the merge thread does on its own red result. A handover that
                # stays here keeps `_release_paused_lease` from freeing the files of a stopped task
                # (2026-12-29: I05-B4c2 was `ready`, held 65 paths for 9 hours, and blocked two tasks).
                bound = self._handovers.pop(tid, None)
                known = self.tracking.get_task(tid)
                # A red, void or blocked notice is a result itself. A green one is not proven yet, so its record stays open.
                cut = notice.get("verdict") in ("green", "merged") and self._ci_query_was_cut(tid, str(error))
                if not cut:
                    if bound is not None and known is not None and known.get("state") != "merged":
                        self._record_ci_failure(bound, "\n".join(notes))
                    self._merge_failed(job, notes)
                # A stopped task has no merge step that waits, and its diagnosis reads the findings only
                # (2026-12-25: I04-B5d got a red result three minutes after a void one stopped it).
                doc = self.store.read(f"/plan/tasks/{tid}") or {}
                if not cut and (doc.get("diagnosis") or {}).get("due"):
                    fresh = self._merge_notes.get(tid) or notes
                    old = [f for f in doc.get("findings") or [] if f not in fresh]
                    self._task_update(tid, findings=[*fresh, *old][:100])
                if bound is not None and doc.get("paused_from") == "merging":
                    self._task_update(tid, paused_from=None)
                release_after = True
            else:
                self._finish_verified_merge(job, handover, evidence["squash_sha"])
        if release_after:
            self._release_paused_lease(tid)

    def _block_dependents(self, skipped: str) -> None:
        plan = self.store.read("/plan")
        changes = Changes()
        for tid in plan.get("order", []):
            task = plan["tasks"][tid]
            if skipped in task.get("deps", []) and task["status"] in ("blocked", "ready"):
                self._end_retry_claim(tid)
                changes.set("plan", "tasks", tid, "status", "blocked")
                changes.set("plan", "tasks", tid, "blocked_reason", f"dependency {skipped} was skipped")
        if changes:
            self.store.commit("task.status", changes, {"task": skipped})

    def _progress(self) -> None:
        plan = self.store.read("/plan")
        for number, wave in enumerate(plan["waves"], start=1):
            if number not in self._waves_done and all(plan["tasks"][t]["status"] == "merged" for t in wave):
                self._waves_done.add(number)
                self.hooks.wave_completed(number)
        # A task's status turns "merged" inside the lane callback, before the task
        # thread commits the merge stage record. Firing all_merged on status alone
        # lets a reader see a merged task with no merge stage. Require the record.
        if not self._all_merged and all(
                t["status"] == "merged" and "merge" in (t.get("stages") or {})
                for t in plan["tasks"].values()):
            self._all_merged = True
            self.hooks.all_merged()

    # ---- user requests and control ---------------------------------------------------

    def _open_request(self, tid: str, attempts: int, findings: list[str], reason: str = "") -> None:
        """Ask the operator about a task whose work fails again and again (audit R6).

        The body names the finding that repeats. A bare retry is no option: it gave a new request in 74%
        of the cases, so the choices change something."""
        if self._diagnosis_due(tid, reason or f"{attempts} failed attempts", findings):
            return
        history = (self.store.read(f"/plan/tasks/{tid}") or {}).get("attempt_history") or []
        signatures = Counter((h.get("stage"), h["failure_sig"]) for h in history if h.get("failure_sig"))
        (stage, signature), count = signatures.most_common(1)[0] if signatures else ((None, ""), 0)
        last = next((h.get("findings") or [] for h in reversed(history) if h.get("failure_sig") == signature), [])
        shown = next((line for line in last if not re.fullmatch(r"\s*(?:exit -?\d+)?\s*", line)), signature)
        repeated = f"Repeating finding ({count} times at {stage}): {shown}" if count > 1 else "No finding repeats."
        reason = reason or f"{attempts} failed attempts"
        total = int((self.store.read(f"/plan/tasks/{tid}") or {}).get("diagnoses_total") or 0)
        spent = [f"{total} diagnoses did not close this task. Split it, or change its specification."
                 ] if total >= rigor.DIAGNOSIS_LIFETIME_MAX else []
        body = [f"Reason: {reason}", *spent, repeated, *findings[:10], *DEFECT_CHOICES.values()]
        self._post_request(tid, f"r-{tid}-{attempts}", f"{tid} failed {attempts} times", "\n".join(body),
                           kind="defect", reason=reason, options=[*DEFECT_CHOICES, "skip", "pause"])
        self._release_paused_lease(tid)

    def _open_ownership_gap_request(
        self, tid: str, stage_name: str, attempts: int, gap_lines: list[str], findings: list[str],
        files: Iterable[str] = (),
    ) -> None:
        files = list(files)
        if self._diagnosis_due(tid, f"ownership gap at {stage_name}", [*gap_lines, *files, *findings][:100]):
            return
        rid = f"r-{tid}-ownership-{attempts}"
        self.store.commit("request.opened", Changes().set("requests", rid, {
            "title": f"{tid} blocked by ownership gap at {stage_name}",
            "body": "\n".join([*gap_lines[:10], *files[:20]]),
            "options": ["retry", "skip", "pause"],
            "status": "open",
            "owner": "runtime",
            "task": tid,
            "kind": "ownership_gap",
            "reason": gap_lines[0][:300],
        }), {"request": rid, "task": tid})
        self.store.log("ownership_gap", f"{tid}: {gap_lines[0][:240]}", task=tid)
        self._task_update(tid, status="request", hold="ownership_gap", findings=findings, resume_after=None)
        self._end_idle_task_services(tid)
        self._release_paused_lease(tid)

    def answer(self, request_id: str, answer: str) -> None:
        tid = self.store.read(f"/requests/{request_id}/task")
        if self.store.read(f"/requests/{request_id}/kind") == "refused_lanes":
            if (answer or "").strip().lower() == "retry":
                self.cooldowns.clear(self.store.read(f"/requests/{request_id}/lanes") or [])
                self._persist_cooldowns()
                self.wake()
            return
        if tid:
            raw = (answer or "").strip()
            sender = self.store.read(f"/requests/{request_id}/answered_by")
            by = {"sender": sender} if isinstance(sender, str) else {}
            if self.store.read(f"/requests/{request_id}/kind") == "needs-input":
                if raw == "skip":
                    self.control(tid, "skip")
                elif (slow := self._change_park(tid, "answer")) is not None:
                    slow()
                    self.wake()
                return
            if raw.lower().startswith("grant-services:") and self.services_config is not None:
                req_names = [s.strip() for s in re.split(r"[,\s]+", raw.split(":", 1)[1]) if s.strip()]
                valid = [s for s in req_names if s in self.services_config.services]
                held = list((self.store.read(f"/plan/tasks/{tid}") or {}).get("services") or [])
                valid = self._grantable_services(tid, held, valid)
                if valid:
                    cur_svcs = list((self.store.read(f"/plan/tasks/{tid}") or {}).get("services") or [])
                    merged = list(dict.fromkeys([*cur_svcs, *valid]))
                    self._task_update(tid, services=merged)
                    self.store.log("services", f"{tid}: operator granted services: {', '.join(valid)}", task=tid)
                self.control(tid, "retry")
                return
            if raw in ("split", "change spec"):
                self._task_update(tid, waits_for=raw)
                self.store.log("request", DEFECT_CHOICES[raw], task=tid)
                self.control(tid, "pause", reason=f"answer to {request_id}: {raw}", **by)
                return
            action = {"skip": "skip", "pause": "pause", "resume": "resume", "retry": "retry"}.get(answer)
            if action is None and raw:
                existing = list((self.store.read(f"/plan/tasks/{tid}") or {}).get("findings") or [])
                self._task_update(tid, findings=[f"Operator guidance: {raw}", *existing][:25])
            if action == "pause":
                self.control(tid, "pause", reason=f"answer to {request_id}: pause", **by)
                return
            self.control(tid, action or "retry")

    def update_task_owns(self, task_id: str, owns: list[str]) -> list[str]:
        """Update `task_id`'s owned paths in `fleet.db` under `_lock` and return the stored list."""
        from . import tracking as tracking_mod
        normalized = tracking_mod.normalize_owns(owns)
        lock = getattr(self, "_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            if self.tracking.get_task(task_id) is not None:
                return self.tracking.update_task_owns(task_id, normalized, additive=self._additive_paths())["owns"]
            return normalized

    def send_message(self, target: str, text: str, all_sessions: bool = False) -> None:
        """Send to a live agent by its session name or its task id, or to every live agent.

        Raises ValueError when no live agent can read it. Only an implementer of the Claude CLI keeps its
        input open; any other agent gets the message when the next session of its task starts."""
        everyone = all_sessions or target == "all"
        live = {s.task: s for s in self._live_sessions() if everyone or target in (s.sid, s.task)}
        leases = {row["task_id"]: row["session_id"] for row in self.tracking.fleet()["leases"]
                  if row["released_at"] is None and row["task_id"] in live}
        if not leases:
            raise ValueError(f"no live agent for {target}. Use task.amend for the next attempt of a task")
        for tid, session_id in leases.items():
            for message in self.tracking.send(session_id, text, sender="operator"):
                self.tracking.message_receipt(message["id"], "sent", "recorded for the agent")
            self.store.log("message", f"Message accepted for {tid} ({live[tid].role})", target=tid)

    def tell_implementer(self, tid: str, text: str) -> bool:
        """Send one message to the live implementer of a task. False when no implementer works on it."""
        if not any(s.task == tid and s.role == "implement" for s in self._live_sessions()):
            return False
        try:
            self.send_message(tid, text)
        except ValueError:
            return False
        return True


    def _refresh_review_lanes_for_task(self, task_doc: dict) -> None:
        """Clear review-role cooldowns and re-probe failed review providers for manual retry."""
        state = self.store.snapshot()[1]
        cfg = state.get("config") or {}
        level, _ = rigor.effective(task_doc, cfg)
        entries: list[dict] = []
        for st in self._review_stages_for_task(task_doc, level):
            for entry in models.cascade_for_role(state, st.role, stage=st.name) or ():
                if isinstance(entry, dict) and entry not in entries:
                    entries.append(entry)
        if entries:
            self.on_cascade_updated(entries, clear_cooldowns=True)

    def pause_all(self, *, force: bool = False) -> list[str]:
        """Pause the run immediately.

        By default (`force=False`), stops dispatching new work and suspends live child agent
        process groups with SIGSTOP so in-flight work is frozen without killing sessions.
        With `force=True`, interrupts active sessions (SIGINT/SIGTERM) and commits WIP.
        """
        self._operator_paused = True
        with self._lock:
            tasks = (self.store.read("/plan/tasks") or {})
            for tid in tasks:
                self._end_retry_claim(tid)
            live_threads = {tid: th for tid, th in self._running.items() if th.is_alive()}
            active_tids = sorted({
                *live_threads.keys(),
                *(
                    tid for tid, td in tasks.items()
                    if isinstance(td, dict) and td.get("status") in ("running", "verifying", "queued")
                ),
            })
            prior_by_tid = {tid: (tasks.get(tid) or {}).get("status") for tid in active_tids}
        if not force:
            suspended_pids: list[int] = []
            suspended_pgids: list[int] = []
            seen_targets: set[tuple[int, bool]] = set()
            for session in self._live_sessions():
                self._record(session)
                with self._lock:
                    ident = dict(self.identities.get(session.sid, {}))
                pid = session.status.get("pid")
                shim = session.status.get("shim_pid")
                if pid in ident and (pid, True) not in seen_targets:
                    self._verified_signal(pid, ident[pid], signal.SIGSTOP, group=True)
                    seen_targets.add((pid, True))
                    suspended_pgids.append(pid)
                    with self._lock:
                        self._suspended_targets.append((pid, ident[pid], True))
                if shim in ident and shim != pid and (shim, False) not in seen_targets:
                    self._verified_signal(shim, ident[shim], signal.SIGSTOP, group=False)
                    seen_targets.add((shim, False))
                    suspended_pids.append(shim)
                    with self._lock:
                        self._suspended_targets.append((shim, ident[shim], False))
                if session.direct is not None and session.direct.poll() is None:
                    dpid = session.direct.pid
                    if dpid and dpid not in (os.getpid(), os.getpgrp()) and (dpid, True) not in seen_targets:
                        start = process_start(dpid)
                        if start:
                            self._verified_signal(dpid, start, signal.SIGSTOP, group=True)
                            seen_targets.add((dpid, True))
                            suspended_pgids.append(dpid)
                            with self._lock:
                                self._suspended_targets.append((dpid, start, True))
            with self.groups._lock:
                live_pgids = sorted(self.groups._live)
            self.groups.signal_all(signal.SIGSTOP)
            for pgid in live_pgids:
                if pgid not in (os.getpid(), os.getpgrp()) and pgid not in suspended_pgids:
                    suspended_pgids.append(pgid)
            with self._lock:
                self.store.commit(
                    "run.config",
                    Changes().set("run", "operator_pause", {
                        "paused": True,
                        "mode": "soft",
                        "since": now(),
                        "paused_tasks": active_tids,
                        "suspended_pids": sorted(set(suspended_pids)),
                        "suspended_pgids": sorted(set(suspended_pgids)),
                    }),
                    {"paused_tasks": active_tids, "mode": "soft"},
                )
            return active_tids

        with self._lock:
            self._paused_interrupting.update(active_tids)
            self.store.commit(
                "run.config",
                Changes().set("run", "operator_pause", {
                    "paused": True,
                    "mode": "hard",
                    "since": now(),
                    "paused_tasks": active_tids,
                }),
                {"paused_tasks": active_tids, "mode": "hard"},
            )
        self._signal_sessions(signal.SIGINT, groups_too=False)
        self._wait_sessions(1.0)
        if self._live_sessions():
            self._signal_sessions(signal.SIGTERM, groups_too=True)
            self._wait_sessions(3.0)
        deadline = time.monotonic() + 6.0
        for th in live_threads.values():
            rem = max(0.05, deadline - time.monotonic())
            th.join(timeout=rem)
        paused: list[str] = []
        with self._lock:
            for tid in active_tids:
                cur = self.store.read(f"/plan/tasks/{tid}/status")
                if cur in ("merged", "awaiting_review", "skipped"):
                    continue
                if cur == "paused" and self.store.read(f"/plan/tasks/{tid}/paused_by") not in (None, "run_pause"):
                    continue
                worktree = self.run_dir / "worktrees" / tid
                if (worktree / ".git").exists():
                    t_meta = self.tracking.get_task(tid) or (self.store.read(f"/plan/tasks/{tid}") or {})
                    owns = t_meta.get("owns") or []
                    reads = self.store.read(f"/plan/tasks/{tid}/reads") or []
                    unsafe = _unowned_or_read_only(wt.dirty_paths(worktree), owns, reads)
                    if not unsafe:
                        try:
                            sha = wt.commit_all(worktree, f"{tid}: work in progress (operator pause)") or wt.head(worktree, "HEAD")
                            if sha:
                                self._task_update(tid, commit=sha)
                                self.tracking.record_commit(tid, sha)
                        except wt.GitError:
                            pass
                prior = prior_by_tid.get(tid) or cur
                self._task_update(tid, status="paused", paused_by="run_pause", paused_from=prior)
                paused.append(tid)
            self._paused_interrupting.difference_update(active_tids)
        for tid in paused:                      # after the lock: a service stop can take seconds
            self._release_paused_lease(tid)
            self._end_idle_task_services(tid)
        return active_tids

    def resume_all(self, *, include_user: bool = False) -> list[str]:
        """Clear operator pause, send SIGCONT to suspended groups, and resume paused tasks."""
        resumed: list[str] = []
        with self._lock:
            targets = list(self._suspended_targets)
            self._suspended_targets.clear()
            self._operator_paused = False
            self._paused_interrupting.clear()
            self.store.commit("run.config", Changes().set("run", "operator_pause", None), {})
            tasks = (self.store.read("/plan/tasks") or {})
            allowed_sources = ("run_pause", "user") if include_user else ("run_pause",)
            pauses = {tid: self._pause_of(tasks[tid] or {}) for tid in sorted(tasks)}
        for tid, pause in pauses.items():       # `control` decides again under the lock; its slow work runs after the lock
            if pause[0] != "paused" or pause[1] not in allowed_sources:
                continue
            try:
                if self.control(tid, "resume", only=pause):
                    resumed.append(tid)
            except ProtocolError as refusal:            # one parked task must not stop the resume of the others
                self.store.log("task", str(refusal), task=tid)
        for pid, start, is_group in targets:
            self._verified_signal(pid, start, signal.SIGCONT, group=is_group)
        self.groups.signal_all(signal.SIGCONT)
        self.wake()
        return resumed

    def control(self, task: str, action: str, *, stop: bool = False, sender: str | None = None, reason: str = "",
                resume_after: str | None = None, only: tuple | None = None) -> bool | None:
        """Do one command of a person or of the run. With `only`, tell if the pause that it names was still there.

        A pause with `stop` also ends the live session of the task."""
        self.__dict__.setdefault("_gate_wait_logs", {}).pop(task, None)
        values: Callable[[dict], dict] = lambda _task: {}
        if action == "pause":
            # `paused_by` keeps a user pause across a restart (F3); `paused_from` keeps the
            # lease of a task that was merging (F2).
            record = {"sender": sender, "reason": reason or None, "at": now(), "seq": self.store.seq}   # two pauses in one ms differ
            values = lambda doc: {"gate_wait": None, "pause_record": record,
                                  **({"paused_from": self._stop_session(task, doc)} if stop else {})}
        elif action == "skip":
            values = lambda _task: {"awaiting_review_commit": None, "awaiting_review_since": None, "gate_wait": None}
        elif action == "resume":
            values = lambda _task: {"resume_after": resume_after} if resume_after else {}
        else:
            # Resume continues from the stage after the last completed one, with the same attempts. A released lease is
            # taken again the normal way. A task whose in-run dependencies are not yet merged returns to "blocked".
            action, doc = "retry", self.store.read(f"/plan/tasks/{task}") or {}
            if doc.get("status") == "awaiting_review":
                self._refresh_review_lanes_for_task(doc)
            values = lambda doc: self._retry_values(task, doc)
        red, doc = None, self.store.read(f"/plan/tasks/{task}") or {}
        if action in ("resume", "retry") and only is None and doc.get("pr_number"):    # `only`: the run resumes, no order for this task
            red = self._red_of_withdrawn(task, doc) if action == "retry" else None
            base, order = values, self._order_for_ci(task, doc, red)
            values = lambda doc: {**base(doc), **order}
        if red:                                 # a cached implement gives the same commit back; the task can start at once
            self._evict_work(task, doc.get("commit"))
        slow = self._change_park(task, action, values=values, only=only)
        if slow is not None:
            slow()
        self.wake()
        return None if only is None else slow is not None

    def _evict_work(self, tid: str, head: str | None) -> None:
        """Drop each cached implement result that leads to `head`. A sync can be on top of the implementer's commit."""
        commits = wt.git(self.repo, "log", "--first-parent", "--ignore-missing", "--format=%H", str(head),
                         f"^origin/{self._sync_base_branch()}", check=False).split() if head else []
        for commit in dict.fromkeys([*([head] if head else []), *commits]):
            self._task_cache.evict_commit(tid, commit)

    def _red_of_withdrawn(self, tid: str, doc: dict) -> str | None:
        """The red result of CI for the present work of a withdrawn pull request, or None.

        The retry can come before the merge step saw the withdrawal, so CI answers when no mark is there."""
        mark = self._withdrawal(tid, doc)
        rows = [r for r in self.tracking.fleet()["ci_submissions"] if r["task_id"] == tid
                and r["head_sha"] in (doc.get("commit"), mark.get("head"))]
        if not rows or not mark and self._ci_place(rows[-1]["pr_number"]) is not None:
            return None
        reds = (self.ci_adapter.red_run(rows[-1]["pr_number"], head, rows[0]["created_at"])
                for head in dict.fromkeys(r["head_sha"] for r in reversed(rows)))
        return next(filter(None, reds), None)

    def _order_for_ci(self, tid: str, doc: dict, red: str | None) -> dict:
        """What a resume or a retry of a person says about the pull request that CI does not hold now."""
        mark, head = self._withdrawal(tid, doc), doc.get("commit")
        if red:                                 # with the mark, only new code goes to CI
            notes = red.splitlines()
            return {"ci_withdrawn": mark or {"pr_number": doc.get("pr_number"), "head": head, "at": now()}, "ci_resubmit": None,
                    "findings": [*notes, *(f for f in doc.get("findings") or [] if f not in notes)][:100]}
        if not mark and self._ci_place(doc.get("pr_number")) is not None:
            return {}                           # CI holds it, so a later withdrawal must still count
        return {"ci_withdrawn": None, "ci_resubmit": head or True}

    def _retry_values(self, tid: str, task: dict) -> dict:
        """What a retry sets back. Attempts and attempt_history stay for escalation."""
        attempts = int(task.get("attempts", 0) or 0)
        values = dict(stage_stall_count=0, retry_attempts_anchor=attempts,
                      retry_dispatches_anchor=self._raw_llm_dispatch_count(tid, task), review_rounds=0, infra_faults=0,
                      infra_retry_at=None, waits_for=None, waiting_reason=None)
        if task.get("status") == "awaiting_review":
            return values
        # Back to implement: frontier escalation and the conflict resolver start again too.
        attempts_cache = getattr(self, "_conflict_resolver_attempts", None)
        if isinstance(attempts_cache, dict):
            for key in [k for k in attempts_cache if k[0] == tid]:
                attempts_cache.pop(key, None)
        return {**values, "stage": None, "resume_after": None, "awaiting_review_commit": None, "awaiting_review_since": None,
                "frontier_escalation_count": 0, "frontier_escalate": False, "frontier_escalation_stage": None,
                "conflict_resolver_attempts": {},
                "diagnosis": None}          # an answer of a person opens a new set of diagnoses

    def _stop_session(self, task: str, doc: dict) -> str | None:
        """Mark the live session of a paused task to end. The caller holds the run lock. Return the status before the pause."""
        prior = doc.get("status")
        if prior == "paused":                   # a pause with no stop came first
            prior = doc.get("paused_from") or prior
        thread = self._running.get(task)
        if thread is not None and thread.is_alive():
            # A merge and a CI handover go on, and they keep the lease. The pause itself changes the fleet state.
            goes_on = (prior in ("merging", "queued") or task in self._in_merge
                       or task in self._handovers and task not in self._lane_keys
                       or (self.tracking.get_task(task) or {}).get("state") == "merging"
                       and bool(self.tracking.pending_ci(task)))
            if not goes_on:
                self._pause_stops.add(task)     # its thread keeps the work and frees the lease: `_end_pause_stop`
            self.store.log("task", f"{task}: paused; " + ("a merge or a CI handover is not stopped" if goes_on
                                                          else "its live session ends now"), task=task)
        return prior

    def _end_idle_task_services(self, tid: str) -> None:
        """Stop the services of a task that has no live session thread. A live thread stops
        them itself when its current stage ends (`_run_task` finally)."""
        thread = self._running.get(tid)
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            return
        self._end_task_services(tid)

    def _log_kept_lease(self, tid: str, status: str, reason: str) -> None:
        """Log once per unchanged reason why an idle-status task keeps its live lease."""
        logged = getattr(self, "_lease_keep_logged", None)
        if logged is None:
            logged = self._lease_keep_logged = {}
        key = f"{status}:{reason}"
        if logged.get(tid) != key:
            logged[tid] = key
            self.store.log("lease", f"{tid}: {status}, lease kept ({reason})", task=tid)

    def _release_paused_lease(self, tid: str, *, include_skipped: bool = False, model_wait: bool = False,
                              gate_wait: bool = False, log: bool = True) -> bool:
        """Release the live lease of a task with no running session: paused, request, ready,
        model wait, or GATE wait.

        A paused, request, or ready task with no live session blocks every sibling that needs one of
        its paths (2026-11-30: W02-B4, R01-B4a; 2026-12-29: I05-B4c2). A task with a live session
        thread or running session keeps its lease; the thread calls this again when it ends. A task
        paused from merging, or holding a live CI handover or pending CI job, keeps its lease. A
        dirty worktree keeps its lease, and so does a task in a short retry wait. Each kept lease logs its reason in one line. With
        `gate_wait`, a ready task that gives its lease up for GATE capacity writes no "released"
        line when `log` is false (the caller writes its own). Return True when a lease was released."""
        with self._lock:
            task = self.store.read(f"/plan/tasks/{tid}") or {}
            status = task.get("status")
            if gate_wait:
                allowed = ("ready",)
            elif model_wait:
                allowed = ("waiting-model",)
            elif include_skipped:
                allowed = ("paused", "request", "ready", "skipped")
            else:
                allowed = ("paused", "request", "ready")
            if status not in allowed:
                return False
            if not any(row["task_id"] == tid and row["released_at"] is None
                       for row in self.tracking.fleet()["leases"]):
                if hasattr(self, "_lease_keep_logged"):
                    self._lease_keep_logged.pop(tid, None)
                return False
            if status == "paused" and task.get("paused_from") == "merging":
                self._log_kept_lease(tid, str(status), "paused from merging")
                return False
            thread = self._running.get(tid)
            live_thread = thread is not None and thread.is_alive() and thread is not threading.current_thread()
            live_session = any(
                s.task == tid and not s.done()
                for s in (getattr(self, "sessions", None) or {}).values()
            )
            if live_thread or live_session:
                self._log_kept_lease(tid, str(status), "live session")
                return False
            if peer_coordination.keeps_files(task) and not self._stopping and not self._operator_paused:
                self._log_kept_lease(tid, str(status), f"its work was in the merge stage: at most "
                                     f"{peer_coordination.GATE_KEEPS_FILES_S / 60:.0f} minutes of the wait for GATE"
                                     if peer_coordination.gate_keeps_files_until(task) else "a retry comes soon")
                return False
            self._end_gate_claim(tid)
            if task.get("retry_keeps_files"):       # it ended, so it must not count again after a clock step
                self.store.commit("task.status", Changes().set("plan", "tasks", tid, "retry_keeps_files", None), {"task": tid})
            if tid in self._handovers:
                self._log_kept_lease(tid, str(status), "active CI handover")
                return False
            fleet_state = (self.tracking.get_task(tid) or {}).get("state")
            if fleet_state == "merged":
                self._log_kept_lease(tid, str(status), "task is merged")
                return False
            if fleet_state == "merging" and hasattr(self.tracking, "pending_ci") and self.tracking.pending_ci(tid):
                self._log_kept_lease(tid, str(status), "pending CI job")
                return False
            worktree = self.run_dir / "worktrees" / tid
            # A detached worktree is at the base, not at the work (2026-12-25: a stop at the start of
            # I05-B1d recorded the base here, and no parked branch matched it after the restart).
            head = (wt.head(worktree, "HEAD") if (worktree / ".git").exists()
                    and wt.current_branch_or_none(worktree) == f"jbi/{tid}" else None)
            try:
                if head:
                    self.tracking.record_commit(tid, head)
                self.tracking.release(tid, reason="abandon", abandon=True, repository=self.repo)
            except Exception as error:
                label = "waiting for GATE capacity: " if gate_wait else ""
                self._log_kept_lease(tid, str(status), f"{label}{error}")
                return False
            if hasattr(self, "_lease_keep_logged"):
                self._lease_keep_logged.pop(tid, None)
            if log:
                self.store.log("lease", f"{tid}: {status} with no session; lease released", task=tid)
        self.wake()
        return True
        self.wake()
        return True

    # ---- stop modes ------------------------------------------------------------------

    def stop(self, mode: str) -> None:
        """Every mode returns at once, except "kill": its SIGKILLs finish before it returns."""
        self._stopping = mode
        self.wake()
        if mode == "kill":
            self._kill_now()
        threading.Thread(target=self._stop, args=(mode,), name=f"jbi-stop-{mode}", daemon=True).start()

    def _kill_now(self) -> None:
        """SIGKILL now, no grace: every live, verified session process and command group."""
        for session in self._live_sessions():
            self._record(session)
        with self._lock:
            idents = [dict(v) for v in self.identities.values()]
        for ident in idents:
            for pid, start in ident.items():
                self._verified_signal(pid, start, signal.SIGKILL, group=True)
                self._verified_signal(pid, start, signal.SIGKILL, group=False)
        self.groups.signal_all(signal.SIGKILL)

    def _live_sessions(self) -> list[Session]:
        with self._lock:
            return [s for s in self.sessions.values() if not s.done()]

    def _signal_sessions(self, sig: int, groups_too: bool) -> None:
        for session in self._live_sessions():
            self._record(session)
            with self._lock:
                ident = dict(self.identities.get(session.sid, {}))
            shim, pid = session.status.get("shim_pid"), session.status.get("pid")
            if shim in ident:
                self._verified_signal(shim, ident[shim], sig, group=False)
            if groups_too and pid in ident:
                self._verified_signal(pid, ident[pid], sig, group=True)
        self.groups.signal_all(sig)

    def _wait_sessions(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while self._live_sessions() and time.monotonic() < deadline:
            time.sleep(0.1)

    def _stand_down_task(self, tid: str) -> None:
        """Commit, park and release one running task at stand-down. Call it under self._lock."""
        cur_status = self.store.read(f"/plan/tasks/{tid}/status")
        if cur_status in ("merged", "awaiting_review"):
            return
        worktree = self.run_dir / "worktrees" / tid
        if not any(row["task_id"] == tid and row["released_at"] is None
                   for row in self.tracking.fleet()["leases"]):
            return              # released and parked: the worktree is the detached base, not the work
        if (worktree / ".git").exists():
            task = self.tracking.get_task(tid) or {}
            # Yarn rewrites this tracked file on each install. It is never the task's work, and it made
            # the stand-down refuse to commit the real edits beside it (2026-12-24).
            wt.abort_merge(worktree, interrupted=True)      # the resolver takes its finished files back
            derived = [rel for rel in wt.dirty_paths(worktree) if rel.endswith(".yarn/install-state.gz")]
            if derived:
                wt.git(worktree, "checkout", "--", *derived, check=False)
            task_reads = self.store.read(f"/plan/tasks/{tid}/reads") or []
            unsafe = _unowned_or_read_only(wt.dirty_paths(worktree), task.get("owns") or [], task_reads, require_owns=True)
            if unsafe:
                try:
                    sha = wt.commit_owned(
                        worktree,
                        f"{tid}: work in progress (stand down)",
                        task.get("owns") or [],
                        reads=task_reads,
                    )
                    if sha:
                        self.tracking.record_commit(tid, sha)
                    wt.save_work(worktree, "stand down with unowned edits")
                except wt.GitError as error:
                    self.store.log("task", f"{tid}: uncommitted work preserved: {error}", task=tid)
                self.store.log("task", f"{tid}: unowned work preserved; stand-down commit refused: "
                               f"{', '.join(unsafe)}", task=tid)
                return
            try:
                wt.commit_all(worktree, f"{tid}: work in progress (stand down)")
            except wt.GitError as error:
                self.store.log("task", f"{tid}: uncommitted work preserved: {error}", task=tid)
        cur_status = self.store.read(f"/plan/tasks/{tid}/status")
        if cur_status in ("merged", "awaiting_review"):
            return
        self.tracking.mark_task_state(tid, "paused")
        try:
            # A stop can come while the worktree is still detached at the base, before its parked branch is
            # back. That commit is not the work: recording it lost the parked branch (2026-12-24: S03-B1c).
            head = wt.head(worktree, "HEAD") if wt.current_branch_or_none(worktree) == f"jbi/{tid}" else None
            if head:
                self.tracking.record_commit(tid, head)
            self.tracking.release(tid, reason="abandon", abandon=True, repository=self.repo)
        except Exception as error:
            self.store.log("lease", f"{tid}: uncommitted work and lease preserved: {error}", task=tid)
        cut = self.store.read(f"/plan/tasks/{tid}/conflict_resolver_open")
        if cut:
            # The process can end before the resolver thread gives its try back. Two restarts then used both
            # tries, and the task could never merge the base (2026-12-25: W05-B6c).
            tries = dict(self.store.read(f"/plan/tasks/{tid}/conflict_resolver_attempts") or {})
            tries[cut["base"]] = cut["used_before"]
            self._task_update(tid, conflict_resolver_attempts=tries, conflict_resolver_open=None)
        if cur_status not in ("request", "skipped"):        # a skip is an order: the restart must not start the task
            values: dict[str, Any] = {"status": "paused"}
            if tid in self._stage_position:
                # Without this a stop in the merge step sent an approved task to a new implementer
                # (2026-12-25: W02-FX1). Start again at acceptance: the restart merges the newest base.
                level, passed = self._stage_position[tid]
                past = passed is not None and rigor.stage_index(level, passed) >= rigor.stage_index(level, "implement")
                values["resume_after"] = "implement" if past else passed
            self._task_update(tid, **values)

    def _stop(self, mode: str) -> None:
        with self._lock:
            for tid in self.store.read("/plan/tasks") or {}:
                self._end_retry_claim(tid)          # a run that stops starts no retry
        if mode == "finish":
            for thread in list(self._running.values()):
                thread.join()
        if mode == "standdown":
            self._signal_sessions(signal.SIGINT, groups_too=False)
            self._wait_sessions(STANDDOWN_WAIT)
            for tid in list(self._running):
                # Verifier S1: the task thread's finally can release a paused lease at any time. Hold
                # the lock from the lease check to the release, so the two never interleave.
                with self._lock:
                    try:
                        self._stand_down_task(tid)
                    except Exception as error:      # one task must not end the stop of the others
                        self.store.log("task", f"{tid}: stand-down failed; its work stays in the worktree: "
                                       f"{type(error).__name__}: {error}", task=tid)
        if mode == "kill":
            self._kill_now()
        else:
            self._signal_sessions(signal.SIGTERM, groups_too=True)
            self._wait_sessions(10.0)
        live = self.services.running()
        try:
            self.services.stop_all()           # every lease stops with the run
            for tid, names in live.items():
                self.store.log("services", f"{tid}: services down: {', '.join(names)}", task=tid)
        except Exception as error:
            self.store.log("services", f"service stop on run stop failed: {error}")
        for tid in list(self._service_channels):
            self._end_task_services(tid)
        self.tmux.kill_server()
        for session in list(self.sessions.values()):
            if session.direct:
                try:
                    session.direct.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        self._stopped = True
        self.wake()
        self.hooks.stopped(mode)

    def recorded(self) -> set[int]:
        """Every pid and pgid that the run recorded, for liveness checks."""
        pids = set(self.recorded_pids) | set(self.groups.seen)
        for session in self.sessions.values():
            pids.update(v for v in (session.read().get("pid"), session.status.get("shim_pid")) if v)
        return {p for p in pids if p}


__all__ = ["Supervisor", "Tmux", "alive"]
