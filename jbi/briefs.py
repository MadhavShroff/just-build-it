"""Directive files that start each agent, and the receipt files that agents write back.

One directive is one step's system prompt. It is built in two
blocks: the COMMON block, declared once here and true of every step, and the STEP
block, which holds only what is true of that step alone. A number is
stable: an edit adds a number, it never renumbers one another directive cites.
A directive that repeats a common instruction is a defect, not a courtesy.

A directive has at most 100 lines: goal, owned paths, acceptance, rules, receipt
path. A receipt's first line is `BRIEF <task> | <sha> | PASS/FAIL`. The remaining
lines are the findings.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from claude_mux_lite.harness import full_receipt_path

from . import guards, rigor, worktrees as wt

# A task stores at most 100 findings. A cut one never gets a repair, so the next review fails on it again
# (2026-12-25: S03-B4a and S04-B3b lost attempts to findings that a brief had cut).
MAX_FINDING_LINES = 160    # kept in a brief that the size limit cuts
MAX_REVIEW_DETAIL = 16_000  # characters of one review that the next reviewer of the same stage reads
EDIT_FIRST_RULE = (
    "Start with an edit. The lines below come from sessions and reviews that read this code. Do not prove them again: "
    "for the first open item, read only the lines that you change, edit, and run its test. Then take the next item. "
    "If the code differs from a line below, follow the code and say so in the receipt.")
MAX_LINES = 100     # a longer brief loses its repository map and old findings, never a specification line
THREAT_MODEL_PATH = "docs/THREAT-MODEL.md"     # default of the run config value `threat_model`
MAX_THREAT_LINES = 120
SHARED_DIFF_MAX_CHARS = 32_000
SHARED_PREFIX_END_MARKER = "<!-- JBI-SHARED-PREFIX-END -->"
FOLDED_METHODOLOGY_CHECK = (
    " Also verify methodology compliance: confirm the built change matches the repository "
    "specification, contracts/invariants, and CI evidence; tag any finding needing unowned "
    "files as OUT_OF_SCOPE [<path>]: <reason>."
)
RECEIPT_HEAD = re.compile(r"^BRIEF\s+(\S+)\s*\|\s*(\S+)\s*\|\s*(PASS|FAIL)\s*$")

# 2026-12-31 (founder): two tasks each failed five times for a value that only a person can supply.
NEEDS_HUMAN_RULE = (
    "If the task needs a credential, a consent, an account or another act that only a person can supply, first finish "
    "all code that needs no person. Then write one line for each missing value or act, "
    "`NEEDS_HUMAN [<NAME or act>]: <what a person must do>`, in a FAIL receipt, and stop. Start the line with that word: "
    "no list mark, no quotes, no code block. Name an environment variable exactly as the task or its services write it. "
    "For each other case write one of these acts: credential, consent, attended run, other. Never invent a value, and never "
    "write a value in the receipt. JBI stores only that name or act, asks the person to read the receipt, and keeps your work. "
    "A JBI service, an unowned file or a failure of the code is not a case for this line.")

# A shared instruction is declared ONCE, at the top level, and
# carries a number. Numbers 1 to 4 are frozen; a new common instruction takes 5.
COMMON: tuple[tuple[int, str], ...] = (
    (1, "Work only inside the current directory, the task worktree."),
    (2, "Edit only the owned paths. Do not commit; the runtime commits for you."),
    (3, "Never write a secret, a token or a credential into any file."),
    (4, "End with your receipt as your final reply; the runtime saves it. Its first line decides the result."),
)

# One directive for the step alone. A stage directive wins over the
# role directive. Numbers continue the COMMON sequence and are never reused.
STAGE_DIRECTIVES: dict[str, tuple[int, str]] = {
    "test-audit": (
        5,
        "Review the tests the app produced and confirm they actually prove the behaviour, "
        "not just that they pass. Do not edit files. "
        "Tag any finding whose fix requires unowned files as OUT_OF_SCOPE [<path>]: <reason>."
    ),
    "methodology-audit": (
        6,
        "Check the built app against the governed repository test, specification and CI "
        "evidence. Do not edit files. "
        "Tag any finding whose fix requires unowned files as OUT_OF_SCOPE [<path>]: <reason>."
    ),
    "dry-run": (
        7,
        "Run an in-weight rehearsal of the app itself: take the built app and walk it through "
        "the real landing path without merging, and report whether it would work in practice and "
        "whether it meets the specification. Do not edit files."
    ),
    "method-review": (
        13,
        "Review the method, not the code. The review rounds of this task do not converge; the findings of each "
        "round are below. Compare the rounds. State the cause: the specification is unclear or contradicts itself, "
        "the task is too large, or the approach is wrong. Give the evidence. Then write the method for a new "
        "implementer who knows nothing of the earlier attempts: what to keep, what to remove, the order of the work, "
        "and how to prove each finding closed. Do not edit files. PASS in line 1 means that this review is complete."
    ),
    "diagnosis": (
        14,
        "Find why this task stopped. Do not edit files. The stop reason and the findings are below. Read the code, "
        "the diff and each log or evidence file that a finding names. Find the cause of each open failure, and do not "
        "repeat a finding that the current code already closes. Then write these lines:\n"
        "ACTION: fix | ask\n"
        "OWNS [<exact file path>]: <why the fix must change it>   (one line for each file that the task does not own)\n"
        "SERVICE [<name in .jbi/services.json>]: <why>   (one line for each service that the task needs and does not have; "
        "JBI grants it, and it replaces a service on the same port. Never ask a person for a service)\n"
        "FEATURES [<flag>,<flag>]: <why>   (feature flags that the test servers need and do not have; JBI adds them)\n"
        "GUIDANCE: <one cause, the file, the change, and the command that proves it>   (one line for each cause)\n"
        "Choose `fix` when the specification, the code and the repository rules decide the answer. Never tell the "
        "implementer to weaken, skip or delete a test, to widen a time limit without a measured cause, to bypass a "
        "gate, or to loosen an authorization, privacy or audit rule. The host merges the base branch before the next "
        "attempt. Choose `ask` only when a person must decide: product scope, legal text, spend, a secret, an "
        "outside action, two requirements that contradict each other, or a change to what an existing test expects. For "
        "a test, name the file, the lines, the clause of the plan and the new expectation. Then write one line `QUESTION [<topic>]: <the exact "
        "question>`. The topic is scope, legal, spend, outside action, requirements or test. Below it, write two to four lines "
        "`CHOICE [<short name>]: <what this choice means>`, with the choice that you recommend first. When the only open cause is a missing credential, consent or account, write "
        "`NEEDS_HUMAN [<NAME or act>]: <what a person must do>` for each one in place of the QUESTION line. An act is "
        "credential, consent, attended run or other. Never write a value. Put FAIL in line 1 then. In each other case, PASS in line 1 means that this diagnosis is complete."
    ),
}

ROLE_DIRECTIVES: dict[str, tuple[int, str]] = {
    "implement": (8, "Write the code for this task inside the owned paths. "
                     "Keep the change small and clear. "
                     "If a requirement or finding needs edits to unowned files, stop and report "
                     "OUT_OF_SCOPE [<path>]: <reason> in a FAIL receipt instead of adding workarounds. "
                     + NEEDS_HUMAN_RULE),
    "verify": (9, "Check the result against the goal and acceptance from outside. "
                  "Do not edit any file."),
    "review": (10, "Assess the diff against main for correctness, cohesion, DRY, SOLID, N+1 query/loop efficiency, "
                   "and readability. Do not edit files. JBI's acceptance stage already passed at HEAD; do not re-run the acceptance command."),
    "security": (11, "Assess the diff for injection, secrets, authentication/authorization flaws, tenant/project scoping on DB queries, "
                     "fail-closed authz guards, DTO validation, raw secret logging, and unsafe patterns. "
                     "Do not edit files. JBI's acceptance stage already passed at HEAD; do not re-run the acceptance command."),
    "bootstrap": (12, "Set up the repository only. Write no feature code."),
}


# The supervisor reads the OPTIONAL form (2027-01-02: S04-B5a passed with an invariant that needed an unowned file).
UNMET_REQUIREMENT_RULE = (
    "Never report PASS while a done criterion or an invariant is not met. When it needs an unowned file, quote it in the "
    "reason of the OUT_OF_SCOPE line. For a file that no requirement needs, write "
    "OUT_OF_SCOPE [<path>]: OPTIONAL: <reason>; it does not stop the task.")


# The end of the note about a file that an attempt must leave out. Tasks that stopped before 2027-01-02 still hold the
# old end, which orders a PASS. `render` replaces it, so the stored state needs no change.
OLD_LATER_NOTE_END = "Close each other finding, and end with PASS when only this file remains."
LATER_NOTE_END = (
    "Close each other finding. If a done criterion, an invariant or the goal is not met without this file, end with FAIL "
    "and its OUT_OF_SCOPE line. If not, end with PASS when only this file remains.")


def step_directive(role: str, stage: str, base_branch: str | None = None) -> tuple[int, str] | None:
    """The one instruction that is true of this step alone, or None."""
    entry = STAGE_DIRECTIVES.get(stage) or ROLE_DIRECTIVES.get(role)
    if entry is None or not base_branch:
        return entry
    num, text = entry
    if stage not in STAGE_DIRECTIVES and role == "review":
        text = text.replace("against main", f"against {base_branch}", 1)
    elif stage not in STAGE_DIRECTIVES and role == "security":
        text = text.replace("the diff for", f"the diff against {base_branch} for", 1)
    return num, text


def common_lines() -> list[str]:
    """The COMMON block, rendered once. `render` copies this text and never edits it."""
    return [f"{number}. {text}" for number, text in COMMON]


@dataclass(frozen=True)
class Receipt:
    task: str
    sha: str
    passed: bool
    findings: list[str] = field(default_factory=list)


def brief_path(run_dir: Path, task: str, stage: str, attempt: int) -> Path:
    return run_dir / "briefs" / f"{task}-{stage}-{attempt}.md"


def receipt_path(run_dir: Path, task: str, stage: str, attempt: int) -> Path:
    return run_dir / "receipts" / f"{task}-{stage}-{attempt}.txt"


def _flatten(blocks: list[str]) -> list[str]:
    return [line for block in blocks for line in (str(block).splitlines() or [""])]


_SUBPACKAGE_HELPER_DIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tangram-backend/", ("tangram-backend/nest-backend/src/common", "tangram-backend/nest-backend/src/shared")),
    ("tangram-ui/", ("tangram-ui/lib", "tangram-ui/hooks")),
    ("tg-ui/", ("tg-ui/src",)),
    ("tg-module-spec/", ("tg-module-spec/src",)),
)


def _load_matching_exemplars(root: Path, owns: list[str], *, limit: int = 3) -> list[str]:
    cfg = root / ".jbi" / "exemplars.json"
    if not cfg.is_file() or not wt.inside(root, cfg):
        return []
    try:
        raw = json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, dict):
        return []
    matched: list[str] = []
    for prefix, paths in raw.items():
        if not isinstance(prefix, str) or not isinstance(paths, list):
            continue
        norm_prefix = prefix.rstrip("/") + "/"
        if owns and not any(o.startswith(norm_prefix) or o == prefix.rstrip("/") for o in owns):
            continue
        for rel in paths:
            if not isinstance(rel, str) or not rel.strip():
                continue
            if rel not in matched and wt.inside(root, root / rel) and (root / rel).is_file():
                matched.append(rel)
                if len(matched) >= limit:
                    return matched
    return matched


def discover_shared_helpers(repo: Path | None,
                            owns: Iterable[str] | None = None,
                            search_dirs: tuple[str, ...] = ("shared", "src/shared", "lib/shared"),
                            max_items: int = 12) -> list[str]:
    """Scan shared-helper directories (including monorepo sub-packages for `owns`) and `.jbi/exemplars.json`."""
    if repo is None or not Path(repo).is_dir():
        return []
    root = Path(repo)
    owns_list = [str(p).replace("\\", "/").lstrip("./") for p in (owns or ()) if isinstance(p, str) and p.strip()]
    dirs: list[str] = []
    for prefix, sub_dirs in _SUBPACKAGE_HELPER_DIRS:
        if any(o.startswith(prefix) for o in owns_list):
            for d in sub_dirs:
                if d not in dirs:
                    dirs.append(d)
    for d in search_dirs:
        if d not in dirs:
            dirs.append(d)

    found: list[str] = []
    for ex in _load_matching_exemplars(root, owns_list, limit=3):
        found.append(f"exemplar: {ex}")
        if len(found) >= max_items:
            return found

    for rel_dir in dirs:
        base = root / rel_dir
        if not wt.inside(root, base) or not base.is_dir():        # an agent can replace a folder with a link
            continue
        for path in sorted(base.rglob("*")):
            if not wt.inside(root, path) or not path.is_file():
                continue
            if any(part.startswith(".") or part == "node_modules" or part == "__pycache__" for part in path.parts):
                continue
            if path.suffix.lower() in (".ts", ".tsx", ".js", ".mjs", ".py", ".h", ".hpp"):
                rel_str = str(path.relative_to(root))
                if rel_str not in found:
                    found.append(rel_str)
                    if len(found) >= max_items:
                        return found
    return found


def service_catalog_lines(services: list[str], catalog: dict[str, dict] | None) -> list[str]:
    """One line per granted service: what it is and the env names that carry its address.

    A reviewer cannot start a service, and an implementer cannot guess which variable holds an
    address. This names both. A granted service is never a gap, whatever the task text calls it."""
    if not services or not catalog:
        return []
    lines = ["", "Granted services (JBI starts them; a granted service is never a missing service):"]
    for name in services:
        info = catalog.get(name)
        if not info:
            continue
        env = ", ".join(info.get("env") or []) or f"JBI_SVC_{name.upper().replace('-', '_')}_URI"
        what = " ".join(x for x in (info.get("image"), info.get("build_context")) if x)
        flags = "".join(f"; started with {k}={v}" for k, v in (info.get("features") or {}).items())
        lines.append(f"- {name}" + (f" ({what})" if what else "") + f": address in env {env}{flags}")
    if any((catalog.get(name) or {}).get("features") for name in services):
        lines.append("JBI reads these settings on the host. An edit to `.jbi/services.json` in this worktree does not "
                     "change a running service. Report a missing feature flag; do not work around it.")
    return lines


def build_shared_diff_block(
    worktree: Path | None,
    base_ref: str | None,
    *,
    max_chars: int = SHARED_DIFF_MAX_CHARS,
) -> str:
    """Compute a deterministic, task-shared diff block through `wt.git` (stat + compact diff, capped at max_chars)."""
    if worktree is None or not base_ref or not (Path(worktree) / ".git").exists():
        return ""
    wt_path = Path(worktree)

    def _git(*args: str) -> str:
        try:
            return wt.git(wt_path, *args)
        except wt.GitError:
            return ""

    stat = _git("diff", "--stat", f"{base_ref}..HEAD").strip()
    diff = _git("diff", "--no-color", "-U3", f"{base_ref}..HEAD").strip()
    numstat = _git("diff", "--numstat", f"{base_ref}..HEAD").strip()
    if not stat and not diff:
        stat = _git("diff", "--stat", f"{base_ref}...HEAD").strip()
        diff = _git("diff", "--no-color", "-U3", f"{base_ref}...HEAD").strip()
        numstat = _git("diff", "--numstat", f"{base_ref}...HEAD").strip()
    if not stat and not diff:
        return ""
    header = f"## Shared Task Diff ({base_ref}..HEAD)\n"
    stat_section = f"### Diff Stat\n```text\n{stat}\n```\n" if stat else ""
    prefix = header + stat_section
    if not diff:
        return prefix[:max_chars].rstrip()
    diff_open = "### Diff\n```diff\n"
    diff_close = "\n```"
    overhead = len(prefix) + len(diff_open) + len(diff_close)
    remaining = max(0, max_chars - overhead)
    if len(diff) > remaining:
        index_lines: list[str] = []
        for row in numstat.splitlines():
            parts = row.split("\t")
            if len(parts) >= 3:
                added, deleted, fpath = parts[0], parts[1], parts[2]
                index_lines.append(f"- {fpath} (+{added}/-{deleted})")
        if index_lines:
            index_section = (
                "### Complete Per-File Diff Index (diff truncated; use read_file on omitted files)\n"
                + "\n".join(index_lines)
                + "\n"
            )
            prefix = header + index_section + stat_section
            overhead = len(prefix) + len(diff_open) + len(diff_close)
            remaining = max(0, max_chars - overhead)
        trunc_note = "\n... [diff truncated at shared prefix cap]"
        keep = max(0, remaining - len(trunc_note))
        diff_body = diff[:keep] + trunc_note
    else:
        diff_body = diff
    return (prefix + diff_open + diff_body + diff_close).rstrip()


def threat_model_lines(text: str | None) -> list[str]:
    """The threat model of the target repository as one brief section, or no lines."""
    lines = (text or "").strip().splitlines()
    if not lines:
        return []
    cut = [f"... ({len(lines) - MAX_THREAT_LINES} more lines in the file)"] if len(lines) > MAX_THREAT_LINES else []
    return ["## Threat model of this repository", "Check the diff against each rule and question that applies.",
            *lines[:MAX_THREAT_LINES], *cut, ""]


METHOD_REVIEW_PREFIX = "Method review: "        # marks its first line in the findings of a task
METHOD_REVIEW_RULE = (
    "A fresh session wrote this after several failed review rounds. Follow it where it agrees with the task as it is "
    "now. The current goal, specification details, invariants, done criteria, acceptance and owned files always win "
    "over it. Newer decisions, diagnoses or findings also win over it."
)
OLD_METHOD_REVIEW_LINES = 20        # an older JBI kept only this many lines, each with the prefix


def method_review_lines(task: dict) -> list[str]:
    """The complete method review of a task. No size limit of the brief cuts it."""
    review = task.get("method_review")
    lines = (review.get("result") or []) if isinstance(review, Mapping) else []
    return [str(line).removeprefix(METHOD_REVIEW_PREFIX) for line in lines]


def method_review_notes(task: dict, receipts: Path) -> list[str]:
    """What the implementer must know about the age and the completeness of the stored method review."""
    review = task["method_review"]
    report = receipts / f"{task['id']}-{rigor.METHOD_REVIEW.name}-{review.get('attempt')}.txt"
    at = review.get("at") or (report.stat().st_mtime if report.is_file() else None)     # an older JBI kept no time
    later = [a for a in task.get("amendments") or []
             if not (a.get("after") or {}).get("added") and (at is None or (a.get("at") or 0) > at)]
    notes = []
    if later:
        fields = ", ".join(sorted({name for a in later for name in a.get("after") or {}}))
        when = "after this review" if at else "and this review has no time, so it can be older than the amendment"
        notes.append(f"The task was amended {when} ({fields}). Do nothing from the review that the task now forbids or replaces.")
    lines = review.get("result") or []
    if len(lines) == OLD_METHOD_REVIEW_LINES and all(str(line).startswith(METHOD_REVIEW_PREFIX) for line in lines):
        notes.append(f"This review can be incomplete: an older JBI kept only its first {OLD_METHOD_REVIEW_LINES} lines."
                     + (f" The full text is in {report}." if report.is_file() else ""))
    return notes


# 2026-12-28: W05-B7. The answer to a request reached one implement attempt only. Two reviews refused the split
# that the answer ordered, and a later implementer removed it.
DECISIONS_HEADING = "## Decisions of the conductor on this task"
DECISIONS_RULE = (
    "These are the answers to the requests of this task, the newest last. A newer answer replaces an older one. "
    "They settle the scope and the method, so do not report ordered scope as unapproved. They excuse no defect in "
    "the code, the tests or the security. A commit or a test result that they name can be old."
)
MAX_DECISIONS = 4
_CONTROL_WORDS = {"retry", "skip", "pause", "resume", "split", "change spec"}


def conductor_decisions(requests: dict | None, task_id: str) -> list[str]:
    """The written answers to the requests of one task, oldest first. A control word is not a decision."""
    found: list[str] = []
    for request in (requests or {}).values():
        if not isinstance(request, dict) or request.get("task") != task_id or request.get("status") != "answered":
            continue
        answer = str(request.get("answer") or "").strip()
        if answer and answer.lower() not in _CONTROL_WORDS and not answer.lower().startswith("grant-services:"):
            found.append(answer)
    return found[-MAX_DECISIONS:]


OPEN_REVIEW_GATE_ORDER: tuple[str, ...] = (
    "review-cascade",
    "security",
    "test-audit",
    "methodology-audit",
    "review-1",
)


def ordered_open_review_gates(raw: object) -> list[tuple[str, list[str]]]:
    """Return non-empty `(gate, lines)` pairs from a per-gate mapping in fixed gate order."""
    if not isinstance(raw, Mapping):
        return []
    items: list[tuple[str, list[str]]] = []
    for raw_gate, raw_lines in raw.items():
        gate = str(raw_gate).strip()
        if not gate or raw_lines is None or isinstance(raw_lines, (str, bytes)):
            continue
        lines = [
            ln.strip()
            for item in raw_lines
            for ln in str(item).splitlines()
            if ln.strip()
        ]
        if lines:
            items.append((gate, lines))
    order = {name: idx for idx, name in enumerate(OPEN_REVIEW_GATE_ORDER)}
    items.sort(key=lambda pair: (order.get(pair[0], len(order)), pair[0]))
    return items


def open_review_stage_errors(
    ordered_open: list[tuple[str, list[str]]],
    findings: Iterable[str] | None,
) -> list[str]:
    """Return stripped finding lines not already covered by `ordered_open`."""
    covered: set[str] = set()
    for gate, lines in ordered_open:
        for ln in lines:
            covered.add(ln)
            covered.add(f"{gate}: {ln}")
    return [
        ln
        for item in (findings or ())
        for ln in (part.strip() for part in str(item).splitlines())
        if ln and ln not in covered
    ]


def allocate_gate_budgets(needs: list[int], budget: int) -> list[int]:
    """Allocate `budget` lines across gates so short gates keep every line and long gates share the rest."""
    n = len(needs)
    if n == 0:
        return []
    alloc = [0] * n
    remaining = set(range(n))
    left = max(0, budget)
    while remaining and left > 0:
        share = left // len(remaining)
        extra = left % len(remaining)
        if share == 0:
            for idx in sorted(remaining):
                if extra <= 0:
                    break
                take = min(needs[idx] - alloc[idx], 1)
                alloc[idx] += take
                left -= take
                extra -= take
            break
        settled: list[int] = []
        for idx in sorted(remaining):
            need_more = needs[idx] - alloc[idx]
            if need_more <= share:
                alloc[idx] += need_more
                left -= need_more
                settled.append(idx)
        if settled:
            for idx in settled:
                remaining.remove(idx)
            continue
        for idx in sorted(remaining):
            bump = 1 if extra > 0 else 0
            if extra > 0:
                extra -= 1
            take = min(needs[idx] - alloc[idx], share + bump)
            alloc[idx] += take
            left -= take
        break
    return alloc


def _render_open_review_block(
    ordered_open: list[tuple[str, list[str]]],
    *,
    budget: int | None = None,
) -> list[str]:
    """Render `## Open review findings` in fixed gate order with per-gate line budgets."""
    if not ordered_open:
        return []
    head = _flatten(["## Open review findings", EDIT_FIRST_RULE])
    needs = [1 + len(lines) for _gate, lines in ordered_open]
    total_untruncated = len(head) + sum(needs) + 1
    if budget is None or total_untruncated <= budget:
        out = list(head)
        for gate, lines in ordered_open:
            out.append(f"### {gate}")
            out.extend(f"- {ln}" for ln in lines)
        out.append("")
        return out
    gates_budget = max(0, budget - len(head) - 1)
    allocs = allocate_gate_budgets(needs, gates_budget)
    out = list(head)
    for (gate, lines), alloc in zip(ordered_open, allocs):
        if alloc <= 0:
            continue
        out.append(f"### {gate}")
        if alloc >= 1 + len(lines):
            out.extend(f"- {ln}" for ln in lines)
        elif alloc == 1:
            continue
        else:
            kept = max(0, alloc - 2)
            out.extend(f"- {ln}" for ln in lines[:kept])
            cut = len(lines) - kept
            out.append(f"... ({cut} more {gate} finding lines left out)")
    out.append("")
    return out


def render(*, task: dict, role: str, stage: str, attempt: int, receipt: Path,
           findings: list[str] | None = None, goal: str | None = None,
           shared_helpers: list[str] | None = None,
           checkpoint_note: str | None = None,
           base_branch: str | None = None,
           delta_from: str | None = None,
           service_catalog: dict[str, dict] | None = None,
           shared_diff: str | None = None,
           worktree: Path | None = None,
           fold_methodology: bool = False,
           prior_review_findings: list[str] | None = None,
           reviewed_commit: str | None = None,
           threat_model: str | None = None,
           decisions: list[str] | None = None,
           open_review_findings: Mapping[str, Iterable[str]] | None = None) -> str:
    """The directive text for one step of one task, at most MAX_LINES when the task specification allows it.

    The common block is read once and the step block once, and the
    two are joined. Nothing is copied into the step block.
    When an implement step carries per-gate `open_review_findings`, the brief renders
    `## Open review findings` in fixed gate order with per-gate line budgets, and
    `## Stage error` for distinct stage errors.
    """
    if findings:
        findings = [str(f).replace(OLD_LATER_NOTE_END, LATER_NOTE_END) for f in findings]
    effective_base = delta_from[:10] if delta_from else base_branch
    step = step_directive(role, stage, base_branch=effective_base)
    if step and fold_methodology and stage == "review-cascade":
        step = (step[0], step[1] + FOLDED_METHODOLOGY_CHECK)
    # Stable top: COMMON rules, then the shared spec sections. Identical across tasks
    # and attempts where the inputs match, so a provider cache can reuse the prefix.
    stable_blocks: list[str] = []
    if shared_helpers:
        stable_blocks += ["## Repository Map", *(f"- {h}" for h in shared_helpers[:12]), ""]
    stable_blocks += ["## Rules (common, declared once)", *common_lines(), ""]
    if task.get("path") or task.get("spec"):
        refs = [p for p in (task.get("path"), task.get("spec")) if p]
        stable_blocks += ["## Source Docs", *(f"- {r}" for r in refs), ""]
    if task.get("spec_details"):
        details = task["spec_details"]
        detail_lines = details if isinstance(details, list) else [str(details)]
        stable_blocks += ["## Specification Details", *(f"- {d}" for d in detail_lines), ""]
    if task.get("contracts"):
        stable_blocks += ["## Contracts & Interfaces", *(f"- {c}" for c in task["contracts"]), ""]
    if task.get("invariants"):
        stable_blocks += ["## Invariants", *(f"- {inv}" for inv in task["invariants"]), ""]
    if task.get("test_cases"):
        stable_blocks += ["## Required Test Cases", *(f"- {tc}" for tc in task["test_cases"]), ""]

    # Volatile task part: header, goal, step, done criteria, attempt state.
    header_blocks = [f"# Brief {task['id']} — {stage} (attempt {attempt + 1})", ""]
    if task.get("title"):
        header_blocks += [f"Task: {task['title']}", ""]
    header_blocks += ["## Goal", goal or task.get("goal", ""), ""]
    if step:
        header_blocks += [f"Step {step[0]}. {step[1]}", ""]
    if role == "implement" and (task.get("done_criteria") or task.get("invariants")):
        header_blocks += [UNMET_REQUIREMENT_RULE, ""]
    if decisions:
        header_blocks += [DECISIONS_HEADING, DECISIONS_RULE, *(f"- {d}" for d in decisions), ""]
    method = method_review_lines(task) if role == "implement" else []
    if method:
        header_blocks += ["## Method review", METHOD_REVIEW_RULE, *method_review_notes(task, receipt.parent),
                          *(f"- {line}" for line in method), ""]
        shown = {f"{METHOD_REVIEW_PREFIX}{line}" for line in method}
        findings = [f for f in findings or [] if str(f) not in shown]

    middle_blocks: list[str] = []
    if task.get("done_criteria"):
        middle_blocks += ["## Done Criteria", *(f"- {dc}" for dc in task["done_criteria"]), ""]
    if checkpoint_note:
        middle_blocks += ["## Checkpoint Resume", checkpoint_note, ""]
    diff_only_stage = (role in ("review", "security") or stage in ("review-cascade", "security", "test-audit")) and stage != "dry-run"
    raw_open = (
        task.get("open_review_findings")
        if open_review_findings is None
        else open_review_findings
    ) if role == "implement" else None
    ordered_open = ordered_open_review_gates(raw_open)
    stage_errors: list[str] = []
    review_block: list[str] = []
    error_block: list[str] = []
    if ordered_open and role == "implement":
        stage_errors = open_review_stage_errors(ordered_open, findings)
        review_block = _render_open_review_block(ordered_open)
        error_block = _flatten(["## Stage error", *(f"- {f}" for f in stage_errors[:100]), ""]) if stage_errors else []
        finding_lines = [*review_block, *error_block]
    else:
        finding_lines = _flatten(["## Findings of each review round" if stage == "method-review" else "## Why the task stopped" if stage == "diagnosis" else "## Findings from the last attempt", *(f"- {f}" for f in (findings if stage == "method-review" else findings[:100])), ""]) if findings else []
        if finding_lines and role == "implement":
            # 2026-12-27: three sessions got exact edits from the last one, proved them again and ended with no edit.
            finding_lines.insert(1, EDIT_FIRST_RULE)
    findings_at = len(_flatten(middle_blocks))
    if diff_only_stage and delta_from and prior_review_findings:
        prior_lines = [str(f).strip() for f in prior_review_findings if str(f).strip()]
        if prior_lines:
            middle_blocks += ["## Prior Review Findings to Verify", *(f"- {f}" for f in prior_lines), ""]

    owns_items = list(task.get("owns") or ["(no declared paths)"])
    services = [str(n) for n in (task.get("services") or [])]
    service_blocks = [
        "## Services",
        f"This task may start these services: {', '.join(services)}.",
        "Call the `services` tool: `up` with `names` (and `source` `worktree`, the default, or "
        "`commit:<sha>`) builds them from your current files and blocks until they are ready.",
        "Bash has no network. In the same bash call, `jbi-svc-port <name>` prints the 127.0.0.1 port "
        "of a running service; `services` `status`, `logs` and `down` inspect and stop them.",
        "Acceptance starts the same services from the committed head and passes their endpoints in env.",
        *service_catalog_lines(services, service_catalog),
        "",
    ] if services else []
    # A reviewer starts no service, but must know which are granted so it never reports one missing.
    reviewer_service_blocks = [
        "## Granted services",
        "JBI starts these for the task; the reviewer starts none and is read-only.",
        *service_catalog_lines(services, service_catalog)[2:],
        "",
    ] if services and service_catalog else []
    if stage == "diagnosis":
        # A stopped task can have a red acceptance (2026-12-25: S01-B5b), so never say that it passed.
        acceptance_blocks = [
            "## Acceptance",
            f"The command is `{task.get('acceptance') or 'none'}`. The stop reason and the findings tell whether it passed.",
            "Do not run it. Read the code, the diff and the evidence.",
            "",
        ]
    elif diff_only_stage:
        if delta_from:
            short = delta_from[:10]
            diff_hint = f" Delta review base: `{short}` (`git diff {short}..HEAD`)."
            delta_lines = [
                f"Delta review mode from `{short}`:",
                f"- (a) Inspect `git diff {short}..HEAD` and read touched files in full context.",
                "- (b) Verify every prior finding is genuinely resolved without shortcuts.",
                "- (c) Verify the fix delta introduces zero regressions, shortcuts, or security/test defects.",
            ]
            acceptance_blocks = [
                "## Acceptance",
                f"Already passed at HEAD in JBI's acceptance stage (`{task.get('acceptance') or 'none'}`).{diff_hint}",
                *delta_lines,
                "Do not re-run the acceptance command; inspect the diff and files only and never fail for not executing it.",
                "",
            ]
        else:
            diff_hint = f" Diff base: `{base_branch}` (`git diff {base_branch}...HEAD`)." if base_branch else ""
            acceptance_blocks = [
                "## Acceptance",
                f"Already passed at HEAD in JBI's acceptance stage (`{task.get('acceptance') or 'none'}`).{diff_hint}",
                "Do not re-run the acceptance command; inspect the diff and files only and never fail for not executing it.",
                "",
            ]
    else:
        acceptance_blocks = [
            "## Acceptance", f"`{task.get('acceptance') or 'none'}` must exit 0.",
            *([f"Run the acceptance exactly as written: `{task['acceptance']}`. Add no pipe, redirect or `cd`; "
               "the bash fence allows only that text."] if task.get("acceptance") else []), "",
        ]
    outside = [str(n) for n in (task.get("needs_env") or [])] if role == "implement" else []
    if outside:
        acceptance_blocks += [
            f"Main runs the live case with these values outside JBI: {', '.join(outside)}. No command of this task gets them. "
            "Prove your code with each test that needs no value. Do not ask for these values again, except when the acceptance "
            "command itself needs one.", ""]
    tail_blocks = [
        *(reviewer_service_blocks if diff_only_stage else service_blocks),
        *acceptance_blocks,
        "## Receipt",
        f"Your final reply is the receipt. The runtime writes it to {receipt}; do not write that file yourself.",
        *([f"This stage is read-only and has no write lease. Review commit {reviewed_commit}, the HEAD of this worktree. "
           "A PASS that names a different commit, or that reports your own edits, is refused and run again."]
          if reviewed_commit else []),
        f"First line: `BRIEF {task['id']} | {(reviewed_commit or '')[:12] or '<commit sha or uncommitted>'} | PASS` "
        "or `... | FAIL`.",
        *(["A PASS also needs two proofs. `PROOF:` and the last lines of the output of the proving command, as printed. "
           "`BREAK:` and one real attempt to break your change (a bad input, a race, a missing right, a reverted "
           "line), with the result that you saw."] if role == "implement" else []),
        "Then one finding per line.",
    ]
    stable = _flatten(stable_blocks)
    header = _flatten(header_blocks)
    middle = _flatten(middle_blocks)
    middle[findings_at:findings_at] = finding_lines
    tail = _flatten(tail_blocks)
    companion_rule = (
        "Companion helper split rule: to stay under the 450 / +150 line limit, extract sibling modules named "
        "<owned-file-without-ext>.<part>.<ext> (e.g. foo.service.helpers.ts beside foo.service.ts) in the same directory. "
        "You also own the tests of an owned file: __tests__/<owned-file-without-ext>*.spec.<ext> or .test.<ext>."
    )
    # The host rejects these by machine after the session, so the implementer must know them before.
    quality_rule = (
        f"Host code rules: a function has {guards.MAX_FUNCTION_LINES} lines or fewer and cyclomatic complexity "
        f"{guards.MAX_CYCLOMATIC_COMPLEXITY} or less; an `await` in a loop needs a `// sequential-ok: <reason>` "
        "comment on its line, or Promise.all; a Mongoose `.find()` needs `.limit()`."
    )
    # 2026-12-25: specs of D09-FX1 and W04-FX1 passed here and could not pass in CI.
    ci_env_rule = (
        "CI also runs each `*.integration.spec.*` file, without the services of this task. It sets only the "
        "variables that the repository's CI script names. Such a spec, helpers included, must not need another "
        "service variable: use one that CI sets, or put the case in the suite of the acceptance command. Never skip."
    )
    owns_bullets = [f"- {p}" for p in owns_items]
    if role == "implement":
        owns_bullets += [f"- {companion_rule}", f"- {quality_rule}"]
        if task.get("services"):
            owns_bullets.append(f"- {ci_env_rule}")
    owns = _flatten(["## Owns", *owns_bullets, ""])
    reads_items = [str(p).strip() for p in (task.get("reads") or ()) if isinstance(p, str) and str(p).strip()]
    reads = _flatten([
        "## Reads",
        "Read-only reference paths (readable in the sandbox; never leased and never editable):",
        *(f"- {p}" for p in reads_items),
        "",
    ]) if reads_items else []
    footer = [*owns, *reads, *tail]

    resolved_diff = ""
    if diff_only_stage:
        if shared_diff is not None:
            resolved_diff = str(shared_diff).strip()
        elif worktree is not None:
            diff_base = delta_from or base_branch
            resolved_diff = build_shared_diff_block(worktree, diff_base)

    def _assemble(s_lines: list[str], h_lines: list[str], m_lines: list[str], f_lines: list[str]) -> str:
        prefix_lines = list(s_lines)
        if diff_only_stage:
            if resolved_diff:
                prefix_lines.extend([*resolved_diff.splitlines(), ""])
            if prefix_lines:
                prefix_lines.extend([SHARED_PREFIX_END_MARKER, ""])
            prefix_lines.extend(threat_model_lines(threat_model))
        return "\n".join([*prefix_lines, *h_lines, *m_lines, *f_lines]) + "\n"

    if len(stable) + len(header) + len(middle) + len(footer) <= MAX_LINES:
        return _assemble(stable, header, middle, footer)

    # Too long. A brief with a missing contract costs more than a long one, so every line of the task
    # specification stays (audit R12). The size limit cuts only the repository map and old findings.
    if shared_helpers:
        stable = stable[stable.index("## Rules (common, declared once)"):]
    if finding_lines:
        del middle[findings_at:findings_at + len(finding_lines)]
        if len(finding_lines) > MAX_FINDING_LINES and stage != "method-review":       # it compares whole rounds
            if review_block and error_block:
                half = MAX_FINDING_LINES // 2
                err_budget = min(len(error_block), max(half, MAX_FINDING_LINES - len(review_block)))
                rev_budget = MAX_FINDING_LINES - err_budget
                review_block = _render_open_review_block(ordered_open, budget=rev_budget)
                rem = MAX_FINDING_LINES - len(review_block)
                if len(error_block) > rem:
                    keep = max(2, rem - 2)
                    error_body = error_block[:-1] if error_block[-1] == "" else error_block
                    cut = len(error_body) - keep
                    error_block = [*error_body[:keep], f"... ({cut} more stage error lines left out)", ""]
                finding_lines = [*review_block, *error_block]
            elif review_block:
                review_block = _render_open_review_block(ordered_open, budget=MAX_FINDING_LINES)
                finding_lines = review_block
            else:
                left_out = len(finding_lines) - MAX_FINDING_LINES + 2
                finding_lines = [*finding_lines[:MAX_FINDING_LINES - 2], f"... ({left_out} more finding lines left out)", ""]
        header = [*header, *finding_lines]
    return _assemble(stable, header, middle, footer)


def write(run_dir: Path, *, task: dict, role: str, stage: str, attempt: int,
          findings: list[str] | None = None, goal: str | None = None,
          shared_helpers: list[str] | None = None,
          checkpoint_note: str | None = None,
          base_branch: str | None = None,
          delta_from: str | None = None,
          service_catalog: dict[str, dict] | None = None,
          shared_diff: str | None = None,
          worktree: Path | None = None,
          fold_methodology: bool = False,
          prior_review_findings: list[str] | None = None,
          reviewed_commit: str | None = None,
          threat_model: str | None = None,
          decisions: list[str] | None = None,
          open_review_findings: Mapping[str, Iterable[str]] | None = None) -> tuple[Path, Path]:
    """Write the brief for one stage. Returns (brief path, receipt path)."""
    path = brief_path(run_dir, task["id"], stage, attempt)
    receipt = receipt_path(run_dir, task["id"], stage, attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.unlink(missing_ok=True)
    full_receipt_path(receipt).unlink(missing_ok=True)
    path.write_text(render(task=task, role=role, stage=stage, attempt=attempt, receipt=receipt,
                           findings=findings, goal=goal, shared_helpers=shared_helpers,
                           checkpoint_note=checkpoint_note, base_branch=base_branch,
                           delta_from=delta_from, service_catalog=service_catalog,
                           shared_diff=shared_diff, worktree=worktree,
                           fold_methodology=fold_methodology,
                           prior_review_findings=prior_review_findings,
                           reviewed_commit=reviewed_commit, threat_model=threat_model,
                           decisions=decisions, open_review_findings=open_review_findings))
    return path, receipt


# Taken from real PASS receipts of reviewers that edited the files instead of the review (2026-12-02 to 12-24).
_OWN_EDITS = re.compile(
    r"\b(files?|chang(es|ed)|modified|summary)\b[^.;]{0,60}\(uncommitted\b(?!\s*[=:]\s*(none|no|0))"
    r"|\b(left|kept|keep)\b[^.;]{0,40}\buncommitted\b(?!-)"
    r"|\buncommitted,? (as (required|instructed)|for (the )?runtime|per (the )?(brief|task|runtime))\b"
    r"|\bI(?:'ve| have)? (edited|modified|fixed|implemented|rewrote|refactored)\b(?! (no|nothing|none|zero|only the scratch)\b)",
    re.I)
_SHA = re.compile(r"^[0-9a-f]{7,64}$", re.I)


def review_not_done(receipt: Receipt, head: str | None) -> str | None:
    """Why a review PASS is no evidence of a review of `head`, or None.

    A bare `uncommitted` in the first line is legal: the receipt format allowed it to all stages."""
    if head and _SHA.match(receipt.sha):
        short = min(len(head), len(receipt.sha))
        if head[:short].lower() != receipt.sha[:short].lower():
            return f"the receipt names commit {receipt.sha[:12]}, not {head[:12]}"
    for line in receipt.findings:
        if _OWN_EDITS.search(line):
            return f"the receipt reports its own edits: {line[:160]}"
    return None


def parse_receipt(path: Path, declared: Iterable[str] = ()) -> Receipt | None:
    """Parse a receipt file. Returns None when the file is absent or the first line is malformed.

    A receipt that asks for a person gives host text only: see `person_text`. `declared` are the names that it can hold."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    match = RECEIPT_HEAD.match(lines[0].strip()) if lines else None
    if not match:
        return None
    passed = match.group(3) == "PASS"
    text = person_text("\n".join(lines[1:]), declared, path, passed=passed)
    return Receipt(match.group(1), match.group(2), passed, [line.strip() for line in text.splitlines() if line.strip()])


# ---- input that only a person can supply (founder, 2026-12-31) ---------------------------

ENV_NAME = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")
CREDENTIAL_ACT, CONSENT_ACT, ATTENDED_ACT, OTHER_ACT = "credential", "consent", "attended run", "other"
# The lower-case words count too, but not as a part of a file name or of an identifier.
_ASKS_A_PERSON = re.compile(r"NEEDS[_ -]HUMAN|(?i:needs[_ -]human)\W{0,6}[\[:]|(?i:(?<![\w./-])needs[_-]human(?![\w(-]|\.\w))")
# In a PASS receipt, "needs-human" is a usual word: a label, a state, a branch. It counts there only with a bracket or a value.
_ASKS_IN_A_PASS = re.compile(r"NEEDS[_ -]HUMAN|(?i:needs[_ -]human)(?:\W{0,6}[\[:]|[^\n]*=)|(?i:(?<![\w./-])needs_human(?![\w(-]|\.\w))")
_NEEDS_HUMAN = re.compile(r"^(?:\*\*)?NEEDS_HUMAN(?:\*\*)? \[([^\]]*)\]")
_CREDENTIAL_WORD = re.compile(r"credential|key|token|secret|password|account|login", re.I)
_CREDENTIAL = (r"(?!TEST_|FAKE_|MOCK_|DUMMY_)[A-Z][A-Z0-9_]*(?:CLIENT_ID|CLIENT_SECRET|REFRESH_TOKEN|API_KEY|SECRET_KEY|"
               r"ACCESS_TOKEN|AUTH_TOKEN|API_TOKEN|BOT_TOKEN)")
_CREDENTIAL_RE = re.compile(rf"\b{_CREDENTIAL}\b")
_CREDENTIALS = rf"\b{_CREDENTIAL}\b(?:(?:,? and |, ){_CREDENTIAL}\b)*"
_ABSENT = r"(?:absent|missing|unset|required|not (?:set|present|provided|available|defined))\b"
_ABSENT_CREDENTIAL = re.compile(rf"({_CREDENTIALS}) (?:is|are|was|were) {_ABSENT}"
                                rf"|\b(?:credentials?|variables?|values?|secrets?) (?:is |are )?{_ABSENT}:? ({_CREDENTIALS})")
_REAL_CREDENTIAL_TASK = re.compile(
    r"\bneeds?\b[^.;]*\bcredentials?\b|\bcredentials? (?:is|are) absent\b|\bdesignated \w+ accounts?\b", re.I)
_NO_REAL_CREDENTIAL = re.compile(r"\b(?:no|not|never|without|fake|mock\w*|stub\w*|dummy)\b", re.I)
_ATTENDED = re.compile(r"(?:[-*] )?(?:main|the founder|a person|a human|an operator) (?:must run|runs) this task attended"
                       r"(?: \([^()]*\))?[.!]?", re.I)
_QUOTED = re.compile(r'"[^"]*"|`[^`]*`|\u201c[^\u201d]*\u201d|(?<!\w)\'[^\']*\'(?!\w)')
_NOT_THE_CAUSE = re.compile(r"\boptional\b|\bfalls? back\b|\bno (?:test|live)\b|\bmock", re.I)
# Lines of a test report that quote code, a title, an expectation or a log. They state no cause.
_REPORT_NOISE = re.compile(r"^\s*(?:>|\d+\s*\||[●✕✓×•+-]|at\s|E\s|expected\b|received\b)|\b(?:WARN|INFO|LOG|DEBUG)\b|^[\w-]+: (?:ERROR|FATAL)\b"
                           r"|\bfailed: |›|\bassert|\bmock", re.I)
# A test runner, a diff or an error that code threw. The code of the task can print each message in such an output.
_TEST_COMMAND = re.compile(
    r"\b(?:jest|vitest|mocha|ava|tap|karma|cypress|playwright|pytest|unittest|tox|nose2?|rspec|phpunit|ctest)\b|--test\b"
    r"|\b(?:go|cargo|yarn|npm|pnpm|bun|deno|make|swift|dotnet|mvn|gradle)\b[^&|;]*\b\w*[:-]?tests?\b", re.I)
_FROM_CODE = re.compile(
    r"^\s*(?:[●✕✖✗✘×✓✔ℹ▶]|E\s{2,}|(?:FAIL|PASS)(?:ED)?\b|--- FAIL|=== RUN|=+ (?:FAILURES|ERRORS|test session)|Tests?:\s"
    r"|Test (?:Suites|Files)\b|(?:not )?ok \d|# (?:tests|pass|fail) \d|\d+ (?:passing|failing|passed|failed)\b|\d+\) "
    r"|diff --git |@@ |at \S|Traceback \(|File \".*\", line \d|panic: |Node\.js v\d|\[Nest\]|node:internal)"
    r"|^\s*(?:\S+: )?(?:Uncaught |Unhandled )?(?:\([^)]*\) )?[\w.]*(?:Error|Exception|Rejection)\b[^:\n]{0,60}:", re.M)
_TASK_TEXT_FIELDS = ("goal", "spec_details", "notes", "done_criteria", "test_cases", "acceptance")


def _task_text(task: Mapping) -> str:
    values = [task.get(key) for key in _TASK_TEXT_FIELDS]
    return "\n".join(str(item) for value in values for item in (value if isinstance(value, list) else [value]) if item)


def _sentences(task: Mapping) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.;!?])\s+|\n", _task_text(task)) if part.strip()]


def declared_names(task: Mapping) -> set[str]:
    """Each variable name that the specification or `needs_env` of the task writes."""
    return {*ENV_NAME.findall(_task_text(task)), *map(str, task.get("needs_env") or ())}


def needs_human_lines(text: str, declared: Iterable[str] = ()) -> list[str]:
    """What the NEEDS_HUMAN lines of an agent ask for: names of `declared`, and acts of the fixed list. Never its words.

    A line counts only at the start of a line and outside a code block."""
    declared, found, fenced = set(declared), [], False
    for line in str(text or "").splitlines():
        fenced ^= bool(re.match(r"\s*(?:```|~~~)", line))
        match = None if fenced else _NEEDS_HUMAN.match(line)
        if not match or not match.group(1).strip(" `*") or match.group(1).startswith("<"):
            continue
        for part in re.split(r",|\s+and\s+", match.group(1)):
            part = part.strip(" `*")
            lead = ENV_NAME.match(part)
            if lead and re.match(r"\s*(?:$|[=:])", part[lead.end():]):
                found.append(lead.group(0) if lead.group(0) in declared else CREDENTIAL_ACT)
                if lead.end() < len(part):
                    break                           # a value follows the name, and it can hold a comma
            elif part:
                low = part.lower()
                found.append(CONSENT_ACT if "consent" in low else ATTENDED_ACT if "attended" in low
                             else CREDENTIAL_ACT if _CREDENTIAL_WORD.search(low) else OTHER_ACT)
    return list(dict.fromkeys(found))


def person_text(text: str, declared: Iterable[str], receipt: Path | str, *, passed: bool = False,
                own: bool = True) -> str:
    """The text to store of an agent that asks for a person. Each other text stays as it is.

    JBI cannot tell a value from a word, so it stores no text of such an agent: only names, acts and the receipt path.
    `own` is False for a text that is no receipt of this task: it asks nothing."""
    if not (_ASKS_IN_A_PASS if passed else _ASKS_A_PERSON).search(str(text or "")):
        return text
    asked = [] if passed or not own else needs_human_lines(text, declared)
    if not asked:
        return ("The agent asks for a person, but not in a FAIL receipt with a line of the correct form at the start of a line. "
                f"JBI stores no text of it. Receipt: {receipt}")
    return "\n".join([*(f"NEEDS_HUMAN [{name}]" for name in asked), f"JBI stores no other text of the agent. Receipt: {receipt}"])


def attended_sentence(task: Mapping) -> str | None:
    """The sentence of the task that says that a person runs it attended, or None.

    The whole sentence must say it. A negation, a comparison or a quotation has other words, so it does not count."""
    plain = _QUOTED.sub('""', _task_text(task))
    return next((part.strip() for part in re.split(r"(?<=[.!?])\s+|\n", plain) if _ATTENDED.fullmatch(part.strip())), None)


def _asks_real_credential(sentence: str) -> bool:
    return bool(_REAL_CREDENTIAL_TASK.search(sentence)) and not _NO_REAL_CREDENTIAL.search(sentence)


def needs_real_credential(task: Mapping) -> bool:
    """True when a sentence of the task says that it needs a real credential or a designated account."""
    return any(map(_asks_real_credential, _sentences(task)))


def supply_sentences(task: Mapping) -> list[str]:
    """The sentences of the specification that say what a person must supply, for the request."""
    return list(dict.fromkeys(s for s in _sentences(task) if _asks_real_credential(s) and not re.search(r"\babsent\b", s, re.I)))


def supply_list(task: Mapping) -> tuple[str, bool]:
    """What a person must supply, in a few words ("a Globex test account and Globex credentials"), and if it needs a consent."""
    text = " ".join(supply_sentences(task))
    account, value = re.search(r"\bdesignated (\w+) accounts?\b", text), re.search(r"\b([A-Z]\w+) credentials?\b", text)
    found = [f"a {account.group(1)} test account"] if account else []
    return " and ".join([*found, *([f"{value.group(1)} credentials"] if value else [])]), bool(re.search(r"\bconsent\b", text))


def absent_credentials(output: str, task: Mapping) -> list[str]:
    """The credentials that the acceptance command itself reports as absent, in order.

    Only an exact name counts that `needs_env` lists or that a sentence about a real credential writes. An output of a test
    runner or of code that threw never counts."""
    named = {str(n) for n in task.get("needs_env") or ()}
    named |= {n for s in _sentences(task) if _asks_real_credential(s) for n in _CREDENTIAL_RE.findall(s)}
    if not named or _TEST_COMMAND.search(str(task.get("acceptance") or "")) or _FROM_CODE.search(str(output or "")):
        return []
    found: list[str] = []
    for raw in str(output or "").splitlines():
        if raw[:1].isspace() or _NOT_THE_CAUSE.search(raw) or _REPORT_NOISE.search(raw):
            continue
        for match in _ABSENT_CREDENTIAL.finditer(re.sub(r"[`*]", "", raw)):
            found += _CREDENTIAL_RE.findall(match.group(1) or match.group(2))
    return [n for n in dict.fromkeys(found) if n in named]
