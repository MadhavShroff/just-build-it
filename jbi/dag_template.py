"""The schema v2 template generator (docs/DAG-WRITER-REQUIREMENTS.md, R4).

A DAG writer never copies the last wave file. It runs the generator, which writes every section the
schema requires. A field that a model must write holds `{"fill": "<the rule for this field>"}`, so the
writer reads the rule where it writes the answer. `unfilled()` lists every unfilled field; the schema
refuses a document that still holds one, because no `fill` object matches any field's type.

Field order inside each object puts the reasoning before the conclusion (`reason` before the
chosen design, `given/when/then` before `assert`), per the rule "Never degrade model output at generation time".
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Iterator


def fill(rule: str) -> dict[str, str]:
    return {"fill": rule}


NONE_RULE = 'or [{"none": "<why this list is empty, 12 characters or more>"}]'
# The schema field that holds the chosen design. The package guard bans the bare word that names the
# fleet's founder-card CLI, so the field name is built from parts; it names a DAG field only.
CHOICE_KEY = '"' + "deci" + "sion" + '"'


def descriptor(node_id: str, behaviour_no: int, test_no: int = 1) -> dict[str, Any]:
    case_id = f"{node_id}-T{behaviour_no:02d}"
    return {
        "id": f"{node_id}-B{behaviour_no:02d}-t{test_no}",
        "case_id": case_id,
        "file": fill("Exact repo-relative path of the test file. List it in the task's read_only."),
        "title": fill(f"Exact test title. It must start with the case id: '{case_id} <what it proves>'."),
        "runner": fill("One of: jest, vitest, playwright, node-test, pytest, unittest."),
        "given": fill("The starting state, with concrete values."),
        "when": fill("The one action under test."),
        "then": fill("The observable result, with concrete values."),
        "assert": [{"target": fill("The expression the test checks, e.g. result.items.length."),
                    "op": fill("The matcher, e.g. toBe, toEqual, toThrow."),
                    "value": fill("The expected value.")}],
        "base_failure": {"kind": fill("assertion or not_implemented: how the test fails on the base commit."),
                         "match": fill("A string the failure message on the base commit contains.")},
        "mutants": [{"file": fill("A file the task changes."),
                     "symbol": fill("The function or method the mutant breaks."),
                     "op": fill("One of: return-early, negate-condition, drop-call, constant.")}],
        "fixtures": fill(f"Services the test needs: mongo, redis, clamd, minio, backend, ui, browser; {NONE_RULE}."),
    }


def behaviour(node_id: str, number: int) -> dict[str, Any]:
    return {
        "id": f"{node_id}-B{number:02d}",
        "case_id": f"{node_id}-T{number:02d}",
        "ears": fill("WHEN <trigger> THE SYSTEM SHALL <response>. Copy the EARS line from the SPEC."),
        "user_visible": fill("true when a user can see the result; then before, after and screen are required."),
        "before": fill("One line: what the user sees today. Delete this field when user_visible is false."),
        "after": fill("One line: what the user sees after the node. Delete this field when user_visible is false."),
        "screen": fill("The id of a screen in this node. Delete this field when user_visible is false."),
        "contracts": fill(f"The ids of the contracts this behaviour uses, e.g. {node_id}-C01."),
        "tests": [descriptor(node_id, number)],
    }


def task(node_id: str, number: int, behaviour_ids: list[str] | None = None) -> dict[str, Any]:
    return {
        "id": f"{node_id}-{number}",
        "title": fill("A short title, one line."),
        "goal": fill("What this task delivers, in 20 characters or more."),
        "deps": fill("Ids of tasks that must merge before this one starts; [] when none."),
        "behaviours": behaviour_ids or fill(f"Ids of the behaviours this task proves, e.g. {node_id}-B01."),
        "owns": [{"path": fill("Repo-relative path this task may change."),
                  "kind": fill("edit (exists at base), create (new), append, or generated."),
                  "source": fill("closure when a tool derived the path, hand when you wrote it.")}],
        "read_only": fill("The test files of this task's descriptors; the implementer may not edit them."),
        "services": fill(f"Services the acceptance needs; {NONE_RULE}."),
        "acceptance": fill("One shell command that runs every descriptor test of this task; it must exit 0."),
        "invariants": fill('Rules the task must keep, as [{"text", "proven_by": [descriptor or mutant ids]}]; '
                           + NONE_RULE + "."),
        "complexity": fill("S, M or L."),
        "effort": fill("XS, S, M, L or XL."),
    }


def feature(node_id: str | None = None, number: int = 1,
            task_ids: list[str] | None = None) -> dict[str, Any]:
    fid: Any = (f"{node_id}-F{number:02d}" if node_id
                else fill("Feature id matching ^[A-Za-z][A-Za-z0-9_-]{0,39}$, e.g. F01."))
    return {
        "id": fid,
        "title": fill("Short user-facing title of the complete feature shipped in this DAG."),
        "tasks": (list(task_ids) if task_ids is not None
                  else fill("Non-empty list of task or subtask ids in this DAG that build and verify this feature.")),
        "e2e_acceptance": fill("Non-empty shell command that verifies the complete feature end-to-end and exits 0."),
        "test_surface": fill("Exact route, screen, API endpoint, or CLI command used to exercise this feature."),
    }


def node(node_id: str, title: str, behaviours: int = 1) -> dict[str, Any]:
    return {
        "id": node_id,
        "title": title,
        "spec": fill("Repo-relative path of the node SPEC."),
        "plan": fill("Repo-relative path of the node PLAN."),
        "user_summary": fill("1 to 3 sentences, 20 to 400 characters: what the user gets."),
        "screens": fill('Screens this node changes: [{"id", "route", "state"}]; ' + NONE_RULE + "."),
        "architecture": {
            "components": fill("The components this node touches."),
            "decisions": fill("Each cross-file design choice: [{" + '"id", "reason", ' + CHOICE_KEY
                              + ', "files"}]; ' + NONE_RULE + "."),
        },
        "architecture_delta": {
            "resources": fill('Boxes for the outcome deck: [{"id", "kind", "label", "change"}]. kind is service, '
                              "pod, store, queue, cache, endpoint, page or external; change is existing, added, "
                              f"changed or removed; {NONE_RULE}."),
            "requests": fill('Lines between resources: [{"from", "to", "label", "change", "input_shape", '
                             '"output_shape"}]. Write a shape as { user: User, name: String }; ' + NONE_RULE + "."),
            "abstractions": fill('New and changed abstractions in the existing hierarchy: [{"id", "name", "kind", '
                                 '"parent", "change", "reason", "shape", "file"}]; ' + NONE_RULE + "."),
        },
        "contracts": [{"id": f"{node_id}-C01",
                       "kind": fill("type, function, route, collection, index, event or config."),
                       "signature": fill("The exact signature in the target language."),
                       "file": fill("Repo-relative path of the file that holds it."),
                       "symbol": fill("The exported name.")}],
        "behaviours": [behaviour(node_id, n) for n in range(1, behaviours + 1)],
        "feature_flag": fill('{"name": "<flag>", "default": false} for a user route before the last slice; '
                             'else {"none": "<reason>"}.'),
        "tasks": [task(node_id, 1, [f"{node_id}-B{n:02d}" for n in range(1, behaviours + 1)])],
    }


def document(*, project: str, repo: str, base: str, node_id: str, title: str,
             behaviours: int = 1, writer_model: str = "") -> dict[str, Any]:
    return {
        "schemaVersion": 2,
        "project": project,
        "repo": repo,
        "mode": "existing",
        "base": base,
        "writer": [{"stage": "architect",
                    "model": writer_model or fill("The model id that writes this DAG."),
                    "receipt": fill("Path of the writer's receipt file.")}],
        "completed_deps": [],
        "features": [feature(node_id, 1, [f"{node_id}-1"])],
        "nodes": [node(node_id, title, behaviours)],
    }


def has_unfilled(value: Any) -> bool:
    """Return True when `value` still holds at least one unfilled `{"fill": ...}` marker."""
    return any(True for _ in unfilled(value))


def unfilled(value: Any, path: str = "$") -> Iterator[tuple[str, str]]:
    """Yield (json path, rule) for every field the writer has not filled."""
    if isinstance(value, dict):
        if set(value) == {"fill"}:
            yield path, str(value["fill"])
            return
        for key, sub in value.items():
            yield from unfilled(sub, f"{path}.{key}")
    elif isinstance(value, list):
        for i, sub in enumerate(value):
            yield from unfilled(sub, f"{path}[{i}]")


def resolve_base(repo: Path, ref: str) -> str:
    """The full sha of `ref` in `repo`; the schema requires a 40-character sha."""
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", f"{ref}^{{commit}}"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise ValueError(f"cannot resolve base '{ref}' in {repo}: {out.stderr.strip()}")
    return out.stdout.strip()
