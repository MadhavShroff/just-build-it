"""Typed DAG loader backed by `~/src/devloop-cli/wave-compiler`.

Imports the canonical `wave-compiler` module as a library instead of duplicating its
restricted-YAML parser, schema validator, or Kahn cycle detector, and also normalizes
`.planning/.../dag.json` files (including per-node `subtasks` / `batches` expansion)
through the same validator before emitting a `jbi.waves` plan dictionary.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import pwd
from pathlib import Path
from types import ModuleType
from typing import Any

from . import dag_v2, waves
from .protocol import ProtocolError



def _account_home() -> Path:
    """The home folder of the account. `HOME` can name another folder, for example in a test or a sandbox."""
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except KeyError:
        return Path.home()


WAVE_COMPILER_PATH = Path(os.environ.get("JBI_WAVE_COMPILER", _account_home() / "src/devloop-cli/wave-compiler"))


def _load_wave_compiler(path: Path = WAVE_COMPILER_PATH) -> ModuleType:
    """Load `wave-compiler` and register the optional task `reads` list field on `KIND`."""
    loader = importlib.machinery.SourceFileLoader("wave_compiler", str(path))
    spec = importlib.util.spec_from_loader("wave_compiler", loader)
    if spec is None:
        raise RuntimeError(f"Cannot load wave-compiler from {path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    if isinstance(getattr(module, "KIND", None), dict):
        module.KIND.setdefault("reads", "list")
    return module


wave_compiler = _load_wave_compiler()


class Invalid(ProtocolError, wave_compiler.Invalid):
    """A malformed or contradictory DAG file."""

    def __init__(self, message: str, **details: Any):
        ProtocolError.__init__(self, "conflict", message, **details)
        wave_compiler.Invalid.__init__(self, message)


def _wrap_invalid(exc: Exception) -> Invalid:
    msg = str(exc)
    if msg.startswith("dependency cycle: "):
        cycle = [part.strip() for part in msg.removeprefix("dependency cycle: ").split("->")]
        return Invalid(msg, cycle=cycle)
    return Invalid(msg)


def parse(text: str) -> dict[str, Any]:
    """Parse restricted-YAML text by calling `wave_compiler.parse`."""
    try:
        return wave_compiler.parse(text)
    except wave_compiler.Invalid as exc:
        raise _wrap_invalid(exc) from exc


def validate(doc: dict[str, Any]) -> dict[str, Any]:
    """Validate a parsed DAG document and verify it is acyclic via `wave_compiler`."""
    raw_tasks = doc.get("tasks") if isinstance(doc, dict) else None
    if isinstance(raw_tasks, list):
        for raw_task in raw_tasks:
            if isinstance(raw_task, dict) and "acceptance" in raw_task:
                acc = raw_task["acceptance"]
                if not isinstance(acc, str) or not acc.strip():
                    tid = raw_task.get("id") or "?"
                    raise Invalid(f"task '{tid}' field 'acceptance' must be a non-empty string")
    try:
        validated = wave_compiler.validate(doc)
        wave_compiler.kahn(validated["tasks"])
    except wave_compiler.Invalid as exc:
        raise _wrap_invalid(exc) from exc
    for task in validated["tasks"]:
        acc = task.get("acceptance")
        if not isinstance(acc, str) or not acc.strip():
            tid = task.get("id") or "?"
            raise Invalid(f"task '{tid}' field 'acceptance' must be a non-empty string")
        if "reads" in task and task["reads"] is not None:
            raw_reads = task["reads"]
            if not isinstance(raw_reads, list):
                raise Invalid(f"task '{task['id']}' field 'reads' must be a list of paths")
            for path in raw_reads:
                if (not isinstance(path, str) or not path.strip()
                        or path.startswith("/") or "\\" in path or ".." in path.split("/")):
                    raise Invalid(f"task '{task['id']}' reads invalid path '{path}'")
            if len(set(raw_reads)) != len(raw_reads):
                raise Invalid(f"task '{task['id']}' repeats a reads path")
        task.setdefault("components", [])
    return validated


def kahn(tasks: list[dict[str, Any]]) -> tuple[dict[str, int], list[str]]:
    """Compute Kahn topological levels in task order via `wave_compiler.kahn`."""
    try:
        return wave_compiler.kahn(tasks)
    except wave_compiler.Invalid as exc:
        raise _wrap_invalid(exc) from exc


def main(argv: list[str] | None = None) -> int:
    """Run the `wave-compiler` CLI entry point directly."""
    return int(wave_compiler.main(argv))


def _normalize_json_node(node: Any) -> dict[str, Any]:
    if not isinstance(node, dict):
        raise Invalid("each DAG node must be a JSON object")
    out = dict(node)
    if "goal" not in out or not isinstance(out.get("goal"), str) or not out["goal"].strip():
        title = out.get("title") if isinstance(out.get("title"), str) else ""
        plan_path = out.get("path") if isinstance(out.get("path"), str) else ""
        spec_path = out.get("spec") if isinstance(out.get("spec"), str) else ""
        if title and plan_path and spec_path:
            out["goal"] = f"Implement {title} ({plan_path}; spec {spec_path})."
        elif title and plan_path:
            out["goal"] = f"Implement {title} ({plan_path})."
        elif title:
            out["goal"] = title
    if "acceptance" in out:
        raw_acc = out["acceptance"]
        if not isinstance(raw_acc, str) or not raw_acc.strip():
            tid = out.get("id") or "?"
            raise Invalid(f"task '{tid}' field 'acceptance' must be a non-empty string")
    else:
        out["acceptance"] = "true"
    out.setdefault("deps", [])
    out.setdefault("owns", [])
    out.setdefault("components", [])
    _validate_override(out)
    return out


# A node may pin the model and provider its stages run on (founder order
# 2026-11-17: "a way to attach a particular dag node to a particular model and
# provider"). It is a routing choice, never a speed choice: the scheduler still
# defaults to the account preference, and an override names one provider for one node.
_OVERRIDE_KEYS = ("prefer", "pin", "profile")
_PROVIDERS = ("agy", "glm", "claude", "codex", "openai-compatible", "simulator")


def _validate_override(node: dict[str, Any]) -> None:
    """Refuse a malformed override, so a typo cannot silently fall back to the account preference.

    A silent fallback is the dangerous case: a node meant for agy would run on
    whatever the account preference names, and nothing would say so.
    """
    override = node.get("override")
    if override is None:
        return
    tid = node.get("id") or "?"
    if not isinstance(override, dict):
        raise Invalid(f"task {tid}: override must be an object, not {type(override).__name__}")
    unknown = sorted(set(override) - set(_OVERRIDE_KEYS))
    if unknown:
        raise Invalid(f"task {tid}: override names unknown key(s) {', '.join(unknown)}; "
                      f"allowed: {', '.join(_OVERRIDE_KEYS)}")
    prefer, pin = override.get("prefer"), override.get("pin")
    if prefer is not None and pin is not None:
        raise Invalid(f"task {tid}: override holds both prefer and pin; a task takes one "
                      f"or the other, because a pin is a hard rule and a preference is not")
    if prefer is not None:
        if not isinstance(prefer, list) or not prefer:
            raise Invalid(f"task {tid}: override.prefer must be a non-empty list")
        for item in prefer:
            if not isinstance(item, dict) or not item.get("provider"):
                raise Invalid(f"task {tid}: each override.prefer entry needs a provider")
            _check_provider(tid, item.get("provider"), "prefer")
    if pin is not None:
        if not isinstance(pin, dict):
            raise Invalid(f"task {tid}: override.pin must be an object")
        _check_provider(tid, pin.get("provider"), "pin")
        if not isinstance(pin.get("model"), str) or not pin["model"].strip():
            raise Invalid(f"task {tid}: override.pin needs a model, because a pin waits for "
                          f"one exact model rather than a tier")
    if override.get("profile") is not None and not isinstance(override["profile"], str):
        raise Invalid(f"task {tid}: override.profile must be a string")


def _check_provider(tid: str, provider: Any, where: str) -> None:
    if not isinstance(provider, str) or provider not in _PROVIDERS:
        raise Invalid(f"task {tid}: override.{where} provider {provider!r} is not one of "
                      f"{', '.join(_PROVIDERS)}")


def expand_node_subtasks(nodes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Expand any node with `subtasks` or `batches` into child tasks that inherit parent `deps`."""
    raw_sub_counts: dict[str, int] = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise Invalid("each DAG node must be a JSON object")
        subs = node.get("subtasks") if "subtasks" in node else node.get("batches")
        if subs is None:
            continue
        if not isinstance(subs, list) or not subs:
            raise Invalid(f"node '{node.get('id', '?')}' subtasks/batches must be a non-empty list")
        for sub in subs:
            if not isinstance(sub, dict):
                raise Invalid(f"node '{node.get('id', '?')}' subtask must be an object")
            sid = str(sub.get("id") or "").strip()
            if sid:
                raw_sub_counts[sid] = raw_sub_counts.get(sid, 0) + 1

    expanded_by_parent: dict[str, list[str]] = {}
    prepared: list[tuple[dict[str, Any], list[dict[str, Any]] | None]] = []

    for node in nodes:
        norm_parent = _normalize_json_node(node)
        pid = str(norm_parent.get("id") or "")
        subs = node.get("subtasks") if "subtasks" in node else node.get("batches")
        if not subs:
            prepared.append((norm_parent, None))
            continue

        alias_map: dict[str, str] = {}
        child_specs: list[tuple[dict[str, Any], str, str]] = []
        for sub in subs:
            raw_id = str(sub.get("id") or "").strip()
            if not raw_id:
                raise Invalid(f"node '{pid}' has a subtask missing 'id'")
            batch_code = str(sub.get("batch") or raw_id).strip()
            if raw_sub_counts.get(raw_id, 0) > 1 and not raw_id.startswith((f"{pid}-", f"{pid}_")):
                full_id = f"{pid}-{raw_id}"
            else:
                full_id = raw_id
            alias_map[raw_id] = full_id
            alias_map[batch_code] = full_id
            alias_map[f"{pid}-{batch_code}"] = full_id
            child_specs.append((sub, full_id, batch_code))

        parent_deps = [str(d) for d in (norm_parent.get("deps") or ())]
        children: list[dict[str, Any]] = []
        child_ids: list[str] = []

        for sub, full_id, batch_code in child_specs:
            raw_deps = sub.get("deps")
            if raw_deps is None:
                raise Invalid(f"subtask '{full_id}' is missing field 'deps'")
            if not isinstance(raw_deps, list) or not all(isinstance(d, str) for d in raw_deps):
                raise Invalid(f"subtask '{full_id}' field 'deps' must be a list of strings")
            resolved_sub_deps = [alias_map.get(d, d) for d in raw_deps]
            combined_deps: list[str] = list(parent_deps)
            for dep in resolved_sub_deps:
                if dep not in combined_deps:
                    combined_deps.append(dep)

            if "acceptance" in sub:
                sub_acc = sub["acceptance"]
                if not isinstance(sub_acc, str) or not sub_acc.strip():
                    raise Invalid(f"subtask '{full_id}' field 'acceptance' must be a non-empty string")
                child_acceptance = sub_acc
            else:
                child_acceptance = norm_parent.get("acceptance") or "true"

            child_raw = {
                **{k: v for k, v in norm_parent.items() if k not in ("subtasks", "batches", "wave")},
                **sub,
                "id": full_id,
                "node": sub.get("node") or pid,
                "batch": batch_code,
                "deps": combined_deps,
                "owns": list(sub.get("owns") if "owns" in sub else (norm_parent.get("owns") or ())),
                "acceptance": child_acceptance,
            }
            if "reads" in sub:
                child_raw["reads"] = list(sub["reads"]) if isinstance(sub["reads"], list) else sub["reads"]
            elif "reads" in norm_parent:
                child_raw["reads"] = (
                    list(norm_parent["reads"]) if isinstance(norm_parent["reads"], list) else norm_parent["reads"]
                )
            if "goal" not in sub or not str(sub.get("goal") or "").strip():
                child_raw["goal"] = str(sub.get("title") or norm_parent.get("goal") or full_id)
            children.append(_normalize_json_node(child_raw))
            child_ids.append(full_id)

        expanded_by_parent[pid] = child_ids
        prepared.append((norm_parent, children))

    if not expanded_by_parent:
        return [parent for parent, _ in prepared], False

    out_tasks: list[dict[str, Any]] = []
    for parent, children in prepared:
        items_to_emit = children if children is not None else [parent]
        for item in items_to_emit:
            rewritten_deps: list[str] = []
            for dep in item.get("deps") or ():
                if dep in expanded_by_parent:
                    for expanded_id in expanded_by_parent[dep]:
                        if expanded_id not in rewritten_deps:
                            rewritten_deps.append(expanded_id)
                elif dep not in rewritten_deps:
                    rewritten_deps.append(dep)
            item["deps"] = rewritten_deps
            out_tasks.append(item)

    return out_tasks, True


def parse_dag_json(text: str) -> dict[str, Any]:
    """Parse a `.planning/.../dag.json` document, expand subtasks/batches, and validate it."""
    try:
        raw = json.loads(text)
    except ValueError as error:
        raise Invalid(f"invalid DAG JSON: {error.args[0]}") from error
    if not isinstance(raw, dict):
        raise Invalid("DAG JSON root must be an object")
    if raw.get("schemaVersion") == 2:
        # Schema v2 (docs/DAG-WRITER-REQUIREMENTS.md R1): the schema is enforced,
        # then the nodes flatten to the task list the scheduler runs.
        try:
            tasks, expanded = dag_v2.load(raw), False
        except dag_v2.Invalid as exc:
            raise Invalid(str(exc)) from exc
    else:
        raw_items = raw.get("nodes") if "nodes" in raw else raw.get("tasks")
        if isinstance(raw_items, dict):
            order = raw.get("order") if isinstance(raw.get("order"), list) else list(raw_items)
            items = [raw_items[tid] for tid in order if tid in raw_items]
        elif isinstance(raw_items, list):
            items = raw_items
        else:
            raise Invalid("DAG JSON must contain a 'nodes' or 'tasks' list")
        tasks, expanded = expand_node_subtasks(items)
    completed_list: list[str] = []
    has_completed_key = False
    for ckey in ("completed_deps", "satisfied_deps", "external_completed_deps"):
        if ckey in raw and raw[ckey] is not None:
            has_completed_key = True
            cval = raw[ckey]
            if not isinstance(cval, list) or not all(isinstance(d, str) for d in cval):
                raise Invalid(f"field '{ckey}' must be a list of strings")
            for dep in cval:
                if dep not in completed_list:
                    completed_list.append(dep)
    if has_completed_key:
        completed_set = set(completed_list)
        active_ids = {str(t.get("id") or "") for t in tasks if isinstance(t, dict)}
        for task in tasks:
            deps = task.get("deps")
            if isinstance(deps, list):
                upstream = [d for d in deps if d in completed_set and d not in active_ids]
                if upstream:
                    existing_upstream = list(task.get("upstream_deps") or ())
                    for dep in upstream:
                        if dep not in existing_upstream:
                            existing_upstream.append(dep)
                    task["upstream_deps"] = existing_upstream
                    task["deps"] = [d for d in deps if d not in completed_set or d in active_ids]
    _apply_pending_deps(raw, tasks)
    explicit_waves = raw.get("wave_groups") if "wave_groups" in raw else raw.get("waves")
    # A subtask-expanded doc never keeps manual waves: the groups name parent ids
    # the expansion replaced, so the plan recomputes its waves (auto).
    named_mode = str(raw.get("waves") or "").strip().lower()
    if named_mode in ("auto", "explicit") and not expanded:
        waves_mode = named_mode          # the author named the mode; keep it
    elif isinstance(explicit_waves, list) and not expanded:
        waves_mode = "explicit"
    else:
        waves_mode = "auto"
    # Manual wave_groups ride along in explicit and in auto mode alike: the
    # compiler honors the author's grouping whenever it is usable (M1). The
    # wave-compiler schema requires wave_groups under 'explicit' and refuses
    # them under 'auto': explicit groups validate inside the document, auto
    # groups attach only after its validation ran.
    manual_groups: list[list[str]] | None = None
    if isinstance(explicit_waves, list) and not expanded and ("wave_groups" in raw or waves_mode == "explicit"):
        manual_groups = [list(g) for g in explicit_waves]
    doc: dict[str, Any] = {
        "project": str(raw.get("project") or raw.get("name") or "dag"),
        "repo": str(raw.get("repo") or raw.get("target") or "."),
        "mode": str(raw.get("mode") if raw.get("mode") in ("new", "existing") else "existing"),
        "waves": waves_mode,
        "tasks": tasks,
    }
    # The DAG names the branch every task cuts from ("base") and the branch where
    # verified work lands ("branch"). The --base/--branch flags outrank these.
    if str(raw.get("base") or "").strip():
        doc["base"] = str(raw["base"]).strip()
    if str(raw.get("branch") or "").strip():
        doc["branch"] = str(raw["branch"]).strip()
    if raw.get("schemaVersion") == 2:
        doc["schemaVersion"] = 2
    if manual_groups is not None and waves_mode == "explicit":
        doc["wave_groups"] = manual_groups
    validated = validate(doc)
    if manual_groups is not None and "wave_groups" not in validated:
        validated["wave_groups"] = manual_groups
    if "features" in raw:
        validated["features"] = raw["features"]
    if has_completed_key:
        validated["completed_deps"] = completed_list
    if "pending_deps" in raw and raw["pending_deps"] is not None:
        validated["pending_deps"] = list(raw["pending_deps"])
    return validated


def _apply_pending_deps(raw: dict[str, Any], tasks: list[dict[str, Any]]) -> None:
    """Hold every task that waits on a task outside this file that has not merged yet.

    `pending_deps` lists such ids. A dependency on one of them resolves (so the file loads), and
    the task and every task after it start as "paused" with a `hold` naming the ids. The
    scheduler never offers a paused task (`waves.ready_tasks`); `task.resume` releases it once the
    outside task has merged. Without this, a writer must either list an unmerged task as completed
    (the wave could start before it lands) or cut the task and its whole downstream chain."""
    pending = raw.get("pending_deps")
    if pending is None:
        return
    if not isinstance(pending, list) or not all(isinstance(d, str) and d for d in pending):
        raise Invalid("field 'pending_deps' must be a list of task ids")
    pending_set = set(pending)
    active_ids = {str(t.get("id") or "") for t in tasks if isinstance(t, dict)}
    clash = sorted(pending_set & active_ids)
    if clash:
        raise Invalid(f"'pending_deps' names a task in this file: {', '.join(clash)}")
    completed = set(raw.get("completed_deps") or ()) | set(raw.get("satisfied_deps") or ()) | set(
        raw.get("external_completed_deps") or ()
    )
    both = sorted(pending_set & completed)
    if both:
        raise Invalid(f"a task id is in both 'pending_deps' and 'completed_deps': {', '.join(both)}")
    by_id = {t["id"]: t for t in tasks}
    held: dict[str, set[str]] = {}
    for task in tasks:
        waits = [d for d in task.get("deps") or () if d in pending_set]
        if waits:
            held[task["id"]] = set(waits)
            task["upstream_deps"] = list(dict.fromkeys([*(task.get("upstream_deps") or ()), *waits]))
            task["deps"] = [d for d in task["deps"] if d not in pending_set]
    changed = True
    while changed:                                  # a hold travels to every later task
        changed = False
        for task in tasks:
            inherited = set().union(*(held.get(d, set()) for d in task.get("deps") or ()))
            if inherited - held.get(task["id"], set()):
                held[task["id"]] = held.get(task["id"], set()) | inherited
                changed = True
    for tid, waits in held.items():
        by_id[tid]["status"] = "paused"
        by_id[tid]["hold"] = "waits for " + ", ".join(sorted(waits)) + " to merge"


def _read_source(source: str | Path) -> tuple[str, bool]:
    """Return (text, is_json) from a Path, a file path string, or raw DAG text."""
    if isinstance(source, Path):
        path: Path | None = source.expanduser()
    elif isinstance(source, str) and "\n" not in source and not source.lstrip().startswith(("{", "[")):
        path = Path(source).expanduser()
    else:
        path = None
    if path is not None:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise Invalid(f"cannot read {path}: {exc.strerror}") from exc
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise Invalid("file is not valid UTF-8") from exc
        is_json = path.suffix.lower() == ".json" or text.lstrip().startswith(("{", "["))
        return text, is_json
    text = str(source)
    return text, text.lstrip().startswith(("{", "["))


def load_document(source: str | Path) -> dict[str, Any]:
    """Load and validate a restricted-YAML or `.planning/.../dag.json` DAG document."""
    text, is_json = _read_source(source)
    if is_json:
        return parse_dag_json(text)
    return validate(parse(text))


def load_tasks(source: str | Path) -> list[dict[str, Any]]:
    """Return the validated task list ready for `jbi.waves.compile_plan`."""
    return load_document(source)["tasks"]


def validate_strict_spec(tasks: list[dict[str, Any]]) -> None:
    """Enforce self-contained execution spec fields (self-contained spec check)."""
    context_keys = ("contracts", "invariants", "test_cases", "done_criteria", "spec_details")
    for task in tasks:
        tid = str(task.get("id") or "?")
        goal = str(task.get("goal") or "").strip()
        if len(goal) < 20:
            raise Invalid(f"task '{tid}' strict spec requires a detailed 'goal' (>= 20 chars)", task=tid)
        owns = [p for p in (task.get("owns") or ()) if isinstance(p, str) and p.strip()]
        if not owns:
            raise Invalid(f"task '{tid}' strict spec requires at least one declared 'owns' path", task=tid)
        acc = str(task.get("acceptance") or "").strip()
        if not acc or acc == "true":
            raise Invalid(f"task '{tid}' strict spec requires a real executable 'acceptance' command", task=tid)
        if not any(task.get(k) for k in context_keys):
            raise Invalid(
                f"task '{tid}' strict spec requires at least one of {', '.join(context_keys)}",
                task=tid,
            )


def load(source: str | Path, *, revision: int = 1, strict_spec: bool = False,
         forbid_wave_owns_conflicts: bool = False) -> dict[str, Any]:
    """Load a DAG from `source` and return the compiled `plan` dict for the state document."""
    doc = load_document(source)
    if strict_spec:
        validate_strict_spec(doc["tasks"])
    plan = waves.compile_plan(doc["tasks"], revision)
    # Manual groups apply in explicit and in auto mode alike (M1); unnamed tasks
    # keep the dependency-order waves compile_plan computed for them.
    if doc.get("wave_groups"):
        groups = [list(group) for group in doc["wave_groups"]]
        plan["waves"] = groups
        for number, group in enumerate(groups, start=1):
            for tid in group:
                if tid in plan["tasks"]:
                    plan["tasks"][tid]["wave"] = number
    if "features" in doc:
        plan["features"] = doc["features"]
    if "completed_deps" in doc:
        plan["completed_deps"] = list(doc["completed_deps"])
    if forbid_wave_owns_conflicts:
        from . import tracking
        target = Path(doc.get("repo") or ".").expanduser()
        additive = tracking.load_additive_paths(target) if target.is_dir() else ()
        conflicts = waves.detect_wave_owns_conflicts(plan, additive=additive)
        if conflicts:
            first = conflicts[0]
            raise Invalid(
                f"wave {first['wave']} has overlapping owns between {first['task_a']} and {first['task_b']}",
                conflicts=conflicts,
            )
    return plan


load_plan = load


def lint_document(doc: dict[str, Any], *, repo: str | Path | None = None, base: str | None = None,
                  version: int | None = None, new_plan: bool = False) -> tuple[list, list]:
    """Run dag-lint on a loaded document against its repo and base (docs/DAG-WRITER-REQUIREMENTS.md R2).

    Returns (errors, warnings). A document whose repo is not a git repository, or that names no
    base, still runs feature-completeness checks when `features` is present, and otherwise returns
    ([], []). A base that cannot be read raises `Invalid`, because a DAG that names a base JBI
    cannot read is itself wrong."""
    from . import dag_lint
    ver = int(version or doc.get("schemaVersion") or 1)
    features = doc["features"] if "features" in doc else dag_lint.OMITTED
    completed_deps = doc.get("completed_deps")
    pending_deps = doc.get("pending_deps")
    target = Path(repo or doc.get("repo") or ".").expanduser()
    commit = base or doc.get("base")
    if not commit or not (target / ".git").exists():
        if features is not dag_lint.OMITTED:
            return dag_lint.check_features(
                doc["tasks"],
                features=features,
                completed_deps=completed_deps,
                pending_deps=pending_deps,
                version=ver,
            )
        return [], []
    try:
        return dag_lint.check(
            doc["tasks"],
            repo=target,
            base=str(commit),
            version=ver,
            features=features,
            completed_deps=completed_deps,
            pending_deps=pending_deps,
            new_plan=new_plan,
        )
    except dag_lint.TreeUnavailable as exc:
        raise Invalid(str(exc)) from exc


def refuse_lint_errors(doc: dict[str, Any], **kwargs: Any) -> list:
    """Raise `Invalid` naming each lint ERROR (rule id and path); return the warnings.

    Always runs in new-plan mode so L002, L033 and L038 refuse a new DAG before execution starts."""
    from . import dag_lint, tracking
    target = Path(kwargs.get("repo") or doc.get("repo") or ".").expanduser()
    commit = kwargs.get("base") or doc.get("base")
    has_tree = bool(commit and (target / ".git").exists())
    errors, warnings = lint_document(doc, new_plan=True, **kwargs)
    if not has_tree:
        ver = int(kwargs.get("version") or doc.get("schemaVersion") or 1)
        additive = tracking.load_additive_paths(target) if target.is_dir() else ()
        extra = [
            *dag_lint.owns_conflicts(doc["tasks"], additive=additive),
            *dag_lint.task_size(doc["tasks"]),
            *dag_lint.task_oversized_risk(doc["tasks"], tree=None),
        ]
        for finding in extra:
            (errors if dag_lint.severity(finding, ver, new_plan=True) == dag_lint.ERROR else warnings).append(finding)
    if errors:
        raise Invalid(dag_lint.describe(errors), lint=[f.line() for f in errors])
    return warnings
