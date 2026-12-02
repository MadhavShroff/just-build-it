"""dag-lint: content checks of a DAG against the repository tree at its base commit.

`dag_loader` checks the SHAPE of a DAG (types, ids, deps, cycles). This module
checks that the DAG is TRUE of the repository it targets. Every check is
deterministic: it reads git objects at one commit and the DAG, and nothing else.

Checks (each finding carries its code):
  L001 owns-missing      An owned path that is not a glob does not exist at the base
                         commit, and no earlier task (by deps) creates it.
  L002 owns-unordered    Two tasks own an overlapping path, and neither task reaches
                         the other through deps. Same wave or not, the order is undefined.
  L003 acceptance-path   A repo-relative path in the acceptance command does not exist
                         at the base commit, no task up to this one owns it, and the task
                         does not list it in `read_only` (a v2 test file that the test-writer
                         stage creates before the implementer starts).
  L004 descriptor-file   A v2 test descriptor names a file that is not in the task's
                         `read_only` list, so no stage is set to create it and the
                         implementer could edit the test it must pass.
  L005 owns-prefix       An owned path is absent at the base commit, and an existing file's
                         path ENDS with "/<owned path>": the owned path lost a leading
                         directory (the R01-B4a case: the DAG named scripts/e01-census.mjs;
                         the file is tangram-backend/nest-backend/scripts/e01-census.mjs).
  L006 owns-same-name    An owned path is absent, not created by the task or an ancestor, and
                         a file with the same NAME exists elsewhere. Often a new file with a
                         common name (harness.ts, page.tsx); sometimes a wrong path.

  L016 service-unlisted  The acceptance command, or a test file that the task names (read_only,
                         behaviours[].tests[].file) and that exists at the base commit, contains a
                         variable name that a service EXPORTS in .jbi/services.json at the base
                         commit, and the task does not list that service. With no services.json,
                         L016 is quiet. This is the wave 5 case: acceptance read A01_MONGO_URI,
                         no task listed `mongo`, and nothing set the name.
  L017 test-only-unowned-prod-ref
                         A test-only task (every path in `owns` is a test/spec/e2e path) names a
                         missing production file in its goal, notes, acceptance, behaviours, or
                         test_cases that does not exist at the base commit and is not owned or
                         created by any ancestor dependency task.

Severity (`severity`): an ERROR stops a load or an edit; a WARNING is reported.
A v1 DAG cannot declare a created file, so on v1 only L005 is an error: it matched R01-B4a and none
of the 37 same-name hits in waves 5 to 7 (measured 2026-11-30 against origin/develop). On v2 every
rule except L002 is an error. L002 is a warning in both: the scheduler's file lease already keeps two
such tasks from running at once, and the finding reports the merge-order risk. L016 is an error in
both: a task that reads a service's variable and does not list the service cannot pass its acceptance.

An owned path that does not exist is legal only when an ancestor task owns it,
or when the task declares it in `creates` (the task makes the file itself).
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

from .waves import _owns_overlap, _paths_overlap

GLOB_CHARS = set("*?[")
# A token that looks like a repo-relative file path: has a "/" and a file
# extension, or is a known script directory reference. Flags and URLs are skipped.
_PATH_TOKEN = re.compile(r"^[A-Za-z0-9_.@-][A-Za-z0-9_./@-]*/[A-Za-z0-9_.@-]+\.[A-Za-z0-9]+$")


@dataclass(frozen=True)
class Finding:
    code: str
    task: str
    message: str
    path: str = ""

    def line(self) -> str:
        where = f" [{self.path}]" if self.path else ""
        return f"{self.code} {self.task}{where}: {self.message}"


ERROR, WARNING = "error", "warning"
_V2_ERRORS = {"L001", "L003", "L004", "L005", "L006", "L016", "L017", "L018"}
_V1_ERRORS = {"L005", "L016", "L018"}
_FORBIDDEN_ACCEPTANCE_ENV_RE = re.compile(
    r"(?:^|[\s;&|(])(NODE_OPTIONS|LD_PRELOAD|LD_LIBRARY_PATH|DYLD_INSERT_LIBRARIES)\s*=",
)
SERVICES_FILE = ".jbi/services.json"

_TEST_DIR_SEGMENTS = frozenset({"test", "tests", "__tests__", "e2e", "__mocks__", "fixtures"})
_TEST_FILE_SUFFIXES = (
    ".spec.ts", ".spec.tsx", ".spec.js", ".spec.cjs", ".spec.mjs",
    ".test.ts", ".test.tsx", ".test.js", ".test.cjs", ".test.mjs",
    ".e2e-spec.ts", ".e2e-spec.js",
)
_TEST_CONFIG_NAMES = re.compile(r"^(?:jest[^/]*\.json|playwright\.config\.[^/]+|vitest\.config\.[^/]+)$")
_DOC_PREFIXES = ("docs/", ".planning/")
_DOC_SUFFIXES = (".md", ".html", ".txt")
_INLINE_PATH_RE = re.compile(r"[`\"'(]*([A-Za-z0-9_.@-][A-Za-z0-9_./@-]*/[A-Za-z0-9_.@-]+\.[A-Za-z0-9]+)[`\"').,:;]*")


def severity(finding: "Finding", version: int) -> str:
    return ERROR if finding.code in (_V2_ERRORS if version >= 2 else _V1_ERRORS) else WARNING


class Tree:
    """The set of paths at one git commit, read once."""

    def __init__(self, repo: Path, commit: str):
        self.repo, self.commit = repo, commit
        out = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "--name-only", "-z", commit],
                             capture_output=True, check=True).stdout
        self.files = {p.decode() for p in out.split(b"\0") if p}
        self.dirs = {str(Path(f).parent) for f in self.files}
        for d in list(self.dirs):
            parts = Path(d).parts
            self.dirs.update(str(Path(*parts[:i])) for i in range(1, len(parts)))
        self._by_name: dict[str, list[str]] | None = None
        self._text: dict[str, str | None] = {}

    def read(self, path: str) -> str | None:
        """The text of `path` at the commit, or None when it is absent or not text."""
        if path not in self._text:
            text = None
            if path in self.files and getattr(self, "commit", "(memory)") != "(memory)":
                proc = subprocess.run(["git", "-C", str(self.repo), "cat-file", "blob", f"{self.commit}:{path}"],
                                      capture_output=True)
                if proc.returncode == 0:
                    text = proc.stdout.decode("utf-8", errors="replace")
            self._text[path] = text
        return self._text[path]

    def exports(self) -> dict[str, str]:
        """Each variable name that a service exports in .jbi/services.json -> the service name.
        Empty when the file is absent or unreadable (the run start reports a bad file)."""
        try:
            doc = json.loads(self.read(SERVICES_FILE) or "{}")
        except ValueError:
            return {}
        out: dict[str, str] = {}
        services = doc.get("services") if isinstance(doc, dict) else None
        for name, body in (services or {}).items() if isinstance(services, dict) else ():
            export = body.get("export") if isinstance(body, dict) else None
            for key in export or () if isinstance(export, dict) else ():
                if isinstance(key, str) and key:
                    out.setdefault(key, str(name))
        return out

    @classmethod
    def from_files(cls, files: Iterable[str]) -> "Tree":
        tree = cls.__new__(cls)
        tree.repo, tree.commit = Path("."), "(memory)"
        tree.files = set(files)
        tree.dirs = set()
        for f in tree.files:
            parts = Path(f).parts
            tree.dirs.update(str(Path(*parts[:i])) for i in range(1, len(parts)))
        tree._by_name = None
        tree._text = {}
        return tree

    def same_name(self, path: str) -> list[str]:
        """Files at other paths whose name equals the last segment of `path`."""
        if self._by_name is None:
            self._by_name = {}
            for f in self.files:
                self._by_name.setdefault(Path(f).name, []).append(f)
        name = Path(path.rstrip("/")).name
        return sorted(f for f in self._by_name.get(name, ()) if f != path)

    def exists(self, path: str) -> bool:
        p = path.rstrip("/")
        return p in self.files or p in self.dirs


def _is_glob(path: str) -> bool:
    return any(c in GLOB_CHARS for c in path)


def _ancestors(tasks: dict[str, dict]) -> dict[str, set[str]]:
    memo: dict[str, set[str]] = {}

    def walk(tid: str) -> set[str]:
        if tid not in memo:
            memo[tid] = set()
            acc: set[str] = set()
            for dep in tasks[tid].get("deps") or ():
                if dep in tasks:
                    acc.add(dep)
                    acc |= walk(dep)
            memo[tid] = acc
        return memo[tid]

    for tid in tasks:
        walk(tid)
    return memo


def _made_by(path: str, tid: str, tasks: dict[str, dict], anc: dict[str, set[str]]) -> bool:
    """True when the task itself declares `path` in `creates`, or an ancestor owns it."""
    if any(_paths_overlap(path, c) for c in tasks[tid].get("creates") or ()):
        return True
    return any(_owns_overlap([path], tasks[a].get("owns") or ()) for a in anc[tid])


def acceptance_paths(command: str) -> list[str]:
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        tokens = command.split()
    seen: list[str] = []
    for tok in tokens:
        tok = tok.split("=", 1)[1] if tok.startswith("--") and "=" in tok else tok
        if tok.startswith(("-", "/", "http:", "https:", "$")) or _is_glob(tok):
            continue
        if _PATH_TOKEN.match(tok) and tok not in seen:
            seen.append(tok)
    return seen


def _cwd_prefixes(command: str) -> list[str]:
    """`yarn --cwd X`, `npm --prefix X`, `cd X &&` make later paths relative to X."""
    found = re.findall(r"(?:--cwd|--prefix)[= ]\s*([^\s;&|]+)|(?:^|&&|;)\s*cd\s+([^\s;&|]+)", command)
    return [a or b for a, b in found]


def _test_files(task: dict[str, Any]) -> list[str]:
    files = [str(p) for p in task.get("read_only") or () if isinstance(p, str)]
    for behaviour in task.get("behaviours") or ():
        for test in (behaviour.get("tests") or ()) if isinstance(behaviour, dict) else ():
            if isinstance(test, dict) and isinstance(test.get("file"), str) and test["file"] not in files:
                files.append(test["file"])
    return files


_JEST_SETUP_KEYS = ("globalSetup", "globalTeardown", "setupFiles", "setupFilesAfterEnv", "testEnvironment")


def _jest_setup_files(command: str, tree: Tree) -> list[str]:
    """The setup files of each jest JSON config that the acceptance command names (`--config X.json`).

    A suite often reads a service variable only in its globalSetup (2026-11-30: A03-B6..B9 run
    `jest --config test/jest-a03.json`, whose globalSetup reads A01_MONGO_URI). `rootDir` is relative
    to the config file; `<rootDir>/` in a setup path is replaced by it. A path that is not in the
    tree is skipped. Only JSON configs are read; a JS config is code and is not run here."""
    found: list[str] = []
    prefixes = [""] + [pre.rstrip("/") + "/" for pre in _cwd_prefixes(command)]
    for path in acceptance_paths(command):
        if not path.endswith(".json"):
            continue
        for pre in prefixes:
            config_path = pre + path
            text = tree.read(config_path) if tree.exists(config_path) else None
            if text is None:
                continue
            try:
                doc = json.loads(text)
            except ValueError:
                break
            if not isinstance(doc, dict):
                break
            base = Path(config_path).parent
            root = Path(*(base / str(doc.get("rootDir") or ".")).parts)
            root_s = str(Path(*_normal(root.parts)))
            for key in _JEST_SETUP_KEYS:
                value = doc.get(key)
                for item in (value if isinstance(value, list) else [value]):
                    if not isinstance(item, str) or not item:
                        continue
                    rel = item.replace("<rootDir>", root_s)
                    rel = str(Path(*_normal((rel if item.startswith("<rootDir>") else str(base / rel)).split("/"))))
                    if tree.exists(rel) and rel not in found:
                        found.append(rel)
            break
    return found


def _normal(parts: Iterable[str]) -> list[str]:
    """Resolve "." and ".." in a repo-relative path without touching the disk."""
    out: list[str] = []
    for part in parts:
        if part in ("", "."):
            continue
        if part == "..":
            if out:
                out.pop()
            continue
        out.append(part)
    return out or ["."]


def _is_test_path(path: str) -> bool:
    clean = path.strip().lstrip("./")
    if not clean:
        return False
    parts = [p for p in clean.split("/") if p]
    if any(seg in _TEST_DIR_SEGMENTS for seg in parts[:-1]):
        return True
    name = parts[-1]
    if name in _TEST_DIR_SEGMENTS:
        return True
    return name.endswith(_TEST_FILE_SUFFIXES) or bool(_TEST_CONFIG_NAMES.match(name))


def _is_doc_path(path: str) -> bool:
    clean = path.strip().lstrip("./")
    return clean.startswith(_DOC_PREFIXES) or clean.endswith(_DOC_SUFFIXES)


def _is_test_only_task(task: dict[str, Any]) -> bool:
    owns = [str(p) for p in (task.get("owns") or ()) if isinstance(p, str) and p.strip()]
    return bool(owns) and all(_is_test_path(p) for p in owns)


def _referenced_text_paths(task: dict[str, Any]) -> list[str]:
    blobs: list[str] = []
    for key in ("goal", "notes", "acceptance"):
        val = task.get(key)
        if isinstance(val, str) and val:
            blobs.append(val)
    for beh in task.get("behaviours") or ():
        if isinstance(beh, dict):
            for key in ("description", "summary", "text", "name"):
                val = beh.get(key)
                if isinstance(val, str) and val:
                    blobs.append(val)
    for tc in task.get("test_cases") or ():
        if isinstance(tc, str) and tc:
            blobs.append(tc)
        elif isinstance(tc, dict):
            for val in tc.values():
                if isinstance(val, str) and val:
                    blobs.append(val)
    seen: list[str] = []
    for blob in blobs:
        for match in _INLINE_PATH_RE.finditer(blob):
            cand = match.group(1).lstrip("./")
            # Skip URLs (e.g., https://example.com/a/b.json matched after //)
            start = match.start(1)
            if start >= 3 and blob[max(0, start - 8):start].endswith("://"):
                continue
            if cand.startswith(("-", "/", "$")) or _is_glob(cand):
                continue
            if _PATH_TOKEN.match(cand) and cand not in seen:
                seen.append(cand)
    return seen


def test_only_unowned_prod_refs(
    task: dict[str, Any], tasks: dict[str, dict], anc: dict[str, set[str]], tree: Tree
) -> list[Finding]:
    """L017: a test-only task references a missing production path that no ancestor owns or creates."""
    if not _is_test_only_task(task):
        return []
    tid = task["id"]
    acc = str(task.get("acceptance") or "")
    prefixes = [""] + [p.rstrip("/") + "/" for p in _cwd_prefixes(acc)]
    owns = task.get("owns") or ()
    findings: list[Finding] = []
    for path in _referenced_text_paths(task):
        if _is_test_path(path) or _is_doc_path(path):
            continue
        candidates = [pre + path for pre in prefixes]
        if any(tree.exists(c) for c in candidates):
            continue
        if any(_made_by(c, tid, tasks, anc) or _owns_overlap([c], owns) for c in candidates):
            continue
        findings.append(Finding(
            "L017",
            tid,
            "test-only task references a missing production path that no dependency owns or creates",
            path,
        ))
    return findings


def unlisted_services(task: dict[str, Any], tree: Tree, exports: dict[str, str]) -> list[Finding]:
    """L016: a variable that a service exports appears in the acceptance command or a named test
    file at the base commit, and the task does not list that service."""
    listed = {str(n) for n in task.get("services") or () if isinstance(n, str)}
    wanted = {var: svc for var, svc in exports.items() if svc not in listed}
    if not wanted:
        return []
    pattern = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(v) for v in sorted(wanted, key=len, reverse=True))
                         + r")(?![A-Za-z0-9_])")
    sources = [("the acceptance command", str(task.get("acceptance") or ""))]
    sources += [(f, tree.read(f)) for f in _test_files(task) if tree.exists(f)]
    sources += [(f, tree.read(f)) for f in _jest_setup_files(str(task.get("acceptance") or ""), tree)
                if f not in {w for w, _ in sources}]
    findings: list[Finding] = []
    for where, text in sources:
        for var in dict.fromkeys(pattern.findall(text or "")):
            svc = wanted[var]
            findings.append(Finding("L016", task["id"], f"{where} reads {var}, which service '{svc}' exports "
                                    f"in {SERVICES_FILE}; the task does not list '{svc}' in services",
                                    where if where != "the acceptance command" else var))
    return findings


def lint_tasks(tasks_list: list[dict[str, Any]], tree: Tree) -> list[Finding]:
    tasks = {t["id"]: t for t in tasks_list}
    anc = _ancestors(tasks)
    findings: list[Finding] = []
    ids = list(tasks)
    exports = tree.exports()

    for tid in ids:
        task = tasks[tid]
        for own in task.get("owns") or ():
            if _is_glob(own) or tree.exists(own):
                continue
            elsewhere = tree.same_name(own)
            prefixed = [f for f in elsewhere if f.endswith("/" + own.rstrip("/"))]
            # `creates` alone never clears L005 (R01-B4a declared a create on the wrong path). A v2 task
            # clears it only by naming the exact existing file that it is not: owns[].distinct_from.
            if prefixed and (task.get("distinct_from") or {}).get(own) not in prefixed:
                findings.append(Finding("L005", tid, "owned path is absent at the base commit; the file "
                                        f"exists at {prefixed[0]} (a leading directory is missing)", own))
                continue
            if _made_by(own, tid, tasks, anc):
                continue
            if elsewhere:
                shown = ", ".join(elsewhere[:3]) + (f" and {len(elsewhere) - 3} more" if len(elsewhere) > 3 else "")
                findings.append(Finding("L006", tid, "owned path is absent at the base commit and not "
                                        f"declared as created; a file with the same name exists at {shown}", own))
                continue
            findings.append(Finding("L001", tid, "owned path is absent at the base commit; no ancestor "
                                    "owns it and the task does not list it in 'creates'", own))

        acc = str(task.get("acceptance") or "")
        for m_env in _FORBIDDEN_ACCEPTANCE_ENV_RE.finditer(acc):
            var_name = m_env.group(1)
            findings.append(Finding(
                "L018", tid,
                f"acceptance command sets {var_name}=, which the bash fence refuses; remove it",
                var_name,
            ))
        prefixes = [""] + [p.rstrip("/") + "/" for p in _cwd_prefixes(acc)]
        for path in acceptance_paths(acc):
            candidates = [pre + path for pre in prefixes]
            if any(tree.exists(c) for c in candidates):
                continue
            if any(_made_by(c, tid, tasks, anc) or _owns_overlap([c], task.get("owns") or ())
                   or c in (task.get("read_only") or ()) for c in candidates):
                continue
            findings.append(Finding("L003", tid, "acceptance names a path that is absent at the base "
                                    "commit and no task up to this one owns it", path))

        read_only = set(task.get("read_only") or ())
        for behaviour in task.get("behaviours") or ():
            for test in behaviour.get("tests") or () if isinstance(behaviour, dict) else ():
                if test.get("file") and test["file"] not in read_only:
                    findings.append(Finding("L004", tid, "the test descriptor file is not in the task's "
                                            "read_only list", test["file"]))

        if exports:
            findings.extend(unlisted_services(task, tree, exports))

        findings.extend(test_only_unowned_prod_refs(task, tasks, anc, tree))

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if b in anc[a] or a in anc[b]:
                continue
            if _owns_overlap(tasks[a].get("owns") or (), tasks[b].get("owns") or ()):
                shared = sorted({x for x in tasks[a].get("owns") or () for y in tasks[b].get("owns") or ()
                                 if _paths_overlap(x, y)})
                shown = ", ".join(shared[:3]) + (f" and {len(shared) - 3} more" if len(shared) > 3 else "")
                findings.append(Finding("L002", a, f"owns overlap with '{b}' on {shown}, and deps do not "
                                        "order the two tasks", b))
    return findings


def check(tasks: list[dict[str, Any]], *, repo: str | Path, base: str, version: int) -> tuple[list[Finding], list[Finding]]:
    """The one lint entry point for JBI's pipeline. Returns (errors, warnings).

    `repo` must be a git repository that holds `base`; a caller with no tree passes a
    `Tree.from_files` result to `lint_tasks` instead. Raises `TreeUnavailable` when the base
    commit cannot be read, so a caller decides whether that stops it."""
    try:
        tree = Tree(Path(repo).expanduser(), base)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = exc.stderr.decode().strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        raise TreeUnavailable(f"cannot read base '{base}' in {repo}: {detail}") from exc
    findings = lint_tasks(tasks, tree)
    errors = [f for f in findings if severity(f, version) == ERROR]
    return errors, [f for f in findings if f not in errors]


class TreeUnavailable(RuntimeError):
    """The base commit cannot be read, so no content check can run."""


def describe(errors: list[Finding], limit: int = 12) -> str:
    """One message that names each rule id and path, for a refusal or a repair prompt."""
    lines = [f.line() for f in errors[:limit]]
    if len(errors) > limit:
        lines.append(f"... {len(errors) - limit} more")
    return f"dag-lint: {len(errors)} error(s):\n  " + "\n  ".join(lines)


def lint(source: str | Path, *, repo: Path | None = None, base: str | None = None) -> list[Finding]:
    from . import dag_loader                      # the loader imports this module
    doc = dag_loader.load_document(source)
    repo = Path(repo or doc.get("repo") or ".").expanduser()
    base = base or str(doc.get("base") or "HEAD")
    return lint_tasks(doc["tasks"], Tree(repo, base))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jbi dag-lint", description=__doc__.splitlines()[0])
    ap.add_argument("dag", type=Path)
    ap.add_argument("--repo", type=Path, help="repository (default: the DAG 'repo' field)")
    ap.add_argument("--base", help="commit to check against (default: the DAG 'base' field, else HEAD)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    from . import dag_loader                      # the loader imports this module
    try:
        findings = lint(args.dag, repo=args.repo, base=args.base)
    except dag_loader.Invalid as exc:
        print(f"dag-lint: the DAG is invalid before content checks: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"dag-lint: cannot read the base commit: {exc.stderr.decode().strip()}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps([asdict(f) for f in findings], indent=1))
    else:
        for f in findings:
            print(f.line())
        print(f"dag-lint: {len(findings)} finding(s)" if findings else "dag-lint: clean")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
