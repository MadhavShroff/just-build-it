"""dag-lint: content checks of a DAG against the repository tree at its base commit.

`dag_loader` checks the SHAPE of a DAG (types, ids, deps, cycles). This module
checks that the DAG is TRUE of the repository it targets. Every check is
deterministic: it reads git objects at one commit and the DAG, and nothing else.

Checks (each finding carries its code):
  L001 owns-missing      An owned path that is not a glob does not exist at the base
                         commit, and no earlier task (by deps) creates it.
  L002 owns-unordered    Two tasks own an overlapping non-additive path, neither task reaches
                         the other through deps, and neither carries `allow_conflict_reason`.
                         ERROR on a NEW plan (DAG load or `task.add`); WARNING on a stored plan
                         that resumes. Also reported in cross-run mode (`--against-active-runs`)
                         when a task overlaps a live claim of a run in flight.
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

  L019 done-criteria-not-run   A case id in done_criteria/test_cases (W02-T16) that no file named or selected by
                         the acceptance command contains, or an acceptance that runs only a typecheck.
  L020 unavailable-reviewer    Text asks for Astra, Codex, GPT or Gemini reviews, or for the task's own review file.
  L021 phantom-capability      Text needs a "fixture provider" or "mock server" that no task or service provides.
  L022 open-choice             TBD, unfinished marker, decide, either/or, ask the founder, option A/B, a question mark.
  L023 secret-without-needs-env  Real credentials are read and the task lists no `needs_env`.
  L024 ci-gate-edit            The task owns scripts/ci, scripts/lib/ci-*, .github/** or jest projects, with no
                         `ci_machinery: true`.
  L025 own-mechanism           (warning) The task builds its own lease, outbox, receipt or grant.
  L026 features-missing        (warning) Top-level 'features' is omitted (legacy DAG compatibility).
  L027 feature-invalid         Top-level 'features' is empty, malformed, missing required fields, or has unfilled markers.
  L028 feature-split-task      A feature lists a task id outside this DAG (feature split across DAGs).
  L029 feature-orphan-task     A task in this DAG is not covered by any declared feature.
  L030 feature-external-dep    A task depends on an external task id not listed in completed_deps.
  L031 prereq-missing          A declared founder prerequisite (key, env var, or console setup) is not ready.
  L032 god-file-unsplit        (warning) `owns` lists a known god-file without a sibling handler file.
  L033 task-too-large          A NEW task owns more than 12 paths and gives no `size_reason`.
  L034 task-large              (warning) A NEW task owns more than 8 paths. L033, L034 and L038 never
                         run on a stored plan (`task_size`, `task_oversized_risk`), so a plan that
                         already runs still resumes.
  L035 owns-pairing            (warning) `owns` lists a file that normally requires a paired companion file.
  L038 task-oversized-risk     A NEW task is oversized when it owns paths in more than 4 top-level
                         subsystems (escape: `size_reason`), lists `backend` and `ui` (or `ui-prod`)
                         with more than 2 other services (escape: `size_reason`), or owns a file of
                         more than 4,000 lines that carries a line-count pin without `split_plan`.
  R15 (docs/DAG-WRITER-REQUIREMENTS.md): L019, L020, L022, L023, L024 are errors on v2 and warnings on v1;
  L021 and L025 are warnings on both. `jbi dag-lint --questions` turns L020 to L023 into founder questions.

Severity (`severity`): an ERROR stops a load or an edit; a WARNING is reported.
A v1 DAG cannot declare a created file, so on v1 only L005 is an error among path rules: it matched
R01-B4a and none of the 37 same-name hits in waves 5 to 7 (measured 2026-11-30 against origin/develop).
On a stored plan that resumes (`new_plan=False`), L002 stays a warning on v1 and v2, and L033/L034/L038
never run. On a new plan (`new_plan=True`: DAG load, `task.add`, default `jbi dag-lint`), L002, L033 and
L038 are errors on both v1 and v2. L016 is an error in both: a task that reads a service's variable and
does not list the service cannot pass its acceptance.

An owned path that does not exist is legal only when an ancestor task owns it,
or when the task declares it in `creates` (the task makes the file itself).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

from . import dag_template
from .dag_types import FEATURE_REQUIRED_FIELDS
from .waves import _owns_overlap, _paths_overlap

GLOB_CHARS = set("*?[")
_FEATURE_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")
OMITTED = object()
_UNSET = object()
# A token that looks like a repo-relative file path: has a "/" and a file
# extension, or is a known script directory reference. Flags and URLs are skipped.
_PATH_TOKEN = re.compile(r"^[A-Za-z0-9_.@-][A-Za-z0-9_./@-]*/[A-Za-z0-9_.@-]+\.[A-Za-z0-9]+$")


@dataclass(frozen=True)
class Finding:
    code: str
    task: str
    message: str
    path: str = ""
    quote: str = ""      # the text of the task that the finding is about (L020 to L023, for --questions)
    choice: str = ""     # the choice that the founder or the writer must make
    default: str = ""    # the recommended answer, when the rule can name one

    def line(self) -> str:
        where = f" [{self.path}]" if self.path else ""
        return f"{self.code} {self.task}{where}: {self.message}"


ERROR, WARNING = "error", "warning"
_V2_ERRORS = {"L001", "L003", "L004", "L005", "L006", "L016", "L017", "L018",
              "L019", "L020", "L022", "L023", "L024", "L027", "L028", "L029", "L030", "L031", "L033", "L038"}
_V1_ERRORS = {"L005", "L016", "L018", "L027", "L028", "L029", "L030", "L031", "L033", "L038"}
_NEW_PLAN_ERRORS = frozenset({"L002", "L033", "L038"})
OWNS_WARN, OWNS_MAX = 8, 12
MAX_SUBSYSTEMS = 4
MAX_EXTRA_SERVICES = 2
GOD_FILE_LINES = 4000
_FORBIDDEN_ACCEPTANCE_ENV_RE = re.compile(
    r"(?:^|[\s;&|(])(NODE_OPTIONS|LD_PRELOAD|LD_LIBRARY_PATH|DYLD_INSERT_LIBRARIES)\s*=",
)
SERVICES_FILE = ".jbi/services.json"
ADDITIVE_FILE = ".jbi/additive-paths.json"
REGISTRY_TESTS_FILE = ".jbi/registry-tests.json"
_LINE_PIN_HINT_RE = re.compile(r"line[-_ ]?(?:count|limit)|recorded limit", re.I)
_LINE_PIN_MEASURE_RE = re.compile(
    r"lineCount|line_count|line-count|split\(['\"/\\r?n]+\)\.length|splitlines\(\)|MAX_LINES|LINE_LIMIT",
    re.I,
)
_LINE_PIN_BOUND_RE = re.compile(
    r"toBeLessThanOrEqual|toBeLessThan|<=|MAX_LINES|LINE_LIMIT|recorded limit|line[-_ ]?limit",
    re.I,
)

_TEST_DIR_SEGMENTS = frozenset({"test", "tests", "__tests__", "e2e", "__mocks__", "fixtures"})
_TEST_FILE_SUFFIXES = (
    ".spec.ts", ".spec.tsx", ".spec.js", ".spec.cjs", ".spec.mjs",
    ".test.ts", ".test.tsx", ".test.js", ".test.cjs", ".test.mjs",
    ".e2e-spec.ts", ".e2e-spec.js", "_test.go",
)
_TEST_CONFIG_NAMES = re.compile(r"^(?:jest[^/]*\.json|playwright\.config\.[^/]+|vitest\.config\.[^/]+)$")
_DOC_PREFIXES = ("docs/", ".planning/")
_DOC_SUFFIXES = (".md", ".html", ".txt")
_INLINE_PATH_RE = re.compile(r"[`\"'(]*([A-Za-z0-9_.@-][A-Za-z0-9_./@-]*/[A-Za-z0-9_.@-]+\.[A-Za-z0-9]+)[`\"').,:;]*")


def severity(finding: "Finding", version: int, *, new_plan: bool = False) -> str:
    """Return ERROR or WARNING for `finding`. On a new plan (`new_plan=True`), L002 is also an ERROR."""
    if new_plan and finding.code in _NEW_PLAN_ERRORS:
        return ERROR
    return ERROR if finding.code in (_V2_ERRORS if version >= 2 else _V1_ERRORS) else WARNING


class Tree:
    """The set of paths at one git commit, read once."""

    def __init__(self, repo: Path, commit: str):
        self.repo, self.commit = repo, commit
        out = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "-l", "-z", commit],
                             capture_output=True, check=True).stdout
        self.files: set[str] = set()
        self.sizes: dict[str, int] = {}
        for rec in out.split(b"\0"):
            if not rec:
                continue
            meta, sep, path_b = rec.partition(b"\t")
            if not sep:
                continue
            path_s = path_b.decode()
            self.files.add(path_s)
            parts = meta.split()
            if len(parts) >= 4 and parts[3] != b"-":
                try:
                    self.sizes[path_s] = int(parts[3])
                except ValueError:
                    pass
        self.dirs = {str(Path(f).parent) for f in self.files}
        for d in list(self.dirs):
            parts = Path(d).parts
            self.dirs.update(str(Path(*parts[:i])) for i in range(1, len(parts)))
        self._by_name: dict[str, list[str]] | None = None
        self._text: dict[str, str | None] = {}
        self._additive: tuple[str, ...] | None = None
        self._pinned: dict[str, bool] = {}
        self._registry_pin_files: set[str] | None = None
        self._pin_tests: list[tuple[str, str]] | None = None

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

    def additive_paths(self) -> tuple[str, ...]:
        """Normalized additive shared-hub paths from `.jbi/additive-paths.json` at this commit."""
        if self._additive is None:
            from . import tracking
            raw_text = self.read(ADDITIVE_FILE)
            if not raw_text:
                self._additive = ()
            else:
                try:
                    self._additive = tracking.parse_additive_paths(json.loads(raw_text))
                except ValueError:
                    self._additive = ()
        return self._additive

    def blob_size(self, path: str) -> int | None:
        """The byte size of `path` at this commit, or None when unknown."""
        return self.sizes.get(path.strip().lstrip("./"))

    def line_count(self, path: str) -> int:
        """The number of lines in `path` at this commit, or 0 when absent or unreadable."""
        text = self.read(path)
        return len(text.splitlines()) if text else 0

    def _pin_test_texts(self) -> list[tuple[str, str]]:
        """Test files at this commit that contain both a line-count measure and an upper bound."""
        if self._pin_tests is not None:
            return self._pin_tests
        found: list[tuple[str, str]] = []
        candidates: list[str] = []
        if getattr(self, "commit", "(memory)") != "(memory)":
            proc = subprocess.run(
                ["git", "-C", str(self.repo), "grep", "-l", "--all-match", "-E", "-i",
                 "-e", r"lineCount|line_count|line-count|splitlines\(\)|MAX_LINES|LINE_LIMIT|split\([^)]*n[^)]*\)\.length",
                 "-e", r"toBeLessThanOrEqual|toBeLessThan|<=|MAX_LINES|LINE_LIMIT|recorded limit|line[-_ ]?limit",
                 self.commit, "--", ":(icase)*spec*", ":(icase)*test*", ":(icase)*e2e*"],
                capture_output=True, text=True,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    rel = line.split(":", 1)[1] if ":" in line else line
                    if rel and _is_test_path(rel) and not _is_doc_path(rel):
                        candidates.append(rel)
        else:
            candidates = [f for f in self.files if _is_test_path(f) and not _is_doc_path(f)]
        for rel in candidates:
            text = self.read(rel) or ""
            if _LINE_PIN_MEASURE_RE.search(text) and _LINE_PIN_BOUND_RE.search(text):
                found.append((rel, text))
        self._pin_tests = found
        return found

    def _registry_pins(self) -> set[str]:
        """Repo-relative file paths whose registry-test fix notes describe a line-count pin."""
        if self._registry_pin_files is not None:
            return self._registry_pin_files
        from . import registry_tests
        pinned: set[str] = set()
        raw_text = self.read(REGISTRY_TESTS_FILE)
        if raw_text is None and getattr(self, "commit", "(memory)") != "(memory)":
            try:
                raw_text = registry_tests.DEFAULT_FILE.read_text(encoding="utf-8")
            except OSError:
                raw_text = None
        if raw_text:
            try:
                doc = json.loads(raw_text)
            except ValueError:
                doc = None
            if isinstance(doc, dict):
                for group in doc.get("groups") or ():
                    if not isinstance(group, dict):
                        continue
                    for fix in group.get("fixes") or ():
                        if not isinstance(fix, dict):
                            continue
                        target = str(fix.get("file") or "").strip().lstrip("./")
                        if target and _LINE_PIN_HINT_RE.search(str(fix.get("do") or "")):
                            pinned.add(target)
        self._registry_pin_files = pinned
        return pinned

    def has_line_count_pin(self, path: str) -> bool:
        """Return True when a registry test or test file at this commit pins the line count of `path`."""
        clean = path.strip().lstrip("./")
        if clean in self._pinned:
            return self._pinned[clean]
        found = clean in self._registry_pins()
        if not found:
            basename = Path(clean).name
            if basename:
                for rel, text in self._pin_test_texts():
                    if rel != clean and basename in text:
                        found = True
                        break
        self._pinned[clean] = found
        return found

    @classmethod
    def from_files(cls, files: Iterable[str], texts: dict[str, str] | None = None) -> "Tree":
        tree = cls.__new__(cls)
        tree.repo, tree.commit = Path("."), "(memory)"
        tree._text = dict(texts or {})
        tree.files = set(files) | set(tree._text)
        tree.sizes = {k: len(v.encode("utf-8")) for k, v in tree._text.items()}
        tree.dirs = set()
        for f in tree.files:
            parts = Path(f).parts
            tree.dirs.update(str(Path(*parts[:i])) for i in range(1, len(parts)))
        tree._by_name = None
        tree._additive = None
        tree._pinned = {}
        tree._registry_pin_files = None
        tree._pin_tests = None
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


# ---------------------------------------------------------------------------------------------
# R15 lock-in rules (L019 to L025). Founder order 2026-12-05: every implementation choice is locked
# in at DAG-write time, and every question for the founder is raised at that stage, not at execution.
# ---------------------------------------------------------------------------------------------
_CASE_ID = re.compile(r"\b[A-Z][0-9]{2}-T[0-9]{2}\b")
_RUNNER_WORD = re.compile(r"\b(jest|playwright|vitest|pytest|mocha|cypress|unittest)\b|--test\b|\.(spec|test)\.|"
                          r"\.(sh|mjs|cjs|py)\b")
_TYPECHECK_WORD = re.compile(r"\btsc\b|\btypecheck\b|\btype-check\b|\blint\b|\beslint\b|^\s*(true|echo\b.*)\s*$")
_BROWSER_RUNNER = re.compile(r"\b(playwright|cypress|puppeteer|webdriver)\b", re.I)
_BROWSER_DEMAND = re.compile(r"\b(playwright|chromium|webkit|viewports?|browser verification)\b", re.I)
_CONFIG_NAME = re.compile(r"^(?:jest[^/]*\.json|playwright\.config\.[^/]+|vitest\.config\.[^/]+)$")
_MAX_SOURCE_FILES = 600

_UNUSABLE_REVIEWER = re.compile(r"\b(Astra|Codex|GPT(?:-[\w.]+)?|Gemini)\b")
_REVIEW_WORD = re.compile(r"\b(review\w*|rounds?|audit\w*|verif\w+|second opinion|sign-?off)\b", re.I)
_OWN_REVIEW_FILE = re.compile(r"\b(write|writes|produce|create|author|add)\b[^.;]{0,40}\breview (file|report|document)\b", re.I)
_NEGATED = re.compile(r"\b(do not|does not|don't|never|must not|not|no|delete|remove|instead of)\b", re.I)

_PHANTOM_PHRASES = ("fixture provider", "mock server", "seeded tenant", "test harness service",
                    "fake provider", "stub server", "fixture server")

# L022 matches the uppercase placeholder marker in DAG prose, never the fleet CLI (see dag_template.CHOICE_KEY).
_UNFINISHED_MARKER = "TO" + "DO"

_OPEN_DECISION = (
    (re.compile(r"\bTBD\b"), "the value is marked TBD"),
    (re.compile(rf"\b{_UNFINISHED_MARKER}\b"), f"the text holds a {_UNFINISHED_MARKER}"),
    (re.compile(r"\bdecides?\s+(?:whether|which|how|what|if|between|at run|at execution)\b|\bto be decided\b|"
                r"\bexecutor (?:decides|chooses|picks)\b", re.I), "the text leaves a choice to the executor"),
    (re.compile(r"\beither\b[^.;]*\bor\b", re.I), "the text names two options with either/or"),
    (re.compile(r"\bask the founder\b|\bfounder (?:to |must |should )?(?:confirm|decide|approve|answer)\b", re.I),
     "the text waits on the founder"),
    (re.compile(r"\bif approved\b", re.I), "the text depends on an approval"),
    (re.compile(r"\boption\s+[AB]\b"), "the text names option A or B"),
    (re.compile(r"\?(?=\s|$)"), "the sentence is a question"),
)

_SECRET_NAME = re.compile(r"\b[A-Z][A-Z0-9_]*(?:CLIENT_SECRET|REFRESH_TOKEN|API_KEY|SECRET_KEY|ACCESS_TOKEN)\b")
_LIVE_CREDENTIAL_PHRASE = re.compile(
    r"\blive (?:google|provider|oauth)\b|\brefresh tokens?\b|\bdesignated \w+ accounts?\b|_ACTUAL_PROVIDER=", re.I)

_CI_PATTERNS = ("scripts/ci", "scripts/ci/**", "scripts/lib/ci-*", ".github/**")
_JEST_PROJECTS = re.compile(r"\bjest\b[^.;]*\bprojects?\b|\bprojects?\b[^.;]*\bjest\b|selectProjects", re.I)
_OWN_MECHANISM = re.compile(r"\bleaseUntil\b|\b(?:its|their|own|the processor's|the service's) (?:own )?(?:lease|outbox|receipt|grant)\b|"
                            r"\bown (?:lease|outbox|receipt|grant)\b", re.I)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|\n", text) if s.strip()]


def _fields(task: dict[str, Any], keys: tuple[str, ...]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for key in keys:
        val = task.get(key)
        for item in (val if isinstance(val, list) else [val]):
            if isinstance(item, str) and item.strip():
                out.append((key, item))
    return out


def _owned(task: dict[str, Any], path: str) -> bool:
    return any(_paths_overlap(path, o) for o in task.get("owns") or () if isinstance(o, str) and o.strip())


def _under(tree: Tree, root: str) -> list[str]:
    root = root.rstrip("/")
    return sorted(f for f in tree.files if f == root or f.startswith(root + "/"))


def _glob_files(tree: Tree, pattern: str) -> list[str]:
    import fnmatch
    return sorted(f for f in tree.files if fnmatch.fnmatchcase(f, pattern))


def _segment_sources(seg: str, tree: Tree, *, expand: bool = True) -> tuple[list[str], list[str]]:
    """(files at the base commit that the command segment names, named paths that are absent)."""
    try:
        tokens = shlex.split(seg, posix=True)
    except ValueError:
        tokens = seg.split()
    prefixes = [""] + [p.rstrip("/") + "/" for p in _cwd_prefixes(seg)]
    found: list[str] = []
    missing: list[str] = []
    skip_next = False
    for tok in tokens:
        if skip_next:                                  # the value of --cwd or --prefix is a directory, not a source
            skip_next = False
            continue
        if tok in ("--cwd", "--prefix", "cd"):
            skip_next = True
            continue
        tok = tok.split("=", 1)[1] if tok.startswith("--") and "=" in tok else tok
        if tok.startswith(("-", "/", "http:", "https:", "$")) or "/" not in tok and not _CONFIG_NAME.match(tok):
            continue
        hit = False
        for pre in prefixes:
            cand = (pre + tok).lstrip("./")
            if _is_glob(cand) and expand:
                matches = _glob_files(tree, cand)
            elif cand in tree.files:
                matches = [cand]
            elif cand in tree.dirs and expand:
                matches = _under(tree, cand)
            else:
                matches = []
            if matches:
                found.extend(m for m in matches if m not in found)
                hit = True
                break
        if not hit and _PATH_TOKEN.match(tok):
            missing.extend(pre + tok for pre in prefixes)
    return found[:_MAX_SOURCE_FILES], missing


def _expand_config(path: str, tree: Tree) -> list[str]:
    """The test files that a jest JSON or playwright config selects (testRegex, testDir)."""
    if not _CONFIG_NAME.match(Path(path).name):
        return []
    text = tree.read(path)
    if text is None:
        return []
    base = Path(path).parent
    out: list[str] = []
    if path.endswith(".json"):
        try:
            doc = json.loads(text)
        except ValueError:
            return []
        if not isinstance(doc, dict):
            return []
        root = "/".join(_normal((base / str(doc.get("rootDir") or ".")).parts))
        root = "" if root == "." else root
        regex = doc.get("testRegex")
        regexes = regex if isinstance(regex, list) else [regex]
        for rx in regexes:
            if not isinstance(rx, str):
                continue
            try:
                pat = re.compile(rx)
            except re.error:
                continue
            for f in tree.files:
                rel = f[len(root) + 1:] if root and f.startswith(root + "/") else (f if not root else None)
                if rel is not None and pat.search(rel):
                    out.append(f)
    else:
        for m in re.finditer(r"testDir\s*:\s*['\"]([^'\"]+)['\"]", text):
            d = "/".join(_normal((base / m.group(1)).parts))
            out.extend(_under(tree, d))
    return out[:_MAX_SOURCE_FILES]


def done_criteria_not_run(task: dict[str, Any], tree: Tree) -> list[Finding]:
    """L019: a case id in test_cases or done_criteria that the acceptance command cannot run."""
    tid = task["id"]
    demand = _fields(task, ("done_criteria", "test_cases"))
    ids = list(dict.fromkeys(i for _, text in demand for i in _CASE_ID.findall(text)))
    acc = str(task.get("acceptance") or "")
    segments = [s for s in re.split(r"&&|\|\||;|\|", acc) if s.strip()]
    runs = [s for s in segments if _RUNNER_WORD.search(s) or not _TYPECHECK_WORD.search(s)]
    findings: list[Finding] = []
    if ids and not runs:
        findings.append(Finding("L019", tid, "the done criteria name test case(s) " + ", ".join(ids)
                                + ", and the acceptance command runs only a typecheck or no test at all", ",".join(ids)))
    elif ids and getattr(tree, "commit", "") != "(memory)":
        sources: list[str] = []
        unverifiable = False
        any_named = False
        for seg in runs:
            files, missing = _segment_sources(seg, tree)
            any_named = any_named or bool(files or missing)
            for m in missing:
                unverifiable = unverifiable or _owned(task, m) or m in (task.get("read_only") or ()) \
                    or m in (task.get("creates") or ())
            for f in files:
                if _owned(task, f) or f in (task.get("read_only") or ()):
                    unverifiable = True
                for x in [f] + _expand_config(f, tree):
                    if x not in sources:
                        sources.append(x)
                    if x != f and _owned(task, x):
                        unverifiable = True
        sources = sources[:_MAX_SOURCE_FILES]
        if any_named and not unverifiable:
            blob = "\n".join(tree.read(f) or "" for f in sources)
            uncovered = [i for i in ids if i not in blob]
            if uncovered:
                findings.append(Finding("L019", tid, "the done criteria name test case(s) " + ", ".join(uncovered)
                                        + ", and no file that the acceptance command names or selects contains the id",
                                        ",".join(uncovered)))
    owns = [o for o in task.get("owns") or () if isinstance(o, str)]
    browser = [t for _, t in demand + _fields(task, ("goal",)) if _BROWSER_DEMAND.search(t)]
    if browser and not _BROWSER_RUNNER.search(acc) and any(re.search(r"e2e|playwright", o) for o in owns):
        findings.append(Finding("L019", tid, "the done criteria demand a browser run, and the acceptance command "
                                "runs no browser suite (playwright)", "playwright"))
    return findings


def unavailable_reviewer(task: dict[str, Any]) -> list[Finding]:
    """L020: goal, done criteria or notes name a model the run cannot use, or ask the task for its own review file."""
    findings: list[Finding] = []
    for key, text in _fields(task, ("goal", "done_criteria", "notes")):
        for sent in _sentences(text):
            negated = bool(_NEGATED.search(sent))
            names = sorted({m.group(1) for m in _UNUSABLE_REVIEWER.finditer(sent)}) if _REVIEW_WORD.search(sent) else []
            own = _OWN_REVIEW_FILE.search(sent)
            if (names or own) and not negated:
                what = ", ".join(names) if names else "its own review file"
                findings.append(Finding(
                    "L020", task["id"], f"{key} asks for {what}; the run has no such reviewer, and a task never "
                    "writes its own review", what, quote=sent,
                    choice="Which reviewer does this task use?",
                    default="Use the Opus 5.5 review stages of the runtime; the task writes no review."))
    return findings


def phantom_capability(task: dict[str, Any], tasks: dict[str, dict], tree: Tree) -> list[Finding]:
    """L021: the text needs a runtime capability that no task creates and no service provides."""
    try:
        services = json.loads(tree.read(SERVICES_FILE) or "{}").get("services") or {}
    except (ValueError, AttributeError):
        services = {}
    pool = [re.sub(r"[^a-z0-9]", "", str(n).lower()) for n in (services if isinstance(services, dict) else ())]
    for t in tasks.values():
        pool += [re.sub(r"[^a-z0-9]", "", p.lower()) for p in list(t.get("owns") or ()) + list(t.get("creates") or ())
                 if isinstance(p, str)]
    findings: list[Finding] = []
    for key, text in _fields(task, ("goal", "notes")):
        for sent in _sentences(text):
            for phrase in _PHANTOM_PHRASES:
                if phrase in sent.lower() and not any(phrase.replace(" ", "") in n for n in pool):
                    findings.append(Finding(
                        "L021", task["id"], f"{key} needs a '{phrase}'; no task creates one and no service in "
                        f"{SERVICES_FILE} provides one", phrase, quote=sent,
                        choice=f"Who builds the '{phrase}'?",
                        default=f"Add a task that creates the '{phrase}', or add a service for it to {SERVICES_FILE}, "
                        "or write the real stack instead."))
    return findings


def open_decision(task: dict[str, Any]) -> list[Finding]:
    """L022: text that leaves a choice to the executor or the founder."""
    findings: list[Finding] = []
    for key, text in _fields(task, ("goal", "done_criteria", "notes")):
        for sent in _sentences(text):
            for pat, why in _OPEN_DECISION:
                if pat.search(sent):
                    findings.append(Finding("L022", task["id"], f"{key}: {why}", pat.search(sent).group(0).strip(),
                                            quote=sent, choice="Which answer does the DAG lock in?",
                                            default=""))
                    break
    return findings


def secret_without_needs_env(task: dict[str, Any], tree: Tree, exports: dict[str, str]) -> list[Finding]:
    """L023: the task needs a real external credential and lists no `needs_env`."""
    listed = {str(n) for n in task.get("needs_env") or ()}
    acc = str(task.get("acceptance") or "")
    texts = [("the acceptance command", acc)] + [(k, t) for k, t in _fields(task, ("goal", "test_cases", "done_criteria"))]
    files = [f for f in _test_files(task) if tree.exists(f)]
    for seg in re.split(r"&&|\|\||;", acc):
        found, _ = _segment_sources(seg, tree, expand=False) if getattr(tree, "commit", "") != "(memory)" else ([], [])
        files += [f for f in found if f not in files]
    texts += [(f, tree.read(f) or "") for f in files[:40]]
    names: dict[str, str] = {}
    phrase: tuple[str, str] | None = None
    for where, text in texts:
        for n in _SECRET_NAME.findall(text):
            if n not in exports and not n.startswith(("TEST_", "FAKE_", "MOCK_", "DUMMY_")):
                names.setdefault(n, where)
        if phrase is None and where in ("the acceptance command", "goal"):
            m = _LIVE_CREDENTIAL_PHRASE.search(text)
            if m:
                phrase = (m.group(0), text)
    missing = sorted(n for n in names if n not in listed)
    if missing:
        return [Finding("L023", task["id"], "the task reads real credential(s) " + ", ".join(missing)
                        + " and lists no needs_env for them", ",".join(missing), quote=names[missing[0]],
                        choice="Does the founder supply these credentials to the run?",
                        default="Add each name to needs_env; the run parks the task until the founder sets them.")]
    if phrase and not listed:
        return [Finding("L023", task["id"], f"the task needs live provider credentials ('{phrase[0]}') and lists "
                        "no needs_env", phrase[0], quote=phrase[1],
                        choice="Which credentials does this task need, and does the founder supply them?",
                        default="List each credential name in needs_env; the run parks the task until they are set.")]
    return []


def ci_gate_edit(task: dict[str, Any]) -> list[Finding]:
    """L024: the task owns CI gate machinery and does not declare `ci_machinery: true`."""
    if task.get("ci_machinery") is True:
        return []
    findings: list[Finding] = []
    owns = [o for o in task.get("owns") or () if isinstance(o, str) and o.strip()]
    for own in owns:
        if own.strip() in ("*", "**", "**/*"):
            continue
        for pat in _CI_PATTERNS:
            if _paths_overlap(own, pat):
                findings.append(Finding("L024", task["id"], "the task owns CI gate machinery and does not set "
                                        "ci_machinery: true", own))
                break
    text = " ".join(t for _, t in _fields(task, ("goal", "notes")))
    for own in owns:
        if Path(own).name == "package.json" and _JEST_PROJECTS.search(text):
            findings.append(Finding("L024", task["id"], "the task edits the jest projects in a package.json and "
                                    "does not set ci_machinery: true", own))
    return findings


def own_mechanism(task: dict[str, Any]) -> list[Finding]:
    """L025 (warning): the task builds its own lease, outbox, receipt or grant; E01 and D02 own those."""
    findings: list[Finding] = []
    for key, text in _fields(task, ("goal", "notes")):
        for sent in _sentences(text):
            m = _OWN_MECHANISM.search(sent)
            if m and not _NEGATED.search(sent):
                findings.append(Finding("L025", task["id"], f"{key} says the task adds its own '{m.group(0)}'; the plans "
                                        "give lease, outbox, receipt and grant to E01 and D02", m.group(0)))
    return findings


def lock_in_findings(task: dict[str, Any], tasks: dict[str, dict], tree: Tree, exports: dict[str, str]) -> list[Finding]:
    return (done_criteria_not_run(task, tree) + unavailable_reviewer(task) + phantom_capability(task, tasks, tree)
            + open_decision(task) + secret_without_needs_env(task, tree, exports) + ci_gate_edit(task)
            + own_mechanism(task))


QUESTION_CODES = ("L020", "L021", "L022", "L023")


def questions(findings: list[Finding]) -> list[str]:
    """One numbered founder question for each L020 to L023 finding."""
    out: list[str] = []
    for f in (x for x in findings if x.code in QUESTION_CODES):
        text = f"Q{len(out) + 1}. {f.task} ({f.code}): \"{f.quote or f.message}\"\n    Choice needed: {f.choice or f.message}"
        if f.default:
            text += f"\n    Recommended default: {f.default}"
        out.append(text)
    return out


def lint_features(
    tasks_list: list[dict[str, Any]],
    features: Any = OMITTED,
    *,
    completed_deps: Iterable[str] | None = None,
    pending_deps: Iterable[str] | None = None,
) -> list[Finding]:
    """Check complete-feature declarations (L026 to L030).

    - When `features is _UNSET`: caller passed a bare task list without a DAG document; emit nothing.
    - When `features is OMITTED`: legacy DAG without top-level `features`; emit WARNING L026 only.
    - When `features` is present: emit ERRORs L027 to L030 for empty/unfilled/incomplete features,
      unknown/external task ids in a feature (split feature), orphan tasks not covered by any feature,
      or task deps outside this DAG that are not in explicit completed external deps."""
    if features is _UNSET:
        return []
    if features is OMITTED:
        return [Finding(
            "L026",
            "DAG",
            "DAG omits top-level 'features'; declare complete end-to-end testable features with "
            "'e2e_acceptance' and 'test_surface'",
            "features",
        )]

    findings: list[Finding] = []
    known_ids: list[str] = [
        str(t["id"]) for t in tasks_list if isinstance(t, dict) and isinstance(t.get("id"), str) and t["id"].strip()
    ]
    known_set = set(known_ids)
    completed_set = {str(d) for d in (completed_deps or ()) if isinstance(d, str) and d.strip()}
    pending_set = {str(d) for d in (pending_deps or ()) if isinstance(d, str) and d.strip()}

    # External task dependency check (L030) runs whenever `features` is declared on the DAG.
    reported_ext: set[tuple[str, str]] = set()
    for t in tasks_list:
        if not isinstance(t, dict):
            continue
        tid = str(t.get("id") or "?")
        raw_deps = list(t.get("deps") or ()) if isinstance(t.get("deps"), list) else []
        up_deps = list(t.get("upstream_deps") or ()) if isinstance(t.get("upstream_deps"), list) else []
        for dep in [*raw_deps, *up_deps]:
            if not isinstance(dep, str) or not dep.strip():
                continue
            if dep in known_set or dep in completed_set:
                continue
            if (tid, dep) not in reported_ext:
                reported_ext.add((tid, dep))
                findings.append(Finding(
                    "L030",
                    tid,
                    f"task '{tid}' depends on external task '{dep}' that is not in 'completed_deps'; "
                    "do not depend on an unmerged task in another unfinished DAG",
                    dep,
                ))
    for dep in sorted(pending_set - completed_set - known_set):
        if not any(d == dep for _, d in reported_ext):
            findings.append(Finding(
                "L030",
                "DAG",
                f"pending_deps names unmerged external task '{dep}' not in 'completed_deps'; "
                "do not depend on an unmerged task in another unfinished DAG",
                dep,
            ))

    if not isinstance(features, list) or len(features) == 0:
        findings.append(Finding(
            "L027",
            "DAG",
            "top-level 'features' must be a non-empty list of complete feature objects",
            "features",
        ))
        return findings

    seen_fids: set[str] = set()
    covered_tasks: set[str] = set()
    has_unfilled_feature = False

    for idx, entry in enumerate(features):
        label = f"features[{idx}]"
        if not isinstance(entry, dict):
            findings.append(Finding("L027", label, "each entry in 'features' must be an object", label))
            continue
        unfilled_items = list(dag_template.unfilled(entry, label))
        if unfilled_items:
            has_unfilled_feature = True
            first_where, _ = unfilled_items[0]
            raw_id = entry.get("id")
            ftask = str(raw_id) if isinstance(raw_id, str) and raw_id.strip() else label
            findings.append(Finding(
                "L027",
                ftask,
                f"feature '{ftask}' has {len(unfilled_items)} unfilled template field(s) (first: {first_where})",
                first_where,
            ))
            for tid in entry.get("tasks") or () if isinstance(entry.get("tasks"), list) else ():
                if isinstance(tid, str) and tid in known_set:
                    covered_tasks.add(tid)
            continue

        raw_fid = entry.get("id")
        if not isinstance(raw_fid, str) or not raw_fid.strip():
            fid = label
            findings.append(Finding("L027", fid, "feature is missing non-empty string field 'id'", "id"))
        else:
            fid = raw_fid.strip()
            if not _FEATURE_ID_RE.match(fid):
                findings.append(Finding(
                    "L027", fid, f"feature id '{fid}' must match {_FEATURE_ID_RE.pattern}", "id",
                ))
            elif fid in seen_fids:
                findings.append(Finding("L027", fid, f"duplicate feature id '{fid}'", "id"))
            seen_fids.add(fid)

        for req_key in FEATURE_REQUIRED_FIELDS:
            if req_key in ("id", "tasks"):
                continue
            val = entry.get(req_key)
            if not isinstance(val, str) or not val.strip():
                findings.append(Finding(
                    "L027", fid, f"feature '{fid}' is missing non-empty string field '{req_key}'", req_key,
                ))

        ftasks = entry.get("tasks")
        if not isinstance(ftasks, list) or len(ftasks) == 0:
            findings.append(Finding(
                "L027", fid, f"feature '{fid}' must declare a non-empty 'tasks' list", "tasks",
            ))
            continue

        for tid in ftasks:
            if not isinstance(tid, str) or not tid.strip():
                findings.append(Finding(
                    "L027", fid, f"feature '{fid}' contains an empty or non-string entry in 'tasks'", "tasks",
                ))
                continue
            if tid not in known_set:
                findings.append(Finding(
                    "L028",
                    fid,
                    f"feature '{fid}' references unknown task '{tid}' outside this DAG; "
                    "do not split a feature across separate DAGs",
                    tid,
                ))
            else:
                covered_tasks.add(tid)

    if not has_unfilled_feature or any(not dag_template.has_unfilled(e) for e in features if isinstance(e, dict)):
        for tid in known_ids:
            if tid not in covered_tasks:
                findings.append(Finding(
                    "L029",
                    tid,
                    f"task '{tid}' is not covered by any feature in top-level 'features'",
                    "features",
                ))

    return findings


def check_features(
    tasks: list[dict[str, Any]],
    *,
    features: Any = OMITTED,
    completed_deps: Iterable[str] | None = None,
    pending_deps: Iterable[str] | None = None,
    version: int = 1,
) -> tuple[list[Finding], list[Finding]]:
    """Run complete-feature checks without requiring a git tree and split into (errors, warnings)."""
    findings = lint_features(tasks, features, completed_deps=completed_deps, pending_deps=pending_deps)
    errors = [f for f in findings if severity(f, version) == ERROR]
    return errors, [f for f in findings if f not in errors]


_OWNS_PAIRING_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"pii[-_](?:inventory|registry)", re.I),
        "deletion-attestation.registry.ts",
        "PII inventory/registry",
    ),
    (
        re.compile(r"(?:p02[-_/].*store[-_]?path|store[-_]?path.*p02|p02[-_]store)", re.I),
        "p02-snapshot-promotion.spec.ts",
        "P02 store-path",
    ),
)


def owns_pairing_warnings(task: dict[str, Any]) -> list[Finding]:
    """L035 (warning): warn when `owns` includes a file that normally requires a companion file in `owns`."""
    tid = str(task.get("id") or "")
    owns = [str(p).replace("\\", "/") for p in (task.get("owns") or ())]
    if not owns:
        return []
    findings: list[Finding] = []
    for trigger_re, companion, label in _OWNS_PAIRING_RULES:
        matched = next((p for p in owns if trigger_re.search(p)), None)
        if matched is None:
            continue
        if any(p.endswith(companion) or companion in p for p in owns):
            continue
        findings.append(Finding(
            "L035",
            tid,
            f"owns includes {label} path '{matched}' without '{companion}'; "
            f"add '{companion}' to owns if fan-out updates are needed",
            matched,
        ))
    return findings


_KNOWN_GOD_FILES: tuple[str, ...] = (
    "platform-direct-handler.registrar.ts",
)


def god_file_warnings(task: dict[str, Any]) -> list[Finding]:
    """L032 (warning): warn when `owns` includes a known god-file without a sibling handler file."""
    tid = str(task.get("id") or "")
    owns = [str(p).replace("\\", "/") for p in (task.get("owns") or ()) if isinstance(p, str) and p.strip()]
    if not owns:
        return []
    findings: list[Finding] = []
    for god_name in _KNOWN_GOD_FILES:
        matched = next((p for p in owns if Path(p).name == god_name), None)
        if matched is None:
            continue
        god_dir = str(Path(matched).parent)
        has_sibling_handler = any(
            p != matched
            and (str(Path(p).parent) == god_dir or "handler" in Path(p).name.lower())
            and Path(p).name != god_name
            for p in owns
        )
        if not has_sibling_handler:
            findings.append(Finding(
                "L032",
                tid,
                f"owns includes god-file '{matched}' without a sibling handler file; "
                f"extract new logic into a sibling handler file instead of growing '{god_name}'",
                matched,
            ))
    return findings


def _has_reason(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _top_level_subsystems(owns: Iterable[Any]) -> list[str]:
    """Distinct top-level subsystem directories named by a task's owned paths."""
    found: set[str] = set()
    for raw in owns:
        if not isinstance(raw, str):
            continue
        clean = raw.strip().lstrip("./").rstrip("/")
        if not clean or _is_glob(clean.split("/", 1)[0]):
            continue
        if "/" in clean:
            found.add(clean.split("/", 1)[0])
        elif "." not in clean:
            found.add(clean)
    return sorted(found)


def owns_conflicts(
    tasks_list: list[dict[str, Any]],
    *,
    additive: Iterable[str] = (),
) -> list[Finding]:
    """L002: unordered tasks whose non-additive owned paths overlap and lack `allow_conflict_reason`."""
    tasks = {t["id"]: t for t in tasks_list}
    anc = _ancestors(tasks)
    ids = list(tasks)
    add = tuple(additive)
    findings: list[Finding] = []
    for i, a in enumerate(ids):
        owns_a = tasks[a].get("owns") or ()
        reason_a = _has_reason(tasks[a].get("allow_conflict_reason"))
        for b in ids[i + 1:]:
            if b in anc[a] or a in anc[b]:
                continue
            if reason_a or _has_reason(tasks[b].get("allow_conflict_reason")):
                continue
            owns_b = tasks[b].get("owns") or ()
            if _owns_overlap(owns_a, owns_b, additive=add):
                shared = sorted({
                    x for x in owns_a for y in owns_b
                    if _owns_overlap([x], [y], additive=add)
                })
                shown = ", ".join(shared[:3]) + (f" and {len(shared) - 3} more" if len(shared) > 3 else "")
                findings.append(Finding(
                    "L002",
                    a,
                    f"owns overlap with '{b}' on {shown}, and deps do not order the two tasks; "
                    "add a dep edge, mark the path additive, or set `allow_conflict_reason`",
                    b,
                ))
    return findings


def task_size(tasks: Iterable[dict[str, Any]]) -> list[Finding]:
    """L033 and L034: the number of owned paths of each NEW task. A large task fails more often (audit Q6)."""
    findings: list[Finding] = []
    for task in tasks:
        count = len(task.get("owns") or ())
        why = str(task.get("size_reason") or "").strip()
        if count > OWNS_MAX and not why:
            findings.append(Finding("L033", str(task["id"]), f"the task owns {count} paths (limit {OWNS_MAX}); "
                                    "split it, or write why it cannot be split in `size_reason`"))
        elif count > OWNS_WARN:
            findings.append(Finding("L034", str(task["id"]), f"the task owns {count} paths (advice: {OWNS_WARN} or fewer)"
                                    + (f"; reason: {why}" if why else "")))
    return findings


def task_oversized_risk(
    tasks: Iterable[dict[str, Any]],
    tree: Tree | None = None,
) -> list[Finding]:
    """L038: high-attempt risk checks for each NEW task. Never runs on a stored plan that resumes.

    A task is oversized when:
      (b) it owns paths in more than 4 top-level subsystems (escape: `size_reason`),
      (c) it lists `backend` and `ui` (or `ui-prod`) and more than 2 other services (escape: `size_reason`), or
      (d) it owns a file of more than 4,000 lines that has a line-count pin without `split_plan`.
    """
    findings: list[Finding] = []
    for task in tasks:
        tid = str(task["id"])
        size_reason = _has_reason(task.get("size_reason"))
        split_plan = _has_reason(task.get("split_plan"))
        owns = task.get("owns") or ()

        subsystems = _top_level_subsystems(owns)
        if len(subsystems) > MAX_SUBSYSTEMS and not size_reason:
            shown = ", ".join(subsystems[:5]) + (f" and {len(subsystems) - 5} more" if len(subsystems) > 5 else "")
            findings.append(Finding(
                "L038",
                tid,
                f"the task owns paths in {len(subsystems)} top-level subsystems (limit {MAX_SUBSYSTEMS}: {shown}); "
                "split it, or write why it cannot be split in `size_reason`",
            ))

        svcs = {str(s).strip() for s in (task.get("services") or ()) if isinstance(s, str) and s.strip()}
        if "backend" in svcs and (svcs & {"ui", "ui-prod"}):
            others = sorted(svcs - {"backend", "ui", "ui-prod"})
            if len(others) > MAX_EXTRA_SERVICES and not size_reason:
                findings.append(Finding(
                    "L038",
                    tid,
                    f"the task lists backend, ui and {len(others)} other services "
                    f"(limit {MAX_EXTRA_SERVICES}: {', '.join(others)}); "
                    "split it, or write why it cannot be split in `size_reason`",
                ))

        if tree is not None and not split_plan:
            for raw in owns:
                if not isinstance(raw, str) or _is_glob(raw):
                    continue
                clean = raw.strip().lstrip("./")
                if not clean or clean not in tree.files:
                    continue
                size = tree.blob_size(clean)
                if size is not None and size <= GOD_FILE_LINES:
                    continue
                lines = tree.line_count(clean)
                if lines > GOD_FILE_LINES and tree.has_line_count_pin(clean):
                    findings.append(Finding(
                        "L038",
                        tid,
                        f"owns '{clean}' ({lines} lines, limit {GOD_FILE_LINES}) which carries a line-count pin; "
                        "add `split_plan` explaining how the task splits this file",
                        clean,
                    ))
    return findings


def active_run_conflicts(
    tasks_list: Iterable[dict[str, Any]],
    *,
    repo: Path | str,
    additive: Iterable[str] | None = None,
    runs_root: Path | None = None,
    fleet_db: Path | None = None,
) -> list[Finding]:
    """L002 against live claims of runs in flight, read strictly read-only via `peer_coordination`."""
    from . import peer_coordination, tracking

    home = Path(os.environ.get("JBI_HOME", Path.home() / ".just-build-it"))
    root = Path(runs_root) if runs_root is not None else (home / "runs")
    repo_path = Path(repo).expanduser()
    add = tuple(additive) if additive is not None else tracking.load_additive_paths(repo_path)

    monitor = peer_coordination.PeerFleetMonitor(
        root,
        Path("/nonexistent-jbi-lint-self"),
        repo_path,
        ttl_s=0.0,
    )
    leases: list[peer_coordination.PeerLease] = list(monitor.snapshot(force=True).active_leases)

    top_db = Path(fleet_db) if fleet_db is not None else (home / "fleet.db" if runs_root is None else None)
    if top_db is not None and top_db.is_file():
        try:
            if top_db.stat().st_size > 0:
                seen = {(lease.task_id, lease.owns) for lease in leases}
                for tid, owns in peer_coordination._read_active_leases_ro(top_db):
                    key = (tid, tuple(owns))
                    if owns and key not in seen:
                        leases.append(peer_coordination.PeerLease(
                            run_name=top_db.stem,
                            task_id=tid,
                            owns=tuple(owns),
                        ))
                        seen.add(key)
        except OSError:
            pass

    if not leases:
        return []

    findings: list[Finding] = []
    for task in tasks_list:
        if _has_reason(task.get("allow_conflict_reason")):
            continue
        tid = str(task.get("id") or "")
        owns = [str(p).strip() for p in (task.get("owns") or ()) if isinstance(p, str) and p.strip()]
        if not owns:
            continue
        for lease in leases:
            shared = sorted({
                w for w in owns for h in lease.owns
                if tracking.paths_conflict(w, h, additive=add)
            })
            if shared:
                shown = ", ".join(shared[:3]) + (f" and {len(shared) - 3} more" if len(shared) > 3 else "")
                findings.append(Finding(
                    "L002",
                    tid,
                    f"owns overlap with active run '{lease.run_name}' task '{lease.task_id}' on {shown}",
                    f"{lease.run_name}/{lease.task_id}",
                ))
    return findings


def lint_tasks(
    tasks_list: list[dict[str, Any]],
    tree: Tree,
    *,
    features: Any = _UNSET,
    completed_deps: Iterable[str] | None = None,
    pending_deps: Iterable[str] | None = None,
    additive: Iterable[str] | None = None,
) -> list[Finding]:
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
        findings.extend(lock_in_findings(task, tasks, tree, exports))
        findings.extend(owns_pairing_warnings(task))
        findings.extend(god_file_warnings(task))

    add = tuple(additive) if additive is not None else tree.additive_paths()
    findings.extend(owns_conflicts(tasks_list, additive=add))
    findings.extend(lint_features(
        tasks_list,
        features,
        completed_deps=completed_deps,
        pending_deps=pending_deps,
    ))
    return findings


def check(
    tasks: list[dict[str, Any]],
    *,
    repo: str | Path,
    base: str,
    version: int,
    features: Any = _UNSET,
    completed_deps: Iterable[str] | None = None,
    pending_deps: Iterable[str] | None = None,
    new_plan: bool = False,
    against_active_runs: bool = False,
    runs_root: Path | None = None,
) -> tuple[list[Finding], list[Finding]]:
    """The one lint entry point for JBI's pipeline. Returns (errors, warnings).

    `repo` must be a git repository that holds `base`; a caller with no tree passes a
    `Tree.from_files` result to `lint_tasks` instead. Raises `TreeUnavailable` when the base
    commit cannot be read, so a caller decides whether that stops it.

    With `new_plan=False` (default, used on resume), L002 stays a warning and L033/L034/L038
    do not run so a stored plan still resumes. With `new_plan=True`, L002, L033 and L038 are
    enforced as errors."""
    repo_path = Path(repo).expanduser()
    try:
        tree = Tree(repo_path, base)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = exc.stderr.decode().strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        raise TreeUnavailable(f"cannot read base '{base}' in {repo}: {detail}") from exc
    findings = lint_tasks(
        tasks,
        tree,
        features=features,
        completed_deps=completed_deps,
        pending_deps=pending_deps,
    )
    if new_plan:
        findings.extend(task_size(tasks))
        findings.extend(task_oversized_risk(tasks, tree=tree))
    if against_active_runs:
        from . import tracking
        live_add = tuple(dict.fromkeys([*tree.additive_paths(), *tracking.load_additive_paths(repo_path)]))
        findings.extend(active_run_conflicts(
            tasks,
            repo=repo_path,
            additive=live_add,
            runs_root=runs_root,
        ))
    errors = [f for f in findings if severity(f, version, new_plan=new_plan) == ERROR]
    return errors, [f for f in findings if f not in errors]


class TreeUnavailable(RuntimeError):
    """The base commit cannot be read, so no content check can run."""


def describe(errors: list[Finding], limit: int = 12) -> str:
    """One message that names each rule id and path, for a refusal or a repair prompt."""
    lines = [f.line() for f in errors[:limit]]
    if len(errors) > limit:
        lines.append(f"... {len(errors) - limit} more")
    return f"dag-lint: {len(errors)} error(s):\n  " + "\n  ".join(lines)


def _extract_raw_tasks_for_feature_lint(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract task ids and deps from a raw JSON DAG even when schema v2 or wave-compiler refused it."""
    out: list[dict[str, Any]] = []
    if raw.get("schemaVersion") == 2 and isinstance(raw.get("nodes"), list):
        for node in raw["nodes"]:
            if isinstance(node, dict) and isinstance(node.get("tasks"), list):
                for t in node["tasks"]:
                    if isinstance(t, dict) and isinstance(t.get("id"), str):
                        out.append({"id": t["id"], "deps": t.get("deps") if isinstance(t.get("deps"), list) else []})
        return out
    items = raw.get("nodes") if "nodes" in raw else raw.get("tasks")
    if isinstance(items, dict):
        items = list(items.values())
    if not isinstance(items, list):
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        subs = item.get("subtasks") if "subtasks" in item else item.get("batches")
        parent_deps = item.get("deps") if isinstance(item.get("deps"), list) else []
        if isinstance(subs, list) and subs:
            for sub in subs:
                if isinstance(sub, dict) and isinstance(sub.get("id"), str):
                    sdeps = sub.get("deps") if isinstance(sub.get("deps"), list) else []
                    out.append({"id": sub["id"], "deps": [*parent_deps, *sdeps]})
        elif isinstance(item.get("id"), str):
            out.append({"id": item["id"], "deps": list(parent_deps)})
    return out


def _raw_feature_findings_on_invalid(source: str | Path) -> tuple[int, list[Finding]] | None:
    """When `load_document` fails on a JSON DAG due to `features` or uncompleted external `deps`,
    return the L027..L030 findings directly so `dag-lint` reports exact rule codes."""
    from . import dag_loader
    try:
        text, is_json = dag_loader._read_source(source)
        if not is_json:
            return None
        raw = json.loads(text)
    except Exception:
        return None
    if not isinstance(raw, dict) or "features" not in raw:
        return None
    raw_tasks = _extract_raw_tasks_for_feature_lint(raw)
    completed: list[str] = []
    for ckey in ("completed_deps", "satisfied_deps", "external_completed_deps"):
        cval = raw.get(ckey)
        if isinstance(cval, list):
            completed.extend(d for d in cval if isinstance(d, str))
    pending = [d for d in (raw.get("pending_deps") or ()) if isinstance(d, str)] if isinstance(raw.get("pending_deps"), list) else []
    feat_findings = lint_features(raw_tasks, raw["features"], completed_deps=completed, pending_deps=pending)
    if not feat_findings:
        return None
    return int(raw.get("schemaVersion") or 1), feat_findings


def lint_prereqs(source: str | Path) -> list[Finding]:
    """Check top-level `prereqs` list (rule L031).

    Each entry is a dict with:
      - `id`: prerequisite identifier (e.g. "ZOOM_CLIENT_ID")
      - `kind`: "env" | "manual"
      - `env_var`: required env variable name (for kind="env")
      - `env_file`: optional dotenv file path to check in addition to os.environ
      - `status`: "ready" | "pending" (for kind="manual")
      - `description`: human-readable action needed from the founder
    """
    from . import dag_loader
    findings: list[Finding] = []
    try:
        text, is_json = dag_loader._read_source(source)
        if not is_json:
            return findings
        raw = json.loads(text)
    except Exception:
        return findings
    prereqs = raw.get("prereqs") if isinstance(raw, dict) else None
    if not isinstance(prereqs, list):
        return findings
    for item in prereqs:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "prereq")
        kind = str(item.get("kind") or "manual").lower()
        desc = str(item.get("description") or "founder prerequisite not satisfied")
        if kind == "env":
            var = str(item.get("env_var") or pid).strip()
            env_file = item.get("env_file")
            found = bool(os.environ.get(var, "").strip())
            if not found and isinstance(env_file, str) and env_file.strip():
                ep = Path(env_file).expanduser()
                if ep.is_file():
                    for line in ep.read_text(encoding="utf-8", errors="ignore").splitlines():
                        s = line.strip()
                        if s.startswith(f"{var}=") and s.split("=", 1)[1].strip():
                            found = True
                            break
            if not found:
                findings.append(Finding(
                    "L031",
                    pid,
                    f"required env prerequisite {var!r} is missing ({desc}); collect before starting JBI",
                    var,
                ))
        else:
            status = str(item.get("status") or "pending").lower()
            if status != "ready":
                findings.append(Finding(
                    "L031",
                    pid,
                    f"manual prerequisite {pid!r} is {status!r} ({desc}); complete before starting JBI",
                    status,
                ))
    return findings


def lint_document_findings(
    source: str | Path,
    *,
    repo: Path | None = None,
    base: str | None = None,
    new_plan: bool = True,
    against_active_runs: bool = False,
    runs_root: Path | None = None,
) -> tuple[int, list[Finding]]:
    """(schema version, findings) of a DAG file. The version and `new_plan` decide severities."""
    from . import dag_loader
    try:
        doc = dag_loader.load_document(source)
    except dag_loader.Invalid:
        fallback = _raw_feature_findings_on_invalid(source)
        if fallback is not None:
            return fallback
        raise
    repo_path = Path(repo or doc.get("repo") or ".").expanduser()
    base_ref = base or str(doc.get("base") or "HEAD")
    features = doc["features"] if "features" in doc else OMITTED
    tree = Tree(repo_path, base_ref)
    findings = lint_tasks(
        doc["tasks"],
        tree,
        features=features,
        completed_deps=doc.get("completed_deps"),
        pending_deps=doc.get("pending_deps"),
    )
    findings.extend(lint_prereqs(source))
    if new_plan:
        findings.extend(task_size(doc["tasks"]))
        findings.extend(task_oversized_risk(doc["tasks"], tree=tree))
    if against_active_runs:
        from . import tracking
        live_add = tuple(dict.fromkeys([*tree.additive_paths(), *tracking.load_additive_paths(repo_path)]))
        findings.extend(active_run_conflicts(
            doc["tasks"],
            repo=repo_path,
            additive=live_add,
            runs_root=runs_root,
        ))
    return int(doc.get("schemaVersion") or 1), findings


def lint(source: str | Path, *, repo: Path | None = None, base: str | None = None) -> list[Finding]:
    return lint_document_findings(source, repo=repo, base=base)[1]


def add_parser(subparsers: Any) -> Any:
    """Register `jbi dag-lint` (alias `jbi lint`) on the main CLI."""
    p = subparsers.add_parser(
        "dag-lint",
        aliases=["lint"],
        help="check a DAG against its base commit (rules L001 to L038)",
    )
    _arguments(p)
    return p


def _arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("dag", type=Path)
    ap.add_argument("--repo", type=Path, help="repository (default: the DAG 'repo' field)")
    ap.add_argument("--base", help="commit to check against (default: the DAG 'base' field, else HEAD)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--questions", action="store_true",
                    help="print each L020 to L023 finding as a numbered founder question (R15)")
    ap.add_argument("--resume", action="store_true",
                    help="check as a stored plan that resumes (L002 stays warning; L033, L034 and L038 skip)")
    ap.add_argument("--against-active-runs", action="store_true",
                    help="also report L002 when a task overlaps a live claim of a run in flight (read-only)")
    ap.add_argument("--runs-root", type=Path, default=None,
                    help="runs directory for --against-active-runs (default: ~/.just-build-it/runs)")


def run(args: argparse.Namespace) -> int:
    """Exit 0 when clean, 1 when any finding exists (an error or a warning), 2 when the DAG cannot be checked.
    Every ERROR gives exit 1; `--questions` also gives exit 1 while a question is open."""
    from . import dag_loader                      # the loader imports this module
    new_plan = not bool(getattr(args, "resume", False))
    try:
        version, findings = lint_document_findings(
            args.dag,
            repo=args.repo,
            base=args.base,
            new_plan=new_plan,
            against_active_runs=bool(getattr(args, "against_active_runs", False)),
            runs_root=getattr(args, "runs_root", None),
        )
    except dag_loader.Invalid as exc:
        print(f"dag-lint: the DAG is invalid before content checks: {exc}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as exc:
        print(f"dag-lint: cannot read the base commit: {exc.stderr.decode().strip()}", file=sys.stderr)
        return 2
    if args.questions:
        qs = questions(findings)
        print("\n".join(qs) if qs else "dag-lint: no open founder question")
        errors = [f for f in findings if severity(f, version, new_plan=new_plan) == ERROR]
        print(f"dag-lint: {len(qs)} open question(s), {len(errors)} error(s)")
        return 1 if qs or errors else 0
    if args.json:
        print(json.dumps(
            [dict(asdict(f), severity=severity(f, version, new_plan=new_plan)) for f in findings],
            indent=1,
        ))
    else:
        for f in findings:
            print(f"{severity(f, version, new_plan=new_plan).upper()} {f.line()}")
        print(f"dag-lint: {len(findings)} finding(s)" if findings else "dag-lint: clean")
    return 1 if findings else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jbi dag-lint", description=__doc__.splitlines()[0])
    _arguments(ap)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
