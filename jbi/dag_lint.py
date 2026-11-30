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

from . import dag_loader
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

    @classmethod
    def from_files(cls, files: Iterable[str]) -> "Tree":
        tree = cls.__new__(cls)
        tree.repo, tree.commit = Path("."), "(memory)"
        tree.files = set(files)
        tree.dirs = set()
        for f in tree.files:
            parts = Path(f).parts
            tree.dirs.update(str(Path(*parts[:i])) for i in range(1, len(parts)))
        return tree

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


def lint_tasks(tasks_list: list[dict[str, Any]], tree: Tree) -> list[Finding]:
    tasks = {t["id"]: t for t in tasks_list}
    anc = _ancestors(tasks)
    findings: list[Finding] = []
    ids = list(tasks)

    for tid in ids:
        task = tasks[tid]
        for own in task.get("owns") or ():
            if _is_glob(own) or tree.exists(own) or _made_by(own, tid, tasks, anc):
                continue
            findings.append(Finding("L001", tid, "owned path is absent at the base commit; no ancestor "
                                    "owns it and the task does not list it in 'creates'", own))

        acc = str(task.get("acceptance") or "")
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

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if b in anc[a] or a in anc[b]:
                continue
            if _owns_overlap(tasks[a].get("owns") or (), tasks[b].get("owns") or ()):
                findings.append(Finding("L002", a, f"owns overlap with '{b}', and deps do not order "
                                        "the two tasks", b))
    return findings


def lint(source: str | Path, *, repo: Path | None = None, base: str | None = None) -> list[Finding]:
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
