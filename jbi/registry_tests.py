"""Repository-wide registry and census tests, run by the host before a review and before a merge.

55% of the CI reds came from tests that check a list against the whole repository (audit R4).
The list is data: `<repo>/.jbi/registry-tests.json`, else `jbi/data/registry-tests.json`.
Add a test there when it turns CI red for two tasks. The tests run in the acceptance fence,
because the code under test has had no review.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from . import agents, policy_files, tool_fence, worktrees as wt
from .shim import run_command

DEFAULT_FILE = Path(__file__).resolve().parent / "data" / "registry-tests.json"
REPO_FILE = Path(".jbi") / "registry-tests.json"
# One census at a time on this host: it needs up to 4.4 GiB, and the fence hides its own lock.
LOCK_FILE = Path(tempfile.gettempdir()) / f"jbi-registry-tests-{os.getuid()}.lock"
HEAVY_TESTS = ("p02-source-census.spec.ts",)
# The other tests are light. With one lock for all, six approved tasks waited in one line while each CI
# lane was empty (2026-12-25).
LIGHT_SLOTS = 2
_BASE_RED: dict[tuple[str, str], bool] = {}     # (base commit, test) -> red there
# A log line of the code under test can end without a newline, directly before FAIL (2026-12-25: C01-FX1
# got 12 red names for one red test).
_FAIL_RE = re.compile(r"FAIL\s+(\S.*)$", re.M)
_CENSUS_RE = re.compile(r"e01-census: (?:pinned store drifted|unreviewed )")
_LOG_RE = re.compile(r"^(?:\x1b\[[0-9;]*m)*\[Nest\] ")


@dataclass(frozen=True)
class Group:
    """Tests that one runner call covers. `when` holds the changed-path prefixes that need them."""
    cwd: str
    runner: str
    when: tuple[str, ...]
    tests: tuple[str, ...]
    timeout_sec: float = 600.0
    fixes: tuple[tuple[str, str, str], ...] = ()      # (test, the file that repairs it, what to do there)


def _parse_groups(text: str) -> list[Group]:
    doc = json.loads(text)
    if not isinstance(doc, dict) or not isinstance(doc.get("groups"), list):
        raise ValueError("registry-tests.json must contain an object with a 'groups' list")
    return [Group(str(g["cwd"]), str(g["runner"]), tuple(g["when"]), tuple(g["tests"]),
                  float(g.get("timeout_sec") or 600.0),
                  tuple((str(f["test"]), str(f["file"]), str(f["do"])) for f in g.get("fixes") or ()))
            for g in doc["groups"]]


def _load_default(*, warn: Callable[[str], None] | None = None) -> list[Group]:
    return policy_files.DEFAULT.load(DEFAULT_FILE, _parse_groups, list, key="registry-tests", warn=warn)


def load(repo: Path | None, *, warn: Callable[[str], None] | None = None) -> list[Group]:
    """The groups of the target repository (its own checkout, never the agent's worktree).

    Reloads when the file's modification time or size changes and keeps the last valid
    groups with one warning on parse failure."""
    if repo is not None:
        repo_path = Path(repo) / REPO_FILE
        if repo_path.is_file():
            return policy_files.DEFAULT.load(
                repo_path, _parse_groups, lambda: _load_default(warn=warn),
                key="registry-tests", warn=warn,
            )
        policy_files.DEFAULT.clear(repo_path)
    return _load_default(warn=warn)


def fixes_for(repo: Path | None, detail: str, *, warn: Callable[[str], None] | None = None) -> list[tuple[str, str]]:
    """(file, what to do there) for each red test in the first line of `detail` that has a known repair."""
    first = detail.split("\n", 1)[0]
    return [(path, do) for group in load(repo, warn=warn) for test, path, do in group.fixes if test in first]


@contextlib.contextmanager
def _host_slot(tests: Iterable[str]):
    """Hold the census lock for a heavy test, else one of the light slots."""
    heavy = any(t.endswith(HEAVY_TESTS) for t in tests)
    paths = [LOCK_FILE] if heavy else [LOCK_FILE.with_suffix(f".light{n}") for n in range(LIGHT_SLOTS)]
    fds: list[int] = []
    try:
        for path in paths:
            fds.append(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600))
        if heavy:
            fcntl.flock(fds[0], fcntl.LOCK_EX)      # the kernel keeps the order of the waiting runs
        while not heavy and not any(_try_lock(fd) for fd in fds):
            time.sleep(0.5)
        yield
    finally:
        for fd in fds:
            os.close(fd)


def _try_lock(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def run_fenced(root: Path, group: Group, tests: Iterable[str], *, prefix: str = "", **kw) -> tuple[int | None, str]:
    """Run `tests` in the acceptance fence. Returns (exit code or None on a timeout, output).

    A fence that does not start raises `FenceError`: its exit code is no result of a test."""
    from claude_mux_lite.sandbox import acceptance_argv
    tests = list(tests)
    command = f"cd {group.cwd} && {prefix}{group.runner} {' '.join(tests)}"
    with _host_slot(tests):
        result = run_command(acceptance_argv(command, root), cwd=root, env=agents.child_env(None),
                             timeout=group.timeout_sec, **kw)
        if result.returncode and result.output.startswith("bwrap: "):
            # A test can print this text too, so an empty command decides.
            probe = run_command(acceptance_argv("exit 0", root), cwd=root, env=agents.child_env(None), timeout=60, **kw)
            if probe.returncode:
                raise tool_fence.FenceError(f"the fence did not start: {probe.output.strip()[:300]}")
    return result.returncode, result.output


def _failed(tests: list[str], output: str) -> list[str]:
    """The tests that the runner names on a FAIL line, or all when it names none."""
    lines = _FAIL_RE.findall(output)
    return [t for t in tests if any(t in line for line in lines)] or tests


def _evidence(output: str, limit: int = 12000) -> str:
    """The FAIL blocks without application log lines, then the end of the output."""
    lines = output.splitlines()
    blocks: list[str] = []
    for n, line in enumerate(lines):
        hit = _FAIL_RE.search(line)
        if hit:
            blocks += [hit.group(0), *(x for x in lines[n + 1:n + 60] if not _LOG_RE.match(x) and "FAIL " not in x)]
    if not blocks:
        # The E01 census prints 70 rows of inventory and names the failure in one of the last lines. Four
        # attempts of one task read the rows as the failure (2026-12-28: S04-B3c).
        blocks = [x for x in lines if _CENSUS_RE.match(x)]
    tail = "\n".join(x for x in lines[-40:] if not _LOG_RE.match(x))
    return f"{chr(10).join(blocks)[:limit]}\n{tail}" if blocks else output[-limit:]


def _red_at_base(repo: Path, base_sha: str, group: Group, tests: list[str], *,
                 log: Callable[[str], None] = lambda _m: None, **kw) -> list[str]:
    """The tests that are red at `base_sha` too, in a checkout that this call makes and removes.

    One red run is no proof: on 2026-12-27 one bad run of a green census excused a real red in two tasks.
    A test is red at the base only when two runs there name it on a FAIL line. Nothing else is kept."""
    unknown = [t for t in tests if (base_sha, t) not in _BASE_RED]
    if unknown:
        parent = Path(tempfile.mkdtemp(prefix="jbi-registry-base-"))
        tree = parent / "tree"
        try:
            wt.git(repo, "worktree", "add", "-q", "--detach", str(tree), base_sha)
            wt.prepare_worktree(tree, repo=repo)
            present = [t for t in unknown if (tree / group.cwd / t).is_file()]
            red, no_name = present, []
            for _run in range(2):
                if not red:
                    break
                code, output = run_fenced(tree, group, red, **kw)
                named = [t for t in red if any(t in line for line in _FAIL_RE.findall(output))] if code else []
                if named:
                    log(f"base {base_sha[:9]} run {_run + 1}: {_evidence(output, 600)[:600]}")
                elif code != 0:
                    log(f"base {base_sha[:9]} run {_run + 1} gave exit {code} and named no test: {output[-400:]}")
                    no_name = red
                red = named
        finally:
            wt.remove_worktree(repo, tree)
            shutil.rmtree(parent, ignore_errors=True)
        _BASE_RED.update({(base_sha, t): t in red for t in unknown if t not in no_name})
    return [t for t in tests if _BASE_RED.get((base_sha, t))]


def check(repo: Path, worktree: Path, base_sha: str, changed: Iterable[str], *,
          proven: Iterable[str] = (), log: Callable[[str], None] = lambda _m: None, **kw) -> tuple[bool, str]:
    """(passed, output of the red tests). A test that is red at the base too does not block the task.

    `proven` names tests that the caller has just seen pass on this tree."""
    changed = list(changed)
    for group in load(repo):
        if not any(p.startswith(group.when) for p in changed):
            continue
        tests = [t for t in group.tests if t not in proven and (worktree / group.cwd / t).is_file()]
        if not tests:
            continue
        code, output = run_fenced(worktree, group, tests, **kw)
        if code == 0:
            continue
        if code is None:
            log(f"registry tests passed {group.timeout_sec:.0f}s without a result; CI still runs them")
            continue
        red = _failed(tests, output)
        old = _red_at_base(repo, base_sha, group, red, log=log, **kw)
        if old:
            log(f"registry tests are red at base {base_sha[:9]} too, so they do not block: {', '.join(old)}")
        new = [t for t in red if t not in old]
        if new:
            if old:
                code, output = run_fenced(worktree, group, new, **kw)
                if not code:            # only the tests that are red at the base were red (or no result: CI decides)
                    log(f"registry tests: a second run without the red tests of the base gave exit {code}")
                    continue
            return False, f"registry tests failed (exit {code}): {', '.join(new)}\n{_evidence(output)}"
    return True, ""
