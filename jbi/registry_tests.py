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
import shlex
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from . import agents, policy_files, providers, tool_fence, worktrees as wt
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
        result = run_command(tool_fence.guarded(acceptance_argv(command, root)), cwd=root, env=agents.child_env(None),
                             timeout=group.timeout_sec, life=True, **kw)
        tool_fence.require_start(result)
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


# ---- the near suites ---------------------------------------------------------------------
# 2026-12-31: TPH-B2 and D06-B4i passed every review, and then CI was red for an older suite that imports a file
# that they changed. Each lost more than 50 minutes in the merge step. These suites run after the acceptance.

NEAR_SENTENCE = ("An older test that your change breaks. Repair the code, or, if the expectation or the test double is "
                 "out of date, say so in the receipt; add no branch to product code for a test double.")
NEAR_MAX_SUITES = 400       # one shell argument holds 128 KiB; the time limit ends a run long before this number
_IMPORT_RE = re.compile(r"""(?:\bfrom\s*|\bimport\s*\(\s*|\bimport\s+|\brequire\s*\(\s*|\brequire(?:Actual|Mock)\s*(?:<[^>]*>)?\(\s*)"""
                        r"""(?:'(\.[^'\n]+)'|"(\.[^"\n]+)")""")
_TYPE_IMPORT_RE = re.compile(r"""\b(?:import|export)\s+type\s[^;'"]*?from\s*(?:'[^'\n]+'|"[^"\n]+")""")     # jest drops these too
_PATH_RE = re.compile(r"[\w.@+-]+(?:/[\w.@+()\[\]-]+)+")
_COMMENT_RE = re.compile(r"/\*.*?\*/|(?:^|(?<=\s))//[^\n]*", re.S | re.M)
# A suite needs a real database when it stops without one: it calls the helper that throws, or it throws itself.
# The name of a Mongo type, of a provider or of a variable proves nothing, because a suite with a fake database has
# them too. `x ? requireTestMongoUri() : ''` is an optional part, and `() => requireTestMongoUri()` tests the helper.
_NEEDS_DATABASE_RE = re.compile(
    r"(?<!function )(?<!\? )(?<!=> )\b(?:require\w*MongoUri\(\s*\)|testOrmConnection\((?:[^,()]|\([^()]*\))*,?\s*\))"
    r"|throw new Error\(\s*[`'\"][^`'\"\n]*MONGO\w*_UR[IL] is (?:required|not set)")
_OPTIONAL_PART_RE = re.compile(r"\b(?:describe|it|test)\.skip\b")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_RESULT_RE = re.compile(r"(?:PASS|FAIL)\s+((?:\S+\s+)?\S*\.spec\.ts\b.*)$", re.M)
# The reason of a suite that has no server: a refused connection, or its own message about the missing address.
_NO_SERVICE_RE = re.compile(r"ECONNREFUSED|MongoServerSelectionError|MongoNetworkError|MaxRetriesPerRequestError"
                            r"|\bno (?:disposable )?(?:Mongo|Redis)\b|(?:MONGO\w*|REDIS)_UR[IL] is (?:required|not set)"
                            r"|\brequires\b[^\n]{0,80}(?:MONGO\w*|REDIS)_UR[IL]")
_NEAR_BASE: dict[tuple[str, str, str], str] = {}        # (base commit, folder and services, suite) -> its answer there
NEAR_FAILED = "near tests failed"
NEAR_NAMES = 10
NEAR_LINES = 200


@dataclass(frozen=True)
class Near:
    """Where the suites are that can be near a change. `runner` takes the paths of the suites as its last words."""
    cwd: str
    src: str
    runner: str
    timeout_sec: float = 300.0
    ignore: tuple[str, ...] = ()        # suites that the runner refuses, or that this step must not run


@dataclass(frozen=True)
class NearResult:
    """`red` blocks the task. `complete` is true only when each selected suite ran. `note` is the line for the record."""
    red: bool = False
    complete: bool = True
    stopped: bool = False
    note: str = ""
    detail: str = ""
    names: tuple[str, ...] = ()         # the red suites


def _parse_near(text: str) -> list[Near]:
    doc = json.loads(text)
    return [Near(str(n["cwd"]), str(n["src"]), str(n["runner"]), float(n.get("timeout_sec") or 300.0),
                 tuple(str(p) for p in n.get("ignore") or ())) for n in doc.get("near") or ()]


def load_near(repo: Path | None, *, warn: Callable[[str], None] | None = None) -> list[Near]:
    """The `near` entries of the list file. A list file of the repository replaces the default one."""
    own = Path(repo) / REPO_FILE if repo is not None else None
    path = own if own is not None and own.is_file() else DEFAULT_FILE
    return policy_files.DEFAULT.load(path, _parse_near, list, key="near-tests", warn=warn)


def _source(path: Path) -> str:
    """The text of a regular file. The host follows no link that an agent made."""
    try:
        return "" if path.is_symlink() or not path.is_file() else path.read_text("utf-8", "replace")
    except OSError:
        return ""


def _imports(rel: str, text: str) -> list[tuple[str, ...]]:
    """For each relative import of the file `rel`: the paths that it can name."""
    out = []
    for spec in dict.fromkeys(a or b for a, b in _IMPORT_RE.findall(_TYPE_IMPORT_RE.sub("", text))):
        base = os.path.normpath(os.path.join(os.path.dirname(rel), spec))
        out.append((base + ".ts", base + ".tsx", base, base + "/index.ts", re.sub(r"\.js$", ".ts", base)))
    return out


def _path_ends(changed: Iterable[str]) -> set[str]:
    """Each end of a changed path with two parts or more: `w03/cases.json`, but never the bare `package.json`."""
    parts = [p.split("/") for p in changed]
    return {"/".join(p[n:]) for p in parts for n in range(len(p) - 1)}


def _names_path(text: str, ends: set[str]) -> bool:
    """True when `text` names a changed file. A suite can read a file that it does not import (2026-12-31: W03-B8)."""
    return any(re.sub(r"^(?:\.{1,2}/)+", "", p).rstrip(".") in ends for p in _PATH_RE.findall(text))


def near_suites(root: Path, near: Near, changed: Iterable[str], skip: Iterable[str] = ()) -> tuple[list[str], list[str]]:
    """(changed spec files, spec files that directly import a changed file and then those that name one in their text),
    as paths from `near.cwd`.

    `changed` holds repository paths. It names a deleted file too, because its importers are red."""
    changed, skip = set(changed), set(skip)
    ignore = [re.compile(p) for p in near.ignore]
    first: list[str] = []
    then: list[str] = []
    named: list[str] = []
    ends = _path_ends(changed)
    top = Path(root).resolve() / near.cwd / near.src
    # A suite names a file by two parts or more, or imports it. So a file in the root folder selects nothing. Each other
    # one leaves its name in the suite, and `index.ts` can leave only the name of its folder.
    words = {w for p in changed if "/" in p for w in [Path(p).name.split(".")[0] or Path(p).name]
             + ([Path(p).parent.name] if Path(p).stem == "index" else [])}
    if not words or os.path.realpath(top) != str(top):          # the host follows no link that an agent made
        return first, then
    for folder, folders, files in os.walk(top):
        folders[:] = sorted(d for d in folders if d != "node_modules")
        for name in sorted(files):
            path = Path(folder) / name
            rel = f"{near.cwd}/{near.src}{path.relative_to(top).as_posix()}"
            suite = rel[len(near.cwd) + 1:]
            if not name.endswith(".spec.ts") or suite in skip or any(p.search(suite) for p in ignore):
                continue
            text = _source(path)
            if text and rel in changed:
                first.append(suite)
            elif not any(w in text for w in words):
                continue
            elif text and any(p in changed for names in _imports(rel, text) for p in names):
                then.append(suite)
            elif _names_path(text, ends):
                named.append(suite)
    return first, [*then, *named]


def needs_database(root: Path, cwd: str, suite: str) -> bool:
    """True when the suite stops without a real database, by itself or in a test helper that it imports."""
    rel = f"{cwd}/{suite}"
    text = _COMMENT_RE.sub("", _source(root / rel))
    if _OPTIONAL_PART_RE.search(text):          # it skips its database part by itself, and its other part must run
        return False
    if _NEEDS_DATABASE_RE.search(text):
        return True
    for names in _imports(rel, text):
        helper = next((p for p in names if (root / p).is_file()), "")
        if ("/__tests__/" in helper or ".spec." in helper) and not helper.endswith(".spec.ts") \
                and _NEEDS_DATABASE_RE.search(_COMMENT_RE.sub("", _source(root / helper))):
            return True
    return False


@contextlib.contextmanager
def _near_slot(stopped: Callable[[], bool], log: Callable[[str], None]):
    """Hold the near lock: one near run at a time on this host. Yields False when the task must stop first.

    It is not the census lock. An approved task waits for the census before its merge, and it must not wait for this."""
    fd = os.open(LOCK_FILE.with_suffix(".near"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    told = False
    try:
        while not stopped() and not _try_lock(fd):
            if not told:
                told = True
                log("near tests: waiting for the test lock of the host; no model slot is held")
            time.sleep(0.5)
        yield not stopped()
    finally:
        os.close(fd)


def _run_near(root: Path, group: Group, tests: Iterable[str], *, services: tuple[Path, dict] | None = None,
              timeout: float | None = None, **kw) -> tuple[int | None, str]:
    """One runner call in the acceptance fence. The caller holds the lock. A fence that does not start raises."""
    from claude_mux_lite.sandbox import acceptance_argv
    command = f"cd {shlex.quote(group.cwd)} && {group.runner} {shlex.join(tests)}"
    argv = acceptance_argv(command, root, services_dir=services[0] if services else None)
    result = run_command(tool_fence.guarded(argv), cwd=root, env=agents.child_env(None, extra=services[1] if services else {}),
                         timeout=timeout or group.timeout_sec, life=True, **kw)
    tool_fence.require_start(result)
    return result.returncode, result.output


def _answers(tests: Iterable[str], output: str) -> dict[str, tuple[str, str]]:
    """suite -> ("PASS" or "FAIL", its block), for each suite that the runner gave a result for."""
    text = _ANSI_RE.sub("", output)
    hits = list(_RESULT_RE.finditer(text))
    out: dict[str, tuple[str, str]] = {}
    for test in tests:
        name = re.compile(r"(?:^|[\s/])" + re.escape(test) + r"(?:\s|$)")
        for n, hit in enumerate(hits):
            word = hit.group(0)[:4]
            if name.search(hit.group(1)) and (test not in out or (word == "FAIL" and out[test][0] == "PASS")):
                block = text[hit.start():hits[n + 1].start() if n + 1 < len(hits) else len(text)]
                out[test] = word, block.split("\nTest Suites:")[0]
    return out


def _ask(run: Callable[[list[str]], tuple[int | None, str]], tests: list[str]) -> dict[str, tuple[str, str]]:
    """The answers for `tests`. A run that ended early says nothing about the others: they run one more time."""
    said: dict[str, tuple[str, str]] = {}
    for _try in range(2):
        left = [t for t in tests if t not in said]
        if left:
            said.update(_answers(left, run(left)[1]))
    return said


def _few(names: Iterable[str]) -> str:
    names = list(names)
    more = f" and {len(names) - NEAR_NAMES} more" if len(names) > NEAR_NAMES else ""
    return ", ".join(names[:NEAR_NAMES]) + more


def _redacted(text: str, folders: Iterable[Path]) -> str:
    """`providers.redact`, but a path of a file in `folders` stays: the redaction takes a long path for a token."""
    kept: list[str] = []

    def keep(hit: re.Match[str]) -> str:
        try:
            real = any((f / hit.group(0)).is_file() for f in folders)
        except OSError:                         # a name that is too long
            real = False
        if not real:
            return hit.group(0)
        kept.append(hit.group(0))
        return f"\0{len(kept) - 1}\0"
    folders = list(folders)
    hidden = re.sub(r"[\w.@+-]+(?:/[\w.@+\[\]-]+)+", keep, text.replace("\0", ""))
    return re.sub(r"\0(\d+)\0", lambda m: kept[int(m.group(1))], providers.redact(hidden))


def _near_blocks(tests: list[str], output: str, limit: int = 80) -> str:
    """For each red suite: its FAIL line, its first failed case in full, and the names of its other failed cases.

    Each suite gets the same share of `limit` lines, so a long first block hides no other suite."""
    said, tests = _answers(tests, output), tests[:NEAR_NAMES]
    share, out = limit // max(1, len(tests)), []
    for test in tests:
        body = [x for x in said.get(test, ("", ""))[1].splitlines()[1:] if x.strip() and not _LOG_RE.match(x)]
        cases = [n for n, x in enumerate(body) if x.lstrip().startswith("\u25cf ")]
        names = list(dict.fromkeys(body[n].strip() for n in cases[1:]))[:share // 2]
        first = body[cases[0]:cases[1] if len(cases) > 1 else len(body)] if cases else body
        out += [f"FAIL {test}", *first[:share - 1 - len(names)], *names]
    return "\n".join(x[:400] for x in out)


def _near_base(repo: Path, base_sha: str, group: Group, tests: list[str], kind: str,
               run: Callable[[Path, list[str]], tuple[int | None, str]]) -> dict[str, str]:
    """What the base says of each suite: PASS, FAIL (red in two runs), NO SERVICE (red for a missing server) or NEW.

    A suite with no entry has no answer. One red run is no proof, so a second run must repeat it."""
    where = group.cwd + kind
    unknown = [t for t in tests if (base_sha, where, t) not in _NEAR_BASE]
    if unknown:
        parent = Path(tempfile.mkdtemp(prefix="jbi-near-base-"))
        tree = parent / "tree"
        try:
            wt.git(repo, "worktree", "add", "-q", "--detach", str(tree), base_sha)
            wt.prepare_worktree(tree, repo=repo)
            there = [t for t in unknown if (tree / group.cwd / t).is_file()]
            answer = {t: "NEW" for t in unknown if t not in there}
            said = _ask(lambda some: run(tree, some), there)
            answer.update({t: "PASS" if word == "PASS" else "NO SERVICE" for t, (word, block) in said.items()
                           if word == "PASS" or _NO_SERVICE_RE.search(block)})
            once = [t for t in said if t not in answer]
            if once:
                answer.update({t: word for t, (word, _b) in _ask(lambda some: run(tree, some), once).items()})
        finally:
            wt.remove_worktree(repo, tree)
            shutil.rmtree(parent, ignore_errors=True)
        _NEAR_BASE.update({(base_sha, where, t): word for t, word in answer.items()})
    return {t: _NEAR_BASE[(base_sha, where, t)] for t in tests if (base_sha, where, t) in _NEAR_BASE}


def near(repo: Path, worktree: Path, base_sha: str, changed: Iterable[str], entry: Near, *,
         services: Callable[[], contextlib.AbstractContextManager] | None = None,
         stopped: Callable[[], bool] = lambda: False, log: Callable[[str], None] = lambda _m: None, **kw) -> NearResult:
    """Run the suites near the change: the changed ones first, then the direct importers, then those that name a changed file.

    THE RULE. A red suite blocks when its repeat is red too and the base shows PASS for it. A suite that the base does
    not have blocks after a red repeat. A run that ended early proves nothing: the suites with no answer run one more time,
    and a suite that still has no answer does not block. A suite that is red for a missing server is no red when the base
    is red for a missing server too. The tree passes only when each run ends with exit 0, each suite has a PASS line, and
    no suite was left out because the Mongo of the task is gone.

    `services` gives (socket folder, environment) of the Mongo that the task already has, or None. Without it, a suite
    that needs a real database does not run."""
    root = Path(worktree).resolve()
    listed = {t for g in load(repo) if g.cwd == entry.cwd for t in g.tests}
    first, then = near_suites(root, entry, changed, listed)
    if not first and not then:
        return NearResult()
    data = {t for t in (*first, *then) if needs_database(root, entry.cwd, t)}
    group = Group(entry.cwd, entry.runner, (), (), entry.timeout_sec)
    said: dict[str, tuple[str, str]] = {}
    codes: list[int | None] = []
    with contextlib.ExitStack() as held:
        with _near_slot(stopped, log) as ready:
            if not ready:
                return NearResult(complete=False, stopped=True)
            given = held.enter_context(services()) if services is not None else None
            left = set() if given else data
            parts = [[t for t in part if t not in left] for part in (first, then)]
            wanted = [t for part in parts for t in part]
            end = time.monotonic() + entry.timeout_sec
            room = NEAR_MAX_SUITES
            for part in parts:
                now, room = part[:room], room - len(part[:room])
                if now and not stopped():
                    rest = end - time.monotonic()
                    code, output = _run_near(root, group, now, services=given, timeout=rest, **kw) if rest > 1 else (None, "")
                    codes.append(code)
                    said.update(_answers(now, output))
        if stopped():
            return NearResult(complete=False, stopped=True)
        passed = (all(c == 0 for c in codes) and all(said.get(t, ("",))[0] == "PASS" for t in wanted)
                  and not (left and services is not None))
        skipped = f"; {len(left)} suites need a database that this task does not have, and did not run" if left else ""

        def result(text: str, **more) -> NearResult:
            count = "" if passed else f"not complete: {len(said)} of {len(wanted)} suites ran; "
            return NearResult(**{"complete": passed, "note": f"near tests: {count}{text}{skipped}", **more})

        red = [t for t in wanted if said.get(t, ("",))[0] == "FAIL"]
        if not wanted:
            return result("no suite to run")
        if not red:
            return result(f"{len(wanted)} suites passed" if passed else
                          f"exit {', '.join('timeout' if c is None else str(c) for c in codes)}; CI runs all of them")
        text: list[str] = []

        def runs() -> Callable[[Path, list[str]], tuple[int | None, str]]:
            until = time.monotonic() + 2 * entry.timeout_sec        # for all runs of one tree, without the wait for the lock

            def run(tree: Path, tests: list[str]) -> tuple[int | None, str]:
                nonlocal until
                asked = time.monotonic()
                with _near_slot(stopped, log) as free:
                    until += time.monotonic() - asked
                    limit = min(entry.timeout_sec, until - time.monotonic())
                    return _run_near(Path(tree), group, tests, services=given, timeout=limit, **kw) if free and limit > 1 \
                        else (None, "")
            return run

        def here(tests: list[str]) -> tuple[int | None, str]:
            code, output = again(root, tests)
            text.append(output)
            return code, output
        again, there = runs(), runs()
        kind = "+database" if given else ""
        alone = [t for t in red if _NO_SERVICE_RE.search(said[t][1])]
        base = _near_base(repo, base_sha, group, alone, kind, there) if alone else {}
        alone = [t for t in alone if base.get(t) in ("NO SERVICE", "NEW")]
        repeat = _ask(here, [t for t in red if t not in alone])
        twice = [t for t, (word, _b) in repeat.items() if word == "FAIL"]
        base.update(_near_base(repo, base_sha, group, twice, kind, there) if twice else {})
        if stopped():
            return NearResult(complete=False, stopped=True)
        lists = {
            "need a server that is not here": alone,
            f"red at base {base_sha[:9]} too, so they do not block": [t for t in twice if base.get(t) in ("FAIL", "NO SERVICE")],
            "red one time without a proof, so they do not block": [t for t, (word, _b) in repeat.items() if word == "PASS"],
            "red suites with no repeat answer": [t for t in red if t not in alone and t not in repeat],
            "red suites with no base answer": [t for t in twice if t not in base],
        }
        notes = []
        for what, names in lists.items():
            if names:
                silent = what.endswith("answer")
                notes.append(f"{len(names)} {what}" if silent else f"{what}: {_few(names)}")
                for n in range(0, len(names), 5) if silent or len(names) > NEAR_NAMES else ():     # a log line is short
                    log(f"near tests: {what}: {', '.join(names[n:n + 5])}")
        new = [t for t in twice if base.get(t) in ("PASS", "NEW")]
        if not new:
            return result("; ".join(notes))
        blocks = _near_blocks(new, "\n".join(text)).replace(f"{root}/{entry.cwd}/", "").replace(f"{root}/", "")
        blocks = _redacted(blocks, [root / entry.cwd, root / entry.cwd / entry.src, root])
        code = next((c for c in codes if c), 1)
        return result("; ".join([f"red: {_few(new)}", *notes]), red=True, names=tuple(new),
                      detail=f"{NEAR_FAILED} (exit {code}): {_few(new)}\n{blocks}")
