"""Run a host tool that loads a config or code of an agent: prettier, eslint, tsc and the scripts of the repository.

It is the fence of the acceptance command. The tool writes only in the worktree, and it sees no HOME and no network.
There is no run without the fence: a fence that does not start raises `FenceError`."""
from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Mapping

from claude_mux_lite import sandbox
from . import open_files


class FenceError(sandbox.SandboxError):
    """The fence did not start, so the tool did not run."""


def dependency_folders(source_root: Path | str | None, places: Iterable[str]) -> list[str]:
    """The `node_modules` folders of the dependency source at `places` that a fence may show read-only."""
    source = sandbox.safe_source_root(source_root) if source_root is not None else None
    if source is None:
        return []
    found = [os.path.realpath(Path(source) / place / "node_modules") for place in places]
    return [p for p in dict.fromkeys(found) if sandbox.bind_target_allowed(p, source)]


def _parents(worktree: Path, cwd: Path) -> list[str]:
    rel = cwd.relative_to(worktree)
    return [str(p) for p in (rel, *rel.parents)]


def _program(name: str, worktree: Path) -> list[str]:
    """The program that the host chose, when it is one file outside the worktree. Only this file is visible."""
    real = os.path.realpath(name) if os.path.isabs(name) else ""
    return [real] if os.path.isfile(real) and not Path(real).is_relative_to(worktree) else []


# The first line of a guarded fence. The write fails when there is no pipe and when JBI is gone: then nothing starts.
_GUARD = '{ printf s >&"$JBI_LIFE_FD"; } 2>/dev/null || exit 143; exec {JBI_LIFE_FD}>&-; unset JBI_LIFE_FD\n'


def guarded(argv: list[str]) -> list[str]:
    """The argv of `sandbox.acceptance_argv` for `run_command(life=True)`: it gives the start mark for `require_start`.

    bwrap needs about 50 ms for its mounts. When JBI ended in that time, the inner bwrap lived on and started the
    command (2026-12-31). Now the mark comes first, and it needs a live JBI."""
    return [*argv[:-1], _GUARD + argv[-1]]


def shell(command: str, tree: Path, home_allow: Iterable[str] | None = None) -> list[str]:
    """The guarded argv that runs one shell line of a repository in the fence. The line cannot change the Git folder:
    the host runs git there later, and a filter in its config is a command."""
    return guarded(sandbox.acceptance_argv(command, Path(tree), home_allow=home_allow, lock_git_file=True))


def require_start(result, probe=None) -> None:
    """Raise `FenceError` when the fence did not start. The start mark decides, never the output of the command.

    A result of a run without `life` has no mark. Then `probe` runs an empty command in the same fence, and it decides."""
    if result.started is None and probe and result.returncode and result.output.startswith("bwrap: "):
        result = probe()
        if not result.returncode:
            return
    elif result.started is not False:
        return
    raise FenceError(f"the fence did not start: {result.output.strip()[:300] or f'exit {result.returncode}'}")


def run(argv: list[str], worktree: Path, *, cwd: Path, env: Mapping[str, str], timeout: float,
        source_root: Path | str | None = None, places: Iterable[str] = (), text: bool = True,
        stdin: str | None = None, new_objects: bool = False) -> subprocess.CompletedProcess:
    """Run `argv` in the fence, with the result that `subprocess.run` gives for the same call on the host.

    `source_root` holds the installed packages: the folders for `cwd` and for `places` are visible, read-only.
    `new_objects` lets git write objects into a scratch folder, which goes away after the call."""
    root = Path(worktree).resolve()
    folder = Path(cwd).resolve()
    if not folder.is_relative_to(root):
        raise FenceError(f"the fence did not start: {cwd} is outside the worktree")
    program = _program(argv[0], root)
    packages = dependency_folders(source_root, [*_parents(root, folder), *places])
    home = next((str(p) for p in Path(program[0]).parents if p.name == "node_modules"), None) if program else None
    if home and not any(Path(home).is_relative_to(p) for p in packages):
        # Without its packages, eslint ends with exit 1, and that is also its exit for a usual finding.
        raise FenceError(f"the fence did not start: it may not show the packages of {Path(argv[0]).name} in {home}")
    try:
        folder_of_objects = tempfile.TemporaryDirectory(prefix="jbi-objects-", ignore_cleanup_errors=True)
    except OSError as error:
        raise FenceError(f"the fence did not start: {error}") from error
    with folder_of_objects as scratch:
        try:
            mark, done = open_files.pipe()
        except OSError as error:
            raise FenceError(f"the fence did not start: {error}") from error
        try:
            # The mark tells a fence that did not start from a tool that failed: bwrap uses exit 1 for its own faults.
            # A tool can end with 127 and print the words of bash, so a second mark says that `exec` failed. The tool
            # cannot write it: the group closes the pipe for the tool, and bash opens it again only after a failure.
            command = (f"shopt -s execfail; printf s >&{done}; {{ exec {shlex.join(argv)}; }} {done}>&-; "
                       f"printf n >&{done}; exit 127")
            try:
                fenced = sandbox.acceptance_argv(command, root, cwd=folder, git_objects=Path(scratch) if new_objects else None,
                                                 read_only=[*program, *packages],
                                                 lock_git_file=(root / ".git").is_file())
                given = {"stdin": subprocess.DEVNULL} if stdin is None else {"input": stdin}
                result = subprocess.run(fenced, env=dict(env), capture_output=True, text=text, timeout=timeout,
                                        pass_fds=(done,), check=False, **given)
            except (sandbox.SandboxError, OSError) as error:
                raise FenceError(f"the fence did not start: {error}") from error
            os.close(done)
            done = -1
            said = os.read(mark, 16)
        finally:
            os.close(mark)
            if done >= 0:
                os.close(done)
    note = result.stderr if text else result.stderr.decode("utf-8", "replace")
    if not said:
        raise FenceError(f"the fence did not start: {note.strip()[:300] or f'exit {result.returncode}'}")
    if said == b"sn":
        raise FileNotFoundError(argv[0])
    if result.returncode > 128 and result.returncode - 128 < 65:      # bwrap reports a signal as 128 + its number
        result.returncode = 128 - result.returncode
    return result
