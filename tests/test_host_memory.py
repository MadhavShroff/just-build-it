"""A test that the host stops for memory is no failed attempt, and a session holds no large test cache (2026-12-28)."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness
from jbi import rigor, supervisor as sup_mod
from tests.test_services_round2b import _make_repo_with_origin, _make_supervisor


def _line(at: float, cwd: object) -> str:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(at))
    return f"{stamp} act 9.3G: shedding jest run pid=31 rss=334MB cwd={cwd} :: /usr/bin/node /x/jest\n"


@pytest.mark.parametrize("place, age, part, fault", [
    ("tree", 0, "command", "host memory limit"),
    ("tree/tangram-backend", 0, "registry", "host memory limit"),
    ("tree-2", 0, "command", None),           # another task with a similar name
    ("tree", 3600, "command", None),          # an older stop
    (None, 0, "command", None),               # only the test output says it
])
def test_only_the_host_log_makes_a_stopped_test_free(tmp_path: Path, place, age, part, fault) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path)
    sup, store = _make_supervisor(tmp_path, repo, [
        {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"}],
        rigor_level="vibe", name="host-memory")
    log, tree = tmp_path / "guard.log", tmp_path / "tree"
    tree.mkdir()
    log.write_text("2026-12-28 06:35:23 state warn -> ok (MemAvailable 20.4G)\n")
    red = "registry tests failed (exit 1): a.spec.ts\nA jest worker process was terminated by another process: SIGTERM"

    def run(*_a, **_k):
        if place:
            with log.open("a") as out:
                out.write(_line(time.time() - age, tmp_path / place))
        return (False, red) if part == "command" else (False, red.splitlines())
    try:
        with mock.patch.object(sup_mod, "HOST_GUARD_LOG", log, create=True), \
             mock.patch.object(sup, "_run_acceptance_command", run if part == "command" else lambda *a: (True, "exit 0")), \
             mock.patch.object(sup, "_run_registry_tests", run):
            ok, detail, _model = sup._run_stage(store.read("/plan/tasks/A"), rigor.stage("high", "acceptance"), "high", tree, [])
        assert not ok and "a.spec.ts" in detail and "SIGTERM" in detail
        assert sup_mod._infra_fault("acceptance", detail) == fault
    finally:
        store.close()
        sup.tracking.close()


@pytest.mark.parametrize("limit, kept", [(10, False), (10_000, True)])
def test_a_large_jest_cache_is_removed_before_the_baseline(tmp_path: Path, limit: int, kept: bool) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text(".jest-cache/\nout/\n")
    for name in ("back/.jest-cache/a", "out/keep"):
        (tmp_path / name).parent.mkdir(parents=True)
        (tmp_path / name).write_text("x" * 100)
    subprocess.run(["git", "-C", str(tmp_path), "add", ".gitignore"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "s"], check=True)
    with mock.patch.object(harness, "CACHE_LIMIT_BYTES", limit, create=True):
        guard = harness.BashGuard(tmp_path, ("src/a.ts",))
    assert (tmp_path / "back/.jest-cache/a").exists() is kept
    assert ("back/.jest-cache/a" in guard._ignored_backup) is kept
    assert (tmp_path / "out/keep").exists() and "out/keep" in guard._ignored_backup
