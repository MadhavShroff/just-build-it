"""A task gets an ignored `<folder>/.out/**` by itself, also when its cap of 6 paths is spent.

2027-01-01: W03-B8b (6 of 6 paths spent) asked for one record, and the cap refused it."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness as H
from jbi import peer_coordination as pc, worktrees as wt
from jbi.supervisor import AUTO_WIDEN_MAX_PATHS, _is_ignored_out_glob, _widen_slots_left
from tests.test_autonomous_recovery import _git, _make_repo_with_origin, _make_supervisor

N = "tangram-backend/nest-backend"
OWN = f"{N}/src/modules/tp-agent/pipeline-executor.controller.ts"
OUT, TRACKED_OUT = f"{N}/test/w05/.out/**", f"{N}/test/l01/.out/**"
RECORD, TRACKED = f"{N}/test/w05/.out/required-cases.json", f"{N}/test/l01/.out/required-cases.json"
# The words of the real finding of W03-B8b (event 197074).
FINDING = ("test-audit: - OUT_OF_SCOPE [{}]: this path is not owned, so the task may be unable to keep a passing record. "
           "The conductor should lease it or add the W05 config to acceptance; otherwise this finding can repeat.")
SPENT = [f"{N}/src/modules/tp-agent/old{i}.ts" for i in range(AUTO_WIDEN_MAX_PATHS)]


def write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


@pytest.fixture
def world(tmp_path: Path):
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    write(repo, {".gitignore": "**/.out/\n", OWN: "x\n", f"{N}/test/w05/a.e2e-spec.ts": "x\n", TRACKED: "old\n"})
    wt.git(repo, "add", "-f", TRACKED)
    assert wt.commit_all(repo, "seed")
    _git(repo, "push", "-q", "origin", "develop:develop")
    sup, store = _make_supervisor(
        tmp_path, repo, [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": [OWN], "acceptance": "true"}],
        rigor_level="fast", name="invented-records")
    sup._sync_with_origin_base = MagicMock(return_value=(True, []))
    sup._review_blocked = MagicMock(return_value=None)
    sup._frontier_resolver_available = MagicMock(return_value=False)
    sup._task_update("T1", diagnosis={"count": 99}, auto_widened_owns=SPENT)
    sup.waits = []

    def wait(_tid, conflicts):
        sup.waits.append(conflicts)
        sup._stopping = "quit"
        return False

    sup._wait_for_sibling_leases = wait
    yield sup, store
    store.close()
    sup.tracking.close()


def run(sup, finding: str) -> int:
    """Run T1 with a failed review. Return the number of implement attempts. The second ends the run."""
    count = []

    def stage(_task, stage, _level, _worktree, _findings):
        if stage.role == "implement":
            count.append(1)
            if len(count) == 2:
                sup._stopping = "quit"
                return False, "stop", "sim"
        return (False, finding, "sim") if stage.role == "review" else (True, "ok", "sim")

    sup._run_stage = stage
    sup._run_task_body("T1")
    return len(count)


def test_a_task_with_a_spent_cap_gets_the_folder_of_its_record(world) -> None:
    sup, store = world
    assert run(sup, FINDING.format(RECORD)) == 2
    task = store.read("/plan/tasks/T1")
    assert OUT in task["owns"] and not store.read("/requests") and not sup.waits
    assert task.get("attempts", 0) == 0                          # the grant costs no attempt
    (lease,) = [r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "T1" and r.get("released_at") is None]
    assert OUT in lease["owns"]


def test_the_folder_spends_no_slot(world) -> None:
    sup, store = world
    sup._task_update("T1", auto_widened_owns=SPENT[:-1])
    first = f"{N}/src/modules/tp-agent/first.ts"
    write(sup.repo, {first: "x\n", f"{N}/src/modules/tp-agent/second.ts": "x\n"})
    refused: list[str] = []
    granted, _ = sup._widen_unleased_or_collect_conflicts(
        "T1", [OUT, first, f"{N}/src/modules/tp-agent/second.ts"], enforce_agent_cap=True, worktree=sup.repo,
        out_refused=refused)
    assert granted == [OUT, first] and refused == [f"{N}/src/modules/tp-agent/second.ts"]
    # The stored list holds the folder, and the count leaves it out, also for a list from before this change.
    assert OUT in store.read("/plan/tasks/T1/auto_widened_owns")
    assert _widen_slots_left([OUT, *SPENT[:4]], sup.repo) == 2


@pytest.mark.parametrize("holder", ["peer", "sibling"])
@pytest.mark.parametrize("held", [OUT, RECORD])
def test_a_folder_that_another_live_task_holds_is_not_granted(world, holder: str, held: str) -> None:
    sup, store = world
    if holder == "peer":
        peer = pc.PeerLease(run_name="r-peer", task_id="P1", owns=(held,))
        sup._peer_monitor.snapshot = lambda force=False: pc.PeerSnapshot(active_leases=(peer,))
    else:
        real = sup.tracking.fleet
        sup.tracking.fleet = lambda *a, **k: {**(got := real(*a, **k)), "leases": [
            *got["leases"], {"task_id": "P1", "owns": [held], "released_at": None}]}
    run(sup, FINDING.format(RECORD))
    assert OUT not in store.read("/plan/tasks/T1/owns") and RECORD not in store.read("/plan/tasks/T1/owns")
    assert sup.waits == [[(OUT, "r-peer:P1" if holder == "peer" else "P1")]]


def test_a_folder_with_a_tracked_file_counts_toward_the_cap(world) -> None:
    sup, store = world
    assert run(sup, FINDING.format(TRACKED)) == 1
    assert store.read("/plan/tasks/T1/owns") == [OWN]
    (request,) = (store.read("/requests") or {}).values()
    assert TRACKED in request["body"] and "widening cap" in request["body"]
    assert _widen_slots_left([TRACKED_OUT], sup.repo) == AUTO_WIDEN_MAX_PATHS - 1


@pytest.mark.parametrize("pattern", [
    TRACKED_OUT, RECORD, f"{N}/test/w05/**", f"{N}/test/*/.out/**", "node_modules/a/test/.out/**", ".jbi/test/.out/**",
    f"{N}/test/../test/w05/.out/**", ".out/**"])
def test_each_other_path_spends_a_slot(world, pattern: str) -> None:
    assert not _is_ignored_out_glob(world[0].repo, pattern)


def test_a_folder_that_git_does_not_ignore_spends_a_slot(world) -> None:
    repo = world[0].repo
    assert _is_ignored_out_glob(repo, OUT)
    (repo / ".gitignore").write_text("")
    assert not _is_ignored_out_glob(repo, OUT) and not _is_ignored_out_glob(None, OUT)


def test_reads_and_another_package_still_refuse_the_folder(world) -> None:
    sup, _store = world
    grant = lambda path: sup._widen_unleased_or_collect_conflicts("T1", [path], enforce_agent_cap=True, worktree=sup.repo)[0]
    assert grant("tangram-ui/e2e/w05/.out/**") == []
    sup._task_update("T1", reads=[f"{N}/test/w05/**"])
    assert grant(OUT) == []


def test_the_granted_record_stays_and_enters_no_commit(world) -> None:
    repo = world[0].repo
    write(repo, {RECORD: "old\n"})
    for owns, kept in (((OWN,), "old\n"), ((OWN, OUT), "new\n")):
        fence = H.BashGuard(repo, owns, lambda p, o=owns: wt.path_owned(p, list(o)))
        write(repo, {RECORD: "new\n"})
        fence.reconcile()
        assert (repo / RECORD).read_text() == kept               # without the grant the fence takes it back
    write(repo, {OWN: "y\n"})
    assert wt.commit_all(repo, "work")
    assert wt.git(repo, "show", "--name-only", "--format=", "HEAD").split() == [OWN]
