"""A finding that names a file of another task does not stop the other work (2027-01-01: C01-B4 waited 73 minutes)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from jbi import peer_coordination as pc, services as services_mod, worktrees as wt
from tests.test_autonomous_recovery import _git, _make_repo_with_origin, _make_supervisor

PKG = "tangram-backend/nest-backend/src/modules/tp-agent"
OWN, FREE, HELD = f"{PKG}/runner.ts", f"{PKG}/outbox.service.ts", f"{PKG}/researcher.service.ts"
REAL = f"- 1. HIGH, a continuation can be stranded for good: the runner takes one fixed slot ID (`{OWN}:84`)."
GAP = f"- OUT_OF_SCOPE [{HELD}]: it has to pass the tokens to `markVendorBilled`."
FREE_GAP = f"- OUT_OF_SCOPE [{FREE}]: `markVendorBilled` has to store the tokens."


@pytest.fixture
def world(tmp_path: Path):
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    for rel in (OWN, FREE, HELD):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("export const x = 1;\n")
    assert wt.commit_all(repo, "seed")
    _git(repo, "push", "-q", "origin", "develop:develop")
    sup, store = _make_supervisor(
        tmp_path, repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": [OWN], "acceptance": "true",
          "services": ["backend"]}], rigor_level="fast", name="invented-gaps")
    spec = services_mod.ServiceSpec("backend", "process", 4517, start="true")
    sup.services_config = services_mod.ServicesConfig({"backend": spec})
    sup._start_task_services = MagicMock(return_value=None)
    sup._open_service_channel = MagicMock(return_value=None)
    sup._sync_with_origin_base = MagicMock(return_value=(True, []))
    sup._review_blocked = MagicMock(return_value=None)
    sup._frontier_resolver_available = MagicMock(return_value=False)
    sup._task_update("T1", diagnosis={"count": 99})              # the diagnoses are used up
    sup.waits = []

    def wait(_tid, conflicts):
        sup.waits.append(conflicts)
        sup._stopping = "quit"
        return False

    sup._wait_for_sibling_leases = wait
    yield sup, store
    store.close()
    sup.tracking.close()


def hold(sup) -> None:
    peer = pc.PeerLease(run_name="r-peer", task_id="P1", owns=(HELD,))
    sup._peer_monitor.snapshot = lambda force=False: pc.PeerSnapshot(active_leases=(peer,))


def run(sup, *, implement=None, review=None) -> list[list[str]]:
    """Run T1. Return the findings that each implement attempt got. The second attempt ends the run."""
    got: list[list[str]] = []

    def stage(_task, stage, _level, _worktree, findings):
        if stage.role == "implement":
            got.append(list(findings))
            if len(got) == 2:
                sup._stopping = "quit"
                return False, "stop", "sim"
            return (False, implement, "sim") if implement else (True, "ok", "sim")
        return (False, review, "sim") if review and stage.role == "review" else (True, "ok", "sim")

    sup._run_stage = stage
    sup._run_task_body("T1")
    return got


def test_work_in_an_owned_file_does_not_wait_for_a_held_file(world) -> None:
    sup, store = world
    hold(sup)
    got = run(sup, review=f"{REAL}\n{GAP}")
    assert sup.waits == [] and len(got) == 2
    assert any(HELD in line and "r-peer:P1" in line for line in got[1])
    assert REAL in got[1]
    assert HELD not in store.read("/plan/tasks/T1/owns")
    assert not store.read("/requests")


def test_a_free_file_does_not_wait_for_a_held_file(world) -> None:
    sup, store = world
    hold(sup)
    got = run(sup, implement=f"{FREE_GAP}\n{GAP}")
    assert sup.waits == [] and len(got) == 2
    assert FREE in store.read("/plan/tasks/T1/owns") and HELD not in store.read("/plan/tasks/T1/owns")


@pytest.mark.parametrize("text", [
    GAP, f"{GAP}\n- RESOLVED (HIGH, the earlier finding about the slot): the runner uses a new ID now.",
    f"{GAP}\n- HIGH, the call in `researcher.service.ts:1113` drops the token count of a replayed row."])
def test_the_task_waits_when_only_the_held_file_remains(world, text: str) -> None:
    sup, _store = world
    hold(sup)
    assert len(run(sup, review=text)) == 1
    assert sup.waits == [[(HELD, "r-peer:P1")]]


def test_an_implementer_that_names_only_the_held_file_waits(world) -> None:
    sup, _store = world
    hold(sup)
    assert len(run(sup, implement=GAP)) == 1 and sup.waits
