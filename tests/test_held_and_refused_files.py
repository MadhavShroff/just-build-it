"""A finding that names a file of another task, or a file that the cap refuses, does not stop the other work.

2027-01-01: C01-B4 waited 73 minutes, W05-B7c lost two attempts, and D06-B5 stopped with repairs left to do."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import peer_coordination as pc, services as services_mod, worktrees as wt
from jbi.supervisor import AUTO_WIDEN_MAX_PATHS, _gap_names_held_service, _owned_repairs_remain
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


def spend_cap(sup) -> None:
    sup._task_update("T1", auto_widened_owns=[f"{PKG}/old{i}.ts" for i in range(AUTO_WIDEN_MAX_PATHS)])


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
    f"{GAP}\n- HIGH, the call in `researcher.service.ts:1113` drops the token count of a replayed row.",
    f"{GAP}\n- HIGH [{OWN}, {HELD}]: both files have to change together.",
    f"{GAP}\n- RESOLVED, HIGH [{OWN}:84]: the runner uses a new ID now.",
    f"{GAP}\n- OK, prior HIGH [{OWN}:84]: the slot no longer leaks.",
    f"{GAP}\n- NOTE (LOW) [{OWN}:84]: the name is long."])
def test_the_task_waits_when_only_the_held_file_remains(world, text: str) -> None:
    sup, _store = world
    hold(sup)
    assert len(run(sup, review=text)) == 1
    assert sup.waits == [[(HELD, "r-peer:P1")]]


def test_a_gap_line_with_a_severity_is_no_open_repair(world) -> None:
    """The gap names a file that does not exist, so only its OUT_OF_SCOPE word tells it from a repair."""
    sup, store = world
    assert len(run(sup, review=f"- OUT_OF_SCOPE [notes/c01.md]: HIGH, `{OWN}` needs it.")) == 1
    assert [r["kind"] for r in store.read("/requests").values()] == ["ownership_gap"]


@pytest.mark.parametrize("line,work", [
    ("- OK, prior HIGH [{}]: closed.", False), ("review: - **OK** (HIGH) [{}]: it holds.", False),
    ("1. NOTE (LOW) [{}]: a long name.", False), ("- LOW [{}]: no change needed.", False),
    ("- HIGH (prior) [{}]: no code change is needed.", False), ("- HIGH [{}]: fixed, no further action is required.", False),
    ("- HIGH [{}]: no change is needed if the full run passes.", True), ("- HIGH [{}]: is not fixed.", True),
    ("- HIGH [{}]: the note is lost.", True), ("- note.ts:3, HIGH: `{}` leaks a slot.", True)])
def test_a_line_that_asks_for_no_change_is_no_open_work(world, line: str, work: bool) -> None:
    assert _owned_repairs_remain(line.format(OWN), [HELD], [OWN], world[0].repo) is work


def test_an_implementer_that_names_only_the_held_file_waits(world) -> None:
    sup, _store = world
    hold(sup)
    assert len(run(sup, implement=GAP)) == 1 and sup.waits


def test_a_file_name_is_no_running_service() -> None:
    spec = {"backend": type("S", (), {"image": "", "build_context": ""})()}
    assert not _gap_names_held_service(GAP.lstrip("- "), ["backend"], spec)
    assert not _gap_names_held_service(f"OUT_OF_SCOPE [{OWN}]: the backend service must call it", ["backend"], spec)
    assert _gap_names_held_service("OUT_OF_SCOPE [.jbi/services.json]: no backend service is granted", ["backend"], spec)
    assert _gap_names_held_service("OUT_OF_SCOPE [backend worker `src/a.rs`]: it stops", ["backend"], spec)


def test_a_refused_file_alone_opens_one_request_with_its_holder(world) -> None:
    sup, store = world
    hold(sup)
    spend_cap(sup)
    assert len(run(sup, implement=f"The acceptance exits 0. Only this gap remains.\n{GAP}")) == 1
    (request,) = (store.read("/requests") or {}).values()
    assert request["kind"] == "ownership_gap" and store.read("/plan/tasks/T1/status") == "request"
    assert HELD in request["body"] and "r-peer:P1" in request["body"] and "widening cap" in request["body"]


def test_the_request_says_when_no_task_holds_the_file(world) -> None:
    sup, store = world
    spend_cap(sup)
    assert len(run(sup, implement=GAP)) == 1
    (request,) = (store.read("/requests") or {}).values()
    assert "no task holds it" in request["body"]


def test_work_in_an_owned_file_goes_on_when_the_cap_refuses_another(world) -> None:
    sup, store = world
    spend_cap(sup)
    got = run(sup, review=f"{REAL}\n{GAP}")
    assert len(got) == 2 and not store.read("/requests")
    assert any(HELD in line and "widening cap" in line for line in got[1]) and REAL in got[1]
    assert HELD not in store.read("/plan/tasks/T1/owns")
    assert store.read("/plan/tasks/T1/attempts") == 1            # the attempt limit still sees each round


def test_a_file_that_jbi_cannot_create_does_not_stop_the_other_work(world) -> None:
    """The review of C01-B4 also named a new file in a folder that does not exist."""
    sup, store = world
    hold(sup)
    absent = "tangram-backend/nest-backend/test/c01/continuation.e2e-spec.ts"
    got = run(sup, review=f"{REAL}\n{GAP}\n- OUT_OF_SCOPE [{absent}]: this file still does not exist.")
    assert sup.waits == [] and len(got) == 2 and not store.read("/requests")
    assert any(absent in line and line.startswith("NOT IN THIS ATTEMPT") for line in got[1])
