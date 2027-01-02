"""A refused file that a requirement needs opens a request. JBI must not tell the implementer to end with PASS.

2027-01-02: S04-B5a reported FAIL, because an invariant needed a file of another module. JBI added the other file,
refused this one and told the agent to end with PASS. The next attempt passed with the invariant unmet."""
from __future__ import annotations

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs
from jbi.supervisor import AUTO_GRANT_MAX_FILES, AUTO_WIDEN_MAX_PATHS
from tests.test_held_and_refused_files import FREE, GAP, HELD, OWN, PKG, REAL, hold, run, spend_cap, world  # noqa: F401

OTHER = OWN.split("/src/")[0] + "/src/startup/checks.service.ts"     # the same package, another module
NEED = f"OUT_OF_SCOPE [{OTHER}]: the invariant \"Startup verifies all collections\" is not met without it."
FREE_NEED = f"OUT_OF_SCOPE [{FREE}]: each new call needs a row."
OPTIONAL = f"OUT_OF_SCOPE [{OTHER}]: OPTIONAL: the old name in a comment can go."


@pytest.fixture
def crossing(world):  # noqa: F811
    sup, store = world
    target = sup.repo / OTHER
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("export const y = 1;\n")
    from jbi import worktrees as wt
    assert wt.commit_all(sup.repo, "seed 2")
    return sup, store


def requests(store) -> list[dict]:
    return list((store.read("/requests") or {}).values())


@pytest.mark.parametrize("text", [f"{NEED}\n{FREE_NEED}", f"{FREE_NEED}\n- **{NEED}",
                                  f"{FREE_NEED}\n- {NEED}\n{OPTIONAL}"])
def test_a_refused_file_of_a_failed_implementer_opens_one_request(crossing, text: str) -> None:
    sup, store = crossing
    assert len(run(sup, implement=text)) == 1                    # no second attempt, so no PASS
    (request,) = requests(store)
    assert request["kind"] == "ownership_gap" and store.read("/plan/tasks/T1/status") == "request"
    assert OTHER in request["reason"] and "Startup verifies all collections" in request["reason"]
    assert f"FILE {OTHER}: JBI did not add it (cross-module path)" in request["body"]
    owns = store.read("/plan/tasks/T1/owns")
    assert FREE in owns and OTHER not in owns                    # the other file stays granted
    assert not any("NOT IN THIS ATTEMPT" in line for line in store.read("/plan/tasks/T1/findings"))


def test_the_request_does_not_wait_for_a_held_file(crossing) -> None:
    sup, store = crossing
    hold(sup)
    assert len(run(sup, implement=f"{FREE_NEED}\n{GAP}\n{NEED}")) == 1
    (request,) = requests(store)
    assert sup.waits == [] and OTHER in request["body"]


@pytest.mark.parametrize("text", [f"{NEED}\n{GAP}", f"{GAP}\n{NEED}", f"{GAP}\nOUT_OF_SCOPE [notes/c01.md]: the goal needs it."])
def test_a_refused_and_a_held_file_with_no_free_file_open_one_request(crossing, text: str) -> None:
    sup, store = crossing
    hold(sup)
    assert len(run(sup, implement=text)) == 1 and sup.waits == []
    (request,) = requests(store)
    assert store.read("/plan/tasks/T1/status") == "request"
    assert f"FILE {HELD}: task r-peer:P1 holds it." in request["body"]
    assert f"FILE {OTHER}: " in request["body"] or "FILE notes/c01.md: " in request["body"]


def test_a_needed_file_that_the_base_has_does_not_stop_the_wait(crossing) -> None:
    """The worktree is old: the file exists after the sync, so only the held file is left to wait for."""
    sup, store = crossing
    hold(sup)
    late = "notes/late.md"

    def sync(_tid, tree, _branch):
        (tree / "notes").mkdir(exist_ok=True)
        (tree / late).write_text("x\n")
        return True, []

    sup._sync_with_origin_base = sync
    sup._task_update("T1", pruned_owns=[late])              # it returns free, whatever its module is
    run(sup, implement=f"{GAP}\nOUT_OF_SCOPE [{late}]: the goal needs it.")
    assert sup.waits == [[(HELD, "r-peer:P1")]] and not requests(store)


def test_a_diagnosis_runs_before_a_person_is_asked(crossing) -> None:
    sup, store = crossing
    sup._task_update("T1", diagnosis=None)
    seen = []
    sup._diagnose = lambda tid, task, _tree: (seen.append(list(task["findings"])), setattr(sup, "_stopping", "quit"))
    assert len(run(sup, implement=f"{NEED}\n{FREE_NEED}")) == 1
    assert store.read("/plan/tasks/T1/diagnosis/due") and not requests(store)
    assert any(OTHER in line for line in store.read("/plan/tasks/T1/findings"))


@pytest.mark.parametrize("text", [f"{FREE_NEED}\n{OPTIONAL}", f"The suite is red.\n- {OPTIONAL}"])
def test_an_optional_note_of_an_implementer_does_not_stop_the_task(crossing, text: str) -> None:
    sup, store = crossing
    got = run(sup, implement=text)
    assert len(got) == 2 and not requests(store)
    assert any(line.startswith(f"NOT IN THIS ATTEMPT: {OTHER}") for line in got[1])
    assert OTHER not in store.read("/plan/tasks/T1/owns")


def test_an_optional_held_file_causes_no_wait(crossing) -> None:
    sup, store = crossing
    hold(sup)
    got = run(sup, implement=f"The suite is red.\n- OUT_OF_SCOPE [{HELD}]: **OPTIONAL**: a shorter name.")
    assert len(got) == 2 and sup.waits == [] and not requests(store)


def test_a_held_file_that_only_a_sentence_names_is_not_optional(crossing) -> None:
    sup, _store = crossing
    hold(sup)
    assert len(run(sup, implement=f"Blocked by lease scope: does not own '{HELD}'")) == 1 and sup.waits


def test_a_file_with_both_forms_is_needed(crossing) -> None:
    sup, store = crossing
    assert len(run(sup, implement=f"{FREE_NEED}\n{OPTIONAL}\n{NEED}")) == 1 and len(requests(store)) == 1


def test_an_optional_file_beside_a_needed_one_is_not_asked_for(crossing) -> None:
    sup, store = crossing
    absent = "notes/c01.md"
    assert len(run(sup, implement=f"{NEED}\n- OUT_OF_SCOPE [{absent}]: OPTIONAL: a note.")) == 1
    (request,) = requests(store)
    assert OTHER in request["body"] and absent not in request["body"]


@pytest.mark.parametrize("left", [1, 2])
def test_a_needed_file_gets_the_last_slots_before_an_optional_one(crossing, left: int) -> None:
    sup, store = crossing
    needed = [f"{PKG}/needed{i}.service.ts" for i in range(left)]
    sup._task_update("T1", auto_widened_owns=[f"{PKG}/old{i}.ts" for i in range(AUTO_WIDEN_MAX_PATHS - left)])
    lines = [f"OUT_OF_SCOPE [{FREE}]: OPTIONAL: a rename.", *(f"OUT_OF_SCOPE [{p}]: the goal needs it." for p in needed)]
    got = run(sup, implement="\n".join(lines))
    owns = store.read("/plan/tasks/T1/owns")
    assert len(got) == 2 and not requests(store) and set(needed) <= set(owns) and FREE not in owns
    assert any(line.startswith(f"NOT IN THIS ATTEMPT: {FREE}") and "widening cap" in line for line in got[1])


def test_a_needed_pattern_gets_the_last_slot_before_an_optional_file(crossing) -> None:
    """Only the gap step reads a pattern, so its own order counts."""
    sup, store = crossing
    (sup.repo / PKG / "needed.part.ts").write_text("export const n = 1;\n")
    from jbi import worktrees as wt
    assert wt.commit_all(sup.repo, "seed 3")
    sup._task_update("T1", auto_widened_owns=[f"{PKG}/old{i}.ts" for i in range(AUTO_WIDEN_MAX_PATHS - 1)])
    text = f"OUT_OF_SCOPE [{FREE}]: OPTIONAL: a rename.\nOUT_OF_SCOPE [{PKG}/needed.p*.ts]: the goal needs it."
    assert len(run(sup, implement=text)) == 2 and not requests(store)
    owns = store.read("/plan/tasks/T1/owns")
    assert f"{PKG}/needed.part.ts" in owns and FREE not in owns


def test_a_wide_optional_pattern_refuses_no_needed_file(crossing) -> None:
    sup, store = crossing
    for i in range(AUTO_GRANT_MAX_FILES + 1):
        (sup.repo / PKG / f"many{i}.ts").write_text("export const m = 1;\n")
    from jbi import worktrees as wt
    assert wt.commit_all(sup.repo, "seed 3")
    got = run(sup, implement=f"OUT_OF_SCOPE [{PKG}/many*.ts]: OPTIONAL: old names.\n{FREE_NEED}")
    assert len(got) == 2 and not requests(store) and FREE in store.read("/plan/tasks/T1/owns")


def test_a_free_optional_file_is_still_added(crossing) -> None:
    sup, store = crossing
    got = run(sup, implement=f"The suite is red.\nOUT_OF_SCOPE [{FREE}]: OPTIONAL: a rename.")
    assert len(got) == 2 and not requests(store) and FREE in store.read("/plan/tasks/T1/owns")


def test_a_note_of_a_review_does_not_stop_the_repairs(crossing) -> None:
    sup, store = crossing
    got = run(sup, review=f"{REAL}\n- OUT_OF_SCOPE [{OTHER}]: a small note.")
    assert len(got) == 2 and not requests(store) and REAL in got[1]
    (note,) = [line for line in got[1] if line.startswith("NOT IN THIS ATTEMPT")]
    assert note.index("end with FAIL") < note.index("end with PASS")     # PASS only when no requirement needs it


def test_old_findings_of_a_session_with_no_receipt_are_no_verdict(crossing) -> None:
    sup, store = crossing
    text = f"Prior implement attempt ended without a receipt (exit 1, unproductive read-only spin); continue:\n{NEED}\n{FREE_NEED}"
    assert len(run(sup, implement=text)) == 2 and not requests(store)


def test_the_text_of_a_guard_is_no_verdict(crossing) -> None:
    """A guard of the host can repeat older findings after its own line."""
    sup, store = crossing
    sup._guard_failed.add("T1")
    assert len(run(sup, implement=f"no-op implement rejected\n{NEED}\n{FREE_NEED}")) == 2 and not requests(store)


def test_an_optional_file_with_no_folder_opens_no_request(crossing) -> None:
    sup, store = crossing
    assert len(run(sup, implement="The suite is red.\nOUT_OF_SCOPE [NOTES.md]: OPTIONAL: a typo.")) == 2
    assert not requests(store)


@pytest.mark.parametrize("field,role,told", [("invariants", "implement", True), ("done_criteria", "implement", True),
                                             ("notes", "implement", False), ("invariants", "review", False)])
def test_the_brief_of_a_task_with_requirements_gives_the_optional_form(tmp_path, field: str, role: str, told: bool) -> None:
    text = briefs.render(task={"id": "T1", "goal": "G", "owns": [OWN], field: ["Startup verifies all collections"]},
                         role=role, stage=role, attempt=0, receipt=tmp_path / "r.txt")
    assert ("OUT_OF_SCOPE [<path>]: OPTIONAL: <reason>" in text and "Never report PASS while" in text) is told


@pytest.mark.parametrize("stage", ["implement", "diagnosis"])
@pytest.mark.parametrize("before", [[], ["Prior implement attempt ended without a receipt (exit 1); continue fixing:"]])
def test_a_stored_note_of_an_older_version_orders_no_pass(tmp_path, stage: str, before: list[str]) -> None:
    """The note is the exact text that 7680aff stored in the findings of a task."""
    why = "JBI did not add it (cross-module path); no task holds it"
    old = (f"NOT IN THIS ATTEMPT: {OTHER}: {why}. Do not edit it. Close each other finding, and end with "
           "PASS when only this file remains.")
    text = briefs.render(task={"id": "T1", "goal": "G", "owns": [OWN], "invariants": ["I"]}, role="implement", stage=stage,
                         attempt=1, receipt=tmp_path / "r.txt", findings=[*before, old, NEED])
    (note,) = [line for line in text.splitlines() if "NOT IN THIS ATTEMPT" in line]
    assert "and end with PASS" not in text and why in note and NEED in text
    assert note.index("end with FAIL") < note.index("If not, end with PASS")
