"""An operator may give a task a path on the shared list while another task holds it (2026-12-24)."""
from __future__ import annotations

from pathlib import Path

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import tracking

SHA = "a" * 40
SHARED = "src/registry.ts"


def _two_tasks(tmp: Path) -> tracking.Tracking:
    fleet = tracking.Tracking(tmp / "fleet.db")
    for tid, owns in (("HOLDER", [SHARED, "src/own.ts"]), ("ASKER", ["src/b.ts"])):
        fleet.create_task(task_id=tid, title=tid, owns=owns, branch=f"jbi/{tid}", worktree=tmp / tid, base_commit=SHA)
        fleet.dispatch(tid, session_id=f"s-{tid}", owns=owns, branch=f"jbi/{tid}", worktree=tmp / tid)
    return fleet


def test_a_shared_path_goes_to_two_tasks(tmp_path: Path) -> None:
    fleet = _two_tasks(tmp_path)
    task = fleet.update_task_owns("ASKER", ["src/b.ts", SHARED], additive=(SHARED,))
    assert SHARED in task["owns"]


def test_an_exclusive_path_is_still_refused(tmp_path: Path) -> None:
    fleet = _two_tasks(tmp_path)
    with pytest.raises(tracking.LeaseError, match="held by task HOLDER"):
        fleet.update_task_owns("ASKER", ["src/b.ts", "src/own.ts"], additive=(SHARED,))
    assert fleet.get_task("ASKER")["owns"] == ["src/b.ts"]


def test_a_task_that_does_not_run_may_change_its_files(tmp_path: Path) -> None:
    # 2026-12-27: S04-B3c waited for a person and held no lease. A sibling held one of its old files, so JBI
    # refused every change of its file list. The start of the next session still checks each path.
    fleet = tracking.Tracking(tmp_path / "fleet.db")
    for tid, owns in (("HOLDER", ["src/own.ts"]), ("ASKER", ["src/own.ts", "src/b.ts"])):
        fleet.create_task(task_id=tid, title=tid, owns=owns, branch=f"jbi/{tid}", worktree=tmp_path / tid, base_commit=SHA)
    fleet.dispatch("HOLDER", session_id="s-1", owns=["src/own.ts"], branch="jbi/HOLDER", worktree=tmp_path / "HOLDER")
    wanted = ["src/b.ts", "src/c.ts", "src/own.ts"]
    assert fleet.update_task_owns("ASKER", wanted)["owns"] == wanted
    with pytest.raises(tracking.LeaseError, match="held by task HOLDER"):
        fleet.dispatch("ASKER", session_id="s-2", owns=wanted, branch="jbi/ASKER", worktree=tmp_path / "ASKER")
