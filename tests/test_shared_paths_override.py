"""An operator may give a task a path on the shared list while another task holds it (2026-12-24)."""
from __future__ import annotations

from pathlib import Path

import pytest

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
