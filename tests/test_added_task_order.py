"""A task that is added to a live plan must not stop the scheduler."""

from __future__ import annotations

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import waves


def _task(tid: str, deps: list[str], status: str) -> dict:
    return {"id": tid, "title": tid, "deps": deps, "owns": [f"src/{tid}.ts"], "status": status, "effort": "M"}


def test_an_old_task_that_waits_for_a_new_task_of_a_later_wave():
    # task.add: `late` depends on `mid` and lands in wave 3; `old`, of wave 2, now waits for `late`.
    tasks = {t["id"]: t for t in (_task("a", [], "ready"), _task("b", [], "ready"), _task("mid", ["a"], "blocked"),
                                  _task("old", ["a", "late"], "blocked"), _task("late", ["mid"], "blocked"))}
    plan = {"tasks": tasks, "order": list(tasks), "waves": [["a", "b"], ["mid", "old"], ["late"]]}
    assert waves.critical_path(plan)["path"] == ["a", "mid", "late", "old"]
    assert waves.prioritize_ready(plan)[0] == "a"
