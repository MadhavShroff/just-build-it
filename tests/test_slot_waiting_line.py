"""The task that waits longest gets the next model slot (2026-12-27: S04-B3b waited for four hours)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi.model_slots import ModelSlotPool

Q = [("glm", "qwen")]


def _pool(tmp_path: Path, cap: int = 1) -> ModelSlotPool:
    return ModelSlotPool(slots_dir=tmp_path, caps_override={"qwen": cap})


def _ask(pool: ModelSlotPool, task: str, run: str = "r", candidates=Q):
    got = pool.try_acquire_priority(candidates, task_id=task, run_id=run, role="implement")
    return got[1] if got else None


def test_the_longest_waiter_is_first_across_runs(tmp_path: Path) -> None:
    one, two = _pool(tmp_path), _pool(tmp_path)         # two wave processes
    held = _ask(one, "A")
    assert _ask(one, "OLD", "wave9") is None
    assert _ask(two, "NEW", "wave8") is None
    held.release()
    assert _ask(two, "NEW", "wave8") is None            # it asks first, but it came later
    assert _ask(two, "OTHER", "wave7") is None          # a task that never waited does not pass the line
    old = _ask(one, "OLD", "wave9")
    assert old is not None
    old.release()
    assert _ask(two, "NEW", "wave8") is not None


def test_a_waiter_that_stopped_does_not_hold_the_slot_and_a_restart_keeps_its_place(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    held = _ask(pool, "A")
    _ask(pool, "OLD"), _ask(pool, "NEW")
    ticket = next(tmp_path.glob("waiting/*/r__old.json"))
    past = time.time() - 120
    os.utime(ticket, (past, past))
    held.release()
    new = _ask(pool, "NEW")
    assert new is not None                              # OLD stopped asking
    assert _ask(pool, "OLD") is None and _ask(pool, "LATE") is None
    new.release()
    assert _ask(pool, "LATE") is None
    assert _ask(pool, "OLD") is not None                # it came back in an hour, so it kept its place


def test_each_free_slot_serves_one_waiter_and_a_second_model_stays_usable(tmp_path: Path) -> None:
    pool = _pool(tmp_path, cap=2)
    a, b = _ask(pool, "A"), _ask(pool, "B")
    assert _ask(pool, "OLD") is None and _ask(pool, "NEW") is None
    a.release()
    assert _ask(pool, "NEW") is None
    b.release()
    assert _ask(pool, "NEW") is not None                # two free slots, one older waiter
    assert _ask(pool, "OLD") is not None
    assert _ask(pool, "C", candidates=[*Q, ("glm", "uncapped")]) is not None
    assert not list(tmp_path.glob("waiting/*/r__c.json"))


def test_a_task_gets_its_place_back_after_a_session_that_only_merged(tmp_path: Path) -> None:
    pool = _pool(tmp_path)
    held = _ask(pool, "A")
    _ask(pool, "OLD"), _ask(pool, "NEW")
    held.release()
    merge = _ask(pool, "OLD")
    pool.return_to_line("r", "OLD")
    merge.release()
    assert _ask(pool, "NEW") is None                    # the work of OLD comes first
    work = _ask(pool, "OLD")
    work.release()
    assert _ask(pool, "NEW") is not None                # a normal session gives no place back
