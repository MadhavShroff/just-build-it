"""Unit tests for priority-queue model spillover across all agent roles."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import model_slots, models
from jbi.supervisor import Supervisor


def _make_state(role_cascades: dict[str, list[dict]], default_cascade: list[dict] | None = None) -> dict:
    cfg: dict = {
        "profile": "balanced",
        "role_cascades": role_cascades,
    }
    if default_cascade is not None:
        cfg["provider_cascade"] = default_cascade
    return {
        "run": {"id": "run-pq-test"},
        "config": cfg,
        "accounts": {
            "glm": {"enabled": True, "status": "ok"},
            "agy": {"enabled": True, "status": "ok"},
            "claude": {"enabled": True, "status": "ok"},
            "codex": {"enabled": True, "status": "ok"},
            "openai-compatible": {"enabled": True, "status": "ok"},
        },
    }


def _make_supervisor(state: dict, tmp_path: Path, caps: dict[str, int]) -> Supervisor:
    sup = object.__new__(Supervisor)
    sup.model_slots = model_slots.ModelSlotPool(slots_dir=tmp_path / "slots", caps_override=caps)
    sup.cooldowns = models.ProviderCooldowns()
    sup.provider_pool = None
    sup._stopping = None
    sup._slot_poll_interval = 0.02
    sup._is_task_interrupted_by_pause = lambda _tid: False
    sup.store = SimpleNamespace(snapshot=lambda: (0, state))
    return sup


def test_priority_queue_fills_rung0_then_spills_to_rung1_and_rung2(tmp_path: Path) -> None:
    cascade = [
        {"provider": "glm", "model": "glm-5-3-flash"},
        {"provider": "agy", "model": "gemini-4-hydrogen-medium"},
        {"provider": "claude", "model": "anthropic-local-inkling-2-mini"},
    ]
    state = _make_state({"implement": cascade})
    caps = {
        "glm/glm-5-3-flash": 2,
        "agy/gemini-4-hydrogen-medium": 2,
        "claude/anthropic-local-inkling-2-mini": 2,
    }
    sup = _make_supervisor(state, tmp_path, caps)
    leases: list[model_slots.ModelSlotLease] = []
    try:
        # Tasks 1 & 2 fill rung 0 (cap 2)
        c1, l1 = sup._select_with_slot(state, "implement", task={"id": "t1"})
        c2, l2 = sup._select_with_slot(state, "implement", task={"id": "t2"})
        leases.extend([l1, l2])
        assert (c1.provider, c1.model) == ("glm", "glm-5-3-flash")
        assert (c2.provider, c2.model) == ("glm", "glm-5-3-flash")

        # Tasks 3 & 4 immediately spill over to rung 1 without blocking
        t0 = time.monotonic()
        c3, l3 = sup._select_with_slot(state, "implement", task={"id": "t3"})
        c4, l4 = sup._select_with_slot(state, "implement", task={"id": "t4"})
        elapsed = time.monotonic() - t0
        leases.extend([l3, l4])
        assert elapsed < 0.25
        assert (c3.provider, c3.model) == ("agy", "gemini-4-hydrogen-medium")
        assert (c4.provider, c4.model) == ("agy", "gemini-4-hydrogen-medium")

        # Task 5 spills over to rung 2 when rungs 0 and 1 are full
        c5, l5 = sup._select_with_slot(state, "implement", task={"id": "t5"})
        leases.append(l5)
        assert (c5.provider, c5.model) == ("claude", "anthropic-local-inkling-2-mini")

        # Releasing a rung 0 slot causes the next dispatch to prefer rung 0 again
        l1.release()
        c6, l6 = sup._select_with_slot(state, "implement", task={"id": "t6"})
        leases.append(l6)
        assert (c6.provider, c6.model) == ("glm", "glm-5-3-flash")
    finally:
        for lease in leases:
            lease.release()


def test_priority_queue_works_for_review_and_research_roles(tmp_path: Path) -> None:
    review_cascade = [
        {"provider": "agy", "model": "gemini-4-neon-high"},
        {"provider": "claude", "model": "claude-opus-5-5"},
    ]
    research_cascade = [
        {"provider": "agy", "model": "gemini-4-neon-medium"},
        {"provider": "glm", "model": "glm-5-3"},
    ]
    state = _make_state({
        "review": review_cascade,
        "research": research_cascade,
    })
    caps = {
        "agy/gemini-4-neon-high": 1,
        "claude/claude-opus-5-5": 1,
        "agy/gemini-4-neon-medium": 1,
        "glm/glm-5-3": 1,
    }
    sup = _make_supervisor(state, tmp_path, caps)
    leases: list[model_slots.ModelSlotLease] = []
    try:
        # Review-family roles (review, test-audit, methodology-audit, dry-run) share review cascade
        cr1, lr1 = sup._select_with_slot(state, "review", stage="review-cascade", task={"id": "r1"})
        leases.append(lr1)
        assert (cr1.provider, cr1.model) == ("agy", "gemini-4-neon-high")

        cr2, lr2 = sup._select_with_slot(state, "test-audit", stage="test-audit", task={"id": "r2"})
        leases.append(lr2)
        assert (cr2.provider, cr2.model) == ("claude", "claude-opus-5-5")

        # Research role fills rung 0 then spills to rung 1
        cs1, ls1 = sup._select_with_slot(state, "research", task={"id": "q1"})
        cs2, ls2 = sup._select_with_slot(state, "research", task={"id": "q2"})
        leases.extend([ls1, ls2])
        assert (cs1.provider, cs1.model) == ("agy", "gemini-4-neon-medium")
        assert (cs2.provider, cs2.model) == ("glm", "glm-5-3")
    finally:
        for lease in leases:
            lease.release()


def test_skips_cooling_rung_and_blocks_only_when_all_healthy_rungs_full(tmp_path: Path) -> None:
    cascade = [
        {"provider": "glm", "model": "glm-5-3-flash"},
        {"provider": "agy", "model": "gemini-4-hydrogen-medium"},
    ]
    state = _make_state({"implement": cascade})
    caps = {
        "glm/glm-5-3-flash": 1,
        "agy/gemini-4-hydrogen-medium": 1,
    }
    sup = _make_supervisor(state, tmp_path, caps)
    sup.cooldowns.mark("glm/glm-5-3-flash", 120.0, reason="429")

    leases: list[model_slots.ModelSlotLease] = []
    try:
        # Rung 0 is cooling -> immediately selects rung 1
        c1, l1 = sup._select_with_slot(state, "implement", task={"id": "t1"})
        leases.append(l1)
        assert (c1.provider, c1.model) == ("agy", "gemini-4-hydrogen-medium")

        # Now all healthy rungs are at cap -> second caller blocks until l1 is released
        got: list[tuple[models.Choice, model_slots.ModelSlotLease]] = []

        def worker() -> None:
            got.append(sup._select_with_slot(state, "implement", task={"id": "t2"}))

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        time.sleep(0.06)
        assert not got, "should block while all healthy rungs are at cap"

        l1.release()
        th.join(timeout=2.0)
        assert len(got) == 1
        c2, l2 = got[0]
        leases.append(l2)
        assert (c2.provider, c2.model) == ("agy", "gemini-4-hydrogen-medium")
    finally:
        for lease in leases:
            lease.release()


def test_concurrent_threads_acquire_atomically_without_over_allocation(tmp_path: Path) -> None:
    cascade = [
        {"provider": "glm", "model": "glm-5-3-flash"},
        {"provider": "agy", "model": "gemini-4-hydrogen-medium"},
        {"provider": "claude", "model": "anthropic-local-inkling-2-mini"},
    ]
    state = _make_state({"implement": cascade})
    caps = {
        "glm/glm-5-3-flash": 2,
        "agy/gemini-4-hydrogen-medium": 2,
        "claude/anthropic-local-inkling-2-mini": 2,
    }
    sup = _make_supervisor(state, tmp_path, caps)
    barrier = threading.Barrier(6)
    results: list[tuple[models.Choice, model_slots.ModelSlotLease]] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        barrier.wait()
        choice, lease = sup._select_with_slot(state, "implement", task={"id": f"t{idx}"})
        with lock:
            results.append((choice, lease))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=5.0)

    try:
        assert len(results) == 6
        counts: dict[str, int] = {}
        for choice, _lease in results:
            key = f"{choice.provider}/{choice.model}"
            counts[key] = counts.get(key, 0) + 1
        assert counts == {
            "glm/glm-5-3-flash": 2,
            "agy/gemini-4-hydrogen-medium": 2,
            "claude/anthropic-local-inkling-2-mini": 2,
        }
    finally:
        for _choice, lease in results:
            lease.release()


def test_ordered_candidates_excludes_banned_gemini_carbon() -> None:
    state = _make_state({
        "implement": [
            {"provider": "agy", "model": "gemini-4-carbon-high"},
            {"provider": "agy", "model": "gemini-4-hydrogen-medium"},
        ]
    })
    candidates = models.ordered_candidates(state, "implement")
    assert [(c.provider, c.model) for c in candidates] == [("agy", "gemini-4-hydrogen-medium")]
