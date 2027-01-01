"""Tests for scheduled provider/model pause and automatic wall-clock resume."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
from unittest.mock import MagicMock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, model_slots, models, protocol, rigor, waves, worktrees as wt
from jbi.engine import Engine
from jbi.store import Store
from jbi.supervisor import Supervisor


class _NoopHooks:
    def wave_completed(self, n: int) -> None:
        pass

    def all_merged(self) -> None:
        pass


def test_parse_until_spec_supports_ist_tomorrow_iso_and_relative() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    now_dt = datetime(2026, 12, 23, 9, 45, 45, tzinfo=ist)
    now_ep = now_dt.timestamp()
    want_ep = datetime(2026, 12, 24, 11, 0, 0, tzinfo=ist).timestamp()

    assert models.parse_until_spec("2026-12-24 11:00 IST", now_epoch=now_ep) == round(want_ep, 3)
    assert models.parse_until_spec("2026-12-24T11:00:00+05:30", now_epoch=now_ep) == round(want_ep, 3)
    assert models.parse_until_spec("tomorrow 11am IST", now_epoch=now_ep) == round(want_ep, 3)
    assert models.parse_until_spec("11am IST tomorrow", now_epoch=now_ep) == round(want_ep, 3)
    assert models.parse_until_spec("25h", now_epoch=now_ep) == round(now_ep + 25 * 3600, 3)

    with pytest.raises(ValueError, match="past"):
        models.parse_until_spec("2026-12-23 08:00 IST", now_epoch=now_ep)


def test_scheduled_pause_survives_clear_cooldowns_and_expires_on_wall_clock() -> None:
    mono = [1000.0]
    wall = [1_798_000_000.0]
    cd = models.ProviderCooldowns(clock=lambda: mono[0], wall_clock=lambda: wall[0])

    until_ep = wall[0] + 90_000.0
    cd.schedule_pause("agy", until_ep, reason="pause agy until tomorrow 11am IST")
    assert cd.cooling("agy") is True

    # Normal clear() (used by model.set / task retry) must NOT wipe an operator-scheduled pause.
    cd.clear(["agy"])
    assert cd.cooling("agy") is True
    cd.clear()
    assert cd.cooling("agy") is True

    # Snapshot + restore across process restarts preserves scheduled=True and exact until_epoch.
    snap = cd.snapshot()
    assert snap["agy"]["scheduled"] is True
    assert snap["agy"]["until_epoch"] == round(until_ep, 3)

    cd2 = models.ProviderCooldowns(clock=lambda: mono[0], wall_clock=lambda: wall[0])
    assert cd2.restore(snap) == 1
    assert cd2.cooling("agy") is True

    # Even if monotonic clock lagged by 10s, reaching exact wall-clock until_epoch expires it.
    mono[0] += 89_990.0
    wall[0] = until_ep
    expired = cd2.prune()
    assert expired == ["agy"]
    assert cd2.cooling("agy") is False


def test_provider_pause_stacks_awaiting_review_skips_agy_and_auto_resumes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    wt.init_repo(repo)
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "a.ts").write_text("export const a = 0;\n", encoding="utf-8")
    base = wt.commit_all(repo, "init")
    assert base is not None

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    state = protocol.initial_state(
        "r-sched", "now", name="sched", mode="existing", target=str(repo), max_sessions=2, lanes=1, tmux=""
    )
    state["config"]["rigor"] = "medium"
    state["config"]["role_cascades"] = {
        "implement": [
            {"provider": "agy", "model": "gemini-helium-high"},
            {"provider": "glm", "model": "anthropic-glm-5-4"},
        ],
        "review": [
            {"provider": "agy", "model": "gemini-4-neon-high"},
        ],
    }
    state["accounts"]["agy"] = {"label": "agy", "enabled": True, "status": "ok"}
    state["accounts"]["glm"] = {"label": "glm", "enabled": True, "status": "ok"}
    state["run"]["phase"] = "execute"
    state["bootstrap"]["status"] = "passed"
    state["bootstrap"]["branch"] = "main"
    state["bootstrap"]["base_branch"] = "main"
    state["plan"] = waves.compile_plan(
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"}],
        1,
    )

    store = Store(run_dir / "run.db", state)
    mono = [100.0]
    wall = [float(int(time.time()))]
    sup = Supervisor(store, _NoopHooks(), run_dir, repo, use_tmux=False)
    sup.cooldowns = models.ProviderCooldowns(clock=lambda: mono[0], wall_clock=lambda: wall[0])
    sup.model_slots = model_slots.ModelSlotPool(slots_dir=run_dir / "slots", caps_override={})
    sup.branch = "main"
    sup.base_branch = "main"
    eng = Engine(store, MagicMock(), runtime=sup)

    try:
        resume_iso = models._iso_utc(wall[0] + 90_000.0)
        res = eng.submit({
            "id": "cmd-pause-agy",
            "type": "provider.pause",
            "payload": {"target": "agy", "until": resume_iso},
        })
        assert res["accepted"] is True
        assert sup.cooldowns.cooling("agy") is True
        assert sup._frontier_resolver_available() is False
        assert store.read("/config/implement_ahead") is True

        # model.set with clear_cooldowns=True must NOT wipe the scheduled agy pause!
        eng.submit({
            "id": "cmd-mset",
            "type": "model.set",
            "payload": {
                "roles": ["implement"],
                "cascade": "glm/anthropic-glm-5-4,agy/gemini-helium-high",
                "clear_cooldowns": True,
            },
        })
        assert sup.cooldowns.cooling("agy") is True

        seen_calls: list[tuple[str, str, str]] = []

        def fake_agent_stage_with_choice(task, stage, worktree, findings, *, state, choice, discard=True, delta_from=None, **kw):
            seen_calls.append((stage.name, choice.provider, choice.model))
            if stage.role == "implement":
                sup._task_lease(task["id"], worktree)
                (worktree / "src" / "a.ts").write_text("export const a = 1;\n", encoding="utf-8")
                sha = wt.commit_all(worktree, "T1 impl")
                sup._task_update(task["id"], commit=sha)
                if sha:
                    sup.tracking.record_commit(task["id"], sha)
                return True, "implemented on glm", choice.model
            return True, "reviewed on neon", choice.model

        sup._agent_stage_with_choice = fake_agent_stage_with_choice
        sup._sync_with_origin_base = MagicMock(return_value=(True, []))
        sup._merge = MagicMock(side_effect=lambda tid, lvl, w: (
            sup._task_update(tid, status="merged") or True
        ))

        # Phase 1 (during agy pause): T1 implements on glm (zero agy calls!) and parks in awaiting_review.
        sup._run_task_body("T1")
        assert seen_calls == [("implement", "glm", "anthropic-glm-5-4")]
        assert store.read("/plan/tasks/T1/status") == "awaiting_review"

        # Phase 2 (11:00 IST arrives!): wall clock reaches until_epoch -> reconcile auto-clears agy pause!
        mono[0] += 90_001.0
        wall[0] += 90_001.0
        assert sup._reconcile_quota_pause() is False
        assert sup.cooldowns.cooling("agy") is False

        # T1 drains from awaiting_review through agy/gemini-4-neon-high review and merges!
        sup._run_task_body("T1")
        assert seen_calls == [
            ("implement", "glm", "anthropic-glm-5-4"),
            ("review-cascade", "agy", "gemini-4-neon-high"),
        ]
        assert store.read("/plan/tasks/T1/status") == "merged"
    finally:
        store.close()
        sup.tracking.close()


def test_cli_provider_subcommand_parses_single_line() -> None:
    args = cli.parse_args(["provider", "pause", "agy", "--until", "2026-12-24 11:00 IST"])
    assert args.command == "provider"
    assert args.action == "pause"
    assert args.target == "agy"
    assert args.until == "2026-12-24 11:00 IST"
