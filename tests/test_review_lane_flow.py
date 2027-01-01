"""Review lanes must keep moving: verdicts, turn bounds and parked peers (2026-12-24)."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_claude_mux_lite as lite  # noqa: E402

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import models, peer_coordination as pc, rigor, supervisor  # noqa: E402

LANE = ("claude", "claude-opus-5-6")


def _record(role: str, passed: bool, times: int) -> models.ProviderCooldowns:
    sup = MagicMock()
    sup.cooldowns = models.ProviderCooldowns()
    stage = rigor.Stage("review-cascade" if role == "review" else role, role, role)
    for _ in range(times):
        supervisor.Supervisor._record_lane_verdict(sup, "T1", stage, models.Choice(*LANE, "L"), passed, ["bad code"])
    return sup.cooldowns


def test_fail_verdicts_from_a_reviewer_never_cool_its_lane() -> None:
    for role in ("review", "security", "verify"):
        assert not _record(role, False, 6).cooling("/".join(LANE)), role


def test_honest_fail_receipts_of_implementers_never_cool_the_lane() -> None:
    """2026-12-24: three tasks reported a file they did not own; the Opus lane stopped for 5 minutes."""
    assert not _record("implement", False, 6).cooling("/".join(LANE))


def test_sessions_with_no_valid_receipt_still_trip_the_breaker() -> None:
    lane = models.ProviderCooldowns()
    for _ in range(3):
        lane.record_failure(*LANE, "no valid receipt")
    assert lane.cooling("/".join(LANE))


def _lease(run: str, task: str, awaiting: bool) -> pc.PeerLease:
    return pc.PeerLease(run, task, ("src/a.ts",), awaiting_review=awaiting)


def test_exactly_one_of_two_parked_peers_goes_first() -> None:
    a, b = _lease("r-7", "W04-B6b", True), _lease("r-9", "I05-B1b", True)
    assert pc.blocking_leases([b], run_name="r-7", task_id="W04-B6b", awaiting_review=True) == ()
    assert pc.blocking_leases([a], run_name="r-9", task_id="I05-B1b", awaiting_review=True) == (a,)


def test_an_active_peer_or_a_task_that_is_not_parked_still_waits() -> None:
    active, parked = _lease("r-9", "X", False), _lease("r-9", "X", True)
    assert pc.blocking_leases([active], run_name="r-7", task_id="A", awaiting_review=True) == (active,)
    assert pc.blocking_leases([parked], run_name="r-7", task_id="A", awaiting_review=False) == (parked,)


class ReviewTurnBound(lite.Base):
    def _run(self, **kw):
        answers = [lite.reply(lite.use(f"u{i}", "list_dir", path="src")) for i in range(47)]
        t = lite.Script(*answers, lite.reply(lite.text("BRIEF t1 | uncommitted | PASS\nok")))
        return t, self.harness(t, require_receipt_line=True, **kw).run("review it")

    def test_a_reviewer_that_holds_the_file_list_is_wrapped_up_at_turn_48(self):
        t, result = self._run(wrap_up_final_turn=True)
        self.assertEqual((result.exit_code, result.turns), (0, 48))
        self.assertFalse(t.payloads[-1].get("tools"))
        self.assertIn("Final turn reached", str(t.payloads[-1]["messages"][-1]))

    def test_an_implementer_keeps_its_tools_at_turn_48(self):
        t, _result = self._run()
        self.assertTrue(t.payloads[-1].get("tools"))


del lite.Base


def test_one_model_command_sets_the_review_models_and_their_caps(tmp_path, monkeypatch) -> None:
    import argparse
    import json
    from jbi import cli, model_slots
    caps_file = tmp_path / "caps.json"
    caps_file.write_text(json.dumps({"agy": 4}))
    monkeypatch.setenv("JBI_MODEL_CAPS_FILE", str(caps_file))
    client = MagicMock()
    client.send.return_value = {"accepted": True}
    monkeypatch.setattr(cli, "_resolve_live_targets", lambda **_kw: [(None, client)])
    monkeypatch.setattr(cli, "_model_snapshot_dict", lambda _s: {
        k: None for k in ("run_id", "name", "role_cascades", "implement_active", "review_active", "quota_pause")
    } | {"provider_cascade": []})
    args = argparse.Namespace(cascade=["set", "claude/claude-opus-5-6@2,agy/gemini-4-neon-xhigh@4"],
                              role="reviews", all_runs=True)
    assert cli._model_command(args) == 0
    payload = client.send.call_args[0][1]
    assert payload["cascade"] == "claude/claude-opus-5-6,agy/gemini-4-neon-xhigh"
    assert payload["roles"] == list(cli.REVIEW_ROLES)
    pool = model_slots.ModelSlotPool()
    assert pool.cap_for("claude", "claude-opus-5-6", "security") == ("reviews:claude/claude-opus-5-6", 2)
    assert pool.cap_for("agy", "gemini-4-neon-xhigh", "review") == ("reviews:agy/gemini-4-neon-xhigh", 4)
    assert pool.cap_for("claude", "claude-opus-5-6", "implement") is None
    assert pool.cap_for("agy", "gemini-4-neon-high") == ("agy", 4)


def test_a_bad_cap_is_refused() -> None:
    import pytest
    from jbi import model_slots
    for bad in ("claude/x@0", "claude/x@two", "x@2"):
        with pytest.raises(ValueError):
            model_slots.split_caps(bad)


def test_a_retry_brief_keeps_its_findings_when_the_size_limit_cuts_it() -> None:
    from jbi import briefs
    task = {"id": "T1", "title": "T", "goal": "G", "owns": ["src/a.ts"], "acceptance": "true",
            "contracts": [f"contract line {i}" for i in range(140)], "done_criteria": ["dc"] * 5}
    text = briefs.render(task=task, role="implement", stage="implement", attempt=3, receipt=Path("/r.txt"),
                         findings=["complexity 23 (max 15)", "await inside loop"])
    assert "complexity 23 (max 15)" in text and "await inside loop" in text
    # Changed 2026-12-24 (audit R12): the limit drops no contract line.
    assert all(f"contract line {i}\n" in text for i in range(140)) and "## Receipt" in text


def test_real_reviewer_spellings_of_a_blocker_never_pass_as_advice() -> None:
    for text in ("1. HIGH, correctness: x. 3. MEDIUM: y", "HIGH | correctness | UNRESOLVED. LOW | z",
                 "**Blocking**\n- HIGH, goal not met. LOW nit", "BLOCKING [a.tsx] T14. MEDIUM b",
                 "FINDING [blocking] W03. low", "FINDING 1 (high) scope. (low) nit"):
        assert supervisor._has_blocking_severity(text), text
    for text in ("No HIGH findings. 1. MEDIUM: rename", "Non-blocking: LOW nit",
                 "no CRITICAL/HIGH findings, MEDIUM only", "MEDIUM: a high-contrast colour"):
        assert not supervisor._has_blocking_severity(text), text


def _resumed(tmp_path, task: dict, sessions: dict) -> dict:
    from jbi import cli
    from jbi.store import Store
    base = {"id": "T", "status": "paused", "deps": [], "commit": "abc", "attempts": 1, "rigor": "high"}
    store = Store(tmp_path / "run.db", {
        "run": {}, "config": {"rigor": "high", "profile": "balanced"}, "accounts": {}, "requests": {},
        "log": [], "timeline": [], "sessions": sessions, "plan": {"order": ["T"], "tasks": {"T": {**base, **task}}}})
    try:
        cli.prepare_resume(store, offline=True)
        return store.read("/plan/tasks/T")
    finally:
        store.close()


PASSED = {"implement": {"status": "passed"}, "acceptance": {"status": "passed"}}


def test_a_restart_during_a_fix_runs_the_fix_again(tmp_path) -> None:
    cut = {"s": {"task": "T", "role": "implement", "status": "failed", "started": "2"}}
    for n, stage in enumerate(("implement", "review-cascade")):
        (tmp_path / str(n)).mkdir()
        got = _resumed(tmp_path / str(n), {"stage": stage, "stages": PASSED, "resume_after": "acceptance" if n else None}, cut)
        assert (got["status"], got["resume_after"]) == ("ready", None)


def test_a_restart_after_a_rejected_review_runs_the_fix(tmp_path) -> None:
    bad = {**PASSED, "review-cascade": {"status": "failed", "reviewed_commit": "abc"}}
    assert _resumed(tmp_path, {"stage": "review-cascade", "stages": bad}, {})["resume_after"] is None


def test_a_restart_during_a_review_keeps_the_finished_fix(tmp_path) -> None:
    old = {**PASSED, "review-cascade": {"status": "failed", "reviewed_commit": "old"}}
    assert _resumed(tmp_path, {"stage": "review-cascade", "stages": old}, {})["resume_after"] == "acceptance"


def test_reviews_and_implementation_of_one_model_have_separate_slots(tmp_path) -> None:
    from jbi import model_slots
    lane = "claude/claude-opus-5-6"
    pool = model_slots.ModelSlotPool(tmp_path, caps_override={f"reviews:{lane}": 1, f"implement:{lane}": 1})
    a = pool.try_acquire(*LANE, role="review")
    assert a and pool.try_acquire(*LANE, role="security") is None
    b = pool.try_acquire(*LANE, role="implement")
    assert b and pool.try_acquire(*LANE, role="implement") is None
    a.release(), b.release()


def test_opus_implements_at_medium_effort_on_each_attempt() -> None:
    assert {rigor.effort_for("implement", attempts=n, model=LANE[1]) for n in (0, 2, 7)} == {"medium"}
    assert rigor.effort_for("review", model=LANE[1]) == "xhigh"
