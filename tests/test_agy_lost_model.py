"""agy can refuse a model and serve it again some minutes later, so its lane waits for a limited time.

2026-12-09: agy refused three good models for some minutes. 2027-01-01: agy lost Neon."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite.harness import agent_text_block
from jbi import inspect_cli, models, supervisor as sup_mod, worktrees as wt
from jbi.store import Changes
from jbi.supervisor import Session
from tests.fixtures.fake_supervisor import make_fake_supervisor
from tests.test_autonomous_recovery import _git, _make_repo_with_origin, _make_supervisor
from tests.test_lite_process import ROOT, ProcessBase

MODEL, OTHER = "gemini-4-neon-xhigh", "gemini-4-neon-high"
LANE = f"agy/{MODEL}"
LISTED = "\nAvailable models:\n  Gemini Helium (High)\n  Gemini Hydrogen (High)"


def refusal(model: str = MODEL) -> str:
    return (f'invalid model selection (--model "{model}" --effort ""): model {model} is not recognized as a known model '
            "or custom model in settings")


REFUSAL = refusal()
CLI_ERROR = f"ERROR: ProtocolError: agy exited 1: error: {REFUSAL}"
HOUR = 3600.0


class Clock:
    now = 1000.0

    def lanes(self) -> models.ProviderCooldowns:
        return models.ProviderCooldowns(clock=lambda: self.now, wall_clock=lambda: 1e9 + self.now)


def cooled(detail: str, code: int = 1) -> dict:
    fake = make_fake_supervisor(store=mock.Mock(), _persist_cooldowns=mock.Mock())
    session = Session(sid="s", task="T", role="review", status_path=Path("/dev/null"), window=None,
                      status={"exit_code": code, "turns": 1})
    fake._maybe_cool_lane("T", models.Choice("agy", MODEL, "S"), session, detail)
    return fake.cooldowns.lanes()


class RealSession(ProcessBase):
    """A real lite process and its real broker. Only the agy program is a stand-in with the real words of agy."""

    def session(self, script: str) -> tuple[str, int]:
        tool = self.tmp / "bin" / "agy"
        tool.parent.mkdir()
        tool.write_text(f"#!/usr/bin/env python3\nimport json, sys\nsys.stdin.read()\n{script}\n")
        tool.chmod(0o755)
        spec = self.tmp / "sessions" / "spec.json"
        spec.parent.mkdir()
        spec.write_text(json.dumps(self.spec(self.dispatch(), model=MODEL, provider="agy")))
        path = f"{tool.parent}:{os.environ.get('PATH', '')}"
        proc = self.boot(spec, {"PATH": path, "CLAUDE_MUX_PROVIDER": "agy"})
        status = self.usage()
        self.assertEqual(proc.returncode, status["exit_code"], proc.stderr)
        return f"{status['final_text'].strip()[:1500]} (exit {status['exit_code']})", status["exit_code"]

    def boot(self, spec: Path, env: dict):
        return subprocess.run([sys.executable, "-m", "claude_mux_lite", "--bootstrap", str(spec)], cwd=str(self.tmp),
                              env={"HOME": str(self.tmp), "PYTHONPATH": str(ROOT), **env},
                              capture_output=True, text=True, timeout=120)

    def test_an_unknown_model_cools_its_lane_for_half_an_hour(self) -> None:
        answer = {"conversation_id": "", "status": "ERROR", "response": "", "error": REFUSAL + LISTED, "num_turns": 0}
        detail, code = self.session(f"print({json.dumps(answer)!r})\n"
                                    f"print({('error: ' + REFUSAL + LISTED)!r}, file=sys.stderr)\nsys.exit(1)")
        self.assertIn("is not recognized as a known model", detail)
        self.assertTrue(sup_mod._provider_refused_model(detail), detail)
        self.assertFalse(sup_mod._permanent_model_error(detail), detail)
        self.assertAlmostEqual(cooled(detail, code)[LANE], 1800, delta=5)

    def test_words_of_the_model_are_no_refusal(self) -> None:
        """agy exits 0 and the model wrote the refusal as its answer, in no valid shape."""
        detail, code = self.session(f"print({('error: ' + REFUSAL)!r})")
        self.assertIn("non-JSON output", detail)
        self.assertFalse(sup_mod._provider_refused_model(detail), detail)


@pytest.mark.parametrize("detail,refused", [
    (f"{CLI_ERROR}{LISTED} (exit 1)", True), (f"ERROR: ProtocolError: agy error: {REFUSAL} (exit 1)", True),
    (f"{CLI_ERROR} (exit 1, idle-timeout)", True),
    (f"- HIGH [src/a.py:3]: the log shows\n{CLI_ERROR}", False), (CLI_ERROR, False), (f"{CLI_ERROR} (exit 0)", False),
    (f"{CLI_ERROR} (exit None)", False), (f"- HIGH [src/a.py:3]: it prints `{CLI_ERROR}` (exit 1)", False),
    (f"I fixed this. error: {REFUSAL} (exit 1)", False),
    (f"ERROR: timeout{agent_text_block(CLI_ERROR)} (exit 124)", False)])
def test_only_the_failure_of_a_session_is_a_refusal(detail: str, refused: bool) -> None:
    assert sup_mod._provider_refused_model(detail) is refused
    assert not sup_mod._permanent_model_error(detail)


def test_another_permanent_text_still_retires_the_lane() -> None:
    assert cooled("ERROR: There's an issue: model not recognized (exit 1)") == {LANE: float("inf")}


def test_the_wait_grows_to_four_hours_and_survives_a_restart() -> None:
    clock = Clock()
    lanes = clock.lanes()
    waits = []
    for _ in range(5):
        waits.append(lanes.refuse(LANE))
        assert lanes.refuse(LANE) == waits[-1]                   # a session of the same wait is no repeat
        again = clock.lanes()
        again.restore(json.loads(json.dumps(lanes.snapshot())))
        again.restore_refused(json.loads(json.dumps(lanes.refused())))
        assert again.lanes() == lanes.lanes() and again.refused() == lanes.refused()
        lanes = again
        clock.now += waits[-1] + 1
        assert not lanes.cooling(LANE)
    assert waits == [0.5 * HOUR, HOUR, 2 * HOUR, 4 * HOUR, 4 * HOUR]


def test_a_session_that_passes_clears_the_wait_but_no_other_pause() -> None:
    clock = Clock()
    lanes = clock.lanes()
    lanes.refuse(LANE)
    lanes.record_success("agy", MODEL)
    assert not lanes.cooling(LANE) and lanes.refused() == {} and lanes.refuse(LANE) == 1800
    lanes.mark(LANE, 9000.0, exhausted=True, reason="quota")
    lanes.record_success("agy", MODEL)
    assert lanes.remaining(LANE) == 9000.0
    lanes.clear()
    lanes.refuse(LANE)
    lanes.schedule_pause(LANE, 1e9 + clock.now + 600)
    lanes.record_success("agy", MODEL)
    assert lanes.cooling(LANE)


def test_a_lane_that_nothing_tried_for_an_hour_starts_again() -> None:
    clock = Clock()
    lanes = clock.lanes()
    lanes.refuse(LANE)
    clock.now += 1800 + HOUR + 1
    assert lanes.refused() == {} and lanes.refuse(LANE) == 1800


@pytest.fixture
def world(tmp_path: Path):
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    (repo / "a.ts").write_text("x\n")
    assert wt.commit_all(repo, "seed")
    _git(repo, "push", "-q", "origin", "develop:develop")
    sup, store = _make_supervisor(tmp_path, repo, [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["a.ts"],
                                                    "acceptance": "true"}], rigor_level="fast", name="invented-lost")
    sup._sync_with_origin_base = mock.MagicMock(return_value=(True, []))
    sup.ran = []
    clock = Clock()
    sup.clock, sup.cooldowns = clock, clock.lanes()
    with mock.patch.object(sup_mod.time, "time", lambda: 1e9 + clock.now):
        yield sup, store
    store.close()
    sup.tracking.close()


def lanes_of(store, implement: list[str], review: list[str]) -> None:
    rung = lambda m: {"provider": "claude" if m.startswith("claude") else "agy", "model": m}
    store.commit("run.config", Changes().set("config", "role_cascades", {
        "implement": [rung(m) for m in implement], "review": [rung(m) for m in review]}), {})


def run(sup, store, lost: set[str]) -> dict:
    """Run T1 once. A session on a `lost` model fails as the real `_agent_stage` does."""
    def stage(task, stage, _level, worktree, _findings):
        if stage.role not in ("implement", "review"):
            return True, "ok", "sim"
        choice = models.select(store.snapshot()[1], stage.role, stage=stage.name, task=task, cooldowns=sup.cooldowns)
        sup.ran.append(f"{stage.role}:{choice.model}")
        assert len(sup.ran) < 30
        if choice.model in lost:
            detail = f"ERROR: ProtocolError: agy exited 1: error: {refusal(choice.model)} (exit 1)"
            session = Session(sid="s", task="T1", role=stage.role, status_path=Path("/dev/null"), window=None,
                              status={"exit_code": 1, "turns": 0})
            sup._maybe_cool_lane("T1", choice, session, detail)
            sup._zero_work_reroute.add("T1")
            return False, detail, choice.model
        if stage.role == "implement":
            (Path(worktree) / "a.ts").write_text(f"{len(sup.ran)}\n")
            wt.commit_all(Path(worktree), "work")
        sup._record_lane_verdict("T1", stage, choice, True, [])
        return True, "ok", choice.model

    sup._run_stage = stage
    sup._run_task_body("T1")
    return store.read("/plan/tasks/T1")


def open_requests(store) -> dict:
    return {rid: r for rid, r in (store.read("/requests") or {}).items() if r["status"] == "open"}


def test_the_stage_goes_to_the_next_lane_with_no_attempt(world) -> None:
    sup, store = world
    lanes_of(store, [MODEL, "claude-a"], [MODEL, OTHER, "claude-b"])
    task = run(sup, store, {MODEL, OTHER})
    assert sup.ran == [f"implement:{MODEL}", "implement:claude-a", f"review:{OTHER}", "review:claude-b"]
    assert not task.get("attempts") and not open_requests(store)


def test_the_only_implement_lane_starts_one_session_and_then_waits(world) -> None:
    sup, store = world
    lanes_of(store, [MODEL], ["claude-b"])
    task = run(sup, store, {MODEL})
    assert sup.ran == [f"implement:{MODEL}"]
    assert task["status"] == "waiting-model" and not task.get("attempts")
    assert models.REFUSED in task["waiting_reason"] and "next try" in task["waiting_reason"]


@pytest.mark.parametrize("turns", [0, 7])
def test_the_real_failed_session_goes_to_the_next_lane_then_waits(world, turns: int) -> None:
    """Only the session itself is a stand-in. agy can also lose the model in the middle of a session."""
    sup, store = world
    lanes_of(store, [MODEL, OTHER], ["claude-b"])

    def session(*_args, **_kw):
        sup.ran.append(_args[5])
        assert len(sup.ran) < 9
        return Session(sid="s", task="T1", role="implement", status_path=Path("/dev/null"), window=None, status={
            "exit_code": 1, "turns": turns, "usage": {"input_tokens": turns, "output_tokens": turns},
            "final_text": f"ERROR: ProtocolError: agy exited 1: error: {refusal(_args[5])}{LISTED}"})

    with mock.patch.object(sup, "run_session", session), \
            mock.patch.object(sup, "_store_lite_spec", lambda *a, **k: Path("/dev/null")):
        sup._run_task_body("T1")
    task = store.read("/plan/tasks/T1")
    assert sup.ran == [MODEL, OTHER] and task["status"] == "waiting-model" and not task.get("attempts")
    assert set(sup.cooldowns.refused()) == {LANE, f"agy/{OTHER}"}


def test_a_review_with_no_lane_shows_its_reason_and_asks_once_after_four_hours(world) -> None:
    sup, store = world
    lanes_of(store, ["claude-a"], [MODEL, OTHER])
    asked_at = None
    start = sup.clock.now
    while sup.clock.now < start + 9 * HOUR:
        status = store.read("/plan/tasks/T1/status")
        if status == "ready" or (status == "awaiting_review" and not sup._review_blocked(
                store.snapshot()[1], store.read("/plan/tasks/T1"))):
            run(sup, store, {MODEL, OTHER})
        sup._ask_about_refused_lanes()
        if open_requests(store) and asked_at is None:
            asked_at = sup.clock.now - start
        sup.clock.now += 600
    task = store.read("/plan/tasks/T1")
    assert 4 * HOUR < asked_at <= 4 * HOUR + 1200
    assert len(store.read("/requests")) == 1 and task["status"] == "awaiting_review" and not task.get("attempts")
    (request,) = open_requests(store).values()
    assert LANE in request["body"] and "T1" in request["body"] and "next try" in request["body"]
    shown = inspect_cli.format_summary(inspect_cli.build_summary({"state": store.snapshot()[1]}))
    assert models.REFUSED in shown and "next try" in shown
    assert sup._close_stale_requests(None, "a restart") == [] and sup._diagnose_open_requests() == []
    sup._retry_due_infra_requests()                              # no sweep of task requests touches this one
    assert open_requests(store)
    assert sum(r.startswith("review:") for r in sup.ran) == 10   # 5 tries of 2 lanes in 9 hours
    # agy serves the models again: the task goes on by itself, and the question closes.
    sup.clock.now = start + 12 * HOUR
    assert run(sup, store, set())["status"] not in ("awaiting_review", "request")
    sup._ask_about_refused_lanes()
    assert not open_requests(store)


def test_another_lane_that_only_cools_stops_the_question(world) -> None:
    sup, store = world
    lanes_of(store, ["claude-a"], [MODEL, "claude-b"])
    sup._task_update("T1", status="awaiting_review", resume_after="acceptance")
    sup.cooldowns.restore_refused({LANE: {"count": 4, "since": 1e9 - 5 * HOUR, "until": 1e9 + 2 * HOUR}})
    sup.cooldowns.mark(LANE, 2 * HOUR)
    sup.cooldowns.mark("agy/claude-b", HOUR)
    sup.cooldowns.mark("claude/claude-b", HOUR, exhausted=True)
    sup._ask_about_refused_lanes()
    assert not open_requests(store)


def test_the_answer_retry_opens_the_lanes_and_wait_asks_no_second_time(world) -> None:
    sup, store = world
    lanes_of(store, ["claude-a"], [MODEL])
    sup._task_update("T1", status="awaiting_review", resume_after="acceptance")
    sup.cooldowns.restore_refused({LANE: {"count": 4, "since": 1e9 - 5 * HOUR, "until": 1e9 + 2 * HOUR}})
    sup.cooldowns.mark(LANE, 2 * HOUR)
    sup._ask_about_refused_lanes()
    (rid,) = open_requests(store)
    store.commit("request.answered", Changes().replace("requests", rid, "status", "answered"), {})
    sup.answer(rid, "wait")
    sup._ask_about_refused_lanes()
    assert sup.cooldowns.cooling(LANE) and not open_requests(store)
    sup.answer(rid, "retry")
    assert not sup.cooldowns.cooling(LANE) and store.read("/plan/tasks/T1/status") == "awaiting_review"


def test_the_refusals_are_saved_with_the_waits(world) -> None:
    sup, store = world
    sup.cooldowns.refuse(LANE)
    sup._persist_cooldowns()
    assert store.read("/config/refused_lanes")[LANE]["count"] == 1
    assert store.read("/config/cooldowns")[LANE]["retired"] is False
    sup.cooldowns.record_success("agy", MODEL)
    sup._persist_cooldowns()
    assert not store.read("/config/refused_lanes") and not store.read("/config/cooldowns")


@pytest.mark.parametrize("status,after", [("awaiting_review", "acceptance"), ("waiting-model", None)])
def test_the_scheduler_keeps_the_next_try_true_and_asks(world, status: str, after: str | None) -> None:
    sup, store = world
    lanes_of(store, [MODEL], [MODEL])
    sup._task_update("T1", status=status, resume_after=after, waiting_reason="an old reason")
    sup.cooldowns.restore_refused({LANE: {"count": 4, "since": 1e9 - 5 * HOUR, "until": 1e9 + 2 * HOUR}})
    sup.cooldowns.mark(LANE, 2 * HOUR)
    for _ in range(3):
        sup._admit()
    task = store.read("/plan/tasks/T1")
    assert task["status"] == status and models._iso_utc(1e9 + 2 * HOUR) in task["waiting_reason"]
    assert len(open_requests(store)) == 1 and not sup._running
