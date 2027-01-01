"""Unit and simulator end-to-end tests for implement-ahead, verify-later mode and the Carbon ban."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import (
    ci_adapter as ci_mod,
    cli,
    engine as engine_mod,
    exhaustion,
    inspect_cli,
    model_slots,
    models,
    protocol,
    providers,
    rigor,
    simulator,
    waves,
    worktrees as wt,
)
from jbi.store import Changes, Store
from jbi.supervisor import Session, Supervisor
from jbi.tracking import Tracking


def wait_for(predicate, timeout: float = 25.0, step: float = 0.03) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return bool(predicate())


class FakeClock:
    def __init__(self, wall: float = 1_800_000_000.0, mono: float = 10_000.0) -> None:
        self.wall = wall
        self.mono = mono

    def monotonic(self) -> float:
        return self.mono

    def time(self) -> float:
        return self.wall

    def advance(self, seconds: float) -> None:
        self.mono += seconds
        self.wall += seconds


class Hooks:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.stopped_event = threading.Event()
        self.merged_event = threading.Event()

    def bootstrap_finished(self, ok, detail, commit):
        self.calls.append(("bootstrap", ok))

    def task_merged(self, task, commit, patch):
        self.calls.append(("merged", task, commit))

    def wave_completed(self, wave):
        self.calls.append(("wave", wave))

    def all_merged(self):
        self.calls.append(("all",))
        self.merged_event.set()

    def stopped(self, mode):
        self.calls.append(("stopped", mode))
        self.stopped_event.set()


class FakeCI:
    """Deterministic fake CI service behind CIAdapter that squash-merges verified branches."""

    def __init__(self, repo: Path, scratch: Path) -> None:
        self.repo = Path(repo)
        self.scratch = Path(scratch)
        self.prs: dict[int, dict] = {}
        self.jobs: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.adapter = ci_mod.CIAdapter(runner=self.runner)

    def _reply(self, argv, payload, code: int = 0) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, code, json.dumps(payload), "")

    def runner(self, argv, cwd) -> subprocess.CompletedProcess:
        with self._lock:
            if argv[0] == "git" and "push" in argv:
                return subprocess.CompletedProcess(argv, 0, "", "")
            if argv[:3] == ["gh", "pr", "list"]:
                branch = argv[argv.index("--head") + 1]
                found = [
                    {"number": n, "baseRefName": pr["base"]}
                    for n, pr in self.prs.items()
                    if pr["branch"] == branch
                ]
                return subprocess.CompletedProcess(argv, 0, json.dumps(found) if found else "[]", "")
            if argv[:3] == ["gh", "pr", "create"]:
                number = 900 + len(self.prs) + 1
                self.prs[number] = {
                    "branch": argv[argv.index("--head") + 1],
                    "base": argv[argv.index("--base") + 1],
                    "submissions": 0,
                }
                return subprocess.CompletedProcess(argv, 0, f"https://example.test/pull/{number}\n", "")
            if argv[0] == "ci-conductor" and argv[1] in ("ready", "submit"):
                number = int(argv[2])
                pr = self.prs[number]
                head = wt.head(self.repo, pr["branch"])
                pr["submissions"] += 1
                job = f"job-{number}-{pr['submissions']}"
                self.jobs[job] = {"pr": number, "head": head, "squash": None}
                return self._reply(
                    argv,
                    {"type": "queued", "job": job, "text": f"#{number} at {head[:9]} is queued."},
                )
            if argv[0] == "ci-conductor" and argv[1] == "job":
                return self._reply(argv, {"type": "data", "text": self._job_text(argv[2])})
            return subprocess.run(
                argv, cwd=str(cwd), capture_output=True, text=True, stdin=subprocess.DEVNULL
            )

    def _job_text(self, job_id: str) -> str:
        job = self.jobs[job_id]
        number, head = job["pr"], job["head"]
        current_base = wt.head(self.repo, self.prs[number]["base"])
        if job["squash"] is None or not wt.is_ancestor(self.repo, current_base, job["squash"]):
            job["squash"] = self._land(self.prs[number])
        return (
            f"prs: #{number}@{head[:9]}\nstarted 1  finished 2\n"
            f"verdict GREEN  failed gates: none\nmerge: #{number}->{job['squash']}; stopped=None"
        )

    def _land(self, pr: dict) -> str:
        base_sha = wt.head(self.repo, pr["base"])
        tmp = self.scratch / f"squash-{pr['branch'].replace('/', '-')}-{uuid.uuid4().hex[:6]}"
        try:
            tree = wt.squash_merge_tree(self.repo, base_sha, pr["branch"], tmp)
            sha = wt.commit_tree(self.repo, tree, base_sha, f"squash {pr['branch']}")
        finally:
            wt.remove_worktree(self.repo, tmp)
        return sha


def make_task(tid: str, *, deps=(), owns=None, acceptance: str | None = None) -> dict:
    owned = [f"src/{tid}.txt"] if owns is None else list(owns)
    acc = f"test -f {owned[0]}" if acceptance is None else acceptance
    return {
        "id": tid,
        "title": f"Task {tid}",
        "goal": f"Implement {tid}",
        "deps": list(deps),
        "owns": owned,
        "acceptance": acc,
    }


class TestCarbonBanAndRoleCascades(unittest.TestCase):
    """Verify the 2026-12-12 Gemini Carbon ban and strict per-role cascade isolation."""

    def test_gemini_carbon_is_banned_in_founder_cascade_catalog_and_parser(self) -> None:
        founder_models = [e["model"] for e in models.FOUNDER_CASCADE]
        self.assertEqual(founder_models, ["claude-opus-5-5", "gemini-4-neon-high"])
        for entry in models.FOUNDER_CASCADE:
            self.assertNotIn("carbon", entry["model"].lower())

        cat_text = json.dumps(providers.catalog()).lower()
        self.assertNotIn("carbon", cat_text)

        for spec in (
            "agy/gemini-4-carbon-high",
            "agy/gemini-4-carbon-medium",
            "claude/claude-opus-5-5,agy:GEMINI-4-CARBON-LOW",
        ):
            with self.assertRaises(ValueError) as ctx:
                models.parse_cascade(spec)
            self.assertIn(
                "gemini-4-carbon-* is banned by founder rule 2026-12-12; "
                "use gemini-4-neon-* or gemini-4-hydrogen-*",
                str(ctx.exception),
            )

    def test_role_availability_never_cross_contaminates_implement_and_review(self) -> None:
        clock = FakeClock()
        cd = models.ProviderCooldowns(clock=clock.monotonic, wall_clock=clock.time)
        state = {
            "config": {
                "profile": "balanced",
                "rigor": "high",
                "role_cascades": {
                    "implement": [{"provider": "glm", "model": "anthropic-local-inkling-2-mini"}],
                    "review": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
                    "security": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
                    "test-audit": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
                },
            },
            "accounts": {
                "glm": {"enabled": True, "status": "ok"},
                "agy": {"enabled": True, "status": "ok"},
                "claude": {"enabled": True, "status": "ok"},
                "simulator": {"enabled": True, "status": "ok"},
            },
        }
        cd.mark("agy/gemini-4-neon-medium", 600.0, exhausted=True, reason="quota reached", scope="lane")

        # Implement remains strictly available on its own role cascade.
        self.assertIsNone(models.blocked(state, cooldowns=cd, role="implement"))
        impl_choice = models.select(state, "implement", cooldowns=cd)
        self.assertEqual(
            (impl_choice.provider, impl_choice.model),
            ("glm", "anthropic-local-inkling-2-mini"),
        )

        # Review family is blocked and NEVER falls back to glm/implement or simulator.
        for role, stage in (
            ("review", "review-cascade"),
            ("security", "security"),
            ("review", "test-audit"),
        ):
            block = models.blocked(state, cooldowns=cd, role=role, stage=stage)
            self.assertIsNotNone(block)
            picked = models.select(state, role, stage=stage, cooldowns=cd)
            self.assertEqual((picked.provider, picked.model), ("agy", "gemini-4-neon-medium"))

        rev_status = models.review_family_status(state, cd)
        self.assertTrue(rev_status.configured)
        self.assertTrue(rev_status.all_exhausted)

    def test_agy_sign_in_failure_marks_reprobe_cooldown_and_auto_resumes_on_reprobe(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-signin-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        repo, run_dir = tmp / "repo", tmp / "run"
        run_dir.mkdir()
        wt.init_repo(repo)
        (repo / "README").write_text("base\n")
        wt.commit_all(repo, "base")

        state = protocol.initial_state(
            "r-signin", "now", name="signin", mode="existing", target=str(repo),
            max_sessions=2, lanes=1, tmux="",
        )
        state["config"]["rigor"] = "medium"
        state["config"]["role_cascades"] = {
            "implement": [{"provider": "glm", "model": "anthropic-local-inkling-2-mini"}],
            "review": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
        }
        state["accounts"] = {
            "glm": {"label": "GLM", "enabled": True, "status": "ok"},
            "agy": {"label": "AGY", "enabled": True, "status": "ok"},
        }
        state["plan"] = waves.compile_plan([make_task("T1")], 1)
        store = Store(run_dir / "run.db", state)
        self.addCleanup(store.close)
        sup = Supervisor(store, Hooks(), run_dir, repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)

        clock = FakeClock()
        sup.cooldowns = models.ProviderCooldowns(clock=clock.monotonic, wall_clock=clock.time)

        session = Session(
            sid="s-T1-review-1",
            task="T1",
            role="review",
            status_path=Path("/dev/null"),
            window=None,
            status={"exit_code": 1, "turns": 0},
        )
        ev = sup._maybe_cool_lane(
            "T1",
            models.Choice("agy", "gemini-4-neon-medium", "L"),
            session,
            "ERROR: agy authentication required: Please sign in to Google Antigravity (exit 1)",
        )
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertTrue(ev.auth_reprobe)
        self.assertEqual(ev.cooldown_seconds, exhaustion.AUTH_REPROBE_COOLDOWN_S)
        self.assertTrue(sup.cooldowns.cooling("agy"))
        self.assertTrue(sup.cooldowns.cooling("agy/gemini-4-neon-medium"))

        # Simulate failed account status from preflight/auth failure, then advance past 300s.
        acct = dict(store.read("/accounts/agy") or {})
        acct.update(status="failed", detail="Please sign in")
        store.commit("account.status", Changes().set("accounts", "agy", acct), {"provider": "agy"})
        self.assertIsNotNone(sup._review_blocked(store.snapshot()[1], store.read("/plan/tasks/T1")))

        clock.advance(exhaustion.AUTH_REPROBE_COOLDOWN_S + 5.0)
        with mock.patch.object(
            providers,
            "probe",
            return_value=providers.ProbeResult("ok", "signed in", ["gemini-4-neon-medium"]),
        ) as probe_mock:
            sup._reconcile_quota_pause()
        probe_mock.assert_called_once_with("agy")
        self.assertEqual(store.read("/accounts/agy/status"), "ok")
        self.assertIsNone(sup._review_blocked(store.snapshot()[1], store.read("/plan/tasks/T1")))


class ScriptedSupervisor(Supervisor):
    """Supervisor subclass that records stage dispatches and writes deterministic owned files."""

    def __init__(self, *args, on_stage=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.stage_calls: list[tuple[str, str]] = []
        self._call_lock = threading.Lock()
        self._on_stage = on_stage

    def _agent_stage_with_choice(
        self, task, stage, worktree, findings, *, state, choice, discard=True, delta_from=None
    ):
        tid = task["id"]
        attempt = int(task.get("attempts") or 0)
        with self._call_lock:
            self.stage_calls.append((tid, stage.name))
        if self._on_stage is not None:
            custom = self._on_stage(self, task, stage, worktree, choice)
            if custom is not None:
                return custom
        if stage.role == "implement":
            owns = task.get("owns") or [f"src/{tid}.txt"]
            rel = owns[0]
            target = worktree / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"{tid} built on {choice.provider}/{choice.model} attempt {attempt + 1}\n")
            sha = wt.commit_all(worktree, f"{tid}: implement attempt {attempt + 1}") or wt.head(worktree, "HEAD")
            self._task_update(tid, commit=sha)
            if sha:
                self.tracking.record_commit(tid, sha)
            return True, "implemented", choice.model
        return True, "verified", choice.model


class ImplementAheadFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-ahead-"))
        self.repo = self.tmp / "repo"
        self.run_dir = self.tmp / "run"
        self.run_dir.mkdir()
        wt.init_repo(self.repo)
        (self.repo / "README.md").write_text("# Test repo\n")
        wt.commit_all(self.repo, "initial commit")
        self.clock = FakeClock()
        self.sups: list[Supervisor] = []
        self.stores: list[Store] = []

    def tearDown(self) -> None:
        for sup in reversed(self.sups):
            if sup._stopping is None:
                sup.stop("kill")
                wait_for(lambda s=sup: not (s._scheduler and s._scheduler.is_alive()), 5.0)
            sup.tmux.kill_server()
            try:
                sup.tracking.close()
            except Exception:
                pass
        for st in reversed(self.stores):
            try:
                st.close()
            except Exception:
                pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    def build_run(
        self,
        tasks: list[dict],
        *,
        rigor_level: str = "medium",
        max_sessions: int = 2,
        implement_ahead: bool = True,
        on_stage=None,
    ) -> tuple[ScriptedSupervisor, Store, Hooks, FakeCI]:
        run_id = f"r-{uuid.uuid4().hex[:8]}"
        state = protocol.initial_state(
            run_id, "now", name="ahead-test", mode="existing", target=str(self.repo),
            max_sessions=max_sessions, lanes=1, tmux="",
        )
        state["run"]["phase"] = "execute"
        state["config"]["rigor"] = rigor_level
        state["config"]["implement_ahead"] = implement_ahead
        state["config"]["role_cascades"] = {
            "implement": [{"provider": "glm", "model": "anthropic-local-inkling-2-mini"}],
            "review": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
            "security": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
            "test-audit": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
            "methodology-audit": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
            "dry-run": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
        }
        state["accounts"] = {
            "glm": {"label": "GLM", "enabled": True, "status": "ok"},
            "agy": {"label": "AGY", "enabled": True, "status": "ok"},
            "simulator": {"label": "Simulator", "enabled": True, "status": "ok"},
        }
        state["plan"] = waves.compile_plan(tasks, 1)
        store = Store(self.run_dir / "run.db", state)
        self.stores.append(store)
        hooks = Hooks()
        ci = FakeCI(self.repo, self.tmp / "ci-scratch")
        sup = ScriptedSupervisor(
            store, hooks, self.run_dir, self.repo,
            use_tmux=False, ci_adapter=ci.adapter, on_stage=on_stage,
        )
        sup.cooldowns = models.ProviderCooldowns(
            clock=self.clock.monotonic, wall_clock=self.clock.time
        )
        self.sups.append(sup)
        return sup, store, hooks, ci

    def start_scheduler(self, sup: Supervisor) -> None:
        sup._scheduler = threading.Thread(target=sup._schedule, name="test-sched", daemon=True)
        sup._scheduler.start()


class TestImplementAheadCases(ImplementAheadFixture):
    """Mandatory 8-case validation matrix plus observability checks."""

    def test_case1_review_exhausted_parks_awaiting_review_holds_lease_and_frees_slots(self) -> None:
        # max_sessions=1 and model_slots cap=1 prove a parked awaiting_review task holds 0 sessions and 0 model slots.
        held_during_implement: dict[str, int] = {}

        def observe_slot(inner_sup, task_doc, stage, _wt, _choice):
            if stage.role == "implement":
                snap = inner_sup.model_slots.snapshot()
                held_during_implement[task_doc["id"]] = snap["anthropic-local-inkling-2-mini"]["held"]
            return None

        sup, store, _hooks, _ci = self.build_run(
            [make_task("T1"), make_task("T2")],
            rigor_level="medium",
            max_sessions=1,
            on_stage=observe_slot,
        )
        sup.model_slots = model_slots.ModelSlotPool(
            slots_dir=self.tmp / "model-slots",
            caps_override={"anthropic-local-inkling-2-mini": 1},
        )
        sup.cooldowns.mark(
            "agy/gemini-4-neon-medium", 1800.0, exhausted=True, reason="quota reached", scope="lane"
        )
        self.start_scheduler(sup)

        self.assertTrue(
            wait_for(
                lambda: store.read("/plan/tasks/T1/status") == "awaiting_review"
                and store.read("/plan/tasks/T2/status") == "awaiting_review",
                15.0,
            ),
            f"tasks did not both park in awaiting_review: {store.read('/plan/tasks')}",
        )

        for tid in ("T1", "T2"):
            doc = store.read(f"/plan/tasks/{tid}")
            self.assertEqual(doc["status"], "awaiting_review")
            self.assertEqual(doc["stages"]["implement"]["status"], "passed")
            self.assertEqual(doc["stages"]["acceptance"]["status"], "passed")
            self.assertTrue(doc.get("awaiting_review_commit"))
            self.assertEqual(len(doc["awaiting_review_commit"]), 40)
            self.assertTrue(doc.get("awaiting_review_since", "").endswith("Z"))
            wt_path = self.run_dir / "worktrees" / tid
            self.assertTrue((wt_path / ".git").exists())
            self.assertEqual(wt.head(wt_path, "HEAD"), doc["awaiting_review_commit"])

        # Each task acquired the 1 model slot while running implement, and holds 0 while parked.
        self.assertEqual(held_during_implement, {"T1": 1, "T2": 1})
        self.assertEqual([t for t, th in sup._running.items() if th.is_alive()], [])
        self.assertEqual(
            sup.model_slots.snapshot()["anthropic-local-inkling-2-mini"]["held"],
            0,
        )
        self.assertIsNone(store.read("/run/quota_pause"))

        # Both owns leases remain live in fleet.db.
        live_leases = {
            row["task_id"]
            for row in sup.tracking.fleet()["leases"]
            if row["released_at"] is None
        }
        self.assertEqual(live_leases, {"T1", "T2"})

    def test_case2_overlapping_owns_waits_while_non_overlapping_tasks_implement_ahead(self) -> None:
        sup, store, _hooks, _ci = self.build_run(
            [
                make_task("T1", owns=["src/shared.txt"]),
                make_task("T_overlap", owns=["src/shared.txt"]),
                make_task("T_free", owns=["src/free.txt"]),
            ],
            rigor_level="medium",
            max_sessions=2,
        )
        sup.cooldowns.mark(
            "agy/gemini-4-neon-medium", 1800.0, exhausted=True, reason="Please sign in", scope="lane"
        )
        # Admit T1 first so T1 acquires src/shared.txt and parks in awaiting_review.
        sup._admit()
        self.assertTrue(
            wait_for(
                lambda: store.read("/plan/tasks/T1/status") == "awaiting_review"
                and store.read("/plan/tasks/T_free/status") == "awaiting_review",
                15.0,
            ),
        )
        # T_overlap shares src/shared.txt with parked T1, so it must wait and run 0 stages.
        time.sleep(0.2)
        sup._admit()
        self.assertEqual(store.read("/plan/tasks/T_overlap/status"), "ready")
        self.assertNotIn(("T_overlap", "implement"), sup.stage_calls)

    def test_case3_dependent_task_stays_blocked_while_parent_awaits_review(self) -> None:
        sup, store, hooks, _ci = self.build_run(
            [
                make_task("T_parent", owns=["src/parent.txt"]),
                make_task("T_child", deps=["T_parent"], owns=["src/child.txt"]),
            ],
            rigor_level="medium",
            max_sessions=2,
        )
        sup.cooldowns.mark(
            "agy/gemini-4-neon-medium", 1800.0, exhausted=True, reason="quota reached", scope="lane"
        )
        self.start_scheduler(sup)
        self.assertTrue(
            wait_for(lambda: store.read("/plan/tasks/T_parent/status") == "awaiting_review", 15.0)
        )
        time.sleep(0.2)
        self.assertEqual(store.read("/plan/tasks/T_child/status"), "blocked")
        self.assertNotIn(("T_child", "implement"), sup.stage_calls)

        # Once review becomes usable, T_parent reviews and merges, which unblocks T_child.
        sup.cooldowns.clear(["agy/gemini-4-neon-medium"])
        sup.wake()
        self.assertTrue(hooks.merged_event.wait(20.0))
        self.assertEqual(store.read("/plan/tasks/T_parent/status"), "merged")
        self.assertEqual(store.read("/plan/tasks/T_child/status"), "merged")

    def test_case4_review_recovery_prioritizes_awaiting_review_and_skips_implement_and_acceptance(self) -> None:
        acceptance_runs: list[str] = []
        orig_acc = ScriptedSupervisor._run_acceptance_command

        def tracked_acc(inner_sup, task_doc, worktree):
            acceptance_runs.append(task_doc["id"])
            return orig_acc(inner_sup, task_doc, worktree)

        sup, store, hooks, _ci = self.build_run(
            [make_task("T1"), make_task("T2")],
            rigor_level="medium",
            max_sessions=1,
        )
        sup.cooldowns.mark(
            "agy/gemini-4-neon-medium", 1800.0, exhausted=True, reason="429 quota", scope="lane"
        )
        with mock.patch.object(ScriptedSupervisor, "_run_acceptance_command", tracked_acc):
            self.start_scheduler(sup)
            self.assertTrue(
                wait_for(
                    lambda: store.read("/plan/tasks/T1/status") == "awaiting_review"
                    and store.read("/plan/tasks/T2/status") == "awaiting_review",
                    15.0,
                )
            )
            parked_t1 = store.read("/plan/tasks/T1/awaiting_review_commit")
            parked_t2 = store.read("/plan/tasks/T2/awaiting_review_commit")
            self.assertEqual(acceptance_runs.count("T1"), 1)
            self.assertEqual(acceptance_runs.count("T2"), 1)

            # Inject a brand-new ready task T3 while max_sessions=1, then unblock review.
            # T1 and T2 (awaiting_review) must dispatch before T3 (ready) starts implement!
            plan = store.read("/plan")
            t3_doc = waves.compile_plan([make_task("T3")], 1)["tasks"]["T3"]
            plan["tasks"]["T3"] = t3_doc
            plan["order"].append("T3")
            plan["waves"][0].append("T3")
            store.commit("plan.updated", Changes().set("plan", plan), {})

            review_commits_seen: dict[str, str] = {}

            def record_review_sha(inner_sup, task_doc, stage, worktree, choice):
                if stage.role == "review":
                    review_commits_seen[task_doc["id"]] = wt.head(worktree, "HEAD") or ""
                return None

            sup._on_stage = record_review_sha
            sup.stage_calls.clear()
            sup.cooldowns.clear(["agy/gemini-4-neon-medium"])
            sup.wake()

            self.assertTrue(hooks.merged_event.wait(25.0))

        # Verify T1 and T2 ran review BEFORE T3 started implement, and neither re-ran implement or acceptance.
        first_t3_idx = sup.stage_calls.index(("T3", "implement"))
        t1_rev_idx = sup.stage_calls.index(("T1", "review-cascade"))
        t2_rev_idx = sup.stage_calls.index(("T2", "review-cascade"))
        self.assertLess(t1_rev_idx, first_t3_idx)
        self.assertLess(t2_rev_idx, first_t3_idx)
        self.assertNotIn(("T1", "implement"), sup.stage_calls)
        self.assertNotIn(("T2", "implement"), sup.stage_calls)
        self.assertEqual(acceptance_runs.count("T1"), 1)
        self.assertEqual(acceptance_runs.count("T2"), 1)
        self.assertEqual(review_commits_seen["T1"], parked_t1)
        self.assertEqual(review_commits_seen["T2"], parked_t2)

    def test_case4b_head_moved_or_branch_lost_safely_reruns_acceptance_or_implement(self) -> None:
        acceptance_runs: list[str] = []
        orig_acc = ScriptedSupervisor._run_acceptance_command

        def tracked_acc(inner_sup, task_doc, worktree):
            acceptance_runs.append(task_doc["id"])
            return orig_acc(inner_sup, task_doc, worktree)

        sup, store, hooks, _ci = self.build_run(
            [make_task("T_moved"), make_task("T_lost")],
            rigor_level="medium",
            max_sessions=2,
        )
        sup.cooldowns.mark(
            "agy/gemini-4-neon-medium", 1800.0, exhausted=True, reason="quota", scope="lane"
        )
        with mock.patch.object(ScriptedSupervisor, "_run_acceptance_command", tracked_acc):
            sup._admit()
            self.assertTrue(
                wait_for(
                    lambda: store.read("/plan/tasks/T_moved/status") == "awaiting_review"
                    and store.read("/plan/tasks/T_lost/status") == "awaiting_review",
                    15.0,
                )
            )
            # 1) Advance T_moved's worktree HEAD manually -> must re-run acceptance (not implement).
            wt_moved = self.run_dir / "worktrees" / "T_moved"
            (wt_moved / "src" / "T_moved.txt").write_text("manual head edit\n")
            moved_sha = wt.commit_all(wt_moved, "T_moved manual commit")
            sup.tracking.record_commit("T_moved", moved_sha)

            # 2) Remove T_lost's worktree, delete jbi/T_lost + parked refs, and prune dangling objects
            # so the branch and commit are genuinely lost -> must re-run implement + acceptance.
            wt_lost = self.run_dir / "worktrees" / "T_lost"
            sup.tracking.release("T_lost", reason="abandon", abandon=True, repository=self.repo)
            wt.remove_worktree(self.repo, wt_lost)
            wt.git(self.repo, "branch", "-D", "jbi/T_lost", check=False)
            for ref in wt.git(
                self.repo, "for-each-ref", "--format=%(refname)", "refs/heads/jbi-parked/", check=False
            ).splitlines():
                if ref.removeprefix("refs/heads/jbi-parked/").startswith("T_lost-"):
                    wt.git(self.repo, "update-ref", "-d", ref.strip(), check=False)
            wt.git(self.repo, "reflog", "expire", "--expire=now", "--all", check=False)
            wt.git(self.repo, "gc", "--prune=now", "-q", check=False)

            sup.stage_calls.clear()
            acceptance_runs.clear()
            sup.cooldowns.clear(["agy/gemini-4-neon-medium"])
            self.start_scheduler(sup)
            self.assertTrue(hooks.merged_event.wait(25.0))

        self.assertNotIn(("T_moved", "implement"), sup.stage_calls)
        self.assertIn("T_moved", acceptance_runs)
        self.assertIn(("T_lost", "implement"), sup.stage_calls)
        self.assertIn("T_lost", acceptance_runs)

    def test_case5_daemon_standdown_and_restart_preserve_awaiting_review_and_resume_cleanly(self) -> None:
        sup1, store, _hooks1, ci = self.build_run(
            [make_task("T1"), make_task("T_overlap", owns=["src/T1.txt"])],
            rigor_level="medium",
            max_sessions=2,
        )
        sup1.cooldowns.mark(
            "agy/gemini-4-neon-medium", 1800.0, exhausted=True, reason="quota", scope="lane"
        )
        sup1._admit()
        self.assertTrue(
            wait_for(lambda: store.read("/plan/tasks/T1/status") == "awaiting_review", 15.0)
        )
        parked_sha = store.read("/plan/tasks/T1/awaiting_review_commit")

        # Stand down sup1 cleanly, then run cli.prepare_resume(store) as `jbi resume` does.
        sup1.stop("standdown")
        self.assertTrue(_hooks1.stopped_event.wait(10.0))
        sup1.tracking.close()

        cli.prepare_resume(store, offline=False)
        self.assertEqual(store.read("/plan/tasks/T1/status"), "awaiting_review")
        self.assertEqual(store.read("/plan/tasks/T1/awaiting_review_commit"), parked_sha)

        # Re-instantiate Supervisor on the same Store + Tracking (fleet.db).
        hooks2 = Hooks()
        tracking2 = Tracking(self.run_dir / "fleet.db")
        sup2 = ScriptedSupervisor(
            store, hooks2, self.run_dir, self.repo,
            use_tmux=False, ci_adapter=ci.adapter, tracking=tracking2,
        )
        sup2.cooldowns = models.ProviderCooldowns(
            clock=self.clock.monotonic, wall_clock=self.clock.time
        )
        self.sups.append(sup2)

        # Verify T1 still holds its live lease before review runs.
        live_before = [
            r["task_id"] for r in tracking2.fleet()["leases"] if r["released_at"] is None
        ]
        self.assertIn("T1", live_before)

        # Review is now available on sup2: T1 reviews without re-running implement, merges, then T_overlap runs and merges!
        self.start_scheduler(sup2)
        self.assertTrue(hooks2.merged_event.wait(25.0))
        self.assertNotIn(("T1", "implement"), sup2.stage_calls)
        self.assertIn(("T1", "review-cascade"), sup2.stage_calls)
        self.assertIn(("T_overlap", "implement"), sup2.stage_calls)
        self.assertEqual(store.read("/plan/tasks/T1/status"), "merged")
        self.assertEqual(store.read("/plan/tasks/T_overlap/status"), "merged")

    def test_case6_implement_ahead_false_via_run_configure_restores_legacy_pause_all(self) -> None:
        sup, store, _hooks, _ci = self.build_run(
            [make_task("T1")],
            rigor_level="medium",
            max_sessions=2,
            implement_ahead=True,
        )
        eng = engine_mod.Engine(store, simulator.offline_completer())
        eng.runtime = sup

        # Default is True.
        self.assertTrue(store.read("/config/implement_ahead"))

        # Toggle implement_ahead=False via run.configure while review is exhausted.
        sup.cooldowns.mark(
            "agy/gemini-4-neon-medium", 1800.0, exhausted=True, reason="quota", scope="lane"
        )
        reply = eng.submit({"id": "c1", "type": "run.configure", "payload": {"implement_ahead": False}})
        self.assertTrue(reply["accepted"], reply)
        self.assertFalse(store.read("/config/implement_ahead"))

        sup._admit()
        time.sleep(0.2)
        qp = store.read("/run/quota_pause")
        self.assertIsInstance(qp, dict)
        self.assertTrue(qp["paused"])
        self.assertEqual(store.read("/plan/tasks/T1/status"), "ready")
        self.assertEqual(sup.stage_calls, [])

        # Re-enabling implement_ahead=True clears quota_pause and lets T1 implement ahead!
        reply2 = eng.submit({"id": "c2", "type": "run.configure", "payload": {"implement_ahead": True}})
        self.assertTrue(reply2["accepted"], reply2)
        self.assertIsNone(store.read("/run/quota_pause"))
        sup._admit()
        self.assertTrue(
            wait_for(lambda: store.read("/plan/tasks/T1/status") == "awaiting_review", 15.0)
        )

    def test_case7_implement_exhausted_and_review_usable_drains_awaiting_review_without_new_implement(self) -> None:
        sup, store, _hooks, _ci = self.build_run(
            [make_task("T1"), make_task("T2")],
            rigor_level="medium",
            max_sessions=1,
        )
        # Step 1: park T1 in awaiting_review while T2 has not yet been admitted.
        sup.cooldowns.mark(
            "agy/gemini-4-neon-medium", 1800.0, exhausted=True, reason="review quota", scope="lane"
        )
        sup._admit()
        self.assertTrue(
            wait_for(lambda: store.read("/plan/tasks/T1/status") == "awaiting_review", 15.0)
        )
        self.assertEqual(store.read("/plan/tasks/T2/status"), "ready")

        # Step 2: exhaust implement, unblock review, allow 2 sessions so T1 and T2 are evaluated together.
        # T1 drains through review & merges; T2 starts NO implement and parks in waiting-model.
        store.commit("run.config", Changes().set("config", "max_sessions", 2), {})
        sup.stage_calls.clear()
        sup.cooldowns.clear(["agy/gemini-4-neon-medium"])
        sup.cooldowns.mark(
            "glm/anthropic-local-inkling-2-mini", 3600.0, exhausted=True, reason="implement quota", scope="lane"
        )
        self.start_scheduler(sup)
        self.assertTrue(
            wait_for(lambda: store.read("/plan/tasks/T1/status") == "merged", 15.0)
        )
        self.assertTrue(
            wait_for(lambda: store.read("/plan/tasks/T2/status") == "waiting-model", 10.0)
        )
        self.assertNotIn(("T2", "implement"), sup.stage_calls)
        # Once T1 finished draining and T2 needs implement (which is exhausted), quota_pause engages cleanly.
        self.assertTrue(wait_for(lambda: bool((store.read("/run/quota_pause") or {}).get("paused")), 5.0))

    def test_case8_both_exhausted_pauses_cleanly_until_earliest_reset(self) -> None:
        sup, store, _hooks, _ci = self.build_run(
            [make_task("T1"), make_task("T2")],
            rigor_level="medium",
            max_sessions=2,
        )
        # First park T1 in awaiting_review while T2 stays ready.
        sup.cooldowns.mark(
            "agy/gemini-4-neon-medium", 900.0, exhausted=True, reason="review quota", scope="lane"
        )
        # Exhaust implement with a longer reset (3600s) before admitting.
        sup.cooldowns.mark(
            "glm/anthropic-local-inkling-2-mini", 3600.0, exhausted=True, reason="implement quota", scope="lane"
        )
        sup._admit()
        qp = store.read("/run/quota_pause")
        self.assertIsInstance(qp, dict)
        self.assertTrue(qp["paused"])
        self.assertAlmostEqual(qp["resume_at_epoch"], self.clock.wall + 900.0, delta=2.0)
        self.assertEqual(sup.stage_calls, [])

        # Advancing past 3600s refreshes both cascades and clears quota_pause.
        self.clock.advance(3605.0)
        self.start_scheduler(sup)
        self.assertTrue(
            wait_for(
                lambda: store.read("/plan/tasks/T1/status") == "merged"
                and store.read("/plan/tasks/T2/status") == "merged",
                20.0,
            )
        )
        self.assertIsNone(store.read("/run/quota_pause"))

    def test_cli_summary_and_blockers_render_awaiting_review_and_split_cascade_status(self) -> None:
        sup, store, _hooks, _ci = self.build_run(
            [make_task("T1"), make_task("T2"), make_task("T3", deps=["T1", "T2"])],
            rigor_level="medium",
            max_sessions=2,
        )
        sup.cooldowns.mark(
            "agy/gemini-4-neon-medium", 1200.0, exhausted=True, reason="Please sign in", scope="lane"
        )
        self.start_scheduler(sup)
        self.assertTrue(
            wait_for(
                lambda: store.read("/plan/tasks/T1/status") == "awaiting_review"
                and store.read("/plan/tasks/T2/status") == "awaiting_review",
                15.0,
            )
        )
        envelope = {
            "state": store.snapshot()[1],
            "info": {
                "cooldowns": sup.cooldowns.lanes(),
                "exhausted": sup.cooldowns.snapshot(),
                "quota_pause": store.read("/run/quota_pause"),
            },
        }
        summary_data = inspect_cli.build_summary(envelope)
        summary_text = inspect_cli.format_summary(summary_data)
        self.assertIn("Awaiting review (2): T1, T2", summary_text)
        self.assertIn(
            "[implement active: glm/anthropic-local-inkling-2-mini, review: cooling/awaiting]",
            summary_text,
        )

        blockers_data = inspect_cli.build_blockers(envelope, sup.tracking.fleet())
        blockers_text = inspect_cli.format_blockers(blockers_data)
        self.assertIn("Cooling / exhausted lanes:", blockers_text)
        self.assertIn("Awaiting review (2):", blockers_text)
        self.assertIn("T1: commit=", blockers_text)
        self.assertIn("T2: commit=", blockers_text)


class TestSimulatorImplementAheadE2E(unittest.TestCase):
    """End-to-end simulator DAG test: 3 independent tasks implement ahead, park, review, merge, then dependent task merges."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-sim-e2e-"))
        self.repo = self.tmp / "repo"
        self.run_dir = self.tmp / "run"
        self.run_dir.mkdir()
        wt.init_repo(self.repo)
        (self.repo / "README.md").write_text("# Simulator E2E\n")
        wt.commit_all(self.repo, "base commit")
        self._old_slow = os.environ.get("JBI_SIM_SLOW")
        os.environ["JBI_SIM_SLOW"] = "0.01"

    def tearDown(self) -> None:
        if self._old_slow is None:
            os.environ.pop("JBI_SIM_SLOW", None)
        else:
            os.environ["JBI_SIM_SLOW"] = self._old_slow
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_three_independent_tasks_implement_ahead_on_simulator_then_review_and_unblock_dependent(self) -> None:
        tasks = [
            make_task("T1", owns=["src/T1.txt"], acceptance="test -f src/T1.txt"),
            make_task("T2", owns=["src/T2.txt"], acceptance="test -f src/T2.txt"),
            make_task("T3", owns=["src/T3.txt"], acceptance="test -f src/T3.txt"),
            make_task(
                "T4",
                deps=["T1", "T2", "T3"],
                owns=["src/T4.txt"],
                acceptance="test -f src/T1.txt && test -f src/T2.txt && test -f src/T3.txt && test -f src/T4.txt",
            ),
        ]
        state = protocol.initial_state(
            "r-sim-ahead-e2e", "now", name="sim-ahead-e2e", mode="existing", target=str(self.repo),
            max_sessions=2, lanes=1, tmux="",
        )
        state["run"]["phase"] = "execute"
        state["config"]["rigor"] = "high"
        state["config"]["implement_ahead"] = True
        state["config"]["role_cascades"] = {
            "implement": [{"provider": "simulator", "model": "sim-s"}],
            "review": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
            "security": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
            "test-audit": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
        }
        state["accounts"] = {
            "simulator": {"label": "Simulator", "enabled": True, "status": "ok"},
            "agy": {"label": "AGY", "enabled": True, "status": "ok"},
        }
        state["plan"] = waves.compile_plan(tasks, 1)
        store = Store(self.run_dir / "run.db", state)
        self.addCleanup(store.close)
        hooks = Hooks()
        ci = FakeCI(self.repo, self.tmp / "ci-scratch")
        sup = Supervisor(store, hooks, self.run_dir, self.repo, use_tmux=False, ci_adapter=ci.adapter)
        self.addCleanup(sup.tracking.close)
        self.addCleanup(lambda: sup.stop("kill"))

        base_head = wt.head(self.repo, "main")
        sup.cooldowns.mark(
            "agy/gemini-4-neon-medium", 1800.0, exhausted=True, reason="Please sign in", scope="lane"
        )
        with mock.patch.object(Supervisor, "_preflight_models", lambda _self: None):
            sup.start_execution()

        # Phase 1: T1, T2, T3 implement ahead (with max_sessions=2, proving slot freeing) and park in awaiting_review.
        self.assertTrue(
            wait_for(
                lambda: all(
                    store.read(f"/plan/tasks/{t}/status") == "awaiting_review"
                    for t in ("T1", "T2", "T3")
                ),
                30.0,
            ),
            f"expected T1..T3 in awaiting_review, got: {store.read('/plan/tasks')}",
        )
        self.assertEqual(store.read("/plan/tasks/T4/status"), "blocked")
        self.assertEqual(wt.head(self.repo, "main"), base_head, "main must not advance while review is cooling")

        parked_shas = {
            t: store.read(f"/plan/tasks/{t}/awaiting_review_commit")
            for t in ("T1", "T2", "T3")
        }
        for t, sha in parked_shas.items():
            self.assertTrue(sha and len(sha) == 40)

        phase1_env = {
            "state": store.snapshot()[1],
            "info": {
                "cooldowns": sup.cooldowns.lanes(),
                "exhausted": sup.cooldowns.snapshot(),
                "quota_pause": store.read("/run/quota_pause"),
            },
        }
        phase1_summary = inspect_cli.format_summary(inspect_cli.build_summary(phase1_env))
        phase1_blockers = inspect_cli.format_blockers(
            inspect_cli.build_blockers(phase1_env, sup.tracking.fleet())
        )
        self.assertIn("Awaiting review (3): T1, T2, T3", phase1_summary)
        self.assertIn("[implement active: simulator/sim-s, review: cooling/awaiting]", phase1_summary)
        self.assertIn("Awaiting review (3):", phase1_blockers)
        if os.environ.get("JBI_PRINT_E2E"):
            print("\n--- SIMULATOR E2E PHASE 1 SUMMARY ---\n" + phase1_summary, flush=True)
            print("--- SIMULATOR E2E PHASE 1 BLOCKERS ---\n" + phase1_blockers, flush=True)

        # Phase 2: Review model comes online (switch review-family cascades to simulator/sim-l).
        updated_roles = {
            "implement": [{"provider": "simulator", "model": "sim-s"}],
            "review": [{"provider": "simulator", "model": "sim-l"}],
            "security": [{"provider": "simulator", "model": "sim-l"}],
            "test-audit": [{"provider": "simulator", "model": "sim-l"}],
        }
        store.commit("model.set", Changes().set("config", "role_cascades", updated_roles), {})
        sup.on_cascade_updated([{"provider": "simulator", "model": "sim-l"}], clear_cooldowns=True)

        self.assertTrue(
            hooks.merged_event.wait(45.0),
            f"DAG did not finish merging: {store.read('/plan/tasks')}",
        )
        for t in ("T1", "T2", "T3", "T4"):
            doc = store.read(f"/plan/tasks/{t}")
            self.assertEqual(doc["status"], "merged")
            self.assertEqual(doc["attempts"], 0)
            self.assertIn(f"{t} attempt 1", wt.git(self.repo, "show", f"main:src/{t}.txt"))
            # Simulator ran implement exactly once per task (no s-<t>-implement-2 session exists).
            self.assertIsNotNone(store.read(f"/sessions/s-{t}-implement-1"))
            self.assertIsNone(store.read(f"/sessions/s-{t}-implement-2"))
        phase2_summary = inspect_cli.format_summary(
            inspect_cli.build_summary({
                "state": store.snapshot()[1],
                "info": {
                    "cooldowns": sup.cooldowns.lanes(),
                    "exhausted": sup.cooldowns.snapshot(),
                    "quota_pause": store.read("/run/quota_pause"),
                },
            })
        )
        self.assertIn("4/4 (100%)", phase2_summary)
        if os.environ.get("JBI_PRINT_E2E"):
            print("--- SIMULATOR E2E PHASE 2 SUMMARY ---\n" + phase2_summary, flush=True)


if __name__ == "__main__":
    unittest.main()
