"""Where the stop for a person meets the waits, the retry lease and the skip of a task (join of 2026-12-31)."""
from __future__ import annotations

import sys
import threading
import unittest
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import models, peer_coordination, rigor, supervisor, worktrees as wt
from tests.test_fresh_brief import FreshBrief
from tests.test_needs_human import KEY, LINE, OTHER, Base
from tests.test_runtime import task


class Join(Base):
    def other_thread_can_lock(self, sup):
        got = []
        thread = threading.Thread(target=lambda: got.append(sup._lock.acquire(blocking=False)) or got[0] and sup._lock.release())
        thread.start()
        thread.join()
        return got[0]

    # ---- the pause and the lock

    def test_a_pause_reads_the_park_and_writes_under_one_lock(self):
        sup = self.start(needs_env=[KEY])
        sup._task_update("a", status="paused", paused_by="needs-input", hold=f"needs env: {KEY}")
        seen = []
        for name in ("_waits_for_input", "_task_update", "_sync_input_request"):
            real = getattr(sup, name)
            setattr(sup, name, lambda *a, _n=name, _r=real, **k: seen.append((_n, self.other_thread_can_lock(sup))) or _r(*a, **k))
        self.send("task.pause", task="a", sender="agent6", reason="later")
        self.assertEqual({n for n, _ in seen}, {"_waits_for_input", "_task_update", "_sync_input_request"})
        self.assertEqual([n for n, free in seen if free and n != "_waits_for_input"], [])
        self.assertIn(("_waits_for_input", False), seen)
        doc = self.doc()
        self.assertEqual((doc["paused_by"], doc["pause_record"]["sender"], doc["needs_input"]["acts"]), ("user", "agent6", []))
        self.assertEqual(len(self.requests()), 1)

    def test_pauses_and_parks_at_the_same_time_end(self):
        """No deadlock: a command thread and a task thread take the locks in one order."""
        sup = self.start(needs_env=[KEY])
        errors = []

        def many(act):
            try:
                for _ in range(25):
                    act()
            except Exception as error:
                errors.append(repr(error))
        threads = [threading.Thread(target=many, args=(act,), daemon=True) for act in (
            lambda: sup.control("a", "pause", sender="agent6"), lambda: sup._needs_env_preflight("a", self.doc()),
            lambda: sup._sync_input_request("a"), lambda: self.store.log("task", "x", task="a"))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(([t.is_alive() for t in threads], errors), ([False] * 4, []))
        self.assertEqual((self.status("a"), self.doc()["paused_by"], len(self.requests())), ("paused", "user", 1))

    # ---- a skip

    def test_a_skip_during_the_stage_stays_when_the_result_asks_for_a_person(self):
        sup = self.start((False, LINE), needs_env=[OTHER], spec_details=[f"It reads {KEY}."])
        sup._task_update("a", input_confirmed=[OTHER])
        stage = sup._run_stage

        def skipped(*args):
            result = stage(*args)
            self.send("task.skip", task="a")
            return result
        sup._run_stage = skipped
        sup._run_task("a")
        self.assertEqual((self.status("a"), self.requests()), ("skipped", {}))
        self.assertEqual(self.doc()["needs_env"], [OTHER, KEY])         # a later retry asks before it starts
        self.send("task.retry", task="a")
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual((self.status("a"), self.doc()["paused_by"], len(self.requests())), ("paused", "needs-input", 1))

    def test_a_name_that_is_asked_again_as_the_task_is_skipped_is_open_again(self):
        sup = self.start(needs_env=[KEY])
        sup._task_update("a", input_confirmed=[KEY, OTHER])
        sup.control("a", "skip")
        self.assertTrue(sup._park_for_input("a", asked=[KEY]))
        self.assertEqual((self.status("a"), self.doc()["input_confirmed"]), ("skipped", [OTHER]))

    def test_a_park_from_an_old_plan_does_not_touch_an_ended_task(self):
        sup = self.start(needs_env=[KEY])
        old = self.store.read("/plan")
        for state in ("skipped", "merged"):
            sup._task_update("a", status=state)
            sup._reconcile_needs_env(old)
            self.assertEqual((self.status("a"), self.requests()), (state, {}))

    def old_release(self, action):
        sup = self.start(needs_env=[KEY])
        sup._needs_env_preflight("a", self.doc())
        sup._task_update("a", input_confirmed=[KEY])
        old = self.store.read("/plan")
        sup.control("a", action)
        sup._reconcile_needs_env(old)
        return self.status("a")

    def test_a_release_from_an_old_plan_does_not_undo_a_pause(self):
        self.assertEqual((self.old_release("pause"), self.doc()["paused_by"]), ("paused", "user"))

    def test_a_release_from_an_old_plan_does_not_undo_a_skip(self):
        self.assertEqual(self.old_release("skip"), "skipped")

    def test_an_answer_after_the_read_of_the_plan_leaves_the_task_free(self):
        sup = self.start(needs_env=[KEY])
        old = self.doc()
        sup._task_update("a", input_confirmed=[KEY])
        self.assertTrue(sup._needs_env_preflight("a", old))
        self.assertEqual((self.status("a"), self.requests()), ("ready", {}))

    def test_a_skip_blocks_its_dependents_under_the_lock(self):
        sup = self.start(more=[task("b", deps=["a"])])
        real, free = sup._block_dependents, []
        sup._block_dependents = lambda tid: free.append(self.other_thread_can_lock(sup)) or real(tid)
        self.send("task.skip", task="a")
        self.assertEqual((free, self.status("b")), ([False], "blocked"))

    # ---- a fault and a retry claim

    def test_a_fault_of_a_parked_task_keeps_the_park(self):
        sup = self.start(needs_env=[KEY])
        sup._needs_env_preflight("a", self.doc())
        for faults in (0, rigor.INFRA_FAULT_LIMIT):
            sup._task_update("a", infra_faults=faults)
            sup._defer_infra_fault("a", None, "implement", "provider error or no receipt", "x")
            self.assertEqual((self.status("a"), self.doc()["paused_by"]), ("paused", "needs-input"))
            self.assertIsNone(self.doc().get("retry_keeps_files"))
            self.assertEqual([q["kind"] for q in self.requests().values()], ["needs-input"])

    def test_a_task_that_parks_in_its_short_retry_gives_its_files_back(self):
        sup = self.start()
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        sup._task_lease("a", tree)
        live = lambda: [r for r in sup.tracking.fleet()["leases"] if r["released_at"] is None]
        with mock.patch.object(rigor, "infra_retry_delay", return_value=30):
            sup._defer_infra_fault("a", None, "implement", "provider error or no receipt", "x")
        self.assertTrue(peer_coordination.claim_holds(peer_coordination.keeps_files_until(self.doc())))
        self.assertEqual(len(live()), 1)
        self.send("task.amend", task="a", reason="r", needs_env=[KEY])
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual((self.status("a"), self.doc()["paused_by"]), ("paused", "needs-input"))
        self.assertIsNone(self.doc()["retry_keeps_files"])
        self.assertEqual(live(), [])

    # ---- a change at the same time as a park

    def test_an_amend_checks_and_writes_under_one_lock(self):
        """Without it, a park between the check and the write lost the name that the agent asked for."""
        sup = self.start(needs_env=[KEY])
        real, free = sup.amend_refusal, []
        sup.amend_refusal = lambda *a: free.append(self.other_thread_can_lock(sup)) or real(*a)
        self.refused("task.amend", KEY, task="a", reason="r", needs_env=[])
        self.send("task.amend", task="a", reason="r", needs_env=[KEY, OTHER])
        self.assertEqual(free, [False, False])

    def test_a_confirmation_reads_and_writes_under_one_lock(self):
        """Without it, a name that an agent asked for again at that moment stayed confirmed."""
        sup = self.start(needs_env=[KEY])
        sup._needs_env_preflight("a", self.doc())
        real, free = sup._open_input, []
        sup._open_input = lambda doc: free.append(self.other_thread_can_lock(sup)) or real(doc)
        sup.confirm_input("a", {"by": "main"}, confirms=True)
        self.assertEqual((free, self.doc()["input_confirmed"]), ([False], [KEY]))

    def test_a_park_keeps_a_name_that_a_command_added(self):
        sup = self.start((False, LINE), spec_details=[f"It reads {KEY}."])
        real = sup._park_for_input

        def late(tid, **values):
            self.send("task.amend", task="a", reason="r", needs_env=[OTHER])
            real(tid, **values)
        sup._park_for_input = late
        sup._run_task("a")
        self.assertEqual(sorted(self.doc()["needs_env"]), sorted([KEY, OTHER]))
        self.assertEqual(self.status("a"), "paused")


class InputDuringAWait(FreshBrief):
    """An input that a command adds during a wait stops the start. The rest of the class runs in its own file."""

    def ask(self):
        self.send("task.amend", reason="r", needs_env=[KEY])

    def test_an_input_that_comes_during_the_wait_for_a_model_starts_no_session(self):
        for name, role in (("implement", "implement"), ("review-1", "review")):
            with self.subTest(name):
                sup = self.start()
                self.agent(sup)

                def wait(*a, **kw):
                    self.ask()
                    return models.Choice("glm", "glm-5-4", "S"), mock.Mock()
                sup._select_with_slot = wait
                with mock.patch.object(sup.tmux, "open", side_effect=AssertionError("a session started")):
                    ok, detail, _ = sup._agent_stage(self.doc(), rigor.Stage(name, role, name), self.tree, [])
                self.assertFalse(ok)
                self.assertIn("not started", detail)
                self.assertIn("a", sup._gate_paused)
                self.assertEqual((self.doc()["status"], self.doc()["paused_by"], self.doc()["attempts"]),
                                 ("paused", "needs-input", 0))
                self.tearDown_run()

    def tearDown_run(self):
        self.doCleanups()
        self.setUp()

    def test_an_input_that_comes_just_before_the_session_starts_no_session(self):
        """The last check is in the lock that `task.amend` takes."""
        sup = self.start()
        self.agent(sup)
        spec = sup._store_lite_spec
        sup._store_lite_spec = lambda *a, **kw: (spec(*a, **kw), self.ask())[0]
        ok, detail, _ = self.stage(sup)
        self.assertFalse(ok)
        self.assertIn("not started", detail)
        self.assertEqual((self.doc()["paused_by"], self.seen_sessions(sup)), ("needs-input", []))

    def slot_wait(self, select):
        sup = self.start()
        self.agent(sup)
        sup._slot_poll_interval = 0.02
        sup.model_slots = mock.Mock()
        sup._frontier_candidates = lambda: [models.Choice("claude", "claude-opus-5-6", "S")]
        sup.model_slots.try_acquire_priority.side_effect = lambda *a, **k: self.ask()
        got = []
        thread = threading.Thread(daemon=True, target=lambda: got.append(select(sup)))
        thread.start()
        thread.join(10)
        stuck, sup._stopping = thread.is_alive(), "quit"
        thread.join(5)
        self.assertFalse(stuck, "the wait for a slot goes on")
        self.assertIsNone(got[0][1])
        self.assertEqual(self.doc()["paused_by"], "needs-input")

    def test_an_input_ends_the_wait_for_a_slot(self):
        self.slot_wait(lambda sup: sup._select_with_slot(
            self.store.snapshot()[1], "implement", stage="implement", task=self.doc(), attempts=0))

    def test_an_input_ends_the_wait_for_a_frontier_slot(self):
        self.slot_wait(lambda sup: sup._select_frontier_with_slot(
            self.store.snapshot()[1], task=self.doc(), preferred=models.Choice("claude", "claude-opus-5-6", "S")))

    def test_an_input_ends_the_wait_for_gate(self):
        sup = self.start()
        self.ask()
        self.assertEqual(sup._sleep_gate_backoff("a", 5), 0.0)
        self.assertEqual(self.doc()["paused_by"], "needs-input")

    def test_an_input_ends_the_wait_for_a_lease(self):
        sup = self.start()
        sup.sibling_lease_poll_interval = 0.02
        sup._initial_lease_conflicts = lambda *a: [("src/a.txt", "b")]

        def taken(*a):
            self.ask()
            raise supervisor.tracking_mod.LeaseError("held")
        sup._take_lease = mock.Mock(side_effect=taken)
        got = []
        thread = threading.Thread(daemon=True, target=lambda: got.append(sup._acquire_task_lease_or_wait("a", self.repo)))
        thread.start()
        thread.join(10)
        stuck, sup._stopping = thread.is_alive(), "quit"
        thread.join(5)
        self.assertEqual((stuck, got, self.doc()["paused_by"]), (False, [False], "needs-input"))

    def test_the_task_thread_then_parks_with_no_attempt(self):
        sup = self.start(level="vibe")
        self.agent(sup)

        def wait(*a, **kw):
            self.ask()
            return models.Choice("glm", "glm-5-4", "S"), mock.Mock()
        sup._select_with_slot = wait
        sup._run_task("a")
        doc = self.doc()
        self.assertEqual((doc["status"], doc["paused_by"], doc["attempts"], self.seen_sessions(sup)), ("paused", "needs-input", 0, []))

    def seen_sessions(self, sup):
        return [s for s in (self.store.read("/sessions") or {})]


for _name in [n for n in dir(FreshBrief) if n.startswith("test_")]:
    setattr(InputDuringAWait, _name, None)
del FreshBrief


if __name__ == "__main__":
    sys.exit(unittest.main())
