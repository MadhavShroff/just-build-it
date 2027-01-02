"""One function decides each park and each release, under the run lock (third review of the stop for a person, 2026-12-31)."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import heavy
from jbi import rigor, services, supervisor, worktrees as wt
from jbi.protocol import ProtocolError
from jbi.shim import CompletedResult
from tests.test_needs_human import KEY, OTHER, SECRET, Base
from tests.test_runtime import task

THIRD, CONSENT = "ACME_THIRD_KEY", "consent"
ACT = {"what": CONSENT, "how": "open the page"}
ACTS = ("park", "pause", "resume", "retry", "skip", "amend", "answer", "fault", "release")
STATES = ("ready", "paused", "parked", "pause of a parked", "skipped", "skipped with an input")


class Pairs(Base):
    def reset(self, state):
        """Give task `a` its first state. True when it waits for KEY."""
        waits = "park" in state or "input" in state
        self.sup._task_update("a", status="ready", paused_by=None, paused_from=None, needs_input=None, hold=None, input_confirmed=[], infra_faults=0,
                              needs_env=[KEY] if waits else [], infra_retry_at=None, retry_keeps_files=None, amendments=[], pause_record=None)
        self.store.commit("log", supervisor.Changes().set("timeline", []).set("requests", {}), {})      # a long record is slow
        if waits:
            self.sup._park_for_input("a")
        if state in ("paused", "pause of a parked"):
            self.sup.control("a", "pause", sender="agent6")
        if "skipped" in state:
            self.sup.control("a", "skip")
        self.confirmed = set()
        return waits

    def do(self, act):
        sup = self.sup
        if act == "park":
            sup._park_for_input("a", asked=[OTHER, CONSENT], acts=[ACT])
        elif act == "amend":
            self.send("task.amend", task="a", reason="r", needs_env=[*(self.doc()["needs_env"]), THIRD])
        elif act == "answer":
            (rid,) = self.requests() or (None,)
            if rid is None:
                raise ProtocolError("conflict", "no request")
            with sup._lock:                         # only the record of this test; `confirm_input` takes the same lock
                names = {n for n, _ in sup._open_input(self.doc())}
                sup.confirm_input("a", {"by": "main"}, confirms=True)
                self.confirmed |= names
            sup.answer(rid, "done")
        elif act == "fault":
            sup._defer_infra_fault("a", None, "implement", "provider error or no receipt", "x")
        elif act == "release":
            sup._reconcile_needs_env(self.store.read("/plan"))
        else:
            sup.control("a", act)

    def attempt(self, act, done):
        try:
            self.do(act)
            done.append(act)
        except ProtocolError:
            pass

    def pair(self, first, second, at):
        """Run `first` in a thread, and start `second` after read number `at` of `first`. True when there was such a read."""
        done, count, real = [], [0], self.store.read
        main = threading.Thread(target=self.attempt, args=(first, done), daemon=True)
        other = threading.Thread(target=self.attempt, args=(second, done), daemon=True)

        def read(path="", *a):
            got = real(path, *a)
            if threading.current_thread() is main and path.startswith("/plan"):
                count[0] += 1
                if count[0] == at:
                    other.start()
                    other.join(0.02)                # it ends here, or it waits for the lock that `first` holds
            return got
        with mock.patch.object(self.store, "read", read):
            main.start()
            main.join(20)
        if count[0] < at:
            return False, done
        other.join(20)
        self.assertFalse(main.is_alive() or other.is_alive(), "deadlock")
        return True, done

    def test_no_pair_of_acts_loses_an_input_or_starts_the_task(self):
        self.sup = self.start()
        pairs = 0
        for state in STATES:
            for first in ACTS:
                for second in ACTS:
                    for at in range(1, 40):
                        waits = self.reset(state)
                        ran, done = self.pair(first, second, at)
                        if not ran:
                            break
                        pairs += 1
                        with self.subTest(state=state, first=first, second=second, at=at, done=done):
                            self.check(state, waits, done)
        self.assertGreater(pairs, len(STATES) * len(ACTS) ** 2)

    def check(self, state, waits, done):
        want = ({KEY} if waits else set()) | ({OTHER, CONSENT} if "park" in done else set()) | ({THIRD} if "amend" in done else set())
        want -= self.confirmed
        got = {n for n, _ in self.sup._open_input(self.doc())}
        self.assertEqual(got, want, "a name or an act is lost")
        if "skip" in done and not {"resume", "retry", "pause"} & set(done):
            self.assertEqual(self.status("a"), "skipped")
        if "pause" in done and not {"resume", "retry", "skip"} & set(done):
            self.assertEqual((self.status("a"), self.doc()["paused_by"]), ("paused", "user"))
        self.sup._reconcile_needs_env(self.store.read("/plan"))         # the next pass of the scheduler, before it starts a task
        if want:
            self.assertIn(self.status("a"), ("paused", "skipped"))
            if self.doc().get("needs_input") and self.status("a") == "paused":
                self.assertEqual([q["kind"] for q in self.requests().values()], ["needs-input"])
        elif done and set(done) <= {"resume", "retry", "answer"} and "paused" != state != "pause of a parked":
            self.assertEqual(self.status("a"), "ready")


class OneRule(Base):
    def free_in_the_stop(self, sup, act):
        """True when another thread gets the run lock while `act` stops the services."""
        free = []

        def stop(tid, **kw):
            thread = threading.Thread(target=lambda: free.append(sup._lock.acquire(timeout=0.2)) or free[-1] and sup._lock.release())
            thread.start()
            thread.join()
            return []
        sup.services = SimpleNamespace(end_task=stop, running=lambda: {})
        act()
        self.assertTrue(free)
        return all(free)

    def test_no_act_holds_the_run_lock_while_services_stop(self):
        sup = self.start(needs_env=[KEY])
        self.assertTrue(self.free_in_the_stop(sup, sup._admit))
        self.assertTrue(self.free_in_the_stop(sup, lambda: self.send("task.pause", task="a")))
        self.assertTrue(self.free_in_the_stop(sup, lambda: self.send("request.answer", request=next(iter(self.requests())), answer="skip")))
        self.assertEqual(self.status("a"), "skipped")

    def test_a_resume_of_the_run_restores_a_worktree_after_the_lock(self):
        sup, free = self.start(more=[task("b")]), []
        sup._task_update("a", status="paused", paused_by="run_pause", paused_from="awaiting_review")
        sup._task_update("b", status="paused", paused_by="run_pause", needs_env=[KEY], needs_input={"acts": [], "since": "x"})

        def restore(*a):
            thread = threading.Thread(target=lambda: free.append(sup._lock.acquire(timeout=0.2)) or free[-1] and sup._lock.release())
            thread.start()
            thread.join()
        sup._ensure_awaiting_review_lease = restore
        self.assertEqual(sup.resume_all(), ["a"])               # the parked task does not stop the other one
        self.assertEqual((free, self.status("a"), self.status("b")), ([True], "awaiting_review", "paused"))

    def test_an_act_that_comes_with_a_skip_is_asked_at_the_retry(self):
        sup = self.start()
        self.send("task.skip", task="a")
        sup._park_for_input("a", asked=[CONSENT], acts=[ACT], findings=["late"], resume_after="implement")
        self.assertEqual((self.status("a"), self.requests(), self.doc().get("findings") or []), ("skipped", {}, []))
        self.send("task.retry", task="a")
        (rid,) = self.requests()
        self.assertEqual((self.status("a"), self.doc()["paused_by"]), ("paused", "needs-input"))
        self.send("request.answer", request=rid, answer="done", confirmed_by="main", card="card-9")
        self.assertEqual((self.status("a"), self.doc()["needs_input"]), ("ready", None))

    def test_a_late_question_changes_nothing_in_a_merged_task(self):
        sup = self.start()
        sup._task_update("a", status="merged")
        before = self.store.seq
        self.assertTrue(sup._park_for_input("a", asked=[CONSENT], acts=[ACT]))
        self.assertEqual((self.store.seq, self.status("a")), (before, "merged"))

    def test_a_release_goes_back_to_blocked_when_a_dependency_is_open(self):
        sup = self.start(more=[task("b", deps=["a"])])
        sup._task_update("b", status="paused", paused_by="needs-input", needs_input={"acts": [], "since": "x"})
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual((self.status("b"), self.doc("b")["needs_input"]), ("blocked", None))

    def test_a_late_result_of_a_task_thread_does_not_end_a_park(self):
        sup = self.start(needs_env=[KEY])
        sup._park_for_input("a")
        for state in ("ready", "failed", "request", "waiting-model", "running", "verifying", "awaiting_review"):
            sup._task_update("a", status=state, findings=[state])
            self.assertEqual((self.status("a"), self.doc()["findings"], len(self.requests())), ("paused", [state], 1))
        sup._post_request("a", "r-a-1", "t", "b", kind="defect", reason="r", options=["skip"])
        self.assertEqual((self.status("a"), [q["kind"] for q in self.requests().values()]), ("paused", ["needs-input"]))
        sup._task_update("a", status="merged")
        self.assertEqual(self.status("a"), "merged")

    def test_a_diagnosis_that_is_due_does_not_open_a_skipped_task(self):
        sup = self.start()
        sup.control("a", "skip")
        self.assertTrue(sup._diagnosis_due("a", "r", ["x"]))
        self.assertEqual(self.status("a"), "skipped")

    def test_the_scheduler_writes_nothing_for_a_task_that_stays_parked(self):
        sup = self.start(needs_env=[KEY])
        sup._park_for_input("a")
        before = self.store.seq
        for _ in range(3):
            sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual(self.store.seq, before)

    # ---- the waits

    def test_an_input_that_comes_during_a_poll_for_a_model_slot_takes_no_slot(self):
        sup = self.start()
        sup._slot_poll_interval, slots = 0.02, []

        def poll(*a, **k):
            slots.append(1)
            if len(slots) == 1:
                self.ask()
                return None
            return 0, mock.Mock()
        sup.model_slots = SimpleNamespace(try_acquire_priority=poll, blocked=set)
        for select in (lambda: sup._select_with_slot(self.store.snapshot()[1], "implement", task={"id": "a"}),
                       lambda: sup._select_frontier_with_slot(self.store.snapshot()[1], task={"id": "a"})):
            slots.clear()
            sup._task_update("a", status="ready", needs_env=[], needs_input=None, paused_by=None)
            self.assertEqual((select()[1], len(slots), self.doc()["paused_by"]), (None, 1, "needs-input"))

    def test_an_input_ends_the_wait_for_a_file_of_a_sibling(self):
        sup = self.start(more=[task("b")])
        for tid in ("a", "b"):
            sup._task_lease(tid, wt.create_worktree(self.repo, tid, "main", sup.run_dir / "worktrees"))
        sup.sibling_lease_poll_interval = 0.02
        got = []
        thread = threading.Thread(target=lambda: got.append(sup._wait_for_sibling_leases("a", [("src/b.txt", "b")])), daemon=True)
        thread.start()
        time.sleep(0.05)
        self.send("task.amend", task="a", reason="r", needs_env=[KEY])
        thread.join(5)
        stuck, sup._stopping = thread.is_alive(), "quit"
        thread.join(5)
        self.assertEqual((stuck, got, self.doc()["paused_by"]), (False, [False], "needs-input"))
        self.assertEqual([r["task_id"] for r in sup.tracking.fleet()["leases"] if r["released_at"] is None], ["b"])

    def acceptance(self, sup, **patches):
        ran = []
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        with mock.patch.object(supervisor, "run_command", lambda *a, **k: ran.append(1) or CompletedResult(0, "ok")):
            ok, detail = sup._run_acceptance_command(self.doc(), tree)
        return ran, ok, detail

    def ask(self):
        self.send("task.amend", task="a", reason="r", needs_env=[KEY])

    def test_an_input_stops_an_acceptance_command_that_waits_for_the_heavy_slot(self):
        sup = self.start(acceptance="yarn tsc")
        self.assertTrue(heavy.is_heavy("yarn tsc"))
        polls = []

        def take():
            polls.append(1)
            if len(polls) == 1:
                self.ask()
            if len(polls) > 6:
                raise AssertionError("the wait goes on")
        with mock.patch.object(heavy, "_take", take):
            ran, ok, detail = self.acceptance(sup)
        self.assertEqual((ran, ok, self.doc()["paused_by"]), ([], False, "needs-input"))
        self.assertIn("not started", detail)
        self.assertIn("a", sup._gate_paused)            # the task thread counts no attempt

    def test_an_input_stops_an_acceptance_command_that_waits_for_a_service(self):
        full = services.ServiceError("GATE refused: capacity full")
        for error, in_the_pause in ((None, False), (full, False), (full, True)):
            with self.subTest(error, in_the_pause=in_the_pause):
                self.doCleanups()
                self.setUp()
                sup = self.start(services=["db"])
                sup.services_config = mock.Mock(home_allow=None, services={"db": mock.Mock(export=(), env=())})
                sup._services_for = lambda tid: sup.services_config
                sup._service_names = lambda tid: (set(), set())
                sup._service_room = lambda *a, **k: mock.MagicMock()
                pauses, starts = [], []

                def pause(*a, **k):
                    pauses.append(1)
                    self.ask()
                    return 0.0
                sup._sleep_gate_backoff = pause

                def up(*a, **k):
                    starts.append(1)
                    if len(starts) > 1:
                        raise AssertionError("the wait goes on")
                    if not in_the_pause:
                        self.ask()
                    if error:
                        raise error
                    return SimpleNamespace(in_use=False, sock_dir=None, env=lambda: {})
                sup.services = mock.Mock(up=up, problem_lines=lambda t: [], memory_killed=lambda t: [])
                sup.services.end_task.return_value = []
                ran, ok, _ = self.acceptance(sup)
                self.assertEqual((ran, ok, self.doc()["paused_by"], len(pauses)), ([], False, "needs-input", int(in_the_pause)))
                self.assertIn("a", sup._gate_paused)

    def test_an_input_during_the_build_before_acceptance_stops_the_command(self):
        sup = self.start()
        with mock.patch.object(wt, "refresh_linked_workspace_dists", lambda *a, **k: self.ask()):
            ran, ok, _ = self.acceptance(sup)
        self.assertEqual((ran, ok), ([], False))

    def test_an_acceptance_command_that_runs_may_finish(self):
        sup = self.start()
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        with mock.patch.object(supervisor, "run_command", lambda *a, **k: self.ask() or CompletedResult(0, "ok")):
            self.assertTrue(sup._run_acceptance_command(self.doc(), tree)[0])

    def test_a_stage_does_not_start_with_an_open_input(self):
        sup = self.start(needs_env=[KEY])
        del sup._run_stage
        before = self.doc().get("stage")
        ok, detail, _ = sup._run_stage(self.doc(), rigor.Stage("implement", "implement", "i"), "high", self.repo, [])
        self.assertEqual((ok, self.status("a"), self.doc().get("stage")), (False, "paused", before))
        self.assertIn("not started", detail)

    # ---- the words of the founder

    def test_words_that_hold_a_value_are_refused_and_not_repeated(self):
        sup = self.start(needs_env=[KEY])
        sup._park_for_input("a")
        (rid,) = self.requests()
        for words in (f"{KEY}={SECRET}", f"go: {KEY} = '{SECRET}'", f'"{KEY.lower()}"={SECRET}', f"ok\nexport token={SECRET}"):
            with self.subTest(words), self.assertRaises(ProtocolError) as caught:
                self.send("request.answer", request=rid, answer="done", confirmed_by="main", founder_words=words)
            self.assertEqual((caught.exception.code, caught.exception.message), (
                "payload_invalid", "founder_words must not hold NAME=value. Write what the founder said, with no value"))
            self.assertNotIn(SECRET, str(caught.exception.__dict__))
            self.assertEqual(self.status("a"), "paused")
        self.assertNotIn(SECRET, self.record())
        self.send("request.answer", request=rid, answer="done", confirmed_by="main", founder_words="yes, I gave it. 2 = two")
        self.assertEqual(self.status("a"), "ready")


class TwoThreads(Base):
    """Third review of 23009ca: a resume that was decided early undid a later command, or wrote before it was refused."""

    def both(self, first, second):
        """Run `first` in a thread; it calls its argument when `second` must come. True when `second` could finish there."""
        other, ended, faults = threading.Thread(target=second, daemon=True), [], []

        def inject():
            if not ended:
                ended.append(None)
                other.start()
                other.join(0.3)
                ended[0] = not other.is_alive()

        def run():
            try:
                first(inject)
            except ProtocolError as error:
                faults.append(error)
        main = threading.Thread(target=run, daemon=True)
        main.start()
        main.join(10)
        other.join(10)
        self.assertFalse(main.is_alive() or other.is_alive(), "deadlock")
        return ended[0], faults

    def paused_run(self, by="run_pause"):
        sup = self.start(more=[task("b")])
        for tid in ("a", "b"):
            sup._task_update(tid, status="paused", paused_by=by, pause_record={"sender": "agent6", "reason": None, "at": "x"})
        return sup

    def resume_run(self, sup, inject, include_user):
        real = sup.control

        def control(tid, action, **kw):
            got = real(tid, action, **kw)
            if (tid, action) == ("a", "resume"):
                inject()
            return got
        sup.control = control
        self.resumed = sup.resume_all(include_user=include_user)

    def test_a_command_that_comes_during_a_resume_of_the_run_stays(self):
        for by, include_user in (("run_pause", False), ("run_pause", True), ("user", True)):
            for act, want in (("pause", ("paused", "user")), ("skip", ("skipped", None))):
                with self.subTest(by=by, include_user=include_user, act=act):
                    self.doCleanups()
                    self.setUp()
                    sup = self.paused_run(by)
                    ran, _ = self.both(lambda inject: self.resume_run(sup, inject, include_user),
                                       lambda: self.send(f"task.{act}", task="b", **({"sender": "agent7"} if act == "pause" else {})))
                    self.assertTrue(ran)
                    self.assertEqual((self.status("a"), self.status("b"), self.resumed), ("ready", want[0], ["a"]))
                    if act == "pause":
                        self.assertEqual((self.doc("b")["paused_by"], self.doc("b")["pause_record"]["sender"]), ("user", "agent7"))

    def test_a_resume_of_the_run_that_comes_during_a_command_leaves_it(self):
        for act, want in (("pause", "paused"), ("skip", "skipped")):
            with self.subTest(act):
                self.doCleanups()
                self.setUp()
                sup, real = self.paused_run(), None
                real = sup._task_update

                def command(inject):
                    def write(tid, *a, **kw):
                        if tid == "b" and kw.get("status") == want:
                            inject()                # the resume starts between the read and the write of the command
                        return real(tid, *a, **kw)
                    sup._task_update = write
                    self.send(f"task.{act}", task="b")
                ran, _ = self.both(command, lambda: setattr(self, "resumed", sup.resume_all()))
                self.assertFalse(ran)               # it waits for the lock
                self.assertEqual((self.status("a"), self.status("b"), self.resumed), ("ready", want, ["a"]))

    def test_a_refused_resume_changes_nothing(self):
        for later in (None, "pause", "skip"):
            for order in ("the park second", "the park first"):
                with self.subTest(later=later, order=order):
                    self.doCleanups()
                    self.setUp()
                    sup = self.start()
                    sup._task_update("a", status="paused", paused_by="user", resume_after="implement")

                    def park():
                        sup._park_for_input("a", asked=[KEY])
                        if later:
                            sup.control("a", later)

                    def resume(inject):
                        if order == "the park first":
                            inject()
                        real = sup.input_refusal

                        def refusal(tid):
                            got = real(tid)
                            if not sup._lock._is_owned():       # the first test of the engine, before the decision
                                inject()
                            return got
                        sup.input_refusal = refusal
                        self.send("task.resume", task="a", resume_after="acceptance")
                    ran, faults = self.both(resume, park)
                    self.assertTrue(ran)
                    self.assertEqual(self.status("a"), "paused")            # after a skip, the resume asks for the input
                    self.assertEqual({n for n, _ in sup._open_input(self.doc())}, {KEY})
                    self.assertEqual([f.code for f in faults], [] if later == "skip" else ["conflict"])
                    self.assertEqual(self.doc()["resume_after"], "acceptance" if later == "skip" else "implement")

    def test_a_resume_writes_the_stage_and_the_status_together(self):
        sup = self.start()
        for act in ("pause", "skip"):
            sup._task_update("a", status="paused", paused_by="user", resume_after="implement")
            seen, real = [], sup._task_update
            sup._task_update = lambda tid, *a, **kw: seen.append((kw.get("status"), kw.get("resume_after"))) or real(tid, *a, **kw)
            self.send("task.resume", task="a", resume_after="acceptance")
            sup._task_update = real
            self.assertEqual((seen, self.doc()["resume_after"]), ([("ready", "acceptance")], "acceptance"))
            self.send(f"task.{act}", task="a")

    def test_a_pause_after_a_resume_keeps_no_lease(self):
        sup = self.start()
        head = wt.head(self.repo, "HEAD")
        sup._task_update("a", status="paused", paused_by="user", paused_from="awaiting_review", awaiting_review_commit=head)
        real = sup._ensure_awaiting_review_lease
        sup._ensure_awaiting_review_lease = lambda *a: (self.send("task.pause", task="a"), real(*a))
        self.send("task.resume", task="a")
        self.assertEqual((self.status("a"), [r for r in sup.tracking.fleet()["leases"] if r["released_at"] is None]), ("paused", []))

    def test_an_act_on_a_task_with_no_input_keeps_its_order_and_adds_no_field(self):
        sup, order = self.start(), []
        sup._release_paused_lease = lambda tid, **kw: order.append("lease")
        sup._end_idle_task_services = lambda tid: order.append("services")
        sup._task_update("a", resume_after="implement")
        for act, want in (("pause", ["lease", "services"]), ("resume", []), ("skip", ["services", "lease"]), ("retry", [])):
            sup.control("a", act)
            self.assertEqual((act, order, "needs_input" in self.doc()), (act, want, False))
            order.clear()
            if act == "resume":
                self.assertEqual(self.doc()["resume_after"], "implement")

    def test_an_amendment_that_ends_a_park_takes_the_lease_for_review_after_the_lock(self):
        sup, taken = self.start(needs_env=[KEY]), []
        sup._task_update("a", awaiting_review_commit=wt.head(self.repo, "HEAD"))
        sup._park_for_input("a")
        sup._ensure_awaiting_review_lease = lambda tid, doc: taken.append((tid, sup._lock._is_owned()))
        self.send("task.amend", task="a", reason="r", needs_env=[], confirmed_by="main", card="card-9")
        self.assertEqual((self.status("a"), taken), ("awaiting_review", [("a", False)]))

    def test_a_retry_resets_the_task_of_the_call(self):
        sup = self.start()
        self.store.commit("task.status", supervisor.Changes().set("plan", "tasks", "a", "id", None), {})
        sup._conflict_resolver_attempts, asked = {("a", "x"): 2, ("b", "x"): 1}, []
        sup._raw_llm_dispatch_count = lambda tid, doc: asked.append(tid) or 3
        sup.control("a", "retry")
        self.assertEqual((sup._conflict_resolver_attempts, asked), ({("b", "x"): 1}, ["a"]))

    def test_the_hold_and_the_request_follow_an_amendment(self):
        proof = {"confirmed_by": "main", "card": "card-9"}
        for ordered in (False, True):
            with self.subTest(ordered=ordered):
                self.doCleanups()
                self.setUp()
                sup = self.start(needs_env=[KEY, OTHER])
                sup._park_for_input("a")
                if ordered:
                    self.send("task.pause", task="a", sender="agent6")
                self.send("task.amend", task="a", reason="r", needs_env=[KEY, OTHER, THIRD])
                self.assertEqual(self.doc()["hold"], f"needs input: {KEY}, {OTHER}, {THIRD}")
                self.send("task.amend", task="a", reason="r", needs_env=[KEY], **proof)
                (q,) = self.requests().values()
                self.assertEqual((self.doc()["hold"], q["reason"], self.status("a")), (f"needs input: {KEY}", f"needs input: {KEY}", "paused"))
                self.send("task.amend", task="a", reason="r", needs_env=[], **proof)
                self.assertEqual((self.requests(), self.doc()["hold"], self.doc()["needs_input"]), ({}, None, None))
                self.assertEqual((self.status("a"), self.doc()["paused_by"]), ("paused", "user") if ordered else ("ready", None))


if __name__ == "__main__":
    sys.exit(unittest.main())
