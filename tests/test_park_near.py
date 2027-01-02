"""A parked task and the steps of live main e2ef2a8: the near run, the acceptance of a merge step, and the saved work."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import itertools
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite.sandbox import SandboxError
from jbi import briefs, ci_adapter as ci_mod, cli as cli_mod, engine as engine_mod, registry_tests as rt, rigor, supervisor as sup_mod, worktrees as wt
from jbi.protocol import ProtocolError
from tests import test_affected_tests as near_tests, test_host_faults as fault_tests
from tests.test_affected_tests import BACKEND, JEST
from tests.test_host_faults import LAST
from tests.test_needs_human import KEY, SECRET, Base
from tests.test_runtime import task


def free(name=".near"):
    """True when no one holds the near lock."""
    fd = os.open(rt.LOCK_FILE.with_suffix(name), os.O_RDWR | os.O_CREAT)
    try:
        return rt._try_lock(fd)
    finally:
        os.close(fd)


class Helpers:
    def doc(self, tid="a"):
        return self.store.read(f"/plan/tasks/{tid}")

    def ask(self):
        self.store.commit("task.amend", sup_mod.Changes().set("plan", "tasks", "a", "needs_env", [KEY]), {})

    def assert_parked(self, sup, attempts=0):
        self.assertEqual((self.doc()["status"], self.doc()["paused_by"], self.doc()["attempts"]), ("paused", "needs-input", attempts))
        self.assertEqual([q["kind"] for q in self.store.read("/requests").values() if q["status"] == "open"], ["needs-input"])
        self.assertEqual([r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "a" and r["released_at"] is None], [])


class NearRun(Helpers, near_tests.NearStage):
    # The tests of the class of live run in their own file.
    locals().update({n: None for n in dir(near_tests.NearStage) if n.startswith("test_")})

    def run_task(self, sup, tree):
        sup._task_lease("a", tree)
        sup._task_update("a", status="ready", resume_after="implement", commit=wt.head(tree, "HEAD"))
        real, self.ran = sup._run_stage, []

        def stage(doc, stage, *a):
            self.ran.append(stage.name)
            return real(doc, stage, *a) if stage.name == "acceptance" else (False, "no other stage", None)
        with mock.patch.object(sup, "_run_stage", side_effect=stage):
            sup._run_task("a")

    def test_a_parked_task_starts_no_near_run_no_acceptance_and_no_service(self):
        sup, tree, _lease = self.leased(warm=True)
        self.ask()
        with self.runs() as seen:
            ok, detail, _ = self.accept(sup, tree)
        self.assertEqual((ok, seen), (False, []))
        self.assertIn("not started", detail)
        sup._run_acceptance_command.assert_not_called()
        sup.services.up.assert_not_called()
        sup.services.take_back.assert_not_called()
        self.assert_parked(sup)

    def test_an_input_during_the_acceptance_starts_no_near_run(self):
        sup, tree, _lease = self.leased(warm=True)
        sup._run_acceptance_command.side_effect = lambda *a: self.ask() or (True, "exit 0")
        with self.runs() as seen:
            self.run_task(sup, tree)
        self.assertEqual((seen, self.ran), ([], ["acceptance"]))
        sup.services.take_back.assert_not_called()
        self.assert_parked(sup)

    def test_an_input_during_the_wait_for_the_near_lock_leaves_it(self):
        sup, tree, _lease = self.leased(warm=True)
        with open(rt.LOCK_FILE.with_suffix(".near"), "w") as other, self.runs() as seen:
            fcntl.flock(other, fcntl.LOCK_EX)
            threading.Timer(0.6, self.ask).start()
            end = threading.Timer(12, lambda: fcntl.flock(other, fcntl.LOCK_UN))
            end.start()
            self.run_task(sup, tree)
            self.assertTrue(end.is_alive())
            end.cancel()
        self.assertEqual((seen, self.ran, free()), ([], ["acceptance"], True))
        sup.services.take_back.assert_not_called()
        self.assert_parked(sup)

    def test_an_input_during_a_near_run_ends_it_and_gives_back_the_lock_and_the_service(self):
        for answered in (False, True):
            with self.subTest(answered=answered):
                self.doCleanups()
                self.setUp()
                sup, tree, lease = self.leased(warm=True)
                (tree / BACKEND / "src/changed.spec.ts").write_text("slow\n")
                wt.commit_all(tree, "slow")
                sup.services.end_task.return_value = []
                during, start, spawn, real = [], time.monotonic(), sup.groups.add, rt._run_near

                def ask():
                    during.append((free(), lease.in_use, len(sup.groups._live)))
                    self.ask()

                def add(pid):
                    spawn(pid)
                    threading.Timer(0.6, ask).start()

                def run(*a, **k):
                    got = real(*a, **k)
                    if answered:                # it is confirmed before the cut run is read
                        sup._task_update("a", input_confirmed=[KEY])
                    return got
                with mock.patch.object(rt, "_run_near", run), mock.patch.object(sup.groups, "add", add):
                    self.run_task(sup, tree)
                self.assertLess(time.monotonic() - start, 20)       # the suite sleeps 60 s
                self.assertEqual((free(), lease.in_use, sup.groups._live, self.ran), (True, False, set(), ["acceptance"]))
                self.assertEqual(sup._near_passes, set())
                sup.services.release_after_acceptance.assert_called()
                self.assertEqual(during, [(False, True, 1)])
                if answered:
                    self.assertEqual((self.doc()["status"], self.doc()["attempts"]), ("ready", 0))      # it runs again
                else:
                    self.assert_parked(sup)

    def test_a_cut_run_never_counts_however_it_ends(self):
        for end in ((None, ""), SandboxError("no start mark"), OSError("gone"), RuntimeError("git")):
            for answered in (False, True):
                with self.subTest(end=end, answered=answered):
                    self.doCleanups()
                    self.setUp()
                    sup, tree = self.start({"changed": "green 2\n"}, base={"old": "green\n"})        # two parts
                    calls = []

                    def run(*_a, cut, **_k):
                        calls.append(1)
                        self.ask()
                        self.assertTrue(cut())
                        if answered:
                            sup._task_update("a", input_confirmed=[KEY])
                        if isinstance(end, Exception):
                            raise end
                        return end
                    with mock.patch.object(rt, "_run_near", run):
                        ok, detail, _ = self.accept(sup, tree)
                    self.assertEqual((ok, len(calls), "not started" in detail), (False, 1, True))
                    self.assertIn("a", sup._gate_paused)            # the task thread counts no attempt
                    self.assertEqual(sup._near_passes, set())

    def test_a_pause_of_the_task_lets_the_near_run_end_as_before(self):
        sup, tree = self.start({"changed": "green 2\n"})
        jest = tree / BACKEND / "node_modules/.bin/jest"
        jest.write_text(JEST.replace("rc=0\n", "rc=0; sleep 1.5; echo done > ended\n", 1))
        wt.commit_all(tree, "a slower runner")
        spawn, ended = sup.groups.add, []
        with mock.patch.object(sup.groups, "add", lambda pid: (spawn(pid), sup.control("a", "pause"))), \
                mock.patch.object(wt, "discard_changes", lambda tree: ended.append((Path(tree) / BACKEND / "ended").exists())):
            ok, detail, _ = self.accept(sup, tree)
        self.assertEqual((ok, ended[-1]), (False, True))
        self.assertIn("a", sup._gate_paused)

    def test_the_text_of_an_older_suite_parks_nothing(self):
        for text, parks in ((f"{rt.NEAR_FAILED} (exit 1): src/old.spec.ts\n{KEY} is required", False), (f"exit 1\n{KEY} is required", True)):
            sup, _tree = self.start({"changed": "green 2\n"})
            sup._task_update("a", needs_env=[KEY], input_confirmed=[KEY], status="verifying")
            self.assertEqual(briefs.absent_credentials(text, self.doc()), [KEY])
            self.assertEqual(sup._input_case("a", rigor.stage("high", "acceptance"), False, text, "high"), parks)
            self.doCleanups()


class MergeStep(Helpers, fault_tests.NoFence):
    locals().update({n: None for n in dir(fault_tests.NoFence) if n.startswith("test_")})

    def test_an_input_during_a_merge_step_starts_no_acceptance(self):
        self.start({"a.txt": "work\n"}, acceptance="echo x > ran")
        sup, ran = self.sup, []
        sup._task_lease("a", self.tree)
        sup._run_host_pre_merge_checks = lambda *a: self.ask() or (True, [])
        sup.ci_adapter = mock.Mock(handover=mock.Mock(side_effect=AssertionError("a pull request")))
        with mock.patch.object(sup_mod, "run_command", side_effect=lambda *a, **k: ran.append(1)):
            self.assertEqual(self.merge()[:1], [rigor.pipeline("high")[-1].name])
        self.assertEqual(ran, [])
        self.assert_parked(sup)
        self.assertEqual(self.doc()["resume_after"], LAST)          # it goes on at the merge

    def at_merge(self, **kw):
        """Approved work that waits for its merge, with a real engine and the fake CI service of the runtime tests."""
        self.start({"a.txt": "work\n"}, **kw)
        self.sup._task_lease("a", self.tree)
        self.sup.tracking.record_commit("a", self.head)
        command = kw.get("acceptance") or self.doc()["acceptance"]
        self.sup._task_update("a", full_review_passed=True, full_review_commit=self.head, acceptance_head=self.head,
                              acceptance_hash=sup_mod._command_hash(command))
        self.store.commit("run.phase", sup_mod.Changes().replace("run", "phase", "execute"), {})
        self.engine = engine_mod.Engine(self.store, None, self.sup)
        return self.sup

    def send(self, kind, **payload):
        self.engine.submit({"id": f"t-{time.monotonic_ns()}", "type": kind, "payload": payload})

    def amend(self):
        self.send("task.amend", task="a", reason="a key", needs_env=[KEY])

    def answer(self):
        (rid,) = [r for r, q in self.store.read("/requests").items() if q["status"] == "open"]
        self.send("request.answer", request=rid, answer="done", confirmed_by="main", card="card-1")

    def queued(self):
        return [c for c in self.ci.calls if c[:2] == ["ci-conductor", "ready"] or "push" in c]

    def goes_on_at_the_merge(self):
        self.answer()
        self.assertEqual(self.doc()["status"], "ready")
        self.assertEqual(self.merge(), ["merge"])
        self.assertEqual((self.doc()["status"], self.doc()["attempts"]), ("merged", 0))

    def test_an_input_before_the_handover_sends_no_pull_request(self):
        for when in ("checks", "acceptance", "last read", "the lock"):
            with self.subTest(when):
                self.doCleanups()
                self.setUp()
                sup = self.at_merge(acceptance="true")
                sup.services = mock.Mock()
                sup.services.end_task.return_value = []
                sup._turns["a"] = turn = mock.Mock()
                if when == "checks":
                    patch = mock.patch.object(sup, "_run_host_pre_merge_checks", side_effect=lambda *a: self.amend() or (True, []))
                elif when == "acceptance":
                    sup._task_update("a", acceptance_head=None)
                    patch = mock.patch.object(sup, "_run_acceptance_command", side_effect=lambda *a: self.amend() or (True, "exit 0"))
                elif when == "last read":                   # under `_handover_lock`, before the mark
                    real = sup._ci_refused_head
                    patch = mock.patch.object(sup, "_ci_refused_head", side_effect=lambda *a: self.in_time(self.amend) or real(*a))
                else:
                    real_hand = sup._hand_over
                    patch = mock.patch.object(sup, "_hand_over", side_effect=lambda *a: self.in_time(self.amend) or real_hand(*a))
                with patch:
                    self.assertEqual(self.merge(), ["merge"])
                self.assertEqual(self.queued(), [])
                self.assert_parked(sup)
                self.assertEqual((self.doc()["resume_after"], self.doc()["commit"]), (LAST, self.head))
                turn.close.assert_called_once()
                sup.services.end_task.assert_called()
                self.assertFalse(sup._handover_lock.locked())
                self.assertNotIn("a", sup._handovers)
                self.goes_on_at_the_merge()

    def in_time(self, act):
        """Do `act` in another thread. It must end in less than one second."""
        failed = []

        def run():
            try:
                act()
            except Exception as error:
                failed.append(error)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(1)
        self.assertFalse(thread.is_alive(), "the command waits for the handover")
        self.assertEqual(failed, [])

    @contextlib.contextmanager
    def slow_handover(self, sup, end=None, at="handover"):
        """The merge runs in the task thread and stops in the push. The body of the `with` runs then."""
        entered, go, real = threading.Event(), threading.Event(), getattr(sup.ci_adapter, at)

        def slow(*a, **k):
            got = real(*a, **k) if at == "_queue" else None     # the queue took the pull request, and its reply is slow
            entered.set()
            self.assertTrue(go.wait(30))
            if end:
                raise end
            return got or real(*a, **k)
        thread = threading.Thread(target=self.merge, daemon=True)
        sup._running["a"] = thread
        with mock.patch.object(sup.ci_adapter, at, side_effect=slow):
            thread.start()
            self.assertTrue(entered.wait(20))
            self.assertIn("a", sup._handovers)              # the mark
            try:
                yield
            finally:
                go.set()
                thread.join(30)
            self.assertFalse(thread.is_alive())

    def leased_now(self, sup):
        return [r["task_id"] for r in sup.tracking.fleet()["leases"] if r["released_at"] is None]

    def test_no_command_waits_for_a_handover(self):
        """An input after the mark is accepted at once, and it is an input after the handover."""
        for verdict in ("green", "red"):
            for then in ((), ("park",), ("pause",), ("pause", "resume")):
                with self.subTest(verdict=verdict, then=then):
                    self.doCleanups()
                    self.setUp()
                    sup = self.at_merge()
                    self.ci.script["a"] = [verdict]
                    sup.services = mock.Mock()
                    sup.services.end_task.return_value = []
                    sup._turns["a"] = turn = mock.Mock()
                    with self.slow_handover(sup):
                        sup.services.end_task.reset_mock()  # the merge stage ends the services before its push, as on live
                        self.in_time(self.amend)
                        self.assertEqual((self.doc()["needs_env"], len(self.doc()["amendments"])), ([KEY], 1))
                        for act in then:
                            self.in_time((lambda: sup._park_for_input("a")) if act == "park" else lambda act=act: self.send(f"task.{act}", task="a", **({"sender": "agent6"} if act == "pause" else {})))
                        self.in_time(sup._admit)            # a pass of the scheduler parks no task in its push
                        self.assertEqual((self.leased_now(sup), self.queued()), (["a"], []))
                        turn.close.assert_not_called()
                        sup.services.end_task.assert_not_called()
                    self.assertEqual((len(self.queued()), sup._handovers), (2, {}))
                    turn.close.assert_called()
                    if verdict == "green":
                        self.assertEqual((self.doc()["status"], self.doc()["attempts"]), ("merged", 0))
                        self.assertEqual([q for q in (self.store.read("/requests") or {}).values() if q["status"] == "open"], [])
                    else:
                        self.assert_parked(sup, attempts=1)

    def test_no_input_comes_between_the_check_and_the_mark(self):
        sup, seen = self.at_merge(), []
        real_hand, real_open = sup._hand_over, sup._open_input
        late = threading.Thread(target=self.amend, daemon=True)

        def opened(doc):
            found = real_open(doc)
            if not late.ident and threading.current_thread() is threading.main_thread():
                late.start()
                late.join(0.4)
                seen.append((found, late.is_alive(), "a" in sup._handovers))
            return found

        def hand(*a):
            with mock.patch.object(sup, "_open_input", side_effect=opened):
                return real_hand(*a)
        with mock.patch.object(sup, "_hand_over", side_effect=hand):
            self.merge()
        late.join(5)
        self.assertEqual((seen, late.is_alive(), self.doc()["status"]), ([([], True, False)], False, "merged"))

    def test_a_stand_down_during_a_handover_keeps_the_pull_request(self):
        """The branch is on the server when the stop comes. The queue call ends, and the next start finds the record."""
        for asks in (True, False):
            with self.subTest(asks=asks):
                self.doCleanups()
                self.setUp()
                sup = self.at_merge()
                with mock.patch.object(sup_mod, "STANDDOWN_WAIT", 0.2), mock.patch.object(sup.tmux, "kill_server"), \
                        self.slow_handover(sup, at="_queue"):
                    if asks:
                        self.in_time(self.amend)
                    self.in_time(lambda: self.send("run.stop", mode="standdown"))
                    end = time.monotonic() + 15
                    while self.doc()["status"] != "paused" and time.monotonic() < end:
                        time.sleep(0.02)
                self.assertEqual((len(self.queued()), len(sup.tracking.pending_ci("a")), self.doc()["attempts"]), (2, 1, 0))
                self.assertEqual([n for n, _ in sup._open_input(self.doc())], [KEY] if asks else [])

    def test_an_answer_does_not_wait_for_a_handover(self):
        """An answer to an open request of the task comes in while its push runs."""
        sup = self.at_merge()
        rid = "r-a-input-1"
        with self.slow_handover(sup):
            self.in_time(self.amend)
            self.store.commit("request.opened", sup_mod.Changes().set("requests", rid, {
                "title": "t", "status": "open", "owner": "runtime", "task": "a", "kind": "needs-input", "options": ["skip"]}), {})
            self.in_time(self.answer)
            self.assertEqual((self.doc()["input_confirmed"], self.store.read(f"/requests/{rid}/status")), ([KEY], "answered"))
        self.assertEqual((self.doc()["status"], len(self.queued())), ("merged", 2))

    def test_a_stop_and_a_signal_do_not_wait_for_a_handover(self):
        for how in ("finish", "standdown", "signal"):
            with self.subTest(how):
                self.doCleanups()
                self.setUp()
                sup, stops = self.at_merge(), []
                with mock.patch.object(sup, "stop", side_effect=stops.append), self.slow_handover(sup):
                    self.in_time(self.amend)
                    if how == "signal":
                        run = SimpleNamespace(engine=self.engine, runtime=sup, stop_requested=threading.Event(),
                                              stopped=threading.Event(), run_id="r-invented")
                        cli_mod.signal_handler(run, kill=lambda _run: None)(15, None)
                        end = time.monotonic() + 1
                        while not stops and time.monotonic() < end:
                            time.sleep(0.01)
                    else:
                        self.in_time(lambda: self.send("run.stop", mode=how))
                    self.assertEqual(stops, ["standdown" if how == "signal" else how])

    def test_a_handover_that_fails_leaves_no_mark(self):
        """The error ends the mark. The input that came during the push then stops the next try or parks the task."""
        for end, transient in ((ci_mod.CIAdapterError("refused"), False), (RuntimeError("gone"), False), (OSError("no network"), True)):
            for paused in (False, True):
                with self.subTest(end=end, paused=paused):
                    self.doCleanups()
                    self.setUp()
                    sup = self.at_merge()
                    sup._merge_retry_backoffs = (0.0,)
                    with mock.patch.object(sup_mod, "_is_transient_merge_infra_error", side_effect=lambda text: transient), \
                            self.slow_handover(sup, end):
                        self.in_time(self.amend)
                        if paused:
                            self.in_time(lambda: self.send("task.pause", task="a", sender="agent6"))
                            self.assertEqual(self.doc()["paused_from"], "queued")       # as on live: the lease can go
                    self.assertEqual((sup._handovers, self.queued(), sup._handover_lock.locked()), ({}, [], False))
                    if type(end) is RuntimeError:           # an unknown error fails the task, as on live
                        self.assertEqual(self.doc()["status"], "failed")
                    elif paused:
                        self.assertEqual((self.doc()["status"], self.leased_now(sup)), ("paused", []))
                    else:
                        self.assert_parked(sup, attempts=0 if transient else 1)

    def test_a_crash_in_a_handover_leaves_no_mark_for_the_next_start(self):
        sup = self.at_merge()
        with self.slow_handover(sup):
            self.in_time(self.amend)
            record = self.doc()
            self.assertEqual(record["status"], "queued")    # the record holds no mark, so a restart reads the input
            self.assertEqual(sup.tracking.pending_ci("a"), [])
            self.assertEqual([n for n, _ in sup._open_input(record)], [KEY])

    def test_an_input_does_not_stop_a_task_that_already_has_its_handover(self):
        sup = self.at_merge()
        wt.git(self.repo, "update-ref", "refs/remotes/origin/main", "main")
        sup._landing_line = mock.Mock(may_go=mock.Mock(return_value=False))
        self.amend()
        with mock.patch.object(sup_mod.tracking_mod, "load_turn_paths", return_value=["a.txt"]), \
                open(self.run_dir.parent / f".landing-turn-{hashlib.sha256(sup._peer_monitor.repo_id.encode()).hexdigest()[:12]}.lock",
                     "a+") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            self.assertTrue(sup._take_turn("a", self.tree, "main", wait=False))
        self.assertNotIn("a", sup._gate_paused)

    def test_an_answer_before_the_park_goes_on_at_the_merge(self):
        for status in ("verifying", "merging"):             # `merging`: a second try after a fault of CI
            with self.subTest(status):
                self.doCleanups()
                self.setUp()
                sup, real = self.at_merge(), self.sup._refuse_start

                def refuse(tid):
                    sup._task_update("a", status=status, input_confirmed=[KEY])
                    return real(tid)
                with mock.patch.object(sup, "_run_host_pre_merge_checks", side_effect=lambda *a: self.amend() or (True, [])), \
                        mock.patch.object(sup, "_refuse_start", side_effect=refuse):
                    self.assertEqual(self.merge(), ["merge"])
                self.assertEqual((self.queued(), self.doc()["status"], self.doc()["attempts"], self.doc()["resume_after"]),
                                 ([], "ready", 0, LAST))

    def test_an_input_after_the_handover_leaves_the_pull_request_in_the_queue(self):
        for verdict in ("green", "red"):
            with self.subTest(verdict):
                self.doCleanups()
                self.setUp()
                sup = self.at_merge()
                self.ci.script["a"] = [verdict]
                real, polls = sup.ci_adapter.pending, []

                def pending(*a):
                    self.assertEqual(sup._handovers["a"].pr_number, self.doc()["pr_number"])    # it keeps the lease
                    polls.append(self.doc()["status"])
                    if len(polls) == 1:
                        self.amend()
                        return True
                    return real(*a)
                with mock.patch.object(sup.ci_adapter, "pending", side_effect=pending), \
                        mock.patch.object(sup.ci_adapter, "withdraw") as withdraw:
                    self.merge()
                withdraw.assert_not_called()
                self.assertEqual((len(self.queued()), polls[:2]), (2, ["merging", "merging"]))
                if verdict == "green":
                    self.assertEqual((self.doc()["status"], self.doc()["attempts"]), ("merged", 0))
                    self.assertEqual([q for q in (self.store.read("/requests") or {}).values() if q["status"] == "open"], [])
                else:                                       # CI refused the work, so this is a true failed attempt
                    self.assert_parked(sup, attempts=1)

    def test_an_input_ends_the_wait_for_the_landing_turn(self):
        for paused, answered, reviewed in itertools.product((False, True), repeat=3):       # reviewed: the first of the two waits
            with self.subTest(paused=paused, answered=answered, reviewed=reviewed):
                self.doCleanups()
                self.setUp()
                sup = self.at_merge()
                sup._task_update("a", full_review_passed=reviewed)
                wt.git(self.repo, "update-ref", "refs/remotes/origin/main", "main")
                sup.sibling_lease_poll_interval = 0.02
                line = sup._landing_line = mock.Mock(may_go=mock.Mock(return_value=False))
                line.leave.side_effect = lambda *a: answered and sup._task_update("a", input_confirmed=[KEY])
                act = (lambda tid: sup.control("a", "pause")) if paused else (lambda tid: self.amend())
                with mock.patch.object(sup_mod.tracking_mod, "load_turn_paths", return_value=["a.txt"]), \
                        mock.patch.object(sup, "_release_services_for_wait", side_effect=act):
                    thread = threading.Thread(target=self.merge, daemon=True)
                    thread.start()
                    thread.join(20)
                    self.assertFalse(thread.is_alive())
                line.leave.assert_called_once()
                # A normal pause in the second wait counts an attempt on live too. This test keeps that as it is.
                self.assertEqual((self.queued(), sup._turns, self.doc()["attempts"]), ([], {}, int(paused and not reviewed)))
                if paused:
                    self.assertEqual((self.doc()["status"], self.doc()["paused_by"]), ("paused", "user"))
                elif answered:
                    self.assertEqual((self.doc()["status"], self.doc()["resume_after"]), ("ready", LAST))
                else:
                    self.assert_parked(sup)
                    self.assertEqual(self.doc()["resume_after"], LAST)

    def test_a_park_in_the_scope_resolver_keeps_the_next_stage(self):
        for stage, act, after in ((LAST, "ask", "implement"), ("implement", "ask", "implement"), (None, "ask", None), (LAST, "pause", None)):
            with self.subTest(stage=stage, act=act):
                self.doCleanups()
                self.setUp()
                sup = self.at_merge()
                sup._task_update("a", status="ready", resume_after=stage, full_review_passed=False)

                def refused(*a, **k):
                    self.amend() if act == "ask" else sup.control("a", "pause")
                    return False, ["exit 1", sup._refuse_start("a")]
                with mock.patch.object(sup, "_sync_with_origin_base", return_value=(True, [])), \
                        mock.patch.object(sup, "_run_conflict_resolver_subagent", side_effect=refused), \
                        mock.patch.object(sup, "_frontier_resolver_available", return_value=True), \
                        mock.patch.object(sup_mod, "_extract_shared_registry_oos_paths", return_value=["src/registry.ts"]), \
                        mock.patch.object(sup, "_widen_unleased_or_collect_conflicts", return_value=(["src/registry.ts"], [])), \
                        mock.patch.object(sup, "_run_stage", return_value=(False, "exit 1\nout of scope: src/registry.ts", None)):
                    sup._run_task("a")
                self.assertEqual((self.doc()["status"], self.doc()["resume_after"], self.doc()["attempts"]), ("paused", after, 0))
                self.assertNotIn("a", sup._gate_paused)

    def test_an_answer_at_the_end_of_the_scope_resolver_keeps_the_next_stage(self):
        """The answer comes directly before or after each read of the status there. The result is the same."""
        for at in range(1, 6):
            with self.subTest(at=at):
                self.doCleanups()
                self.setUp()
                sup, count, real = self.at_merge(), [], self.store.read
                sup._task_update("a", status="ready", resume_after=LAST, full_review_passed=False)

                def read(path="", *a):
                    got = real(path, *a)
                    if count and path in ("/plan/tasks/a", "/plan/tasks/a/status"):
                        count[0] += 1
                        if count[0] == at + 1:
                            count.clear()
                            self.answer()
                    return got

                def refused(*a, **k):
                    self.amend()
                    said = sup._refuse_start("a")
                    count.append(1)
                    return False, ["exit 1", said]
                with mock.patch.object(sup, "_sync_with_origin_base", return_value=(True, [])), \
                        mock.patch.object(sup, "_run_conflict_resolver_subagent", side_effect=refused), \
                        mock.patch.object(sup, "_frontier_resolver_available", return_value=True), \
                        mock.patch.object(sup_mod, "_extract_shared_registry_oos_paths", return_value=["src/registry.ts"]), \
                        mock.patch.object(sup, "_widen_unleased_or_collect_conflicts", return_value=(["src/registry.ts"], [])), \
                        mock.patch.object(sup, "_run_stage", return_value=(False, "exit 1\nout of scope: src/registry.ts", None)), \
                        mock.patch.object(self.store, "read", side_effect=read):
                    sup._run_task("a")
                if count:                                   # no such read: the task is still parked
                    self.assertGreater(at, 1)
                    self.answer()
                self.assertEqual((self.doc()["status"], self.doc()["resume_after"], self.doc()["attempts"]), ("ready", "implement", 0))

    def test_an_input_in_the_second_try_of_a_kept_handover_goes_on_at_the_merge(self):
        """The task starts with a handover that its run kept. CI fails, and the input comes before the next try."""
        for place in (None, "lane"):                        # what CI says decides which of the two merge calls runs
            with self.subTest(place=place):
                self.doCleanups()
                self.setUp()
                with mock.patch.object(sup_mod.Supervisor, "_ci_place", return_value=place):
                    self.second_try_of_a_kept_handover()

    def second_try_of_a_kept_handover(self):
        sup = self.at_merge()
        kept = sup.ci_adapter.handover(self.repo, self.doc(), base="main", tracking=sup.tracking)
        sup._handovers["a"], sup._merge_retry_backoffs, before = kept, (0.0,), len(self.queued())
        sup._task_update("a", status="ready", resume_after=rigor.pipeline("high")[-1].name)

        def fails(*_a):
            self.amend()
            sup._record_ci_failure(kept, "no network")      # a closed record, so the next try needs a new handover
            raise OSError("no network")
        with mock.patch.object(sup.ci_adapter, "pending", side_effect=fails), \
                mock.patch.object(sup_mod, "_is_transient_merge_infra_error", return_value=True):
            sup._run_task("a")
        self.assertEqual((len(self.queued()), self.doc()["status"], self.doc()["resume_after"]), (before, "paused", LAST))
        self.assertNotIn("a", sup._gate_paused)
        self.goes_on_at_the_merge()

    def test_a_fast_answer_in_a_resolver_resets_no_stage_and_counts_no_attempt(self):
        """The input came in a wait of the resolver, and a person answered before the task thread looked again."""
        for where, stage, after in (("sync", "implement", "implement"), ("scope", LAST, "implement"), ("scope", None, None)):
            with self.subTest(where=where, stage=stage):
                self.doCleanups()
                self.setUp()
                sup, ran = self.at_merge(), []
                sup._task_update("a", status="ready", resume_after=stage, full_review_passed=False)

                def refused(*a, **k):
                    self.amend()
                    said = sup._refuse_start("a")
                    self.answer()
                    return False, ["exit 1", said]

                def run(doc, st, *a):
                    ran.append(st.name)
                    return False, "exit 1\nout of scope: src/registry.ts", None
                with mock.patch.object(sup, "_sync_with_origin_base", side_effect=refused if where == "sync" else lambda *a: (True, [])), \
                        mock.patch.object(sup, "_run_conflict_resolver_subagent", side_effect=refused), \
                        mock.patch.object(sup, "_frontier_resolver_available", return_value=True), \
                        mock.patch.object(sup_mod, "_extract_shared_registry_oos_paths", return_value=["src/registry.ts"]), \
                        mock.patch.object(sup, "_widen_unleased_or_collect_conflicts", return_value=(["src/registry.ts"], [])), \
                        mock.patch.object(sup, "_run_stage", side_effect=run):
                    sup._run_task("a")
                self.assertEqual(len(ran), 0 if where == "sync" else 1)
                self.assertEqual((self.doc()["status"], self.doc()["resume_after"], self.doc()["attempts"],
                                  self.doc().get("attempt_history") or []), ("ready", after, 0, []))
                self.assertFalse([f for f in self.doc().get("findings") or [] if "not started" in f])

    def test_an_input_during_a_resolver_starts_no_acceptance(self):
        self.start({"a.txt": "work\n"})
        self.ask()
        self.sup._run_acceptance_command = mock.Mock()
        self.assertFalse(self.sup._accept_unless_parked(self.doc(), self.tree)[0])
        self.sup._run_acceptance_command.assert_not_called()
        self.assert_parked(self.sup)

    def test_a_parked_commit_and_its_open_files_are_kept_before_the_worktree_goes(self):
        for dirty in (False, True):
            with self.subTest(dirty=dirty):
                self.doCleanups()
                self.setUp()
                self.start({"a.txt": "work\n"})
                self.sup._task_lease("a", self.tree)
                self.ask()
                if dirty:
                    (self.tree / "open.txt").write_text("not committed\n")
                self.assertTrue(self.sup._parks_in_wait("a"))
                self.assertTrue(wt.remove_worktree(self.repo, self.tree))
                self.assertFalse(self.tree.exists())
                refs = wt.git(self.repo, "for-each-ref", "--format=%(refname)", "--contains", self.head).split()
                self.assertTrue(refs, "the commit of the parked task has no name")
                self.assertEqual((self.doc()["commit"], self.doc()["status"]), (self.head, "paused"))
                if dirty:
                    self.assertTrue(any("open.txt" in wt.git(self.repo, "ls-tree", "--name-only", r).split() for r in refs), refs)


class Review4(Base):
    def test_two_pauses_in_the_same_millisecond_are_two_pauses(self):
        sup = self.start(more=[task("b")])
        with mock.patch.object(sup_mod, "now", lambda: "2026-12-31T00:00:00.000Z"):
            for tid in ("a", "b"):
                sup.control(tid, "pause", sender="agent6")
            real = sup.control

            def control(tid, action, **kw):
                got = real(tid, action, **kw)
                if (tid, action) == ("a", "resume"):
                    real("b", "pause", sender="agent6")
                return got
            sup.control = control
            self.assertEqual(sup.resume_all(include_user=True), ["a"])
        self.assertEqual(self.status("b"), "paused")

    def test_a_confirmation_field_with_a_value_is_refused_also_when_nothing_needs_it(self):
        sup = self.start(needs_env=[KEY])
        sup._park_for_input("a")
        (rid,) = self.requests()
        for bad in ({"card": f"KEY={SECRET}"}, {"confirmed_by": f"x={SECRET}"}):
            for command, fields in (("task.amend", {"task": "a", "reason": "r", "needs_env": [KEY]}), ("request.answer", {"request": rid, "answer": "skip"})):
                with self.subTest(command, bad=bad), self.assertRaises(ProtocolError) as caught:
                    self.send(command, **fields, **bad)
                self.assertNotIn(SECRET, str(caught.exception.__dict__))
        self.assertEqual((self.status("a"), self.doc().get("amendments")), ("paused", None))
        self.assertNotIn(SECRET, str(self.store._db.execute("SELECT * FROM commands").fetchall()))
