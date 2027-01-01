"""A change of a task during a wait reaches the next session (2026-12-31: W04-B8 got a brief without two of its files)."""
from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import heavy
from jbi import briefs, models, rigor, supervisor, worktrees as wt
from jbi.engine import Engine
from jbi.protocol import ProtocolError
from jbi.store import Changes
from tests.test_runtime import RunFixture as _RunFixture, task

NEW = "scripts/pin.js"
RULE = "Move the class pin with the build."


class FreshBrief(_RunFixture):
    def start(self, *tasks, level="fast"):
        sup = self.make(list(tasks) or [task("a")], rigor=level, use_tmux=False)
        self.store.commit("run.phase", Changes().replace("run", "phase", "execute"))
        self.engine = Engine(self.store, completer=None, runtime=sup)
        self.n = 0
        return sup

    def send(self, kind, **payload):
        self.n += 1
        return self.engine.submit({"id": f"c{self.n}", "type": kind, "payload": {"task": "a", **payload}})

    def change(self):
        """The two commands that main sent for W04-B8."""
        self.send("task.override", owns=["src/a.txt", NEW])
        self.send("task.amend", reason="the pin moves", spec_details=[RULE])

    def doc(self):
        return self.store.read("/plan/tasks/a")

    def agent(self, sup):
        """A neutral session with no model: it records the brief and the spec, then writes a PASS receipt."""
        self.tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        self.seen, real = [], sup._store_lite_spec

        def spec(*a, **kw):
            path = real(*a, **kw)
            self.seen.append(json.loads(path.read_text()))
            return path
        sup._store_lite_spec = spec

        def argv(job):
            job.receipt.parent.mkdir(parents=True, exist_ok=True)
            job.receipt.write_text(f"BRIEF a | {wt.head(self.tree, 'HEAD')} | PASS\n")
            return [supervisor.sys.executable, "-m", "claude_mux_lite", str(job.spec_path)]
        for patch in (mock.patch.object(supervisor.agents, "command", argv),
                      mock.patch.object(supervisor.subprocess, "Popen", side_effect=self.popen)):
            patch.start()
            self.addCleanup(patch.stop)

    def popen(self, argv, *a, **kw):
        if "jbi.shim" in argv:
            spec = json.loads(Path(argv[-1]).read_text())
            Path(spec["status"]).write_text(json.dumps({"ended": "now", "exit_code": 0}))
            argv = ["true"]
        return self.real_popen(argv, *a, **kw)

    real_popen = staticmethod(supervisor.subprocess.Popen)

    def stage(self, sup, name="implement", role="implement", doc=None):
        return sup._agent_stage(doc or self.doc(), rigor.Stage(name, role, name), self.tree, ["old finding"],
                                forced_choice=models.Choice("glm", "glm-5-4", "S"))

    def assert_fresh(self, spec):
        self.assertIn(NEW, spec["brief"])
        self.assertIn(RULE, spec["brief"])

    def test_a_change_during_the_wait_for_services_reaches_the_brief(self):
        """The case of W04-B8 with the real task thread."""
        sup = self.start(level="vibe")
        got = []

        def wait_for_services(tid, tree):
            if not got:
                self.change()
            got.append(tid)
        sup._start_task_services = wait_for_services
        keys, real_key, stage = [], sup._taskkey, sup._agent_stage_with_choice
        sup._taskkey = lambda *a: keys.append(real_key(*a)) or keys[-1]
        docs = []

        def one(doc, *a, **kw):
            docs.append(doc)
            sup._stopping = "quit"
            return stage(doc, *a, **kw)
        sup._agent_stage_with_choice = one
        sup._run_task_body("a")
        text = briefs.brief_path(sup.run_dir, "a", "implement", 0).read_text()
        self.assertIn(NEW, text)
        self.assertIn(RULE, text)
        self.assertIn(NEW, docs[0]["owns"], "the preflight and the stage use the present record too")
        self.assertEqual(len(set(keys)), 2, "the result is not stored under the key of the old task")

    def test_a_change_during_the_wait_for_the_lease_reaches_the_brief(self):
        sup = self.start(level="vibe")
        lease = sup._acquire_task_lease_or_wait
        sup._acquire_task_lease_or_wait = lambda *a: self.change() or lease(*a)
        docs = []

        def one(doc, *a, **kw):
            docs.append(doc)
            sup._stopping = "quit"
            return False, "end of the test", None
        sup._agent_stage = one
        sup._run_task_body("a")
        self.assertIn(NEW, docs[0]["owns"])
        self.assertEqual(docs[0]["spec_details"], [RULE])

    def test_a_change_during_the_wait_for_a_model_slot_reaches_the_brief_and_the_spec(self):
        sup = self.start()
        self.agent(sup)
        old = self.doc()

        def wait(*a, **kw):
            self.change()
            return models.Choice("glm", "glm-5-4", "S"), mock.Mock()
        sup._select_with_slot = wait
        ok, detail, _ = sup._agent_stage(old, rigor.Stage("implement", "implement", "i"), self.tree, ["old finding"])
        self.assertTrue(ok, detail)
        self.assert_fresh(self.seen[0])
        self.assertIn(NEW, self.seen[0]["owns"])
        self.assertIn("old finding", self.seen[0]["brief"], "the findings of the thread stay")

    def test_the_fields_of_the_thread_stay(self):
        sup = self.start()
        doc = {**self.doc(), "attempts": 3, "open_review_findings": {"x": ["y"]}, "findings": ["mine"]}
        self.change()
        got = sup._fresh(doc)
        self.assertEqual((got["attempts"], got["open_review_findings"], got["findings"]), (3, {"x": ["y"]}, ["mine"]))
        self.assertEqual(got["owns"], self.doc()["owns"])

    def test_a_review_reads_the_present_task(self):
        sup = self.start()
        self.agent(sup)
        old = self.doc()
        self.change()
        self.assertTrue(self.stage(sup, "review-1", "review", old)[0])
        self.assert_fresh(self.seen[0])

    def late(self, sup, change):
        """Run `change` after the brief and the spec exist and before the session starts."""
        real, sent = supervisor.process_start, []

        def before_start(pid):
            if self.seen and not sent:
                sent.append(True)
                change()
            return real(pid)
        return mock.patch.object(supervisor, "process_start", before_start)

    def test_a_change_after_the_brief_makes_a_new_brief_and_starts_one_session(self):
        sup = self.start()
        self.agent(sup)
        with self.late(sup, self.change):
            ok, detail, _ = self.stage(sup)
        self.assertTrue(ok, detail)
        self.assertEqual(len(self.seen), 2)
        self.assertNotIn(NEW, self.seen[0]["brief"])
        self.assert_fresh(self.seen[1])
        self.assertIn(NEW, self.seen[1]["owns"])
        self.assertEqual(sup.tracking.count_dispatches("a"), 1, "the brief that no model read is no dispatch")
        self.assertIn("the task changed before implement started; new brief", str(self.store.read("/timeline")))

    def test_a_change_of_another_field_starts_the_session_at_once(self):
        sup = self.start()
        self.agent(sup)
        with self.late(sup, lambda: sup._task_update("a", findings=["x"])):
            self.assertTrue(self.stage(sup)[0])
        self.assertEqual(len(self.seen), 1)

    def test_a_command_waits_while_a_session_starts(self):
        """No change falls between the comparison and the moment that the session is live."""
        sup = self.start()
        for kind, payload in (("task.amend", {"reason": "r", "spec_details": [RULE]}),
                              ("task.override", {"services": []}), ("task.override", {"owns": ["src/a.txt", NEW]})):
            sup._lock.acquire()
            thread = threading.Thread(target=self.send, args=(kind,), kwargs=payload, daemon=True)
            before = self.store.seq
            thread.start()
            time.sleep(0.2)
            self.assertEqual(self.store.seq, before, kind)
            sup._lock.release()
            thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertGreater(self.store.seq, before)

    def test_a_change_while_the_window_opens_goes_to_the_inbox_of_the_agent(self):
        """The session is live before its window opens, and a slow tmux does not hold the lock of the run."""
        sup = self.start()
        self.agent(sup)
        real = sup.tmux.open

        def opened(*a):
            thread = threading.Thread(target=self.send, args=("task.amend",),
                                      kwargs={"reason": "r", "spec_details": [RULE]}, daemon=True)
            thread.start()
            thread.join(10)
            self.assertFalse(thread.is_alive())
            return real(*a)
        sup.tmux.open = opened
        self.assertTrue(self.stage(sup)[0])
        self.assertEqual(len(self.seen), 1)
        waiting = sup.tracking.pending_messages(self.seen[0]["session_id"])
        self.assertTrue(any(RULE in m["text"] for m in waiting), waiting)

    def test_the_comparison_holds_the_lock(self):
        sup = self.start()
        self.agent(sup)
        free, real, armed = [], sup._operator_fields, []

        def fields(tid):
            if armed:
                thread = threading.Thread(target=lambda: free.append(sup._lock.acquire(blocking=False)))
                thread.start()
                thread.join()
            return real(tid)
        sup._operator_fields = fields
        with self.late(sup, lambda: armed.append(True)):
            self.stage(sup)
        self.assertEqual(free, [False])

    def test_a_window_that_cannot_open_leaves_no_live_session(self):
        sup = self.start()
        self.agent(sup)
        sup.tmux.open = mock.Mock(side_effect=OSError("no tmux"))
        with self.assertRaises(OSError):
            self.stage(sup)
        self.assertEqual(sup._live_sessions(), [])

    def test_acceptance_runs_the_present_command(self):
        """The command changes during the wait for a heavy slot."""
        sup = self.start()
        self.agent(sup)
        ran, real_slot, waits = [], heavy.slot, []

        def slot(command, **kw):
            waits.append(command)
            if len(waits) == 1:
                self.send("task.amend", reason="r", acceptance="echo new")
            return real_slot("true")

        def run(argv, **kw):
            ran.append(" ".join(argv))
            return mock.Mock(returncode=0, output="")
        with mock.patch.object(heavy, "slot", slot), mock.patch.object(supervisor, "run_command", run):
            ok, detail = sup._run_acceptance_command(self.doc(), self.tree)
        self.assertTrue(ok, detail)
        self.assertEqual(waits, ["true", "echo new"])
        self.assertEqual(len(ran), 1)
        self.assertIn("echo new", ran[0])

    def test_acceptance_starts_the_present_services_after_a_wait_for_gate(self):
        sup = self.start({**task("a"), "services": ["mongo"]})
        self.agent(sup)
        asked = []

        def up(tid, names, *a, **kw):
            asked.append(list(names))
            if len(asked) == 1:
                self.store.commit("task.override", Changes().set("plan", "tasks", "a", "services", ["mongo", "redis"]))
                raise supervisor.services_mod.ServiceError("GATE is full")
            raise supervisor.services_mod.ServiceError("end of the test")
        sup.services_config = mock.Mock(services={}, home_allow=[])
        sup.services = mock.Mock(up=up)
        sup._services_for = mock.Mock()
        sup._service_room = lambda *a, **kw: supervisor.contextlib.nullcontext()
        sup._is_transient_gate_refusal = lambda text: "GATE" in text
        sup._sleep_gate_backoff = lambda *a: 0.0
        sup._run_acceptance_command(self.doc(), self.tree)
        self.assertEqual(asked, [["mongo"], ["mongo", "redis"]])

    def test_a_path_that_a_peer_holds_is_refused_as_before(self):
        sup = self.start(task("a"), task("b", owns=[NEW]))
        for tid in ("a", "b"):
            sup._task_lease(tid, wt.create_worktree(self.repo, tid, "main", sup.run_dir / "worktrees"))
        with self.assertRaises(ProtocolError):
            self.send("task.override", owns=["src/a.txt", NEW])
        self.assertEqual(self.doc()["owns"], ["src/a.txt"])

    # ---- the review of b89b1cd (2026-12-31) ----

    def one_stage(self, sup):
        """The real task body ends after its first stage."""
        real = sup._run_stage

        def stage(*a):
            try:
                return real(*a)
            finally:
                if self.doc()["status"] not in ("paused", "skipped", "merged", "request"):
                    sup._stopping = "quit"
        sup._run_stage = stage

    def keyed(self, sup, seen):
        """Run the implement stage and return (stored key, key of the record at each call of `seen`)."""
        hits = []
        real = sup._record_hit
        sup._record_hit = lambda tid, key, *a, **kw: hits.append(key) or real(tid, key, *a, **kw)
        keys, taskkey, stage = [], sup._taskkey, sup._run_stage
        args = []
        sup._taskkey = lambda *a: args.append(a) or taskkey(*a)

        def one(doc, st, *a):
            if st.name != "implement":
                sup._stopping = "quit"
                return False, "end of the test", None
            keys.append(taskkey(*args[-1]))
            got = stage(doc, st, *a)
            keys.append(taskkey(*args[-1]))
            return got
        sup._run_stage = one
        with seen:
            sup._run_task_body("a")
        self.assertEqual(len(hits), 1)
        self.assertNotEqual(keys[0], keys[1])
        return hits[0], keys

    def test_a_pass_after_a_slot_wait_has_the_key_of_the_record_that_the_session_used(self):
        sup = self.start(level="vibe")
        self.agent(sup)
        sent = []

        def wait(*a, **kw):
            if not sent:
                sent.append(self.change())
            return models.Choice("glm", "glm-5-4", "S"), mock.Mock()
        sup._reserve_model_slot = lambda *a, **kw: True
        sup._select_with_slot = wait
        key, (_, new) = self.keyed(sup, supervisor.contextlib.nullcontext())
        self.assertEqual(key, new)

    def test_a_pass_after_a_new_brief_has_the_key_of_the_new_record(self):
        sup = self.start(level="vibe")
        self.agent(sup)
        sup._select_with_slot = lambda *a, **kw: (models.Choice("glm", "glm-5-4", "S"), mock.Mock())
        key, (_, new) = self.keyed(sup, self.late(sup, self.change))
        self.assertEqual(len(self.seen), 2)
        self.assertEqual(key, new)

    def test_a_change_during_the_live_session_keeps_the_key_of_the_old_record(self):
        sup = self.start(level="vibe")
        self.agent(sup)
        sup._select_with_slot = lambda *a, **kw: (models.Choice("glm", "glm-5-4", "S"), mock.Mock())
        real = sup.tmux.open
        sup.tmux.open = lambda *a: self.change() or real(*a)
        key, (old, _) = self.keyed(sup, supervisor.contextlib.nullcontext())
        self.assertEqual(key, old)

    STOPS = {"paused": lambda self, sup: self.send("task.pause"), "skipped": lambda self, sup: self.send("task.skip"),
             "merged": lambda self, sup: sup._task_update("a", status="merged"),
             "request": lambda self, sup: sup._task_update("a", status="request")}

    def stopped(self, wait, arm):
        """Each new status during `wait` stops the start and leaves nothing behind."""
        for status, act in self.STOPS.items():
            with self.subTest(wait=wait, status=status):
                case = type(self)("test_a_review_reads_the_present_task")
                case.setUp()
                try:
                    sup = case.start(level="vibe")
                    case.agent(sup)
                    opened, slots, ended = [], [], []
                    real_open, real_end = sup.tmux.open, sup._end_task_services
                    sup.tmux.open = lambda *a: opened.append(a) or real_open(*a)
                    sup._end_task_services = lambda tid: ended.append(tid) or real_end(tid)
                    case.one_stage(sup)
                    with arm(case, sup, lambda: act(case, sup), slots):
                        sup._run_task("a")
                    doc = case.doc()
                    self.assertEqual((doc["status"], doc.get("attempts") or 0, opened), (status, 0, []))
                    self.assertFalse((doc.get("stages") or {}).get("implement"), "no result of a stage that did not run")
                    self.assertEqual((sup.tracking.count_dispatches("a"), sup._live_sessions(), set(ended)), (0, [], {"a"}))
                    self.assertTrue(all(s.release.called for s in slots), "a slot stays taken")
                    self.assertFalse(getattr(sup, "_reserved_slots", {}))
                    if status != "merged":          # `record_merge` releases the lease of a real merge
                        self.assertEqual([r for r in sup.tracking.fleet()["leases"] if r["released_at"] is None], [])
                finally:
                    case.doCleanups()

    def test_a_stop_during_the_wait_for_services(self):
        def arm(case, sup, act, slots):
            sup._start_task_services = lambda tid, tree: act()
            return supervisor.contextlib.nullcontext()
        self.stopped("services", arm)

    def test_a_stop_during_the_wait_for_a_slot(self):
        def arm(case, sup, act, slots):
            sup._reserve_model_slot = lambda *a, **kw: True
            sup.model_slots.try_acquire_priority = lambda *a, **kw: None
            sup._slot_poll_interval = 0.02
            sent = []

            def poll(_s):
                if not sent:
                    sent.append(act())
            return mock.patch.object(supervisor.time, "sleep", poll)
        self.stopped("slot", arm)

    def test_a_stop_before_the_session_starts(self):
        def arm(case, sup, act, slots):
            slots.append(mock.Mock())
            sup._reserve_model_slot = lambda *a, **kw: True
            sup._select_with_slot = lambda *a, **kw: (models.Choice("glm", "glm-5-4", "S"), slots[0])
            return case.late(sup, act)
        self.stopped("start", arm)

    def test_a_stop_during_the_wait_for_the_lease(self):
        for status in ("paused", "skipped", "request"):
            with self.subTest(status):
                case = type(self)("test_a_review_reads_the_present_task")
                case.setUp()
                try:
                    sup = case.start(task("a"), task("b", owns=["src/a.txt"]), level="vibe")
                    sup._task_lease("b", wt.create_worktree(case.repo, "b", "main", sup.run_dir / "worktrees"))
                    real, sent, stages = self.store_wait(case), [], []

                    def wait(*a):
                        if not sent:
                            sent.append(self.STOPS[status](case, sup))
                            sup.tracking.release("b", reason="done", abandon=True, repository=case.repo)
                        return real(*a)
                    case.store.wait = wait
                    took = []
                    take = sup._take_lease
                    sup._take_lease = lambda *a: take(*a) and (took.append(a) or True)
                    sup._run_stage = lambda *a: stages.append(a) or (False, "x", None)
                    sup._run_task("a")
                    self.assertEqual((case.doc()["status"], stages, took), (status, [], []))
                finally:
                    case.doCleanups()

    @staticmethod
    def store_wait(case):
        return case.store.wait

    def test_a_stop_during_the_wait_for_the_heavy_slot(self):
        for status, act in self.STOPS.items():
            with self.subTest(status):
                case = type(self)("test_a_review_reads_the_present_task")
                case.setUp()
                try:
                    sup = case.start(level="vibe")
                    case.agent(sup)
                    case.store.commit("t", Changes().set("plan", "tasks", "a", "resume_after", "acceptance"))
                    ran = []
                    run = mock.Mock(side_effect=lambda *a, **kw: ran.append(a) or mock.Mock(returncode=0, output=""))
                    case.one_stage(sup)

                    def slot(command, **kw):
                        act(case, sup)
                        return supervisor.contextlib.nullcontext(True)
                    with mock.patch.object(heavy, "slot", slot), mock.patch.object(supervisor, "run_command", run):
                        ok, _, _ = sup._run_stage(case.doc(), rigor.Stage("acceptance", "acceptance", "a"), "vibe", case.tree, [])
                    self.assertEqual((ok, ran, case.doc()["status"], "a" in sup._gate_paused), (False, [], status, True))
                finally:
                    case.doCleanups()

    def test_a_stopped_gate_is_no_failed_review(self):
        sup = self.start({**task("a"), "tier": 2}, level="high")
        self.agent(sup)
        (self.tree / "src").mkdir(exist_ok=True)
        (self.tree / "src/a.txt").write_text("changed\n")
        wt.commit_all(self.tree, "work")

        def wait(*a, **kw):
            if self.doc()["status"] != "paused":
                self.send("task.pause")
            return models.Choice("glm", "glm-5-4", "S"), mock.Mock()
        sup._select_with_slot = wait
        sup.model_slots.try_acquire = lambda *a, **kw: None
        self.assertFalse(sup._parallel_gate_fanout(self.doc(), "high", self.tree, [])[0])
        doc = self.doc()
        self.assertEqual((doc.get("stages") or {}, doc.get("failed_gates") or [], doc.get("review_rounds") or 0), ({}, [], 0))

    def test_a_quick_resume_starts_no_session_without_a_slot(self):
        sup = self.start(level="vibe")
        self.agent(sup)
        sup.model_slots.try_acquire_priority = lambda *a, **kw: None
        real = sup._halted

        def halted(tid, *a):
            got = real(tid, *a)
            if got:
                self.send("task.resume")
            return got
        sup._halted = halted
        with mock.patch.object(supervisor.time, "sleep", lambda s: self.send("task.pause")):
            ok, _, _ = sup._agent_stage(self.doc(), rigor.Stage("implement", "implement", "i"), self.tree, [])
        self.assertEqual((ok, self.seen, "a" in sup._gate_paused), (False, [], True))

    def test_a_pause_of_the_run_counts_no_attempt_and_the_task_can_start_again(self):
        sup = self.start(level="vibe")
        self.agent(sup)
        sup._select_with_slot = lambda *a, **kw: (models.Choice("glm", "glm-5-4", "S"), mock.Mock())
        real = sup._refuse_start

        def refuse(tid):
            got = real(tid)
            sup._operator_paused = False         # the resume comes at once
            return got
        sup._refuse_start = refuse
        with self.late(sup, lambda: setattr(sup, "_operator_paused", True)):
            sup._run_task("a")
        doc = self.doc()
        self.assertEqual((doc["status"], doc.get("attempts") or 0, doc.get("stages") or {}), ("ready", 0, {}))

    def test_a_skip_during_a_wait_of_the_live_thread_frees_the_lease_at_its_end(self):
        sup = self.start(level="vibe")

        def wait(tid, tree):
            thread = threading.Thread(target=self.send, args=("task.skip",))     # the command has its own thread
            thread.start()
            thread.join()
            self.assertEqual(len(live()), 1, "the live thread keeps its lease")

        def live():
            return [r for r in sup.tracking.fleet()["leases"] if r["released_at"] is None]
        sup._start_task_services = wait
        sup._running["a"] = threading.current_thread()
        sup._run_task("a")
        self.assertEqual((self.doc()["status"], live()), ("skipped", []))

    def test_a_pause_or_a_skip_between_the_test_and_the_write_of_the_thread_waits(self):
        """A stage start and an infrastructure fault test the status and write a new one in one step."""
        starts = {"stage": lambda sup: sup._run_stage(self.doc(), rigor.Stage("x", "verify", "x"), "vibe", self.tree, []),
                  "fault": lambda sup: sup._defer_infra_fault("a", None, "implement", "x", "x")}
        for name, begin in starts.items():
            for kind, status in (("task.pause", "paused"), ("task.skip", "skipped")):
                with self.subTest(name, status=status):
                    case = type(self)("test_a_review_reads_the_present_task")
                    case.setUp()
                    try:
                        sup = case.start(level="vibe")
                        self.doc, self.tree, threads, real = case.doc, case.repo, [], sup._halted

                        def halted(tid, *a):
                            got = real(tid, *a)
                            if not threads:
                                threads.append(threading.Thread(target=case.send, args=(kind,), daemon=True))
                                threads[0].start()
                                threads[0].join(0.4)
                            return got
                        sup._halted = halted
                        sup._agent_stage = lambda *a, **kw: (False, "x", None)
                        begin(sup)
                        threads[0].join(10)
                        self.assertEqual(case.doc()["status"], status)
                    finally:
                        del self.doc
                        case.doCleanups()

    def test_a_fault_after_a_pause_or_a_skip_keeps_the_status(self):
        """The pause comes after the fault read the record. At the limit no request replaces it."""
        for faults in (0, rigor.INFRA_FAULT_LIMIT - 1):
            for kind, status in (("task.pause", "paused"), ("task.skip", "skipped")):
                with self.subTest(faults=faults, status=status):
                    case = type(self)("test_a_review_reads_the_present_task")
                    case.setUp()
                    try:
                        sup = case.start()
                        sup._task_update("a", status="running", infra_faults=faults)
                        with mock.patch.object(rigor, "infra_retry_delay", lambda n: case.send(kind) and 60.0):
                            sup._defer_infra_fault("a", None, "implement", "x", "x")
                        doc = case.doc()
                        self.assertEqual((doc["status"], doc.get("retry_keeps_files"), doc["infra_faults"]),
                                         (status, None, faults + 1))
                        self.assertEqual(self.requests(case), {})
                    finally:
                        case.doCleanups()

    @staticmethod
    def requests(case):
        return case.store.read("/requests") or {}

    def test_a_change_in_a_short_retry_wait_keeps_the_files_and_reaches_the_next_brief(self):
        sup = self.start(level="vibe")
        self.agent(sup)
        sup._select_with_slot = lambda *a, **kw: (models.Choice("glm", "glm-5-4", "S"), mock.Mock())
        sup._reserve_model_slot = lambda *a, **kw: True

        def leases():
            return [(r["id"], r["owns"]) for r in sup.tracking.fleet()["leases"] if r["released_at"] is None]
        self.one_stage(sup)
        sup._take_lease("a", self.tree)
        sup._defer_infra_fault("a", None, "implement", supervisor.WINDOW_CLOSED, "x")
        sup._release_paused_lease("a")
        (lease, owns), = leases()
        self.assertEqual(owns, ["src/a.txt"])
        self.change()
        sup._release_paused_lease("a")          # as each pass of the scheduler does
        self.assertEqual([(i, sorted(o)) for i, o in leases()], [(lease, sorted(["src/a.txt", NEW]))])
        self.assertTrue(self.doc()["retry_keeps_files"])
        sup._run_task("a")
        self.assert_fresh(self.seen[0])
        self.assertIn(NEW, self.seen[0]["owns"])
        self.assertEqual(self.doc().get("attempts") or 0, 0)

    def test_an_error_after_a_skip_keeps_the_skip(self):
        sup = self.start()

        def body(tid):
            self.send("task.skip")
            raise wt.GitError("late")
        sup._run_task_body = body
        sup._run_task("a")
        self.assertEqual(self.doc()["status"], "skipped")

    def test_acceptance_runs_with_no_service_after_the_list_is_cleared(self):
        sup = self.start({**task("a"), "services": ["mongo"]})
        self.agent(sup)
        asked = []

        def up(tid, names, *a, **kw):
            asked.append(list(names))
            self.send("task.override", services=[])
            raise supervisor.services_mod.ServiceError("GATE is full")
        sup.services_config = mock.Mock(services={}, home_allow=[])
        sup.services = mock.Mock(up=up)
        sup._services_for = mock.Mock()
        sup._service_room = lambda *a, **kw: supervisor.contextlib.nullcontext()
        sup._is_transient_gate_refusal = lambda text: "GATE" in text
        sup._sleep_gate_backoff = lambda *a: 0.0 if len(asked) < 3 else setattr(sup, "_stopping", "quit") or 0.0
        with mock.patch.object(heavy, "slot", lambda *a, **kw: supervisor.contextlib.nullcontext(True)), \
                mock.patch.object(supervisor, "run_command", return_value=mock.Mock(returncode=0, output="")) as run:
            ok, detail = sup._run_acceptance_command(self.doc(), self.tree)
        self.assertEqual((asked, ok, run.call_count), ([["mongo"]], True, 1), detail)

    def peer(self, sup):
        """A live peer run of the same repository. Its task `p` holds NEW."""
        root = sup.run_dir.parent / "peer-invented"
        root.mkdir()
        store = supervisor.Store(root / "run.db", {"run": {"id": "peer-invented", "target": str(self.repo)}, "timeline": [],
                                                   "plan": {"tasks": {"p": {"id": "p", "status": "running", "owns": [NEW]}}}})
        self.addCleanup(store.close)
        (root / "control.json").write_text(json.dumps({"pid": supervisor.os.getpid()}))
        track = supervisor.Tracking(root / "fleet.db")
        self.addCleanup(track.close)
        tree = root / "p"
        tree.mkdir()
        track.create_task(task_id="p", title="p", owns=[NEW], branch="jbi/p", worktree=tree, base_commit="0" * 40, node="x")
        track.dispatch("p", session_id="s-p", owns=[NEW], branch="jbi/p", worktree=tree)

    def test_a_path_of_a_peer_run_does_not_reach_a_task_that_holds_its_lease(self):
        sup = self.start(task("a", owns=["src/a.txt", "src/b.txt"]))
        sup._task_lease("a", wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees"))
        self.peer(sup)
        with self.assertRaisesRegex(ProtocolError, "peer-invented:p"):
            self.send("task.override", owns=["src/a.txt", NEW])
        self.assertEqual(self.doc()["owns"], ["src/a.txt", "src/b.txt"])
        self.send("task.override", owns=["src/a.txt"])          # a path that no peer holds is free
        self.assertEqual(self.doc()["owns"], ["src/a.txt"])

    def test_a_task_with_no_lease_waits_for_the_peer_run(self):
        sup = self.start(level="vibe")
        self.peer(sup)
        self.send("task.override", owns=["src/a.txt", NEW])
        sup._run_stage = mock.Mock()
        sup._run_task("a")
        sup._run_stage.assert_not_called()
        self.assertIn(NEW, self.doc()["owns"])

    def test_the_spec_says_what_the_brief_says(self):
        """The paths change after the brief and change back before the session starts."""
        sup = self.start()
        self.agent(sup)
        real = sup._store_lite_spec

        def spec(*a, **kw):
            self.send("task.override", owns=["src/a.txt", NEW])
            try:
                return real(*a, **kw)
            finally:
                self.send("task.override", owns=["src/a.txt"])
        sup._store_lite_spec = spec
        self.assertTrue(self.stage(sup)[0])
        self.assertEqual([s["owns"] for s in self.seen], [["src/a.txt"]])
        self.assertNotIn(NEW, self.seen[0]["brief"])


del _RunFixture

if __name__ == "__main__":
    unittest.main()
