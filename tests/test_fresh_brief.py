"""A change of a task during a wait reaches the next session (2026-12-31: W04-B8 got a brief without two of its files)."""
from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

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


del _RunFixture

if __name__ == "__main__":
    unittest.main()
