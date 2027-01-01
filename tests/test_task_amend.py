"""task.amend: an owner ruling changes a live task's goal, done criteria or invariants (2026-12-05)."""
import shutil, tempfile, unittest
from pathlib import Path
import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)


class TaskAmendTest(unittest.TestCase):
    def setUp(self):
        from jbi import protocol, waves
        from jbi.engine import Engine
        from jbi.store import Changes, Store, now
        tmp = Path(tempfile.mkdtemp(prefix="jbi-amend-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        self.store = Store(tmp / "run.db", protocol.initial_state("r-am", now(), name="d", mode="new", target="",
                                                                  max_sessions=1, lanes=1, tmux=""))
        self.addCleanup(self.store.close)
        plan = waves.compile_plan([{"id": "T1", "title": "T1", "goal": "old goal", "deps": [], "acceptance": "true",
                                    "owns": ["src"], "done_criteria": ["Both Astra reviews pass."],
                                    "invariants": ["Any console error fails."]}], 1)
        self.store.commit("plan.updated", Changes().replace("plan", plan).replace("run", "phase", "configure"))
        self.engine = Engine(self.store, completer=None, runtime=None)

    def send(self, payload, cid="c1"):
        return self.engine.submit({"id": cid, "type": "task.amend", "payload": {"task": "T1", **payload}})

    def test_amend_replaces_fields_and_records_the_ruling(self):
        self.send({"reason": "founder: no Astra, use Opus", "done_criteria": ["Two Opus 5.5 reviews pass."],
                   "spec_details": ["Only this part."]})
        self.assertEqual(self.store.read("/plan/tasks/T1/spec_details"), ["Only this part."])
        self.assertEqual(self.store.read("/plan/tasks/T1/done_criteria"), ["Two Opus 5.5 reviews pass."])
        self.assertEqual(self.store.read("/plan/tasks/T1/goal"), "old goal")
        rec = self.store.read("/plan/tasks/T1/amendments")
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0]["before"]["done_criteria"], ["Both Astra reviews pass."])
        self.assertIn("Opus", rec[0]["reason"])

    def test_a_live_implementer_hears_of_the_change(self):
        from types import SimpleNamespace
        from jbi.store import Changes
        told = []
        self.store.commit("run.phase", Changes().replace("run", "phase", "execute"))
        self.engine.runtime = SimpleNamespace(tell_implementer=lambda *a: told.append(a), wake=lambda: None)
        self.send({"reason": "the old line was wrong", "spec_details": ["Use the real loader."]})
        self.assertEqual(told[0][0], "T1")
        self.assertIn("the old line was wrong", told[0][1])
        self.assertIn("Use the real loader.", told[0][1])

    def test_amend_needs_a_reason_and_a_field(self):
        from jbi.protocol import ProtocolError
        with self.assertRaises(ProtocolError):
            self.send({"reason": "", "goal": "x"})
        with self.assertRaises(ProtocolError):
            self.send({"reason": "r"}, "c2")
        self.assertEqual(self.store.read("/plan/tasks/T1/goal"), "old goal")

    def test_second_amend_appends_history(self):
        self.send({"reason": "r1", "goal": "g1"})
        self.send({"reason": "r2", "goal": "g2"}, "c2")
        self.assertEqual(self.store.read("/plan/tasks/T1/goal"), "g2")
        self.assertEqual([a["reason"] for a in self.store.read("/plan/tasks/T1/amendments")], ["r1", "r2"])


if __name__ == "__main__":
    unittest.main()


class TaskAmendAcceptanceTest(TaskAmendTest):
    def test_amend_acceptance_keeps_the_old_command(self):
        self.send({"reason": "run the live suites", "acceptance": "true && echo live"})
        self.assertEqual(self.store.read("/plan/tasks/T1/acceptance"), "true && echo live")
        self.assertEqual(self.store.read("/plan/tasks/T1/amendments")[0]["before"]["acceptance"], "true")

    def test_amend_refuses_an_empty_acceptance(self):
        from jbi.protocol import ProtocolError
        with self.assertRaises(ProtocolError):
            self.send({"reason": "r", "acceptance": "  "})
        self.assertEqual(self.store.read("/plan/tasks/T1/acceptance"), "true")
