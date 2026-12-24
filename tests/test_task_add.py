"""task.add: an owner ruling adds one task to a live plan (2026-12-24)."""
from tests.test_task_amend import TaskAmendTest as _Base
from jbi.protocol import ProtocolError

SPEC = {"id": "T2", "title": "T2", "goal": "connect the domain services to the operator", "deps": ["T1"],
        "acceptance": "yarn test", "owns": ["lib/a.ts"], "done_criteria": ["the spec passes"]}


class TaskAddTest(_Base):
    def add(self, cid="a1", **payload):
        return self.engine.submit({"id": cid, "type": "task.add",
                                   "payload": {"spec": SPEC, "reason": "founder ruling", **payload}})

    def test_the_new_task_waits_for_its_dependency_and_blocks_its_dependents(self):
        self.add()
        self.add("a2", spec={**SPEC, "id": "T3", "deps": ["T1"], "owns": ["lib/b.ts"]}, dependents=["T2"])
        plan = self.store.read("/plan")
        self.assertEqual(plan["order"], ["T1", "T2", "T3"])
        self.assertEqual(plan["tasks"]["T2"]["status"], "blocked")
        self.assertEqual(plan["tasks"]["T2"]["deps"], ["T1", "T3"])
        self.assertIn("T3", plan["waves"][1])

    def test_a_hold_on_another_run_starts_the_task_paused(self):
        self.add(spec={**SPEC, "hold": "waits for S03-B2a to merge"})
        task = self.store.read("/plan/tasks/T2")
        self.assertEqual((task["status"], task["hold"]), ("paused", "waits for S03-B2a to merge"))

    def test_refusals_change_nothing(self):
        bad = [dict(spec={**SPEC, "id": "T1"}), dict(spec={**SPEC, "deps": ["NOPE"]}), dict(spec={**SPEC, "acceptance": "true"}),
               dict(dependents=["T1"]), dict(reason=" ")]
        for n, payload in enumerate(bad):
            with self.subTest(payload=payload), self.assertRaises(ProtocolError):
                self.add(f"b{n}", **payload)
        self.assertEqual(list(self.store.read("/plan/tasks")), ["T1"])


del _Base
