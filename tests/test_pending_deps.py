"""`pending_deps`: a task that waits on an unmerged task outside the file starts paused, with its whole
downstream chain, so a wave file loads without claiming the outside task has merged."""
import json
import unittest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import dag_loader, waves


def dag(**root):
    tasks = [
        {"id": "A", "title": "a", "goal": "g", "deps": ["OUT-1"], "acceptance": "true"},
        {"id": "B", "title": "b", "goal": "g", "deps": ["A"], "acceptance": "true"},
        {"id": "C", "title": "c", "goal": "g", "deps": ["DONE-1"], "acceptance": "true"},
    ]
    return json.dumps({"project": "p", "tasks": tasks, **root})


class PendingDeps(unittest.TestCase):
    def test_a_task_on_a_pending_dep_and_its_downstream_start_paused_with_a_hold(self):
        plan = dag_loader.load(dag(completed_deps=["DONE-1"], pending_deps=["OUT-1"]))
        tasks = plan["tasks"]
        self.assertEqual([tasks[t]["status"] for t in "ABC"], ["paused", "paused", "ready"])
        self.assertEqual(tasks["B"]["hold"], "waits for OUT-1 to merge")
        self.assertEqual(tasks["A"]["upstream_deps"], ["OUT-1"])
        self.assertEqual(tasks["A"]["deps"], [])

    def test_a_v2_dag_may_name_pending_deps(self):
        # Verifier LOW finding: the v2 schema refused the field.
        from pathlib import Path
        doc = json.loads((Path(__file__).parent / "fixtures" / "dag_v2_valid.json").read_text())
        doc["pending_deps"] = ["OUT-1"]
        doc["nodes"][0]["tasks"][0]["deps"] = ["OUT-1"]
        plan = dag_loader.load(json.dumps(doc))
        task = next(iter(plan["tasks"].values()))
        self.assertEqual(task["status"], "paused")
        self.assertIn("OUT-1", task["hold"])

    def test_the_scheduler_never_offers_a_held_task(self):
        plan = dag_loader.load(dag(completed_deps=["DONE-1"], pending_deps=["OUT-1"]))
        self.assertEqual(waves.ready_tasks(plan), ["C"])

    def test_without_pending_deps_the_file_is_refused_as_before(self):
        with self.assertRaises(dag_loader.Invalid):
            dag_loader.load(dag(completed_deps=["DONE-1"]))

    def test_a_dag_with_no_pending_deps_compiles_unchanged(self):
        plan = dag_loader.load(dag(completed_deps=["DONE-1", "OUT-1"]))
        tasks = plan["tasks"]
        self.assertEqual([tasks[t]["status"] for t in "ABC"], ["ready", "blocked", "ready"])
        self.assertTrue(all("hold" not in t for t in tasks.values()))

    def test_an_id_in_both_lists_or_in_the_file_is_refused(self):
        with self.assertRaises(dag_loader.Invalid):
            dag_loader.load(dag(completed_deps=["DONE-1", "OUT-1"], pending_deps=["OUT-1"]))
        with self.assertRaises(dag_loader.Invalid):
            dag_loader.load(dag(completed_deps=["DONE-1"], pending_deps=["OUT-1", "A"]))


if __name__ == "__main__":
    unittest.main()
