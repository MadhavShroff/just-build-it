"""The generated TypeScript types and the named DAG queries (founder, 2026-11-30)."""
import json
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import dag_loader, dag_query, dag_types

FIXTURE = Path(__file__).parent / "fixtures" / "dag_v2_valid.json"


class Types(unittest.TestCase):
    def test_the_committed_dag_d_ts_equals_the_generated_text(self):
        self.assertEqual(dag_types.OUT_PATH.read_text(), dag_types.generate(),
                         "dag.d.ts is stale: run python3 -m jbi.dag_types")

    def test_every_schema_def_becomes_a_named_type(self):
        text = dag_types.generate()
        schema = json.loads(dag_types.SCHEMA_PATH.read_text())
        for key in schema["$defs"]:
            self.assertRegex(text, rf"export (interface|type) {dag_types._name(key)}\b")
        self.assertIn("export interface Dag {", text)

    def test_a_closed_object_gets_no_index_signature_and_an_enum_becomes_a_union(self):
        text = dag_types.generate()
        owned = text.split("export interface Owned {")[1].split("\n}")[0]
        self.assertNotIn("[key: string]", owned)
        self.assertIn('kind: "edit" | "create" | "append" | "generated";', owned)
        self.assertIn("reason?: Text;", owned)


def plan_of(tasks, **root):
    return dag_loader.load(json.dumps({"project": "p", "tasks": tasks, **root}))


def t(tid, deps=(), owns=()):
    return {"id": tid, "title": tid, "goal": "g", "deps": list(deps), "acceptance": "true", "owns": list(owns)}


class Queries(unittest.TestCase):
    PLAN = None

    def setUp(self):
        self.plan = plan_of([t("A", owns=["src/a.ts", "src/shared.ts"]), t("B", ["A"], owns=["src/shared.ts"]),
                             t("C", ["B"], owns=["src/c.ts"]), t("D", ["OUT"], owns=["src/d/**"])],
                            pending_deps=["OUT"])

    def test_owners_matches_files_directories_and_globs(self):
        self.assertEqual(dag_query.run(self.plan, "owners", "src/shared.ts"), ["A", "B"])
        self.assertEqual(dag_query.run(self.plan, "owners", "src/d/x.ts"), ["D"])

    def test_shared_lists_only_paths_held_by_two_or_more_tasks(self):
        self.assertEqual(dag_query.run(self.plan, "shared", None), [{"path": "src/shared.ts", "tasks": ["A", "B"]}])

    def test_deps_walks_both_directions_and_names_outside_deps(self):
        self.assertEqual(dag_query.run(self.plan, "deps", "B"),
                         {"task": "B", "waits_for": ["A"], "needed_by": ["C"], "outside": []})
        self.assertEqual(dag_query.run(self.plan, "deps", "D")["outside"], ["OUT"])

    def test_held_and_untested(self):
        self.assertEqual(dag_query.run(self.plan, "held", None), [{"task": "D", "hold": "waits for OUT to merge"}])
        self.assertEqual(dag_query.run(self.plan, "untested", None), ["A", "B", "C", "D"])

    def test_trace_on_a_v2_dag(self):
        rows = dag_query.run(dag_loader.load(FIXTURE), "trace", None)
        self.assertEqual(rows, [{"behaviour": "N01-B01", "case": "N01-T01", "task": "N01-1",
                                 "tests": ["N01-T01 search returns only contacts of the current Project"]}])
        self.assertEqual(dag_query.run(dag_loader.load(FIXTURE), "untested", None), [])

    def test_an_unknown_query_or_a_missing_argument_is_refused(self):
        with self.assertRaises(KeyError):
            dag_query.run(self.plan, "nope", None)
        with self.assertRaises(KeyError):
            dag_query.run(self.plan, "owners", None)


if __name__ == "__main__":
    unittest.main()
