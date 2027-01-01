"""DAG schema v2 (requirement R1). Each refusal arm breaks exactly one rule of a valid document, and
every arm must be refused. When `jsonschema` is installed, the real validator must give the same
verdict as the standard-library one on every document, so the subset validator cannot drift."""
import copy
import json
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import schema_check

VALID = json.loads((Path(__file__).parent / "fixtures" / "dag_v2_valid.json").read_text())

try:
    import jsonschema
except ImportError:              # the package is optional; the parity arm skips without it
    jsonschema = None


def node(d):
    return d["nodes"][0]


def task(d):
    return node(d)["tasks"][0]


def descriptor(d):
    return node(d)["behaviours"][0]["tests"][0]


BREAKS = {
    "schema version 1": lambda d: d.update(schemaVersion=1),
    "unknown root field": lambda d: d.update(extra=1),
    "base is not a full sha": lambda d: d.update(base="abc123"),
    "no writer record": lambda d: d.update(writer=[]),
    "no nodes": lambda d: d.update(nodes=[]),
    "empty screens list": lambda d: node(d).update(screens=[]),
    "none reason too short": lambda d: node(d).update(screens=[{"none": "n/a"}]),
    "none plus a real entry": lambda d: node(d).update(
        screens=[{"none": "no screen in this node"}, {"none": "a second entry"}]),
    "user summary too short": lambda d: node(d).update(user_summary="short"),
    "architecture_delta missing": lambda d: node(d).pop("architecture_delta"),
    "abstraction without reason": lambda d: node(d)["architecture_delta"]["abstractions"][0].pop("reason"),
    "unknown resource kind": lambda d: node(d)["architecture_delta"]["resources"][0].update(kind="server"),
    "bad change value": lambda d: node(d)["architecture_delta"]["requests"][0].update(change="new"),
    "feature flag default true": lambda d: node(d).update(feature_flag={"name": "x", "default": True}),
    "contract id form": lambda d: node(d)["contracts"][0].update(id="C1"),
    "behaviour not EARS": lambda d: node(d)["behaviours"][0].update(ears="Search works"),
    "user-visible behaviour without after": lambda d: node(d)["behaviours"][0].pop("after"),
    "behaviour without tests": lambda d: node(d)["behaviours"][0].update(tests=[]),
    "descriptor without base failure": lambda d: descriptor(d).pop("base_failure"),
    "descriptor with no assertion": lambda d: descriptor(d).update({"assert": []}),
    "unknown runner": lambda d: descriptor(d).update(runner="mocha"),
    "empty mutants list": lambda d: descriptor(d).update(mutants=[]),
    "owned path without kind": lambda d: task(d)["owns"][0].pop("kind"),
    "owned path is a bare string": lambda d: task(d).update(owns=["src/contacts/search.ts"]),
    "owned path leaves the repo": lambda d: task(d)["owns"][0].update(path="../x.ts"),
    "owned path is absolute": lambda d: task(d)["owns"][0].update(path="/etc/x"),
    "task proves no behaviour": lambda d: task(d).update(behaviours=[]),
    "empty invariants list": lambda d: task(d).update(invariants=[]),
    "goal too short": lambda d: task(d).update(goal="do it"),
    "eta is a boolean": lambda d: task(d).update(eta_s=True),
}


def broken(name):
    doc = copy.deepcopy(VALID)
    BREAKS[name](doc)
    return doc


class SchemaV2(unittest.TestCase):
    def test_the_valid_fixture_passes(self):
        self.assertEqual(schema_check.errors(VALID), [])

    def test_each_single_break_is_refused(self):
        for name in BREAKS:
            with self.subTest(name):
                self.assertNotEqual(schema_check.errors(broken(name)), [], name)

    def test_a_not_user_visible_behaviour_needs_no_before_or_after(self):
        doc = copy.deepcopy(VALID)
        b = node(doc)["behaviours"][0]
        b.update(user_visible=False)
        for key in ("before", "after", "screen"):
            b.pop(key)
        self.assertEqual(schema_check.errors(doc), [])

    def test_a_none_entry_is_accepted_where_the_schema_allows_it(self):
        doc = copy.deepcopy(VALID)
        node(doc).update(screens=[{"none": "this node changes no screen"}])
        self.assertEqual(schema_check.errors(doc), [])

    def test_an_unimplemented_schema_keyword_is_refused(self):
        with self.assertRaises(schema_check.SchemaError):
            schema_check.errors({}, {"type": "object", "anyOf": [{"type": "object"}]})

    @unittest.skipIf(jsonschema is None, "jsonschema is not installed")
    def test_the_real_validator_agrees_on_every_document(self):
        schema = schema_check.load_schema()
        jsonschema.Draft202012Validator.check_schema(schema)
        real = jsonschema.Draft202012Validator(schema)
        docs = {"valid": VALID, **{n: broken(n) for n in BREAKS}}
        for name, doc in docs.items():
            with self.subTest(name):
                self.assertEqual(bool(schema_check.errors(doc)), not real.is_valid(doc), name)


if __name__ == "__main__":
    unittest.main()


from jbi import dag_loader, dag_v2  # noqa: E402
from jbi.dag_lint import Tree, lint_tasks  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "dag_v2_valid.json"


def cross(mutate):
    doc = copy.deepcopy(VALID)
    mutate(doc)
    return dag_v2.cross_check(doc)


class CrossChecks(unittest.TestCase):
    def test_the_valid_fixture_has_no_cross_check_problem(self):
        self.assertEqual(dag_v2.cross_check(VALID), [])

    def test_a_behaviour_proven_by_no_task_is_refused(self):
        def add(d):
            b = copy.deepcopy(node(d)["behaviours"][0])
            b.update(id="N01-B02", case_id="N01-T02")
            b["tests"][0].update(case_id="N01-T02", title="N01-T02 second")
            node(d)["behaviours"].append(b)
        self.assertTrue(any("N01-B02" in p and "exactly one task" in p for p in cross(add)))

    def test_a_behaviour_proven_by_two_tasks_is_refused(self):
        def add(d):
            t = copy.deepcopy(task(d))
            t.update(id="N01-2")
            node(d)["tasks"].append(t)
        self.assertTrue(any("found 2" in p for p in cross(add)))

    def test_a_test_title_without_the_case_id_is_refused(self):
        problems = cross(lambda d: descriptor(d).update(title="search returns only own contacts"))
        self.assertTrue(any("must carry the case id" in p for p in problems))

    def test_unknown_contract_screen_and_resource_ids_are_refused(self):
        def bad(d):
            node(d)["behaviours"][0].update(contracts=["N01-C09"], screen="nowhere")
            node(d)["architecture_delta"]["requests"][0].update(to="ghost")
        problems = " ".join(cross(bad))
        for needle in ("unknown contract N01-C09", "unknown screen nowhere", "unknown resource ghost"):
            self.assertIn(needle, problems)


class LoaderV2(unittest.TestCase):
    def test_the_loader_flattens_a_v2_node_into_tasks_with_every_v2_field(self):
        t = dag_loader.load(FIXTURE)["tasks"]["N01-1"]
        self.assertEqual(t["owns"], ["src/contacts/search.ts"])
        self.assertEqual(t["creates"], ["src/contacts/search.ts"])
        self.assertEqual(t["owns_spec"][0]["kind"], "create")
        self.assertEqual([b["id"] for b in t["behaviours"]], ["N01-B01"])
        self.assertEqual(t["node"], "N01")

    def test_the_loader_refuses_a_v2_document_that_breaks_the_schema(self):
        doc = copy.deepcopy(VALID)
        task(doc)["owns"][0].pop("kind")
        with self.assertRaises(dag_loader.Invalid) as caught:
            dag_loader.load(json.dumps(doc))
        self.assertIn("missing required field 'kind'", str(caught.exception))

    def test_a_v1_document_still_loads_unchanged(self):
        v1 = {"project": "p", "tasks": [{"id": "A", "title": "a", "goal": "g", "deps": [],
                                          "acceptance": "true", "owns": ["x.py"]}]}
        self.assertEqual(dag_loader.load(json.dumps(v1))["tasks"]["A"]["owns"], ["x.py"])

    def test_lint_accepts_a_v2_create_path_and_flags_a_v2_edit_path_that_is_absent(self):
        tasks = list(dag_loader.load(FIXTURE)["tasks"].values())
        self.assertEqual(lint_tasks(tasks, Tree.from_files([])), [])
        tasks[0] = {**tasks[0], "creates": []}
        self.assertEqual([f.code for f in lint_tasks(tasks, Tree.from_files([]))], ["L001"])
