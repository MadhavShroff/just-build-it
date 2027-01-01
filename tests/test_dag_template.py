"""The v2 template generator (R4). The template must write every field the schema requires and no field
the schema refuses: filling each `fill` marker with a valid value must give a document the schema accepts."""
import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import dag_loader, dag_template, dag_tool, schema_check

BASE = "0123456789abcdef0123456789abcdef01234567"
# One valid value for each rule the template writes, keyed by the field name at the marker's path.
FILL = {
    "model": "claude-opus-5-5", "receipt": "receipts/w.receipt", "spec": "docs/S.md", "plan": "docs/P.md",
    "user_summary": "A user sees each contact's history on the contact page.",
    "screens": [{"id": "contacts", "route": "/contacts", "state": "history"}],
    "components": ["contacts"], "decisions": [{"none": "no cross-file decision in this node"}],
    "resources": [{"id": "api", "kind": "service", "label": "backend", "change": "existing"}],
    "requests": [{"none": "this node adds no request between resources"}],
    "abstractions": [{"none": "this node adds no abstraction to the hierarchy"}],
    "kind": None, "signature": "f(): void", "file": "src/x.ts", "symbol": "f",
    "ears": "WHEN a user opens a contact THE SYSTEM SHALL show its history",
    "user_visible": True, "before": "No history.", "after": "History list.", "screen": "contacts",
    "contracts": None, "title": None, "runner": "jest", "given": "a contact", "when": "open it",
    "then": "history shows", "target": "rows.length", "op": None, "value": 1, "match": "f",
    "symbol_m": "f", "fixtures": [{"none": "the test needs no running service"}], "goal": "Show the contact history.",
    "deps": [], "path": "src/x.ts", "source": "hand", "read_only": ["src/__tests__/x.spec.ts"],
    "services": [{"none": "the acceptance needs no running service"}], "acceptance": "jest src/__tests__/x.spec.ts",
    "invariants": [{"none": "no rule beyond the behaviours in this task"}], "complexity": "S", "effort": "S",
    "feature_flag": {"name": "contactHistory", "default": False},
    "e2e_acceptance": "jest src/__tests__/x.spec.ts", "test_surface": "/contacts",
}


def fill(value, path=""):
    if isinstance(value, dict):
        if set(value) == {"fill"}:
            key = path.rsplit(".", 1)[-1]
            return choose(key, path)
        return {k: fill(v, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, f"{path}[{i}]") for i, v in enumerate(value)]
    return value


def choose(key, path):
    if key == "kind":
        return {"owns": "create", "base_failure": "not_implemented", "contracts": "function"}[
            next(p for p in ("owns", "base_failure", "contracts") if p in path)]
    if key == "op":
        return "drop-call" if "mutants" in path else "toBe"
    if key == "title":
        return ("N01-T01 history shows" if "tests" in path else "Contact history")
    if key == "contracts":
        return ["N01-C01"]
    if key == "file":
        return "src/__tests__/x.spec.ts" if "tests" in path and "mutants" not in path else "src/x.ts"
    return copy.deepcopy(FILL[key])


class Template(unittest.TestCase):
    def doc(self, behaviours=1):
        return dag_template.document(project="p", repo=".", base=BASE, node_id="N01", title="Contacts",
                                     behaviours=behaviours)

    def test_a_fresh_skeleton_lists_every_unfilled_field_and_fails_the_schema(self):
        doc = self.doc()
        self.assertGreater(len(list(dag_template.unfilled(doc))), 30)
        self.assertNotEqual(schema_check.errors(doc), [])

    def test_a_filled_skeleton_passes_the_schema_and_the_cross_checks(self):
        doc = fill(self.doc())
        self.assertEqual(list(dag_template.unfilled(doc)), [])
        self.assertEqual(schema_check.errors(doc), [])
        tasks = dag_loader.load(json.dumps(doc))["tasks"]
        self.assertEqual(list(tasks), ["N01-1"])

    def test_every_behaviour_gets_its_own_ids_and_one_task_proves_them_all(self):
        doc = self.doc(behaviours=3)
        node = doc["nodes"][0]
        self.assertEqual([b["id"] for b in node["behaviours"]], ["N01-B01", "N01-B02", "N01-B03"])
        self.assertEqual(node["tasks"][0]["behaviours"], ["N01-B01", "N01-B02", "N01-B03"])
        self.assertTrue(all(b["tests"][0]["case_id"] == b["case_id"] for b in node["behaviours"]))

    def test_reasoning_fields_come_before_conclusion_fields(self):
        node = self.doc()["nodes"][0]
        test = node["behaviours"][0]["tests"][0]
        order = list(test)
        self.assertLess(order.index("then"), order.index("assert"))
        self.assertLess(order.index("given"), order.index("assert"))


class Commands(unittest.TestCase):
    def test_new_v2_resolves_the_base_to_a_full_sha_and_unfilled_exits_1_until_filled(self):
        with tempfile.TemporaryDirectory() as d:
            run = lambda *a: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True)
            run("init", "-q")
            Path(d, "f").write_text("x")
            run("add", ".")
            run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "1")
            out = Path(d, "dag.json")
            self.assertEqual(dag_tool.main(["new-v2", str(out), "--node", "N01", "--title", "T", "--repo", d]), 0)
            doc = json.loads(out.read_text())
            self.assertRegex(doc["base"], r"^[0-9a-f]{40}$")
            self.assertEqual(dag_tool.main(["unfilled", str(out)]), 1)
            out.write_text(json.dumps(fill(doc)))
            self.assertEqual(dag_tool.main(["unfilled", str(out)]), 0)
            self.assertEqual(dag_tool.main(["new-v2", str(out), "--node", "N01", "--title", "T", "--repo", d]), 1)


if __name__ == "__main__":
    unittest.main()
