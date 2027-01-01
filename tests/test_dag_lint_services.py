"""dag-lint L016 service-unlisted (row H, brief jbi-capability-services, 2026-11-30).

The wave 5 case: acceptance read A01_MONGO_URI, the task listed no `mongo`, and nothing set the
name. Each arm fires on its own subject and stays quiet when the subject is legal."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import dag_lint
from jbi.dag_lint import Tree, lint_tasks

SERVICES = {"version": 1, "services": {
    "mongo": {"kind": "container", "image": "mongo:7", "port": 27017, "export": {"A01_MONGO_URI": "{uri}"}},
    "clamd": {"kind": "container", "image": "clamav", "port": 3310,
              "export": {"L01_CLAMD_HOST": "{host}", "L01_CLAMD_PORT": "{port}"}}}}


def repo_at(root: Path, files: dict[str, str]) -> str:
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)
    run("init", "-q", "-b", "main")
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    run("add", "-A")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "1")
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def task(tid="T1", acceptance="true", services=None, read_only=(), behaviours=()):
    out = {"id": tid, "deps": [], "owns": ["src/a.ts"], "acceptance": acceptance, "read_only": list(read_only),
           "behaviours": list(behaviours)}
    if services is not None:
        out["services"] = services
    return out


class L016ServiceUnlisted(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def tree(self, files, with_services=True):
        files = {"src/a.ts": "x", **files}
        if with_services:
            files[".jbi/services.json"] = json.dumps(SERVICES)
        return Tree(self.root, repo_at(self.root, files))

    def codes(self, tasks, tree):
        return [(f.code, f.task, f.path, f.message) for f in lint_tasks(tasks, tree) if f.code == "L016"]

    def test_L016_acceptance_reads_an_exported_variable_of_an_unlisted_service(self):
        tree = self.tree({})
        found = self.codes([task(acceptance='test -n "$A01_MONGO_URI" && jest x')], tree)
        self.assertEqual(len(found), 1, found)
        code, tid, path, message = found[0]
        self.assertEqual((code, tid, path), ("L016", "T1", "A01_MONGO_URI"))
        self.assertIn("'mongo'", message)
        self.assertIn("the acceptance command", message)

    def test_L016_a_read_only_test_file_reads_the_variable(self):
        tree = self.tree({"src/__tests__/a.spec.ts": "const port = process.env.L01_CLAMD_PORT;\n"})
        found = self.codes([task(read_only=["src/__tests__/a.spec.ts"])], tree)
        self.assertEqual([(c, p) for c, _t, p, _m in found], [("L016", "src/__tests__/a.spec.ts")])
        self.assertIn("L01_CLAMD_PORT", found[0][3])
        self.assertIn("'clamd'", found[0][3])

    def test_L016_a_behaviour_test_file_reads_the_variable(self):
        tree = self.tree({"src/__tests__/b.spec.ts": "uri = process.env['A01_MONGO_URI']\n"})
        beh = [{"id": "B1", "tests": [{"file": "src/__tests__/b.spec.ts"}]}]
        found = self.codes([task(behaviours=beh)], tree)
        self.assertEqual([p for _c, _t, p, _m in found], ["src/__tests__/b.spec.ts"])

    def test_L016_follows_the_setup_files_of_a_jest_json_config(self):
        # Verifier G2 (2026-11-30): A03-B6..B9 run `jest --config test/jest-a03.json`, and only its
        # globalSetup reads A01_MONGO_URI. rootDir is relative to the config; --cwd moves both.
        tree = self.tree({
            "app/test/jest-x.json": json.dumps({"rootDir": "..", "globalSetup": "<rootDir>/test/setup.ts",
                                                 "setupFiles": ["./fence.ts"]}),
            "app/test/setup.ts": "const uri = process.env.A01_MONGO_URI;\n",
            "app/test/fence.ts": "const h = process.env.L01_CLAMD_HOST;\n"})
        found = self.codes([task(acceptance="yarn --cwd app jest --config test/jest-x.json --runInBand")], tree)
        self.assertEqual(sorted(p for _, _, p, _ in found), ["app/test/fence.ts", "app/test/setup.ts"])
        listed = self.codes([task(acceptance="yarn --cwd app jest --config test/jest-x.json",
                                  services=["mongo", "clamd"])], tree)
        self.assertEqual(listed, [])

    def test_L016_skips_a_config_that_is_not_json_or_not_in_the_tree(self):
        tree = self.tree({"app/jest.config.js": "module.exports = {globalSetup: 'A01_MONGO_URI'}"})
        self.assertEqual(self.codes([task(acceptance="yarn --cwd app jest --config jest.config.js")], tree), [])
        self.assertEqual(self.codes([task(acceptance="yarn --cwd app jest --config test/absent.json")], tree), [])

    def test_L016_is_quiet_when_the_task_lists_the_service(self):
        tree = self.tree({"src/__tests__/a.spec.ts": "process.env.A01_MONGO_URI\n"})
        self.assertEqual(self.codes([task(acceptance="echo $A01_MONGO_URI", services=["mongo"],
                                          read_only=["src/__tests__/a.spec.ts"])], tree), [])

    def test_L016_is_quiet_with_no_services_json(self):
        tree = self.tree({}, with_services=False)
        self.assertEqual(self.codes([task(acceptance="echo $A01_MONGO_URI")], tree), [])

    def test_L016_is_quiet_for_a_longer_name_and_an_absent_file(self):
        tree = self.tree({})
        self.assertEqual(self.codes([task(acceptance="echo $X_A01_MONGO_URI_2",
                                          read_only=["src/__tests__/new.spec.ts"])], tree), [])

    def test_L016_is_an_error_on_v1_and_v2_through_check(self):
        base = repo_at(self.root, {"src/a.ts": "x", ".jbi/services.json": json.dumps(SERVICES)})
        for version in (1, 2):
            with self.subTest(version=version):
                errors, _warnings = dag_lint.check([task(acceptance="echo $A01_MONGO_URI")], repo=self.root,
                                                   base=base, version=version)
                self.assertEqual([f.code for f in errors], ["L016"])

    def test_L016_reads_services_json_at_the_base_commit_not_the_work_tree(self):
        base = repo_at(self.root, {"src/a.ts": "x"})
        (self.root / ".jbi").mkdir()
        (self.root / ".jbi" / "services.json").write_text(json.dumps(SERVICES))
        errors, _ = dag_lint.check([task(acceptance="echo $A01_MONGO_URI")], repo=self.root, base=base, version=1)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
