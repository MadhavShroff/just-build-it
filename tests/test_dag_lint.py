"""dag-lint content checks. Each arm proves a finding fires on its own subject and stays quiet when the
subject is legal, so a check that reads nothing cannot pass."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from jbi.dag_lint import Tree, acceptance_paths, lint_tasks

FILES = ["src/a.ts", "src/b.ts", "app/x/__tests__/a.spec.ts", "scripts/check.sh"]


def task(tid, deps=(), owns=(), acceptance="true", creates=()):
    return {"id": tid, "deps": list(deps), "owns": list(owns), "acceptance": acceptance, "creates": list(creates)}


def codes(tasks):
    return sorted((f.code, f.task, f.path) for f in lint_tasks(tasks, Tree.from_files(FILES)))


class OwnsMissing(unittest.TestCase):
    def test_L001_absent_owned_path_is_a_finding(self):
        self.assertEqual(codes([task("T1", owns=["src/typo.ts"])]), [("L001", "T1", "src/typo.ts")])

    def test_L001_existing_path_glob_and_directory_are_clean(self):
        self.assertEqual(codes([task("T1", owns=["src/a.ts", "src/**", "app/x"])]), [])

    def test_L001_creates_declares_a_new_file(self):
        self.assertEqual(codes([task("T1", owns=["src/new.ts"], creates=["src/new.ts"])]), [])

    def test_L001_ancestor_owner_makes_the_path_legal(self):
        tasks = [task("T1", owns=["src/new.ts"], creates=["src/new.ts"]),
                 task("T2", deps=["T1"], owns=["src/new.ts"])]
        self.assertEqual(codes(tasks), [])

    def test_L001_a_sibling_owner_does_not_make_the_path_legal(self):
        tasks = [task("T1", owns=["src/new.ts"], creates=["src/new.ts"]), task("T2", owns=["src/new.ts"])]
        self.assertIn(("L001", "T2", "src/new.ts"), codes(tasks))


class OwnsUnordered(unittest.TestCase):
    def test_L002_overlap_without_deps_is_a_finding(self):
        tasks = [task("T1", owns=["src/a.ts"]), task("T2", owns=["src/**"])]
        self.assertEqual(codes(tasks), [("L002", "T1", "T2")])

    def test_L002_transitive_deps_order_the_pair(self):
        tasks = [task("T1", owns=["src/a.ts"]), task("T2", deps=["T1"], owns=["src/b.ts"]),
                 task("T3", deps=["T2"], owns=["src/a.ts"])]
        self.assertEqual(codes(tasks), [])

    def test_L002_disjoint_owns_are_clean(self):
        self.assertEqual(codes([task("T1", owns=["src/a.ts"]), task("T2", owns=["src/b.ts"])]), [])


class AcceptancePath(unittest.TestCase):
    def test_L003_missing_test_file_is_a_finding(self):
        acc = "bash scripts/check.sh && node scripts/missing.mjs"
        self.assertEqual(codes([task("T1", acceptance=acc)]), [("L003", "T1", "scripts/missing.mjs")])

    def test_L003_cwd_prefix_resolves_relative_paths(self):
        acc = "yarn --cwd app jest x/__tests__/a.spec.ts"
        self.assertEqual(codes([task("T1", acceptance=acc)]), [])

    def test_L003_a_path_the_task_owns_may_be_new(self):
        acc = "jest app/x/__tests__/new.spec.ts"
        self.assertEqual(codes([task("T1", acceptance=acc, owns=["app/x/__tests__/new.spec.ts"],
                                     creates=["app/x/__tests__/new.spec.ts"])]), [])

    def test_acceptance_paths_skips_flags_urls_and_globs(self):
        self.assertEqual(acceptance_paths("jest --config=a/b.json http://x/y.js 'src/*.ts' -t name src/c.ts"),
                         ["a/b.json", "src/c.ts"])


class GitTree(unittest.TestCase):
    def test_tree_reads_paths_at_the_named_commit_only(self):
        with tempfile.TemporaryDirectory() as d:
            run = lambda *a: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True)
            run("init", "-q")
            Path(d, "src").mkdir()
            Path(d, "src/old.ts").write_text("x")
            run("add", ".")
            run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "1")
            Path(d, "src/later.ts").write_text("y")   # in the worktree, not in the commit
            tree = Tree(Path(d), "HEAD")
            self.assertTrue(tree.exists("src/old.ts") and tree.exists("src"))
            self.assertFalse(tree.exists("src/later.ts"))


if __name__ == "__main__":
    unittest.main()


class DescriptorFile(unittest.TestCase):
    def behaviour(self, file):
        return {"id": "N01-B01", "tests": [{"file": file}]}

    def test_L004_a_descriptor_file_outside_read_only_is_a_finding(self):
        t = {**task("T1"), "behaviours": [self.behaviour("app/x/__tests__/new.spec.ts")]}
        self.assertEqual(codes([t]), [("L004", "T1", "app/x/__tests__/new.spec.ts")])

    def test_L004_and_L003_accept_a_read_only_descriptor_file(self):
        f = "app/x/__tests__/new.spec.ts"
        t = {**task("T1", acceptance=f"jest {f}"), "behaviours": [self.behaviour(f)], "read_only": [f]}
        self.assertEqual(codes([t]), [])


class OwnsElsewhere(unittest.TestCase):
    TREE = ["deep/scripts/census.mjs", "test/a01/helpers/harness.ts"]

    def found(self, owns, **extra):
        t = {**task("T1", owns=[owns]), **extra}
        return [(f.code, f.path) for f in lint_tasks([t], Tree.from_files(self.TREE))]

    def test_L005_a_path_that_lost_a_leading_directory_is_a_finding(self):
        self.assertEqual(self.found("scripts/census.mjs"), [("L005", "scripts/census.mjs")])

    def test_L005_fires_even_when_the_task_says_it_creates_the_file(self):
        self.assertEqual(self.found("scripts/census.mjs", creates=["scripts/census.mjs"]),
                         [("L005", "scripts/census.mjs")])

    def test_L005_clears_only_when_the_task_names_the_existing_file_it_is_not(self):
        # Verifier finding F3: a real new file at a path whose deeper twin exists had no way to clear
        # L005. `creates` alone still does not clear it (R01-B4a); distinct_from must name the twin.
        self.assertEqual(self.found("scripts/census.mjs", creates=["scripts/census.mjs"],
                                    distinct_from={"scripts/census.mjs": "deep/scripts/census.mjs"}), [])
        self.assertEqual(self.found("scripts/census.mjs", creates=["scripts/census.mjs"],
                                    distinct_from={"scripts/census.mjs": "other/scripts/census.mjs"}),
                         [("L005", "scripts/census.mjs")])

    def test_distinct_from_reaches_the_flat_task(self):
        # Verifier finding M2: no test reddened when flatten dropped distinct_from.
        import json as _json
        from jbi import dag_v2
        doc = _json.loads((Path(__file__).parent / "fixtures" / "dag_v2_valid.json").read_text())
        own = doc["nodes"][0]["tasks"][0]["owns"][0]
        own["distinct_from"] = "deep/" + own["path"]
        flat = dag_v2.load(doc)[0]
        self.assertEqual(flat["distinct_from"], {own["path"]: "deep/" + own["path"]})

    def test_L006_a_new_file_with_a_common_name_is_a_same_name_finding(self):
        self.assertEqual(self.found("test/w04/helpers/harness.ts"), [("L006", "test/w04/helpers/harness.ts")])

    def test_L006_is_quiet_when_the_task_declares_the_new_file(self):
        self.assertEqual(self.found("test/w04/helpers/harness.ts", creates=["test/w04/helpers/harness.ts"]), [])

    def test_severity_v1_errors_only_on_L005_v2_on_every_rule_but_L002(self):
        from jbi.dag_lint import ERROR, WARNING, Finding, severity
        f = lambda code: Finding(code, "T1", "m")
        self.assertEqual([severity(f(c), 1) for c in ("L001", "L002", "L005", "L006")],
                         [WARNING, WARNING, ERROR, WARNING])
        self.assertEqual([severity(f(c), 2) for c in ("L001", "L002", "L005", "L006")],
                         [ERROR, WARNING, ERROR, ERROR])
