"""dag-lint R15 lock-in rules L019 to L025 (founder order 2026-12-05). Each rule has a positive arm on
its real case (reduced to a minimal task) and a negative arm on the corrected task."""
import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import dag_lint
from jbi.dag_lint import Tree, lint_tasks, questions, severity

SERVICES = {"version": 1, "services": {"mongo": {"kind": "container", "image": "mongo:7", "port": 27017,
                                                  "export": {"A01_MONGO_URI": "{uri}"}}}}
JEST_A03 = {"rootDir": "..", "testRegex": "test/a03/.*\\.e2e-spec\\.ts$"}
FILES = {
    "be/test/jest-a03.json": json.dumps(JEST_A03),
    "be/test/a03/setup.e2e-spec.ts": "it('A03-T12 works', () => {});",
    "ui/e2e/a03/playwright.config.ts": "export default { testDir: '.' };",
    "ui/e2e/a03/life.spec.ts": "test('A03-T12 browser', () => {});",
    "be/src/w02/w02.spec.ts": "it('W02-T16 reconnect', () => {});",
    "src/a.ts": "x",
    ".jbi/services.json": json.dumps(SERVICES),
}


def make_repo(root: Path, files: dict) -> Tree:
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)
    run("init", "-q", "-b", "main")
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    run("add", "-A")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "1")
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                         check=True).stdout.strip()
    return Tree(root, sha)


def task(tid="T1", **kw):
    base = {"id": tid, "deps": [], "owns": ["src/a.ts"], "acceptance": "true", "goal": "Do the work."}
    base.update(kw)
    return base


class LockIn(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tree = make_repo(Path(tmp.name), FILES)

    def found(self, *tasks, code):
        return [f for f in lint_tasks(list(tasks), self.tree) if f.code == code]


class L019(LockIn):
    def test_typecheck_only_acceptance_with_case_ids_fires(self):       # W02-B5
        t = task("W02-B5", acceptance="yarn --cwd be tsc --noEmit",
                 done_criteria=["Pass W02-T16 and W02-T19."], test_cases=["W02-T16: reconnect"])
        self.assertEqual([f.path for f in self.found(t, code="L019")], ["W02-T16,W02-T19"])

    def test_acceptance_runs_the_suite_that_holds_the_id(self):
        t = task("W02-B5", acceptance="yarn --cwd be jest src/w02/w02.spec.ts", done_criteria=["Pass W02-T16."])
        self.assertEqual(self.found(t, code="L019"), [])

    def test_config_selects_files_but_none_holds_the_id(self):           # A03-B8 backend half
        t = task("A03-B8", acceptance="yarn --cwd be jest --config test/jest-a03.json",
                 done_criteria=["Pass A03-T99."])
        self.assertEqual([f.path for f in self.found(t, code="L019")], ["A03-T99"])

    def test_config_selects_a_file_that_holds_the_id(self):
        t = task("A03-B8", acceptance="yarn --cwd be jest --config test/jest-a03.json",
                 done_criteria=["Pass A03-T12."])
        self.assertEqual(self.found(t, code="L019"), [])

    def test_browser_criteria_without_a_browser_suite_fire(self):        # A03-B8 UI half
        t = task("A03-B8", owns=["ui/e2e/a03/**"], acceptance="yarn --cwd be jest --config test/jest-a03.json",
                 done_criteria=["Pass A03-T12 on Chromium and WebKit."])
        self.assertEqual([f.path for f in self.found(t, code="L019")], ["playwright"])

    def test_browser_criteria_with_playwright_are_clean(self):
        t = task("A03-B8", owns=["ui/e2e/a03/**"],
                 acceptance="yarn --cwd be jest --config test/jest-a03.json && "
                            "yarn --cwd ui playwright test --config e2e/a03/playwright.config.ts",
                 done_criteria=["Pass A03-T12 on Chromium and WebKit."])
        self.assertEqual(self.found(t, code="L019"), [])


class L020(LockIn):
    def test_astra_review_rounds_fire(self):                              # A03-B8
        t = task("A03-B8", goal="Configure the suite and complete two high-effort Astra review rounds.")
        f = self.found(t, code="L020")
        self.assertEqual(len(f), 1)
        self.assertIn("Opus 5.5", f[0].default)

    def test_own_review_file_fires(self):
        self.assertEqual(len(self.found(task(goal="Build it, then write a review file for the work."), code="L020")), 1)

    def test_runtime_review_stages_wording_is_clean(self):
        t = task(goal="The runtime's review stages (two independent Opus 5.5 rounds) are the reviews; "
                      "do not write a review file yourself. Never use a Codex review.")
        self.assertEqual(self.found(t, code="L020"), [])


class L021(LockIn):
    def test_fixture_provider_with_no_builder_fires(self):                # I02-B6a
        t = task("I02-B6a", goal="Run the cases against the real stack with the fixture provider.")
        self.assertEqual([f.path for f in self.found(t, code="L021")], ["fixture provider"])

    def test_a_task_that_creates_it_clears_the_finding(self):
        t = task("I02-B6a", goal="Run the cases with the fixture provider.")
        b = task("I02-B5", owns=["src/fixture-provider.ts"], creates=["src/fixture-provider.ts"])
        self.assertEqual(self.found(t, b, code="L021"), [])

    def test_a_service_of_that_name_clears_the_finding(self):
        files = dict(FILES, **{".jbi/services.json": json.dumps({"services": {"fixture-provider": {"export": {}}}})})
        with tempfile.TemporaryDirectory() as d:
            tree = make_repo(Path(d), files)
            t = task(goal="Use the fixture provider.")
            self.assertEqual([f for f in lint_tasks([t], tree) if f.code == "L021"], [])


class L022(LockIn):
    def test_each_open_decision_phrase_fires(self):
        for text in ("The value is TBD.", "Either use Redis or Mongo.", "Ask the founder which one.",
                     "Founder to confirm the name.", "Ship it if approved.", "Pick option A or B.",
                     "Which store do we use?", "The executor decides whether to retry."):
            with self.subTest(text=text):
                self.assertEqual(len(self.found(task(goal=text), code="L022")), 1)

    def test_a_locked_choice_is_clean(self):
        t = task(goal="Use Redis for the queue. The decided store is Mongo.", done_criteria=["The suite passes."])
        self.assertEqual(self.found(t, code="L022"), [])


class L023(LockIn):
    def test_named_secret_without_needs_env_fires(self):                  # I02-B6b
        t = task("I02-B6b", goal="Use GOOGLE_CLIENT_SECRET and I02_GMAIL_REFRESH_TOKEN with the real accounts.")
        self.assertEqual([f.path for f in self.found(t, code="L023")], ["GOOGLE_CLIENT_SECRET,I02_GMAIL_REFRESH_TOKEN"])

    def test_needs_env_clears_it(self):
        t = task("I02-B6b", goal="Use GOOGLE_CLIENT_SECRET.", needs_env=["GOOGLE_CLIENT_SECRET"])
        self.assertEqual(self.found(t, code="L023"), [])

    def test_secret_in_the_base_test_file_fires(self):
        files = dict(FILES, **{"be/test/live.e2e-spec.ts": "const k = process.env.STRIPE_API_KEY;"})
        with tempfile.TemporaryDirectory() as d:
            tree = make_repo(Path(d), files)
            t = task(acceptance="jest be/test/live.e2e-spec.ts")
            self.assertEqual(len([f for f in lint_tasks([t], tree) if f.code == "L023"]), 1)

    def test_a_service_export_is_not_a_secret_and_a_test_fixture_name_is_clean(self):
        t = task(goal="Read A01_MONGO_URI and TEST_CLIENT_SECRET.", services=["mongo"])
        self.assertEqual(self.found(t, code="L023"), [])


class L024(LockIn):
    def test_owning_ci_machinery_fires(self):                             # D06-B2a
        for own in ("scripts/ci", "scripts/lib/ci-train.sh", ".github/workflows/x.yml"):
            with self.subTest(own=own):
                self.assertEqual(len(self.found(task("D06-B2a", owns=[own]), code="L024")), 1)

    def test_jest_projects_edit_in_package_json_fires(self):
        t = task(owns=["be/package.json"], goal="Add a project to the jest projects list in package.json.")
        self.assertEqual(len(self.found(t, code="L024")), 1)

    def test_declared_ci_machinery_is_clean(self):
        self.assertEqual(self.found(task(owns=["scripts/ci"], ci_machinery=True), code="L024"), [])

    def test_ordinary_paths_and_a_plain_package_edit_are_clean(self):
        t = task(owns=["src/a.ts", "be/package.json"], goal="Bump a dependency.")
        self.assertEqual(self.found(t, code="L024"), [])


class L025(LockIn):
    def test_own_lease_fires(self):                                       # L02-B4b
        t = task("L02-B4b", goal="The processor keeps its own leaseUntil field and its own outbox.")
        self.assertGreaterEqual(len(self.found(t, code="L025")), 1)

    def test_using_the_shared_lease_is_clean(self):
        t = task(goal="Claim work through E01's WorkLeaseService. Delete the processor's own leaseUntil fields.")
        self.assertEqual(self.found(t, code="L025"), [])


class SeverityAndOutput(LockIn):
    def test_severity_table(self):
        mk = lambda c: dag_lint.Finding(c, "T", "m")
        for code in ("L019", "L020", "L022", "L023", "L024"):
            self.assertEqual((severity(mk(code), 2), severity(mk(code), 1)), ("error", "warning"), code)
        for code in ("L021", "L025"):
            self.assertEqual((severity(mk(code), 2), severity(mk(code), 1)), ("warning", "warning"), code)

    def test_questions_cover_only_l020_to_l023_and_carry_the_default(self):
        ts = [task("A", goal="Do it with two Astra review rounds."), task("B", goal="Ship if approved."),
              task("C", owns=["scripts/ci"])]
        out = questions(lint_tasks(ts, self.tree))
        self.assertEqual(len(out), 2)
        self.assertIn("Q1. A (L020)", out[0])
        self.assertIn("Recommended default: Use the Opus 5.5 review stages", out[0])
        self.assertIn("Q2. B (L022)", out[1])
        self.assertNotIn("L024", "".join(out))

    def _run(self, doc, *flags):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d) / "r"
            repo.mkdir()
            tree = make_repo(repo, FILES)
            doc = dict(doc, repo=str(repo), base=tree.commit)
            path = Path(d) / "dag.json"
            path.write_text(json.dumps(doc))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = dag_lint.main([str(path), *flags])
            return rc, out.getvalue()

    def v1(self, *tasks):
        full = [dict(t, title=t["id"], goal=t["goal"] + " (padding for the strict goal length)") for t in tasks]
        return {"schemaVersion": 1, "project": "p", "mode": "existing", "tasks": full}

    def test_cli_questions_flag_prints_numbered_questions_and_exits_nonzero(self):
        rc, out = self._run(self.v1(task("A", goal="Two Astra review rounds.")), "--questions")
        self.assertEqual(rc, 1)
        self.assertIn("Q1. A (L020)", out)

    def test_cli_exit_is_zero_for_a_clean_dag_and_for_no_questions(self):
        rc, out = self._run(self.v1(task("A", goal="Plain work on the file.")), "--questions")
        self.assertEqual(rc, 0)
        self.assertIn("no open founder question", out)

    def test_cli_labels_v1_findings_as_warnings(self):
        rc, out = self._run(self.v1(task("A", goal="Two Astra review rounds.")))
        self.assertIn("WARNING L020", out)
        self.assertEqual(rc, 1)

    def test_main_cli_registers_the_dag_lint_command(self):
        from jbi import cli
        self.assertEqual(cli.parse_args(["dag-lint", "x.json", "--questions"]).command, "dag-lint")


class RealFiles(unittest.TestCase):
    """Read-only run on the live wave files. Prints counts and asserts only that the run completes."""
    REPO = Path("/home/madhavshroff/tangram-workspace")
    EVID = Path.home() / ".tangram-dev/evidence"

    def test_real_dag_counts(self):
        import collections
        sources = {"wave5-original": self.EVID / "wave5-execution-dag.json.bak-2026-12-05",
                   "wave6-original": self.EVID / "wave6-execution-dag.json.bak-2026-12-05",
                   **{f"wave{w}": self.REPO / f".planning/v1-launch/wave{w}-execution-dag.json" for w in (5, 6, 7)}}
        if not (self.REPO / ".git").exists() or not any(p.exists() for p in sources.values()):
            self.skipTest("the real DAG files are not on this machine")
        for name, path in sources.items():
            if not path.exists():
                continue
            try:
                _, found = dag_lint.lint_document_findings(path, repo=self.REPO, base="origin/develop")
            except (subprocess.CalledProcessError, Exception) as exc:      # no base in this clone: report only
                print(f"[real-dag] {name}: not run ({type(exc).__name__})")
                continue
            counts = collections.Counter(f.code for f in found if f.code >= "L019")
            print(f"[real-dag] {name}: {dict(sorted(counts.items()))}")
            if name == "wave5-original":
                by = {(f.code, f.task) for f in found}
                print("[real-dag] W02-B5 L019:", ("L019", "W02-B5") in by, "| A03-B8 L019+L020:",
                      ("L019", "A03-B8") in by and ("L020", "A03-B8") in by)


if __name__ == "__main__":
    unittest.main()
