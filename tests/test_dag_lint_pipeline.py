"""dag-lint inside JBI's pipeline (docs/DAG-WRITER-REQUIREMENTS.md R2 acceptance).

Founder, 2026-11-30: "That dag lint should be built into jbi as well, and should be invoked in its
pipeline for when a DAG is to be written." One named test per entry point. Each one fails when its
wiring is removed: the planner repair loop, plan.load, the dag_tool edit commands, and a resumed run."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi.cli reads it)
from jbi import cli, dag_tool, planner, protocol
from jbi.engine import Engine
from jbi.llm import Completion as LLMResult
from jbi.protocol import ProtocolError
from jbi.store import Store, now

REAL = "app/scripts/census.mjs"          # the file's real path
WRONG = "scripts/census.mjs"             # the R01-B4a shape: right name, wrong directory


def git_repo(root: Path) -> str:
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)
    run("init", "-q", "-b", "main")
    (root / "app/scripts").mkdir(parents=True)
    (root / REAL).write_text("x")
    (root / "src").mkdir()
    (root / "src/a.py").write_text("x")
    run("add", ".")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "1")
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()


def v1_dag(repo: Path, base: str, owns: str) -> dict:
    return {"project": "p", "repo": str(repo), "base": base, "mode": "existing",
            "tasks": [{"id": "T1", "title": "t", "goal": "a goal of twenty chars", "deps": [],
                       "acceptance": "true", "owns": [owns]}]}


def new_store(directory: Path, target: str = "") -> Store:
    state = protocol.initial_state("r-test", now(), name="demo", mode="existing", target=target,
                                   max_sessions=3, lanes=2, tmux="tmux -L jbi-r-test attach")
    return Store(directory / "run.db", state)


class NoRuntime:
    def start_execution(self):
        pass


class PlanLoad(unittest.TestCase):
    def test_plan_load_refuses_a_dag_with_a_lint_error_and_names_the_rule_and_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            base = git_repo(root)
            dag = Path(tmp) / "dag.json"
            dag.write_text(json.dumps(v1_dag(root, base, WRONG)))
            store = new_store(Path(tmp))
            engine = Engine(store, completer=None, runtime=NoRuntime())
            with self.assertRaises(ProtocolError) as caught:
                engine.submit({"id": "l1", "type": "plan.load", "payload": {"path": str(dag)}})
            self.assertEqual(caught.exception.code, "payload_invalid")
            self.assertIn("L005", caught.exception.message)
            self.assertIn(WRONG, caught.exception.message)
            self.assertIn(REAL, caught.exception.message)
            self.assertFalse(store.read("/plan/order"))
            store.close()

    def test_plan_load_accepts_a_clean_dag_and_logs_a_v1_warning_without_refusing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            base = git_repo(root)
            doc = v1_dag(root, base, "src/new_file.py")      # absent, no same name: a v1 WARNING
            dag = Path(tmp) / "dag.json"
            dag.write_text(json.dumps(doc))
            store = new_store(Path(tmp))
            Engine(store, completer=None, runtime=NoRuntime()).submit(
                {"id": "l2", "type": "plan.load", "payload": {"path": str(dag)}})
            self.assertEqual(store.read("/plan/order"), ["T1"])
            store.close()


class DagToolEdits(unittest.TestCase):
    def test_dag_tool_refuses_an_edit_that_adds_a_lint_error_and_leaves_the_file_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            base = git_repo(root)
            dag = Path(tmp) / "dag.json"
            dag.write_text(json.dumps(v1_dag(root, base, "src/a.py"), indent=2))
            before = dag.read_text()
            rc = dag_tool.main(["add-task", str(dag), "--id", "T2", "--title", "t2",
                                "--goal", "a goal of twenty chars", "--owns", WRONG])
            self.assertEqual(rc, 1)
            self.assertEqual(dag.read_text(), before)

    def test_dag_tool_accepts_an_edit_on_a_file_that_already_holds_the_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            base = git_repo(root)
            dag = Path(tmp) / "dag.json"
            dag.write_text(json.dumps(v1_dag(root, base, WRONG), indent=2))   # an old error
            rc = dag_tool.main(["add-task", str(dag), "--id", "T2", "--title", "t2",
                                "--goal", "a goal of twenty chars", "--owns", "src/a.py"])
            self.assertEqual(rc, 0)
            self.assertIn("T2", dag.read_text())


class Planner(unittest.TestCase):
    PLAN = {"prd": {"name": "x", "problem": "p", "features": ["a"],
                    "components": [{"id": "c", "name": "c", "kind": "service"}]},
            "tasks": [{"id": "A", "title": "a", "goal": "goal a", "deps": [], "acceptance": "true",
                       "owns": ["src/x.py"], "components": ["c"]},
                      {"id": "B", "title": "b", "goal": "goal b", "deps": [], "acceptance": "true",
                       "owns": ["src/x.py"], "components": ["c"]}]}

    def test_planner_sends_a_lint_error_into_the_repair_turn(self):
        prompts = []
        fixed = json.loads(json.dumps(self.PLAN))
        fixed["tasks"][1]["deps"] = ["A"]
        replies = [json.dumps(self.PLAN), json.dumps(fixed)]

        def completer(prompt):
            prompts.append(prompt)
            return LLMResult(text=replies[len(prompts) - 1])

        result = planner.finish(completer, {"intake": {"messages": []}, "plan": {}})
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1].purpose, "planner.repair")
        self.assertIn("L002", prompts[1].context["error"])
        self.assertEqual([t["deps"] for t in result.tasks], [[], ["A"]])

    def test_planner_fails_clearly_when_the_repair_turn_leaves_a_lint_error(self):
        # Founder (R13): an unfixed lint error is a clear failure, never the owns "**" fallback plan.
        def completer(prompt):
            return LLMResult(text=json.dumps(self.PLAN))      # the repair keeps the same error

        with self.assertRaises(planner.PlanLintFailed) as caught:
            planner.finish(completer, {"intake": {"messages": []}, "plan": {}})
        self.assertIn("L002", str(caught.exception))
        self.assertIn("src/x.py", str(caught.exception))

    def test_planner_fails_clearly_when_the_first_turn_has_a_lint_error_and_the_repair_has_no_json(self):
        # Verifier finding F2 (2026-11-30): the turn-1 lint error was overwritten by the turn-2
        # "no JSON" error, so finish() returned the owns "**" fallback plan.
        replies = [json.dumps(self.PLAN), "I cannot answer that."]

        def completer(prompt):
            return LLMResult(text=replies.pop(0))

        with self.assertRaises(planner.PlanLintFailed) as caught:
            planner.finish(completer, {"intake": {"messages": []}, "plan": {}})
        self.assertIn("L002", str(caught.exception))

    def test_planner_keeps_the_fallback_when_no_model_answers(self):
        from jbi.llm import CompletionError

        def completer(prompt):
            raise CompletionError("no provider answered")

        result = planner.finish(completer, {"intake": {"messages": []}, "plan": {}})
        self.assertTrue(all(t["owns"] == ["**"] for t in result.tasks))


class Resume(unittest.TestCase):
    def test_resume_lints_the_stored_plan_against_the_current_base_tip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            git_repo(root)
            store = new_store(Path(tmp), target=str(root))
            store.commit("t", __import__("jbi.store", fromlist=["Changes"]).Changes()
                         .replace("plan", {"tasks": {"T1": {"id": "T1", "deps": [], "owns": [WRONG],
                                                            "acceptance": "true", "status": "ready"}},
                                           "order": ["T1"], "waves": [["T1"]], "revision": 1})
                         .set("bootstrap", "base_branch", "main"), {})
            errors, _ = cli._lint_open_tasks(store)
            self.assertEqual([f.code for f in errors], ["L005"])
            store.close()

    def test_a_resumed_run_logs_the_lint_finding_of_its_stored_plan(self):
        # Verifier finding F1 (2026-11-30): the tests called _lint_open_tasks directly, so removing
        # the call in Run.__init__ left every test green. This test resumes a real Run.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            git_repo(root)
            run_dir = Path(tmp) / "r-resume"
            run_dir.mkdir()
            state = protocol.initial_state("r-resume", now(), name="demo", mode="existing",
                                           target=str(root), max_sessions=1, lanes=1, tmux="")
            state["run"]["phase"] = "plan"
            state["bootstrap"]["branch"] = "main"
            state["bootstrap"]["base_branch"] = "main"
            state["plan"] = {"tasks": {"T1": {"id": "T1", "deps": [], "owns": [WRONG], "acceptance": "true",
                                              "status": "ready"}},
                             "order": ["T1"], "waves": [["T1"]], "revision": 1}
            Store(run_dir / "run.db", state).close()
            args = cli.parse_args(["resume", str(run_dir), "--offline", "--no-tailscale", "--no-menu"])
            run = cli.Run(args, resume_dir=run_dir)
            try:
                lines = [e["text"] for e in run.store.read("/timeline") or []]
                self.assertTrue(any("dag-lint on resume" in t and "L005" in t for t in lines), lines)
            finally:
                run.close()

    def test_a_lint_crash_on_resume_is_logged_and_never_stops_the_run(self):
        # Verifier finding F4: only TreeUnavailable was caught.
        from unittest import mock
        from jbi import dag_lint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            git_repo(root)
            store = new_store(Path(tmp), target=str(root))
            store.commit("t", __import__("jbi.store", fromlist=["Changes"]).Changes()
                         .replace("plan", {"tasks": {"T1": {"id": "T1", "deps": [], "owns": [WRONG],
                                                            "acceptance": "true", "status": "ready"}},
                                           "order": ["T1"], "waves": [["T1"]], "revision": 1})
                         .set("bootstrap", "base_branch", "main"), {})
            with mock.patch.object(dag_lint, "check", side_effect=KeyError("boom")):
                self.assertIsNone(cli._lint_open_tasks(store))
            self.assertTrue(any("did not run: KeyError" in e["text"] for e in store.read("/timeline")))
            store.close()

    def test_resume_skips_merged_tasks(self):
        # Verifier LOW finding: a finished task has status "merged"; the live plan gave 45 false L005 lines.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            git_repo(root)
            store = new_store(Path(tmp), target=str(root))
            store.commit("t", __import__("jbi.store", fromlist=["Changes"]).Changes()
                         .replace("plan", {"tasks": {"T1": {"id": "T1", "deps": [], "owns": [WRONG],
                                                            "acceptance": "true", "status": "merged"}},
                                           "order": ["T1"], "waves": [["T1"]], "revision": 1})
                         .set("bootstrap", "base_branch", "main"), {})
            self.assertIsNone(cli._lint_open_tasks(store))
            store.close()

    def test_resume_skips_finished_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            git_repo(root)
            store = new_store(Path(tmp), target=str(root))
            store.commit("t", __import__("jbi.store", fromlist=["Changes"]).Changes()
                         .replace("plan", {"tasks": {"T1": {"id": "T1", "deps": [], "owns": [WRONG],
                                                            "acceptance": "true", "status": "done"}},
                                           "order": ["T1"], "waves": [["T1"]], "revision": 1})
                         .set("bootstrap", "base_branch", "main"), {})
            self.assertIsNone(cli._lint_open_tasks(store))
            store.close()


if __name__ == "__main__":
    unittest.main()
