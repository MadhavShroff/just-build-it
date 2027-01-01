"""Tests for complete-feature, stable-testable-end-state DAG rules (Founder 2026-12-11).

Covers:
1. Valid complete-feature DAGs (v1, v1 with subtasks, v2) pass load, lint, and plan.load.
2. Split features referencing unknown or external tasks fail with L028 ERROR.
3. Orphan tasks not covered by any feature fail with L029 ERROR.
4. Empty features, unfilled `{"fill": ...}`, or missing id/title/tasks/e2e_acceptance/test_surface fail with L027 ERROR.
5. Task deps referencing external IDs outside `completed_deps` / `external_completed_deps` fail with L030 ERROR.
6. Legacy DAGs omitting `features` emit L026 WARNING only (never ERROR) and pass load and plan.load.
7. `jbi.dag_tool` (`new`, `new-v2`, `unfilled`, `add-task`, `add-feature`, `list-features`, `validate`) round-trips cleanly.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import dag_lint, dag_loader, dag_template, dag_tool, dag_v2, protocol, rigor, schema_check, taskkey
from jbi.engine import Engine
from jbi.protocol import ProtocolError
from jbi.store import Store, now


REPO_FILES = {
    "src/api/orders.ts": "export function createOrder() { return true; }\n",
    "src/ui/OrdersPage.tsx": "export function OrdersPage() { return null; }\n",
    "tests/e2e/orders.spec.ts": "test('orders flow', () => {});\n",
}


def init_git_repo(root: Path, files: dict[str, str] | None = None) -> str:
    run = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)
    run("init", "-q", "-b", "main")
    for rel, content in (files or REPO_FILES).items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    run("add", "-A")
    run("-c", "user.name=test", "-c", "user.email=test@local", "commit", "-qm", "initial")
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class _NoRuntime:
    def start_execution(self) -> None:
        pass


def make_store(directory: Path, target: str = "") -> Store:
    directory.mkdir(parents=True, exist_ok=True)
    state = protocol.initial_state(
        "r-feat-test",
        now(),
        name="complete-feature-test",
        mode="existing",
        target=target,
        max_sessions=2,
        lanes=1,
        tmux="",
    )
    return Store(directory / "run.db", state)


def valid_v1_complete_dag(repo: Path, base: str) -> dict:
    return {
        "schemaVersion": 1,
        "project": "orders-complete",
        "repo": str(repo),
        "base": base,
        "mode": "existing",
        "waves": "auto",
        "completed_deps": ["AUTH-BASE"],
        "features": [
            {
                "id": "F-ORDERS",
                "title": "End-to-end order creation and list view",
                "tasks": ["ORD-API", "ORD-UI", "ORD-VERIFY"],
                "e2e_acceptance": "npx playwright test tests/e2e/orders.spec.ts",
                "test_surface": "/orders",
            }
        ],
        "tasks": [
            {
                "id": "ORD-API",
                "title": "Orders API endpoint",
                "goal": "Implement POST /api/orders and GET /api/orders handlers.",
                "deps": ["AUTH-BASE"],
                "owns": ["src/api/orders.ts"],
                "acceptance": "npx jest src/api/orders.ts",
            },
            {
                "id": "ORD-UI",
                "title": "Orders UI page",
                "goal": "Connect /orders screen to POST and GET /api/orders.",
                "deps": ["ORD-API"],
                "owns": ["src/ui/OrdersPage.tsx"],
                "acceptance": "npx jest src/ui/OrdersPage.tsx",
            },
            {
                "id": "ORD-VERIFY",
                "title": "Orders E2E verification",
                "goal": "Run complete feature end-to-end verification proving app stability.",
                "deps": ["ORD-UI"],
                "owns": ["tests/e2e/orders.spec.ts"],
                "acceptance": "npx playwright test tests/e2e/orders.spec.ts",
            },
        ],
    }


def valid_v2_complete_dag(repo: Path, base: str) -> dict:
    fixture = Path(__file__).parent / "fixtures" / "dag_v2_valid.json"
    doc = json.loads(fixture.read_text(encoding="utf-8"))
    doc["repo"] = str(repo)
    doc["base"] = base
    doc["features"] = [
        {
            "id": "N01-F01",
            "title": "Project-scoped contact search",
            "tasks": ["N01-1"],
            "e2e_acceptance": "jest --runTestsByPath src/contacts/__tests__/search.spec.ts",
            "test_surface": "GET /contacts/search",
        }
    ]
    return doc


class CompleteFeatureDagTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.base = init_git_repo(self.repo)

    def _run_lint_cli(self, doc: dict, *extra_args: str) -> tuple[int, str, str]:
        dag_path = self.root / "dag.json"
        dag_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = dag_lint.main([str(dag_path), *extra_args])
        return rc, out.getvalue(), err.getvalue()

    def test_valid_complete_feature_dag_passes_v1_and_v2_and_subtasks(self) -> None:
        # 1. Valid v1 DAG passes load, dag-lint CLI, and Engine plan.load.
        v1 = valid_v1_complete_dag(self.repo, self.base)
        rc, out, err = self._run_lint_cli(v1)
        self.assertEqual(rc, 0, out + err)
        self.assertIn("dag-lint: clean", out)

        plan = dag_loader.load(json.dumps(v1))
        self.assertEqual(plan["order"], ["ORD-API", "ORD-UI", "ORD-VERIFY"])
        self.assertEqual(plan["features"][0]["id"], "F-ORDERS")
        self.assertEqual(plan["completed_deps"], ["AUTH-BASE"])

        store = make_store(self.root, target=str(self.repo))
        self.addCleanup(store.close)
        dag_path = self.root / "valid-v1.json"
        dag_path.write_text(json.dumps(v1), encoding="utf-8")
        Engine(store, completer=None, runtime=_NoRuntime()).submit(
            {"id": "p1", "type": "plan.load", "payload": {"path": str(dag_path)}}
        )
        self.assertEqual(store.read("/plan/order"), ["ORD-API", "ORD-UI", "ORD-VERIFY"])

        # 2. Valid v2 DAG passes schema_check, dag_v2.load, and dag-lint.
        v2 = valid_v2_complete_dag(self.repo, self.base)
        self.assertEqual(schema_check.errors(v2), [])
        self.assertEqual(dag_v2.cross_check(v2), [])
        rc_v2, out_v2, err_v2 = self._run_lint_cli(v2)
        self.assertEqual(rc_v2, 0, out_v2 + err_v2)

        # 3. Subtask-expanded node DAG with features listing expanded subtask IDs passes.
        sub_dag = {
            "schemaVersion": 1,
            "project": "subtask-complete",
            "repo": str(self.repo),
            "base": self.base,
            "mode": "existing",
            "features": [
                {
                    "id": "F-SUB",
                    "title": "Complete node with subtasks",
                    "tasks": ["ORD-B1", "ORD-B2"],
                    "e2e_acceptance": "npx playwright test tests/e2e/orders.spec.ts",
                    "test_surface": "/orders",
                }
            ],
            "nodes": [
                {
                    "id": "ORD",
                    "title": "Orders feature",
                    "deps": [],
                    "subtasks": [
                        {
                            "id": "ORD-B1",
                            "title": "Backend and UI",
                            "deps": [],
                            "owns": ["src/api/orders.ts", "src/ui/OrdersPage.tsx"],
                            "acceptance": "npx jest src/api/orders.ts",
                        },
                        {
                            "id": "ORD-B2",
                            "title": "End-to-end verification",
                            "deps": ["ORD-B1"],
                            "owns": ["tests/e2e/orders.spec.ts"],
                            "acceptance": "npx playwright test tests/e2e/orders.spec.ts",
                        },
                    ],
                }
            ],
        }
        rc_sub, out_sub, err_sub = self._run_lint_cli(sub_dag)
        self.assertEqual(rc_sub, 0, out_sub + err_sub)

    def test_split_feature_referencing_external_or_missing_task_fails(self) -> None:
        doc = valid_v1_complete_dag(self.repo, self.base)
        doc["features"][0]["tasks"].append("NEXT-DAG-UI-TASK")
        rc, out, _ = self._run_lint_cli(doc)
        self.assertEqual(rc, 1)
        self.assertIn("ERROR L028", out)
        self.assertIn("NEXT-DAG-UI-TASK", out)

        loaded_doc = dag_loader.load_document(json.dumps(doc))
        with self.assertRaises(dag_loader.Invalid) as caught:
            dag_loader.refuse_lint_errors(loaded_doc, repo=self.repo)
        self.assertIn("L028", str(caught.exception))

        # Schema v2 also refuses a split feature in cross_check and dag_lint.
        v2 = valid_v2_complete_dag(self.repo, self.base)
        v2["features"][0]["tasks"].append("N02-OTHER-DAG")
        self.assertTrue(any("N02-OTHER-DAG" in p for p in dag_v2.cross_check(v2)))
        rc2, out2, _ = self._run_lint_cli(v2)
        self.assertEqual(rc2, 1)
        self.assertIn("ERROR L028", out2)

    def test_orphan_task_not_in_any_feature_fails(self) -> None:
        doc = valid_v1_complete_dag(self.repo, self.base)
        doc["features"][0]["tasks"] = ["ORD-API", "ORD-UI"]  # ORD-VERIFY is orphaned
        rc, out, _ = self._run_lint_cli(doc)
        self.assertEqual(rc, 1)
        self.assertIn("ERROR L029 ORD-VERIFY", out)

        store = make_store(self.root / "orphan-run", target=str(self.repo))
        self.addCleanup(store.close)
        dag_path = self.root / "orphan.json"
        dag_path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(ProtocolError) as caught:
            Engine(store, completer=None, runtime=_NoRuntime()).submit(
                {"id": "p-orphan", "type": "plan.load", "payload": {"path": str(dag_path)}}
            )
        self.assertEqual(caught.exception.code, "payload_invalid")
        self.assertIn("L029", caught.exception.message)
        self.assertIn("ORD-VERIFY", caught.exception.message)

    def test_missing_e2e_acceptance_test_surface_empty_or_unfilled_features_fail(self) -> None:
        cases = {
            "empty_features": lambda d: d.update(features=[]),
            "missing_e2e_acceptance": lambda d: d["features"][0].pop("e2e_acceptance"),
            "blank_e2e_acceptance": lambda d: d["features"][0].update(e2e_acceptance="   "),
            "missing_test_surface": lambda d: d["features"][0].pop("test_surface"),
            "blank_test_surface": lambda d: d["features"][0].update(test_surface=""),
            "missing_id": lambda d: d["features"][0].pop("id"),
            "missing_title": lambda d: d["features"][0].pop("title"),
            "empty_tasks": lambda d: d["features"][0].update(tasks=[]),
            "unfilled_marker": lambda d: d["features"][0].update(
                e2e_acceptance=dag_template.fill("Provide e2e command")
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                doc = copy.deepcopy(valid_v1_complete_dag(self.repo, self.base))
                mutate(doc)
                rc, out, _ = self._run_lint_cli(doc)
                self.assertEqual(rc, 1, f"{name}: {out}")
                self.assertIn("ERROR L027", out, f"{name}: {out}")

    def test_uncompleted_external_dep_fails_while_explicit_completed_dep_passes(self) -> None:
        # 1. Unmerged external dep via pending_deps fails with L030 ERROR when features is present.
        doc_pending = valid_v1_complete_dag(self.repo, self.base)
        doc_pending["pending_deps"] = ["UNMERGED-UPSTREAM"]
        doc_pending["tasks"][0]["deps"] = ["AUTH-BASE", "UNMERGED-UPSTREAM"]
        rc_p, out_p, _ = self._run_lint_cli(doc_pending)
        self.assertEqual(rc_p, 1)
        self.assertIn("ERROR L030 ORD-API", out_p)
        self.assertIn("UNMERGED-UPSTREAM", out_p)

        # 2. Raw undeclared external dep not in completed_deps fails with L030 ERROR in dag-lint.
        doc_raw = valid_v1_complete_dag(self.repo, self.base)
        doc_raw["tasks"][0]["deps"] = ["UNDECLARED-EXT"]
        rc_r, out_r, _ = self._run_lint_cli(doc_raw)
        self.assertEqual(rc_r, 1)
        self.assertIn("ERROR L030 ORD-API", out_r)
        self.assertIn("UNDECLARED-EXT", out_r)

        # 3. `external_completed_deps` alias is accepted and hashes cleanly through taskkey.WorkCache.
        doc_ext = valid_v1_complete_dag(self.repo, self.base)
        doc_ext.pop("completed_deps")
        doc_ext["external_completed_deps"] = ["AUTH-BASE"]
        rc_ok, out_ok, err_ok = self._run_lint_cli(doc_ext)
        self.assertEqual(rc_ok, 0, out_ok + err_ok)

        compiled = dag_loader.load(json.dumps(doc_ext))
        self.assertEqual(compiled["completed_deps"], ["AUTH-BASE"])
        cache = taskkey.WorkCache(self.root / "cache.json", "r-ext")
        state = {
            "config": {
                "rigor": "high",
                "profile": "balanced",
                "provider_cascade": ["claude/claude-opus-5-5"],
                "providers": {"claude": {"enabled": True, "models": ["claude-opus-5-5"]}},
            },
            "plan": compiled,
        }
        key = cache.key_for(
            self.repo,
            compiled["tasks"],
            "ORD-API",
            rigor.Stage("implement", "implement", "Implement"),
            base=self.base,
            state=state,
        )
        self.assertIsNotNone(key)
        self.assertEqual(len(key), 64)

    def test_legacy_dag_without_features_emits_warning_only_and_passes_load(self) -> None:
        legacy = valid_v1_complete_dag(self.repo, self.base)
        legacy.pop("features")

        doc = dag_loader.load_document(json.dumps(legacy))
        errors, warnings = dag_loader.lint_document(doc, repo=self.repo, base=self.base)
        self.assertEqual(errors, [])
        self.assertEqual([w.code for w in warnings], ["L026"])
        self.assertEqual(dag_lint.severity(warnings[0], 1), dag_lint.WARNING)
        self.assertEqual(dag_lint.severity(warnings[0], 2), dag_lint.WARNING)

        # CLI labels L026 as WARNING (never ERROR).
        rc, out, _ = self._run_lint_cli(legacy)
        self.assertEqual(rc, 1)
        self.assertIn("WARNING L026", out)
        self.assertNotIn("ERROR", out)

        # Engine plan.load succeeds without refusal and logs the warning.
        run_dir = self.root / "legacy-run"
        run_dir.mkdir()
        store = make_store(run_dir, target=str(self.repo))
        self.addCleanup(store.close)
        legacy_path = self.root / "legacy.json"
        legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
        Engine(store, completer=None, runtime=_NoRuntime()).submit(
            {"id": "p-legacy", "type": "plan.load", "payload": {"path": str(legacy_path)}}
        )
        self.assertEqual(store.read("/plan/order"), ["ORD-API", "ORD-UI", "ORD-VERIFY"])

    def test_dag_tool_round_trip_populates_and_validates_complete_features(self) -> None:
        dag_path = self.root / "roundtrip.json"

        # 1. `dag_tool new` includes `features` with `fill(...)` markers requiring completion.
        self.assertEqual(
            dag_tool.main([
                "new",
                str(dag_path),
                "--project", "orders-rt",
                "--repo", str(self.repo),
                "--base", self.base,
                "--completed-deps", "AUTH-BASE",
                "--id", "ORD-API",
                "--title", "Orders API",
                "--goal", "Implement orders backend API endpoints.",
                "--deps", "AUTH-BASE",
                "--owns", "src/api/orders.ts",
                "--acceptance", "npx jest src/api/orders.ts",
            ]),
            0,
        )
        self.assertEqual(dag_tool.main(["unfilled", str(dag_path)]), 1)
        rc_unfilled, out_unfilled = self._lint_file(dag_path)
        self.assertEqual(rc_unfilled, 1)
        self.assertIn("ERROR L027", out_unfilled)

        # 2. Add UI and E2E verification tasks.
        self.assertEqual(
            dag_tool.main([
                "add-task",
                str(dag_path),
                "--id", "ORD-UI",
                "--title", "Orders UI",
                "--goal", "Implement /orders frontend view wired to API.",
                "--deps", "ORD-API",
                "--owns", "src/ui/OrdersPage.tsx",
                "--acceptance", "npx jest src/ui/OrdersPage.tsx",
            ]),
            0,
        )
        self.assertEqual(
            dag_tool.main([
                "add-task",
                str(dag_path),
                "--id", "ORD-VERIFY",
                "--title", "Orders E2E verification",
                "--goal", "Verify complete orders feature end-to-end.",
                "--deps", "ORD-UI",
                "--owns", "tests/e2e/orders.spec.ts",
                "--acceptance", "npx playwright test tests/e2e/orders.spec.ts",
            ]),
            0,
        )

        # 3. `dag_tool add-feature` refuses an external/unknown task ID without modifying the file.
        before_bad = dag_path.read_text(encoding="utf-8")
        self.assertEqual(
            dag_tool.main([
                "add-feature",
                str(dag_path),
                "--id", "F-ORDERS",
                "--title", "Complete orders feature",
                "--tasks", "ORD-API,ORD-UI,MISSING-TASK",
                "--e2e-acceptance", "npx playwright test tests/e2e/orders.spec.ts",
                "--test-surface", "/orders",
            ]),
            1,
        )
        self.assertEqual(dag_path.read_text(encoding="utf-8"), before_bad)

        # 4. `dag_tool add-feature` populates the complete feature and clears the unfilled template.
        self.assertEqual(
            dag_tool.main([
                "add-feature",
                str(dag_path),
                "--id", "F-ORDERS",
                "--title", "Complete orders feature",
                "--tasks", "ORD-API,ORD-UI,ORD-VERIFY",
                "--e2e-acceptance", "npx playwright test tests/e2e/orders.spec.ts",
                "--test-surface", "/orders",
            ]),
            0,
        )
        self.assertEqual(dag_tool.main(["unfilled", str(dag_path)]), 0)
        self.assertEqual(dag_tool.main(["validate", str(dag_path)]), 0)

        listed_buf = io.StringIO()
        with contextlib.redirect_stdout(listed_buf):
            self.assertEqual(dag_tool.main(["list-features", str(dag_path), "--json"]), 0)
        features = json.loads(listed_buf.getvalue())
        self.assertEqual(
            features,
            [
                {
                    "id": "F-ORDERS",
                    "title": "Complete orders feature",
                    "tasks": ["ORD-API", "ORD-UI", "ORD-VERIFY"],
                    "e2e_acceptance": "npx playwright test tests/e2e/orders.spec.ts",
                    "test_surface": "/orders",
                }
            ],
        )

        rc_clean, out_clean = self._lint_file(dag_path)
        self.assertEqual(rc_clean, 0, out_clean)
        self.assertIn("dag-lint: clean", out_clean)

    def test_dag_tool_new_v2_template_requires_filling_features_and_round_trips(self) -> None:
        v2_path = self.root / "v2-skeleton.json"
        self.assertEqual(
            dag_tool.main([
                "new-v2",
                str(v2_path),
                "--node", "N01",
                "--title", "Orders search",
                "--repo", str(self.repo),
            ]),
            0,
        )
        unfilled_buf = io.StringIO()
        with contextlib.redirect_stdout(unfilled_buf):
            self.assertEqual(dag_tool.main(["unfilled", str(v2_path)]), 1)
        unfilled_out = unfilled_buf.getvalue()
        self.assertIn("$.features[0].title", unfilled_out)
        self.assertIn("$.features[0].e2e_acceptance", unfilled_out)
        self.assertIn("$.features[0].test_surface", unfilled_out)

        # Populate `features` via `dag_tool add-feature` on the v2 document.
        self.assertEqual(
            dag_tool.main([
                "add-feature",
                str(v2_path),
                "--id", "N01-F01",
                "--title", "Orders search feature",
                "--tasks", "N01-1",
                "--e2e-acceptance", "npx playwright test tests/e2e/orders.spec.ts",
                "--test-surface", "/orders",
            ]),
            0,
        )
        unfilled_after = io.StringIO()
        with contextlib.redirect_stdout(unfilled_after):
            self.assertEqual(dag_tool.main(["unfilled", str(v2_path)]), 1)
        self.assertNotIn("$.features", unfilled_after.getvalue())

    def _lint_file(self, path: Path) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = dag_lint.main([str(path)])
        return rc, out.getvalue()


if __name__ == "__main__":
    unittest.main()
