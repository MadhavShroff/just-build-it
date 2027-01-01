"""Tests for walkthrough v1/v2 wave compilation, dag_tool finalize, and JBI lifecycle metrics."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, dag_tool, metrics, walkthrough
from jbi.protocol import initial_state
from jbi.store import Changes, Store


SAMPLE_V1_DAG = {
    "schemaVersion": 1,
    "project": "sample-wave",
    "repo": ".",
    "mode": "existing",
    "waves": "auto",
    "tasks": [
        {
            "id": "N01-B1",
            "title": "N01 B1: Add entity and contracts",
            "goal": "Add durable entities and shared contracts for N01.",
            "deps": [],
            "owns": [
                "tg-contracts/src/n01/n01.contract.ts",
                "tangram-backend/nest-backend/src/modules/n01/n01.entity.ts",
            ],
            "services": ["mongo"],
            "acceptance": "true",
        },
        {
            "id": "N01-B2",
            "title": "N01 B2: Add service and controller",
            "goal": "Expose N01 API controller backed by N01Service.",
            "deps": ["N01-B1"],
            "owns": [
                "tangram-backend/nest-backend/src/modules/n01/n01.service.ts",
                "tangram-backend/nest-backend/src/modules/n01/n01.controller.ts",
            ],
            "services": ["mongo", "redis"],
            "acceptance": "true",
        },
        {
            "id": "N02-B1",
            "title": "N02 B1: Add worker pod and UI surface",
            "goal": "Connect Rust worker pod to the Next.js UI page.",
            "deps": [],
            "owns": [
                "tangram-typst/src/render.rs",
                "tangram-ui/app/n02/page.tsx",
            ],
            "services": ["typst", "ui"],
            "acceptance": "true",
        },
    ],
}


class WalkthroughV1AndWaveTests(unittest.TestCase):
    def test_v1_dag_extracts_nodes_and_builds_verified_wave_hub(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dag_text = json.dumps(SAMPLE_V1_DAG, indent=2)
            nodes = walkthrough.extract_nodes(SAMPLE_V1_DAG)
            self.assertEqual([n["id"] for n in nodes], ["N01", "N02"])
            for node in nodes:
                script = walkthrough.compile_script(node, dag_text)
                self.assertEqual(walkthrough.check(script, node, walkthrough.digest(dag_text)), [])
            out_dir = root / "walkthrough"
            walkthrough.build_wave(out_dir, dag_text, title="Sample Wave")
            self.assertTrue((out_dir / "index.html").is_file())
            self.assertTrue((out_dir / "manifest.json").is_file())
            self.assertTrue((out_dir / "N01" / "index.html").is_file())
            self.assertTrue((out_dir / "N01" / "script.json").is_file())
            self.assertTrue((out_dir / "N02" / "index.html").is_file())
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["nodes"]), 2)
            self.assertEqual(manifest["nodes"][0]["tasks"], 2)

    def test_dag_tool_finalize_validates_and_emits_walkthrough(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dag_file = root / "wave.json"
            dag_file.write_text(json.dumps(SAMPLE_V1_DAG, indent=2), encoding="utf-8")
            out_dir = root / "wt-out"
            rc = dag_tool.main(["finalize", str(dag_file), "--walkthrough-out", str(out_dir), "--json"])
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "index.html").is_file())
            self.assertTrue((out_dir / "N01" / "dag.json").is_file())

    def test_jbi_cli_walkthrough_and_metrics_parsers(self) -> None:
        args = cli.parse_args(["walkthrough", "build-wave", "dag.json", "out-dir"])
        self.assertEqual(args.command, "walkthrough")
        self.assertEqual(args.walkthrough_cmd, "build-wave")
        m_args = cli.parse_args(["metrics", "--json", "--task", "T1"])
        self.assertEqual(m_args.command, "metrics")
        self.assertEqual(m_args.task, "T1")


class LifecycleMetricsTests(unittest.TestCase):
    def test_extract_issues_and_terminal_dossier_with_llm_trigger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "run"
            rm = metrics.RunMetrics(run_dir)
            rm.record_stage(
                "T1", "implement", role="implement", attempt=0, ok=False, duration_s=120.5,
                detail="OUT_OF_SCOPE [src/other.ts]: path not leased\nerror TS2322: Type string is not assignable",
                model="gemini-4-neon-high", provider="agy",
            )
            rm.record_stage(
                "T1", "review-cascade", role="review", attempt=1, ok=False, duration_s=45.0,
                detail="",
                gate_results={
                    "review-cascade": (False, "- [CRITICAL] missing tenant check\n- [MEDIUM] rename var"),
                    "security": (False, "- [HIGH] unvalidated redirect"),
                    "test-audit": (True, "ok"),
                    "methodology-audit": (True, "ok"),
                },
            )
            rm.record_lease_wait("T1", "T0", "src/features.ts", 300.0)
            rm.record_stage("T1", "merge", role="merge", attempt=2, ok=True, duration_s=420.0, detail="merged")

            reflection_called = {"n": 0}

            def fake_llm_reflect(dossier: dict) -> dict:
                reflection_called["n"] += 1
                return {"root_cause": "tenant guard omitted on first pass", "issues_seen": dossier["issues"]["total"]}

            dossier = rm.on_task_terminal(
                "T1", "merged",
                {"id": "T1", "title": "Task 1", "status": "merged", "attempts": 2, "review_rounds": 2},
                llm_reflect=fake_llm_reflect,
            )
            self.assertEqual(reflection_called["n"], 1)
            self.assertEqual(dossier["iterations"]["attempts"], 2)
            self.assertEqual(dossier["iterations"]["review_rounds"], 2)
            self.assertEqual(dossier["issues"]["total"], 5)
            self.assertEqual(dossier["issues"]["by_severity"]["critical"], 1)
            self.assertEqual(dossier["issues"]["by_severity"]["high"], 1)
            self.assertEqual(dossier["issues"]["by_severity"]["medium"], 1)
            self.assertEqual(dossier["timings"]["lease_wait_s"], 300.0)
            self.assertEqual(dossier["llm_postmortem"]["issues_seen"], 5)
            self.assertTrue((run_dir / "metrics" / "tasks" / "T1.json").is_file())

            # Verify summarize_run integrates run.db + metrics/events.jsonl cleanly.
            st = Store(
                run_dir / "run.db",
                initial_state(
                    "r-metrics", "2026-12-02T00:00:00Z",
                    name="metrics-test", mode="execute", target=str(root),
                    max_sessions=4, lanes=2, tmux="jbi-m",
                ),
            )
            self.addCleanup(st.close)
            st.commit("plan", Changes().set("plan", "tasks", "T1", {
                "id": "T1", "title": "Task 1", "status": "merged", "attempts": 2, "review_rounds": 2,
            }))
            report = metrics.summarize_run(run_dir, write_summary=True)
            self.assertEqual(report["counts"]["merged_tasks"], 1)
            self.assertEqual(report["counts"]["total_issues_reported"], 5)
            self.assertTrue((run_dir / "metrics" / "summary.json").is_file())
            rendered = metrics.format_metrics(report)
            self.assertIn("T1 (merged)", rendered)


if __name__ == "__main__":
    unittest.main()
