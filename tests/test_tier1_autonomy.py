"""Unit tests for Tier 1A + Tier 2A JBI autonomy fixes."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import dag_lint
from jbi import supervisor as sup_mod
from jbi import worktrees as wt_mod


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for args in (
        ["init", "-q", "-b", "develop"],
        ["config", "user.email", "t@t"],
        ["config", "user.name", "t"],
    ):
        subprocess.run(["git", "-C", str(path), *args], check=True)
    (path / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "init"], check=True)
    return path


class Tier1AutonomyTests(unittest.TestCase):
    def test_is_non_code_merge_churn(self) -> None:
        self.assertTrue(sup_mod._is_non_code_merge_churn("CI merge-blocked (job 123, PR #1172)\n#1172 conflicts with develop ff42d9"))
        self.assertTrue(sup_mod._is_non_code_merge_churn("Host merged origin/develop into HEAD with conflict markers in owned files: a.ts"))
        self.assertFalse(sup_mod._is_non_code_merge_churn("FAIL unit test src/foo.spec.ts: expected 1 received 2"))

    def test_clean_untracked_test_outputs_removes_dot_out_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(Path(tmp) / "repo")
            out_file = repo / "tangram-ui" / "e2e" / "a03" / ".out" / "required-cases.json"
            out_file.parent.mkdir(parents=True)
            out_file.write_text("{}\n", encoding="utf-8")
            real_untracked = repo / "tangram-ui" / "scratch.ts"
            real_untracked.write_text("export const x = 1;\n", encoding="utf-8")

            cleaned = wt_mod._clean_untracked_test_outputs(repo)
            self.assertEqual(cleaned, ["tangram-ui/e2e/a03/.out"])
            self.assertFalse(out_file.parent.exists())
            # Real untracked code file MUST remain untouched.
            self.assertTrue(real_untracked.exists())

    def test_dag_lint_l018_flags_node_options_in_acceptance(self) -> None:
        tree = dag_lint.Tree.from_files(["src/a.ts"])
        tasks = [{
            "id": "D09-B1a",
            "owns": ["src/a.ts"],
            "acceptance": "NODE_OPTIONS=--experimental-require-module yarn vitest run",
        }]
        findings = dag_lint.lint_tasks(tasks, tree)
        l018 = [f for f in findings if f.code == "L018"]
        self.assertEqual(len(l018), 1)
        self.assertEqual(l018[0].path, "NODE_OPTIONS")
        self.assertEqual(dag_lint.severity(l018[0], 2), dag_lint.ERROR)
        self.assertEqual(dag_lint.severity(l018[0], 1), dag_lint.ERROR)

        # Clean acceptance command produces zero L018 findings.
        tasks_clean = [{
            "id": "D09-B1a",
            "owns": ["src/a.ts"],
            "acceptance": "yarn vitest run",
        }]
        self.assertEqual([f for f in dag_lint.lint_tasks(tasks_clean, tree) if f.code == "L018"], [])

    def test_extract_ownership_gap_strips_line_range_suffixes(self) -> None:
        detail = (
            "OUT_OF_SCOPE [src/a.ts:98]: owned after auto-widen\n"
            "OUT_OF_SCOPE [src/b.ts:417-433, src/c.ts:12]: both owned\n"
            "OUT_OF_SCOPE [src/unowned.ts:55]: still unowned\n"
        )
        gaps = sup_mod._extract_ownership_gap_findings(detail, ["src/a.ts", "src/b.ts", "src/c.ts"])
        self.assertEqual(len(gaps), 1)
        self.assertIn("src/unowned.ts:55", gaps[0])


if __name__ == "__main__":
    unittest.main()
