"""A merge carries the real change of its task: no reformatting of old files, no empty branch."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from jbi import guards, supervisor, worktrees as wt

# A stand-in formatter: one statement for each line.
FORMATTER = "#!/usr/bin/env python3\nimport sys\nprint(sys.stdin.read().replace('; ', ';\\n'), end='')\n"


def git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True, text=True).stdout.strip()


class RealChangesOnly(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-real-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q", "-b", "develop")
        git(self.repo, "config", "user.name", "t")
        git(self.repo, "config", "user.email", "t@example.invalid")
        self.old = "".join(f"let a{i} = {i}; let b{i} = {i};\nplain{i}();\n" for i in range(60))
        (self.repo / "old.ts").write_text(self.old)
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "base")
        git(self.repo, "checkout", "-qb", "jbi/T1")
        self.formatter = self.tmp / "prettier"
        self.formatter.write_text(FORMATTER)
        self.formatter.chmod(0o755)

    def undo(self):
        with patch.object(guards, "_find_autofix_bin", return_value=str(self.formatter)):
            return guards.undo_reformatting(self.repo, "develop", ["old.ts"])

    def test_reformatting_is_removed_and_the_edit_stays(self):
        (self.repo / "old.ts").write_text(self.old.replace("; ", ";\n") + "let added = 1;\n")
        self.assertEqual(self.undo(), ["old.ts"])
        self.assertEqual((self.repo / "old.ts").read_text(), self.old + "let added = 1;\n")

    def test_a_large_real_edit_is_not_touched(self):
        text = self.old + "".join(f"let c{i} = {i};\n" for i in range(80))
        (self.repo / "old.ts").write_text(text)
        self.assertEqual(self.undo(), [])
        self.assertEqual((self.repo / "old.ts").read_text(), text)

    def test_the_find_rule_reads_only_unbounded_queries(self):
        text = ("async function f() {\n  const a = await this.find(id);\n"
                "  const b = repo.find(filter as never, options as never);\n"
                "  const c = await this.model.find({ userId });\n}\n")
        found = [f for f in guards._check_ts_quality("src/a.ts", text, is_test=False) if ".find()" in f]
        self.assertEqual(found, ["src/a.ts:4: Mongoose .find() without .limit()"])

    def supervisor(self):
        logs = []
        sup = object.__new__(supervisor.Supervisor)
        sup.store = SimpleNamespace(read=lambda path: None, log=lambda kind, text, **k: logs.append(text))
        return sup, logs

    def test_an_empty_branch_never_merges(self):
        ok, findings = self.supervisor()[0]._run_host_pre_merge_checks("T1", self.repo, "develop")
        self.assertFalse(ok)
        self.assertIn("no change against develop", findings[0])

    def test_a_branch_at_its_base_returns_to_the_recorded_commit(self):
        (self.repo / "new.ts").write_text("let n = 1;\n")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-qm", "work")
        work = git(self.repo, "rev-parse", "HEAD")
        sup, logs = self.supervisor()
        self.assertFalse(sup._recover_lost_commit("T1", self.repo, "develop", work))   # nothing is lost
        git(self.repo, "reset", "-q", "--hard", "develop")
        self.assertTrue(sup._recover_lost_commit("T1", self.repo, "develop", work))
        self.assertEqual(wt.head(self.repo, "HEAD"), work)
        self.assertEqual(len(logs), 1)


if __name__ == "__main__":
    unittest.main()
