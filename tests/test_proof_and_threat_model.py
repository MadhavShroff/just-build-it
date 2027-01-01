"""The implement receipt asks for proof, and a review brief holds the threat model of the repository."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, rigor, worktrees as wt
from jbi.engine import Engine
from jbi.protocol import ProtocolError
from tests.test_runtime import RunFixture, task


def render(role: str, stage: str, **kw) -> str:
    return briefs.render(task=task("a"), role=role, stage=stage, attempt=0, receipt=Path("/r"), **kw)


def test_only_the_implement_receipt_asks_for_output_and_a_break_attempt() -> None:
    text = render("implement", "implement")
    assert "`PROOF:` and the last lines of the output of the proving command" in text
    assert "`BREAK:` and one real attempt to break your change" in text
    assert "PROOF:" not in render("review", "review-cascade")


def test_the_threat_model_is_a_section_and_a_cut_is_visible() -> None:
    assert "## Threat model" not in render("security", "security", threat_model="")
    text = render("security", "security", threat_model="\n".join(f"rule {n}" for n in range(200)))
    assert "rule 0\n" in text and "... (80 more lines in the file)" in text


class FromTheBase(RunFixture):
    def commit(self, path: str, text: str) -> None:
        (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / path).write_text(text)
        subprocess.run(["git", "-C", str(self.repo), "add", path], check=True)
        subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], check=True)

    def test_the_file_comes_from_the_base_branch_and_the_path_from_the_config(self):
        sup = self.make([task("a")], rigor="high")
        self.commit(briefs.THREAT_MODEL_PATH, "RULE one\n")
        self.commit("sec/tm.md", "RULE two\n")
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        (tree / briefs.THREAT_MODEL_PATH).write_text("no rules\n")
        wt.commit_all(tree, "a task weakens the rules")
        stages = {s.name: s for s in rigor.PARALLEL_GATE_STAGES}
        self.assertEqual(sup._threat_model(stages["security"], tree, "main"), "RULE one")
        self.assertIsNone(sup._threat_model(stages["test-audit"], tree, "main"))
        engine = Engine(self.store, completer=None, runtime=sup)
        engine._run_configure("run.configure", {"threat_model": "sec/tm.md"})
        self.assertEqual(sup._threat_model(stages["review-cascade"], tree, "main"), "RULE two")
        engine._run_configure("run.configure", {"threat_model": "absent.md"})
        self.assertFalse(sup._threat_model(stages["security"], tree, "main"))
        with pytest.raises(ProtocolError):
            engine._run_configure("run.configure", {"threat_model": "../x"})


del RunFixture
