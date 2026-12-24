"""R3: a reviewer holds no write lease, proves its review, and every transport sends the whole brief."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest import mock

import tests.test_claude_cli_transport as cli_t
import tests.test_claude_mux_lite as lite
from claude_mux_lite import credentials
from claude_mux_lite.harness import LiteHarness, build_payload, build_user_content
from jbi import briefs, models, rigor, worktrees as wt
from tests.test_fast_parallel_gates import RunFixture, task

BRIEF = "## Goal\ng\n\nStep 10. Assess.\n\n## Acceptance\n`true`\n\n## Receipt\nr\n"


class ReviewerTools(lite.Base):
    def reviewer(self, transport, **kw):
        return LiteHarness(workdir=self.repo, model="m", task_id="t1", tracking=self.tr, owns=(),
                           transport=transport, sleep=lambda s: None, **kw)

    def test_a_reviewer_reads_and_runs_commands_and_cannot_write(self):
        t = lite.Script(lite.reply(lite.use("a", "bash", command="cat src/a.py && git log --oneline -1"),
                                   lite.use("b", "read_file", path="src/a.py"),
                                   lite.use("c", "write_file", path="src/n.py", content="x"),
                                   lite.use("d", "edit_file", path="src/a.py", old_text="'a'", new_text="'z'"),
                                   lite.use("e", "bash", command="printf x > src/shell.py")),
                        lite.reply(lite.text("done")))
        result = self.reviewer(t).run("review")
        got = {r["tool_use_id"]: r for r in t.payloads[1]["messages"][-1]["content"]}
        self.assertIn("[exit_code=0]", got["a"]["content"])
        self.assertIn("print('a')", got["a"]["content"])
        self.assertIn("print('a')", got["b"]["content"])
        for ident in "cd":
            self.assertIn("read-only and has no write lease", got[ident]["content"])
        self.assertTrue(got["e"].get("is_error"))
        self.assertFalse((self.repo / "src" / "n.py").exists() or (self.repo / "src" / "shell.py").exists())
        self.assertEqual(result.exit_code, 0, result.final_text)

    def test_the_http_transports_refuse_a_prompt_with_a_lost_section(self):
        for name, cut in (("Goal", "## Goal"), ("Step", "Step 10."), ("Acceptance", "## Acceptance"),
                          ("Receipt", "## Receipt")):
            t = lite.Script(lite.reply(lite.text("never")))
            result = self.reviewer(t, check_sections=True).run(BRIEF.replace(cut, "lost"))
            self.assertEqual((result.exit_code, len(t.payloads)), (1, 0))
            self.assertIn(f"brief refused: the prompt to the model has no {name} section", result.final_text)
        t = lite.Script(lite.reply(lite.text("sent")))
        self.assertEqual(self.reviewer(t, check_sections=True).run(BRIEF).exit_code, 0)


def test_the_agy_bridge_refuses_a_prompt_that_its_own_render_cut() -> None:
    bridge = credentials._AgyBridge([])
    payload = build_payload(model="m", max_tokens=9, effort="high", system=[],
                            messages=[{"role": "user", "content": build_user_content(BRIEF, True)}])
    real = credentials._AgyBridge._flatten_content
    with mock.patch.object(credentials._AgyBridge, "_invoke", side_effect=AssertionError("sent")), \
            mock.patch.object(credentials._AgyBridge, "_flatten_content",
                              staticmethod(lambda c: real(c).split("## Acceptance")[0])):
        status, body, _ = bridge.handle(json.dumps(payload).encode(), 5.0)
    assert status == 400 and b"no Acceptance, Receipt section" in body


class CliRefusal(cli_t.CliBase):
    def test_the_claude_cli_never_starts_on_a_lost_section(self):
        fake = self.fake_cli([cli_t.result_event(cli_t.RECEIPT_TEXT)])
        _spec, path = self.cli_spec(check_sections=True, brief=BRIEF.replace("## Goal", ""))
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("no Goal section", proc.stderr)
        self.assertFalse(self.record.exists())
        _spec, path = self.cli_spec(check_sections=True, brief=BRIEF)
        self.assertEqual(self.run_main(path, fake).returncode, 0)


def _receipt(line: str, sha: str = "uncommitted") -> briefs.Receipt:
    return briefs.Receipt("T", sha, True, [line])


def test_a_pass_that_shows_no_review_is_named_and_an_honest_pass_is_not() -> None:
    head = "a" * 40
    for line in ("## Files Modified (uncommitted on top of 7e78850f)", "Changes (uncommitted on top of `a37f775a7`):",
                 "- Kept working-tree edits uncommitted per task rules for runtime commit.",
                 "- 7 leased files changed (+3383 / -19), no untracked files, uncommitted as required.",
                 "I fixed a tenant-scoping defect in the repository."):
        assert briefs.review_not_done(_receipt(line), head), line
    for line in ("I edited no files and did not re-run the acceptance command.",
                 "HEAD `6b57d5bfd`, working tree clean (uncommitted = none)",
                 "W04-T05 proves rollback with zero uncommitted sources at all four boundaries.",
                 "I couldn't write the receipt file. The path is outside this worktree.", "simulated result"):
        assert briefs.review_not_done(_receipt(line), head) is None, line
    assert "names commit bbbbbbb" in briefs.review_not_done(_receipt("ok", "b" * 9), head)
    assert briefs.review_not_done(_receipt("ok", "a" * 9), head) is None


class ReviewRunsAgain(RunFixture):
    def _review(self, replies: list[str]):
        sup = self.make([task("a")], rigor="high")
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        (tree / "a.txt").write_text("v1\n")
        head = wt.commit_all(tree, "work")
        sent = iter(replies)

        def session(tid, role, cmd, cwd, *a, **kw):
            path = briefs.receipt_path(sup.run_dir, tid, role, 0)
            path.write_text(next(sent).replace("HEAD", head[:12]))
            return mock.Mock(status={"exit_code": 0})
        sup.run_session = session
        choice = models.Choice("simulator", "sim-l", "L")
        out = sup._agent_stage(self.store.read("/plan/tasks/a"), rigor.stage("high", "security"), tree, [],
                               forced_choice=choice)
        brief = briefs.brief_path(sup.run_dir, "a", "security", 0).read_text()
        return out, brief, head, sent

    def test_a_pass_with_own_edits_is_run_again(self):
        out, brief, head, _ = self._review(["BRIEF a | HEAD | PASS\n## Modified Files (uncommitted)",
                                            "BRIEF a | bbbbbbbbb | PASS\nok", "BRIEF a | HEAD | PASS\nI read it"])
        self.assertEqual(out[:2], (True, "I read it"))
        self.assertIn(f"Review commit {head}", brief)
        self.assertEqual(self.store.read("/plan/tasks/a").get("attempts", 0), 0)

    def test_three_such_passes_never_count_as_a_pass(self):
        out, *_ = self._review(["BRIEF a | HEAD | PASS\n## Modified Files (uncommitted)"] * 3)
        self.assertFalse(out[0])
        self.assertTrue(out[1].startswith("review not done: "), out[1])

    def test_the_spec_of_a_review_stage_owns_nothing(self):
        sup = self.make([task("a")], rigor="high")
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        doc = self.store.read("/plan/tasks/a")
        for stage, role in (("implement", "implement"), ("review-cascade", "review"), ("security", "security"),
                            ("test-audit", "review"), ("dry-run", "review")):
            brief, receipt = briefs.write(sup.run_dir, task=doc, role=role, stage=stage, attempt=0)
            path = sup._store_lite_spec("a", stage, tree, "m", 0, brief, receipt, sup.run_dir / "s" / stage, 0,
                                        provider="agy")
            spec = json.loads(Path(path).read_text())
            self.assertEqual(spec["owns"], doc["owns"] if stage == "implement" else [], stage)
            self.assertTrue(spec["check_sections"])


del RunFixture
