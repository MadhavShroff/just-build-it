"""Opus 5.6 reviews at xhigh (founder order, 2026-12-31). No other effort changes."""
from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest

import tests.test_claude_cli_transport as cli_t
import tests.test_claude_mux_lite as lite
from claude_mux_lite import __main__ as lite_main
from jbi import briefs, rigor, worktrees as wt
from tests.test_fast_parallel_gates import RunFixture, task

OPUS, SONNET = "claude-opus-5-6", "claude-sonnet-5-6"
REVIEWS = ("review", "security", "verify", "review-1", "review-cascade", "test-audit", "methodology-audit",
           "dry-run", "method-review")


@pytest.mark.parametrize("role", REVIEWS)
def test_opus_uses_xhigh_for_each_review_role(role: str) -> None:
    assert {rigor.effort_for(role, attempts=n, model=OPUS) for n in (0, 2, 7)} == {"xhigh"}


def test_each_review_stage_of_each_pipeline_uses_xhigh_on_opus() -> None:
    names = {s.name for stages in rigor.PIPELINES.values() for s in stages if s.role in ("review", "security", "verify")}
    assert names and {n: rigor.effort_for(n, model=OPUS) for n in names} == dict.fromkeys(names, "xhigh")


def test_the_roles_that_review_no_change_keep_their_effort_on_opus() -> None:
    got = {r: rigor.effort_for(r, model=OPUS) for r in ("diagnosis", "plan", "bootstrap", "")}
    assert got == {"diagnosis": "medium", "plan": "xhigh", "bootstrap": "medium", "": "medium"}


@pytest.mark.parametrize("role", ("DIAGNOSIS", "bootstrap ", " Plan", "Review-Cascade ", "IMPLEMENT"))
def test_the_case_and_the_spaces_of_a_role_do_not_change_its_effort(role: str) -> None:
    assert rigor.effort_for(role, model=OPUS) == rigor.effort_for(role.strip().lower(), model=OPUS)


def test_a_task_override_wins_over_the_review_effort() -> None:
    assert rigor.effort_for("review-cascade", {"override": {"effort": "low"}}, model=OPUS) == "low"


def test_the_implement_effort_does_not_change() -> None:
    assert [rigor.effort_for("implement", attempts=n, model=OPUS) for n in (0, 2, 7)] == ["medium"] * 3
    assert [rigor.effort_for("implement", attempts=n, model=SONNET) for n in (0, 1, 2)] == ["medium", "medium", "high"]


@pytest.mark.parametrize("model", (SONNET, "claude-opus-5-5-high", "gemini-4-neon-xhigh", "anthropic-glm-5-4", None))
def test_the_review_effort_of_another_model_does_not_change(model: str | None) -> None:
    got = {r: rigor.effort_for(r, model=model) for r in REVIEWS}
    assert got == {r: "high" if r in ("review", "security", "verify") else "medium" for r in REVIEWS}


class SpecOfAReview(RunFixture):
    def test_the_supervisor_writes_xhigh_into_the_spec_of_each_opus_review(self) -> None:
        sup = self.make([task("a")], rigor="high")
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        doc, got = self.store.read("/plan/tasks/a"), {}
        stages = [s for s in rigor.pipeline("high") if s.role in ("implement", "review", "security")]
        for stage in (*stages, rigor.METHOD_REVIEW, rigor.DIAGNOSIS):
            brief, receipt = briefs.write(sup.run_dir, task=doc, role=stage.role, stage=stage.name, attempt=0)
            path = sup._store_lite_spec("a", stage.name, tree, OPUS, 0, brief, receipt,
                                        sup.run_dir / "s" / stage.name, 0, provider="claude")
            got[stage.name] = json.loads(Path(path).read_text())["effort"]
        self.assertEqual(got, {"implement": "medium", "review-cascade": "xhigh", "security": "xhigh",
                               "test-audit": "xhigh", "methodology-audit": "xhigh", "dry-run": "xhigh",
                               "method-review": "xhigh", "diagnosis": "medium"})


class CliRequest(cli_t.CliBase):
    def test_the_cli_gets_effort_xhigh(self) -> None:
        fake = self.fake_cli([cli_t.assistant("m1", cli_t.RECEIPT_TEXT), cli_t.result_event(cli_t.RECEIPT_TEXT)])
        _, path = self.cli_spec(role="review-cascade", effort=rigor.effort_for("review-cascade", model=OPUS))
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        argv = json.loads(self.record.read_text())["argv"]
        self.assertEqual(argv[argv.index("--effort") + 1], "xhigh")


class HttpRequest(lite.Base):
    def test_the_payload_gets_effort_xhigh(self) -> None:
        sent = lite.Script(lite.reply(lite.text("done")))
        self.harness(sent, effort=rigor.effort_for("review-cascade", model=OPUS)).run("review")
        self.assertEqual(sent.payloads[0]["output_config"], {"effort": "xhigh"})


class FollowupEffort(cli_t.CliStageHelpers):
    def efforts(self, main: list[dict], **over) -> list[str]:
        good = "BRIEF t1 | uncommitted | PASS"
        fake = self.scripted_cli(main, [[cli_t.assistant("f1", good), cli_t.result_event(good)]])
        _, path = self.cli_spec(role="review", receipt=str(self.receipts / "t1-review-1.txt"), **over)
        proc = self.run_main(path, fake)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual((self.receipts / "t1-review-1.txt").read_text().strip(), good)
        return [c["argv"][c["argv"].index("--effort") + 1] for c in self.recorded()]

    def test_the_header_nudge_of_an_xhigh_review_runs_at_medium(self) -> None:
        bad = "Here is my receipt."
        self.assertEqual(self.efforts([cli_t.assistant("m1", bad), cli_t.result_event(bad)], effort="xhigh"),
                         ["xhigh", "medium"])

    def test_the_wrap_up_after_max_turns_of_an_xhigh_review_runs_at_medium(self) -> None:
        self.assertEqual(self.efforts([self.turn(f"m{i}") for i in range(1, 5)], effort="xhigh", max_turns=2),
                         ["xhigh", "medium"])

    def test_a_follow_up_never_raises_a_low_effort(self) -> None:
        bad = "Here is my receipt."
        self.assertEqual(self.efforts([cli_t.assistant("m1", bad), cli_t.result_event(bad)], effort="low"),
                         ["low", "low"])


class FollowupTimeout(cli_t.CliStageHelpers):
    """The main call answers with no header. The first `slow` follow-ups hang. The next one gives the receipt."""
    BAD, GOOD = "The review is complete. No findings.", "BRIEF t1 | uncommitted | PASS"

    def review(self, slow: int):
        self.calls = self.tmp / "calls.jsonl"
        fake = self.tmp / "hanging-followup"
        fake.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, sys, time
            prompt, tools = sys.stdin.read(), "--mcp-config" in sys.argv
            with open({str(self.calls)!r}, "a+") as fh:
                fh.write(json.dumps({{"tools": tools, "prompt": prompt}}) + "\\n")
                fh.seek(0)
                count = len(fh.readlines())
            if not tools and count - 1 <= {slow}:
                time.sleep(60)
            text = {self.BAD!r} if tools else {self.GOOD!r}
            print(json.dumps({{"type": "result", "is_error": False, "result": text, "num_turns": 1}}), flush=True)
            """))
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        spec, path = self.cli_spec(role="review", receipt=str(self.receipts / "t1-review-1.txt"))
        inbox = mock.Mock()
        inbox.take.side_effect = [("", []), ("Late instruction", [7]), ("", [])]
        with mock.patch.object(lite_main, "FOLLOWUP_TIMEOUT_SEC", 2.0), \
                mock.patch.dict(os.environ, {"JBI_CLAUDE_BIN": str(fake)}):
            return lite_main.run_cli(spec, path, spec["brief"], tracking=self.tracking, timeout_sec=0.0,
                                     max_turns=0, require_receipt=True, wrap_up=True, inbox=inbox)

    def test_a_follow_up_that_times_out_gets_one_retry_with_the_same_message(self) -> None:
        result = self.review(slow=1)
        self.assertEqual((result.exit_code, result.final_text), (0, self.GOOD))
        self.assertEqual((self.receipts / "t1-review-1.txt").read_text().strip(), self.GOOD)
        calls = self.recorded()
        self.assertEqual([c["tools"] for c in calls], [True, False, False])
        self.assertEqual([c["prompt"].count("Late instruction") for c in calls], [0, 1, 1])

    def test_two_timeouts_end_the_follow_ups_and_keep_the_review_text(self) -> None:
        result = self.review(slow=9)
        self.assertEqual(len(self.recorded()), 3)
        self.assertEqual(result.final_text, self.BAD)
        self.assertFalse((self.receipts / "t1-review-1.txt").exists())

    def test_a_message_that_no_follow_up_took_is_sent_once_on_the_retry(self) -> None:
        bad, prompts = "Here is my receipt.", []
        fake = self.scripted_cli([cli_t.assistant("m1", bad), cli_t.result_event(bad)], [])
        spec, path = self.cli_spec(role="review", receipt=str(self.receipts / "t1-review-1.txt"))
        inbox = mock.Mock()
        inbox.take.side_effect = [("", []), ("Late instruction", [7]), ("Late instruction", [7])]

        def followup(_spec, _system, _file, prompt, *_rest):
            prompts.append(prompt)
            return (None, "", False) if len(prompts) == 1 else ({"result": self.GOOD}, "", True)

        with mock.patch.object(lite_main, "_followup", followup), \
                mock.patch.dict(os.environ, {"JBI_CLAUDE_BIN": str(fake)}):
            lite_main.run_cli(spec, path, spec["brief"], tracking=self.tracking, timeout_sec=0.0,
                              max_turns=0, require_receipt=True, wrap_up=True, inbox=inbox)
        self.assertEqual([p.count("Late instruction") for p in prompts], [1, 1])


del RunFixture
