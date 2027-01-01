"""After three failed review rounds, one fresh session reviews the method, one time per task."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness
from jbi import briefs, rigor, worktrees as wt
from tests.test_fast_parallel_gates import RunFixture, task


class MethodReview(RunFixture):
    def start(self, method=("cause: the task is too large\nmethod: keep a.ts", True)):
        sup = self.make([task("a")], rigor="high")
        self.calls, self.seen = [], []

        def run_stage(doc, stage, level, worktree, findings):
            self.calls.append(stage.name)
            if stage.name == "implement":
                self.seen.append(list(findings))
            if stage.name == rigor.REVIEW_CASCADE_STAGE:
                n = self.calls.count(stage.name)
                return False, f"security: FAIL finding {'abcdefgh'[n]}", "m"
            return True, "ok", "m"

        def agent_stage(doc, stage, worktree, findings, **kw):
            self.calls.append(stage.name)
            self.evidence = findings
            return method[1], method[0], "m"
        sup._run_stage, sup._agent_stage = run_stage, agent_stage
        sup._frontier_resolver_available = lambda: False
        sup._capability_preflight = lambda tid: True
        return sup

    def test_the_loop_stops_for_one_method_review_and_then_asks(self):
        sup = self.start()
        sup._task_update("a", diagnosis={"count": rigor.DIAGNOSIS_MAX})      # the diagnoses are used up
        sup._run_task("a")
        rounds = [c for c in self.calls if c in (rigor.REVIEW_CASCADE_STAGE, "method-review")]
        self.assertEqual(rounds, ["review-cascade"] * 3 + ["method-review", "review-cascade"])
        self.assertEqual([line.split(":")[0] for line in self.evidence], ["Round 1", "Round 2", "Round 3"])
        self.assertEqual(self.seen[3][0], "Method review: cause: the task is too large")
        self.assertIn("security: FAIL finding d", self.seen[3])
        (request,) = self.store.read("/requests").values()
        self.assertEqual((request["kind"], request["reason"]),
                         ("defect", "the review failed again after a review of the method"))

    def test_a_provider_fault_keeps_the_method_review_due(self):
        sup = self.start(("ERROR: HTTP 502: no backend (exit 1)", False))
        sup._run_task("a")
        doc = self.store.read("/plan/tasks/a")
        self.assertEqual((doc["method_review"], doc["status"], doc["infra_faults"]), ("due", "ready", 1))
        self.assertEqual(self.calls[-1], "method-review")

    def test_the_next_implementer_starts_with_no_old_history(self):
        sup = self.start()
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        for attempt in (2, 3, 4):
            sup._task_update("a", method_review={"attempt": 3})
            got = sup._stage_dispatch(f"s-a-implement-{attempt + 1}", "a", tree, "m", attempt=attempt, provider="p")
            self.assertEqual(got["continuation"], attempt == 4, attempt)
            sup.tracking.record_session_history(got["history_session_id"], [{"role": "user", "content": "x"}])


class WholeText(RunFixture):
    """The real path from the receipt of one session to the brief of the next one. Only the session is replaced."""

    def run_rounds(self, findings, review):
        sup = self.make([task("a", owns=["a.txt"])], rigor="high")
        self.briefs = []

        def session(tid, stage, command, worktree, provider, model, attempt, **kw):
            self.briefs.append((stage, briefs.brief_path(sup.run_dir, tid, stage, attempt).read_text()))
            done = [name for name, _text in self.briefs].count(stage)
            verdict, lines = "PASS", ["ok"]
            if stage == "implement":
                (Path(worktree) / "a.txt").write_text(f"change {done}\n")
                lines = ["PROOF: ok", "BREAK: ok"]
            elif stage == rigor.REVIEW_CASCADE_STAGE:
                verdict, lines = "FAIL", findings(done)
            elif stage == "method-review":
                lines = review
            head = wt.head(worktree, "HEAD")[:12] if stage != "implement" else "uncommitted"
            briefs.receipt_path(sup.run_dir, tid, stage, attempt).write_text(
                "\n".join([f"BRIEF {tid} | {head} | {verdict}", *lines]) + "\n")
            return Namespace(status={"exit_code": 0})
        sup.run_session = session
        sup._frontier_resolver_available = lambda: False
        sup._capability_preflight = lambda tid: True
        sup._task_update("a", diagnosis={"count": rigor.DIAGNOSIS_MAX})
        sup._run_task("a")
        stages = [name for name, _text in self.briefs]
        self.assertEqual(stages.count("method-review"), 1, stages)
        at = stages.index("method-review")
        self.assertEqual(stages[at + 1], "implement", stages)
        return self.briefs[at][1], self.briefs[at + 1][1]

    def test_the_implementer_gets_each_line_of_a_long_method_review(self):
        review = [f"step {n}: prove item {n}" for n in range(1, 61)]
        _asked, brief = self.run_rounds(lambda n: [f"HIGH [a.txt] the check of round {n} is missing in the code"], review)
        lines = brief.splitlines()
        self.assertEqual([line for line in lines if line.startswith("- step ")], [f"- {line}" for line in review])
        self.assertIn("HIGH [a.txt] the check of round 3 is missing in the code", brief)
        self.assertEqual(self.store.read("/plan/tasks/a/method_review/result"), review)

    def test_the_method_reviewer_gets_each_finding_of_each_failed_round(self):
        kinds = ["LOW", "LOW", "BLOCKING", "HIGH", "MEDIUM", "HIGH", "MEDIUM", "BLOCKING", "HIGH", "MEDIUM"]

        def findings(n):        # 120 lines: more than the 100-line summary of a failed attempt keeps
            return [line for i, kind in enumerate(kinds) for line in
                    [f"{kind} [a.txt] finding {i} of round {n} has no check", *(f"detail {i}.{d} of round {n}" for d in range(11))]]
        asked, _brief = self.run_rounds(findings, ["cause: the task is too large"])
        for n in (1, 2, 3):
            lost = [line for line in findings(n) if line not in asked]
            self.assertEqual(lost, [], f"round {n}")
        self.assertNotIn("left out", asked)


def test_open_findings_and_the_size_limits_do_not_cut_the_method_review() -> None:
    review = [f"step {n}" for n in range(200)]
    doc = {**task("a"), "method_review": {"attempt": 3, "result": review},
           "open_review_findings": {"review-cascade": [f"finding {n}" for n in range(100)],
                                    "security": [f"hole {n}" for n in range(100)]}}
    text = briefs.render(task=doc, role="implement", stage="implement", attempt=3, receipt=Path("r"),
                         findings=["Method review: step 0", "a new stage error"])
    assert [f"- {line}" for line in review] == [line for line in text.splitlines() if line.startswith("- step ")]
    assert "- a new stage error" in text and "Method review: step 0" not in text and "left out" in text


def test_a_result_of_an_older_version_shows_its_prefix_one_time() -> None:
    doc = {**task("a"), "method_review": {"attempt": 3, "result": ["Method review: keep a.ts"]}}
    text = briefs.render(task=doc, role="implement", stage="implement", attempt=3, receipt=Path("r"),
                         findings=["Method review: keep a.ts"])
    assert text.count("keep a.ts") == 1 and "- keep a.ts" in text
    for mark in ("due", None):
        assert "## Method review" not in briefs.render(task={**doc, "method_review": mark}, role="implement",
                                                       stage="implement", attempt=0, receipt=Path("r"))


def test_a_receipt_over_the_limit_says_what_is_left_out(tmp_path) -> None:
    path = tmp_path / "r.txt"
    tracking = Namespace(authorize_write=lambda *a, **k: None)
    first = "BRIEF a | uncommitted | PASS\n"
    harness.write_receipt(tracking, "a", path, first + "x" * harness.RECEIPT_MAX, ())
    assert f"({len(first)} more characters left out; `final_text` in usage.json" in path.read_text().splitlines()[-1]
    harness.write_receipt(tracking, "a", path, first + "y", ())
    assert path.read_text() == first + "y\n"


def test_the_brief_asks_for_the_method_and_lists_the_rounds() -> None:
    text = briefs.render(task=task("a"), role="review", stage="method-review", attempt=3,
                         receipt=Path("r"), findings=["Round 1: x"])
    assert "Review the method, not the code" in text and "- Round 1: x" in text


del RunFixture
