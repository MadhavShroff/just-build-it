"""After three failed review rounds, one fresh session reviews the method, one time per task."""
from __future__ import annotations

from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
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


def test_the_brief_asks_for_the_method_and_lists_the_rounds() -> None:
    text = briefs.render(task=task("a"), role="review", stage="method-review", attempt=3,
                         receipt=Path("r"), findings=["Round 1: x"])
    assert "Review the method, not the code" in text and "- Round 1: x" in text


del RunFixture
