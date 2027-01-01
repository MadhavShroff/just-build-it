"""After three failed review rounds, one fresh session reviews the method, one time per task."""
from __future__ import annotations

import os
import time
from argparse import Namespace
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness
from jbi import briefs, rigor, supervisor, worktrees as wt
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

    def run_rounds(self, findings, review, amendments=()):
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
        select = sup._select_with_slot

        def select_late(state, role, **kw):     # the implementer waits for a model while the operator amends the task
            if role == "implement" and self.briefs and self.briefs[-1][0] == "method-review":
                sup._task_update("a", amendments=[{"at": time.time(), **a} for a in amendments])
            return select(state, role, **kw)
        sup._select_with_slot = select_late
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
        self.assertAlmostEqual(self.store.read("/plan/tasks/a/method_review/at"), time.time(), delta=300)

    def test_an_amendment_while_the_implementer_waits_is_in_its_brief(self):
        _asked, brief = self.run_rounds(lambda n: [f"HIGH [a.txt] the check of round {n} is missing in the code"],
                                        ["copy the old rows"], [{"reason": "r", "before": {}, "after": {"goal": "g"}}])
        self.assertIn("The task was amended after this review (goal).", brief)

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


def test_a_cut_receipt_names_a_complete_copy_that_stays(tmp_path) -> None:
    path = briefs.receipt_path(tmp_path, "a", "method-review", 3)
    path.parent.mkdir()
    tracking = Namespace(authorize_write=lambda *a, **k: None)
    first = "BRIEF a | uncommitted | PASS\n"
    edge = "x" * (harness.RECEIPT_MAX - len(first) - 3)      # the secret crosses the limit
    harness.write_receipt(tracking, "a", path, f"{first}{edge}SECRET-1 the last step", ("SECRET-1",))
    full = harness.full_receipt_path(path)
    assert full.parent == path.parent and full.name == "a-method-review-3.full.txt"
    assert full.read_text() == f"{first}{edge}[redacted] the last step\n"
    assert f"{full} holds the complete report" in path.read_text().splitlines()[-1] and "SEC" not in path.read_text()
    briefs.write(tmp_path, task=task("a"), role="review", stage="method-review", attempt=3)
    assert not path.exists() and not full.exists()      # a new session of the same attempt starts with no old text
    harness.write_receipt(tracking, "a", path, first + "y", ())
    assert path.read_text() == first + "y\n" and not full.exists()


def test_a_receipt_names_no_complete_copy_when_that_write_failed(tmp_path, monkeypatch) -> None:
    path, real, order = tmp_path / "r.txt", harness._write_text, []

    def write(target, text):
        order.append(target.name)
        if target != path:
            target.write_text("a part")
            raise OSError(28, "No space left on device")
        real(target, text)
    monkeypatch.setattr(harness, "_write_text", write)
    harness.write_receipt(Namespace(authorize_write=lambda *a, **k: None), "a", path,
                          "BRIEF a | uncommitted | PASS\n" + "x" * harness.RECEIPT_MAX, ())
    last = path.read_text().splitlines()[-1]
    assert order == ["r.full.txt", "r.txt"] and not harness.full_receipt_path(path).exists()
    assert "no complete copy: No space left on device" in last and "r.full.txt" not in last


def brief(doc, receipt=Path("r"), **kw) -> str:
    return briefs.render(**{"task": doc, "role": "implement", "stage": "implement", "attempt": 4, "receipt": receipt, **kw})


def reviewed(**kw) -> dict:
    return {**task("a"), "method_review": {"attempt": 3, "at": 100.0, "result": ["copy the old rows"], **kw}}


def test_the_present_task_and_newer_findings_win_over_the_method_review() -> None:
    text = brief(reviewed())
    assert ("The current goal, specification details, invariants, done criteria, acceptance and owned files always win "
            "over it.") in text
    assert "Newer decisions, diagnoses or findings also win over it." in text


def test_only_an_implementer_gets_the_method_review() -> None:
    for role, stage in (("review", "review-cascade"), ("security", "security"), ("review", "test-audit"),
                        ("review", "method-review"), ("review", "diagnosis"), ("merge", "merge")):
        assert "copy the old rows" not in brief(reviewed(), role=role, stage=stage), stage


def test_the_brief_says_when_an_amendment_is_newer_than_the_review(tmp_path) -> None:
    def amended(at, **after):
        return [{"at": at, "reason": "r", "before": {}, "after": after or {"invariants": ["copy no old rows"]}}]
    assert "The task was amended after this review (invariants)." in brief({**reviewed(), "amendments": amended(101.0)})
    assert "was amended" not in brief({**reviewed(), "amendments": amended(99.0)})
    assert "was amended" not in brief({**reviewed(), "amendments": amended(101.0, added=True)})
    # A review of an older JBI has no time. Its receipt gives one; without a receipt the order is not known.
    old = {**reviewed(at=None), "amendments": amended(99.0)}
    assert "this review has no time" in brief(old, tmp_path / "r")
    report = tmp_path / "a-method-review-3.txt"
    report.write_text("BRIEF a | x | PASS\n")
    for mtime, said in ((98, True), (100, False)):
        os.utime(report, (mtime, mtime))
        assert ("was amended after this review" in brief(old, tmp_path / "r")) is said


def test_a_review_that_an_older_version_cut_says_so(tmp_path) -> None:
    def old(n):
        return reviewed(result=[f"Method review: step {i}" for i in range(n)])
    note = "This review can be incomplete"
    assert note in brief(old(20), tmp_path / "r") and "The full text is in" not in brief(old(20), tmp_path / "r")
    report = tmp_path / "a-method-review-3.txt"
    report.write_text("BRIEF a | x | PASS\n")
    assert f"The full text is in {report}." in brief(old(20), tmp_path / "r")
    assert note not in brief(old(19), tmp_path / "r")
    assert note not in brief(reviewed(result=[f"step {i}" for i in range(20)]), tmp_path / "r")


def test_a_finding_about_the_method_review_stays() -> None:
    text = brief(reviewed(), findings=["Method review: copy the old rows", "Method review: a.ts was not split"])
    assert text.count("copy the old rows") == 1 and "- Method review: a.ts was not split" in text


def test_the_round_evidence_cuts_the_least_useful_lines_first() -> None:
    rounds = [["I read the diff.", "- **High** [a.ts] hole " + str(n), "detail of the hole " + "d" * 50,
               "2. low: a name " + "n" * 50, "detail of the name " + "m" * 50, "security: FAIL MEDIUM [b.ts] race"]
              for n in (1, 2, 3)]
    whole = supervisor._round_evidence(rounds, "R")
    assert whole == [f"Round {n}: {line}" for n, found in enumerate(rounds, 1) for line in found]
    size = sum(len(line) + 3 for line in whole)
    assert supervisor._round_evidence(rounds, "R", size) == whole
    for limit, gone, serious in ((size - 1, "detail of the name", 0), (600, "a name", 0), (330, "detail of the hole", 0),
                                 (100, "race", 4)):
        note, *kept = supervisor._round_evidence(rounds, "R", limit)
        assert sum(len(line) + 3 for line in kept) <= limit
        assert note.startswith(f"({len(whole) - len(kept)} lines") and f"{serious} of them" in note and "in R)" in note
        assert any(gone in line for line in whole if line not in kept), limit
        found = [line for line in kept if "hole " in line[:40] and "High" in line or "MEDIUM" in line]
        assert len(found) == 6 - serious, limit
    assert kept == ["Round 1: I read the diff.", *(f"Round {n}: {rounds[0][1][:-1]}{n}" for n in (1, 2))]


def test_each_form_of_a_severity_counts_as_serious() -> None:
    def cut(line):      # room for one line only
        return supervisor._round_evidence([["I read the whole diff first.", line]], "R", len(line) + 12)
    for line in ("FINDING [high] a.ts has a hole in it", "FINDING 2 [Medium, a.ts] the hole is there", "F1 (medium, a.ts) a hole",
                 "- F3 [blocking] a.ts has a hole", "[P1] a.ts has a hole in it", "- **[P2]** a.ts has a hole in it",
                 "severity: high, a.ts has a hole", "a.ts: " + "the hole is long " * 5 + "Severity: **medium**"):
        note, *kept = cut(line)
        assert kept == [f"Round 1: {line}"] and ", 0 of them" in note, line
    for line in ("FINDING [low] a.ts has a bad name", "F1 (low, a.ts) a bad name here", "[P3] a.ts has a bad name here",
                 "severity: low, a.ts has a bad name", "F4 [non-blocking] a.ts has a bad name", "the high load of a.ts is fine here"):
        assert cut(line)[1:] == ["Round 1: I read the whole diff first."], line


def test_a_line_over_the_limit_does_not_stop_the_shorter_lines() -> None:
    rounds = [["HIGH " + "x" * 500, "MEDIUM [b.ts] race", "a detail"], ["LOW " + "y" * 500, "HIGH [c.ts] leak"]]
    note, *kept = supervisor._round_evidence(rounds, "R", 120)
    assert kept == ["Round 1: MEDIUM [b.ts] race", "Round 1: a detail", "Round 2: HIGH [c.ts] leak"]
    assert note.startswith("(2 lines") and "1 of them" in note


def test_three_rounds_of_full_receipts_fit_the_context_of_the_method_reviewer() -> None:
    one = [line for i in range(400) for line in (f"{'HIGH' if i % 40 == 0 else 'LOW'} [a.ts] finding {i}", "x" * 380)]
    rounds = [one] * 3
    assert sum(map(len, one)) * 3 > 450_000
    text = brief(task("a"), role="review", stage="method-review", findings=supervisor._round_evidence(rounds, "R"),
                 shared_diff="d" * briefs.SHARED_DIFF_MAX_CHARS)
    assert len(text) < 250_000 and "left out by the size limit, 0 of them" in text
    assert text.count("- Round 1: HIGH") == text.count("- Round 3: HIGH") == 10


class Resolver(RunFixture):
    def test_a_conflict_resolver_gets_no_method_review_and_a_scope_resolver_does(self):
        sup = self.make([task("a", owns=["a.txt"])], rigor="high")
        sup._task_update("a", method_review=reviewed()["method_review"])
        tree, seen = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees"), []
        sup._task_lease("a", tree)
        for place, text in ((tree, "ours\n"), (self.repo, "theirs\n")):
            (place / "a.txt").write_text(text)
            head = wt.commit_all(place, text)
        sup._agent_stage = lambda doc, stage, *a, **k: seen.append((stage.label, brief(doc))) or (False, "no", "m")
        for reason in ("merge_conflict", "ownership_gap"):
            sup._run_conflict_resolver_subagent("a", tree, ["a.txt"], head, reason)
        self.assertEqual([(label, "copy the old rows" in text) for label, text in seen],
                         [("Conflict resolver", False), ("Scope-gap resolver", True)])
        self.assertEqual(self.store.read("/plan/tasks/a/method_review/result"), ["copy the old rows"])


def test_the_brief_asks_for_the_method_and_lists_the_rounds() -> None:
    text = briefs.render(task=task("a"), role="review", stage="method-review", attempt=3,
                         receipt=Path("r"), findings=["Round 1: x"])
    assert "Review the method, not the code" in text and "- Round 1: x" in text


del RunFixture
