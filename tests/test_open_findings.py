"""Tests for persistent open review findings across stage errors, diagnosis, and retries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest import mock

import jbi
from jbi import briefs, models, rigor, supervisor, taskkey, worktrees as wt
from jbi.store import Changes
from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor

FC02044_FIRST_BRIEF_SHA256 = "e834478d9d332da0a92ed6abe77d80f327c890b6ebd7cc6c4bfdf45f75e1d5bc"
FC02044_RETRY_BRIEF_SHA256 = "c4a8146c0935b301f5dab46b8a340b45ffcae0a70afd135dfbe2a09a52d1dafb"

TWO_FINDINGS = [
    "review-cascade: HIGH: F1 guard null tenantId in src/app.ts:12",
    "security: HIGH: F2 scrub raw token from audit log in src/app.ts:44",
]
ACCEPTANCE_ERROR = "exit 1\nFAIL src/app.spec.ts: expected 200, got 500"


def _make_impl_session(sup: supervisor.Supervisor, impl_briefs: list[str], *, pause_on: int | None = None):
    calls = 0

    def fake_run_session(task, role, cmd, cwd, provider, model, attempt, **kw):
        nonlocal calls
        calls += 1
        brief_file = briefs.brief_path(sup.run_dir, task, role, attempt)
        receipt_file = briefs.receipt_path(sup.run_dir, task, role, attempt)
        impl_briefs.append(brief_file.read_text(encoding="utf-8"))
        target = Path(cwd) / "src" / "app.ts"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"export const rev = {calls};\n", encoding="utf-8")
        receipt_file.write_text(f"BRIEF {task} | uncommitted | PASS\nDID: rev {calls}\n", encoding="utf-8")
        if pause_on is not None and calls == pause_on:
            sup._task_update(task, status="paused")
        return type("S", (), {"status": {"exit_code": 0, "reason": None}})()

    return fake_run_session


def test_two_open_findings_survive_stage_error_and_appear_in_next_brief(tmp_path: Path) -> None:
    """Two findings from a failed review survive an acceptance error and appear in the next brief."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="open-two")
    try:
        impl_briefs: list[str] = []
        acc_outcomes = [(True, "exit 0"), (False, ACCEPTANCE_ERROR)]
        review_outcomes = [(False, "\n".join(TWO_FINDINGS), "m")]

        sup.run_session = _make_impl_session(sup, impl_briefs, pause_on=3)
        sup._run_acceptance_command = lambda _t, _w: acc_outcomes.pop(0)
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        sup._parallel_gate_fanout = lambda _t, _l, _w, _f: review_outcomes.pop(0)
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        sup._run_task_body("T1")

        assert len(impl_briefs) == 3, f"expected 3 implement briefs, got {len(impl_briefs)}"
        # Attempt 2 sees both open review findings with no duplicate Stage error section.
        assert "## Open review findings" in impl_briefs[1]
        assert "## Stage error" not in impl_briefs[1]
        for item in TWO_FINDINGS:
            assert item in impl_briefs[1]
        # Attempt 3 runs after acceptance failed and still carries both open review findings plus the stage error.
        assert "## Open review findings" in impl_briefs[2]
        assert "## Stage error" in impl_briefs[2]
        for item in TWO_FINDINGS:
            assert item in impl_briefs[2]
        assert "FAIL src/app.spec.ts: expected 200, got 500" in impl_briefs[2]
        assert store.read("/plan/tasks/T1/open_review_findings") == TWO_FINDINGS
    finally:
        store.close()
        sup.tracking.close()


def test_closed_finding_leaves_list_and_passing_review_clears_all(tmp_path: Path) -> None:
    """A finding closed by a later review leaves open_review_findings, and a passing review clears the list."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="close-one")
    try:
        impl_briefs: list[str] = []
        diag_briefs: list[str] = []
        acc_outcomes = [(True, "exit 0"), (True, "exit 0"), (False, ACCEPTANCE_ERROR), (True, "exit 0")]
        review_outcomes = [
            (False, "\n".join(TWO_FINDINGS), "m"),
            (False, TWO_FINDINGS[1], "m"),
            (True, "all parallel gates passed", "m"),
        ]
        impl_session = _make_impl_session(sup, impl_briefs)

        def fake_run_session(task, stage_name, cmd, cwd, provider, model, attempt, **kw):
            if stage_name == rigor.DIAGNOSIS.name:
                brief_file = briefs.brief_path(sup.run_dir, task, stage_name, attempt)
                receipt_file = briefs.receipt_path(sup.run_dir, task, stage_name, attempt)
                diag_briefs.append(brief_file.read_text(encoding="utf-8"))
                receipt_file.write_text(
                    f"BRIEF {task} | uncommitted | PASS\nACTION: fix\nGUIDANCE: fix acceptance and F2\n",
                    encoding="utf-8",
                )
                return type("S", (), {"status": {"exit_code": 0, "reason": None}})()
            return impl_session(task, stage_name, cmd, cwd, provider, model, attempt, **kw)

        def fake_review(_task, _level, _wt, _findings):
            res = review_outcomes.pop(0)
            if res[0]:
                sup._task_update("T1", status="paused")
            return res

        sup.run_session = fake_run_session
        sup._run_acceptance_command = lambda _t, _w: acc_outcomes.pop(0)
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        sup._parallel_gate_fanout = fake_review
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        # Attempts 1-3 end by queueing diagnosis after 3 stalls; run diagnosis, then attempt 4.
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/open_review_findings") == [TWO_FINDINGS[1]]
        assert (store.read("/plan/tasks/T1/diagnosis") or {}).get("due") is True
        sup._run_task_body("T1")   # runs diagnosis and retries the task
        sup._run_task_body("T1")   # runs attempt 4, passes acceptance and review-cascade

        assert len(impl_briefs) == 4, f"expected 4 implement briefs, got {len(impl_briefs)}"
        assert len(diag_briefs) == 1, f"expected 1 diagnosis brief, got {len(diag_briefs)}"
        # Attempt 3 runs after round 2 closed F1: only F2 stays.
        assert TWO_FINDINGS[0] not in impl_briefs[2]
        assert TWO_FINDINGS[1] in impl_briefs[2]
        # Diagnosis after attempt 3's acceptance error names F2 and does not revive F1.
        assert TWO_FINDINGS[0] not in diag_briefs[0]
        assert TWO_FINDINGS[1] in diag_briefs[0]
        # Attempt 4 runs after acceptance error and diagnosis: F1 stays absent, F2 and stage error both appear.
        assert "## Open review findings" in impl_briefs[3]
        assert "## Stage error" in impl_briefs[3]
        assert TWO_FINDINGS[0] not in impl_briefs[3]
        assert TWO_FINDINGS[1] in impl_briefs[3]
        assert "FAIL src/app.spec.ts: expected 200, got 500" in impl_briefs[3]
        assert "Diagnosis GUIDANCE: fix acceptance and F2" in impl_briefs[3]
        # Round 3 passed: open_review_findings is now empty.
        assert store.read("/plan/tasks/T1/open_review_findings") == []
    finally:
        store.close()
        sup.tracking.close()


def test_ci_refusal_and_host_check_do_not_clobber_open_findings(tmp_path: Path) -> None:
    """CI head refusals and host-only checks never replace open_review_findings."""
    review_stage = rigor.stage("high", rigor.REVIEW_CASCADE_STAGE)
    dry_run_stage = rigor.stage("high", rigor.DRY_RUN_STAGE)
    assert not supervisor._is_review_findings_verdict(review_stage, ["CI red (job 9, PR #12, head abc)"])
    assert not supervisor._is_review_findings_verdict(review_stage, ["methodology-audit: methodology-audit (host): dirty"])
    assert not supervisor._is_review_findings_verdict(review_stage, ["empty diff against develop: no changes"])
    assert not supervisor._is_review_findings_verdict(review_stage, ["anything"], ci_refused=True)
    assert not supervisor._is_review_findings_verdict(dry_run_stage, ["dry-run finding"])
    assert supervisor._is_review_findings_verdict(review_stage, [TWO_FINDINGS[0]])

    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="ci-refuse")
    try:
        sup._task_update("T1", open_review_findings=TWO_FINDINGS)
        # Use a refusal body without the "CI red" prefix so the test fails if _run_stage's model=None guard is deleted.
        ci_red = "verdict RED (job 9, PR #12, head abc123456789)\nFAIL e2e/login.spec.ts: 500 error"
        impl_briefs: list[str] = []
        ci_calls = 0

        def fake_ci_refused(_tid, _wt):
            nonlocal ci_calls
            ci_calls += 1
            return ci_red if ci_calls == 2 else None

        sup.run_session = _make_impl_session(sup, impl_briefs, pause_on=2)
        sup._ci_refused_head = fake_ci_refused
        sup._run_acceptance_command = mock.Mock(return_value=(True, "exit 0"))
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        sup._run_task_body("T1")

        assert store.read("/plan/tasks/T1/open_review_findings") == TWO_FINDINGS
        assert len(impl_briefs) == 2
        assert "## Open review findings" in impl_briefs[1]
        assert "## Stage error" in impl_briefs[1]
        for item in TWO_FINDINGS:
            assert item in impl_briefs[1]
        assert "FAIL e2e/login.spec.ts: 500 error" in impl_briefs[1]

        # Real host mechanical check failure (source changed with no test file) through real _parallel_gate_fanout.
        sup._ci_refused_head = mock.Mock(return_value=None)
        sup.run_session = _make_impl_session(sup, impl_briefs, pause_on=1)
        sup._task_update("T1", status="ready", resume_after="acceptance")
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/open_review_findings") == TWO_FINDINGS
        assert any("methodology-audit (host):" in line for line in (store.read("/plan/tasks/T1/findings") or []))
    finally:
        store.close()
        sup.tracking.close()


def test_diagnosis_names_open_findings_within_brief_budget_and_keeps_them(tmp_path: Path) -> None:
    """Diagnosis keeps open review findings inside the 100-item brief budget and preserves them after retry."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="diag-open")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        ci_lines = [f"CI failure line {i}" for i in range(100)]
        sup._task_update(
            "T1",
            findings=ci_lines,
            open_review_findings=TWO_FINDINGS,
            diagnosis={"due": True, "count": 0, "reason": "8 failed attempts"},
        )
        seen: list[list[str]] = []

        def fake_agent_stage(doc, stage, worktree, findings, **kw):
            seen.append(list(findings))
            return True, "ACTION: fix\nGUIDANCE: fix open review findings first", "m"

        sup._agent_stage = fake_agent_stage
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        sup._diagnose("T1", {**store.read("/plan/tasks/T1"), "id": "T1"}, tree)

        assert seen, "_diagnose did not run the diagnosis stage"
        assert len(seen[0]) <= 100, f"diagnosis findings exceeded briefs.render 100-item cap: {len(seen[0])}"
        diag_brief = briefs.render(
            task=store.read("/plan/tasks/T1"),
            role="review",
            stage="diagnosis",
            attempt=3,
            receipt=tmp_path / "diag-receipt.txt",
            findings=seen[0],
        )
        for item in TWO_FINDINGS:
            assert item in seen[0], f"missing from diagnosis findings: {item}"
            assert item in diag_brief, f"dropped from rendered diagnosis brief: {item}"
        # After diagnosis retries the task, open_review_findings stay on the task and reach the next brief.
        updated = store.read("/plan/tasks/T1")
        assert updated["open_review_findings"] == TWO_FINDINGS
        next_brief = briefs.render(
            task=updated,
            role="implement",
            stage="implement",
            attempt=4,
            receipt=tmp_path / "impl-receipt.txt",
            findings=updated["findings"],
            open_review_findings=updated["open_review_findings"],
        )
        assert "## Open review findings" in next_brief
        assert "## Stage error" in next_brief
        for item in TWO_FINDINGS:
            assert item in next_brief
        assert "Diagnosis GUIDANCE: fix open review findings first" in next_brief
    finally:
        store.close()
        sup.tracking.close()


def test_long_brief_shares_budget_between_open_findings_and_stage_errors(tmp_path: Path) -> None:
    """When total finding lines exceed MAX_FINDING_LINES, unused error budget goes to open review findings."""
    task = {"id": "T1", "title": "T1", "goal": "Fix", "owns": ["src/**"], "acceptance": "true"}
    review_items = [f"review item {i}\ndetail {i}" for i in range(85)]
    short_errors = [f"stage error {i}" for i in range(5)]
    rendered = briefs.render(
        task=task,
        role="implement",
        stage="implement",
        attempt=2,
        receipt=tmp_path / "r1.txt",
        findings=short_errors,
        open_review_findings=review_items,
    )
    assert "## Open review findings" in rendered
    assert "## Stage error" in rendered
    assert "review item 65" in rendered
    assert "stage error 4" in rendered

    long_errors = [f"stage error {i}\nextra {i}" for i in range(60)]
    both_long = briefs.render(
        task=task,
        role="implement",
        stage="implement",
        attempt=2,
        receipt=tmp_path / "r2.txt",
        findings=long_errors,
        open_review_findings=review_items,
    )
    assert "## Open review findings" in both_long
    assert "## Stage error" in both_long
    assert "more review finding lines left out" in both_long
    assert "more stage error lines left out" in both_long


def test_task_with_no_open_finding_gets_unchanged_brief_and_cache_key(tmp_path: Path) -> None:
    """A task with no open finding matches commit fc02044's exact brief and cache key, and changes once findings open."""
    task = {"id": "T1", "title": "T1", "goal": "Fix app", "owns": ["src/app.ts"], "acceptance": "true"}
    receipt = Path("/fixed/r.txt")
    plain_first = briefs.render(task=task, role="implement", stage="implement", attempt=0, receipt=receipt)
    empty_first = briefs.render(
        task=task, role="implement", stage="implement", attempt=0, receipt=receipt, open_review_findings=[]
    )
    assert hashlib.sha256(plain_first.encode("utf-8")).hexdigest() == FC02044_FIRST_BRIEF_SHA256
    assert empty_first == plain_first
    assert "## Open review findings" not in empty_first
    assert "## Stage error" not in empty_first
    assert "jbi-preflight" not in empty_first

    err = ["FAIL src/app.spec.ts: expected 200, got 500"]
    plain_retry = briefs.render(
        task=task, role="implement", stage="implement", attempt=1, receipt=receipt, findings=err
    )
    empty_retry = briefs.render(
        task=task, role="implement", stage="implement", attempt=1, receipt=receipt,
        findings=err, open_review_findings=[],
    )
    assert hashlib.sha256(plain_retry.encode("utf-8")).hexdigest() == FC02044_RETRY_BRIEF_SHA256
    assert empty_retry == plain_retry
    assert "## Findings from the last attempt" in empty_retry
    assert "## Open review findings" not in empty_retry
    assert "## Stage error" not in empty_retry

    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/app.ts"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="no-open")
    try:
        impl_stage = rigor.stage("high", "implement")
        state = store.snapshot()[1]
        choice = models.select(
            state, "implement", task=state["plan"]["tasks"]["T1"], attempts=0,
            pool=sup.provider_pool, cooldowns=sup.cooldowns,
        )
        fc02044_payload = {
            "v": taskkey.KEY_VERSION,
            "jbi": jbi.__version__,
            "goal": taskkey.normalise(task_doc["goal"]),
            "owns": [["src/app.ts", taskkey.MISSING]],
            "deps": [],
            "acceptance": taskkey.normalise(task_doc["acceptance"]),
            "retry": taskkey.normalise(" ".join(err)),
            "rigor": "high",
            "stage": "implement",
            "role": "implement",
            "provider": choice.provider,
            "model": choice.model,
            "tier": choice.tier,
        }
        fc02044_key = hashlib.sha256(
            json.dumps(fc02044_payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

        key_none = sup._taskkey("T1", impl_stage, base, err)
        sup._task_update("T1", open_review_findings=[])
        key_empty = sup._taskkey("T1", impl_stage, base, err)
        sup._task_update("T1", open_review_findings=TWO_FINDINGS)
        key_open = sup._taskkey("T1", impl_stage, base, err)
        assert key_none == fc02044_key
        assert key_empty == fc02044_key
        assert key_open != fc02044_key
    finally:
        store.close()
        sup.tracking.close()


def test_non_verdict_failures_preserve_open_findings_and_host_prose_updates_them(tmp_path: Path) -> None:
    """Turn-cap stops, read-only spins, gate-thread exceptions, and CI refusals keep open findings; `(host)` prose updates them."""
    review_stage = rigor.stage("medium", rigor.REVIEW_CASCADE_STAGE)
    assert not supervisor._is_review_findings_verdict(review_stage, ["ERROR: max_turns 80 reached (exit 1)"])
    assert not supervisor._is_review_findings_verdict(review_stage, ["review-cascade: ERROR: max_turns 80 reached (exit 1)"])
    assert not supervisor._is_review_findings_verdict(review_stage, ["unproductive read-only spin: 12 reads"])
    assert not supervisor._is_review_findings_verdict(review_stage, ["review-cascade: RuntimeError: boom"], model=None)
    host_prose = "review-cascade: HIGH: bind loopback instead of 0.0.0.0 (host) in src/app.ts:12"
    assert supervisor._is_review_findings_verdict(review_stage, [host_prose], model="m")

    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="medium", name="non-verdict")
    try:
        impl_briefs: list[str] = []
        expected_f1 = TWO_FINDINGS[0]
        agent_outcomes: list[object] = [
            (False, "HIGH: F1 guard null tenantId in src/app.ts:12", "m"),
            (False, "ERROR: max_turns 80 reached (exit 1)", "m"),
            (False, "unproductive read-only spin: 10 reads without edits", "m"),
            RuntimeError("gate thread crashed"),
            (False, "HIGH: bind loopback instead of 0.0.0.0 (host) in src/app.ts:12", "m"),
        ]

        orig_agent_stage = sup._agent_stage

        def fake_agent_stage(task, stage, worktree, findings, **kw):
            if stage.name != rigor.REVIEW_CASCADE_STAGE:
                return orig_agent_stage(task, stage, worktree, findings, **kw)
            outcome = agent_outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        rev = 0

        def make_round_session(pause_on: int):
            calls = 0

            def fake_run_session(task, role, cmd, cwd, provider, model, attempt, **kw):
                nonlocal calls, rev
                calls += 1
                rev += 1
                brief_file = briefs.brief_path(sup.run_dir, task, role, attempt)
                receipt_file = briefs.receipt_path(sup.run_dir, task, role, attempt)
                impl_briefs.append(brief_file.read_text(encoding="utf-8"))
                target = Path(cwd) / "src" / "app.ts"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"export const rev = {rev};\n", encoding="utf-8")
                receipt_file.write_text(f"BRIEF {task} | uncommitted | PASS\nDID: rev {rev}\n", encoding="utf-8")
                if calls == pause_on:
                    sup._task_update(task, status="paused")
                return type("S", (), {"status": {"exit_code": 0, "reason": None}})()

            return fake_run_session

        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = mock.Mock(return_value=(True, "exit 0"))
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        for idx, expected_open in enumerate((
            [expected_f1],
            [expected_f1],
            [expected_f1],
            [expected_f1],
            [host_prose],
        )):
            sup.run_session = make_round_session(pause_on=2 if idx == 0 else 1)
            sup._task_update(
                "T1",
                status="ready",
                attempts=0,
                attempt_history=[],
                stage_stall_count=0,
                diagnosis=None,
                method_review=None,
            )
            sup._run_task_body("T1")
            assert store.read("/plan/tasks/T1/open_review_findings") == expected_open
            assert expected_open[0] in impl_briefs[-1]

        assert not agent_outcomes, f"unconsumed outcomes: {agent_outcomes}"

        # Non-"CI red" CI refusal still preserves open_review_findings via model=None.
        ci_calls = 0

        def fake_ci_refused(_tid, _wt):
            nonlocal ci_calls
            ci_calls += 1
            return "verdict RED (job 9, PR #12)\nFAIL e2e/login.spec.ts: 500" if ci_calls == 2 else None

        sup._ci_refused_head = fake_ci_refused
        sup.run_session = make_round_session(pause_on=1)
        sup._task_update(
            "T1",
            status="ready",
            attempts=0,
            attempt_history=[],
            stage_stall_count=0,
            diagnosis=None,
            method_review=None,
        )
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/open_review_findings") == [host_prose]
        assert host_prose in impl_briefs[-1]
    finally:
        store.close()
        sup.tracking.close()


def test_mixed_parallel_gate_outage_keeps_outaged_gate_findings_and_drops_outage_text(tmp_path: Path) -> None:
    """In real parallel gate threads, a mixed outage preserves the outaged gate's prior findings and stores no outage text."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="mixed-outage")
    try:
        impl_briefs: list[str] = []
        round_num = 0
        f1 = "HIGH: F1 guard null tenantId in src/app.ts:12"
        f1_new = "HIGH: F1b guard empty tenantId in src/app.ts:15"
        f2 = "HIGH: F2 scrub raw token from audit log in src/app.ts:44\nsee src/audit.ts:9"
        f3 = "HIGH: F3 assert error response in src/app.spec.ts:20"
        orig_agent_stage = sup._agent_stage

        def fake_agent_stage(task, stage, worktree, findings, **kw):
            if stage.role == "implement":
                return orig_agent_stage(task, stage, worktree, findings, **kw)
            if round_num == 1:
                if stage.name == rigor.REVIEW_CASCADE_STAGE:
                    return False, f1, "m-rev"
                if stage.name == rigor.SECURITY_STAGE:
                    return False, f2, "m-sec"
                return True, "ok", "m-ta"
            if round_num == 2:
                if stage.name == rigor.REVIEW_CASCADE_STAGE:
                    return False, f1_new, "m-rev"
                if stage.name == rigor.SECURITY_STAGE:
                    return False, "no valid receipt (exit 1, timeout)", "m-sec"
                return True, "ok", "m-ta"
            if round_num == 3:
                if stage.name == rigor.REVIEW_CASCADE_STAGE:
                    return True, "ok", "m-rev"
                if stage.name == rigor.SECURITY_STAGE:
                    raise RuntimeError("security worker crashed")
                if stage.name == rigor.TEST_AUDIT_STAGE:
                    return False, f3, "m-ta"
            return True, "ok", "m"

        rev = 0

        def make_round_session(pause_on: int):
            calls = 0

            def fake_run_session(task, role, cmd, cwd, provider, model, attempt, **kw):
                nonlocal calls, rev
                calls += 1
                rev += 1
                brief_file = briefs.brief_path(sup.run_dir, task, role, attempt)
                receipt_file = briefs.receipt_path(sup.run_dir, task, role, attempt)
                impl_briefs.append(brief_file.read_text(encoding="utf-8"))
                target = Path(cwd) / "src" / "app.ts"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"export const rev = {rev};\n", encoding="utf-8")
                spec = Path(cwd) / "src" / "app.spec.ts"
                spec.write_text(f"export const specRev = {rev};\n", encoding="utf-8")
                receipt_file.write_text(f"BRIEF {task} | uncommitted | PASS\nDID: rev {rev}\n", encoding="utf-8")
                if calls == pause_on:
                    sup._task_update(task, status="paused")
                return type("S", (), {"status": {"exit_code": 0, "reason": None}})()

            return fake_run_session

        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = mock.Mock(return_value=(True, "exit 0"))
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        # Round 1: review-cascade fails with F1, security fails with multi-line F2, test-audit passes.
        round_num = 1
        sup.run_session = make_round_session(pause_on=2)
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/open_review_findings") == [
            "review-cascade: HIGH: F1 guard null tenantId in src/app.ts:12",
            "security: HIGH: F2 scrub raw token from audit log in src/app.ts:44",
            "see src/audit.ts:9",
        ]

        # Round 2: review-cascade updates F1->F1b while security times out -> F1b updates, F2 stays, timeout is dropped.
        round_num = 2
        sup.run_session = make_round_session(pause_on=1)
        sup._task_update("T1", status="ready", attempts=0, attempt_history=[], stage_stall_count=0)
        sup._run_task_body("T1")
        open_after_r2 = store.read("/plan/tasks/T1/open_review_findings")
        assert open_after_r2 == [
            "review-cascade: HIGH: F1b guard empty tenantId in src/app.ts:15",
            "security: HIGH: F2 scrub raw token from audit log in src/app.ts:44",
            "see src/audit.ts:9",
        ]
        assert not any("no valid receipt" in line or "timeout" in line for line in open_after_r2)
        assert "review-cascade: HIGH: F1b guard empty tenantId in src/app.ts:15" in impl_briefs[-1]
        assert "security: HIGH: F2 scrub raw token from audit log in src/app.ts:44" in impl_briefs[-1]

        # Round 3: review-cascade passes (closing F1), security raises in its gate thread, test-audit reports F3.
        round_num = 3
        sup.run_session = make_round_session(pause_on=1)
        sup._task_update("T1", status="ready", attempts=0, attempt_history=[], stage_stall_count=0)
        sup._run_task_body("T1")
        open_after_r3 = store.read("/plan/tasks/T1/open_review_findings")
        assert open_after_r3 == [
            "security: HIGH: F2 scrub raw token from audit log in src/app.ts:44",
            "see src/audit.ts:9",
            "test-audit: HIGH: F3 assert error response in src/app.spec.ts:20",
        ]
        assert not any("RuntimeError" in line or "crashed" in line for line in open_after_r3)
        assert "review-cascade: HIGH: F1" not in impl_briefs[-1]
        assert "security: HIGH: F2 scrub raw token from audit log in src/app.ts:44" in impl_briefs[-1]
        assert "test-audit: HIGH: F3 assert error response in src/app.spec.ts:20" in impl_briefs[-1]
    finally:
        store.close()
        sup.tracking.close()


def test_diagnosis_findings_strips_blank_lines_so_open_findings_stay_in_brief(tmp_path: Path) -> None:
    """Blank lines in stop findings never push open review findings past briefs.render's 100-item cap."""
    # Exact Finding 3 scenario: 1 blank line + 98 CI lines + F1 at index 99 (len(flat_findings) == 99).
    f1 = TWO_FINDINGS[0]
    findings_exact = ["", *(f"CI failure line {i}" for i in range(98)), f1]
    # Also verify the >99 branch when blank lines precede F1 and more CI lines follow.
    findings_over = ["", "   ", f1, *(f"CI failure line {i}" for i in range(105))]
    # Without open findings, raw findings pass through unchanged.
    assert supervisor._diagnosis_findings(findings_exact, []) is findings_exact

    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="diag-blank")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        for case_findings in (findings_exact, findings_over):
            seen: list[list[str]] = []
            sup._task_update(
                "T1",
                findings=case_findings,
                open_review_findings=[f1],
                diagnosis={"due": True, "count": 0, "reason": "8 failed attempts"},
            )
            sup._agent_stage = lambda doc, stage, worktree, f, _s=seen, **kw: (
                _s.append(list(f)) or (True, "ACTION: fix\nGUIDANCE: fix F1", "m")
            )
            sup._diagnose("T1", {**store.read("/plan/tasks/T1"), "id": "T1"}, tree)
            assert seen and len(seen[0]) <= 100
            assert all(str(x).strip() for x in seen[0])
            diag_brief = briefs.render(
                task=store.read("/plan/tasks/T1"),
                role="review",
                stage="diagnosis",
                attempt=3,
                receipt=tmp_path / "diag-blank-receipt.txt",
                findings=seen[0],
            )
            assert f1 in diag_brief, f"open finding dropped from diagnosis brief: {len(seen[0])} items"
    finally:
        store.close()
        sup.tracking.close()


def test_dispatch_cap_updates_open_review_findings_before_diagnosis(tmp_path: Path) -> None:
    """When total_dispatches exceeds MAX_TOTAL_DISPATCHES on a failed review, open_review_findings updates before diagnosis."""
    f1_cascade = "review-cascade: HIGH: F1 stale finding from round 1"
    f2_raw = "HIGH: F2 latest finding from round 2"
    f2_cascade = f"review-cascade: {f2_raw}"

    for rigor_level, prior_open, expected_open in (
        ("high", [f1_cascade], [f2_cascade]),
        ("fast", ["HIGH: F1 stale finding from round 1"], [f2_raw]),
    ):
        sub_tmp = tmp_path / rigor_level
        sub_tmp.mkdir()
        _origin, repo, _base = _make_repo_with_origin(sub_tmp, branch="develop")
        task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
        sup, store = _make_supervisor(sub_tmp, repo, [task_doc], rigor_level=rigor_level, name=f"cap-{rigor_level}")
        try:
            impl_briefs: list[str] = []
            diag_briefs: list[str] = []
            orig_agent_stage = sup._agent_stage

            def fake_agent_stage(task, stage, worktree, findings, _orig=orig_agent_stage, **kw):
                if stage.role == "implement" or stage == rigor.DIAGNOSIS:
                    return _orig(task, stage, worktree, findings, **kw)
                if stage.name in (rigor.REVIEW_CASCADE_STAGE, "review-1"):
                    return False, f2_raw, "m-rev"
                return True, "ok", "m-other"

            rev = 0

            def fake_run_session(task, stage_name, cmd, cwd, provider, model, attempt, **kw):
                nonlocal rev
                brief_file = briefs.brief_path(sup.run_dir, task, stage_name, attempt)
                receipt_file = briefs.receipt_path(sup.run_dir, task, stage_name, attempt)
                if stage_name == rigor.DIAGNOSIS.name:
                    diag_briefs.append(brief_file.read_text(encoding="utf-8"))
                    receipt_file.write_text(
                        f"BRIEF {task} | uncommitted | PASS\nACTION: fix\nGUIDANCE: fix F2\n",
                        encoding="utf-8",
                    )
                    return type("S", (), {"status": {"exit_code": 0, "reason": None}})()
                rev += 1
                impl_briefs.append(brief_file.read_text(encoding="utf-8"))
                target = Path(cwd) / "src" / "app.ts"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"export const rev = {rev};\n", encoding="utf-8")
                spec = Path(cwd) / "src" / "app.spec.ts"
                spec.write_text(f"export const specRev = {rev};\n", encoding="utf-8")
                receipt_file.write_text(f"BRIEF {task} | uncommitted | PASS\nDID: rev {rev}\n", encoding="utf-8")
                if rev == 2:
                    sup._task_update(task, status="paused")
                return type("S", (), {"status": {"exit_code": 0, "reason": None}})()

            sup.run_session = fake_run_session
            sup._agent_stage = fake_agent_stage
            sup._run_acceptance_command = mock.Mock(return_value=(True, "exit 0"))
            sup._run_registry_tests = mock.Mock(return_value=(True, []))
            sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
            sup._review_blocked = mock.Mock(return_value=None)
            sup._task_dispatch_count = mock.Mock(return_value=rigor.MAX_TOTAL_DISPATCHES + 1)
            sup._task_update("T1", open_review_findings=prior_open)

            # Dispatch 26 review fails with F2 -> queues diagnosis with open_review_findings updated to F2.
            sup._run_task_body("T1")
            assert (store.read("/plan/tasks/T1/diagnosis") or {}).get("due") is True
            assert store.read("/plan/tasks/T1/open_review_findings") == expected_open

            # Diagnosis runs and reads F2 (not stale F1), then next retry attempt brief names F2 only.
            sup._run_task_body("T1")
            sup._task_dispatch_count = mock.Mock(return_value=1)
            sup._run_task_body("T1")
            assert len(diag_briefs) == 1
            assert expected_open[0] in diag_briefs[0]
            assert prior_open[0] not in diag_briefs[0]
            assert len(impl_briefs) >= 2
            assert expected_open[0] in impl_briefs[-1]
            assert prior_open[0] not in impl_briefs[-1]
        finally:
            store.close()
            sup.tracking.close()


def test_parallel_gate_pass_clears_open_findings_atomically_before_standdown(tmp_path: Path) -> None:
    """_parallel_gate_fanout clears open_review_findings in the same commit that marks all gates passed."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="atomic-clear")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        (tree / "src").mkdir(parents=True, exist_ok=True)
        (tree / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
        (tree / "src" / "app.spec.ts").write_text("export const s = 1;\n", encoding="utf-8")
        head = wt.commit_all(tree, "impl commit")
        sup._task_update(
            "T1",
            commit=head,
            resume_after="acceptance",
            open_review_findings=TWO_FINDINGS,
        )
        sup._agent_stage = mock.Mock(return_value=(True, "ok", "m-gate"))
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        orig_commit = store.commit
        triggered_standdown = False

        def commit_and_standdown(kind, changes, meta=None):
            nonlocal triggered_standdown
            res = orig_commit(kind, changes, meta)
            if kind == "task.stage" and any(
                op.get("path") == "/plan/tasks/T1/failed_gates" and op.get("value") == []
                for op in changes.ops
            ):
                triggered_standdown = True
                sup._stopping = "standdown"
            return res

        store.commit = commit_and_standdown
        sup._run_task_body("T1")
        assert triggered_standdown, "expected _parallel_gate_fanout task.stage commit"
        assert store.read("/plan/tasks/T1/failed_gates") == []
        assert store.read("/plan/tasks/T1/open_review_findings") == []
    finally:
        store.close()
        sup.tracking.close()


def test_standalone_resumed_security_pass_keeps_sibling_gate_findings(tmp_path: Path) -> None:
    """A standalone pass on resumed `security` removes only security findings while sibling gates stay failed."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="resumed-sec")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        (tree / "src").mkdir(parents=True, exist_ok=True)
        (tree / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
        (tree / "src" / "app.spec.ts").write_text("export const s = 1;\n", encoding="utf-8")
        head = wt.commit_all(tree, "impl commit")
        f3 = "test-audit: HIGH: F3 missing edge test in src/app.spec.ts:9"
        sup._task_update(
            "T1",
            commit=head,
            resume_after=rigor.REVIEW_CASCADE_STAGE,
            failed_gates=[rigor.REVIEW_CASCADE_STAGE, rigor.SECURITY_STAGE, rigor.TEST_AUDIT_STAGE],
            stages={
                rigor.REVIEW_CASCADE_STAGE: {"status": "failed", "detail": "F1"},
                rigor.SECURITY_STAGE: {"status": "failed", "detail": "F2"},
                rigor.TEST_AUDIT_STAGE: {"status": "failed", "detail": "F3"},
            },
            open_review_findings=[*TWO_FINDINGS, f3],
        )

        def fake_agent_stage(_task, stage, _wt, _findings, **kw):
            assert stage.name == rigor.SECURITY_STAGE
            sup._task_update("T1", status="paused")
            return True, "ok", "m-sec"

        sup._agent_stage = fake_agent_stage
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/stages/security/status") == "passed"
        assert store.read("/plan/tasks/T1/open_review_findings") == [TWO_FINDINGS[0], f3]

        # Unscoped open findings also survive a standalone security pass while sibling gates stay failed.
        sup._task_update(
            "T1",
            status="ready",
            resume_after=rigor.REVIEW_CASCADE_STAGE,
            failed_gates=[rigor.TEST_AUDIT_STAGE],
            stages={
                rigor.REVIEW_CASCADE_STAGE: {"status": "passed", "detail": "ok"},
                rigor.TEST_AUDIT_STAGE: {"status": "failed", "detail": "F3"},
            },
            open_review_findings=["HIGH: unscoped open finding"],
        )
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/stages/security/status") == "passed"
        assert store.read("/plan/tasks/T1/open_review_findings") == ["HIGH: unscoped open finding"]
    finally:
        store.close()
        sup.tracking.close()


def test_taskkey_separates_open_review_findings_from_stage_errors_and_strips_whitespace(tmp_path: Path) -> None:
    """Distinct brief layouts produce distinct cache keys and stripped duplicates produce matching cache keys."""
    _origin, repo, base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/app.ts"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="key-boundary")
    try:
        impl_stage = rigor.stage("high", "implement")
        # Boundary: open=[A] + findings=[B] renders a different brief from open=[] + findings=[A, B].
        sup._task_update("T1", open_review_findings=[])
        key_plain_ab = sup._taskkey("T1", impl_stage, base, ["A", "B"])
        sup._task_update("T1", open_review_findings=["A"])
        key_open_a_err_b = sup._taskkey("T1", impl_stage, base, ["B"])
        sup._task_update("T1", open_review_findings=["A", "B"])
        key_open_ab_err_none = sup._taskkey("T1", impl_stage, base, [])
        assert key_plain_ab != key_open_a_err_b
        assert key_open_a_err_b != key_open_ab_err_none
        assert key_plain_ab != key_open_ab_err_none

        # Strip normalization: trailing whitespace in open_review_findings deduplicates matching findings like briefs.render.
        sup._task_update("T1", open_review_findings=["A"])
        key_clean = sup._taskkey("T1", impl_stage, base, ["A", "B"])
        sup._task_update("T1", open_review_findings=["A  "])
        key_trailing_ws = sup._taskkey("T1", impl_stage, base, ["A", "B"])
        assert key_trailing_ws == key_clean
        assert key_trailing_ws == key_open_a_err_b

        # Whitespace-only open_review_findings behaves like no open finding.
        sup._task_update("T1", open_review_findings=["   "])
        key_ws_only = sup._taskkey("T1", impl_stage, base, ["A", "B"])
        assert key_ws_only == key_plain_ab
    finally:
        store.close()
        sup.tracking.close()


def test_all_four_merge_clear_paths_clear_open_review_findings(tmp_path: Path) -> None:
    """Every merge completion and merged-state reconciliation path clears open_review_findings."""
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}

    def _seed_merged(sub_name: str):
        sub = tmp_path / sub_name
        sub.mkdir()
        _origin, repo, base = _make_repo_with_origin(sub, branch="develop")
        sup, store = _make_supervisor(sub, repo, [task_doc], rigor_level="high", name=sub_name)
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        (tree / "src").mkdir(parents=True, exist_ok=True)
        (tree / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
        head = wt.commit_all(tree, "impl commit")
        assert head
        return sup, store, tree, base, head

    # 1. _run_task_body reconciliation when tracking already marks the task merged.
    sup1, store1, tree1, base1, head1 = _seed_merged("reconcile-body")
    try:
        sup1.tracking.create_task(
            task_id="T1", title="T1", goal="Fix app", owns=["src/**"],
            branch="jbi/T1", worktree=tree1, base_commit=base1,
        )
        sup1.tracking.record_ci(
            "T1", pr_number=12, head_sha=head1, base_commit=base1,
            state="green", service_reply={"job": "j-1"}, green_run="run-1",
        )
        sup1.tracking.record_merge("T1", pr_number=12, head_sha=head1, squash_sha=head1, green_run="run-1")
        sup1._task_update("T1", status="ready", open_review_findings=TWO_FINDINGS)
        sup1._run_task_body("T1")
        assert store1.read("/plan/tasks/T1/status") == "merged"
        assert store1.read("/plan/tasks/T1/open_review_findings") == []
    finally:
        store1.close()
        sup1.tracking.close()

    # 2. _merge dry-run completion.
    sup2, store2, tree2, _base2, head2 = _seed_merged("merge-dry-run")
    try:
        store2.commit("config.dry", Changes().set("config", "dry_run", True), {})
        sup2._task_update("T1", status="verifying", commit=head2, open_review_findings=TWO_FINDINGS)
        assert sup2._merge("T1", "high", tree2) is True
        assert store2.read("/plan/tasks/T1/status") == "merged"
        assert store2.read("/plan/tasks/T1/dry_run") is True
        assert store2.read("/plan/tasks/T1/open_review_findings") == []
    finally:
        store2.close()
        sup2.tracking.close()

    # 3. _merged verified merge landing.
    sup3, store3, tree3, _base3, head3 = _seed_merged("merged-direct")
    try:
        sup3._task_update("T1", status="merging", open_review_findings=TWO_FINDINGS)
        sup3._merged(supervisor.MergeJob("T1", "jbi/T1", "high", tree3), head3)
        assert store3.read("/plan/tasks/T1/status") == "merged"
        assert store3.read("/plan/tasks/T1/commit") == head3
        assert store3.read("/plan/tasks/T1/open_review_findings") == []
    finally:
        store3.close()
        sup3.tracking.close()

    # 4. ci_notice reconciliation when tracking already marks the task merged.
    sup4, store4, tree4, base4, head4 = _seed_merged("ci-notice-merged")
    try:
        sup4.tracking.create_task(
            task_id="T1", title="T1", goal="Fix app", owns=["src/**"],
            branch="jbi/T1", worktree=tree4, base_commit=base4,
        )
        sup4.tracking.record_ci(
            "T1", pr_number=14, head_sha=head4, base_commit=base4,
            state="green", service_reply={"job": "j-2"}, green_run="run-2",
        )
        sup4.tracking.record_merge("T1", pr_number=14, head_sha=head4, squash_sha=head4, green_run="run-2")
        sup4._task_update("T1", status="merging", open_review_findings=TWO_FINDINGS)
        sup4.ci_notice("T1", {"merge_sha": head4})
        assert store4.read("/plan/tasks/T1/status") == "merged"
        assert store4.read("/plan/tasks/T1/open_review_findings") == []
    finally:
        store4.close()
        sup4.tracking.close()
