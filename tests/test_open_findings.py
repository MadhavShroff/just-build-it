"""Tests for persistent open review findings across stage errors, diagnosis, and retries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
import jbi
from jbi import briefs, models, rigor, supervisor, taskkey, worktrees as wt
from jbi.store import Changes
from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor

# The brief of commit fc02044 plus `briefs.NEEDS_HUMAN_RULE` (2026-12-31). Without that rule, the hashes are the old
# ones: e834478d... and c4a8146c...
FIRST_BRIEF_SHA256 = "d0424fce4f89044b99550431b3425e319c208f8470974097130fdd1d2a0f040f"
RETRY_BRIEF_SHA256 = "281a0f51c31a548efe030181ab3b3b3a2404e46aa86f8b69222c59291987bc0c"

F1_TEXT = "HIGH: F1 guard null tenantId in src/app.ts:12"
F2_TEXT = "HIGH: F2 scrub raw token from audit log in src/app.ts:44"
TWO_FINDINGS = {
    rigor.REVIEW_CASCADE_STAGE: [F1_TEXT],
    rigor.SECURITY_STAGE: [F2_TEXT],
}
TWO_FINDINGS_DIAG = [
    f"{rigor.REVIEW_CASCADE_STAGE}: {F1_TEXT}",
    f"{rigor.SECURITY_STAGE}: {F2_TEXT}",
]
ACCEPTANCE_ERROR = "exit 1\nFAIL src/app.spec.ts: expected 200, got 500"


def _make_impl_session(
    sup: supervisor.Supervisor,
    impl_briefs: list[str],
    *,
    pause_on: int | None = None,
    write_spec: bool = True,
):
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
        if write_spec:
            spec = Path(cwd) / "src" / "app.spec.ts"
            spec.write_text(f"export const specRev = {calls};\n", encoding="utf-8")
        receipt_file.write_text(f"BRIEF {task} | uncommitted | PASS\nDID: rev {calls}\n", encoding="utf-8")
        if pause_on is not None and calls == pause_on:
            sup._task_update(task, status="paused")
        return type("S", (), {"status": {"exit_code": 0, "reason": None}})()

    return fake_run_session


def test_two_open_findings_survive_stage_error_and_appear_in_next_brief(tmp_path: Path) -> None:
    """Two findings from a failed parallel review survive an acceptance error and appear in the next brief."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="open-two")
    try:
        impl_briefs: list[str] = []
        acc_outcomes = [(True, "exit 0"), (False, ACCEPTANCE_ERROR)]
        orig_agent_stage = sup._agent_stage

        def fake_agent_stage(task, stage, worktree, findings, **kw):
            if stage.role == "implement":
                return orig_agent_stage(task, stage, worktree, findings, **kw)
            if stage.name == rigor.REVIEW_CASCADE_STAGE:
                return False, F1_TEXT, "m-rev"
            if stage.name == rigor.SECURITY_STAGE:
                return False, F2_TEXT, "m-sec"
            return True, "ok", "m-ta"

        sup.run_session = _make_impl_session(sup, impl_briefs, pause_on=3)
        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = lambda _t, _w: acc_outcomes.pop(0)
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        sup._run_task_body("T1")

        assert len(impl_briefs) == 3, f"expected 3 implement briefs, got {len(impl_briefs)}"
        # Attempt 2 sees both open review findings with no duplicate Stage error section.
        assert "## Open review findings" in impl_briefs[1]
        assert "## Stage error" not in impl_briefs[1]
        assert "### review-cascade" in impl_briefs[1]
        assert "### security" in impl_briefs[1]
        assert F1_TEXT in impl_briefs[1]
        assert F2_TEXT in impl_briefs[1]
        # Attempt 3 runs after acceptance failed and still carries both open review findings plus the stage error.
        assert "## Open review findings" in impl_briefs[2]
        assert "## Stage error" in impl_briefs[2]
        assert F1_TEXT in impl_briefs[2]
        assert F2_TEXT in impl_briefs[2]
        assert "FAIL src/app.spec.ts: expected 200, got 500" in impl_briefs[2]
        assert store.read("/plan/tasks/T1/open_review_findings") == TWO_FINDINGS
    finally:
        store.close()
        sup.tracking.close()


def test_closed_finding_leaves_list_and_passing_review_clears_all(tmp_path: Path) -> None:
    """A finding closed by a later review leaves open_review_findings, and a passing review clears all gates."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="close-one")
    try:
        impl_briefs: list[str] = []
        diag_briefs: list[str] = []
        acc_outcomes = [(True, "exit 0"), (True, "exit 0"), (False, ACCEPTANCE_ERROR), (True, "exit 0")]
        round_num = 0
        impl_session = _make_impl_session(sup, impl_briefs)
        orig_agent_stage = sup._agent_stage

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

        def fake_agent_stage(task, stage, worktree, findings, **kw):
            nonlocal round_num
            if stage.role == "implement" or stage == rigor.DIAGNOSIS:
                return orig_agent_stage(task, stage, worktree, findings, **kw)
            if stage.name == rigor.REVIEW_CASCADE_STAGE:
                round_num += 1
                if round_num == 1:
                    return False, F1_TEXT, "m-rev"
                if round_num == 3:
                    sup._task_update("T1", status="paused")
                return True, "ok", "m-rev"
            if stage.name == rigor.SECURITY_STAGE:
                if round_num in (1, 2):
                    return False, F2_TEXT, "m-sec"
                return True, "ok", "m-sec"
            return True, "ok", "m-ta"

        sup.run_session = fake_run_session
        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = lambda _t, _w: acc_outcomes.pop(0)
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        # Attempts 1-3 end by queueing diagnosis after 3 stalls; run diagnosis, then attempt 4.
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/open_review_findings") == {rigor.SECURITY_STAGE: [F2_TEXT]}
        assert (store.read("/plan/tasks/T1/diagnosis") or {}).get("due") is True
        sup._run_task_body("T1")   # runs diagnosis and retries the task
        sup._run_task_body("T1")   # runs attempt 4, passes acceptance and review-cascade

        assert len(impl_briefs) == 4, f"expected 4 implement briefs, got {len(impl_briefs)}"
        assert len(diag_briefs) == 1, f"expected 1 diagnosis brief, got {len(diag_briefs)}"
        # Attempt 3 runs after round 2 closed F1: only F2 stays.
        assert F1_TEXT not in impl_briefs[2]
        assert F2_TEXT in impl_briefs[2]
        # Diagnosis after attempt 3's acceptance error names F2 and does not revive F1.
        assert F1_TEXT not in diag_briefs[0]
        assert TWO_FINDINGS_DIAG[1] in diag_briefs[0]
        # Attempt 4 runs after acceptance error and diagnosis: F1 stays absent, F2 and stage error both appear.
        assert "## Open review findings" in impl_briefs[3]
        assert "## Stage error" in impl_briefs[3]
        assert F1_TEXT not in impl_briefs[3]
        assert F2_TEXT in impl_briefs[3]
        assert "FAIL src/app.spec.ts: expected 200, got 500" in impl_briefs[3]
        assert "Diagnosis GUIDANCE: fix acceptance and F2" in impl_briefs[3]
        # Round 3 passed: open_review_findings is now empty.
        assert store.read("/plan/tasks/T1/open_review_findings") == {}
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
    assert supervisor._is_review_findings_verdict(review_stage, [F1_TEXT])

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

        sup.run_session = _make_impl_session(sup, impl_briefs, pause_on=2, write_spec=False)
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
        assert F1_TEXT in impl_briefs[1]
        assert F2_TEXT in impl_briefs[1]
        assert "FAIL e2e/login.spec.ts: 500 error" in impl_briefs[1]

        # Real host mechanical check failure (source changed with no test file) through real _parallel_gate_fanout.
        sup._ci_refused_head = mock.Mock(return_value=None)
        sup.run_session = _make_impl_session(sup, impl_briefs, pause_on=1, write_spec=False)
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
        for item in TWO_FINDINGS_DIAG:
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
        assert F1_TEXT in next_brief
        assert F2_TEXT in next_brief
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
        open_review_findings={rigor.REVIEW_CASCADE_STAGE: review_items},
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
        open_review_findings={rigor.REVIEW_CASCADE_STAGE: review_items},
    )
    assert "## Open review findings" in both_long
    assert "## Stage error" in both_long
    assert "more review-cascade finding lines left out" in both_long
    assert "more stage error lines left out" in both_long


def test_task_with_no_open_finding_gets_unchanged_brief_and_cache_key(tmp_path: Path) -> None:
    """A task with no open finding keeps the exact pinned brief and commit fc02044's cache key, and changes once findings open."""
    task = {"id": "T1", "title": "T1", "goal": "Fix app", "owns": ["src/app.ts"], "acceptance": "true"}
    receipt = Path("/fixed/r.txt")
    plain_first = briefs.render(task=task, role="implement", stage="implement", attempt=0, receipt=receipt)
    empty_first = briefs.render(
        task=task, role="implement", stage="implement", attempt=0, receipt=receipt, open_review_findings={}
    )
    assert hashlib.sha256(plain_first.encode("utf-8")).hexdigest() == FIRST_BRIEF_SHA256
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
        findings=err, open_review_findings={},
    )
    assert hashlib.sha256(plain_retry.encode("utf-8")).hexdigest() == RETRY_BRIEF_SHA256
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
        sup._task_update("T1", open_review_findings={})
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
    host_prose = "HIGH: bind loopback instead of 0.0.0.0 (host) in src/app.ts:12"
    assert supervisor._is_review_findings_verdict(review_stage, [host_prose], model="m")

    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="medium", name="non-verdict")
    try:
        impl_briefs: list[str] = []
        agent_outcomes: list[object] = [
            (False, F1_TEXT, "m"),
            (False, "ERROR: max_turns 80 reached (exit 1)", "m"),
            (False, "unproductive read-only spin: 10 reads without edits", "m"),
            RuntimeError("gate thread crashed"),
            (False, host_prose, "m"),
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

        for idx, expected_line in enumerate((
            F1_TEXT,
            F1_TEXT,
            F1_TEXT,
            F1_TEXT,
            host_prose,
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
            assert store.read("/plan/tasks/T1/open_review_findings") == {rigor.REVIEW_CASCADE_STAGE: [expected_line]}
            assert expected_line in impl_briefs[-1]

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
        assert store.read("/plan/tasks/T1/open_review_findings") == {rigor.REVIEW_CASCADE_STAGE: [host_prose]}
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
        f1 = F1_TEXT
        f1_new = "HIGH: F1b guard empty tenantId in src/app.ts:15"
        f2 = f"{F2_TEXT}\nsee src/audit.ts:9"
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
        assert store.read("/plan/tasks/T1/open_review_findings") == {
            rigor.REVIEW_CASCADE_STAGE: [f1],
            rigor.SECURITY_STAGE: [F2_TEXT, "see src/audit.ts:9"],
        }

        # Round 2: review-cascade updates F1->F1b while security times out -> F1b updates, F2 stays, timeout is dropped.
        round_num = 2
        sup.run_session = make_round_session(pause_on=1)
        sup._task_update("T1", status="ready", attempts=0, attempt_history=[], stage_stall_count=0)
        sup._run_task_body("T1")
        open_after_r2 = store.read("/plan/tasks/T1/open_review_findings")
        assert open_after_r2 == {
            rigor.REVIEW_CASCADE_STAGE: [f1_new],
            rigor.SECURITY_STAGE: [F2_TEXT, "see src/audit.ts:9"],
        }
        assert not any("no valid receipt" in ln or "timeout" in ln for v in open_after_r2.values() for ln in v)
        assert f1_new in impl_briefs[-1]
        assert F2_TEXT in impl_briefs[-1]

        # Round 3: review-cascade passes (closing F1), security raises in its gate thread, test-audit reports F3.
        round_num = 3
        sup.run_session = make_round_session(pause_on=1)
        sup._task_update("T1", status="ready", attempts=0, attempt_history=[], stage_stall_count=0)
        sup._run_task_body("T1")
        open_after_r3 = store.read("/plan/tasks/T1/open_review_findings")
        assert open_after_r3 == {
            rigor.SECURITY_STAGE: [F2_TEXT, "see src/audit.ts:9"],
            rigor.TEST_AUDIT_STAGE: [f3],
        }
        assert not any("RuntimeError" in ln or "crashed" in ln for v in open_after_r3.values() for ln in v)
        assert "HIGH: F1" not in impl_briefs[-1]
        assert F2_TEXT in impl_briefs[-1]
        assert f3 in impl_briefs[-1]
    finally:
        store.close()
        sup.tracking.close()


def test_diagnosis_findings_strips_blank_lines_so_open_findings_stay_in_brief(tmp_path: Path) -> None:
    """Blank lines in stop findings never push open review findings past briefs.render's 100-item cap."""
    # Exact Finding 3 scenario: 1 blank line + 98 CI lines + F1 at index 99 (len(flat_findings) == 99).
    f1_diag = TWO_FINDINGS_DIAG[0]
    findings_exact = ["", *(f"CI failure line {i}" for i in range(98)), f1_diag]
    # Also verify the >99 branch when blank lines precede F1 and more CI lines follow.
    findings_over = ["", "   ", f1_diag, *(f"CI failure line {i}" for i in range(105))]
    # Without open findings, raw findings pass through unchanged.
    assert supervisor._diagnosis_findings(findings_exact, {}) is findings_exact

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
                open_review_findings={rigor.REVIEW_CASCADE_STAGE: [F1_TEXT]},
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
            assert f1_diag in diag_brief, f"open finding dropped from diagnosis brief: {len(seen[0])} items"
    finally:
        store.close()
        sup.tracking.close()


def test_dispatch_cap_updates_open_review_findings_before_diagnosis(tmp_path: Path) -> None:
    """When total_dispatches exceeds MAX_TOTAL_DISPATCHES on a failed review, open_review_findings updates before diagnosis."""
    f1_raw = "HIGH: F1 stale finding from round 1"
    f2_raw = "HIGH: F2 latest finding from round 2"

    for rigor_level, gate_name in (
        ("high", rigor.REVIEW_CASCADE_STAGE),
        ("fast", "review-1"),
    ):
        prior_open = {gate_name: [f1_raw]}
        expected_open = {gate_name: [f2_raw]}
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
            assert f2_raw in diag_briefs[0]
            assert f1_raw not in diag_briefs[0]
            assert len(impl_briefs) >= 2
            assert f2_raw in impl_briefs[-1]
            assert f1_raw not in impl_briefs[-1]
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
        assert store.read("/plan/tasks/T1/open_review_findings") == {}
    finally:
        store.close()
        sup.tracking.close()


def test_standalone_resumed_security_pass_keeps_sibling_gate_findings(tmp_path: Path) -> None:
    """A standalone pass on resumed `security` removes only security findings while sibling gates stay intact."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="resumed-sec")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        (tree / "src").mkdir(parents=True, exist_ok=True)
        (tree / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
        (tree / "src" / "app.spec.ts").write_text("export const s = 1;\n", encoding="utf-8")
        head = wt.commit_all(tree, "impl commit")
        f3 = "HIGH: F3 missing edge test in src/app.spec.ts:9"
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
            open_review_findings={**TWO_FINDINGS, rigor.TEST_AUDIT_STAGE: [f3]},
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
        assert store.read("/plan/tasks/T1/open_review_findings") == {
            rigor.REVIEW_CASCADE_STAGE: [F1_TEXT],
            rigor.TEST_AUDIT_STAGE: [f3],
        }

        # Standalone security failure updates only security and leaves sibling gates untouched.
        f2_new = "HIGH: F2b missing CSRF header"
        sup._agent_stage = lambda _t, _s, _w, _f, **kw: (
            sup._task_update("T1", status="paused") or (False, f2_new, "m-sec")
        )
        sup._task_update("T1", status="ready", resume_after=rigor.REVIEW_CASCADE_STAGE)
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/stages/security/status") == "failed"
        assert store.read("/plan/tasks/T1/open_review_findings") == {
            rigor.REVIEW_CASCADE_STAGE: [F1_TEXT],
            rigor.SECURITY_STAGE: [f2_new],
            rigor.TEST_AUDIT_STAGE: [f3],
        }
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
        # Boundary: open={review-cascade:[A]} + findings=[B] renders differently from open={} + findings=[A, B].
        sup._task_update("T1", open_review_findings={})
        key_plain_ab = sup._taskkey("T1", impl_stage, base, ["A", "B"])
        sup._task_update("T1", open_review_findings={rigor.REVIEW_CASCADE_STAGE: ["A"]})
        key_open_a_err_b = sup._taskkey("T1", impl_stage, base, ["B"])
        sup._task_update("T1", open_review_findings={rigor.SECURITY_STAGE: ["A"]})
        key_sec_a_err_b = sup._taskkey("T1", impl_stage, base, ["B"])
        sup._task_update("T1", open_review_findings={rigor.REVIEW_CASCADE_STAGE: ["A", "B"]})
        key_open_ab_err_none = sup._taskkey("T1", impl_stage, base, [])
        assert key_plain_ab != key_open_a_err_b
        assert key_open_a_err_b != key_sec_a_err_b
        assert key_open_a_err_b != key_open_ab_err_none
        assert key_plain_ab != key_open_ab_err_none

        # Strip normalization and gate-prefix matching match briefs.render.
        sup._task_update("T1", open_review_findings={rigor.REVIEW_CASCADE_STAGE: ["A"]})
        key_clean = sup._taskkey("T1", impl_stage, base, ["review-cascade: A", "B"])
        sup._task_update("T1", open_review_findings={rigor.REVIEW_CASCADE_STAGE: ["A  "]})
        key_trailing_ws = sup._taskkey("T1", impl_stage, base, ["A", "B"])
        assert key_trailing_ws == key_clean
        assert key_trailing_ws == key_open_a_err_b

        # Gate insertion order does not change cache key.
        sup._task_update("T1", open_review_findings={rigor.SECURITY_STAGE: ["B"], rigor.REVIEW_CASCADE_STAGE: ["A"]})
        key_order_1 = sup._taskkey("T1", impl_stage, base, [])
        sup._task_update("T1", open_review_findings={rigor.REVIEW_CASCADE_STAGE: ["A"], rigor.SECURITY_STAGE: ["B"]})
        key_order_2 = sup._taskkey("T1", impl_stage, base, [])
        assert key_order_1 == key_order_2

        # Whitespace-only open_review_findings behaves like no open finding.
        sup._task_update("T1", open_review_findings={rigor.REVIEW_CASCADE_STAGE: ["   "]})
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
        assert store1.read("/plan/tasks/T1/open_review_findings") == {}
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
        assert store2.read("/plan/tasks/T1/open_review_findings") == {}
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
        assert store3.read("/plan/tasks/T1/open_review_findings") == {}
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
        assert store4.read("/plan/tasks/T1/open_review_findings") == {}
    finally:
        store4.close()
        sup4.tracking.close()


def test_standalone_methodology_audit_pass_keeps_sibling_open_findings(tmp_path: Path) -> None:
    """Finding 1: host standalone methodology-audit pass on a standard high task keeps sibling open findings."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="standalone-meth")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        (tree / "src").mkdir(parents=True, exist_ok=True)
        (tree / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
        (tree / "src" / "app.spec.ts").write_text("export const s = 1;\n", encoding="utf-8")
        head = wt.commit_all(tree, "impl commit")
        # Standard non-tier-2 high task resumes at test-audit -> next stage is standalone host methodology-audit.
        # Even when review-cascade has a stale prior-commit "passed" entry in stages, its open finding stays.
        sup._task_update(
            "T1",
            commit=head,
            resume_after=rigor.TEST_AUDIT_STAGE,
            failed_gates=[rigor.REVIEW_CASCADE_STAGE],
            stages={
                rigor.REVIEW_CASCADE_STAGE: {"status": "passed", "detail": "prior commit"},
                rigor.METHODOLOGY_AUDIT_STAGE: {"status": "failed", "detail": "old meth"},
            },
            open_review_findings={
                rigor.REVIEW_CASCADE_STAGE: [F1_TEXT],
                rigor.METHODOLOGY_AUDIT_STAGE: ["HIGH: old methodology issue"],
            },
        )
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        orig_commit = store.commit

        def pause_after_methodology(kind, changes, meta=None):
            res = orig_commit(kind, changes, meta)
            if kind == "task.stage" and (store.read("/plan/tasks/T1/stages/methodology-audit") or {}).get("status") == "passed":
                sup._task_update("T1", status="paused")
            return res

        store.commit = pause_after_methodology
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/stages/methodology-audit/status") == "passed"
        assert store.read("/plan/tasks/T1/open_review_findings") == {
            rigor.REVIEW_CASCADE_STAGE: [F1_TEXT],
        }
    finally:
        store.close()
        sup.tracking.close()


def test_over_100_lines_mixed_outage_keeps_outaged_gate_and_renders_per_gate_budgets(tmp_path: Path) -> None:
    """Finding 3 + Point 4: >100 combined lines never drop an outaged gate, and briefs render fixed order + per-gate budgets."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="over-100")
    try:
        sec_lines = [f"HIGH: SEC-{i} token leak at src/sec.ts:{i + 1}" for i in range(60)]
        rev_lines = [f"HIGH: REV-{i} null guard at src/app.ts:{i + 1}" for i in range(60)]
        impl_briefs: list[str] = []
        round_num = 0
        orig_agent_stage = sup._agent_stage

        def fake_agent_stage(task, stage, worktree, findings, **kw):
            if stage.role == "implement":
                return orig_agent_stage(task, stage, worktree, findings, **kw)
            if round_num == 1:
                if stage.name == rigor.SECURITY_STAGE:
                    return False, "\n".join(sec_lines), "m-sec"
                return True, "ok", "m-other"
            if round_num == 2:
                if stage.name == rigor.REVIEW_CASCADE_STAGE:
                    return False, "\n".join(rev_lines), "m-rev"
                if stage.name == rigor.SECURITY_STAGE:
                    return False, "no valid receipt (exit 1, timeout)", "m-sec"
                return True, "ok", "m-other"
            return True, "ok", "m"

        rev = 0

        def make_session(pause_on: int):
            calls = 0

            def fake_run_session(task, role, cmd, cwd, provider, model, attempt, **kw):
                nonlocal calls, rev
                calls += 1
                rev += 1
                impl_briefs.append(briefs.brief_path(sup.run_dir, task, role, attempt).read_text(encoding="utf-8"))
                (Path(cwd) / "src").mkdir(parents=True, exist_ok=True)
                (Path(cwd) / "src" / "app.ts").write_text(f"export const rev = {rev};\n", encoding="utf-8")
                (Path(cwd) / "src" / "app.spec.ts").write_text(f"export const specRev = {rev};\n", encoding="utf-8")
                briefs.receipt_path(sup.run_dir, task, role, attempt).write_text(
                    f"BRIEF {task} | uncommitted | PASS\nDID: rev {rev}\n", encoding="utf-8"
                )
                if calls == pause_on:
                    sup._task_update(task, status="paused")
                return type("S", (), {"status": {"exit_code": 0, "reason": None}})()

            return fake_run_session

        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = mock.Mock(return_value=(True, "exit 0"))
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        round_num = 1
        sup.run_session = make_session(pause_on=2)
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/open_review_findings") == {rigor.SECURITY_STAGE: sec_lines}

        round_num = 2
        sup.run_session = make_session(pause_on=1)
        sup._task_update("T1", status="ready", attempts=0, attempt_history=[], stage_stall_count=0)
        sup._run_task_body("T1")
        stored = store.read("/plan/tasks/T1/open_review_findings")
        assert stored == {
            rigor.REVIEW_CASCADE_STAGE: rev_lines,
            rigor.SECURITY_STAGE: sec_lines,
        }
        assert len(stored[rigor.REVIEW_CASCADE_STAGE]) == 60
        assert len(stored[rigor.SECURITY_STAGE]) == 60
        assert "### review-cascade" in impl_briefs[-1]
        assert "### security" in impl_briefs[-1]
        assert impl_briefs[-1].index("### review-cascade") < impl_briefs[-1].index("### security")
        assert "HIGH: REV-59" in impl_briefs[-1]
        assert "HIGH: SEC-59" in impl_briefs[-1]

        # Fixed gate order and per-gate line budgets when one gate has 160 lines and siblings are short.
        noisy = [f"HIGH: noisy-{i}" for i in range(160)]
        short_sec = [f"HIGH: sec-only-{i}" for i in range(4)]
        short_ta = [f"HIGH: ta-only-{i}" for i in range(3)]
        short_meth = ["HIGH: meth-only-0"]
        rendered = briefs.render(
            task=task_doc,
            role="implement",
            stage="implement",
            attempt=2,
            receipt=tmp_path / "budget-receipt.txt",
            open_review_findings={
                rigor.METHODOLOGY_AUDIT_STAGE: short_meth,
                rigor.TEST_AUDIT_STAGE: short_ta,
                rigor.SECURITY_STAGE: short_sec,
                rigor.REVIEW_CASCADE_STAGE: noisy,
            },
        )
        pos_rev = rendered.index("### review-cascade")
        pos_sec = rendered.index("### security")
        pos_ta = rendered.index("### test-audit")
        pos_meth = rendered.index("### methodology-audit")
        assert pos_rev < pos_sec < pos_ta < pos_meth
        for line in (*short_sec, *short_ta, *short_meth):
            assert line in rendered
        assert "more review-cascade finding lines left out" in rendered
        assert "more security finding lines left out" not in rendered
    finally:
        store.close()
        sup.tracking.close()


def test_apply_gate_outcomes_mapping_and_unrun_gate_preservation(tmp_path: Path) -> None:
    """Finding 5 + Points 1-2: per-gate outcome mapping prevents duplicate overwrites and keeps unrun gates."""
    prior = {
        rigor.REVIEW_CASCADE_STAGE: [F1_TEXT],
        rigor.SECURITY_STAGE: [F2_TEXT],
    }
    updated = supervisor._apply_gate_outcomes(prior, {rigor.REVIEW_CASCADE_STAGE: ("passed", "ok")})
    assert updated == {rigor.SECURITY_STAGE: [F2_TEXT]}
    kept = supervisor._apply_gate_outcomes(prior, {rigor.SECURITY_STAGE: ("non_verdict", "timeout")})
    assert kept == prior
    try:
        supervisor._apply_gate_outcomes(prior, {rigor.SECURITY_STAGE: ("unknown", "x")})
        raise AssertionError("expected ValueError for unknown status")
    except ValueError:
        pass

    # Real _parallel_gate_fanout on medium rigor runs only review-cascade and keeps an unrun sibling gate.
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="medium", name="unrun-gate")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        (tree / "src").mkdir(parents=True, exist_ok=True)
        (tree / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
        head = wt.commit_all(tree, "impl")
        sup._task_update("T1", commit=head, open_review_findings=prior)
        sup._agent_stage = mock.Mock(return_value=(True, "ok", "m-rev"))
        ok, _detail, _model = sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "medium", tree, [])
        assert ok is True
        assert store.read("/plan/tasks/T1/open_review_findings") == {rigor.SECURITY_STAGE: [F2_TEXT]}
    finally:
        store.close()
        sup.tracking.close()


def test_task_with_no_open_finding_emits_no_extra_merge_or_stage_writes(tmp_path: Path) -> None:
    """Point 5: tasks without open findings emit zero open_review_findings ops on merge and pass stages."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="no-extra-ops")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        (tree / "src").mkdir(parents=True, exist_ok=True)
        (tree / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
        (tree / "src" / "app.spec.ts").write_text("export const s = 1;\n", encoding="utf-8")
        head = wt.commit_all(tree, "impl")
        sup._task_update("T1", commit=head)
        sup._agent_stage = mock.Mock(return_value=(True, "ok", "m-gate"))

        seen_open_ops: list[dict] = []
        orig_commit = store.commit

        def spy_commit(kind, changes, meta=None):
            ops = changes.ops if isinstance(changes, Changes) else list(changes)
            for op in ops:
                if "open_review_findings" in str(op.get("path") or ""):
                    seen_open_ops.append(op)
            return orig_commit(kind, changes, meta)

        store.commit = spy_commit
        ok, _d, _m = sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "high", tree, [])
        assert ok is True
        sup._merged(supervisor.MergeJob("T1", "jbi/T1", "high", tree), head)
        assert seen_open_ops == [], f"unexpected open_review_findings writes on task with no open finding: {seen_open_ops}"

        seen_brief_kwargs: list[dict] = []
        orig_write = briefs.write

        def spy_write(*args, **kwargs):
            seen_brief_kwargs.append(dict(kwargs))
            return orig_write(*args, **kwargs)

        def fake_session(task, role, cmd, cwd, provider, model, attempt, **kw):
            briefs.receipt_path(sup.run_dir, task, role, attempt).write_text(
                f"BRIEF {task} | uncommitted | PASS\n", encoding="utf-8"
            )
            return type("S", (), {"status": {"exit_code": 0, "reason": None}})()

        assert sup._acquire_task_lease_or_wait("T1", tree) is True
        sup.run_session = fake_session
        with mock.patch.object(briefs, "write", side_effect=spy_write):
            sup._agent_stage_with_choice(
                store.read("/plan/tasks/T1"),
                rigor.stage("high", "implement"),
                tree,
                [],
                state=store.snapshot()[1],
                choice=models.Choice("simulator", "sim-s", "S"),
            )
        assert seen_brief_kwargs and "open_review_findings" not in seen_brief_kwargs[0]
    finally:
        store.close()
        sup.tracking.close()


def test_stale_gate_results_do_not_leak_after_pause_or_commit_failure(tmp_path: Path) -> None:
    """Finding 2: pause returns and failed commits leave no stale _last_gate_results for the next round."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="stale-gate-res")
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
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        # Round 1: review-cascade passes while security is interrupted by pause.
        def fake_paused_gates(_task, stage, _wt, _findings, **kw):
            if stage.name == rigor.SECURITY_STAGE:
                sup._paused_interrupting.add("T1")
                return False, "paused by operator", "m-sec"
            return True, "ok", "m-other"

        sup._agent_stage = fake_paused_gates
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/open_review_findings") == TWO_FINDINGS
        assert "T1" not in sup._last_gate_results

        # Round 2: unpause and hit _ci_refused_head (model=None). No stale gate_results leak into metrics or findings.
        sup._paused_interrupting.discard("T1")
        recorded_gate_res: list[object] = []
        orig_record_stage = sup.metrics.record_stage

        def spy_record_stage(*args, **kwargs):
            if len(args) >= 2 and args[1] == rigor.REVIEW_CASCADE_STAGE:
                recorded_gate_res.append(kwargs.get("gate_results"))
            return orig_record_stage(*args, **kwargs)

        sup.metrics.record_stage = spy_record_stage
        sup._ci_refused_head = mock.Mock(return_value="verdict RED (job 9, PR #12)\nFAIL e2e/login.spec.ts: 500")
        sup.run_session = _make_impl_session(sup, [], pause_on=1)
        sup._task_update("T1", status="ready", resume_after="acceptance")
        sup._run_task_body("T1")
        assert store.read("/plan/tasks/T1/open_review_findings") == TWO_FINDINGS
        assert recorded_gate_res == [None], f"stale gate_results leaked into CI refusal round: {recorded_gate_res}"
        assert "T1" not in sup._last_gate_results

        # Commit failure inside _parallel_gate_fanout also leaves no stale _last_gate_results.
        sup._ci_refused_head = mock.Mock(return_value=None)
        sup._agent_stage = mock.Mock(return_value=(True, "ok", "m-gate"))
        orig_commit = store.commit

        def fail_stage_commit(kind, changes, meta=None):
            if kind == "task.stage":
                raise RuntimeError("simulated store commit failure")
            return orig_commit(kind, changes, meta)

        store.commit = fail_stage_commit
        try:
            sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "high", tree, [])
            raise AssertionError("expected RuntimeError from store.commit")
        except RuntimeError:
            pass
        finally:
            store.commit = orig_commit
        assert "T1" not in sup._last_gate_results
        assert store.read("/plan/tasks/T1/open_review_findings") == TWO_FINDINGS
    finally:
        store.close()
        sup.tracking.close()


def test_folded_methodology_clears_prior_tier2_finding_when_review_completes_and_keeps_on_outage(tmp_path: Path) -> None:
    """Finding 4: when tier-2 edits revert and methodology-audit folds into review-cascade, a completed review clears it and an outage keeps it."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    tier2_cfg = repo / "scripts" / "lib" / "ci-tier2-paths"
    tier2_cfg.parent.mkdir(parents=True, exist_ok=True)
    tier2_cfg.write_text("tier2/\n", encoding="utf-8")
    cfg_sha = wt.commit_all(repo, "configure tier-2 path prefix")
    assert cfg_sha
    wt.git(repo, "update-ref", "refs/remotes/origin/develop", cfg_sha)

    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["**/*.ts"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="folded-meth")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        (tree / "src").mkdir(parents=True, exist_ok=True)
        (tree / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
        (tree / "src" / "app.spec.ts").write_text("export const s = 1;\n", encoding="utf-8")
        (tree / "tier2").mkdir(parents=True, exist_ok=True)
        (tree / "tier2" / "policy.ts").write_text("export const p = 1;\n", encoding="utf-8")
        head1 = wt.commit_all(tree, "round 1 touches tier2")
        sup._task_update("T1", commit=head1)

        meth_finding = "HIGH: remove tier-2 edit in tier2/policy.ts"
        f1b = "HIGH: F1b guard empty input in src/app.ts:12"
        round_num = 1

        def fake_agent_stage(_task, stage, _wt, _findings, **kw):
            if round_num == 1:
                if stage.name == rigor.METHODOLOGY_AUDIT_STAGE:
                    return False, meth_finding, "m-meth"
                return True, "ok", "m-other"
            if round_num == 2:
                if stage.name == rigor.REVIEW_CASCADE_STAGE:
                    return False, "no valid receipt (exit 1, timeout)", "m-rev"
                if stage.name == rigor.SECURITY_STAGE:
                    return False, F2_TEXT, "m-sec"
                return True, "ok", "m-other"
            if round_num == 3:
                if stage.name == rigor.REVIEW_CASCADE_STAGE:
                    return False, f1b, "m-rev"
                return True, "ok", "m-other"
            return True, "ok", "m"

        sup._agent_stage = fake_agent_stage

        # Round 1: branch diff touches tier2/ -> methodology-audit runs separately and fails.
        ok1, _d1, _m1 = sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "high", tree, [])
        assert ok1 is False
        assert store.read("/plan/tasks/T1/open_review_findings") == {
            rigor.METHODOLOGY_AUDIT_STAGE: [meth_finding],
        }

        # Revert tier2/ edit -> real _task_touches_tier2 becomes False and methodology-audit folds into review-cascade.
        (tree / "tier2" / "policy.ts").unlink()
        (tree / "src" / "app.ts").write_text("export const v = 2;\n", encoding="utf-8")
        head2 = wt.commit_all(tree, "round 2 reverts tier2")
        sup._task_update("T1", commit=head2)

        # Round 2: review-cascade times out -> folded methodology check did not finish, so methodology-audit stays open.
        round_num = 2
        ok2, _d2, _m2 = sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "high", tree, [])
        assert ok2 is False
        assert store.read("/plan/tasks/T1/open_review_findings") == {
            rigor.SECURITY_STAGE: [F2_TEXT],
            rigor.METHODOLOGY_AUDIT_STAGE: [meth_finding],
        }

        # Round 3: review-cascade completes with verdict F1b while security passes -> folded methodology-audit clears.
        (tree / "src" / "app.ts").write_text("export const v = 3;\n", encoding="utf-8")
        head3 = wt.commit_all(tree, "round 3 fixes security")
        sup._task_update("T1", commit=head3)
        round_num = 3
        ok3, _d3, _m3 = sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "high", tree, [])
        assert ok3 is False
        assert store.read("/plan/tasks/T1/open_review_findings") == {
            rigor.REVIEW_CASCADE_STAGE: [f1b],
        }
    finally:
        store.close()
        sup.tracking.close()


def test_diagnosis_findings_keeps_duplicate_detail_lines_and_per_gate_budgets(tmp_path: Path) -> None:
    """Finding 6: _diagnosis_findings keeps repeated detail lines across gates and stage errors and budgets per gate."""
    shared_detail = "missing null check"
    open_shared = {
        rigor.SECURITY_STAGE: ["HIGH: src/audit.ts:44", shared_detail],
        rigor.REVIEW_CASCADE_STAGE: ["HIGH: src/auth.ts:12", shared_detail],
    }
    stage_err = [shared_detail, "exit 1"]
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="diag-dup-detail")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        sup._run_registry_tests = mock.Mock(return_value=(True, []))

        seen: list[list[str]] = []
        sup._task_update(
            "T1",
            findings=stage_err,
            open_review_findings=open_shared,
            diagnosis={"due": True, "count": 0, "reason": "8 failed attempts"},
        )
        sup._agent_stage = lambda doc, stage, worktree, f, **kw: (
            seen.append(list(f)) or (True, "ACTION: fix\nGUIDANCE: fix both null checks", "m")
        )
        sup._diagnose("T1", {**store.read("/plan/tasks/T1"), "id": "T1"}, tree)

        assert seen and len(seen[0]) <= 100
        open_idx = seen[0].index("Open review findings:")
        open_tail = seen[0][open_idx + 1:]
        assert open_tail == [
            "review-cascade: HIGH: src/auth.ts:12",
            shared_detail,
            "security: HIGH: src/audit.ts:44",
            shared_detail,
        ]
        diag_brief = briefs.render(
            task=store.read("/plan/tasks/T1"),
            role="review",
            stage="diagnosis",
            attempt=3,
            receipt=tmp_path / "diag-dup-receipt.txt",
            findings=seen[0],
        )
        assert diag_brief.count(f"- {shared_detail}") == 3

        # Per-gate budget: a 50-line gate cannot push a 2-line sibling gate out of diagnosis.
        seen_budget: list[list[str]] = []
        sup._task_update(
            "T1",
            findings=[f"CI line {i}" for i in range(80)],
            open_review_findings={
                rigor.REVIEW_CASCADE_STAGE: [f"HIGH: rev-{i}" for i in range(50)],
                rigor.SECURITY_STAGE: ["HIGH: sec-0", "detail sec-0"],
            },
            diagnosis={"due": True, "count": 0, "reason": "8 failed attempts"},
        )
        sup._agent_stage = lambda doc, stage, worktree, f, **kw: (
            seen_budget.append(list(f)) or (True, "ACTION: fix\nGUIDANCE: fix both gates", "m")
        )
        sup._diagnose("T1", {**store.read("/plan/tasks/T1"), "id": "T1"}, tree)
        assert seen_budget and len(seen_budget[0]) <= 100
        assert "security: HIGH: sec-0" in seen_budget[0]
        assert "detail sec-0" in seen_budget[0]
        assert any("more finding lines left out" in ln for ln in seen_budget[0])
    finally:
        store.close()
        sup.tracking.close()


def test_gate_verdict_lines_keeps_cap_with_truncation_notice_and_no_stage_error_spill(tmp_path: Path) -> None:
    """Finding 1: plain >100-line gate verdicts keep 99 lines plus an explicit omitted-count notice instead of dropping to 30 lines."""
    exact_100 = [f"HIGH: EXACT-{i:03d}" for i in range(100)]
    assert supervisor._gate_verdict_lines("\n".join(exact_100)) == exact_100
    over_101 = [f"HIGH: OVER-{i:03d}" for i in range(101)]
    capped_101 = supervisor._gate_verdict_lines("\n".join(over_101))
    assert len(capped_101) == 100
    assert "... (2 more verdict lines left out)" in capped_101

    rev_lines = [f"HIGH: REV-{i:03d}" for i in range(120)]
    sec_lines = [f"HIGH: SEC-{i}" for i in range(5)]
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="verdict-cap")
    try:
        impl_briefs: list[str] = []
        orig_agent_stage = sup._agent_stage

        def fake_agent_stage(task, stage, worktree, findings, **kw):
            if stage.role == "implement":
                return orig_agent_stage(task, stage, worktree, findings, **kw)
            if stage.name == rigor.REVIEW_CASCADE_STAGE:
                return False, "\n".join(rev_lines), "m-rev"
            if stage.name == rigor.SECURITY_STAGE:
                return False, "\n".join(sec_lines), "m-sec"
            return True, "ok", "m-ta"

        sup.run_session = _make_impl_session(sup, impl_briefs, pause_on=2)
        sup._agent_stage = fake_agent_stage
        sup._run_acceptance_command = mock.Mock(return_value=(True, "exit 0"))
        sup._run_registry_tests = mock.Mock(return_value=(True, []))
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        sup._run_task_body("T1")

        stored = store.read("/plan/tasks/T1/open_review_findings")
        assert len(stored[rigor.REVIEW_CASCADE_STAGE]) == 100
        assert "HIGH: REV-000" in stored[rigor.REVIEW_CASCADE_STAGE]
        assert "HIGH: REV-083" in stored[rigor.REVIEW_CASCADE_STAGE]
        assert "... (21 more verdict lines left out)" in stored[rigor.REVIEW_CASCADE_STAGE]
        assert "HIGH: REV-105" in stored[rigor.REVIEW_CASCADE_STAGE]
        assert "HIGH: REV-119" in stored[rigor.REVIEW_CASCADE_STAGE]
        assert stored[rigor.SECURITY_STAGE] == sec_lines

        assert len(impl_briefs) == 2
        assert "## Open review findings" in impl_briefs[1]
        assert "## Stage error" not in impl_briefs[1]
        assert "HIGH: REV-083" in impl_briefs[1]
        assert "... (21 more verdict lines left out)" in impl_briefs[1]
        assert "HIGH: REV-119" in impl_briefs[1]
        for line in sec_lines:
            assert line in impl_briefs[1]
    finally:
        store.close()
        sup.tracking.close()


def test_pause_after_gate_join_never_commits_split_open_findings(tmp_path: Path) -> None:
    """Finding 2: pausing after gate threads join never commits passing gates beside stale open_review_findings."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {"id": "T1", "title": "T1", "goal": "Fix app", "deps": [], "owns": ["src/**"], "acceptance": "true"}
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="pause-split")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        (tree / "src").mkdir(parents=True, exist_ok=True)
        (tree / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
        (tree / "src" / "app.spec.ts").write_text("export const s = 1;\n", encoding="utf-8")
        head1 = wt.commit_all(tree, "round 1")
        (tree / "src" / "app.ts").write_text("export const v = 2;\n", encoding="utf-8")
        head2 = wt.commit_all(tree, "round 2")
        assert head1 and head2

        round1_stages = {
            rigor.REVIEW_CASCADE_STAGE: {"status": "failed", "detail": F1_TEXT, "reviewed_commit": head1},
            rigor.SECURITY_STAGE: {"status": "failed", "detail": F2_TEXT, "reviewed_commit": head1},
            rigor.TEST_AUDIT_STAGE: {"status": "passed", "detail": "ok", "reviewed_commit": head1},
        }
        sup._task_update(
            "T1",
            commit=head2,
            resume_after="acceptance",
            gate_base_commit=head1,
            passed_gates={rigor.TEST_AUDIT_STAGE: head1},
            failed_gates=[rigor.REVIEW_CASCADE_STAGE, rigor.SECURITY_STAGE],
            stages=round1_stages,
            review_rounds=1,
            open_review_findings=TWO_FINDINGS,
        )
        sup._agent_stage = mock.Mock(return_value=(True, "ok", "m-gate"))
        sup._sync_with_origin_base = mock.Mock(return_value=(True, []))
        sup._review_blocked = mock.Mock(return_value=None)

        # Case 1: pause_all() fires right after thread.join() (during wt.discard_changes), before the commit block.
        orig_discard = wt.discard_changes
        paused_once = {"done": False}

        def discard_and_pause(path):
            orig_discard(path)
            if not paused_once["done"]:
                paused_once["done"] = True
                sup.pause_all()

        with mock.patch.object(wt, "discard_changes", side_effect=discard_and_pause):
            sup._run_task_body("T1")

        assert paused_once["done"] is True
        # No split commit: stages, failed_gates, and open_review_findings stay on Round 1's state.
        assert store.read("/plan/tasks/T1/failed_gates") == [rigor.REVIEW_CASCADE_STAGE, rigor.SECURITY_STAGE]
        assert store.read("/plan/tasks/T1/stages/review-cascade/status") == "failed"
        assert store.read("/plan/tasks/T1/open_review_findings") == TWO_FINDINGS
        assert "T1" not in sup._last_gate_results

        # After resume_all(), Round 2 runs and clears open_review_findings atomically with failed_gates=[].
        sup.resume_all()
        ok_after, _d_after, _m_after = sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "high", tree, [])
        assert ok_after is True
        assert store.read("/plan/tasks/T1/failed_gates") == []
        assert store.read("/plan/tasks/T1/stages/review-cascade/status") == "passed"
        assert store.read("/plan/tasks/T1/open_review_findings") == {}

        # Case 2: pause_all() races inside the commit block right before open_review_findings is applied.
        sup._task_update(
            "T1",
            commit=head2,
            gate_base_commit=head1,
            passed_gates={rigor.TEST_AUDIT_STAGE: head1},
            failed_gates=[rigor.REVIEW_CASCADE_STAGE, rigor.SECURITY_STAGE],
            stages=round1_stages,
            review_rounds=1,
            open_review_findings=TWO_FINDINGS,
        )
        orig_read = store.read
        raced = {"done": False}

        def read_and_pause(path):
            val = orig_read(path)
            if path == "/plan/tasks/T1/open_review_findings" and not raced["done"]:
                raced["done"] = True
                sup.pause_all()
            return val

        store.read = read_and_pause
        try:
            ok_race, _d_race, _m_race = sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "high", tree, [])
        finally:
            store.read = orig_read
        assert ok_race is True
        assert raced["done"] is True
        # Atomic commit: failed_gates and open_review_findings clear together, with no stale _last_gate_results.
        assert store.read("/plan/tasks/T1/failed_gates") == []
        assert store.read("/plan/tasks/T1/open_review_findings") == {}
        assert "T1" not in sup._last_gate_results
    finally:
        store.close()
        sup.tracking.close()


def test_folded_methodology_on_same_commit_reruns_review_cascade_instead_of_reusing_pre_fold_pass(tmp_path: Path) -> None:
    """Finding 3: clearing tier-2 metadata on an unchanged HEAD reruns folded review-cascade instead of clearing M1 with 0 calls."""
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    task_doc = {
        "id": "T1",
        "title": "T1",
        "goal": "Fix app",
        "deps": [],
        "owns": ["src/**"],
        "acceptance": "true",
        "tier": 2,
    }
    sup, store = _make_supervisor(tmp_path, repo, [task_doc], rigor_level="high", name="fold-same-head")
    try:
        tree = wt.create_worktree(repo, "T1", "develop", sup.run_dir / "worktrees")
        (tree / "src").mkdir(parents=True, exist_ok=True)
        (tree / "src" / "app.ts").write_text("export const v = 1;\n", encoding="utf-8")
        (tree / "src" / "app.spec.ts").write_text("export const s = 1;\n", encoding="utf-8")
        head1 = wt.commit_all(tree, "round 1 commit")
        assert head1
        sup._task_update("T1", commit=head1)

        m1 = "HIGH: M1 missing contract check in src/app.ts:4"

        def round1_gates(_task, stage, _wt, _findings, **kw):
            if stage.name == rigor.METHODOLOGY_AUDIT_STAGE:
                return False, m1, "m-meth"
            return True, "ok", "m-other"

        sup._agent_stage = round1_gates
        ok1, _d1, _m1 = sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "high", tree, [])
        assert ok1 is False
        assert store.read("/plan/tasks/T1/gate_base_commit") == head1
        assert store.read("/plan/tasks/T1/passed_gates")[rigor.REVIEW_CASCADE_STAGE] == head1
        assert store.read("/plan/tasks/T1/failed_gates") == [rigor.METHODOLOGY_AUDIT_STAGE]
        assert store.read("/plan/tasks/T1/open_review_findings") == {rigor.METHODOLOGY_AUDIT_STAGE: [m1]}
        round1_snap = dict(store.read("/plan/tasks/T1"))

        # Clear tier-2 metadata on unchanged HEAD == gate_base: methodology-audit now folds into review-cascade.
        sup._task_update("T1", tier=None)
        called_outage: list[tuple[str, bool]] = []

        def round2_outage(_task, stage, _wt, _findings, **kw):
            called_outage.append((stage.name, bool(sup._folded_methodology.get("T1"))))
            return False, "no valid receipt (exit 1, timeout)", "m-rev"

        sup._agent_stage = round2_outage
        ok2, _d2, _m2 = sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "high", tree, [])
        assert ok2 is False
        assert called_outage == [(rigor.REVIEW_CASCADE_STAGE, True)]
        assert store.read("/plan/tasks/T1/open_review_findings") == {rigor.METHODOLOGY_AUDIT_STAGE: [m1]}

        # Restore Round 1 state with tier=None on unchanged HEAD: when folded review-cascade runs and passes, M1 clears.
        sup._task_update(
            "T1",
            tier=None,
            gate_base_commit=round1_snap["gate_base_commit"],
            passed_gates=round1_snap["passed_gates"],
            failed_gates=round1_snap["failed_gates"],
            stages=round1_snap["stages"],
            open_review_findings=round1_snap["open_review_findings"],
        )
        called_pass: list[tuple[str, bool]] = []

        def round2_pass(_task, stage, _wt, _findings, **kw):
            called_pass.append((stage.name, bool(sup._folded_methodology.get("T1"))))
            return True, "ok", "m-rev"

        sup._agent_stage = round2_pass
        ok3, _d3, _m3 = sup._parallel_gate_fanout(store.read("/plan/tasks/T1"), "high", tree, [])
        assert ok3 is True
        assert called_pass == [(rigor.REVIEW_CASCADE_STAGE, True)]
        assert store.read("/plan/tasks/T1/open_review_findings") == {}
    finally:
        store.close()
        sup.tracking.close()


def test_trimmed_stage_error_notice_counts_omitted_errors_without_blank_line(tmp_path: Path) -> None:
    """Finding 4: trimming error_block excludes the trailing blank line from the omitted stage error count."""
    task = {"id": "T1", "title": "T1", "goal": "Fix app", "owns": ["src/**"], "acceptance": "true"}
    open_two_95 = {
        rigor.REVIEW_CASCADE_STAGE: [f"HIGH: rev-{i:02d}" for i in range(95)],
        rigor.SECURITY_STAGE: [f"HIGH: sec-{i:02d}" for i in range(95)],
    }

    for total_errors, expected_kept, expected_cut in ((100, 77, 23), (85, 77, 8)):
        stage_errors = [f"stage error {i:02d}" for i in range(total_errors)]
        rendered = briefs.render(
            task=task,
            role="implement",
            stage="implement",
            attempt=2,
            receipt=tmp_path / f"r-{total_errors}.txt",
            findings=stage_errors,
            open_review_findings=open_two_95,
        )
        lines = rendered.splitlines()
        start = lines.index("## Stage error") + 1
        end = lines.index("", start)
        section = lines[start:end]
        kept_bullets = [ln for ln in section if ln.startswith("- stage error ")]
        assert len(kept_bullets) == expected_kept
        assert kept_bullets[0] == "- stage error 00"
        assert kept_bullets[-1] == f"- stage error {expected_kept - 1:02d}"
        assert section[-1] == f"... ({expected_cut} more stage error lines left out)"
        assert len(kept_bullets) + expected_cut == total_errors
