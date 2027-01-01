"""R5 and R6: infrastructure faults have their own counter, delay and limit, and code answers their requests."""
from __future__ import annotations

import time
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import rigor, supervisor as sup_mod
from jbi.engine import Engine
from jbi.protocol import ProtocolError
from tests.test_runtime import RunFixture, task

QUOTA = "ERROR: HTTP 502: glm-proxy could not reach the local backend (exit 1)"


@pytest.mark.parametrize("role, detail, fault", [
    ("implement", QUOTA, "provider error or no receipt"),
    ("implement", "no valid receipt (exit 0, agent produced no stderr)", "provider error or no receipt"),
    ("implement", sup_mod._no_receipt_note(2, None, "ERROR: HTTP 502: no backend"), "provider error or no receipt"),
    ("implement", sup_mod._no_receipt_note(0, None, "I saw max_turns 9 reached in a log"), "provider error or no receipt"),
    ("review", "review not done: the PASS names commit 1234567", "review outage"),
    ("merge", "git -c user.name=just-build-it failed (exit 1): To https://x\n ! [rejected] a -> a (non-fast-forward)\n"
              "error: failed to push some refs to 'https://x'", "push refused"),
    ("merge", "CI void (job 1, PR #2, head 3)\nretry_allowed: false\n60: FAIL sidecar-yaml-drift (0s)", "CI gave no verdict"),
    ("merge", "job pr-1255 has no green verdict\nverdict VOID  failed gates: none", "CI gave no verdict"),
    ("acceptance", "exit 1\nservices did not start: health timeout", "service did not start"),
    # The work failed: these count.
    ("implement", "ERROR: unproductive read-only spin (80 consecutive turns) (exit 2)", None),
    ("implement", sup_mod._no_receipt_note(2, None, "ERROR: unproductive read-only spin (80 consecutive turns)\n"
                                           "Last agent text:\nI read the file"), None),
    ("implement", "BLOCKED [a.ts]: the quota type is missing", None),
    ("review", "FAIL [a.ts:1]: returns HTTP 503 in place of 409", None),
    ("merge", "job pr-1 has no green verdict\nverdict RED  failed gates: backend-core\nFAIL unit a.spec.ts", None),
    ("merge", "CI red (job 1, PR #2, head 3)", None),
    ("acceptance", "exit 1\nexpected 2, received 3", None),
])
def test_fault_classes(role: str, detail: str, fault: str | None) -> None:
    assert sup_mod._infra_fault(role, detail) == fault


def test_one_real_finding_makes_a_review_round_a_defect() -> None:
    gates = {"security": (False, QUOTA), "review-cascade": (False, "FAIL [a.ts:1]: no check")}
    assert sup_mod._infra_fault("review", "x", gates) is None
    assert sup_mod._infra_fault("review", "x", {"security": (False, QUOTA)}) == "review outage"


def test_the_delay_grows_and_has_a_limit() -> None:
    delays = [rigor.infra_retry_delay(n) for n in range(1, 20)]
    assert delays[:3] == [60, 120, 240] and delays[-1] == rigor.INFRA_RETRY_MAX_S


class Faults(RunFixture):
    def run_with(self, outcome):
        sup = self.make([task("x")], rigor="vibe")
        sup._stage_provider = lambda *a: "simulator"
        sup._run_stage = lambda t, stage, *a: outcome(stage)
        sup._frontier_resolver_available = lambda: False
        return sup

    def doc(self) -> dict:
        return self.store.read("/plan/tasks/x")

    def test_a_start_of_the_run_ends_the_delay_and_keeps_the_count(self):
        sup = self.make([task("x")])
        sup._task_update("x", status="ready", infra_faults=3, infra_retry_at=time.time() + 900)
        with mock.patch.object(sup, "_schedule"):
            sup.start_execution()
        self.assertEqual((self.doc()["infra_retry_at"], self.doc()["infra_faults"]), (None, 3))

    def test_a_fault_counts_no_attempt_and_waits_before_the_retry(self):
        sup = self.run_with(lambda stage: (False, QUOTA, "m"))
        with mock.patch.object(sup_mod, "_transient_provider_error", return_value=False):
            sup._run_task("x")
        doc = self.doc()
        self.assertEqual((doc["status"], int(doc.get("attempts") or 0), doc["infra_faults"]), ("ready", 0, 1))
        self.assertGreater(doc["infra_retry_at"], time.time() + 30)
        self.assertEqual(doc["infra_history"][0]["fault"], "provider error or no receipt")
        sup.store.commit("run.phase", [{"op": "replace", "path": "/run/phase", "value": "execute"}], {})
        with mock.patch.object(sup, "_run_task") as start:
            sup._admit()
            self.assertFalse(start.called, "the delay has not passed")
            sup._task_update("x", infra_retry_at=time.time() - 1)
            sup._admit()
            self.assertTrue(start.called)

    def test_the_limit_opens_a_request_that_code_answers(self):
        sup = self.run_with(lambda stage: (False, QUOTA, "m"))
        sup._task_update("x", infra_faults=rigor.INFRA_FAULT_LIMIT - 1, attempts=2)
        with mock.patch.object(sup_mod, "_transient_provider_error", return_value=False):
            sup._run_task("x")
        (rid, request), = self.store.read("/requests").items()
        self.assertEqual((request["kind"], request["reason"]), ("infrastructure", "provider error or no receipt"))
        self.assertEqual((self.status("x"), self.doc()["attempts"]), ("request", 2))
        sup._retry_due_infra_requests()
        self.assertEqual(self.status("x"), "request", "the delay has not passed")
        with mock.patch.object(sup_mod.time, "time", return_value=time.time() + rigor.INFRA_RETRY_MAX_S + 1):
            sup._retry_due_infra_requests()
        self.assertEqual(self.status("x"), "ready")
        self.assertNotEqual(self.store.read(f"/requests/{rid}/status"), "open")
        self.assertEqual(self.doc()["infra_faults"], rigor.INFRA_FAULT_LIMIT, "code is no operator: the row goes on")

    def test_a_defect_request_shows_the_repeating_finding_and_the_choices(self):
        sup = self.run_with(lambda stage: (False, "exit 1\nexpected 409, received 200", "m")
                            if stage.name == "implement" else (True, "ok", "m"))
        sup._task_update("x", diagnosis={"count": rigor.DIAGNOSIS_MAX})      # the diagnoses are used up
        sup._run_task("x")
        (rid, request), = self.store.read("/requests").items()
        self.assertEqual(request["kind"], "defect")
        self.assertEqual(request["options"], ["split", "change spec", "guidance", "skip", "pause"])
        self.assertIn("Repeating finding (3 times at implement): expected 409, received 200", request["body"])
        self.assertTrue(request["reason"])
        self.assertIn(f"Reason: {request['reason']}", request["body"])

    def test_split_and_change_spec_pause_the_task(self):
        sup = self.run_with(lambda stage: (True, "ok", "m"))
        sup._task_update("x", diagnosis={"count": rigor.DIAGNOSIS_MAX})      # the diagnoses are used up
        for answer in ("split", "change spec"):
            sup._open_request("x", 3, ["f"])
            rid = list(self.store.read("/requests"))[-1]
            sup.answer(rid, answer)
            self.assertEqual((self.status("x"), self.doc()["waits_for"]), ("paused", answer))
        sup.store.commit("run.phase", [{"op": "replace", "path": "/run/phase", "value": "execute"}], {})
        engine = Engine(self.store, completer=None, runtime=sup)
        engine._task_amend("task.amend", {"task": "x", "goal": "New goal", "reason": "the spec was wrong"})
        self.assertEqual((self.status("x"), self.doc()["waits_for"]), ("ready", None))

    def test_the_bare_word_guidance_is_refused(self):
        sup = self.run_with(lambda stage: (True, "ok", "m"))
        sup._task_update("x", diagnosis={"count": rigor.DIAGNOSIS_MAX})      # the diagnoses are used up
        sup._open_request("x", 3, ["f"])
        engine = Engine(self.store, completer=None, runtime=sup)
        with self.assertRaises(ProtocolError):
            engine._request_answer("request.answer", {"request": "r-x-3", "answer": "guidance"})
        engine._request_answer("request.answer", {"request": "r-x-3", "answer": "Use the codec."})
        self.assertEqual(self.doc()["findings"][0], "Operator guidance: Use the codec.")


del RunFixture


@pytest.mark.parametrize("detail, fault", [
    ("exit 1\nFAIL a.spec.ts\n  expected 200, got HTTP 429 Too Many Requests", False),
    ("exit 1\nERROR: HTTP 503 from the test server", False),
    ("HIGH a.ts:10 the client does not handle rate_limit_error", False),
    ("The page shows 'HTTP 502' when the pod is down.", False),
    ("ERROR: HTTP 429: limit\nLast agent text: done", True),
    ("security: ERROR: HTTP 529: overloaded_error", True),
    ("upstream said resource_exhausted (exit 1)", True),
    ("ERROR: max_turns 9 reached\nLast agent text: the API gave HTTP 429 (exit 1)", False),
])
def test_only_a_harness_line_is_a_provider_fault(detail: str, fault: bool) -> None:
    assert sup_mod._transient_provider_error(detail) is fault
