"""R5: infrastructure faults have their own counter, delay and limit."""
from __future__ import annotations

import time
from unittest import mock

import pytest

from jbi import rigor, supervisor as sup_mod
from tests.test_runtime import RunFixture, task

QUOTA = "ERROR: HTTP 502: glm-proxy could not reach the local backend (exit 1)"


@pytest.mark.parametrize("role, detail, fault", [
    ("implement", QUOTA, "provider error or no receipt"),
    ("implement", "no valid receipt (exit 0, agent produced no stderr)", "provider error or no receipt"),
    ("review", "review not done: the PASS names commit 1234567", "review outage"),
    ("merge", "git -c user.name=just-build-it failed (exit 1): To https://x\n ! [rejected] a -> a (non-fast-forward)\n"
              "error: failed to push some refs to 'https://x'", "push refused"),
    ("merge", "CI void (job 1, PR #2, head 3)\nretry_allowed: false\n60: FAIL sidecar-yaml-drift (0s)", "CI gave no verdict"),
    ("merge", "job pr-1255 has no green verdict\nverdict VOID  failed gates: none", "CI gave no verdict"),
    ("acceptance", "exit 1\nservices did not start: health timeout", "service did not start"),
    # The work failed: these count.
    ("implement", "ERROR: unproductive read-only spin (80 consecutive turns) (exit 2)", None),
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

    def test_the_limit_opens_a_request(self):
        sup = self.run_with(lambda stage: (False, QUOTA, "m"))
        sup._task_update("x", infra_faults=rigor.INFRA_FAULT_LIMIT - 1, attempts=2)
        with mock.patch.object(sup_mod, "_transient_provider_error", return_value=False):
            sup._run_task("x")
        (rid, request), = self.store.read("/requests").items()
        self.assertEqual((request["kind"], request["reason"]), ("infrastructure", "provider error or no receipt"))
        self.assertEqual((self.status("x"), self.doc()["attempts"]), ("request", 2))


del RunFixture
