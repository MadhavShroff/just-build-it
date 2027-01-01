"""A stopped task gets a diagnosis from JBI before a person must answer (founder, 2026-12-25)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, ci_adapter as ci_mod, rigor, supervisor, worktrees as wt
from jbi.store import Changes
from tests.test_fast_parallel_gates import RunFixture, task

FIX = "ACTION: fix\nOWNS [b.ts]: the pin is there\nGUIDANCE: update the pin in b.ts; prove it with jest b"


class Diagnosis(RunFixture):
    def start(self, *replies):
        sup = self.make([task("a")], rigor="high")
        self.tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        (self.tree / "b.ts").write_text("x\n")
        self.replies, self.evidence, self.stages = list(replies), [], []

        def agent_stage(doc, stage, worktree, findings, **kw):
            self.stages.append(stage.name)
            self.evidence.append(findings)
            return True, self.replies.pop(0), "m"
        sup._agent_stage = agent_stage
        sup._frontier_resolver_available = lambda: False
        sup._capability_preflight = lambda tid: True
        return sup

    def doc(self):
        return self.store.read("/plan/tasks/a")

    def diagnose(self, sup):
        sup._diagnose("a", {**self.doc(), "id": "a"}, self.tree)

    def test_a_stop_is_diagnosed_and_retried_with_the_missing_file(self):
        sup = self.start(FIX)
        sup._task_update("a", attempts=8, conflict_resolver_attempts={"x": 2})
        sup._open_request("a", 8, ["test b failed"], reason="8 failed attempts in total")
        self.assertEqual((self.doc()["status"], self.store.read("/requests") or {}), ("ready", {}))
        sup._run_task("a")
        doc = self.doc()
        self.assertEqual(self.stages, ["diagnosis"])
        self.assertEqual(self.evidence[0], ["Stop reason: 8 failed attempts in total", "test b failed"])
        self.assertIn("b.ts", doc["owns"])
        self.assertTrue(doc["findings"][0].startswith("Diagnosis GUIDANCE: update the pin"))
        self.assertEqual((doc["status"], doc["conflict_resolver_attempts"], doc["diagnosis"]["due"]), ("ready", {}, False))

    def test_an_ownership_gap_is_diagnosed_too(self):
        sup = self.start(FIX)
        sup._open_ownership_gap_request("a", "implement", 2, ["OUT_OF_SCOPE [b.ts]: x"], [])
        self.assertEqual((self.doc()["status"], self.store.read("/requests") or {}), ("ready", {}))

    def test_the_same_failure_after_a_diagnosis_asks_a_person(self):
        sup = self.start(FIX)
        sup._open_request("a", 8, ["test b failed"])
        self.diagnose(sup)
        sup._open_request("a", 9, ["test b failed"])
        self.assertEqual((self.doc()["status"], len(self.store.read("/requests"))), ("request", 1))

    def test_a_start_sends_an_open_question_to_a_diagnosis_one_time(self):
        sup = self.start(FIX)
        sup._task_update("a", diagnosis={"count": rigor.DIAGNOSIS_MAX})
        sup._open_request("a", 8, ["test b failed"])
        self.assertEqual(sup._diagnose_open_requests(), [])         # the diagnoses are used up
        sup._task_update("a", diagnosis=None)
        self.assertEqual(sup._diagnose_open_requests(), ["a"])
        (request,) = self.store.read("/requests").values()
        self.assertEqual((request["status"], self.doc()["status"]), ("superseded", "ready"))
        self.assertEqual(self.doc()["findings"], ["Reason: 8 failed attempts", "No finding repeats.", "test b failed"])
        self.assertEqual(sup._diagnose_open_requests(), [])

    def test_the_number_of_diagnoses_has_a_limit(self):
        sup = self.start(*[FIX] * rigor.DIAGNOSIS_MAX)
        for letter in "cdef"[:rigor.DIAGNOSIS_MAX]:
            sup._open_request("a", 8, [f"failure {letter}"])
            self.diagnose(sup)
        sup._open_request("a", 9, ["failure z"])
        self.assertEqual((self.doc()["status"], len(self.stages)), ("request", rigor.DIAGNOSIS_MAX))

    def test_an_answer_does_not_open_diagnoses_without_end(self):
        sup = self.start(*[FIX] * (rigor.DIAGNOSIS_LIFETIME_MAX + 1))
        for n in range(rigor.DIAGNOSIS_LIFETIME_MAX):
            sup._open_request("a", 8, [f"failure {chr(99 + n)}"])
            self.diagnose(sup)
            sup.control("a", "retry")                       # what an answer of a person does
        sup._open_request("a", 9, ["failure z"])
        self.assertEqual((self.doc()["status"], len(self.stages)), ("request", rigor.DIAGNOSIS_LIFETIME_MAX))
        (request,) = self.store.read("/requests").values()
        self.assertIn("6 diagnoses did not close this task. Split it", request["body"])

    def asks(self, reply, text):
        sup = self.start(reply)
        sup._open_request("a", 8, ["test b failed"])
        self.diagnose(sup)
        (request,) = self.store.read("/requests").values()
        self.assertIn(text, request["body"])
        self.assertEqual((request["status"], self.doc()["status"]), ("open", "request"))
        self.assertNotIn("package.json", self.doc()["owns"])

    def test_a_declared_service_is_granted_and_replaces_the_one_on_its_port(self):
        from types import SimpleNamespace
        spec = lambda port: SimpleNamespace(port=port, depends_on=())
        sup = self.start(FIX + "\nSERVICE [ui-prod]: the case needs a production build\nSERVICE [other]: unknown name")
        sup.services_config = SimpleNamespace(services={"mongo": spec(1), "ui": spec(2), "ui-prod": spec(2)})
        sup._task_update("a", services=["mongo", "ui"])
        sup._open_request("a", 8, ["test b failed"])
        self.diagnose(sup)
        self.assertEqual((self.doc()["services"], self.doc()["status"]), (["mongo", "ui-prod"], "ready"))

    def flag_config(self):
        from jbi import services
        return services.parse_config({"version": 1, "services": {
            "mongo": {"kind": "process", "start": "true", "port": 27017},
            "backend": {"kind": "process", "start": "true", "port": 4517, "env": {"TG_FEATURES": "s03", "PORT": "4517"}},
            "ui": {"kind": "process", "start": "true", "port": 3919,
                   "env": {"TG_FEATURES": "s03", "NEXT_PUBLIC_TG_FEATURES": "s03"}}}})

    def test_the_feature_flags_that_a_diagnosis_names_reach_the_services(self):
        """2026-12-28: S03-B6b needed `w03`; three attempts edited a file that the host does not read."""
        sup = self.start(FIX + "\nFEATURES [w03, d06]: the approval screens are behind w03")
        sup.services_config = self.flag_config()
        sup._task_update("a", services=["mongo", "backend", "ui"])
        sup._open_request("a", 8, ["test b failed"])
        self.diagnose(sup)
        specs = sup._services_for("a").services
        self.assertEqual(dict(specs["backend"].env), {"TG_FEATURES": "s03,w03,d06", "PORT": "4517"})
        self.assertEqual(dict(specs["ui"].env)["NEXT_PUBLIC_TG_FEATURES"], "s03,w03,d06")
        self.assertEqual(dict(specs["mongo"].env), {})
        self.assertEqual(self.doc()["status"], "ready")

    def test_the_brief_names_the_flags_of_the_task_and_no_other_setting(self):
        sup = self.start(FIX)
        sup.services_config = self.flag_config()
        sup._task_update("a", service_overrides={"backend": {"env": {"TG_FEATURES": "s03,w03", "SECRET": "hidden"}}})
        text = "\n".join(briefs.service_catalog_lines(["mongo", "backend"], sup._service_catalog("a")))
        self.assertIn("started with TG_FEATURES=s03,w03", text)
        self.assertIn("does not change a running service", text)
        self.assertNotIn("hidden", text)

    def test_a_decision_goes_to_a_person(self):
        self.asks("ACTION: ask\nQUESTION: keep rows for 1 or 2 years?", "keep rows for 1 or 2 years?")

    def test_a_protected_path_goes_to_a_person(self):
        self.asks(FIX.replace("b.ts]", "package.json]"), "package.json")

    def test_a_file_that_a_later_task_creates_is_left_out_and_the_task_retries(self):
        sup = self.start(FIX + "\nOWNS [cases.json]: the plan wants it")
        self.store.commit("plan.updated", Changes().set("plan", "tasks", "z", {
            "id": "z", "status": "blocked", "deps": ["a"], "creates": ["cases.json"], "owns": ["cases.json"]}), {})
        sup._open_request("a", 8, ["test b failed"])
        self.diagnose(sup)
        doc = self.doc()
        self.assertEqual((doc["status"], self.store.read("/requests") or {}), ("ready", {}))
        self.assertIn("b.ts", doc["owns"])
        self.assertNotIn("cases.json", doc["owns"])
        self.assertTrue(any("do not create cases.json: task z creates it" in f for f in doc["findings"]))

    def test_a_new_file_of_any_type_is_added_and_a_hidden_or_linked_path_is_not(self):
        sup = self.start(FIX + "\nOWNS [src/fonts/inter.woff2]: the worker needs the font")
        (self.tree / "src").mkdir(exist_ok=True)
        sup._open_request("a", 8, ["test b failed"])
        self.diagnose(sup)
        self.assertEqual((self.doc()["status"], self.store.read("/requests") or {}), ("ready", {}))
        self.assertIn("src/fonts/inter.woff2", self.doc()["owns"])
        (self.tree / "link").symlink_to("/tmp")
        for bad in ("link/x.woff2", ".jbi/x.json", "nowhere/x.woff2", "top.woff2", "src/../../x", "b.ts/x"):
            self.assertFalse(supervisor._is_new_file_path(self.tree, bad), bad)

    def test_a_question_about_a_path_keeps_all_the_guidance(self):
        lines = "\n".join(f"GUIDANCE: cause {n}" for n in range(12))
        sup = self.start(f"ACTION: fix\nOWNS [package.json]: x\n{lines}")
        sup._open_request("a", 8, ["test b failed"])
        self.diagnose(sup)
        self.assertEqual(sum("cause" in f for f in self.doc()["findings"]), 12)

    def test_the_next_attempt_gets_every_line_of_the_diagnosis(self):
        # 2026-12-28: D06-B4h did not get these two lines and rewrote code that had passed.
        sup = self.start("BRIEF a | abc | PASS\n" + FIX + "\n- Change: add exactly one row after line 733\n"
                         "FINDING: The last browser run passed, so make no product change.")
        sup._open_request("a", 8, ["test b failed"])
        self.diagnose(sup)
        self.assertEqual(self.doc()["findings"], [
            "Diagnosis GUIDANCE: update the pin in b.ts; prove it with jest b",
            "Diagnosis: Change: add exactly one row after line 733",
            "Diagnosis: FINDING: The last browser run passed, so make no product change.",
            "test b failed"])

    def test_a_diagnosis_sees_red_registry_tests_that_no_attempt_reached(self):
        sup = self.start(FIX, FIX)
        sup._run_registry_tests = MagicMock(return_value=(False, ["registry tests failed (exit 1): census.spec.ts"]))
        sup._open_request("a", 8, ["the browser test is slow"])
        self.diagnose(sup)
        self.assertEqual(self.evidence[0][1:], ["the browser test is slow", supervisor.REGISTRY_ALSO_RED,
                                                "registry tests failed (exit 1): census.spec.ts"])
        self.assertIn("registry tests failed (exit 1): census.spec.ts", self.doc()["findings"])
        sup._open_request("a", 9, ["registry tests failed (exit 1): census.spec.ts"])
        self.diagnose(sup)                                  # a known red does not run again
        self.assertEqual(sup._run_registry_tests.call_count, 1)

    def test_a_reply_without_the_lines_goes_to_a_person(self):
        self.asks("no lines", "no lines")

    def test_a_provider_fault_keeps_the_diagnosis_due_and_an_answer_opens_a_new_set(self):
        sup = self.start("ERROR: HTTP 502: no backend (exit 1)")
        sup._open_request("a", 8, ["test b failed"])
        self.diagnose(sup)
        self.assertEqual((self.doc()["diagnosis"]["due"], self.doc()["infra_faults"]), (True, 1))
        sup.control("a", "retry")
        self.assertIsNone(self.doc()["diagnosis"])

    def test_a_red_result_drops_the_handover_and_frees_the_files_of_a_stopped_task(self):
        """2026-12-29: I05-B4c2 was `ready`, held 65 paths for 9 hours, and blocked two tasks."""
        sup = self.start(FIX)
        wt.commit_all(self.tree, "work")                 # a clean worktree, as after a stop that parks the work
        sup._task_lease("a", self.tree)                  # the task holds its files from its last run
        sup.ci_adapter = MagicMock()
        sup.ci_adapter.confirm_merge.side_effect = ci_mod.CIAdapterError("the job is red")
        head = wt.head(self.repo, "main")
        sup._handovers["a"] = ci_mod.HandoverResult(task="a", branch="jbi/a", pr_number=1473, head_sha=head,
                                                    reply={"job": "2"}, base_commit=head)
        sup.ci_notice("a", {"verdict": "red", "job": "2", "first_failure_excerpt": "FAIL erase.e2e-spec.ts"})
        self.assertNotIn("a", sup._handovers)
        sup.control("a", "pause")                        # a stop must free the files of a task with no session
        self.assertFalse(any(row["task_id"] == "a" and row["released_at"] is None
                             for row in sup.tracking.fleet()["leases"]),
                         [e["text"] for e in self.store.read("/timeline") if "lease" in e.get("text", "")])

    def test_a_ci_result_that_comes_after_the_stop_reaches_the_diagnosis(self):
        sup = self.start(FIX)
        sup._open_request("a", 7, ["CI void (job 1)"], reason="31 model sessions (limit 25)")
        sup.ci_adapter = MagicMock()
        sup.ci_adapter.confirm_merge.side_effect = ci_mod.CIAdapterError("the job is red")
        head = wt.head(self.repo, "main")
        sup._handovers["a"] = ci_mod.HandoverResult(task="a", branch="jbi/a", pr_number=1473, head_sha=head,
                                                    reply={"job": "2"}, base_commit=head)
        sup.ci_notice("a", {"verdict": "red", "job": "2", "first_failure_excerpt": "FAIL erase.e2e-spec.ts"})
        self.diagnose(sup)
        self.assertIn("FAIL erase.e2e-spec.ts", self.evidence[0])
        self.assertIn("CI void (job 1)", self.evidence[0])


def test_the_brief_asks_for_the_cause_and_lists_the_findings() -> None:
    text = briefs.render(task=task("a"), role="review", stage="diagnosis", attempt=3, receipt=Path("r"), findings=["x"])
    assert "Find why this task stopped" in text and "## Why the task stopped" in text and "- x" in text
    assert "Already passed at HEAD" not in text and "tell whether it passed" in text

def test_an_implementer_with_services_learns_that_ci_does_not_have_them() -> None:
    def text(role, **extra):
        return briefs.render(task={**task("a"), **extra}, role=role, stage="implement" if role == "implement" else "security",
                             attempt=0, receipt=Path("r"))
    rule = "without the services of this task"
    assert rule in text("implement", services=["mongo"])
    assert rule not in text("implement") and rule not in text("review", services=["mongo"])


del RunFixture
