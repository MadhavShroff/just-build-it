"""JBI gives each open request to one command of the host (founder, 2027-01-02: blocking questions go to his own board)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, outlet
from tests.test_needs_human import GLOBEX_TASK, KEY, SECRET, Base
from tests.test_runtime import task, wait_for

ASKS = ("ACTION: ask\nQUESTION [{topic}]: How long does the app keep a deleted file?\n"
        "CHOICE [30 days]: Keep it for 30 days.\nCHOICE [1 year]: Keep it for 1 year.")


class OutletBase(Base):
    def setUp(self):
        super().setUp()
        self.setting = Path(os.environ["JBI_HOME"]) / outlet.SETTING
        self.addCleanup(self.setting.unlink, missing_ok=True)

    def listen(self, code="sys.exit(0)"):
        """A command that keeps each document, then runs `code`."""
        self.log = self.tmp / "taken.jsonl"
        script = self.tmp / "take.py"
        script.write_text(f"import json, sys\ndoc = json.load(sys.stdin)\nopen({str(self.log)!r}, 'a').write(json.dumps(doc) + '\\n')\n{code}\n")
        self.setting.parent.mkdir(parents=True, exist_ok=True)
        self.setting.write_text(json.dumps({"command": [sys.executable, str(script)]}))
        return outlet.Outlet(self.store, self.run_dir)

    def taken(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def park(self, **fields):
        sup = self.start(**fields)
        sup._needs_env_preflight("a", self.doc())
        (rid,) = self.requests()
        return rid

    def ask(self, topic, before=""):
        """Open the request of a diagnosis that asks a person, through the real path."""
        sup = self.start()
        sup._diagnosis_due = lambda *a: False
        sup._run_registry_tests = lambda *a, **k: (True, [])
        sup._agent_stage = lambda *a, **k: (True, before + ASKS.format(topic=topic), "m")
        sup._task_update("a", diagnosis={"due": True})
        sup._diagnose("a", {**self.doc(), "id": "a"}, self.repo)
        ((rid, request),) = self.requests().items()
        return rid, request


class Sending(OutletBase):
    def test_with_no_setting_nothing_runs(self):
        self.park(needs_env=[KEY])
        outlet.Outlet(self.store, self.run_dir).sync()
        self.assertFalse((self.run_dir / outlet.SENT).exists())

    def test_one_request_gives_one_document_also_after_a_restart(self):
        rid = self.park(needs_env=[KEY])
        out = self.listen()
        out.sync()
        out.sync()
        outlet.Outlet(self.store, self.run_dir).sync()
        (doc,) = self.taken()
        self.assertEqual((doc["event"], doc["run"]["id"], doc["request"], doc["task"]["id"], doc["audience"]),
                         ("open", self.store.read("/run/id"), rid, "a", "person"))
        self.assertEqual([n["name"] for n in doc["needs"]], [KEY])
        self.assertEqual([(c["name"], c["answer"], c["recommended"]) for c in doc["choices"]],
                         [("ready", None, True), ("skip", "skip", False), ("wait", None, False)])

    def test_the_end_of_a_request_goes_out_without_the_answer(self):
        rid = self.park(needs_env=[KEY])
        out = self.listen()
        out.sync()
        self.send("request.answer", request=rid, answer="done", confirmed_by="main", founder_words="I did it")
        out.sync()
        opened, closed = self.taken()
        self.assertEqual((closed["event"], closed["status"], closed["request"]), ("closed", "answered", rid))
        self.assertNotIn("answer", closed)
        self.assertNotIn("I did it", json.dumps(closed))

    def test_a_stop_while_the_command_runs_still_sends_the_end(self):
        rid = self.park(needs_env=[KEY])
        out = self.listen()
        out._give = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt)     # the process dies here
        with self.assertRaises(KeyboardInterrupt):
            out.sync()
        self.send("request.answer", request=rid, answer="skip")
        outlet.Outlet(self.store, self.run_dir).sync()
        self.assertEqual([d["event"] for d in self.taken()], ["closed"])

    def test_a_failed_command_loses_no_request_and_writes_one_line(self):
        self.park(needs_env=[KEY])
        out = self.listen(f"print({SECRET!r}); sys.exit(3)")
        for _ in range(3):
            out._next = 0
            out.sync()
        lines = [e["text"] for e in self.store.read("/timeline") if "request command failed" in e["text"]]
        self.assertEqual((len(self.taken()), len(lines)), (3, 1))
        self.assertNotIn(SECRET, self.record())
        self.assertEqual(len(self.requests()), 1)
        again = self.listen()
        again.sync()
        self.assertEqual(len(self.taken()), 4)

    def test_a_bad_setting_runs_nothing_and_says_so_in_the_log(self):
        self.park(needs_env=[KEY])
        out = self.listen()
        self.setting.write_text('{"command": "take.py"}')
        out.sync()
        out.sync()
        self.assertEqual(self.taken(), [])
        self.assertEqual(sum("sends no request to a command" in e["text"] for e in self.store.read("/timeline")), 1)

    def test_a_started_run_sends_by_itself(self):
        sup = self.start(needs_env=[KEY])
        self.listen()
        sup._preflight_models = sup._refresh_base_from_origin = lambda *a, **k: None
        sup.start_execution()
        self.assertTrue(wait_for(lambda: self.taken(), 15))
        self.assertEqual(self.taken()[0]["audience"], "person")


class WhoAnswers(OutletBase):
    def who(self, request, doc=None):
        return outlet.audience(request, doc or {})[0]

    def test_an_act_is_for_the_person_only_when_the_specification_says_it(self):
        need = lambda name: {"kind": "needs-input", "needs": [{"name": name, "how": "x"}]}
        for name in (KEY, briefs.CONSENT_ACT, briefs.CREDENTIAL_ACT, briefs.ATTENDED_ACT):
            self.assertEqual(self.who(need(name), GLOBEX_TASK), "person", name)
        for name in (briefs.CONSENT_ACT, briefs.CREDENTIAL_ACT, briefs.ATTENDED_ACT, briefs.OTHER_ACT, "check of the credentials of this task"):
            self.assertEqual(self.who(need(name)), "unclear", name)
        self.assertEqual(self.who({"kind": "needs-input"}), "unclear")

    def test_a_consent_alone_can_be_answered_done(self):
        request = {"kind": "needs-input", "status": "open", "task": "a", "needs": [{"name": briefs.CONSENT_ACT, "how": "x"}]}
        state = {"run": {"id": "r"}, "plan": {"tasks": {"a": GLOBEX_TASK, "b": {"deps": ["a"]}, "c": {"deps": ["b"]}}}}
        doc = outlet.document("q", request, state, Path("/r"))
        self.assertEqual((doc["choices"][0]["name"], doc["choices"][0]["answer"], doc["waiting"]), ("done", "done", ["b", "c"]))

    def test_each_technical_stop_is_for_the_operator_and_a_new_kind_is_unclear(self):
        for kind in ("infrastructure", "environment", "ownership_gap", "refused_lanes", "defect"):
            self.assertEqual(self.who({"kind": kind, "body": "QUESTION [spend]: pay?\nCHOICE [a]: b\nCHOICE [c]: d"}), "operator", kind)
        self.assertEqual(self.who({"kind": "new"}), "unclear")

    def test_a_question_of_a_diagnosis_about_scope_is_for_the_person(self):
        rid, request = self.ask("scope")
        doc = outlet.document(rid, request, self.store.snapshot()[1], self.run_dir)
        self.assertEqual((doc["audience"], doc["question"]), ("person", "How long does the app keep a deleted file?"))
        self.assertEqual([c["name"] for c in doc["choices"]], ["30 days", "1 year", "skip", "wait"])
        self.send("request.answer", request=rid, answer=doc["choices"][1]["answer"], revision=doc["revision"])
        self.assertEqual(self.doc()["findings"][0], "Operator guidance: The owner chose 1 year: Keep it for 1 year.")
        self.assertEqual(self.doc()["status"], "ready")

    def test_a_long_text_before_the_question_hides_no_choice(self):
        rid, request = self.ask("spend", before="a line of evidence\n" * 12)
        self.assertEqual(self.who(request), "person", request["body"])

    def test_a_technical_topic_and_a_doubtful_one_are_not_for_the_person(self):
        for topic, who in (("requirements", "operator"), ("test", "operator"), ("other", "unclear")):
            self.assertEqual(self.who({"kind": "defect", "reason": outlet.CHOICE_REASON, "body": ASKS.format(topic=topic)}), who, topic)
        for body in ("QUESTION: keep rows for 1 or 2 years?", "QUESTION [spend]: pay?", "QUESTION [spend]: pay?\nCHOICE [yes]: pay",
                     "QUESTION [spend]: pay?\nCHOICE [yes]: pay\na finding\nCHOICE [no]: text of a finding"):
            self.assertEqual(self.who({"kind": "defect", "reason": outlet.CHOICE_REASON, "body": body}), "unclear", body)

    def test_the_brief_of_the_diagnosis_lists_each_topic(self):
        text = briefs.render(task=task("a"), role="review", stage="diagnosis", attempt=0, receipt=Path("/r/a.txt"))
        for topic in outlet.PERSON_TOPICS + outlet.OPERATOR_TOPICS:
            self.assertIn(topic, text.split("The topic is")[1].split("\n")[0])
        self.assertIn("CHOICE [<short name>]:", text)


class TheAnswer(OutletBase):
    def late(self, change):
        """Answer the request of a parked task. `change` runs after the engine read it and before the confirmation."""
        rid = self.park(needs_env=[KEY])
        real = self.sup.confirm_input
        self.sup.confirm_input = lambda *a, **k: (change(), real(*a, **k))[1]
        self.refused("request.answer", "changed", request=rid, answer="done", confirmed_by="main", card="card-1")
        self.assertEqual((self.doc()["status"], self.doc().get("input_confirmed") or [], list(self.requests())), ("paused", [], [rid]))

    def test_an_input_that_arrives_in_the_answer_is_not_confirmed(self):
        """Also when the answer names no revision: a person confirms only what the request said."""
        self.late(lambda: self.sup._park_for_input("a", asked=["OTHER_API_KEY"]))

    def test_an_act_that_arrives_in_the_answer_is_not_confirmed(self):
        self.late(lambda: self.sup._park_for_input("a", acts=[{"what": "consent", "how": "a person must do this"}]))

    def test_a_request_that_ends_in_the_answer_confirms_nothing(self):
        rid = self.park(needs_env=[KEY])
        real = self.sup.confirm_input
        self.sup.confirm_input = lambda *a, **k: (self.sup.control("a", "skip"), real(*a, **k))[1]
        self.refused("request.answer", "changed", request=rid, answer="done", confirmed_by="main", card="card-1")
        self.assertEqual((self.doc()["status"], self.doc().get("input_confirmed") or []), ("skipped", []))

    def test_an_answer_to_an_older_question_is_refused(self):
        rid = self.park(needs_env=[KEY])
        old = outlet.revision(self.store.read(f"/requests/{rid}"))
        self.send("task.amend", task="a", reason="one more", needs_env=[KEY, "ACME_OTHER_KEY"])
        answer = dict(request=rid, answer="done", confirmed_by="main", card="card-1")
        self.refused("request.answer", "changed", revision=old, **answer)
        self.assertEqual(self.doc()["status"], "paused")
        self.send("request.answer", revision=outlet.revision(self.store.read(f"/requests/{rid}")), **answer)
        self.assertEqual(self.doc()["status"], "ready")

    def test_more_attempts_or_a_new_commit_change_no_question(self):
        rid = self.park(needs_env=[KEY])
        old = self.store.read(f"/requests/{rid}")
        self.assertEqual(outlet.revision({**old, "details": "Attempts so far: 9"}), outlet.revision(old))

    def test_no_text_sends_a_person_to_the_dashboard(self):
        rid = self.park(needs_env=[KEY])
        self.assertNotIn("dashboard", json.dumps(self.store.read(f"/requests/{rid}")))
