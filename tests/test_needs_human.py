"""A task that needs a person stops at the first attempt and asks (founder, 2026-12-31).

One task failed five times for six absent values, and another five times for one absent key."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, cli, inspect_cli, rigor, services, supervisor, worktrees as wt
from jbi.engine import Engine
from jbi.protocol import ProtocolError
from jbi.shim import CompletedResult
from jbi.store import Changes
from tests.test_runtime import RunFixture, task

KEY, OTHER, SECRET = "ACME_API_KEY", "ACME_REFRESH_TOKEN", "sk-value-that-nobody-prints"
LINE = f"NEEDS_HUMAN [{KEY}]: create a key in the Acme console"
GLOBEX = ("GLOBEX_CLIENT_ID, GLOBEX_CLIENT_SECRET, GLOBEX_FILES_REFRESH_TOKEN, GLOBEX_PHOTOS_REFRESH_TOKEN, "
          "GLOBEX_OLD_FILES_REFRESH_TOKEN, GLOBEX_OLD_PHOTOS_REFRESH_TOKEN")
GLOBEX_TASK = {"spec_details": ["The upload job needs Globex credentials, and a person gives consent in the browser."]}
NAMES = {"spec_details": [f"It reads {KEY} and {OTHER}."]}
UMBRA_TASK = {"spec_details": ["The print job uses the live Umbra printer, and it needs an Umbra credential."]}


class Base(RunFixture):
    def setUp(self):
        clean = mock.patch.dict(os.environ)
        clean.start()
        self.addCleanup(clean.stop)
        for name in (KEY, OTHER, "UMBRA_API_KEY", *GLOBEX.split(", ")):
            os.environ.pop(name, None)

    def start(self, *results, level="high", more=(), **fields):
        """`results` is what each stage run returns, in order: (ok, detail)."""
        sup = self.make([{**task("a"), **fields}, *more], rigor=level, use_tmux=False)
        self.store.commit("run.phase", Changes().replace("run", "phase", "execute"), {})
        self.engine = Engine(self.store, None, sup)
        self.calls, self.results = [], list(results)

        def run_stage(doc, stage, level, worktree, findings):
            self.calls.append(stage.name)
            if stage.role == "implement":
                path = worktree / "src" / f"{doc['id']}.txt"
                path.parent.mkdir(exist_ok=True)
                path.write_text("finished code\n")
                sup._task_update(doc["id"], commit=wt.commit_all(worktree, "work") or wt.head(worktree, "HEAD"))
                sup.tracking.record_commit(doc["id"], wt.head(worktree, "HEAD"))
            return (*self.results.pop(0), "m")
        sup._run_stage = run_stage
        sup._run_registry_tests = lambda *a, **k: (True, [])
        sup._frontier_resolver_available = lambda: False
        return sup

    def doc(self, tid="a"):
        return self.store.read(f"/plan/tasks/{tid}")

    def record(self):
        """All that the run database holds: state, events and commands."""
        with self.store._lock if hasattr(self.store, "_lock") else mock.MagicMock():
            db = Path(self.store.path)
            return b"".join(p.read_bytes() for p in db.parent.glob(db.name + "*")).decode("utf-8", "replace")

    def requests(self, state="open"):
        return {r: q for r, q in (self.store.read("/requests") or {}).items() if q["status"] == state}

    def send(self, ctype, cid=None, **payload):
        self.count = getattr(self, "count", 0) + 1
        return self.engine.submit({"id": cid or f"cli-{self.count}", "type": ctype, "payload": payload})

    def refused(self, ctype, *words, **payload):
        with self.assertRaises(ProtocolError) as caught:
            self.send(ctype, **payload)
        for word in words:
            self.assertIn(word, caught.exception.message)

    def assert_parked(self, *names, attempts):
        doc = self.doc()
        self.assertEqual((doc["status"], doc["paused_by"], doc["attempts"]), ("paused", "needs-input", attempts))
        (request,) = self.requests().values()
        self.assertEqual((request["kind"], request["task"]), ("needs-input", "a"))
        for name in names:
            self.assertIn(name, request["body"] + request["details"])
        self.assertLess(len(request["body"].splitlines()), 4)
        return request


class ReceiptLine(Base):
    """Contract 1 and 2."""

    def test_the_implement_and_diagnosis_briefs_give_the_rule(self):
        for role, stage in (("implement", "implement"), ("review", "diagnosis")):
            text = briefs.render(task=task("a"), role=role, stage=stage, attempt=0, receipt=self_path())
            self.assertIn("NEEDS_HUMAN [<NAME or act>]: <what a person must do>", text)
        self.assertEqual(briefs.needs_human_lines(briefs.NEEDS_HUMAN_RULE), [])
        self.assertEqual(briefs.needs_human_lines(LINE, [KEY]), [KEY])

    def test_the_line_parks_the_task_after_one_attempt_and_keeps_the_commit(self):
        sup = self.start((False, LINE + "\nNEEDS_HUMAN [consent of the test account]: open the consent page"), **NAMES)
        sup._run_task("a")
        request = self.assert_parked(KEY, "consent: a person must do this", attempts=1)
        self.assertEqual(self.calls, ["implement"])
        self.assertIsNone(self.doc().get("diagnosis"))
        kept = self.doc()["commit"]
        self.assertEqual(wt.git(self.repo, "show", f"{kept}:src/a.txt").strip(), "finished code")
        self.assertIn(kept[:12], request["details"])
        self.assertEqual(self.doc()["needs_env"], [KEY])

    def test_a_line_that_asks_nothing_does_not_park(self):
        for text in (f'+    "{LINE}"', f"+{LINE}", f"> {LINE}", f'"{LINE}"', f"- {LINE}", f"    {LINE}", f"```\n{LINE}\n```",
                     f"The brief says: {LINE}"):
            self.assertEqual(briefs.needs_human_lines(text, [KEY]), [], text)
        sup = self.start()
        self.assertFalse(sup._input_case("a", rigor.stage("high", "implement"), True, LINE, "high"))     # a PASS receipt
        self.assertEqual((self.doc()["status"], self.requests()), ("ready", {}))

    VALUES = (SECRET, "correct horse battery", "hunter", "ABCD_EFGH_1234", "abc/def/ghij")

    def forms(self, value):
        return (f"NEEDS_HUMAN [{KEY}={value}]: set it", f"NEEDS_HUMAN [{KEY}: {value}]: set it", f"NEEDS_HUMAN [{value}]: x",
                f"NEEDS_HUMAN [{KEY}={value}\n{value}]: x", f"- NEEDS_HUMAN [{KEY}={value}]", f"NEEDS_HUMAN [{KEY}]: use {value}",
                f"NEEDS_HUMAN {KEY}={value}", f"needs_human {KEY}={value}", f"needs_human\n{value}", f"NEEDS_HUMAN [{KEY}]:\n{value}", f"NEEDS_HUMAN: {KEY}={value}", f"needs_human [{KEY}]: {value}",
                f"The key is {value}\nNEEDS_HUMAN [{KEY}]: x", f"```\nNEEDS_HUMAN [{KEY}]: {value}\n```", f"NEEDS_HUMAN [{KEY}={value},{value}]: x")

    def test_no_text_of_an_agent_that_asks_leaves_the_parser(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "r.txt"
        for value in self.VALUES:
            for bad in self.forms(value):
                for verdict in ("PASS", "FAIL"):
                    path.write_text(f"BRIEF a | abc1234 | {verdict}\nThe code is done.\n{bad}\n")
                    text = "\n".join(briefs.parse_receipt(path, [KEY]).findings)
                    self.assertNotIn(value, text, bad)
                    self.assertNotIn("The code is done.", text)
                    self.assertIn(str(path), text)

    def test_only_declared_names_and_fixed_acts_stay(self):
        for said, kept in ((KEY, KEY), (f"{KEY}={SECRET}", KEY), ("ABCD_EFGH_1234", "credential"), ("an Umbra API key", "credential"),
                           ("consent of the account", "consent"), ("attended run", "attended run"), ("legal approval", "other"),
                           (SECRET, "other")):
            self.assertEqual(briefs.needs_human_lines(f"NEEDS_HUMAN [{said}]: x", [KEY]), [kept], said)
        self.assertEqual(briefs.needs_human_lines(f"NEEDS_HUMAN [{KEY}, {OTHER} and consent]: x", [KEY, OTHER]), [KEY, OTHER, "consent"])

    def test_a_receipt_with_no_such_line_keeps_its_words(self):
        for text in ("The code is done.", "Edited tests/test_needs_human.py.", "Read needs_human.py.", "Called needs_human(x) and self.needs_human."):
            self.assertEqual(briefs.person_text(text, [], "r.txt"), text)

    def test_the_prose_of_a_pass_receipt_stays(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "r.txt"
        said = "Added the needs-human label and the needs-human state."
        for verdict, stays in (("PASS", True), ("FAIL", False)):
            path.write_text(f"BRIEF a | abc1234 | {verdict}\n{said}\n")
            self.assertEqual(briefs.parse_receipt(path, [KEY]).findings == [said], stays, verdict)
        self.assertNotEqual(briefs.person_text(said, (), "r.txt", own=False), said)      # it is no receipt of this task
        path.write_text(f"BRIEF a | abc1234 | PASS\nneeds-human: {KEY}={SECRET}\n")
        self.assertNotIn(SECRET, "".join(briefs.parse_receipt(path, [KEY]).findings))

    def test_no_value_of_a_line_reaches_the_record_of_the_run(self):
        sup = self.start(**NAMES)
        for value in self.VALUES:
            for bad in self.forms(value):
                sup._task_update("a", status="ready", paused_by=None, needs_input=None, needs_env=[], attempts=0, findings=[],
                                 resume_after=None)
                self.results = [(False, bad)] + [(False, "stop")] * 9
                sup._diagnosis_due = lambda *a: False
                sup._run_task("a")
                self.assertNotIn(value, str(sup.input_refusal("a")), bad)
        record = self.record()
        for value in self.VALUES:
            at = record.find(value)
            self.assertEqual(at, -1, ascii(record[max(0, at - 300):at + 60]))

    def agent(self, sup, receipt, name="implement"):
        """Run one real agent stage. The session writes only this receipt."""
        stage = rigor.DIAGNOSIS if name == "diagnosis" else rigor.stage("high", name)
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "r.txt"
        path.write_text(receipt)
        real = briefs.parse_receipt
        with mock.patch.object(briefs, "parse_receipt", lambda _p, *a: real(path, *a)):
            return sup._agent_stage({**self.doc(), "id": "a"}, stage, tree, [])

    def test_the_receipt_of_another_task_asks_nothing(self):                    # mutant N3
        sup = self.start(**NAMES)
        sup.tracking.record_commit = lambda *a: None            # no scheduler registered the task here
        for owner, parked in (("b", False), ("a", True)):
            with self.subTest(owner=owner):
                ok, detail, _ = self.agent(sup, f"BRIEF {owner} | abc1234 | FAIL\n{LINE}\n")
                self.assertFalse(ok)
                self.assertEqual(sup._input_case("a", rigor.stage("high", "implement"), ok, detail, "high"), parked)

    def test_an_agent_with_no_receipt_that_asks_for_a_person_leaves_no_words(self):
        sup = self.start(**NAMES)
        sup.tracking.record_commit = lambda *a: None
        run = sup.run_session

        def ended(*a, **k):
            session = run(*a, **k)
            session.status["final_text"] = f"{LINE}\nThe value is {SECRET}"
            return session
        sup.run_session = ended
        _, detail, _ = self.agent(sup, "no valid first line\n")
        self.assertIn("The agent asks for a person", detail)
        self.assertNotIn(SECRET, detail)

    def test_an_agent_can_name_a_variable_of_a_service(self):
        sup = self.start(services=["k"])
        sup.services_config = HostFindsIt.config(k={"env": (("SERVICE_ONLY_KEY", "x"),)})
        sup.tracking.record_commit = lambda *a: None
        ok, detail, _ = self.agent(sup, "BRIEF a | abc1234 | FAIL\nNEEDS_HUMAN [SERVICE_ONLY_KEY]: set it\n")
        self.assertIn("NEEDS_HUMAN [SERVICE_ONLY_KEY]", detail)
        self.assertTrue(sup._input_case("a", rigor.stage("high", "implement"), ok, detail, "high"))
        self.assertEqual(self.doc()["needs_env"], ["SERVICE_ONLY_KEY"])         # not only an act "credential"

    def test_a_review_that_writes_the_line_does_not_park(self):
        sup = self.start(**NAMES)
        for stage in rigor.pipeline("high"):
            if stage.role not in ("implement", "acceptance"):
                self.assertFalse(sup._input_case("a", stage, False, LINE, "high"), stage.name)
        self.assertEqual((self.doc()["status"], self.requests()), ("ready", {}))

    def test_a_pause_that_arrives_during_the_attempt_stays_after_the_answer(self):
        sup = self.start(**NAMES)
        self.send("task.pause", task="a", sender="agent6", reason="later")
        self.assertTrue(sup._input_case("a", rigor.stage("high", "implement"), False, LINE, "high"))
        (rid,) = self.requests()
        self.send("request.answer", request=rid, answer="done", confirmed_by="main", card="card-9")
        self.assertEqual((self.status("a"), self.doc()["paused_by"], self.doc()["pause_record"]["sender"]), ("paused", "user", "agent6"))

    def test_a_diagnosis_with_the_line_parks_and_asks_one_time(self):
        sup = self.start(**NAMES)
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        sup._agent_stage = lambda *a, **k: (False, "ACTION: ask\n" + LINE, "m")
        sup._task_update("a", diagnosis={"due": True, "count": 0, "reason": "x"})
        sup._diagnose("a", {**self.doc(), "id": "a"}, tree)
        self.assert_parked(KEY, attempts=0)
        self.assertFalse(self.doc()["diagnosis"]["due"])

    def test_a_diagnosis_that_passes_does_not_park(self):                       # mutant N1
        sup = self.start(**NAMES)
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        sup._agent_stage = lambda *a, **k: (True, "ACTION: fix\nGUIDANCE: x\n" + LINE, "m")
        sup._task_update("a", diagnosis={"due": True, "count": 0, "reason": "x"})
        sup._diagnose("a", {**self.doc(), "id": "a"}, tree)
        self.assertNotEqual(self.doc().get("paused_by"), "needs-input")
        self.assertNotIn("needs-input", [q["kind"] for q in self.requests().values()])


def self_path():
    return Path("/run/receipt.txt")


class HostFindsIt(Base):
    """Contract 3, narrowed on 2026-12-31: the words of an agent prove nothing, so only the command itself counts."""

    TASK = {"spec_details": ["The print job uses the live Umbra printer, and it needs an Umbra credential, UMBRA_API_KEY."]}
    SAID = "exit 1\nLIVE_PRINT is on but UMBRA_API_KEY is absent; the print job ends here."

    def test_the_command_names_an_absent_credential_of_the_task(self):
        self.assertEqual(briefs.absent_credentials(self.SAID, self.TASK), ["UMBRA_API_KEY"])
        names = GLOBEX.split(", ")
        said = f"exit 1\nLIVE_UPLOAD is on but credentials are absent: {GLOBEX}. The upload job ends here."
        self.assertEqual(briefs.absent_credentials(said, {"needs_env": names}), names)

    def test_a_name_that_the_task_does_not_give_does_not_count(self):
        self.assertEqual(briefs.absent_credentials(self.SAID, UMBRA_TASK), [])
        for typo in ("UMBR_API_KEY", "UMRBA_API_KEY", "UMBRA_API_KEYS"):
            self.assertEqual(briefs.absent_credentials(f"exit 1\n{typo} is absent", self.TASK), [], typo)

    def test_a_unit_test_a_diff_a_log_and_a_quote_do_not_count(self):
        initech = {"spec_details": ["Reads `INITECH_CLIENT_ID` and `INITECH_CLIENT_SECRET` from its settings."]}
        for text in ("exit 1\n  \u25cf InitechClient \u203a starts\n\nINITECH_CLIENT_ID is required before InitechClient can start",
                     "exit 1\n    Error: INITECH_CLIENT_ID is required before InitechClient can start",
                     "exit 1\nE       AssertionError: INITECH_CLIENT_ID is required",
                     "exit 1\nFAILED tests/test_initech.py::test_start\nINITECH_CLIENT_ID is required",
                     "exit 1\n+  throw new Error('INITECH_CLIENT_ID is required');",
                     "exit 1\ndiff --git a/x b/x\nINITECH_CLIENT_ID is required",
                     "exit 1\n> INITECH_CLIENT_ID is required",
                     "exit 1\nprinter: WARN [Initech] INITECH_CLIENT_ID is missing",          # kills the mutant with no noise test
                     "exit 1\nassert that INITECH_CLIENT_ID is required",
                     "exit 1\nLast warnings of the test servers:\nprinter: ERROR INITECH_CLIENT_ID is missing\nExpected 1",
                     "exit 1\nINITECH_CLIENT_ID is optional; INITECH_CLIENT_SECRET is missing, so it falls back"):
            self.assertEqual(briefs.absent_credentials(text, {**initech, "needs_env": ["INITECH_CLIENT_ID"]}), [], text)

    def test_normal_failures_of_the_runs_do_not_count(self):
        for text in (
                "- **Missing services:** The check ends with \"storage address and credentials (JBI_SVC_STORE_URI, "
                "DEMO_STORE_USER, DEMO_STORE_PASSWORD) are required\".",
                "- DONE [LOW] No test prints on paper, because `HOOLI_API_KEY` is not set here.",
                "4. HIGH new check: a guest account must stay open with a missing `HOOLI_API_KEY`",
                "- The pager reads `PAGER_ACCESS_TOKEN`. If it is missing, the alarm falls back to a bell.",
                "[Nest] 7 - WARN [PagerService] state=off | PAGER_PRIVATE_KEY not configured"):
            with self.subTest(text=text[:40]):
                named = {"needs_env": ["HOOLI_API_KEY", "PAGER_ACCESS_TOKEN", "DEMO_STORE_PASSWORD"]}
                self.assertEqual(briefs.absent_credentials(text, named), [])

    def test_the_code_or_a_test_of_the_task_never_parks(self):
        named = {"needs_env": ["INITECH_CLIENT_ID", "INITECH_REFRESH_TOKEN"]}
        reasons = ("INITECH_CLIENT_ID is required", "401 unauthorized from upstream", "invalid_grant", "getaddrinfo ENOTFOUND api.initech.test")
        reports = {"nest": "Error: {}\n    at InitechClient.start (/app/src/initech.ts:14:11)",
                   "node": "{}\n    at new InitechClient (src/initech.ts:10:5)", "node crash": "{}\n\nNode.js v22.1.0",
                   "config error": "ConfigError: {}", "http": "HttpException [401]: {}", "uncaught": "Uncaught Error: {}",
                   "node --test": "\u2716 starts (1.2ms)\n{}\n\u2139 tests 1", "tap": "not ok 1 - starts\n{}",
                   "mocha": "  0 passing (3ms)\n  1 failing\n\n  1) Initech\n       starts:\n{}",
                   "jest": "  \u25cf Initech \u203a starts\n\n{}", "jest end": "{}\nTests:       1 failed, 1 total", "vitest": "FAIL src/initech.spec.ts\n{}",
                   "pytest": "FAILED tests/test_initech.py::test_start\n{}", "pytest end": "{}\n1 failed in 0.2s",
                   "python": "Traceback (most recent call last):\n{}", "go": "--- FAIL: TestInitech\n{}"}
        for runner, report in reports.items():
            for reason in reasons:
                text = "exit 1\n" + report.format(reason)
                self.assertEqual(briefs.absent_credentials(text, named), [], (runner, reason))
        for command in ("yarn jest x", "npx mocha", "node --test", "python -m pytest", "npm run test:e2e", "yarn --cwd a test", "go test ./..."):
            for reason in reasons:
                self.assertEqual(briefs.absent_credentials(f"exit 1\n{reason}", {**named, "acceptance": command}), [], command)
        self.assertEqual(briefs.absent_credentials("exit 1\nINITECH_CLIENT_ID is required", {**named, "acceptance": "./scripts/live.sh"}),
                         ["INITECH_CLIENT_ID"])

    def test_a_name_that_no_sentence_calls_a_real_credential_does_not_count(self):
        minio = {"spec_details": ["Reads `MINIO_SECRET_KEY` from the local MinIO service."]}
        self.assertEqual(briefs.absent_credentials("exit 1\nMINIO_SECRET_KEY is required to connect to MinIO", minio), [])

    @staticmethod
    def config(**specs):
        return services.ServicesConfig({n: services.ServiceSpec(name=n, kind="container", image="x", port=7000 + i, **fields)
                                        for i, (n, fields) in enumerate(specs.items())})

    def test_only_a_service_that_gives_the_value_to_acceptance_supplies_it(self):
        exports, sets = {"export": (("UMBRA_API_KEY", "x"),)}, {"env": (("UMBRA_API_KEY", "x"),)}
        change = {"k": {"env": {"UMBRA_API_KEY": "x"}}}
        sup = self.start(**self.TASK)
        for label, spec, listed, override, supplied in (
                ("exported by a service of the task", exports, ["k"], {}, True), ("exported by a dependency", exports, ["j"], {}, True),
                ("exported by another service", exports, [], {}, False), ("env of the service only", sets, ["k"], {}, False),
                ("override of the task", {}, ["k"], {"task": change}, False), ("override of the run", {}, ["k"], {"run": change}, False)):
            with self.subTest(label):
                sup._task_update("a", status="ready", paused_by=None, needs_input=None, needs_env=[])
                sup.services_config = self.config(k=spec, j={"depends_on": ("k",)})
                sup._task_update("a", services=listed, service_overrides=override.get("task"))
                self.store.commit("run.config", Changes().set("config", "service_overrides", override.get("run") or {}), {})
                self.assertEqual(sup._input_case("a", rigor.stage("high", "acceptance"), False, self.SAID, "high"), not supplied)

    def test_two_failures_at_different_stages_do_not_ask(self):                 # mutant N2
        sup = self.start((False, "alpha broke"), (True, "ok"), (False, "exit 1\nbravo broke"), (False, "carbon broke"), **GLOBEX_TASK)
        sup._diagnosis_due = lambda *a: False
        with mock.patch.object(supervisor, "_compute_stage_stall", return_value=2):
            sup._run_task("a")
        self.assertEqual(self.calls[:4], ["implement", "implement", "acceptance", "implement"])

    def test_after_the_answer_of_main_two_failures_do_not_ask_again(self):
        sup = self.start(needs_env=[KEY], **GLOBEX_TASK)
        for confirmed, asks in (([KEY], False), ([supervisor.ATTENDED_ACT], False), (["consent"], True)):
            sup._task_update("a", input_confirmed=confirmed)
            self.assertEqual(sup._ask_for_unnamed_credential("a", "implement"), asks, confirmed)

    def test_the_acceptance_output_parks_after_one_attempt(self):
        sup = self.start((True, "ok"), (False, self.SAID), **self.TASK)
        sup._run_task("a")
        self.assert_parked("UMBRA_API_KEY", attempts=1)
        self.assertEqual(self.calls, ["implement", "acceptance"])

    def test_the_words_of_an_agent_do_not_park_after_one_attempt(self):
        sup = self.start(**self.TASK)
        said = "The command exited 1 because UMBRA_API_KEY is absent."
        self.assertFalse(sup._input_case("a", rigor.stage("high", "implement"), False, said, "high"))

    def test_two_failures_with_no_progress_ask_in_place_of_a_third_attempt(self):
        # Two replies in other words. No rule for the words sees them.
        sup = self.start((False, "The upload did not start on this machine."), (False, "I stopped: this machine has no values for the upload."),
                         **GLOBEX_TASK)
        sup._run_task("a")
        self.assertEqual(self.calls, ["implement", "implement"])
        self.assert_parked(supervisor.UNKNOWN_ACT, "failed two times at implement", attempts=2)
        (rid,) = self.requests()
        self.send("request.answer", request=rid, answer="done", confirmed_by="main", card="card-9")
        self.assertEqual(self.status("a"), "ready")
        self.assertFalse(sup._ask_for_unnamed_credential("a", "implement"))        # it asks one time

    def test_a_task_that_needs_no_real_credential_gets_its_third_attempt(self):
        for text in ("This test needs no real credentials.", "It never needs a credential.", "It needs a mock credential.", "Build it."):
            self.assertFalse(briefs.needs_real_credential({"spec_details": [text]}), text)
        sup = self.start(*[(False, f"{w} broke") for w in ("alpha", "bravo", "carbon")])
        sup._diagnosis_due = lambda *a: False
        sup._run_task("a")
        self.assertEqual(self.calls, ["implement"] * 3)

class ParkFirst(Base):
    """Contract 4 and 5."""

    def test_needs_env_parks_with_one_request_and_no_attempt(self):
        sup = self.start(needs_env=[KEY, OTHER])
        for _ in range(3):
            sup._reconcile_needs_env(self.store.read("/plan"))
        self.assert_parked(KEY, OTHER, attempts=0)
        self.assertEqual(self.calls, [])

    def test_a_live_task_gets_needs_env_and_the_scheduler_parks_it(self):
        sup = self.start()
        self.send("task.amend", task="a", needs_env=[KEY], reason="card card-9")
        sup._admit()
        self.assert_parked(KEY, attempts=0)
        self.assertEqual(self.doc()["amendments"][0]["after"], {"needs_env": [KEY]})
        self.assertFalse(sup._running)

    def test_a_pasted_value_is_refused_and_not_repeated(self):
        self.start()
        with self.assertRaises(ProtocolError) as caught:
            self.send("task.amend", task="a", needs_env=[f"{KEY}={SECRET}"], reason="r")
        self.assertNotIn(SECRET, str(caught.exception.body()))

    def test_a_name_with_a_final_newline_is_refused(self):
        self.start()
        self.refused("task.amend", "names of environment variables", task="a", needs_env=[KEY + "\n"], reason="r")
        for field, value in (("card", "card-9\n"), ("confirmed_by", "main\n")):
            with self.subTest(field), self.assertRaises(ProtocolError):
                self.engine._proof({"confirmed_by": "main", "card": "card-9", field: value})

    def test_an_attended_task_parks_before_attempt_one(self):
        words = "Main runs this task attended (manual, page 4)."
        sup = self.start(spec_details=[words])
        sup._admit()
        self.assert_parked(words, attempts=0)
        for loose in ("The printer test stays on the attended list of the office.",
                      "No service of the list starts the scanner (manual, page 7).", "A human reads the page.",
                      "It is no longer true that Main runs this task attended.", "Never assume that Main runs this task attended.",
                      "Unlike task b, where Main runs this task attended, this task is automatic.",
                      "Main runs this task attended only if CI is down.", 'The text is "Main runs this task attended."',
                      "`Main runs this task attended`", "'Main runs this task attended.'"):
            self.assertIsNone(briefs.attended_sentence({"spec_details": [loose]}))

    def test_a_task_that_waits_for_another_task_does_not_ask_yet(self):
        sup = self.start(needs_env=[KEY], deps=["b"], more=[task("b")])
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual((self.doc()["status"], self.requests()), ("blocked", {}))


class NothingReleasesIt(Base):
    """Founder rule (a): only the input releases the task."""

    def parked(self, **fields):
        sup = self.start(**{"needs_env": [KEY], **fields})
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.rid = next(iter(self.requests()))
        return sup

    def test_each_command_is_refused_and_names_what_is_missing(self):
        sup = self.parked()
        self.refused("task.retry", KEY, "main runs outside JBI", task="a")
        self.refused("task.resume", KEY, task="a")
        for answer in ("retry", "resume", "guidance: try again", "pause"):
            self.refused("request.answer", KEY, request=self.rid, answer=answer, confirmed_by="main", card="card-9")
        for proof in ({}, {"confirmed_by": "main"}, {"founder_words": "go"}):
            self.refused("request.answer", KEY, request=self.rid, answer="done", **proof)
        for action in ("retry", "resume"):
            with self.assertRaises(ProtocolError):
                sup.control("a", action)
        self.assert_parked(KEY, attempts=0)

    def test_an_amend_cannot_drop_an_open_input(self):
        sup = self.parked(spec_details=["Main runs this task attended."])
        os.environ[OTHER] = SECRET
        for change in ({"needs_env": []}, {"needs_env": [OTHER]}, {"spec_details": ["Build it."]}):
            self.refused("task.amend", "drops it", task="a", reason="r", **change)
            self.refused("task.amend", "drops it", task="a", reason="r", confirmed_by="agent6", **change)
        self.send("task.amend", task="a", reason="r", needs_env=[KEY, "THIRD_API_KEY"])      # more names need no confirmation
        self.send("task.amend", task="a", reason="r", needs_env=[], spec_details=["Build it."], confirmed_by="main", card="card-9")
        self.assertEqual(self.doc()["amendments"][-1]["confirmation"]["card"], "card-9")
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual(self.status("a"), "ready")

    STATES = {"blocked": {"status": "blocked"}, "ready": {"status": "ready"}, "running": {"status": "running"},
              "verifying": {"status": "verifying"}, "awaiting review": {"status": "awaiting_review"},
              "paused by user": {"status": "paused", "paused_by": "user"},
              "parked by an older version": {"status": "paused", "paused_by": "needs-input"}}

    def test_an_amend_in_each_status_needs_the_confirmation(self):
        attended = "Main runs this task attended."
        sup = self.start(needs_env=[KEY, OTHER], spec_details=[attended])
        for label, state in self.STATES.items():
            with self.subTest(label):
                sup._task_update("a", **{"paused_by": None, "needs_input": None, "hold": None, "needs_env": [KEY, OTHER], "spec_details": [attended], **state})
                for change, name in (({"needs_env": []}, KEY), ({"needs_env": [KEY]}, OTHER), ({"spec_details": ["Build it."]}, "attended run")):
                    self.refused("task.amend", name, "drops it", task="a", reason="r", **change)
                    self.refused("task.amend", name, "drops it", task="a", reason="r", confirmed_by="main", **change)
                self.assertEqual((self.doc()["needs_env"], self.doc()["spec_details"]), ([KEY, OTHER], [attended]))
                self.send("task.amend", task="a", reason="r", needs_env=[OTHER, KEY], spec_details=["More.", attended], goal="g", acceptance="true")
                self.send("task.amend", task="a", reason="r", needs_env=[], spec_details=["Build it."], confirmed_by="main", card="card-9")
                self.assertEqual(self.doc()["amendments"][-1]["confirmation"]["card"], "card-9")

    def test_an_amend_after_the_confirmation_or_the_end_of_the_task_is_free(self):
        sup = self.start(needs_env=[KEY])
        for state in ({"status": "ready", "input_confirmed": [KEY]}, {"status": "merged"}):
            sup._task_update("a", **{"needs_env": [KEY], "input_confirmed": [], **state})
            self.send("task.amend", task="a", reason="r", needs_env=[])
            self.assertEqual(self.doc()["needs_env"], [])
        sup._task_update("a", status="ready", needs_env=[KEY, OTHER], input_confirmed=[KEY])
        self.refused("task.amend", OTHER, "drops it", task="a", reason="r", needs_env=[])       # one of two is confirmed

    def test_a_skip_and_an_amend_and_a_retry_do_not_start_the_task(self):
        for parked in (False, True):
            with self.subTest(parked):
                sup = self.start(needs_env=[KEY]) if not parked else sup
                if parked:
                    sup._task_update("a", status="ready", needs_env=[KEY], input_confirmed=[])
                    self.assertFalse(sup._needs_env_preflight("a", self.doc()))
                self.send("task.skip", task="a")                            # a plain skip is free
                self.assertEqual(self.status("a"), "skipped")
                self.refused("task.amend", KEY, "drops it", task="a", reason="r", needs_env=[])
                self.send("task.amend", task="a", reason="r", needs_env=[KEY, OTHER])      # it keeps the name
                try:
                    self.send("task.retry", task="a")
                except ProtocolError as error:
                    self.assertIn(KEY, str(error))
                self.assertFalse(sup._needs_env_preflight("a", self.doc()))
                self.assertEqual(self.doc()["needs_env"], [KEY, OTHER])
                self.assertNotIn(self.status("a"), ("ready", "running"))

    def test_a_skipped_task_starts_after_a_confirmed_amend(self):
        self.start(needs_env=[KEY])
        self.send("task.skip", task="a")
        self.send("task.amend", task="a", reason="r", needs_env=[], confirmed_by="main", card="card-9")
        self.send("task.retry", task="a")
        self.assertEqual(self.status("a"), "ready")

    def test_a_pause_of_a_parked_task_keeps_the_park(self):
        sup = self.start(needs_env=[KEY])
        for needs_input in (None, {"acts": [], "since": "x"}):              # None: an older version parked it
            with self.subTest(needs_input):
                sup._task_update("a", input_confirmed=[], status="paused", paused_by="needs-input", hold=f"needs env: {KEY}", needs_input=needs_input)
                self.send("task.pause", task="a", sender="agent6", reason="later")
                for command in ("task.resume", "task.retry"):
                    self.refused(command, KEY, task="a")
                self.refused("task.amend", "drops it", task="a", reason="r", needs_env=[])
                (rid,) = self.requests()                                    # a person can still answer
                self.send("request.answer", request=rid, answer="done", confirmed_by="main", card="card-9")
                self.assertEqual((self.status("a"), self.doc()["paused_by"]), ("paused", "user"))
                self.send("task.resume", task="a")
                self.assertEqual(self.status("a"), "ready")

    def test_a_pause_keeps_an_act_that_the_agent_asked_for(self):
        sup = self.start((False, "NEEDS_HUMAN [consent]: open the page"))
        sup._run_task("a")
        self.send("task.pause", task="a", sender="agent6")
        self.refused("task.resume", "consent", task="a")

    def test_a_pause_of_a_task_that_is_not_parked_opens_no_request(self):
        self.start(needs_env=[KEY])
        self.send("task.pause", task="a")
        self.assertEqual((self.requests(), self.doc().get("needs_input")), ({}, None))

    def test_resume_all_does_not_stop_at_a_parked_task_with_an_ordered_pause(self):      # mutant M8
        sup = self.parked(more=[task("b")])
        for tid in "ab":
            self.send("task.pause", task=tid, sender="agent6")
        self.send("run.resume", include_user=True)
        self.assertEqual((self.status("a"), self.status("b")), ("paused", "ready"))

    def test_a_merged_task_of_another_run_does_not_release_it(self):                     # mutant M9
        sup = self.parked()
        sup._task_update("a", hold=f"needs input: {KEY}, B")            # the parser reads "B" as a task
        sup._peer_monitor = SimpleNamespace(snapshot=lambda: SimpleNamespace(merged_ids={"B"}))
        sup._reconcile_peer_holds(self.store.read("/plan"))
        self.assert_parked(KEY, attempts=0)

    def test_a_result_that_a_guard_refused_does_not_park(self):                          # mutant M10
        sup = self.start(*[(False, LINE)] * 9, **NAMES)
        sup._diagnosis_due = lambda *a: False
        real = sup._run_stage

        def run(doc, *rest):
            sup._guard_failed.add(doc["id"])
            return real(doc, *rest)
        sup._run_stage = run
        sup._run_task("a")
        self.assertGreater(len(self.calls), 1)
        self.assertNotIn("needs-input", [q["kind"] for q in self.requests().values()])

    def test_no_service_setting_releases_it(self):
        sup = self.parked(services=["mongo"])
        sup.services_config = HostFindsIt.config(mongo={}, live={"export": ((KEY, "x"),)})
        self.send("run.configure", service_overrides={"mongo": {"depends_on": ["live"]}})
        self.assertIn(KEY, sup._service_names("a")[0])          # a setting of the run adds the service
        self.send("task.override", task="a", services=["mongo", "live"])
        self.assertIn(KEY, sup._service_names("a")[0])
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.refused("task.retry", KEY, task="a")
        self.assert_parked(KEY, attempts=0)

    def test_a_variable_of_the_host_releases_nothing(self):                     # design decision of main, 2026-12-31
        os.environ[KEY] = SECRET
        sup = self.parked()
        for _ in range(3):
            sup._reconcile_needs_env(self.store.read("/plan"))
            sup._admit()
        self.refused("task.retry", KEY, task="a")
        self.refused("task.resume", KEY, task="a")
        self.assert_parked(KEY, attempts=0)
        self.assertEqual((self.calls, sup._running), ([], {}))

    def test_an_amend_during_a_stage_stops_the_next_stage(self):
        sup = self.start((True, "ok"), (True, "ok"), (False, "the review ran"))
        real = sup._run_stage

        def run(doc, stage, *rest):
            result = real(doc, stage, *rest)
            if stage.role == "acceptance":
                self.send("task.amend", task="a", needs_env=[KEY], reason="r")
            return result
        sup._run_stage = run
        sup._run_task("a")
        self.assertEqual(self.calls, ["implement", "acceptance"])
        self.assert_parked(KEY, attempts=0)
        self.assertEqual(self.doc()["resume_after"], "acceptance")

    def test_an_amend_of_a_task_that_waits_for_a_new_spec_does_not_start_it(self):
        sup = self.parked()
        sup._task_update("a", waits_for="change spec")
        self.send("task.amend", task="a", goal="a smaller goal", reason="r")
        self.assert_parked(KEY, attempts=0)

    def test_a_record_of_an_older_version_is_refused_too(self):
        sup = self.start(needs_env=[KEY])
        for hold in (f"needs env: {KEY}", None):
            sup._task_update("a", status="paused", paused_by="needs-input", hold=hold, needs_input=None)
            self.refused("task.retry", KEY, task="a")
            cli.prepare_resume(self.store, offline=True)
            sup._admit()
            self.assert_parked(KEY, attempts=0)

    def test_the_park_releases_the_lease_and_the_services(self):
        sup = self.start((False, LINE), **NAMES)
        ended = []
        sup._end_idle_task_services = ended.append
        sup._run_task("a")
        self.assertIn("a", ended)
        self.assertEqual([r for r in sup.tracking.fleet()["leases"] if r["task_id"] == "a" and r["released_at"] is None], [])

    def test_resume_all_skips_it_and_resumes_the_others(self):
        sup = self.parked(more=[task("b")])
        sup.control("b", "pause")
        self.send("run.resume", include_user=True)
        self.assertEqual((self.status("a"), self.status("b")), ("paused", "ready"))
        self.assertEqual(self.calls, [])
        self.assertEqual(sup.input_refusal("b"), None)

    def test_a_restart_keeps_it_parked_with_its_request(self):
        sup = self.parked()
        cli.prepare_resume(self.store, offline=True)
        sup._close_stale_requests(None, "start sweep")
        sup._diagnose_open_requests()
        sup._admit()
        self.assert_parked(KEY, attempts=0)
        self.assertEqual(list(self.requests()), [self.rid])
        self.assertFalse(sup._running)

    def test_an_ordered_pause_of_a_parked_task_stays_after_the_answer(self):
        sup = self.parked()
        self.send("task.pause", task="a", sender="agent6", reason="later")
        self.send("request.answer", request=self.rid, answer="done", confirmed_by="main", card="card-9")
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual((self.status("a"), self.doc()["pause_record"]["sender"]), ("paused", "agent6"))

    def test_the_other_tasks_continue(self):                                    # founder rule (e)
        sup = self.parked(more=[task("b"), {**task("c"), "deps": ["a"]}])
        started = []
        sup._run_task = started.append
        sup._admit()
        self.assertTrue(supervisor and started == ["b"], started)
        self.assertEqual((self.status("a"), self.status("c")), ("paused", "blocked"))


class Release(Base):
    """Contract 7 and founder rules (c) and (d). Main replaced rule (b) on 2026-12-31: only an answer releases."""

    def test_the_answer_releases_the_task_and_it_continues_from_the_kept_commit(self):
        sup = self.start((False, LINE), (False, "exit 1\nExpected 1, received 2"), **NAMES)
        sup._run_task("a")
        kept, (rid,) = self.doc()["commit"], self.requests()
        self.send("task.amend", task="a", acceptance="true", reason="the live run passed")
        self.assertEqual(self.status("a"), "paused")
        self.send("request.answer", request=rid, answer="done", confirmed_by="main", card="card-9")
        self.assertEqual((self.status("a"), self.doc()["commit"], self.requests()), ("ready", kept, {}))
        self.assertEqual((self.store.read(f"/requests/{rid}/status"), self.doc()["needs_env"]), ("answered", [KEY]))
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual(self.status("a"), "ready")                     # the name stays in the list and does not park it again
        seen = []
        real = sup._run_stage

        def stop(doc, stage, *rest):
            seen.append((stage.name, wt.head(rest[1], "HEAD")))
            sup.control("a", "pause")
            return real(doc, stage, *rest)
        sup._run_stage = stop
        sup._run_task("a")
        self.assertEqual(seen, [("acceptance", kept)])

    def test_no_command_gets_a_value_of_the_host(self):
        os.environ.update({KEY: SECRET, OTHER: "another-secret-value"})
        seen = []

        def run(argv, *, env, **kw):
            seen.append(env)
            return CompletedResult(1, "Expected 1, received 2")
        sup = self.start(needs_env=[KEY])
        tree = wt.create_worktree(self.repo, "a", "main", sup.run_dir / "worktrees")
        with mock.patch.object(supervisor, "run_command", run):
            for doc in ({**self.doc(), "id": "a"}, {**self.doc(), "id": "a", "needs_env": []}):
                self.assertEqual(sup._run_acceptance_command(doc, tree), (False, "exit 1\nExpected 1, received 2"))
        self.assertEqual(seen[0], seen[1])                              # `needs_env` changes nothing in the command
        self.assertFalse({KEY, OTHER} & set(seen[0]))
        text = briefs.render(task=self.doc(), role="implement", stage="implement", attempt=0, receipt=self_path())
        self.assertIn(f"outside JBI: {KEY}. No command of this task gets them", text)
        self.assertNotIn(SECRET, text)

    def test_a_confirmed_name_that_is_asked_again_parks_again_after_one_attempt(self):       # founder rule (d)
        sup = self.start(needs_env=[KEY])
        for results, calls in (([(False, LINE)], ["implement"]), ([(True, "ok"), (False, f"exit 1\n{KEY} is required")], ["implement", "acceptance"])):
            with self.subTest(calls):
                sup._task_update("a", status="ready", paused_by=None, needs_input=None, attempts=0, findings=[], resume_after=None,
                                 input_confirmed=[KEY])
                self.calls.clear()
                self.results = results
                sup._run_task("a")
                self.assert_parked(KEY, attempts=1)
                self.assertEqual((self.calls, self.doc()["input_confirmed"]), (calls, []))

    def test_a_name_from_an_agent_parks_also_when_the_host_has_the_value(self):
        os.environ[OTHER] = SECRET
        sup = self.start((False, f"NEEDS_HUMAN [{OTHER}]: give it"), **NAMES)
        sup._run_task("a")
        self.assert_parked(OTHER, attempts=1)
        self.assertEqual(self.doc()["needs_env"], [OTHER])

    def test_an_act_needs_a_record_of_who_confirmed_it(self):
        sup = self.start((False, "NEEDS_HUMAN [consent of the test account]: open the consent page"))
        sup._run_task("a")
        (rid,) = self.requests()
        self.refused("request.answer", "consent", request=rid, answer="done", sender="agent")
        self.refused("request.answer", "consent", request=rid, answer="done", confirmed_by="main")
        self.refused("request.answer", "consent", request=rid, answer="done", founder_words="I did it")
        self.refused("request.answer", "card", request=rid, answer="done", confirmed_by="main", card="yes")
        self.refused("task.retry", "consent", task="a")
        for answer in ("pause", "retry", "guidance: go", "resume", "yes", "Done?"):
            self.refused("request.answer", "consent", request=rid, answer=answer, confirmed_by="main", founder_words="do not run")
            self.refused("request.answer", "consent", request=rid, answer=answer, confirmed_by="main", card="card-9")
        self.assertEqual(self.status("a"), "paused")
        self.send("request.answer", request=rid, answer="done", confirmed_by="main", founder_words=f"I gave it {SECRET}")
        self.assertNotIn(SECRET, self.record())
        self.assertEqual((self.status("a"), self.requests()), ("ready", {}))
        record = self.store.read(f"/requests/{rid}/confirmation")
        self.assertEqual((record["by"], record["words_given"], record["sender"]), ("main", True, "cli"))
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual(self.status("a"), "ready")

    def test_a_board_card_confirms_an_attended_task(self):
        sup = self.start(spec_details=["Main runs this task attended."])
        sup._reconcile_needs_env(self.store.read("/plan"))
        (rid,) = self.requests()
        self.send("request.answer", request=rid, answer="done", confirmed_by="main", card="card-12")
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual((self.status("a"), self.requests()), ("ready", {}))

    def test_the_request_says_what_the_founder_provides_and_what_main_does(self):
        sup = self.start(needs_env=[KEY], spec_details=["Main runs this task attended."])
        sup._reconcile_needs_env(self.store.read("/plan"))
        request = self.assert_parked(KEY, attempts=0)
        self.assertEqual(request["body"], f"Prepare for main: {KEY}.\nMain runs the live case outside JBI. Confirm below after it passes.")
        self.assertIn("gives no credential value to a command", request["details"])
        self.assertIn(f"The founder provides: {KEY}. Main runs the live case", request["details"])
        for gone in ("environment of the JBI service", "restart", "by itself", "rejected", "grant"):
            self.assertNotIn(gone, request["body"] + request["details"])

    def test_the_request_shows_what_the_specification_asks_a_person_for(self):
        sup = self.start(spec_details=["The upload job needs Globex credentials, and a person gives consent in the browser. Main runs this task attended (manual, page 4).",
                                       "The upload job ends at once if LIVE_UPLOAD is on while one credential is absent."])
        sup._reconcile_needs_env(self.store.read("/plan"))
        request = self.assert_parked("- The upload job needs Globex credentials, and a person gives consent in the browser.", attempts=0)
        self.assertEqual(request["body"].splitlines()[:2], ["Prepare for main: Globex credentials.", "Do the consent step when main asks for it."])
        self.assertIn("The founder provides: what these sentences of the specification name.", request["details"])
        self.assertNotIn("LIVE_UPLOAD", request["details"])

    def test_each_kind_of_input_gets_its_own_short_steps(self):
        sup = self.start()
        for asked, first in (("consent", "Do the consent step."), ("other", "Do this: other. Details names the receipt."),
                             ("credential", "Prepare for main: the credential that the receipt names."),
                             (f"{KEY}, {OTHER}, UMBRA_API_KEY, GLOBEX_CLIENT_ID", "Prepare for main: the 4 variables in Details.")):
            with self.subTest(asked):
                sup._task_update("a", status="ready", paused_by=None, needs_input=None, needs_env=[], attempts=0, goal=asked)
                sup._input_case("a", rigor.stage("high", "implement"), False, f"NEEDS_HUMAN [{asked}]: x", "high")
                self.assertEqual(self.assert_parked(attempts=1)["body"].splitlines()[0], first)


LIVE = "9046bcc68815ce06b4003cce2070946a4fc1162b"
ROOT = Path(__file__).resolve().parent.parent
OLD_START = """
import sys
from pathlib import Path
from jbi import cli, supervisor
from jbi.store import Store
db, repo = Path(sys.argv[1]), Path(sys.argv[2])
assert Path(cli.__file__).is_relative_to(Path.cwd()), cli.__file__
store = Store(db)
cli.prepare_resume(store, offline=True)
sup = supervisor.Supervisor(store, repo, db.parent, use_tmux=False)
started = []
sup._run_task = started.append
sup._diagnose_open_requests()
for _ in range(3):
    sup._reconcile_needs_env(store.read("/plan"))
    sup._admit()
print("started", started, {t: d["status"] for t, d in store.read("/plan/tasks").items()})
"""


@unittest.skipIf(subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", LIVE], capture_output=True).returncode,
                 "the commit of the older version is not in this clone")
class ReturnToTheOlderVersion(Base):
    """Decision 5 of main: the code of 9046bcc keeps each of these tasks stopped, and this version takes them back."""

    def test_the_older_version_starts_none_of_them(self):
        sup = self.start(needs_env=[KEY], more=[
            {**task("b"), "spec_details": ["Main runs this task attended."]}, task("c"), {**task("d"), "needs_env": [OTHER]},
            {**task("e"), "needs_env": [KEY]}])
        self.send("task.pause", task="c", sender="main", reason="wait")
        sup._park_for_input("d")
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.send("task.pause", task="e", sender="agent6")
        self.assertEqual((self.doc("c")["paused_by"], self.doc("a")["paused_by"]), ("user", "needs-input"))
        db = Path(self.store.path)
        self.store.close()
        with tempfile.TemporaryDirectory() as tree:
            tar = subprocess.run(["git", "-C", str(ROOT), "archive", LIVE], capture_output=True, check=True).stdout
            subprocess.run(["tar", "-x", "-C", tree], input=tar, check=True)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            old = subprocess.run([sys.executable, "-c", OLD_START, str(db), str(self.repo)], cwd=tree, env=env,
                                 capture_output=True, text=True, timeout=100)
        self.assertEqual(old.returncode, 0, old.stderr[-2000:])
        self.assertIn("started []", old.stdout)
        self.store = type(self.store)(db)
        cli.prepare_resume(self.store, offline=True)
        self.assertEqual({t: self.status(t) for t in "abcde"}, dict.fromkeys("abcde", "paused"))
        self.assertEqual(len(self.requests()), 4)


class PauseSender(Base):
    """Contract 6."""

    def paused(self):
        self.assertEqual(self.doc()["paused_by"], "user")           # the only value that an older version keeps
        return self.doc()["pause_record"]["sender"], self.doc()["pause_record"]["reason"]

    def blockers(self):
        return inspect_cli.format_blockers(inspect_cli.build_blockers({"state": self.store.snapshot()[1]}))

    def test_a_pause_records_the_sender_and_the_reason(self):
        self.start()
        self.send("task.pause", task="a", sender="main", reason="waits for the key")
        self.assertEqual(self.paused(), ("main", "waits for the key"))
        self.assertIn("sent by main", self.blockers())
        self.assertIn("waits for the key", self.blockers())
        self.send("task.resume", task="a")
        self.send("task.pause", task="a")
        self.assertEqual(self.paused(), ("cli", None))
        self.send("task.resume", task="a")
        self.send("task.pause", cid="0f8fad5b-d9cb-469f-a165-70867728950e", task="a")
        self.assertEqual(self.paused(), ("dashboard", None))

    def test_no_sender_can_claim_to_be_the_founder(self):
        self.start()
        for name in ("founder", "user", "needs-input", "run_pause", "the-founder", "founder_1", "dashboard"):
            self.refused("task.pause", "sender", task="a", sender=name)

    def test_the_owner_of_the_host_is_a_person_too(self):
        """The names come from the host. The package holds none."""
        self.start()
        setting = Path(os.environ["JBI_HOME"]) / "owner-names.json"
        setting.parent.mkdir(parents=True, exist_ok=True)
        self.addCleanup(setting.unlink, missing_ok=True)
        setting.write_text('{"names": ["Annie"]}')
        account = mock.Mock(pw_name="annexample", pw_gecos="Ann Marie Example,,,")
        with mock.patch("pwd.getpwuid", return_value=account):
            for name in ("annexample", "Ann.Example", "AnnMarieExample", "example", "marie_2", "annie", "the-annie"):
                self.refused("task.pause", "sender", task="a", sender=name)
            for name in ("main", "agent4", "ann", "board-adapter"):
                self.send("task.pause", task="a", sender=name)
                self.send("task.resume", task="a")
        setting.unlink()
        with mock.patch("pwd.getpwuid", return_value=mock.Mock(pw_name="annaexample", pw_gecos="annaexample,,,")):
            for name in ("anna", "Example", "anna.example"):        # the account shows no full name
                self.refused("task.pause", "sender", task="a", sender=name)

    def test_the_answer_pause_names_the_request_and_the_sender(self):
        sup = self.start()
        sup._post_request("a", "r-a-5", "a failed 5 times", "x", kind="defect", reason="x", options=["pause"])
        self.send("request.answer", request="r-a-5", answer="pause")
        self.assertEqual(self.paused(), ("cli", "answer to r-a-5: pause"))

    def test_an_old_record_and_a_new_one_stay_paused_after_a_restart(self):
        sup = self.start(more=[task("b"), task("c")])
        sup._task_update("a", status="paused", paused_by="user")
        self.send("task.pause", task="b", sender="agent6")
        sup._task_update("c", status="paused", paused_by="run_pause")
        cli.prepare_resume(self.store, offline=True)
        self.assertEqual([self.status(t) for t in "abc"], ["paused", "paused", "ready"])
        self.assertIn("does not mean the founder", self.blockers())

    def test_a_pause_with_no_sender_says_so(self):
        self.start()
        self.send("task.pause", cid="agent-001", task="a", reason="the founder paused this")
        self.assertEqual(self.paused(), (None, "the founder paused this"))
        self.assertIn("sender unknown", self.blockers())

    def test_the_command_line_sends_the_reason_and_the_record(self):
        client = mock.MagicMock()
        client.state.return_value = {"state": {}}
        with mock.patch.object(cli, "run_client", return_value=client), mock.patch("builtins.print"):
            cli.main(["pause", "a", "--sender", "main", "--reason", "why"])
            client.send.assert_called_with("task.pause", {"task": "a", "sender": "main", "reason": "why"})
            cli.main(["amend", "a", "--needs-env", f"{KEY},{OTHER}", "--reason", "card card-9"])
            client.send.assert_called_with("task.amend", {"task": "a", "needs_env": [KEY, OTHER], "reason": "card card-9"})
            cli.main(["answer", "r-1", "done", "--confirmed-by", "main", "--card", "card-9"])
            client.send.assert_called_with("request.answer", {"request": "r-1", "answer": "done",
                                                             "confirmed_by": "main", "card": "card-9"})
