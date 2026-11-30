"""Row H: a missing capability pauses a task at once, and a repeated environment failure pauses
it after two attempts, never 30 (brief jbi-capability-services, 2026-11-30).

The wave 5 case: the DAG listed no services, acceptance read A01_MONGO_URI that nothing set, and
JBI retried the environment failure about 30 times."""
from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

from jbi import protocol, supervisor, waves
from jbi import services as S
from jbi.store import Changes, Store

from tests.test_agent_services import HAS_BWRAP, Base, LocalGate, free_port, make_repo, stub_services

NAMES = {"A01_MONGO_URI", "L01_CLAMD_PORT", "MONGODB_URI"}


class Hooks:
    def __getattr__(self, _name):
        return lambda *a, **k: None


class EnvironmentReason(unittest.TestCase):
    """The matcher is one pure function: S.environment_reason(output, names)."""

    def reason(self, text):
        return S.environment_reason(text, NAMES)

    def test_an_unset_or_empty_exported_variable_is_a_reason(self):
        self.assertEqual(self.reason("Error: A01_MONGO_URI is not set"), "A01_MONGO_URI is unset or empty")
        self.assertEqual(self.reason("KeyError: 'L01_CLAMD_PORT'"), "L01_CLAMD_PORT is unset or empty")
        self.assertEqual(self.reason("env MONGODB_URI= (empty)"), "MONGODB_URI is unset or empty")
        self.assertEqual(self.reason("MONGODB_URI="), "MONGODB_URI is unset or empty")
        self.assertEqual(self.reason("missing env A01_MONGO_URI"), "A01_MONGO_URI is unset or empty")
        self.assertEqual(self.reason("Error: required variable A01_MONGO_URI"), "A01_MONGO_URI is unset or empty")
        self.assertEqual(self.reason("A01_MONGO_URI: required"), "A01_MONGO_URI is unset or empty")
        self.assertEqual(self.reason("process.env.A01_MONGO_URI is undefined"), "A01_MONGO_URI is unset or empty")

    def test_a_refused_loopback_connection_is_a_reason_with_its_port(self):
        self.assertEqual(self.reason("connect ECONNREFUSED 127.0.0.1:27017\n    at x"),
                         "ECONNREFUSED 127.0.0.1:27017")

    def test_the_two_service_phrases_are_reasons(self):
        self.assertEqual(self.reason("exit 1\nservices did not start: GATE refused"), "services did not start")
        self.assertEqual(self.reason("capability missing: mongo"), "capability missing")

    def test_ordinary_failures_are_not_reasons(self):
        for text in ("expect(received).toBe(expected)", "A01_MONGO_URI=mongodb://x connected",
                     # verifier finding F1: a marker elsewhere in a line that names a set variable
                     "To run the required cases: A01_MONGO_URI=mongodb://127.0.0.1:27017/x yarn jest",
                     "A01_MONGO_URI is set; the missing piece is the reporter",
                     "required-cases: 3 of 4 (A01_MONGO_URI used)",
                     "OTHER_VAR is not set", "ECONNREFUSED 10.0.0.5:80", "MY_A01_MONGO_URI_X is unset", ""):
            with self.subTest(text=text):
                self.assertIsNone(self.reason(text))

    def test_the_verifier_lines_of_6c5bc97_give_the_right_result(self):
        # Verifier F1 re-check (2026-11-30): 10 of 51 lines were wrong with a word-window matcher.
        for text in ("A01_MONGO_URI must be set", "Please set A01_MONGO_URI to a Mongo URI",
                     "bash: A01_MONGO_URI: unbound variable",
                     "TypeError: process.env.A01_MONGO_URI is undefined", "    os.environ['A01_MONGO_URI']"):
            with self.subTest(text=text):
                self.assertEqual(self.reason(text), "A01_MONGO_URI is unset or empty")
        for text in ("I set A01_MONGO_URI and the required tests now fail on an empty response",
                     "with A01_MONGO_URI the query returns empty results",
                     "Required tests use A01_MONGO_URI and all passed except one",
                     "console.log A01_MONGO_URI mongodb://x  received: undefined",
                     "assert not missing in A01_MONGO_URI handling"):
            with self.subTest(text=text):
                self.assertIsNone(self.reason(text))

    def test_an_agent_stage_gives_no_variable_reason(self):
        # Agent text is free prose: only JBI's own phrases and a refused local connection count.
        self.assertIsNone(S.environment_reason("A01_MONGO_URI is required", NAMES, acceptance_output=False))
        self.assertEqual(S.environment_reason("connect ECONNREFUSED 127.0.0.1:27017", NAMES, acceptance_output=False),
                         "ECONNREFUSED 127.0.0.1:27017")
        self.assertEqual(S.environment_reason("capability missing: mongo", NAMES, acceptance_output=False),
                         "capability missing")

    def test_the_names_come_from_export_and_env_maps(self):
        config = S.parse_config({"version": 1, "services": {
            "db": {"kind": "process", "start": "x", "port": 1, "export": {"A01_MONGO_URI": "{uri}"},
                   "env": {"DB_MODE": "test"}}}})
        self.assertEqual(S.env_names(config), {"A01_MONGO_URI", "DB_MODE"})
        self.assertEqual(S.env_names(None), set())

    def test_missing_capabilities_names_each_absent_entry(self):
        config = S.parse_config({"version": 1, "services": {"db": {"kind": "process", "start": "x", "port": 1}}})
        self.assertEqual(S.missing_capabilities(config, ["db", "cache"]), ["cache"])
        self.assertEqual(S.missing_capabilities(None, ["db"]), ["db"])
        self.assertEqual(S.missing_capabilities(config, []), [])


class CapabilityBase(Base):
    def build(self, services_doc, task_services, *, rigor_level="fast", refuse=None):
        repo = make_repo(self.tmp, services_doc)
        run_dir = self.tmp / "run"
        run_dir.mkdir()
        task = {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src"], "acceptance": "true"}
        if task_services is not None:
            task["services"] = task_services
        state = protocol.initial_state("r-cap", "now", name="demo", mode="existing", target=str(repo),
                                       max_sessions=1, lanes=1, tmux="")
        state["config"]["rigor"] = rigor_level
        state["plan"] = waves.compile_plan([task], 1)
        store = Store(run_dir / "run.db", state)
        self.addCleanup(store.close)
        sup = supervisor.Supervisor(store, Hooks(), run_dir, repo, use_tmux=False)
        self.addCleanup(sup.tracking.close)
        self.gate = LocalGate(refuse=refuse)
        sup.services.gate = self.gate
        sup.services.socket_root = self.sockets
        self.addCleanup(sup.services.stop_all)
        sup.branch = sup.base_branch = "main"
        sup.load_services_config()
        self.calls = []

        def fake_stage(task, stage, level, worktree, findings):
            self.calls.append(stage.name)
            if stage.role == "merge":
                store.commit("task.merged", Changes().set("plan", "tasks", "T1", "status", "merged"), {"task": "T1"})
                return True, "merged", None
            return self.outcome(stage)
        self.outcome = lambda stage: (True, "ok", "sim")
        sup._run_stage = fake_stage
        return sup, store

    def requests(self, store):
        return list((store.read("/requests") or {}).values())

    def assert_one_request(self, store, title_start):
        reqs = self.requests(store)
        self.assertEqual(len(reqs), 1, reqs)
        self.assertTrue(reqs[0]["title"].startswith(title_start), reqs[0]["title"])
        self.assertEqual(store.read("/plan/tasks/T1/status"), "request")
        return reqs[0]


class CapabilityMissing(CapabilityBase):
    def test_a_listed_service_absent_from_services_json_pauses_at_once(self):
        doc = stub_services(free_port())
        sup, store = self.build(doc, ["api", "mongo"])
        sup._run_task("T1")
        req = self.assert_one_request(store, "capability missing: mongo")
        self.assertNotIn("api", req["title"])
        self.assertEqual(self.calls, [])
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts") or 0), 0)
        self.assertEqual(self.gate.calls, [])

    def test_an_absent_services_json_with_listed_services_pauses_at_once(self):
        sup, store = self.build(None, ["mongo"])
        sup._run_task("T1")
        req = self.assert_one_request(store, "capability missing: mongo")
        self.assertIn(".jbi/services.json is absent", req["body"])
        self.assertEqual(self.calls, [])
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts") or 0), 0)

    @unittest.skipUnless(HAS_BWRAP, "bwrap is required")
    def test_a_gate_refusal_at_start_pauses_with_the_first_error_line(self):
        sup, store = self.build(stub_services(free_port()), ["api"], refuse="no memory\nsecond line")
        sup._run_task("T1")
        req = self.assert_one_request(store, "capability missing: api: GATE refused")
        self.assertIn("no memory", req["title"])
        self.assertNotIn("second line", req["title"])
        self.assertEqual(self.calls, [])
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts") or 0), 0)

    def test_a_task_with_no_services_never_pauses_for_a_capability(self):
        sup, store = self.build(None, None, rigor_level="vibe")
        sup._run_task("T1")
        self.assertEqual(store.read("/plan/tasks/T1/status"), "merged")
        self.assertEqual(self.requests(store), [])


class EnvironmentStopRule(CapabilityBase):
    def doc(self):
        doc = stub_services(free_port())
        doc["services"]["api"]["export"] = {"A01_MONGO_URI": "{uri}"}
        return doc

    def test_two_failures_with_the_same_environment_reason_pause_the_task(self):
        sup, store = self.build(self.doc(), None)
        self.outcome = lambda stage: ((False, "exit 1\nError: A01_MONGO_URI is not set", None)
                                      if stage.name == "acceptance" else (True, "ok", "sim"))
        sup._run_task("T1")
        self.assert_one_request(store, "environment failure repeated: A01_MONGO_URI is unset or empty")
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts")), 2)
        self.assertEqual(self.calls.count("acceptance"), 2)

    def test_a_refused_loopback_port_twice_pauses_the_task(self):
        sup, store = self.build(self.doc(), None)
        self.outcome = lambda stage: ((False, "exit 1\nconnect ECONNREFUSED 127.0.0.1:27017", None)
                                      if stage.name == "acceptance" else (True, "ok", "sim"))
        sup._run_task("T1")
        self.assert_one_request(store, "environment failure repeated: ECONNREFUSED 127.0.0.1:27017")
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts")), 2)

    def test_two_different_environment_reasons_do_not_pause(self):
        sup, store = self.build(self.doc(), None)
        outputs = iter(["exit 1\nError: A01_MONGO_URI is not set", "exit 1\nconnect ECONNREFUSED 127.0.0.1:1",
                        "exit 0\nok"])
        self.outcome = lambda stage: ((lambda o: (o.startswith("exit 0"), o, None))(next(outputs))
                                      if stage.name == "acceptance" else (True, "ok", "sim"))
        sup._run_task("T1")
        self.assertEqual(self.requests(store), [])
        self.assertEqual(store.read("/plan/tasks/T1/status"), "merged")

    def test_an_ordinary_failure_still_gets_the_normal_retries(self):
        sup, store = self.build(self.doc(), None)
        self.outcome = lambda stage: ((False, "exit 1\nexpected 2, received 3", None)
                                      if stage.name == "acceptance" else (True, "ok", "sim"))
        sup._run_task("T1")
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts")), 5)
        reqs = self.requests(store)
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["title"], "T1 failed 5 times")


if __name__ == "__main__":
    unittest.main()
