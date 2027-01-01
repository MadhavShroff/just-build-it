"""Row H: a missing capability pauses a task at once, and a repeated environment failure pauses
it after two attempts, never 30 (brief jbi-capability-services, 2026-11-30).

The wave 5 case: the DAG listed no services, acceptance read A01_MONGO_URI that nothing set, and
JBI retried the environment failure about 30 times."""
from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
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

    def test_no_variable_reason_is_read_from_output(self):
        # Verifier F1 (three rounds, 2026-11-30): every text rule for variables gave false reasons on
        # agent prose, jest titles and code frames. A variable gap is found before the task runs.
        for text in ("Error: A01_MONGO_URI is not set", "KeyError: 'L01_CLAMD_PORT'", "MONGODB_URI=",
                     "bash: A01_MONGO_URI: unbound variable", "A01_MONGO_URI is required",
                     "I set A01_MONGO_URI and the required tests now fail on an empty response",
                     "  \u2715 rejects when A01_MONGO_URI is required (4 ms)",
                     "  \u25cf guard \u203a fails fast when A01_MONGO_URI is not set",
                     "  > 11 |   throw new Error('A01_MONGO_URI is required')",
                     "    os.environ[\"A01_MONGO_URI\"]",
                     "set A01_MONGO_URI to mongodb://x; required case passes"):
            with self.subTest(text=text):
                self.assertIsNone(self.reason(text))

    def test_a_refused_loopback_connection_is_a_reason_with_its_port(self):
        self.assertEqual(self.reason("connect ECONNREFUSED 127.0.0.1:27017\n    at x"),
                         "ECONNREFUSED 127.0.0.1:27017")

    def test_the_two_service_phrases_are_reasons(self):
        self.assertEqual(self.reason("exit 1\nservices did not start: GATE refused"), "services did not start")
        self.assertEqual(self.reason("capability missing: mongo"), "capability missing")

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
    def build(self, services_doc, task_services, *, rigor_level="fast", refuse=None, acceptance="true"):
        repo = make_repo(self.tmp, services_doc)
        run_dir = self.tmp / "run"
        run_dir.mkdir()
        task = {"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src"], "acceptance": acceptance}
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
    def test_a_gate_refusal_at_start_waits_and_asks_after_the_fault_limit(self):
        # Changed 2026-12-24 (audit R5, R6): a service that does not start is an infrastructure fault.
        # Code retries it after a delay. Until then the first refusal opened a request for a human.
        sup, store = self.build(stub_services(free_port()), ["api"], refuse="no memory\nsecond line")
        sup._run_task("T1")
        self.assertEqual(self.requests(store), [])
        self.assertEqual(store.read("/plan/tasks/T1/status"), "ready")
        self.assertIn("no memory", store.read("/plan/tasks/T1/infra_history")[0]["detail"])
        store.commit("t", [{"op": "add", "path": "/plan/tasks/T1/infra_faults", "value": 5}], {})
        sup._run_task("T1")
        req = self.assert_one_request(store, "T1: service did not start 6 times in a row")
        self.assertIn("no memory", req["body"])
        self.assertEqual(req["kind"], "infrastructure")
        self.assertEqual(self.calls, [])
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts") or 0), 0)

    def test_a_task_with_no_services_never_pauses_for_a_capability(self):
        sup, store = self.build(None, None, rigor_level="vibe")
        sup._run_task("T1")
        self.assertEqual(store.read("/plan/tasks/T1/status"), "merged")
        self.assertEqual(self.requests(store), [])


class UnlistedServicePreflight(CapabilityBase):
    """The wave 5 case: acceptance reads A01_MONGO_URI, which service 'api' exports, and the task does
    not list 'api'. The task pauses at once, before any stage, and no output is read."""

    def doc(self):
        doc = stub_services(free_port())
        doc["services"]["api"]["export"] = {"A01_MONGO_URI": "{uri}"}
        return doc

    def test_acceptance_that_reads_an_unlisted_service_variable_pauses_at_once(self):
        sup, store = self.build(self.doc(), None, acceptance='test -n "$A01_MONGO_URI"')
        sup._run_task("T1")
        req = self.assert_one_request(store, "capability missing: api")
        self.assertIn("A01_MONGO_URI", req["body"])
        self.assertEqual(self.calls, [])
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts") or 0), 0)

    def test_a_task_that_does_not_read_the_variable_runs(self):
        sup, store = self.build(self.doc(), None, rigor_level="vibe", acceptance="true")
        sup._run_task("T1")
        self.assertEqual(store.read("/plan/tasks/T1/status"), "merged")
        self.assertEqual(self.requests(store), [])


class EnvironmentStopRule(CapabilityBase):
    def doc(self):
        doc = stub_services(free_port())
        doc["services"]["api"]["export"] = {"A01_MONGO_URI": "{uri}"}
        return doc

    def test_a_service_that_did_not_start_counts_no_attempt(self):
        sup, store = self.build(self.doc(), None)
        self.outcome = lambda stage: ((False, "exit 1\nservices did not start: health timeout", None)
                                      if stage.name == "acceptance" else (True, "ok", "sim"))
        sup._run_task("T1")
        # Changed 2026-12-24 (audit R5): this text is an infrastructure fault, so no attempt counts
        # and the first fault already waits. The refused port below still covers the repeat rule.
        self.assertEqual(self.requests(store), [])
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts") or 0), 0)
        self.assertEqual(store.read("/plan/tasks/T1/infra_faults"), 1)
        self.assertEqual(self.calls.count("acceptance"), 1)

    def test_a_refused_loopback_port_twice_pauses_the_task(self):
        sup, store = self.build(self.doc(), None)
        self.outcome = lambda stage: ((False, "exit 1\nconnect ECONNREFUSED 127.0.0.1:27017", None)
                                      if stage.name == "acceptance" else (True, "ok", "sim"))
        sup._run_task("T1")
        self.assert_one_request(store, "environment failure repeated: ECONNREFUSED 127.0.0.1:27017")
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts")), 2)

    def test_two_different_environment_reasons_do_not_pause(self):
        sup, store = self.build(self.doc(), None)
        outputs = iter(["exit 1\nconnect ECONNREFUSED 127.0.0.1:2", "exit 1\nconnect ECONNREFUSED 127.0.0.1:1",
                        "exit 0\nok"])
        self.outcome = lambda stage: ((lambda o: (o.startswith("exit 0"), o, None))(next(outputs))
                                      if stage.name == "acceptance" else (True, "ok", "sim"))
        sup._run_task("T1")
        self.assertEqual(self.requests(store), [])
        self.assertEqual(store.read("/plan/tasks/T1/status"), "merged")

    def test_an_ordinary_failure_still_gets_the_normal_retries(self):
        sup, store = self.build(self.doc(), None)
        sup._task_update("T1", diagnosis={"count": 99})        # the diagnoses are used up
        self.outcome = lambda stage: ((False, "exit 1\nexpected 2, received 3", None)
                                      if stage.name == "acceptance" else (True, "ok", "sim"))
        sup._run_task("T1")
        self.assertEqual(int(store.read("/plan/tasks/T1/attempts")), 3)
        reqs = self.requests(store)
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["title"], "T1 failed 3 times")


if __name__ == "__main__":
    unittest.main()
