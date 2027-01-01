"""The animated walk-through (docs/DAG-WRITER-REQUIREMENTS.md R9-R11, R14).

Founder 2026-11-30: the walk-through is written and verified by the DAG writer AFTER the DAG, as a
pausable sequence of animations, with notes that go back to the writer. These tests cover the
deterministic check, the writer's write -> check -> verify -> revise loop, and the notes round trip."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import walkthrough as w
from jbi.llm import Completion

FIX = Path(__file__).parent / "fixtures"
DAG_TEXT = (FIX / "dag_v2_walkthrough.json").read_text()
NODE = json.loads(DAG_TEXT)["nodes"][0]
SCRIPT = json.loads((FIX / "walkthrough_script.json").read_text())
DIGEST = w.digest(DAG_TEXT)


def codes(script, node=NODE, dg=DIGEST):
    return [f.code for f in w.check(script, node, dg)]


class Check(unittest.TestCase):
    def test_the_fixture_script_passes(self):
        self.assertEqual(codes(SCRIPT), [])

    def test_every_dag_item_is_listed(self):
        found = w.items(NODE)
        for ref in ("api", "ui->search", "api->db", "svc", "key", "box", "N01-C01", "contacts", "D1",
                    "N01-B01", "N01-B02", "N01-B03", "N01-1", "N01-2", "N01-3"):
            self.assertIn(ref, found)

    def test_a_scene_that_names_an_id_the_dag_does_not_hold_is_refused(self):
        s = copy.deepcopy(SCRIPT)
        s["scenes"][2]["shows"].append("ghost-endpoint")
        self.assertIn("W005", codes(s))

    def test_a_dag_item_that_no_scene_shows_is_refused(self):
        s = copy.deepcopy(SCRIPT)
        for sc in s["scenes"]:
            sc["shows"] = [x for x in sc["shows"] if x != "cache"]
            sc["focus"] = [x for x in sc.get("focus", []) if x != "cache"]
        self.assertIn("W008", codes(s))

    def test_a_stale_dag_digest_is_refused(self):
        self.assertIn("W002", codes(SCRIPT, dg="sha256:" + "0" * 64))

    def test_a_task_scene_before_the_task_it_depends_on_is_refused(self):
        s = copy.deepcopy(SCRIPT)
        s["scenes"][2], s["scenes"][3] = s["scenes"][3], s["scenes"][2]       # N01-2 before N01-1
        for i, sc in enumerate(s["scenes"], 1):
            sc["id"] = f"S{i:02d}"
        self.assertIn("W009", codes(s))

    def test_the_first_scene_is_before_and_the_last_is_after(self):
        s = copy.deepcopy(SCRIPT)
        s["scenes"][0]["when"] = "N01-1"
        self.assertIn("W004", codes(s))

    def test_focus_must_be_on_screen(self):
        s = copy.deepcopy(SCRIPT)
        s["scenes"][1]["focus"] = ["cache"]
        self.assertIn("W006", codes(s))

    def test_a_none_list_counts_as_empty(self):
        node = copy.deepcopy(NODE)
        node["screens"] = [{"none": "no screen in this node"}]
        self.assertNotIn("none", "".join(w.items(node)))


class Writer(unittest.TestCase):
    def completer(self, replies):
        prompts = []

        def call(prompt):
            prompts.append(prompt)
            return Completion(text=replies.pop(0))
        return call, prompts

    def test_write_then_verify_happen_after_the_dag_in_two_model_calls(self):
        call, prompts = self.completer([json.dumps(SCRIPT), json.dumps({"ok": True, "findings": []})])
        self.assertEqual(w.write(call, NODE, DAG_TEXT), SCRIPT)
        self.assertEqual([p.purpose for p in prompts], ["walkthrough.write", "walkthrough.verify"])
        self.assertIn(DIGEST, prompts[0].user)
        self.assertEqual(prompts[0].context["effort"], "max")

    def test_a_check_failure_gets_one_revision_turn_with_the_findings(self):
        bad = copy.deepcopy(SCRIPT)
        bad["scenes"][2]["shows"].append("ghost")
        call, prompts = self.completer([json.dumps(bad), json.dumps(SCRIPT)])
        self.assertEqual(w.write(call, NODE, DAG_TEXT), SCRIPT)
        self.assertEqual(prompts[1].purpose, "walkthrough.revise")
        self.assertIn("W005", prompts[1].user)

    def test_a_verify_finding_gets_one_revision_turn(self):
        call, prompts = self.completer([json.dumps(SCRIPT),
                                        json.dumps({"ok": False, "findings": ["S04: says 60 seconds; the DAG says 30"]}),
                                        json.dumps(SCRIPT)])
        w.write(call, NODE, DAG_TEXT)
        self.assertIn("60 seconds", prompts[2].user)

    def test_a_script_that_still_fails_after_the_revision_is_a_clear_failure(self):
        bad = copy.deepcopy(SCRIPT)
        bad["scenes"][2]["shows"].append("ghost")
        call, _ = self.completer([json.dumps(bad), json.dumps(bad)])
        with self.assertRaises(w.WalkthroughFailed) as caught:
            w.write(call, NODE, DAG_TEXT)
        self.assertIn("ghost", str(caught.exception))


class Server(unittest.TestCase):
    def post(self, out, length, body):
        import http.client
        import threading
        from http.server import ThreadingHTTPServer
        handler = type("H", (w._Handler,), {"out_dir": out, "log_message": lambda *a: None})
        srv = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: handler(*a, directory=str(out), **k))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=10)
            conn.putrequest("POST", "/notes")
            conn.putheader("Content-Length", str(length))
            conn.endheaders()
            conn.send(body)
            return conn.getresponse().status
        finally:
            srv.shutdown()
            srv.server_close()

    def test_a_negative_or_oversized_body_length_is_refused(self):
        # Verifier finding M1: Content-Length -1 read the whole body past the 64 KiB cap.
        with tempfile.TemporaryDirectory() as tmp:
            out = w.build(Path(tmp) / "out", DAG_TEXT, "N01", SCRIPT)
            body = json.dumps({"scene": "S01", "text": "x" * 200000, "dag_digest": DIGEST}).encode()
            self.assertEqual(self.post(out, -1, body), 400)
            self.assertEqual(self.post(out, 70000, body[:70000]), 413)
            self.assertNotIn("S01", json.loads((out / "notes.json").read_text())["notes"])


class Notes(unittest.TestCase):
    def test_build_refuses_a_failing_script(self):
        bad = copy.deepcopy(SCRIPT)
        bad["scenes"][0]["shows"].append("ghost")
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            w.build(Path(tmp) / "out", DAG_TEXT, "N01", bad)

    def test_notes_become_one_revision_request_in_scene_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = w.build(Path(tmp) / "out", DAG_TEXT, "N01", SCRIPT)
            for name in ("index.html", "anime.umd.min.js", "dag.json", "script.json", "notes.json"):
                self.assertTrue((out / name).exists(), name)
            w.save_note(out, "S04", "Use a 10 second cache.", DIGEST)
            w.save_note(out, "S02", "Explain the index choice.", DIGEST)
            text = w.revision(out)
            self.assertLess(text.index("## S02"), text.index("## S04"))
            self.assertIn("Use a 10 second cache.", text)
            w.save_note(out, "S04", "  ", DIGEST)                       # an empty note removes it
            self.assertNotIn("## S04", w.revision(out))

    def test_a_note_for_another_digest_or_scene_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = w.build(Path(tmp) / "out", DAG_TEXT, "N01", SCRIPT)
            with self.assertRaises(ValueError):
                w.save_note(out, "S01", "x", "sha256:" + "0" * 64)
            with self.assertRaises(ValueError):
                w.save_note(out, "S99", "x", DIGEST)


if __name__ == "__main__":
    unittest.main()
