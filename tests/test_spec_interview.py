"""The SPEC interview (R13). The checklist, not the model, decides when a SPEC can be written, and only
the user's own words close a checklist item."""
import json
import unittest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import spec_interview as si
from jbi.llm import Completion


def model(*turns):
    replies = iter(turns)
    return lambda prompt: Completion(text=json.dumps(next(replies)))


ALL = {"users": "team leads and members", "features": "a weekly report", "behaviours": "the lead sees a chart",
       "failures": "an empty week shows a note", "access": "a member sees only their team",
       "outside": "none", "non_goals": "no email"}


class Interview(unittest.TestCase):
    def test_an_answer_needs_the_users_own_words(self):
        state = si.State(title="Weekly report")
        si.user_turn(state, "Team leads use it.", model({
            "reasoning": "r", "answers": [{"item": "users", "quote": "Team leads use it"},
                                          {"item": "features", "quote": "a dashboard with charts"}],
            "suggestions": [], "reply": "Which features?"}))
        self.assertEqual(state.answers["users"], ["Team leads use it"])
        self.assertEqual(state.answers["features"], [])
        self.assertEqual(state.refused[0]["why"], "the quote is not in any user message")

    def test_an_unknown_item_is_refused(self):
        state = si.State(title="t")
        si.user_turn(state, "use postgres", model({
            "answers": [{"item": "database", "quote": "use postgres"}], "reply": "ok"}))
        self.assertEqual(state.refused[0]["why"], "unknown item")

    def test_the_spec_is_refused_while_a_required_item_is_open(self):
        state = si.State(title="t")
        si.user_turn(state, "Team leads use it.", model({
            "answers": [{"item": "users", "quote": "Team leads"}], "reply": "next"}))
        with self.assertRaises(si.Incomplete) as caught:
            si.render_spec(state)
        self.assertIn("features", str(caught.exception))
        self.assertNotIn("users", str(caught.exception).split(":", 1)[1])

    def test_a_complete_checklist_renders_a_spec_with_only_user_words_and_labelled_suggestions(self):
        state = si.State(title="Weekly report")
        text = ". ".join(ALL.values())
        si.user_turn(state, text, model({
            "answers": [{"item": k, "quote": v} for k, v in ALL.items()],
            "suggestions": [{"for": "behaviours", "text": "a bar chart per member"}], "reply": "done?"}))
        self.assertTrue(state.complete())
        spec = si.render_spec(state)
        for words in ALL.values():
            self.assertIn(f"- {words}", spec)
        self.assertIn("- [behaviours] a bar chart per member", spec)
        self.assertIn("not decisions", spec)

    def test_a_reply_with_no_json_falls_back_to_the_first_open_question(self):
        state = si.State(title="t")
        reply = si.user_turn(state, "hello", lambda prompt: Completion(text="no json here"))
        self.assertEqual(reply, si.CHECKLIST[0].question)

    def test_the_prompt_asks_for_reasoning_before_answers(self):
        self.assertLess(si.SYSTEM.index('"reasoning"'), si.SYSTEM.index('"answers"'))

    def test_state_round_trips_through_json(self):
        state = si.State(title="t")
        si.user_turn(state, "Team leads.", model({"answers": [{"item": "users", "quote": "Team leads"}],
                                                  "reply": "x"}))
        again = si.State.from_json(state.to_json())
        self.assertEqual((again.answers, again.messages), (state.answers, state.messages))


if __name__ == "__main__":
    unittest.main()


import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

from jbi import cli, spec_cli  # noqa: E402


class SpecCommand(unittest.TestCase):
    def call(self, argv, completer=None):
        args = cli.parse_args(argv)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = spec_cli.run(args, completer=completer)
        return rc, out.getvalue(), err.getvalue()

    def test_a_full_interview_from_the_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = str(Path(tmp) / "work")
            self.assertEqual(self.call(["spec", "new", d, "--title", "Weekly report"])[0], 0)
            first = ". ".join(list(ALL.values())[:3])
            self.call(["spec", "say", d, first], model({
                "answers": [{"item": k, "quote": v} for k, v in list(ALL.items())[:3]], "reply": "failures?"}))
            rc, out, _ = self.call(["spec", "status", d, "--json"])
            self.assertEqual(json.loads(out)["open"], ["failures", "access", "outside", "non_goals"])
            rc, _, err = self.call(["spec", "write", d])
            self.assertEqual(rc, 1)
            self.assertIn("failures", err)
            rest = ". ".join(list(ALL.values())[3:])
            self.call(["spec", "say", d, rest], model({
                "answers": [{"item": k, "quote": v} for k, v in list(ALL.items())[3:]], "reply": "done?"}))
            rc, out, _ = self.call(["spec", "write", d])
            self.assertEqual(rc, 0)
            spec = (Path(d) / "SPEC.md").read_text()
            self.assertIn("# SPEC: Weekly report", spec)
            self.assertIn("- a member sees only their team", spec)

    def test_new_refuses_to_replace_an_interview_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = str(Path(tmp) / "work")
            self.call(["spec", "new", d, "--title", "a"])
            with self.assertRaises(SystemExit):
                self.call(["spec", "new", d, "--title", "b"])
