"""The SPEC interview (docs/DAG-WRITER-REQUIREMENTS.md R13).

A long conversation that extracts the BEHAVIOUR the user wants: users, features, what each user sees,
failure cases, who may see or change what, outside services and spend, and non-goals. Implementation,
security design and architecture belong to the DAG writer; the interview may SUGGEST solutions so a
behaviour becomes concrete, but it never makes the user choose one.

What is deterministic here, and why:
- The checklist is code (`CHECKLIST`), not prompt text. A SPEC cannot be written while a required
  item is open.
- Only the user's own words close an item. The model proposes `{item, quote}`; the code accepts it
  only when `quote` occurs in a user message (`_quote_is_users`). The model cannot answer for the user.
- The SPEC file is rendered from this state (`render_spec`), never written by the model as free text.
- A suggestion is stored apart from the answers and is labelled as a suggestion in the SPEC.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .llm import Completer, Prompt, extract_json


@dataclass(frozen=True)
class Item:
    id: str
    question: str          # what the interview must learn, in behaviour terms
    many: bool             # True when the item collects a list (features, behaviours)


CHECKLIST: tuple[Item, ...] = (
    Item("users", "Who uses the application, and what roles do they have?", False),
    Item("features", "Which features must the application have?", True),
    Item("behaviours", "For each feature: when the user does X, what does the user see?", True),
    Item("failures", "What must happen when something goes wrong, or at an edge case the user cares about?", True),
    Item("access", "Who may see or change what? (as behaviour, for example: a member sees only their team)", False),
    Item("outside", "Which outside services must be used, and is any money spent? (answer 'none' if none)", False),
    Item("non_goals", "What is out of scope for this work? (answer 'none' if nothing is excluded)", False),
)
ITEM_IDS = tuple(i.id for i in CHECKLIST)

SYSTEM = (
    "You interview a user to write the SPEC of a software change. Your job is to learn the BEHAVIOUR "
    "the user wants: what the application does, what each user sees, the features, the failure cases. "
    "You do not ask the user to choose an implementation, a database, a security design or an "
    "architecture: a stronger model decides those later. When a behaviour is vague, make it concrete by "
    "asking about what the user sees, and you may offer one to three SUGGESTED solutions to illustrate "
    "the options. The user may pick one, describe their own, or ignore them.\n"
    "Think through the conversation first, then reply with one JSON object with these keys, in order:\n"
    '  "reasoning": your private notes on what is still unknown,\n'
    '  "answers": a list of {"item": <checklist id>, "quote": <the user\'s exact words that answer it>} '
    "for each item the user's LATEST message answers or adds to (quote verbatim; never paraphrase; "
    "never answer for the user),\n"
    '  "suggestions": a list of {"for": <checklist id>, "text": <one suggested solution>} (may be empty),\n'
    '  "reply": your next message to the user: one to three questions about the open items, most '
    "important first.\n"
)


@dataclass
class State:
    """Everything the interview knows. Serialisable with `to_json` / `from_json`."""
    title: str
    messages: list[dict[str, str]] = field(default_factory=list)          # {"role", "text"}
    answers: dict[str, list[str]] = field(default_factory=lambda: {i: [] for i in ITEM_IDS})
    suggestions: list[dict[str, str]] = field(default_factory=list)       # {"for", "text"}
    refused: list[dict[str, str]] = field(default_factory=list)           # model claims the code refused

    def open_items(self) -> list[Item]:
        return [i for i in CHECKLIST if not self.answers.get(i.id)]

    def complete(self) -> bool:
        return not self.open_items()

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "State":
        data = json.loads(text)
        state = cls(title=data["title"])
        state.messages = data.get("messages", [])
        state.answers = {i: list(data.get("answers", {}).get(i, [])) for i in ITEM_IDS}
        state.suggestions = data.get("suggestions", [])
        state.refused = data.get("refused", [])
        return state


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _quote_is_users(state: State, quote: str) -> bool:
    """True when `quote` (whitespace and case folded) occurs in one of the user's messages."""
    q = _norm(quote)
    return len(q) >= 2 and any(q in _norm(m["text"]) for m in state.messages if m["role"] == "user")


def apply_model_turn(state: State, data: dict[str, Any]) -> str:
    """Apply one parsed model reply. Returns the reply text for the user.

    Answers are accepted only with a verbatim user quote; everything else is recorded in `refused`."""
    for claim in data.get("answers") or []:
        if not isinstance(claim, dict):
            continue
        item, quote = str(claim.get("item") or ""), str(claim.get("quote") or "").strip()
        if item in ITEM_IDS and _quote_is_users(state, quote):
            if quote not in state.answers[item]:
                state.answers[item].append(quote)
        else:
            why = "unknown item" if item not in ITEM_IDS else "the quote is not in any user message"
            state.refused.append({"item": item, "quote": quote, "why": why})
    for s in data.get("suggestions") or []:
        if isinstance(s, dict) and str(s.get("for")) in ITEM_IDS and str(s.get("text") or "").strip():
            entry = {"for": str(s["for"]), "text": str(s["text"]).strip()}
            if entry not in state.suggestions:
                state.suggestions.append(entry)
    reply = str(data.get("reply") or "").strip()
    return reply or next_question(state)


def next_question(state: State) -> str:
    """A deterministic question for the first open item; used when the model gives no reply."""
    open_items = state.open_items()
    if not open_items:
        return "Every required item has an answer. Say 'done' to write the SPEC, or add more detail."
    return open_items[0].question


def user_turn(state: State, text: str, completer: Completer) -> str:
    """Record one user message, ask the model for the next turn, apply it, and return the reply."""
    state.messages.append({"role": "user", "text": text})
    prompt = Prompt(system=SYSTEM, user=_turn_text(state), role="plan", expect_json=True,
                    purpose="spec.interview", context={"title": state.title})
    completion = completer(prompt)
    try:
        data = extract_json(completion.text)
    except ValueError:
        data = None
    reply = apply_model_turn(state, data) if isinstance(data, dict) else next_question(state)
    state.messages.append({"role": "assistant", "text": reply})
    return reply


def _turn_text(state: State) -> str:
    lines = [f"Work: {state.title}", "", "Checklist (id: question -> answers so far):"]
    for item in CHECKLIST:
        got = state.answers[item.id]
        lines.append(f"- {item.id}: {item.question} -> " + ("; ".join(got) if got else "OPEN"))
    lines += ["", "Conversation:"]
    lines += [f"{m['role']}: {m['text']}" for m in state.messages]
    return "\n".join(lines)


class Incomplete(RuntimeError):
    """The SPEC cannot be written: required checklist items have no answer from the user."""


def render_spec(state: State) -> str:
    """The SPEC document. Refuses while any required item is open."""
    missing = state.open_items()
    if missing:
        raise Incomplete("the SPEC needs an answer from the user for: " + ", ".join(i.id for i in missing))
    out = [f"# SPEC: {state.title}", "",
           "Written by the JBI SPEC interview (R13). Every line under 'Behaviour' is the user's own words.",
           "Implementation, security design and architecture are for the DAG writer.", "",
           "## Behaviour (from the user)"]
    for item in CHECKLIST:
        out += ["", f"### {item.id}", f"_{item.question}_", ""]
        out += [f"- {a}" for a in state.answers[item.id]]
    out += ["", "## Suggestions the user was shown (input for the DAG writer, not decisions)", ""]
    out += [f"- [{s['for']}] {s['text']}" for s in state.suggestions] or ["- none"]
    out += ["", "## For the DAG writer", "",
            "- Choose the implementation, the data model, the security design and the architecture.",
            "- Keep every behaviour above. A behaviour that cannot be built is a question back to the user."]
    return "\n".join(out) + "\n"
