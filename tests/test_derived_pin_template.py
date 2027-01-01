"""The all-zero template of a derived pin wins a merge conflict on either side (2026-12-25: A02-FX1)."""
import json

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi.worktrees import DERIVED_PIN_KEYS, _resolve_derived_pin_text

KEYS = next(iter(DERIVED_PIN_KEYS.values()))
ZERO, REAL, OTHER = "0" * 64, "a" * 64, "b" * 64
DIGEST = {ZERO: "c" * 64, REAL: "d" * 64, OTHER: "e" * 64}


def _conflict(ours: str, theirs: str) -> str:
    def block(key: str, a: str, b: str, comma: str) -> str:
        return (f'<<<<<<< HEAD\n    "{key}": "{a}"{comma}\n=======\n    "{key}": "{b}"{comma}\n>>>>>>> origin/develop\n')
    return ('{\n  "manifest": {\n' + block("storeRegistryHash", ours, theirs, ",") + '    "environment": "live"\n  },\n'
            + block("manifestDigest", DIGEST[ours], DIGEST[theirs], "") + '}\n')


def _values(ours: str, theirs: str) -> tuple[str, str]:
    doc = json.loads(_resolve_derived_pin_text(_conflict(ours, theirs), KEYS))
    return doc["manifest"]["storeRegistryHash"], doc["manifestDigest"]


def test_the_template_of_the_branch_wins() -> None:
    assert _values(ZERO, REAL) == (ZERO, DIGEST[ZERO])


def test_the_template_of_develop_wins() -> None:
    assert _values(REAL, ZERO) == (ZERO, DIGEST[ZERO])


def test_two_computed_hashes_take_the_incoming_side() -> None:
    assert _values(REAL, OTHER) == (OTHER, DIGEST[OTHER])
