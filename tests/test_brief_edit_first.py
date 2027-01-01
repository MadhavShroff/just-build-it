"""An implementer that gets findings starts with an edit (2026-12-27: three sessions only read)."""
from __future__ import annotations

from pathlib import Path

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs

TASK = {"id": "T1", "title": "T1", "goal": "G", "owns": ["src/a.ts"], "acceptance": "true"}


def _brief(role: str, findings: list[str], **task) -> str:
    return briefs.render(task={**TASK, **task}, role=role, stage=role, attempt=1, receipt=Path("/r.txt"),
                         findings=findings)


@pytest.mark.parametrize("extra", [{}, {"spec_details": [f"detail {i}" for i in range(120)]}])      # whole and cut
def test_findings_come_with_the_order_to_edit_first(extra: dict) -> None:
    lines = _brief("implement", ["src/a.ts:4 replace x with y"], **extra).splitlines()
    at = lines.index("## Findings from the last attempt")
    assert lines[at + 1] == briefs.EDIT_FIRST_RULE
    assert "src/a.ts:4" in lines[at + 2]


def test_a_first_attempt_and_a_reviewer_get_no_such_order() -> None:
    assert briefs.EDIT_FIRST_RULE not in _brief("implement", [])
    assert briefs.EDIT_FIRST_RULE not in _brief("review", ["one"])
