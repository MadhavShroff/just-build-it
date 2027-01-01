"""No brief hides a finding: a cut finding gets no repair, and the next review fails on it again."""
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs

TASK = {"id": "a", "title": "A", "goal": "G", "owns": ["src/a.ts"], "acceptance": "true", "deps": []}
MANY = [f"finding {n} of the review" for n in range(100)]


def _render(**kw):
    return briefs.render(task=TASK, attempt=3, receipt=Path("/tmp/receipt.md"), **kw)


def test_the_implementer_gets_each_finding():
    text = _render(role="implement", stage="implement", findings=MANY)
    assert [f for f in MANY if f"- {f}\n" not in text] == []
    assert "left out" not in text


def test_the_next_reviewer_gets_each_prior_finding():
    text = _render(role="review", stage="review-cascade", delta_from="a" * 40, prior_review_findings=MANY)
    assert [f for f in MANY if f"- {f}\n" not in text] == []
