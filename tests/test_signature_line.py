"""A repeated finding is the same finding, not the same opening sentence of a reviewer."""
import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi.supervisor import _signature_line

INTRO = "test-audit: I reviewed `7050c10a6c..67d5a7190` by reading only. I ran no tests and edited nothing."


def test_two_reviews_with_one_opening_and_different_findings_differ():
    first = [INTRO, "**Findings**", "- **HIGH, unknown manifest becomes no dependencies**: the bytes leak"]
    second = [INTRO, "**Findings**", "- **MEDIUM, D09-T05: the rule also blocks ordinary images** (`a.ts:109`)"]
    assert _signature_line(first) != _signature_line(second)
    assert "ordinary images" in _signature_line(second)


def test_the_same_finding_stays_the_same():
    one = "- [HIGH] Prior finding NOT RESOLVED: `x.spec.ts:30`. The order test proves nothing."
    assert _signature_line([INTRO, one]) == _signature_line(["Another opening sentence.", one]) == one


def test_a_resolved_finding_and_a_denied_severity_are_no_failure():
    open_one = "- MEDIUM, OPEN: `Meta` can bring in a record that has no grant"
    done = "- **HIGH, unknown manifest becoming no dependencies: the leak is resolved.**"
    assert _signature_line(["I found no HIGH or CRITICAL findings in this part of the diff.", done, open_one]) == open_one


def test_a_failure_with_no_severity_keeps_its_first_line():
    assert _signature_line(["registry tests failed (exit 1): scripts/e01-census.mjs", "x"]).startswith("registry")
    assert _signature_line([]) == ""
