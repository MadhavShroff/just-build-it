"""The findings of a failed jest run keep the values that differ (2026-12-26, W05-B7)."""
import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import supervisor

# The shape of the W05-T19 failure: the changed values stand five lines under "Error".
DIFF = """FAIL test/w05/model-admission.e2e-spec.ts (264.98 s)
  ● W05-T19 chat turns take one slot each

    expect(received).toMatchObject(expected)

    - Expected  - 1
    + Received  + 1

      Object {
        "body": Object {
          "a": 1,
        },
    -   "status": 202,
    +   "status": 503,
      }

      114 |       input('chat-1', 'lilacs'),
    > 116 |     expect(first).toMatchObject({ status: 202 });

      at Object.toMatchObject (test/w05/model-admission.e2e-spec.cases.ts:116:19)
"""


def test_the_values_of_a_jest_diff_stay():
    detail = "\n".join(f"head {i}" for i in range(80)) + "\n" + DIFF + "\n".join(f"tail {i}" for i in range(80))
    kept = supervisor._summarize_findings(detail)
    assert '    -   "status": 202,' in kept
    assert '    +   "status": 503,' in kept
    assert len(kept) <= 100


def test_a_long_diff_does_not_pass_the_limit():
    many = "    - Expected  - 90\n    + Received  + 90\n\n" + "\n".join(f"    -   {i}," for i in range(90))
    kept = supervisor._summarize_findings("\n".join(f"h {i}" for i in range(80)) + "\n" + many + "\nt" * 80)
    assert len(kept) <= 100


def test_a_list_outside_a_diff_is_not_a_diff():
    assert supervisor._jest_diff_lines(["- one", "- two", "+ three"]) == set()
