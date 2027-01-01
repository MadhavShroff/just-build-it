"""The report of a red acceptance run names the failed case, also when log lines fill its end (2026-12-28: W04-FX4)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import supervisor as sup_mod
from tests.test_services_round2b import _make_repo_with_origin, _make_supervisor

NOISE = "      at NestApplication.init (../../node_modules/@nestjs/core/nest-application.js:103:9)\n" * 400
JEST = "FAIL test/w04/a.e2e-spec.ts\n  ● W04-FX4 › the Library occurrence is admitted\n    Expected: admitted\n    Received: evaluating\n"
PLAYWRIGHT = "  1) [webkit] › e2e/a.spec.ts:95:5 › D09-T01 six kinds\n    TimeoutError: locator.click\n"


@pytest.mark.parametrize("failure, wanted", [
    (JEST, ["the Library occurrence is admitted", "Received: evaluating"]),
    (PLAYWRIGHT, ["D09-T01 six kinds", "TimeoutError: locator.click"]),
])
def test_the_findings_name_a_case_that_the_end_does_not_show(tmp_path: Path, failure: str, wanted: list[str]) -> None:
    _origin, repo, _base = _make_repo_with_origin(tmp_path)
    script = repo / "red.py"
    script.write_text(f'print("""{failure}{NOISE}Tests:       1 failed, 27 passed, 28 total"""); raise SystemExit(1)')
    sup, store = _make_supervisor(tmp_path, repo, [
        {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"],
         "acceptance": f"{sys.executable} red.py"}], rigor_level="vibe", name="failed-name")
    try:
        ok, detail = sup._run_acceptance_command(store.read("/plan/tasks/A"), repo)
        said = "\n".join(sup_mod._summarize_findings(detail))
        assert not ok and "1 failed, 27 passed" in said
        assert [w for w in wanted if w not in said] == []
        assert sup_mod._infra_fault("acceptance", detail) is None
    finally:
        store.close()
        sup.tracking.close()


def test_a_console_block_and_a_short_output_stay_as_they_are() -> None:
    noise = "  ● Console\n    console.error\n" + "x\n" * 9000
    assert sup_mod._acceptance_output(noise) == noise[-sup_mod.ACCEPTANCE_TAIL:]
    assert sup_mod._acceptance_output("FAIL a\n") == "FAIL a\n"
