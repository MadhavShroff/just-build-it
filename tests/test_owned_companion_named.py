"""An agent that stops for a file it already owns by the companion rule gets that file in its owns list."""
from __future__ import annotations

import tempfile
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, supervisor
from jbi.supervisor import _extract_ownership_gap_findings, _unlisted_owned_gap_paths
from tests.test_runtime import RunFixture, task as make_task

SPEC = "src/boot/__tests__/startup.service.spec.ts"
OWNS = ["src/boot/startup.service.ts"]
DETAIL = f"OUT_OF_SCOPE [{SPEC}]: `messageIndexes` (line 1340) hardcodes the live indexes."


def _tree(root: Path) -> Path:
    (root / SPEC).parent.mkdir(parents=True)
    (root / SPEC).write_text("it('a', () => {});\n")
    (root / OWNS[0]).write_text("export const a = 1;\n")
    return root


def test_a_companion_spec_is_no_gap_but_it_is_reported_as_unlisted():
    with tempfile.TemporaryDirectory() as td:
        root = _tree(Path(td))
        assert _extract_ownership_gap_findings(DETAIL, OWNS, root) == []
        assert _unlisted_owned_gap_paths(DETAIL, OWNS, root) == [SPEC]
        assert _unlisted_owned_gap_paths("acceptance: - " + DETAIL, OWNS, root) == [SPEC]
        # Named already, not owned, missing, or only mentioned in prose: nothing to add.
        assert _unlisted_owned_gap_paths(DETAIL, [*OWNS, SPEC], root) == []
        assert _unlisted_owned_gap_paths(DETAIL, ["src/other.ts"], root) == []
        assert _unlisted_owned_gap_paths("OUT_OF_SCOPE [src/boot/__tests__/startup.service.x.spec.ts]: y", OWNS, root) == []
        assert _unlisted_owned_gap_paths(f"see {SPEC}", OWNS, root) == []


class TheFailedStageNamesTheFile(RunFixture):
    def test_the_next_attempt_has_the_file_and_no_attempt_is_counted(self):
        sup = self.make([make_task("a", owns=list(OWNS))], rigor="vibe")
        calls = []

        def run_stage(task_, stage, level, worktree, findings):
            if stage.role != "implement":
                return True, "ok", "sim"
            calls.append(list(self.store.read("/plan/tasks/a/owns")))
            if len(calls) == 1:
                _tree(Path(worktree))
                return False, DETAIL, "sim"
            sup._stopping = "quit"
            return False, "stop here", "sim"

        sup._run_stage = run_stage
        sup.start_execution()
        from tests.test_runtime import wait_for
        self.assertTrue(wait_for(lambda: len(calls) >= 2, 20), self.store.read("/plan/tasks/a"))
        self.assertNotIn(SPEC, calls[0])
        self.assertIn(SPEC, calls[1])
        self.assertEqual(int(self.store.read("/plan/tasks/a/attempts") or 0), 0)


def test_the_brief_tells_the_agent_about_the_tests_of_an_owned_file():
    assert "You also own the tests of an owned file" in Path(briefs.__file__).read_text(encoding="utf-8")
    assert supervisor._is_protected_infra_path(".github/workflows/ci.yml")


def test_each_common_way_to_write_a_gap_is_read():
    """Bold marks and a bullet after the stage name hid the gap, so the same attempt ran again."""
    for line in ("test-audit: - OUT_OF_SCOPE [src/b.ts]: x", "test-audit: OUT_OF_SCOPE [src/b.ts]: x",
                 "- **OUT_OF_SCOPE [src/b.ts]**: x", "**OUT_OF_SCOPE [src/b.ts]:** x", "> - OUT_OF_SCOPE [src/b.ts]: x"):
        assert _extract_ownership_gap_findings(line, ["src/a.ts"]) == ["OUT_OF_SCOPE [src/b.ts]: x"], line
    for line in ("**OUT_OF_SCOPE: none.**", "- **OUT_OF_SCOPE**: none", "test-audit: - OUT_OF_SCOPE: none"):
        assert _extract_ownership_gap_findings(line, ["src/a.ts"]) == [], line


def test_words_between_the_paths_of_a_bracket_do_not_hide_a_path():
    """2026-12-25: I04-B5d got both files and stopped, because "and probably <path>" was no path."""
    line = "OUT_OF_SCOPE [src/b.ts, and probably src/c.ts:12]: nothing runs it."
    assert _extract_ownership_gap_findings(line, ["src/b.ts", "src/c.ts"]) == []
    assert len(_extract_ownership_gap_findings(line, ["src/b.ts"])) == 1
    assert supervisor._bracket_paths("`src/a b.ts`, src/c.ts and src/d.ts:3-9") == ["src/a b.ts", "src/c.ts", "src/d.ts"]
    assert supervisor._bracket_paths("src/v{2-21,31,35}.spec.ts, src/d.ts") == ["src/v*.spec.ts", "src/d.ts"]
    assert supervisor._gap_path_patterns(line, ["src/a.ts"]) == ["src/b.ts", "src/c.ts"]
