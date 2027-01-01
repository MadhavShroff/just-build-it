"""The record of a test run in an ignored `.out/` folder stays in the worktree, and it enters no commit.

2027-01-01: W03-B8b ran a suite with 148 tests, and the fence wrote the failed record of an older run back."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from claude_mux_lite import __main__ as lite, harness as H
from jbi import worktrees as wt
from jbi.supervisor import _extract_ownership_gap_findings, _extract_widenable_paths, _gap_path_patterns

RECORD = "pkg/test/w05/.out/required-cases.json"
RUN = "yarn jest --config test/jest-w05.json 2>&1 | tail -50"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    wt.init_repo(root)
    write(root, {".gitignore": "**/.out/\nnode_modules/\n.env\n.jbi/\n*.log\n", "src/a.ts": "a\n", "pkg/x.ts": "x\n",
                 "kept/.out/tracked.json": "old\n"})
    wt.git(root, "add", "-f", "kept/.out/tracked.json")
    assert wt.commit_all(root, "seed")
    write(root, {RECORD: "old\n"})
    return root


def write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


def guard(root: Path, **kw) -> H.BashGuard:
    return H.BashGuard(root, ("src",), lambda p: p.startswith("src"), **kw)


@pytest.mark.parametrize("command", [RUN, f"cd pkg && {RUN}", "yarn jest | tee $TMPDIR/run.txt",
                                     "export TG_FEATURES=w05; yarn --silent jest a", f"npx --no-install jest a; cat {RECORD}",
                                     "rm -rf pkg/test/w05/.out && python3 -m pytest a", "yarn run test:e2e > $TMPDIR/o 2>&1"])
def test_the_record_of_a_run_stays_and_enters_no_commit(repo: Path, command: str) -> None:
    fence = guard(repo)
    write(repo, {RECORD: "new\n", "pkg/e2e/.out/first.json": "1\n"})
    assert fence.reconcile(command) == ([], [])
    assert fence.reconcile() == ([], [])                         # the last check of the tool server
    assert (repo / RECORD).read_text() == "new\n" and (repo / "pkg/e2e/.out/first.json").exists()
    write(repo, {"src/a.ts": "b\n"})
    assert wt.commit_all(repo, "work")
    assert wt.git(repo, "show", "--name-only", "--format=", "HEAD").split() == ["src/a.ts"]


@pytest.mark.parametrize("rel", ["kept/.out/tracked.json", "pkg/x.ts", "pkg/new.ts", "node_modules/a/.out/r.json", ".env",
                                 "pkg/.out/.env", ".jbi/.out/r.json", "pkg/run.log"])
def test_the_fence_still_takes_back_each_other_path(repo: Path, rel: str) -> None:
    before = (repo / rel).read_text() if (repo / rel).exists() else None
    if before is None and rel.startswith("node_modules"):
        write(repo, {"node_modules/a/.out/other.json": "o\n"})   # the fence compares a folder that is there
    fence = guard(repo)
    write(repo, {rel: "changed\n"})
    fence.reconcile(RUN)
    assert rel not in fence.records
    if not rel.startswith("node_modules"):                       # the fence reads no file of a dependency folder
        assert ((repo / rel).read_text() if (repo / rel).exists() else None) == before


@pytest.mark.parametrize("command", [
    f"echo ok > {RECORD}", f"cp src/a.ts {RECORD}", f"yarn jest; cp src/a.ts {RECORD}", "cd pkg/test/w05/.out && echo ok > r",
    f"bash -c 'echo ok > {RECORD}'", f"echo ok | tee {RECORD}", "bash src/forge.sh", "echo jest",
    f"yarn jest; sed -i s/a/b/ {RECORD}", f"yarn jest; cat src/a.ts > {RECORD}", f"yarn jest; python3 -m forge", None])
def test_a_shell_write_is_no_record_of_a_run(repo: Path, command: str | None) -> None:
    fence = guard(repo)
    write(repo, {RECORD: "forged\n"})
    assert fence.reconcile(command)[0] == [RECORD]
    assert (repo / RECORD).read_text() == "old\n"


def test_a_forged_record_goes_back_to_the_last_run(repo: Path) -> None:
    fence = guard(repo)
    write(repo, {RECORD: "new\n"})
    fence.reconcile(RUN)
    write(repo, {RECORD: "forged\n"})
    assert fence.reconcile(f"echo forged > {RECORD}")[0] == [RECORD]
    assert (repo / RECORD).read_text() == "new\n"


def test_the_acceptance_command_leaves_its_record(repo: Path) -> None:
    command = "bash pkg/verify.sh"
    fence = guard(repo, acceptance=command)
    write(repo, {RECORD: "new\n"})
    assert fence.reconcile(command) == ([], [])


def test_a_link_is_no_record_and_a_reader_keeps_none(repo: Path) -> None:
    fence = guard(repo)
    (repo / "pkg/test/w05/.out/link").symlink_to("/etc/hostname")
    fence.reconcile(RUN)
    assert not (repo / "pkg/test/w05/.out/link").is_symlink()
    reader = H.BashGuard(repo, (), lambda p: False)
    write(repo, {RECORD: "new\n"})
    assert reader.reconcile(RUN)[0] == [RECORD]


def test_the_parent_keeps_only_the_record_that_the_tool_server_saw(repo: Path, tmp_path: Path) -> None:
    tool, parent = guard(repo), guard(repo)
    write(repo, {RECORD: "new\n", "pkg/e2e/.out/b.json": "b\n"})
    tool.reconcile(RUN)
    status = tmp_path / "usage.mcp"
    status.write_text(json.dumps({"exit_code": 0, "records": {**tool.records, "pkg/x.ts": "sha:0"}}))
    write(repo, {"pkg/e2e/.out/b.json": "changed later\n", "pkg/x.ts": "changed\n"})
    lite.keep_records(parent, status)
    parent.reconcile()
    assert (repo / RECORD).read_text() == "new\n"
    assert not (repo / "pkg/e2e/.out/b.json").exists() and (repo / "pkg/x.ts").read_text() == "x\n"
    lite.keep_records(parent, tmp_path / "absent")               # a killed server leaves no file


def test_a_record_needs_no_ownership_and_no_slot_of_the_cap(repo: Path) -> None:
    for name in (RECORD, "pkg/test/w05/.out"):
        line = f"OUT_OF_SCOPE [{name}]: the record is old, and this path is not owned."
        assert _extract_widenable_paths(line, repo, ["pkg/src/a.ts"]) == []
        assert _extract_ownership_gap_findings(line, ["pkg/src/a.ts"], repo) == []
    both = f"OUT_OF_SCOPE [{RECORD}, pkg/x.ts]: both are old"
    assert _gap_path_patterns(both, ["pkg/src/a.ts"], repo) == ["pkg/x.ts"]
    tracked = "OUT_OF_SCOPE [kept/.out/tracked.json]: it is old"
    assert len(_extract_ownership_gap_findings(tracked, ["pkg/src/a.ts"], repo)) == 1
