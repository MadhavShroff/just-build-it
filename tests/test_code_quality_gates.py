"""Unit tests for P1-P6 code quality gates, briefs upgrades, and dag_lint L032."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, dag_lint, guards


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _init_git_repo(repo: Path) -> None:
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")


def test_p1_function_length_and_complexity_py_and_ts(tmp_path: Path) -> None:
    # Python function > 200 lines and high complexity
    py_body = "\n".join(f"    x += {i}" for i in range(205))
    py_complex = "\n".join(f"    if x == {i}:\n        return {i}" for i in range(17))
    py_file = tmp_path / "src" / "long_mod.py"
    py_file.parent.mkdir(parents=True)
    py_file.write_text(
        f"def too_long(x):\n{py_body}\n    return x\n\n"
        f"def too_complex(x):\n{py_complex}\n    return -1\n",
        encoding="utf-8",
    )

    # TypeScript function > 200 lines and high complexity
    ts_body = "\n".join(f"  total += {i};" for i in range(205))
    ts_complex = "\n".join(f"  if (x === {i}) return {i};" for i in range(17))
    ts_file = tmp_path / "src" / "long_mod.ts"
    ts_file.write_text(
        f"export function tooLong(total: number) {{\n{ts_body}\n  return total;\n}}\n\n"
        f"export function tooComplex(x: number) {{\n{ts_complex}\n  return -1;\n}}\n",
        encoding="utf-8",
    )

    findings = guards.check_code_quality(tmp_path, ["src/long_mod.py", "src/long_mod.ts"])
    assert any("src/long_mod.py:1: function 'too_long' is" in f for f in findings)
    assert any("src/long_mod.py:" in f and "cyclomatic complexity" in f for f in findings)
    assert any("src/long_mod.ts:1: function 'tooLong' is" in f for f in findings)
    assert any("src/long_mod.ts:" in f and "cyclomatic complexity" in f for f in findings)


def test_p1_function_length_limit_is_200_lines(tmp_path: Path) -> None:
    # Founder order 2026-12-24: the limit is 200 lines. A function of 150 lines broke the old
    # limit of 100. It passes now. A function of 201 lines still fails, and the finding names 200.
    src = tmp_path / "src" / "sized.ts"
    src.parent.mkdir(parents=True)

    within = "\n".join(f"  total += {i};" for i in range(150))
    src.write_text(f"export function withinLimit(total: number) {{\n{within}\n  return total;\n}}\n", encoding="utf-8")
    findings = guards.check_code_quality(tmp_path, ["src/sized.ts"])
    assert not any("function 'withinLimit' is" in f for f in findings), findings

    over = "\n".join(f"  total += {i};" for i in range(200))
    src.write_text(f"export function overLimit(total: number) {{\n{over}\n  return total;\n}}\n", encoding="utf-8")
    findings = guards.check_code_quality(tmp_path, ["src/sized.ts"])
    assert any("src/sized.ts:1: function 'overLimit' is" in f and "(max 200)" in f for f in findings), findings


def test_p1_new_file_and_large_append_limits(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    existing = tmp_path / "src" / "big.ts"
    existing.parent.mkdir(parents=True)
    existing.write_text("\n".join(f"export const v{i} = {i};" for i in range(810)) + "\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "init")

    # Append > 150 lines to existing > 800-line file
    extra = "\n".join(f"export const e{i} = {i};" for i in range(160)) + "\n"
    existing.write_text(existing.read_text(encoding="utf-8") + extra, encoding="utf-8")

    # New file > 450 lines
    new_file = tmp_path / "src" / "brand_new.ts"
    new_file.write_text("\n".join(f"export const n{i} = {i};" for i in range(460)) + "\n", encoding="utf-8")

    findings = guards.check_code_quality(tmp_path, ["src/big.ts", "src/brand_new.ts"])
    assert any("src/big.ts:1: appended 160 lines to 810-line file" in f for f in findings)
    assert any("src/brand_new.ts:1: new file has 460 lines" in f for f in findings)


def test_p1_intra_diff_copy_paste(tmp_path: Path) -> None:
    dup_block = "\n".join([
        "  const normalizedTenant = String(input.tenantId).trim().toLowerCase();",
        "  const normalizedProject = String(input.projectId).trim().toLowerCase();",
        "  const cacheKey = `${normalizedTenant}:${normalizedProject}:summary`;",
        "  const cachedValue = await cacheStore.get(cacheKey);",
        "  if (cachedValue !== null && cachedValue !== undefined) {",
        "    return JSON.parse(cachedValue) as SummaryRecord;",
    ])
    a = tmp_path / "src" / "a.ts"
    b = tmp_path / "src" / "b.ts"
    a.parent.mkdir(parents=True)
    a.write_text(f"export async function loadA(input: any, cacheStore: any) {{\n{dup_block}\n  }}\n  return null;\n}}\n", encoding="utf-8")
    b.write_text(f"export async function loadB(input: any, cacheStore: any) {{\n{dup_block}\n  }}\n  return null;\n}}\n", encoding="utf-8")

    findings = guards.check_code_quality(tmp_path, ["src/a.ts", "src/b.ts"])
    assert any("duplicated 6+ consecutive lines" in f for f in findings)


def test_p1_await_in_loop_and_mongoose_find_scoped_to_non_test(tmp_path: Path) -> None:
    src_file = tmp_path / "src" / "service.ts"
    src_file.parent.mkdir(parents=True)
    src_file.write_text(
        "export async function run(items: string[], model: any, em: any) {\n"
        "  for (const id of items) {\n"
        "    await fetchItem(id);\n"
        "  }\n"
        "  for (const id of items) { // sequential-ok: rate limited\n"
        "    await fetchItem(id);\n"
        "  }\n"
        "  const all = await model.find({ tenantId: 't1' });\n"
        "  const bounded = await model.find({ tenantId: 't1' }).limit(20);\n"
        "  const arrHit = items.find((item) => item === 'x');\n"
        "  const ormRows = await em.fork().find(CalendarEvent, { tenantId: 't1' });\n"
        "  return { all, bounded, arrHit, ormRows };\n"
        "}\n",
        encoding="utf-8",
    )
    long_test_body = "\n".join(f"  expect({i}).toBe({i});" for i in range(220))
    test_file = tmp_path / "src" / "service.spec.ts"
    test_file.write_text(
        src_file.read_text(encoding="utf-8")
        + f"\nexport function registerCases() {{\n{long_test_body}\n}}\n",
        encoding="utf-8",
    )

    findings = guards.check_code_quality(tmp_path, ["src/service.ts", "src/service.spec.ts"])
    assert any("src/service.ts:3: await inside loop" in f for f in findings)
    assert not any("src/service.ts:6:" in f for f in findings)
    assert any("src/service.ts:8: Mongoose .find() without .limit()" in f for f in findings)
    assert not any("src/service.ts:9:" in f for f in findings)
    assert not any("src/service.ts:10:" in f for f in findings)
    assert not any("src/service.ts:11:" in f for f in findings)
    assert not any("src/service.spec.ts:" in f for f in findings)


def test_p2_workspace_commands_json_valid() -> None:
    path = Path("/home/madhavshroff/tangram-workspace/.jbi/commands.json")
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    for key in ("build", "lint", "test", "format_check"):
        assert isinstance(data.get(key), str) and data[key].strip()


def test_p3_discover_shared_helpers_subpackage_and_exemplars(tmp_path: Path) -> None:
    (tmp_path / "tangram-backend/nest-backend/src/shared").mkdir(parents=True)
    (tmp_path / "tangram-backend/nest-backend/src/shared/scope.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (tmp_path / "tangram-ui/lib").mkdir(parents=True)
    (tmp_path / "tangram-ui/lib/req.ts").write_text("export const y = 2;\n", encoding="utf-8")
    (tmp_path / ".jbi").mkdir(parents=True)
    (tmp_path / ".jbi/exemplars.json").write_text(
        json.dumps({
            "tangram-backend": ["tangram-backend/nest-backend/src/shared/scope.ts"],
            "tangram-ui": ["tangram-ui/lib/req.ts"],
        }),
        encoding="utf-8",
    )

    backend_helpers = briefs.discover_shared_helpers(
        tmp_path,
        owns=["tangram-backend/nest-backend/src/projects/projects.service.ts"],
    )
    assert "exemplar: tangram-backend/nest-backend/src/shared/scope.ts" in backend_helpers
    assert "tangram-backend/nest-backend/src/shared/scope.ts" in backend_helpers
    assert not any("tangram-ui/" in h for h in backend_helpers)


def test_p3_build_shared_diff_block_prepends_file_index_when_truncated(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    (tmp_path / "a.ts").write_text("export const a = 1;\n", encoding="utf-8")
    (tmp_path / "b.ts").write_text("export const b = 1;\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "base")

    (tmp_path / "a.ts").write_text("\n".join(f"export const a{i} = {i};" for i in range(40)) + "\n", encoding="utf-8")
    (tmp_path / "b.ts").write_text("\n".join(f"export const b{i} = {i};" for i in range(40)) + "\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "change")

    block = briefs.build_shared_diff_block(tmp_path, "HEAD~1", max_chars=450)
    assert "Complete Per-File Diff Index" in block
    assert "- a.ts (" in block
    assert "- b.ts (" in block
    assert "diff truncated" in block


def test_p4_role_directives_grounded_and_open_phrasing() -> None:
    _, review_text = briefs.step_directive("review", "review-cascade", base_branch="develop")
    _, security_text = briefs.step_directive("security", "security", base_branch="develop")
    assert "Assess the diff against develop" in review_text
    assert "cohesion" in review_text and "DRY" in review_text and "SOLID" in review_text and "N+1" in review_text
    assert "Assess the diff against develop" in security_text
    assert "tenant/project scoping" in security_text
    assert "fail-closed authz guards" in security_text
    assert "DTO validation" in security_text


def test_p6_dag_lint_l032_god_file_warning() -> None:
    tree = dag_lint.Tree.from_files([
        "tangram-backend/nest-backend/src/platform-direct/platform-direct-handler.registrar.ts",
        "tangram-backend/nest-backend/src/platform-direct/calendar.handler.ts",
    ])
    task_bad = {
        "id": "T1",
        "owns": ["tangram-backend/nest-backend/src/platform-direct/platform-direct-handler.registrar.ts"],
        "acceptance": "true",
    }
    task_ok = {
        "id": "T2",
        "owns": [
            "tangram-backend/nest-backend/src/platform-direct/platform-direct-handler.registrar.ts",
            "tangram-backend/nest-backend/src/platform-direct/calendar.handler.ts",
        ],
        "acceptance": "true",
    }
    bad_findings = [f for f in dag_lint.lint_tasks([task_bad], tree) if f.code == "L032"]
    ok_findings = [f for f in dag_lint.lint_tasks([task_ok], tree) if f.code == "L032"]
    assert len(bad_findings) == 1
    assert dag_lint.severity(bad_findings[0], 2) == dag_lint.WARNING
    assert ok_findings == []


def test_the_reason_of_a_long_await_can_be_on_its_last_line(tmp_path: Path) -> None:
    src = tmp_path / "src" / "s.ts"
    src.parent.mkdir(parents=True)
    body = ("export async function run(rows: string[]) {\n  for (const row of rows) {\n"
            "    await store.update(row, {\n      done: true,\n    });%s\n    await other(row);%s\n  }\n}\n")
    src.write_text(body % (" // sequential-ok: order matters", " // sequential-ok: order matters"))
    assert not [f for f in guards.check_code_quality(tmp_path, ["src/s.ts"]) if "await inside loop" in f]
    src.write_text(body % ("", " // sequential-ok: this reason belongs to the second call"))
    found = [f for f in guards.check_code_quality(tmp_path, ["src/s.ts"]) if "await inside loop" in f]
    assert len(found) == 1 and "s.ts:3:" in found[0]
