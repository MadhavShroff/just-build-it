from __future__ import annotations

from pathlib import Path

from jbi import ci_adapter, dag_lint
from jbi.supervisor import _is_suspected_unrelated_w01_flake


def test_extract_evidence_failures_from_dir_capped_at_25(tmp_path: Path) -> None:
    ev_dir = tmp_path / "ci-conductor-job99"
    ev_dir.mkdir()
    lines = ["info: starting suite"]
    for i in range(40):
        lines.append(f"AssertionError: expected {i} to equal {i + 1}")
    (ev_dir / "run.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    extracted = ci_adapter.extract_evidence_failures(str(ev_dir), max_lines=25)
    assert len(extracted) == 25
    assert all("AssertionError:" in ln for ln in extracted)


def test_extract_evidence_failures_resolves_by_job_id(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    ev_dir = tmp_path / ".tangram-dev" / "evidence" / "ci-conductor-abc123"
    ev_dir.mkdir(parents=True)
    (ev_dir / "run.log").write_text(
        "PASS src/ok.spec.ts\n"
        "FAIL src/privacy/pii.spec.ts\n"
        "  ● delete flow › attests deletion\n"
        "    Error: missing registry entry\n",
        encoding="utf-8",
    )

    findings = ci_adapter.format_failure_findings({
        "verdict": "RED",
        "job_id": "abc123",
        "failed_gates": ["backend-unit"],
    })
    joined = "\n".join(findings)
    assert "FAIL src/privacy/pii.spec.ts" in joined
    assert "● delete flow › attests deletion" in joined
    assert "Error: missing registry entry" in joined


def test_extract_evidence_failures_from_text_inline_path(tmp_path: Path) -> None:
    ev_dir = tmp_path / "evidence" / "ci-conductor-xyz789"
    ev_dir.mkdir(parents=True)
    (ev_dir / "run.log").write_text(
        "FAIL src/p02/p02-snapshot-promotion.spec.ts\n"
        "  Error: snapshot mismatch\n",
        encoding="utf-8",
    )
    text = f"CI RED (job xyz789)\nsee {ev_dir}/run.log for details"
    extracted = ci_adapter.extract_evidence_failures_from_text(text, max_lines=25)
    assert any("FAIL src/p02/p02-snapshot-promotion.spec.ts" in ln for ln in extracted)
    assert any("Error: snapshot mismatch" in ln for ln in extracted)


def test_suspected_unrelated_w01_flake_detection() -> None:
    detail_only_w01 = "CI RED (job j1)\nfailed_gates: w01-browser\nError: timeout"
    assert _is_suspected_unrelated_w01_flake(detail_only_w01, ["src/privacy/pii-inventory.ts"]) is True
    assert _is_suspected_unrelated_w01_flake(detail_only_w01, ["e2e/w01/login.spec.ts"]) is False
    assert _is_suspected_unrelated_w01_flake(detail_only_w01, ["tangram-ui/e2e/w01/chat.spec.ts"]) is False

    detail_multi = "CI RED (job j2)\nfailed_gates: w01-browser, backend-unit"
    assert _is_suspected_unrelated_w01_flake(detail_multi, ["src/privacy/pii-inventory.ts"]) is False

    detail_other = "CI RED (job j3)\nfailed_gates: backend-unit"
    assert _is_suspected_unrelated_w01_flake(detail_other, ["src/privacy/pii-inventory.ts"]) is False


def test_dag_lint_owns_pairing_warnings() -> None:
    pii_missing = {
        "id": "T1",
        "owns": ["tangram-backend/src/privacy/pii-inventory.ts"],
    }
    findings = dag_lint.owns_pairing_warnings(pii_missing)
    assert len(findings) == 1
    assert findings[0].code == "L031"
    assert "deletion-attestation.registry.ts" in findings[0].message
    assert dag_lint.severity(findings[0], 1) == dag_lint.WARNING
    assert dag_lint.severity(findings[0], 2) == dag_lint.WARNING

    pii_paired = {
        "id": "T1",
        "owns": [
            "tangram-backend/src/privacy/pii-inventory.ts",
            "tangram-backend/src/privacy/deletion-attestation.registry.ts",
        ],
    }
    assert dag_lint.owns_pairing_warnings(pii_paired) == []

    p02_missing = {
        "id": "T2",
        "owns": ["tangram-backend/src/p02/p02-store-path.ts"],
    }
    p02_findings = dag_lint.owns_pairing_warnings(p02_missing)
    assert len(p02_findings) == 1
    assert p02_findings[0].code == "L031"
    assert "p02-snapshot-promotion.spec.ts" in p02_findings[0].message

    p02_paired = {
        "id": "T2",
        "owns": [
            "tangram-backend/src/p02/p02-store-path.ts",
            "tangram-backend/src/p02/p02-snapshot-promotion.spec.ts",
        ],
    }
    assert dag_lint.owns_pairing_warnings(p02_paired) == []
