"""Change D2: policy files reload without restart and keep the last valid value on parse error."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import model_slots, models, registry_tests
from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor


def _services_doc(memory_gb: float = 2.0, *, extra_worker: bool = False) -> dict:
    services: dict = {
        "api": {"kind": "process", "start": "true", "port": 18080, "memory_gb": memory_gb, "cpus": 1},
    }
    if extra_worker:
        services["worker"] = {"kind": "process", "start": "true", "port": 18081, "memory_gb": 1, "cpus": 1}
    return {"version": 1, "services": services}


def _build_running_supervisor(tmp_path: Path):
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    jbi_dir = repo / ".jbi"
    jbi_dir.mkdir(exist_ok=True)
    (jbi_dir / "additive-paths.json").write_text(json.dumps({"paths": ["src/a.ts"]}), encoding="utf-8")
    (jbi_dir / "services.json").write_text(json.dumps(_services_doc(2.0)), encoding="utf-8")
    (jbi_dir / "registry-tests.json").write_text(
        json.dumps({"groups": [{"cwd": "app", "runner": "jest", "when": ["app/"], "tests": ["src/reg.spec.ts"]}]}),
        encoding="utf-8",
    )
    caps_file = tmp_path / "model-caps.json"
    caps_file.write_text(json.dumps({"anthropic-glm-5-4": 3}), encoding="utf-8")

    sup, store = _make_supervisor(
        tmp_path,
        repo,
        [{"id": "T1", "title": "T1", "goal": "G", "deps": [], "owns": ["src/t1.ts"], "acceptance": "true"}],
        rigor_level="vibe",
        name="policy-reload",
        base_branch="develop",
        enable_agy=True,
    )
    sup.model_slots = model_slots.ModelSlotPool(slots_dir=tmp_path / "slots", caps_file=caps_file)
    sup.load_services_config()
    # Keep T1 paused so scheduler passes run without launching a worker thread.
    sup._task_update("T1", status="paused")
    return sup, store, repo, caps_file


def test_additive_paths_reloaded_without_restart(tmp_path: Path) -> None:
    """On a running supervisor, edited policy files take effect on the next pass without a restart."""
    sup, store, repo, caps_file = _build_running_supervisor(tmp_path)
    try:
        sup._admit()
        assert sup._additive_paths() == ("src/a.ts",)
        assert sup.services_config is not None
        assert sup.services_config.services["api"].memory_gb == 2.0
        assert "worker" not in sup.services_config.services

        # Edit additive-paths.json with the same mtime (different size) so mtime-only caches miss it.
        additive_file = repo / ".jbi" / "additive-paths.json"
        st_before = additive_file.stat()
        additive_file.write_text(json.dumps({"paths": ["src/a.ts", "src/b.ts"]}), encoding="utf-8")
        os.utime(additive_file, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))

        # Edit .jbi/services.json and model-caps.json while the supervisor is running.
        services_file = repo / ".jbi" / "services.json"
        services_file.write_text(json.dumps(_services_doc(6.0, extra_worker=True)), encoding="utf-8")
        caps_file.write_text(json.dumps({"anthropic-glm-5-4": 9}), encoding="utf-8")

        sup._admit()

        assert sup._additive_paths() == ("src/a.ts", "src/b.ts")
        assert sup.services_config is not None
        assert sup.services_config.services["api"].memory_gb == 6.0
        assert "worker" in sup.services_config.services
        assert sup.model_slots.caps()["anthropic-glm-5-4"] == 9

        # Removing a policy file restores the default of today.
        additive_file.unlink()
        sup._admit()
        assert sup._additive_paths() == ()
    finally:
        sup._stopping = "quit"
        store.close()
        sup.tracking.close()


def test_a_broken_policy_file_keeps_the_last_valid_value(tmp_path: Path) -> None:
    """Broken policy files keep their last valid values and write one warning per broken edit."""
    sup, store, repo, caps_file = _build_running_supervisor(tmp_path)
    try:
        sup._admit()
        assert sup._additive_paths() == ("src/a.ts",)
        assert sup.services_config is not None
        assert sup.services_config.services["api"].memory_gb == 2.0
        assert [g.tests for g in registry_tests.load(repo)] == [("src/reg.spec.ts",)]
        assert sup.model_slots.caps()["anthropic-glm-5-4"] == 3

        # Break every policy file on disk.
        additive_file = repo / ".jbi" / "additive-paths.json"
        services_file = repo / ".jbi" / "services.json"
        registry_file = repo / ".jbi" / "registry-tests.json"
        additive_file.write_text("{broken json", encoding="utf-8")
        services_file.write_text("{broken services", encoding="utf-8")
        registry_file.write_text("{broken registry", encoding="utf-8")
        caps_file.write_text("{broken caps", encoding="utf-8")

        # Three scheduler passes keep every last valid value and emit one warning per broken file.
        for _ in range(3):
            sup._admit()
            assert sup._additive_paths() == ("src/a.ts",)
            assert sup.services_config is not None
            assert sup.services_config.services["api"].memory_gb == 2.0
            assert [g.tests for g in registry_tests.load(repo)] == [("src/reg.spec.ts",)]
            assert sup.model_slots.caps()["anthropic-glm-5-4"] == 3

        warnings = [e for e in (store.read("/timeline") or []) if e.get("kind") == "policy"]
        assert len(warnings) == 4, [w["text"] for w in warnings]

        # A second distinct broken edit to additive-paths.json emits exactly one more warning.
        additive_file.write_text("{still broken json!!!", encoding="utf-8")
        sup._admit()
        sup._admit()
        assert sup._additive_paths() == ("src/a.ts",)
        warnings_after = [e for e in (store.read("/timeline") or []) if e.get("kind") == "policy"]
        assert len(warnings_after) == 5, [w["text"] for w in warnings_after]

        # Repairing the file loads the new valid set on the next pass.
        additive_file.write_text(json.dumps({"paths": ["src/fixed.ts"]}), encoding="utf-8")
        sup._admit()
        assert sup._additive_paths() == ("src/fixed.ts",)
    finally:
        sup._stopping = "quit"
        store.close()
        sup.tracking.close()


def test_models_catalog_reloads_and_keeps_last_valid_on_error(tmp_path: Path) -> None:
    """`jbi/data/models.json` reloads without restart and keeps the last valid catalog on parse error."""
    cat_file = tmp_path / "models.json"
    doc = json.loads(models.CATALOG_PATH.read_text(encoding="utf-8"))
    cat_file.write_text(json.dumps(doc), encoding="utf-8")
    warned: list[str] = []

    with mock.patch.object(models, "CATALOG_PATH", cat_file):
        before = models.reviewer_overrides()
        assert before["review-ds-1"] == ("glm", "anthropic-glm-5-3")

        doc["reviewers"]["review-ds-1"] = {"provider": "agy", "model": "gemini-4-neon-high"}
        cat_file.write_text(json.dumps(doc), encoding="utf-8")
        assert models.reviewer_overrides()["review-ds-1"] == ("agy", "gemini-4-neon-high")

        cat_file.write_text("{broken catalog", encoding="utf-8")
        assert models.catalog(warn=warned.append)["reviewers"]["review-ds-1"]["model"] == "gemini-4-neon-high"
        assert models.catalog(warn=warned.append)["reviewers"]["review-ds-1"]["model"] == "gemini-4-neon-high"
        assert len(warned) == 1
