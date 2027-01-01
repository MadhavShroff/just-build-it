"""Unit tests for general JBI self-healing: declared service auto-grant and stale symlink node_modules repair."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import supervisor as sup_mod
from jbi import worktrees as wt_mod
from jbi.store import Store


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for args in (
        ["init", "-q", "-b", "develop"],
        ["config", "user.email", "t@t"],
        ["config", "user.name", "t"],
    ):
        subprocess.run(["git", "-C", str(path), *args], check=True)
    (path / ".gitignore").write_text("node_modules/\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "init"], check=True)
    return path


class GeneralSelfHealTests(unittest.TestCase):
    def test_extract_missing_declared_services_from_service_gap(self) -> None:
        detail = (
            'OUT_OF_SCOPE [.jbi/services.json / task-brief-services]: '
            'services(action="status") returns "this task has no services; the brief grants none", '
            "mongod/mongosh/mongodump/mongorestore/minio are absent"
        )
        available = ["mongo", "redis", "minio", "typst"]
        got = sup_mod._extract_missing_declared_services(detail, [], available)
        self.assertEqual(got, ["mongo", "minio"])
        # Already granted services are skipped.
        self.assertEqual(sup_mod._extract_missing_declared_services(detail, ["mongo"], available), ["minio"])
        # Unrelated failure without service-gap phrase grants nothing.
        self.assertEqual(sup_mod._extract_missing_declared_services("mongod timed out in test", [], available), [])

    def test_answer_grant_services_updates_task_and_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(
                Path(tmp) / "run.db",
                initial={
                    "run": {"id": "r-test"},
                    "plan": {"tasks": {"R01-B7": {"status": "request", "services": None, "deps": []}}},
                    "requests": {"r-1": {"task": "R01-B7", "status": "open"}},
                    "timeline": [],
                },
            )
            sup = object.__new__(sup_mod.Supervisor)
            sup.store = store
            sup.tracking = SimpleNamespace(fleet=lambda: {"tasks": []})
            sup.services_config = SimpleNamespace(services={"mongo": {}, "redis": {}, "minio": {}})
            calls: list[tuple[str, str]] = []
            sup.control = lambda tid, action: calls.append((tid, action))  # type: ignore[method-assign]

            sup.answer("r-1", "grant-services: mongo, redis, minio, unknown_svc")
            self.assertEqual(store.read("/plan/tasks/R01-B7/services"), ["mongo", "redis", "minio"])
            self.assertEqual(calls, [("R01-B7", "retry")])

    def test_link_ignored_deps_repairs_stale_unmarked_symlink_dir_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _init_repo(root / "repo")
            (repo / "node_modules" / "pkg-a").mkdir(parents=True)
            (repo / "node_modules" / "pkg-a" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
            (repo / "app" / "node_modules" / "pkg-b").mkdir(parents=True)
            (repo / "app" / "node_modules" / "pkg-b" / "index.js").write_text("module.exports = 2;\n", encoding="utf-8")

            wt = root / "wt"
            subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b", "t1", str(wt)], check=True)
            (wt / "app").mkdir(parents=True, exist_ok=True)

            # Case 1: Stale unmarked symlink-only dir pointing to dead location -> must self-heal.
            stale = wt / "node_modules"
            stale.mkdir()
            os.symlink("/nonexistent/dead/pkg-a", stale / "pkg-a")

            # Case 2: Real installed node_modules containing a real file -> must NOT be deleted.
            real_nm = wt / "app" / "node_modules"
            real_nm.mkdir(parents=True)
            (real_nm / "real-file.txt").write_text("keep me\n", encoding="utf-8")

            marker_dirs: list[str] = []
            wt_mod._link_ignored_deps(repo, wt, [], marker_dirs)

            # Stale symlink dir was repaired with marker and valid target under repo.
            self.assertIn("node_modules", marker_dirs)
            self.assertTrue((stale / ".jbi-linked-deps").is_file())
            self.assertEqual(os.path.realpath(stale / "pkg-a"), os.path.realpath(repo / "node_modules" / "pkg-a"))
            # Real install was untouched.
            self.assertNotIn("app/node_modules", marker_dirs)
            self.assertTrue((real_nm / "real-file.txt").is_file())

    def test_start_task_services_rolls_back_on_gate_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = _init_repo(Path(tmp) / "repo")
            store = Store(
                Path(tmp) / "run.db",
                initial={
                    "run": {"id": "r-test"},
                    "plan": {"tasks": {"W02-B5": {"status": "running", "services": ["mongo", "redis"]}}},
                    "timeline": [],
                },
            )
            running: dict[str, set[str]] = {}
            ended: list[str] = []

            class FakeServices:
                def running(self) -> dict[str, set[str]]:
                    return {k: set(v) for k, v in running.items()}

                def up(self, tid: str, names: list[str], *_args, **_kw) -> None:
                    for n in names:
                        if n == "redis":
                            raise sup_mod.services_mod.ServiceError(
                                "GATE refused jbi-svc-W02-B5-redis: rejected: cpus 1.0 exceeds free CPU budget 0"
                            )
                        running.setdefault(tid, set()).add(n)

                def end_task(self, tid: str) -> None:
                    ended.append(tid)
                    running.pop(tid, None)

            sup = object.__new__(sup_mod.Supervisor)
            sup.store = store
            sup.services = FakeServices()
            spec = {"kind": "process", "start": "true"}
            sup.services_config = sup_mod.services_mod.parse_config({"version": 1, "services": {
                "mongo": {**spec, "port": 27017}, "redis": {**spec, "port": 6379}}})
            sup._service_up_lock = sup_mod.threading.Lock()

            failed = sup._start_task_services("W02-B5", repo)
            self.assertIsNotNone(failed)
            self.assertIn("GATE refused", failed or "")
            # Partial `mongo` container MUST be rolled back immediately.
            self.assertEqual(ended, ["W02-B5"])
            self.assertEqual(running.get("W02-B5", set()), set())

    def test_extract_ownership_gap_ignores_parked_workflows(self) -> None:
        detail = (
            "OUT_OF_SCOPE [.github/workflows-parked/tests.yml]: legacy parked workflow\n"
            "OUT_OF_SCOPE [tangram-backend/src/real.ts]: real unowned file\n"
        )
        gaps = sup_mod._extract_ownership_gap_findings(detail, ["tangram-typst/src/lib.rs"])
        self.assertEqual(len(gaps), 1)
        self.assertIn("tangram-backend/src/real.ts", gaps[0])


if __name__ == "__main__":
    unittest.main()
