"""Tests for JBI ownership-gap guards across briefs, supervisor, and dag_lint."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, dag_lint
from jbi.dag_lint import Tree, lint_tasks
from jbi.supervisor import (
    _clean_stderr_excerpt,
    _extract_ownership_gap_findings,
    _extract_widenable_paths,
    _gap_path_patterns,
    _resolve_gap_files,
    AUTO_GRANT_MAX_FILES,
    _gap_names_held_service,
)
from tests.test_runtime import RunFixture, task as make_task


def _init_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=root, check=True, capture_output=True)
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "a.spec.ts").write_text("export const x = 1;\n")
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "app.ts").write_text("export const app = 1;\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=root, check=True, capture_output=True)


class OwnershipGapBriefsTest(unittest.TestCase):
    def test_directives_instruct_out_of_scope_tagging_without_repeating_common(self):
        for stage in ("test-audit", "methodology-audit"):
            _num, text = briefs.STAGE_DIRECTIVES[stage]
            self.assertIn("OUT_OF_SCOPE [<path>]: <reason>", text)
        _num, impl_text = briefs.ROLE_DIRECTIVES["implement"]
        self.assertIn("OUT_OF_SCOPE [<path>]: <reason>", impl_text)


class OwnershipGapExtractorTest(unittest.TestCase):
    def test_extracts_structured_out_of_scope_and_blocked_outside_owns(self):
        detail = "\n".join([
            "methodology-audit: OUT_OF_SCOPE [all-admin/app/beta-invitations/page.tsx]: missing route",
            "BLOCKED [test-only-waf-rule]: infra/cloudflare/a03-signup-waf-rule.json is outside A03-B6 owned paths.",
            "BLOCKED [regular-bug]: assertion failed in tests/a.spec.ts",
            "CLEAN: worktree is clean.",
        ])
        gaps = _extract_ownership_gap_findings(detail, ["tests/**"])
        self.assertEqual(len(gaps), 2)
        self.assertIn("all-admin/app/beta-invitations/page.tsx", gaps[0])
        self.assertIn("infra/cloudflare/a03-signup-waf-rule.json", gaps[1])

    def test_resolved_when_named_paths_are_now_owned(self):
        detail = "OUT_OF_SCOPE [src/app.ts]: missing export"
        self.assertEqual(_extract_ownership_gap_findings(detail, ["src/app.ts"]), [])
        self.assertEqual(len(_extract_ownership_gap_findings(detail, ["tests/**"])), 1)

    def test_auto_widens_test_out_evidence_directory_and_resolves_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            wt_dir = Path(tmp)
            (wt_dir / "backend" / "test").mkdir(parents=True)
            detail = (
                "OUT_OF_SCOPE [backend/test/d07/.out]: "
                "The bash write fence reverted Playwright output written to backend/test/d07/.out/browser/"
            )
            widened = _extract_widenable_paths(detail, wt_dir, ["backend/scripts/verify.mjs"])
            self.assertEqual(widened, ["backend/test/d07/.out/**"])
            self.assertEqual(
                _extract_ownership_gap_findings(detail, ["backend/scripts/verify.mjs", *widened]),
                [],
            )


class GapAutoGrantTest(unittest.TestCase):
    def _tree(self, tmp):
        root = Path(tmp)
        d = root / "ui" / "app" / "(app)" / "home"
        d.mkdir(parents=True)
        (d / "BentoHome.tsx").write_text("x\n")
        (d / "BentoHomeCard.tsx").write_text("x\n")
        (d / "Other.tsx").write_text("x\n")
        (root / "package.json").write_text("{}\n")
        return root

    def test_glob_gap_resolves_to_existing_files_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(tmp)
            detail = "OUT_OF_SCOPE [ui/app/(app)/**/BentoHome*]: must pass socketConnected"
            pats = _gap_path_patterns(detail, ["ui/other/**"])
            self.assertEqual(pats, ["ui/app/(app)/**/BentoHome*"])
            files, refused = _resolve_gap_files(root, pats)
            self.assertEqual(sorted(files), [
                "ui/app/(app)/home/BentoHome.tsx", "ui/app/(app)/home/BentoHomeCard.tsx"])
            self.assertEqual(refused, [])

    def test_protected_and_missing_paths_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(tmp)
            files, refused = _resolve_gap_files(root, ["package.json", "ui/nothing/*.tsx", ".github/workflows/a.yml"])
            self.assertEqual(files, [])
            self.assertEqual(len(refused), 3)

    def test_symlink_is_never_granted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._tree(tmp)
            (root / "ui" / "link.tsx").symlink_to(root / "ui" / "app" / "(app)" / "home" / "Other.tsx")
            files, refused = _resolve_gap_files(root, ["ui/link.tsx"])
            self.assertEqual(files, [])
            self.assertEqual(refused, ["ui/link.tsx"])

    def test_over_cap_grants_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "big").mkdir()
            for i in range(AUTO_GRANT_MAX_FILES + 1):
                (root / "big" / f"f{i}.ts").write_text("x\n")
            files, refused = _resolve_gap_files(root, ["big/*.ts"])
            self.assertEqual(files, [])
            self.assertTrue(refused)

    def test_already_owned_gap_yields_no_pattern(self):
        detail = "OUT_OF_SCOPE [ui/a.tsx]: missing"
        self.assertEqual(_gap_path_patterns(detail, ["ui/**"]), [])


class HeldServiceGapTest(unittest.TestCase):
    SPECS = {
        "typst": type("S", (), {"image": "tangram-typst-compiler:sparky", "build_context": "tangram-typst"})(),
        "mongo": type("S", (), {"image": "", "build_context": ""})(),
    }
    D06 = ("OUT_OF_SCOPE [JBI service registry / tangram-typst worker]: pointing the test at the real "
           "worker needs a granted service; no JBI service name covers tangram-typst (open question Q-3).")

    def test_exact_d06_gap_is_a_held_service(self):
        self.assertTrue(_gap_names_held_service(self.D06, ["mongo", "redis", "typst"], self.SPECS))

    def test_image_name_alone_identifies_the_service(self):
        gap = "OUT_OF_SCOPE [registry]: no granted service runs the tangram-typst-compiler worker"
        self.assertTrue(_gap_names_held_service(gap, ["typst"], self.SPECS))

    def test_build_context_alone_identifies_the_service(self):
        specs = {"render": type("S", (), {"image": "", "build_context": "pdf-renderer"})()}
        gap = "OUT_OF_SCOPE [registry]: no granted service builds the pdf-renderer worker"
        self.assertTrue(_gap_names_held_service(gap, ["render"], specs))
        self.assertFalse(_gap_names_held_service(gap, ["mongo"], specs))

    def test_service_not_held_is_still_a_gap(self):
        self.assertFalse(_gap_names_held_service(self.D06, ["mongo", "redis"], self.SPECS))

    def test_file_gap_is_not_a_service_gap(self):
        gap = "OUT_OF_SCOPE [src/a.ts]: missing prop"
        self.assertFalse(_gap_names_held_service(gap, ["typst"], self.SPECS))

    def test_substring_name_does_not_match(self):
        gap = "OUT_OF_SCOPE [x]: the typstfoo service is missing"
        self.assertFalse(_gap_names_held_service(gap, ["typst"], self.SPECS))


class ServiceCatalogBriefTest(unittest.TestCase):
    def test_brief_names_each_service_and_its_env(self):
        from jbi.briefs import service_catalog_lines
        cat = {"typst": {"image": "tangram-typst-compiler:sparky", "build_context": "tangram-typst",
                         "env": ["D07_TYPST_GRPC_URL", "TYPST_GRPC_URL"]},
               "mongo": {"image": "", "build_context": "", "env": []}}
        out = "\n".join(service_catalog_lines(["mongo", "typst"], cat))
        self.assertIn("never a missing service", out)
        self.assertIn("typst (tangram-typst-compiler:sparky tangram-typst): address in env D07_TYPST_GRPC_URL, TYPST_GRPC_URL", out)
        self.assertIn("mongo: address in env JBI_SVC_MONGO_URI", out)

    def test_no_services_no_catalog(self):
        from jbi.briefs import service_catalog_lines
        self.assertEqual(service_catalog_lines([], {"typst": {}}), [])
        self.assertEqual(service_catalog_lines(["typst"], None), [])

    def test_rendered_brief_carries_the_catalog(self):
        from jbi import briefs
        task = {"id": "t1", "services": ["typst"], "owns": ["a/**"], "title": "t"}
        cat = {"typst": {"image": "i", "build_context": "tangram-typst", "env": ["TYPST_GRPC_URL"]}}
        for role in ("implement", "review"):
            txt = briefs.render(task=task, role=role, stage="x", attempt=0, receipt=Path("/r"), service_catalog=cat)
            self.assertIn("TYPST_GRPC_URL", txt)


class OwnershipGapSupervisorTest(RunFixture):
    def test_ownership_gap_pauses_immediately_on_first_attempt(self):
        sup = self.make([make_task("a", owns=["tests/**"])], rigor="high")
        sup._task_update("a", diagnosis={"count": 99})         # the diagnoses are used up
        calls: list[str] = []

        def fake_agent_stage(task_, stage, worktree, findings, *, discard=True, forced_choice=None, delta_from=None):
            calls.append(stage.name)
            return (
                False,
                "OUT_OF_SCOPE [all-admin/app/beta-invitations/page.tsx]: missing production route",
                "test-model",
            )

        sup._agent_stage = fake_agent_stage
        sup.start_execution()
        self.assertTrue(self._wait_for(lambda: self.store.read("/plan/tasks/a/status") == "request", 30))
        self.assertEqual(calls, ["implement"])
        t = self.store.read("/plan/tasks/a")
        self.assertEqual(t["hold"], "ownership_gap")
        self.assertEqual(t["attempts"], 1)
        requests = self.store.read("/requests") or {}
        self.assertEqual(len(requests), 1)
        req = next(iter(requests.values()))
        self.assertEqual(req["kind"], "ownership_gap")
        self.assertIn("all-admin/app/beta-invitations/page.tsx", req["body"])

    def test_source_gap_on_existing_file_is_granted_without_a_request(self):
        sup = self.make([make_task("a", owns=["tests/**"])], rigor="high")
        (self.repo / "src").mkdir(exist_ok=True)
        (self.repo / "src" / "BentoHome.tsx").write_text("x\n")
        from jbi import worktrees as wt_mod
        wt_mod.commit_all(self.repo, "add src")
        calls: list[str] = []
        original = sup._agent_stage
        state = {"fired": False}

        def fake_agent_stage(task_, stage, worktree, findings, *, discard=True, forced_choice=None, delta_from=None):
            calls.append(stage.name)
            if stage.name == "implement" and not state["fired"]:
                state["fired"] = True
                return (False, "OUT_OF_SCOPE [src/BentoHome*]: must pass the new prop", "test-model")
            return original(task_, stage, worktree, findings, discard=discard,
                            forced_choice=forced_choice, delta_from=delta_from)

        sup._agent_stage = fake_agent_stage
        sup.start_execution()
        self.assertTrue(self._wait_for(lambda: calls.count("implement") >= 2, 30))
        self.assertEqual(self.store.read("/requests") or {}, {})
        owns = self.store.read("/plan/tasks/a/owns")
        self.assertIn("src/BentoHome.tsx", owns)

    def test_request_state_task_holds_no_lease(self):
        sup = self.make([make_task("a", owns=["tests/**"])], rigor="high")

        def fake_agent_stage(task_, stage, worktree, findings, *, discard=True, forced_choice=None, delta_from=None):
            return (False, "OUT_OF_SCOPE [infra/cloudflare/rule.json]: missing config", "test-model")

        sup._agent_stage = fake_agent_stage
        sup.start_execution()
        self.assertTrue(self._wait_for(lambda: self.store.read("/plan/tasks/a/status") == "request", 30))
        self.assertTrue(self._wait_for(
            lambda: not any(r["task_id"] == "a" and r["released_at"] is None
                            for r in sup.tracking.fleet()["leases"]), 30))

    def test_peer_held_path_waits_instead_of_requesting(self):
        sup = self.make([make_task("a", owns=["tests/**"])], rigor="high")
        (self.repo / "src").mkdir(exist_ok=True)
        (self.repo / "src" / "Held.tsx").write_text("x\n")
        from jbi import worktrees as wt_mod, peer_coordination as pc
        wt_mod.commit_all(self.repo, "add src")
        peer = pc.PeerLease(run_name="r-peer", task_id="P1", owns=("src/Held.tsx",))
        sup._peer_monitor.snapshot = lambda force=False: pc.PeerSnapshot(active_leases=(peer,))
        widened, conflicts = sup._widen_unleased_or_collect_conflicts("a", ["src/Held.tsx"])
        self.assertEqual(widened, [])
        self.assertEqual(conflicts, [("src/Held.tsx", "r-peer:P1")])

    def test_parallel_gate_out_of_scope_pauses_without_retrying_implement(self):
        # Commits 4652af6/662ef8a run methodology-audit as a separate LLM gate for tier-2 tasks,
        # and commit f957345 runs diagnosis first unless diagnoses are used up (as in line 194).
        sup = self.make([{**make_task("a", owns=["tests/**"]), "tier": 2}], rigor="high")
        sup._task_update("a", diagnosis={"count": 99})
        calls: list[str] = []
        original = sup._agent_stage

        def fake_agent_stage(task_, stage, worktree, findings, *, discard=True, forced_choice=None, delta_from=None, **kw):
            calls.append(stage.name)
            if stage.name == "methodology-audit":
                return (
                    False,
                    "OUT_OF_SCOPE [infra/cloudflare/a03-signup-waf-rule.json]: missing WAF deployment config",
                    "test-model",
                )
            return original(task_, stage, worktree, findings, discard=discard,
                            forced_choice=forced_choice, delta_from=delta_from, **kw)

        sup._agent_stage = fake_agent_stage
        sup.start_execution()
        self.assertTrue(self._wait_for(lambda: self.store.read("/plan/tasks/a/status") == "request", 30))
        self.assertEqual(calls.count("implement"), 1)
        t = self.store.read("/plan/tasks/a")
        self.assertEqual(t["hold"], "ownership_gap")
        requests = self.store.read("/requests") or {}
        req = next(iter(requests.values()))
        self.assertEqual(req["kind"], "ownership_gap")
        self.assertIn("infra/cloudflare/a03-signup-waf-rule.json", req["body"])

    def _wait_for(self, predicate, timeout_s: float) -> bool:
        import time
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.05)
        return False


class DagLintL017Test(unittest.TestCase):
    def test_l017_flags_test_only_task_referencing_missing_prod_file(self):
        tree = Tree.from_files(["src/existing.ts", "tests/a.spec.ts", "docs/PLAN.md"])
        tasks = [
            {
                "id": "T1",
                "title": "Proof suite",
                "goal": (
                    "Verify all-admin/app/beta-invitations/page.tsx and "
                    "infra/cloudflare/a03-signup-waf-rule.json plus src/existing.ts and docs/PLAN.md"
                ),
                "acceptance": "yarn jest tests/a.spec.ts",
                "owns": ["tests/**"],
                "deps": [],
            }
        ]
        found = [f for f in lint_tasks(tasks, tree) if f.code == "L017"]
        self.assertEqual(
            sorted(f.path for f in found),
            ["all-admin/app/beta-invitations/page.tsx", "infra/cloudflare/a03-signup-waf-rule.json"],
        )
        self.assertEqual(dag_lint.severity(found[0], 2), dag_lint.ERROR)
        self.assertEqual(dag_lint.severity(found[0], 1), dag_lint.WARNING)

    def test_l017_quiet_when_dependency_owns_prod_file_or_task_not_test_only(self):
        tree = Tree.from_files(["tests/a.spec.ts"])
        tasks = [
            {
                "id": "B1",
                "title": "Build admin route",
                "goal": "Create route",
                "acceptance": "true",
                "owns": ["all-admin/app/beta-invitations/page.tsx"],
                "creates": ["all-admin/app/beta-invitations/page.tsx"],
                "deps": [],
            },
            {
                "id": "B2",
                "title": "Test admin route",
                "goal": "Verify all-admin/app/beta-invitations/page.tsx",
                "acceptance": "yarn jest tests/a.spec.ts",
                "owns": ["tests/**"],
                "deps": ["B1"],
            },
            {
                "id": "B3",
                "title": "Prod + test task",
                "goal": "Create and verify infra/cloudflare/a03-signup-waf-rule.json",
                "acceptance": "true",
                "owns": ["src/app.ts", "tests/**"],
                "deps": [],
            },
        ]
        found = [f for f in lint_tasks(tasks, tree) if f.code == "L017"]
        self.assertEqual(found, [])

    def test_clean_stderr_excerpt_strips_lite_active_heartbeats(self):
        raw = "\n".join([
            "[jbi.lite] task=A03-B6 turn=19 tools=bash",
            "[jbi.lite] task=A03-B6 model=gemini-4-neon-high active...",
            "[jbi.lite] task=A03-B6 model=gemini-4-neon-high active...",
            "real error line",
            "[jbi.lite] task=A03-B6 model=gemini-4-neon-high active...",
        ])
        cleaned = _clean_stderr_excerpt(raw)
        self.assertNotIn("active...", cleaned)
        self.assertIn("real error line", cleaned)


if __name__ == "__main__":
    unittest.main()


class StaleRequestClosureTest(RunFixture):
    """A request is a wait state of one task. It closes when the task leaves `request`."""

    def _open(self, rid, tid, owner="runtime"):
        from jbi.store import Changes
        self.store.commit("request.opened", Changes().set("requests", rid, {
            "title": f"{tid} failed", "body": "x", "options": ["retry"], "status": "open",
            "owner": owner, "task": tid}), {"request": rid, "task": tid})

    def _setup(self, status):
        sup = self.make([make_task("T1"), make_task("T2")], use_tmux=False)
        sup._task_update("T1", status=status)
        self._open("r-T1-1", "T1")
        return sup

    def test_merged_task_closes_its_request(self):
        sup = self._setup("request")
        sup._task_update("T1", status="merged")
        self.assertEqual(self.store.read("/requests/r-T1-1/status"), "superseded")

    def test_retry_closes_its_request(self):
        sup = self._setup("request")
        sup._task_update("T1", status="ready")
        self.assertEqual(self.store.read("/requests/r-T1-1/status"), "superseded")

    def test_task_still_in_request_keeps_its_request_open(self):
        sup = self._setup("request")
        sup._task_update("T1", status="request", hold="ownership_gap")
        self.assertEqual(self.store.read("/requests/r-T1-1/status"), "open")

    def test_other_task_request_is_not_closed(self):
        sup = self._setup("request")
        self._open("r-T2-1", "T2")
        sup._task_update("T2", status="request")
        sup._task_update("T1", status="merged")
        self.assertEqual(self.store.read("/requests/r-T2-1/status"), "open")

    def test_start_sweep_closes_request_of_a_merged_task(self):
        sup = self._setup("request")
        self.store.commit("task.status", __import__("jbi.store", fromlist=["Changes"]).Changes()
                          .set("plan", "tasks", "T1", "status", "merged"), {"task": "T1"})
        self.assertEqual(self.store.read("/requests/r-T1-1/status"), "open")
        closed = sup._close_stale_requests(None, "sweep")
        self.assertEqual(closed, ["r-T1-1"])

    def test_wave_check_ignores_a_superseded_request(self):
        sup = self._setup("request")
        sup._task_update("T1", status="merged")
        req = self.store.read("/requests/r-T1-1")
        self.assertEqual(str(req["status"]).lower(), "superseded")
        self.assertIn("superseded", waves_closed_states())


def waves_closed_states():
    import inspect
    from jbi import waves
    src = inspect.getsource(waves)
    return [s for s in ("resolved", "closed", "dismissed", "answered", "superseded") if f'"{s}"' in src]


class NeedsEnvTest(RunFixture):
    """A task that lists `needs_env` parks at once and counts no attempt. A variable in the JBI environment does not
    release it (main, 2026-12-31: `needs_env` means that a person or main must act)."""

    def test_parks_with_no_attempt_and_one_request(self):
        t = make_task("T1")
        t["needs_env"] = ["JBI_TEST_SECRET_X"]
        sup = self.make([t], use_tmux=False)
        with mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("JBI_TEST_SECRET_X", None)
            self.assertFalse(sup._needs_env_preflight("T1", self.store.read("/plan/tasks/T1")))
        task = self.store.read("/plan/tasks/T1")
        self.assertEqual(task["status"], "paused")
        self.assertEqual(task["paused_by"], "needs-input")
        self.assertIn("JBI_TEST_SECRET_X", task["hold"])
        self.assertEqual(int(task.get("attempts") or 0), 0)
        (request,) = self.store.read("/requests").values()         # founder, 2026-12-31: the park asks at once
        self.assertEqual((request["kind"], request["status"], request["task"]), ("needs-input", "open", "T1"))
        self.assertIn("JBI_TEST_SECRET_X", request["body"])

    def test_parks_when_variable_is_set(self):
        t = make_task("T1")
        t["needs_env"] = ["JBI_TEST_SECRET_X"]
        sup = self.make([t], use_tmux=False)
        with mock.patch.dict("os.environ", {"JBI_TEST_SECRET_X": "v"}):
            self.assertFalse(sup._needs_env_preflight("T1", self.store.read("/plan/tasks/T1")))
        self.assertEqual(self.store.read("/plan/tasks/T1/status"), "paused")

    def test_stays_parked_when_variable_appears(self):
        t = make_task("T1")
        t["needs_env"] = ["JBI_TEST_SECRET_X"]
        sup = self.make([t], use_tmux=False)
        import os
        os.environ.pop("JBI_TEST_SECRET_X", None)
        sup._needs_env_preflight("T1", self.store.read("/plan/tasks/T1"))
        sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual(self.store.read("/plan/tasks/T1/status"), "paused")
        with mock.patch.dict("os.environ", {"JBI_TEST_SECRET_X": "v"}):
            sup._reconcile_needs_env(self.store.read("/plan"))
        task = self.store.read("/plan/tasks/T1")
        self.assertEqual((task["status"], task["paused_by"]), ("paused", "needs-input"))

    def test_user_pause_is_never_released_by_the_reconciler(self):
        t = make_task("T1")
        t["needs_env"] = ["JBI_TEST_SECRET_X"]
        sup = self.make([t], use_tmux=False)
        sup._task_update("T1", status="paused", paused_by="user")
        with mock.patch.dict("os.environ", {"JBI_TEST_SECRET_X": "v"}):
            sup._reconcile_needs_env(self.store.read("/plan"))
        self.assertEqual(self.store.read("/plan/tasks/T1/status"), "paused")

    def test_capability_preflight_calls_needs_env_first(self):
        t = make_task("T1")
        t["needs_env"] = ["JBI_TEST_SECRET_X"]
        sup = self.make([t], use_tmux=False)
        import os
        os.environ.pop("JBI_TEST_SECRET_X", None)
        self.assertFalse(sup._capability_preflight("T1"))
        self.assertEqual(self.store.read("/plan/tasks/T1/paused_by"), "needs-input")


class PackageRelativeGapTest(unittest.TestCase):
    """A reviewer names a gap relative to its package. JBI must anchor it at the repo root."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-pkg-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        pkg = self.tmp / "tangram-backend" / "nest-backend" / "src"
        (pkg / "auth" / "__tests__").mkdir(parents=True)
        (pkg / "auth" / "__tests__" / "cookie.audit.spec.ts").write_text("x\n")
        (pkg / "browser-agent").mkdir()
        self.owns = ["tangram-backend/nest-backend/src/browser-agent/a.ts"]
        self.detail = "OUT_OF_SCOPE [src/auth/__tests__/cookie.audit.spec.ts]: route missing"

    def test_package_root_comes_from_owned_paths(self):
        from jbi.supervisor import _package_roots
        self.assertEqual(_package_roots(self.owns), ["tangram-backend/nest-backend"])

    def test_package_relative_path_resolves_to_the_repo_path(self):
        files, refused = _resolve_gap_files(self.tmp, ["src/auth/__tests__/cookie.audit.spec.ts"], self.owns)
        self.assertEqual(files, ["tangram-backend/nest-backend/src/auth/__tests__/cookie.audit.spec.ts"])
        self.assertEqual(refused, [])

    def test_without_owns_the_short_path_is_refused(self):
        files, refused = _resolve_gap_files(self.tmp, ["src/auth/__tests__/cookie.audit.spec.ts"])
        self.assertEqual(files, [])
        self.assertTrue(refused)

    def test_gap_patterns_return_the_anchored_path(self):
        pats = _gap_path_patterns(self.detail, self.owns, self.tmp)
        self.assertEqual(pats, ["tangram-backend/nest-backend/src/auth/__tests__/cookie.audit.spec.ts"])

    def test_gap_clears_once_the_anchored_path_is_owned(self):
        owns = [*self.owns, "tangram-backend/nest-backend/src/auth/__tests__/cookie.audit.spec.ts"]
        self.assertEqual(_extract_ownership_gap_findings(self.detail, owns, self.tmp), [])

    def test_gap_stays_when_the_anchored_path_is_not_owned(self):
        self.assertEqual(len(_extract_ownership_gap_findings(self.detail, self.owns, self.tmp)), 1)

    def test_protected_path_is_still_refused_after_anchoring(self):
        (self.tmp / "tangram-backend" / "nest-backend" / "package.json").write_text("{}\n")
        files, refused = _resolve_gap_files(self.tmp, ["package.json"], self.owns)
        self.assertEqual(files, [])


class ConflictMarkerServiceHoldTest(unittest.TestCase):
    """A host sync that commits conflict markers must not let a service build gate the resolver."""

    def _repo(self, body: str) -> Path:
        import subprocess, tempfile
        root = Path(tempfile.mkdtemp())
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        (root / "a.ts").write_text(body)
        subprocess.run(["git", "-C", str(root), "add", "a.ts"], check=True)
        subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t",
                        "commit", "-qm", "x"], check=True)
        return root

    def test_detects_committed_conflict_block(self):
        from jbi.supervisor import Supervisor
        root = self._repo("a\n<<<<<<< HEAD\nb\n=======\nc\n>>>>>>> origin/develop\n")
        self.assertEqual(Supervisor._unresolved_conflict_files(root), ["a.ts"])

    def test_ignores_resolved_tree_and_lone_marker_text(self):
        from jbi.supervisor import Supervisor
        self.assertEqual(Supervisor._unresolved_conflict_files(self._repo("const s = '<<<<<<< x';\n")), [])
        self.assertEqual(Supervisor._unresolved_conflict_files(self._repo("<<<<<<< only\n")), [])

    def test_implement_branch_holds_services_before_start(self):
        import inspect
        from jbi import supervisor
        src = inspect.getsource(supervisor.Supervisor)
        hold = src.index('stage.role == "implement" and self._unresolved_conflict_files(worktree)')
        start = src.index("failed = self._start_task_services(tid, worktree)")
        self.assertLess(hold, start)
