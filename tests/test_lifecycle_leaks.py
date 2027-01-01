"""Tests for JBI worktree, parked-ref, service snapshot, and Docker volume/image leak fixes."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import gc, resume, services, worktrees as wt
from jbi.tracking import Tracking


class TestLifecycleLeakFixes(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="jbi-leaks-"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        wt.git(self.repo, "init", "-q", "-b", "main")
        (self.repo / "a.txt").write_text("base\n")
        wt.commit_all(self.repo, "init")
        self.base = wt.head(self.repo, "main")
        self.runs = self.tmp / "runs"
        self.runs.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_merged_and_abandoned_tasks(self, run_dir: Path):
        run_dir.mkdir(parents=True, exist_ok=True)
        tr = Tracking(run_dir / "fleet.db")
        # Merged task t_merged
        wt_m = wt.create_worktree(self.repo, "t_merged", self.base, run_dir / "worktrees")
        tr.create_task(title="t_merged", owns=["a.txt"], branch="jbi/t_merged",
                       worktree=wt_m, base_commit=self.base, task_id="t_merged")
        tr.dispatch("t_merged", session_id="s-m", owns=["a.txt"], branch="jbi/t_merged", worktree=wt_m)
        (wt_m / "a.txt").write_text("merged\n")
        sha_m = wt.commit_all(wt_m, "t_merged commit")
        tr.record_commit("t_merged", sha_m)
        tr.record_ci("t_merged", pr_number=1, head_sha=sha_m, base_commit=self.base,
                     service_reply={"ok": True}, green_run="r1", squash_sha=sha_m, state="green")
        tr.record_merge("t_merged", 1, sha_m, sha_m, "r1")
        out_m = tr.release("t_merged", reason="merged", repository=self.repo)

        # Abandoned task t_wip (must be preserved!)
        wt_a = wt.create_worktree(self.repo, "t_wip", self.base, run_dir / "worktrees")
        tr.create_task(title="t_wip", owns=["a.txt"], branch="jbi/t_wip",
                       worktree=wt_a, base_commit=self.base, task_id="t_wip")
        tr.dispatch("t_wip", session_id="s-a", owns=["a.txt"], branch="jbi/t_wip", worktree=wt_a)
        (wt_a / "a.txt").write_text("wip\n")
        sha_a = wt.commit_all(wt_a, "t_wip commit")
        tr.record_commit("t_wip", sha_a)
        out_a = tr.release("t_wip", reason="abandon", abandon=True, repository=self.repo)
        tr.close()
        return wt_m, out_m["parked_ref"], wt_a, out_a["parked_ref"]

    def test_resume_reclaims_merged_worktrees_and_service_dirs_while_keeping_wip(self):
        run_dir = self.runs / "r-dead"
        wt_m, _ref_m, wt_a, _ref_a = self._make_merged_and_abandoned_tasks(run_dir)
        svc_dir = run_dir / "services" / "t_merged-1234abcd" / "src-abcdef"
        svc_dir.mkdir(parents=True)
        (svc_dir / "big.bin").write_text("snapshot")

        report = resume.orphaned("r-dead", run_dir, target_repo=self.repo, docker_path=None)
        self.assertFalse(wt_m.exists(), report.as_dict())
        self.assertTrue(wt_a.exists(), "unmerged WIP parked worktree must remain")
        self.assertFalse((run_dir / "services" / "t_merged-1234abcd").exists())

    def test_gc_cleans_merged_worktrees_parked_refs_preview_runs_and_only_anon_volumes(self):
        run_dir = self.runs / "r-wave"
        wt_m, ref_m, wt_a, ref_a = self._make_merged_and_abandoned_tasks(run_dir)

        preview_dir = self.runs / "r-preview"
        (preview_dir / "preview-repo").mkdir(parents=True)

        # Fake docker CLI recording commands and returning 1 named volume + 1 64-hex anonymous volume
        docker_log = self.tmp / "docker.log"
        anon_vol = "a" * 64
        docker = self.tmp / "docker"
        docker.write_text(f"""#!/bin/sh
echo "$@" >> {docker_log}
if [ "$1" = "ps" ]; then
  exit 0
elif [ "$1" = "images" ]; then
  echo "jbi-svc-build-old-typst:latest"
  echo "mongo:7.0"
elif [ "$1" = "volume" ] && [ "$2" = "ls" ]; then
  echo "minio-prod-data"
  echo "{anon_vol}"
elif [ "$1" = "volume" ] && [ "$2" = "rm" ]; then
  shift 2
  for v in "$@"; do echo "$v"; done
fi
exit 0
""")
        docker.chmod(0o755)

        res = gc.run_gc(repo=self.repo, runs_dir=self.runs, dry_run=False, docker_path=str(docker))
        self.assertFalse(wt_m.exists())
        self.assertTrue(wt_a.exists())
        self.assertIsNone(wt.head(self.repo, f"refs/heads/{ref_m}"))
        self.assertIsNotNone(wt.head(self.repo, f"refs/heads/{ref_a}"), "unmerged WIP parked ref must stay")
        self.assertFalse(preview_dir.exists())
        self.assertEqual(res["jbi_build_images_removed"], ["jbi-svc-build-old-typst:latest"])
        self.assertEqual(res["anonymous_volumes_removed"], 1)
        cmds = docker_log.read_text()
        self.assertIn(f"volume rm {anon_vol}", cmds)
        self.assertNotIn("minio-prod-data", cmds, "named Docker volumes must NEVER be removed")

    def test_stop_one_uses_rm_vf_and_rmi_built_image(self):
        docker_log = self.tmp / "docker_stop.log"
        docker = self.tmp / "docker"
        docker.write_text(f"#!/bin/sh\necho \"$@\" >> {docker_log}\nexit 0\n")
        docker.chmod(0o755)
        gate = self.tmp / "gatectl"
        gate.write_text("#!/bin/sh\necho '{\"message\":\"ok\"}'\nexit 0\n")
        gate.chmod(0o755)

        mgr = services.ServiceManager(
            self.tmp / "run",
            run_id="r-test",
            gate=services.Gate(str(gate)),
            docker=str(docker),
            socket_root=self.tmp / "socks",
        )
        spec = services.parse_config({
            "services": {
                "typst": {
                    "kind": "container",
                    "image": "alpine:3",
                    "port": 51153,
                    "memory_gb": 1,
                    "cpus": 1,
                    "health": {"kind": "tcp"},
                }
            }
        }).services["typst"]
        r = services.Running(
            spec=spec,
            gate_id="99",
            log=self.tmp / "s.log",
            socket=self.tmp / "s.sock",
            uri="http://127.0.0.1:51153",
            container="jbi-svc-12345",
            built_image="jbi-svc-build-t1-typst:latest",
        )
        mgr._stop_one(r)
        cmds = docker_log.read_text()
        self.assertIn("rm -v -f jbi-svc-12345", cmds)
        self.assertIn("rmi -f jbi-svc-build-t1-typst:latest", cmds)

    def test_rmtree_force_handles_readonly_dirs_without_following_symlinks(self):
        ext_deps = self.tmp / "shared_deps"
        ext_deps.mkdir()
        ext_file = ext_deps / "immutable.js"
        ext_file.write_text("shared\n")
        ext_file.chmod(0o444)
        ext_deps.chmod(0o555)

        snap = self.tmp / "snap"
        ro_dir = snap / "pkg_mod" / "v1"
        ro_dir.mkdir(parents=True)
        ro_file = ro_dir / "mod.go"
        ro_file.write_text("package v1\n")
        ro_file.chmod(0o444)
        ro_dir.chmod(0o555)
        (snap / "node_modules").symlink_to(ext_deps, target_is_directory=True)

        try:
            services.rmtree_force(snap)
            self.assertFalse(snap.exists())
            self.assertTrue(ext_file.exists(), "symlink target files must never be deleted")
            self.assertEqual(ext_deps.stat().st_mode & 0o777, 0o555, "symlink target mode must stay untouched")
        finally:
            ext_deps.chmod(0o755)
            ext_file.chmod(0o644)

    def test_prune_unused_snapshots_removes_stale_src_dirs_on_pinned_lease(self):
        gate = self.tmp / "gatectl"
        gate.write_text("#!/bin/sh\necho '{\"message\":\"ok\"}'\nexit 0\n")
        gate.chmod(0o755)
        mgr = services.ServiceManager(
            self.tmp / "run_prune",
            run_id="r-prune",
            gate=services.Gate(str(gate)),
            socket_root=self.tmp / "socks_prune",
        )
        mgr.pin("T1")
        lease = mgr.leases["T1"]
        snap_active = lease.root / "src-active"
        snap_stale = lease.root / "src-stale"
        snap_active.mkdir(parents=True)
        snap_stale.mkdir(parents=True)
        (snap_active / "app.js").write_text("live")
        (snap_stale / "app.js").write_text("old")

        spec = services.parse_config({
            "services": {
                "api": {
                    "kind": "process",
                    "start": "python3 -m http.server 18080",
                    "port": 18080,
                    "memory_gb": 1,
                    "cpus": 1,
                    "health": {"kind": "tcp"},
                }
            }
        }).services["api"]
        lease.running["api"] = services.Running(
            spec=spec,
            gate_id="101",
            log=lease.root / "api.log",
            socket=lease.sock_dir / "api.sock",
            uri="http://127.0.0.1:18080",
            snapshot=snap_active,
        )
        mgr._prune_unused_snapshots(lease)
        self.assertTrue(snap_active.exists(), "active process snapshot must stay")
        self.assertFalse(snap_stale.exists(), "unreferenced src-* snapshot must be pruned")

        mgr.down("T1", ["api"])
        self.assertTrue(lease.root.exists(), "pinned lease root stays until end_task")
        self.assertFalse(snap_active.exists(), "snapshot must be pruned immediately on down()")

    def test_gc_reclaims_aged_abandoned_service_dirs_in_live_run_while_keeping_active_lease(self):
        run_dir = self.runs / "r-live"
        _wt_m, _ref_m, _wt_a, _ref_a = self._make_merged_and_abandoned_tasks(run_dir)
        # Add an active leased task t_active
        tr = Tracking(run_dir / "fleet.db")
        wt_live = wt.create_worktree(self.repo, "t_active", self.base, run_dir / "worktrees")
        tr.create_task(title="t_active", owns=["b.txt"], branch="jbi/t_active",
                       worktree=wt_live, base_commit=self.base, task_id="t_active")
        tr.dispatch("t_active", session_id="s-live", owns=["b.txt"], branch="jbi/t_active", worktree=wt_live)
        tr.close()

        # Mark run as live using current process PID
        (run_dir / "control.json").write_text(json.dumps({"pid": os.getpid()}))

        abandoned_svc = run_dir / "services" / "t-wip-deadbeef"
        abandoned_svc.mkdir(parents=True)
        old = time.time() - 120.0
        os.utime(abandoned_svc, (old, old))

        active_svc = run_dir / "services" / "t-active-cafebabe"
        active_svc.mkdir(parents=True)
        os.utime(active_svc, (old, old))

        res = gc.run_gc(repo=self.repo, runs_dir=self.runs, dry_run=False, docker_path="")
        self.assertFalse(abandoned_svc.exists(), res)
        self.assertTrue(active_svc.exists(), "currently leased task service dir must stay")


if __name__ == "__main__":
    unittest.main()
