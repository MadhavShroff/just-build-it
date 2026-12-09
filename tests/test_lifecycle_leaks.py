"""Tests for JBI worktree, parked-ref, service snapshot, and Docker volume/image leak fixes."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
