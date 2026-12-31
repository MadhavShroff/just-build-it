"""Garbage-collect leaked JBI worktrees, merged parked refs, service snapshots, and Docker artifacts."""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

from claude_mux_lite.sandbox import is_credential
from . import resume, services, worktrees as wt

_ANON_VOL_RE = re.compile(r"^[0-9a-f]{64}$")


def add_parser(sub) -> None:
    p = sub.add_parser(
        "gc",
        help="reclaim merged task worktrees, merged jbi-parked/* refs, orphaned service snapshots, and anonymous Docker leaks",
    )
    p.add_argument("--repo", type=Path, default=None, help="git repository to sweep (default: current directory)")
    p.add_argument("--runs-dir", type=Path, default=None, help="JBI runs root (default: ~/.just-build-it/runs)")
    p.add_argument("--dry-run", action="store_true", help="report what would be removed without deleting anything")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON")


def _active_container_leases(docker: str | None) -> tuple[set[str], set[str]]:
    """Return (active_lease_ids, active_images) across running containers."""
    leases: set[str] = set()
    images: set[str] = set()
    if not docker:
        return leases, images
    try:
        proc = subprocess.run(
            [docker, "ps", "-a", "--format", '{{.Image}}\t{{.Label "ai.jbi.lease"}}'],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30,
        )
        for line in (proc.stdout or "").splitlines():
            parts = line.split("\t")
            if parts and parts[0].strip():
                images.add(parts[0].strip())
            if len(parts) > 1 and parts[1].strip():
                leases.add(parts[1].strip())
    except Exception:
        pass
    return leases, images


def drop_merged_task_refs(repo: Path, tid: str, runs_root: Path, this_run: Path | None = None) -> list[str]:
    """Delete the parked branches and the saved-work refs of a task that merged. Return the deleted refs.

    Both kinds of ref protect work that is not in the base yet. After the merge they protect nothing, and
    nothing else removed them (2026-12-26: 89 saved refs and old parked branches stayed). A ref does not name
    its run, so another run that did not merge the same task id keeps every ref, also when it is stopped."""
    for run_dir in sorted(Path(runs_root).iterdir()) if Path(runs_root).is_dir() else ():
        fleet_db = run_dir / "fleet.db"
        if (this_run is not None and run_dir.resolve() == Path(this_run).resolve()) or not fleet_db.is_file():
            continue
        con = sqlite3.connect(f"file:{fleet_db}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT state FROM tasks WHERE id=?", (tid,)).fetchone()
        finally:
            con.close()
        if row and row[0] != "merged":
            return []
    parked = re.compile(rf"^refs/heads/jbi-parked/{re.escape(tid)}-[0-9a-f]{{8,32}}$")
    dropped: list[str] = []
    for line in wt.git(repo, "for-each-ref", "--format=%(objectname) %(refname)",
                       "refs/heads/jbi-parked/", f"{wt.SAVED_REFS}/{tid}/", check=False).splitlines():
        sha, ref = line.split(" ", 1)
        if ref.startswith(f"{wt.SAVED_REFS}/{tid}/") or parked.match(ref):
            wt.git(repo, "update-ref", "-d", ref, sha)
            dropped.append(ref)
    return dropped


def _save_aside(repo: Path, entry: Path) -> None:
    """Keep each file of `entry` under `refs/jbi-saved/set-aside/`, which no merge removes. It raises when it cannot."""
    def stop(error: OSError) -> None:
        raise error
    found = [entry] if entry.is_symlink() or not entry.is_dir() else [
        path for at, dirs, files in os.walk(entry, onerror=stop) for path in (Path(at) / name for name in (*dirs, *files))
        if path.is_symlink() or not path.is_dir()]
    names = [path.relative_to(entry.parent).as_posix() for path in found]
    if secret := [name for name in names if is_credential(name)]:
        raise wt.SaveError(f"no copy of a credential file: {', '.join(secret)}")
    wt.know_repository(repo)
    wt.save_files(entry.parent, names, f"{wt.SAVED_REFS}/set-aside/{entry.name}", "set aside",
                  own=(wt._REPOSITORIES[repo.resolve()],) * 2)


def run_gc(
    *,
    repo: Path | None = None,
    runs_dir: Path | None = None,
    dry_run: bool = False,
    docker_path: str | None = None,
) -> dict:
    home = Path(os.environ.get("JBI_HOME", Path.home() / ".just-build-it"))
    runs_root = Path(runs_dir or (home / "runs"))
    repo_path = Path(repo or Path.cwd())
    has_repo = (repo_path / ".git").exists()
    docker = docker_path if docker_path is not None else shutil.which("docker")

    summary = {
        "dry_run": dry_run,
        "merged_worktrees_removed": [],
        "parked_refs_removed": [],
        "saved_refs_removed": [],
        "service_dirs_removed": [],
        "set_aside_removed": [],
        "ephemeral_runs_removed": [],
        "jbi_build_images_removed": [],
        "dangling_images_pruned": False,
        "anonymous_volumes_removed": 0,
        "errors": [],
    }

    merged_tasks: set[str] = set()
    unmerged_tasks: set[str] = set()        # of each run, also a stopped one: a ref does not name its run
    unread = False
    active_leases, active_images = _active_container_leases(docker)

    if runs_root.is_dir():
        for run_dir in sorted(runs_root.iterdir()):
            if not run_dir.is_dir():
                continue
            pid = resume.control_pid(run_dir)
            live = resume.pid_alive(pid)
            fleet_db = run_dir / "fleet.db"
            run_merged: set[str] = set()
            run_live_leases: set[str] = set()
            fleet_db_ok = False

            if fleet_db.is_file():
                try:
                    con = sqlite3.connect(f"file:{fleet_db}?mode=ro", uri=True)
                    for tid, state in con.execute("SELECT id, state FROM tasks").fetchall():
                        if state == "merged":
                            run_merged.add(str(tid))
                            merged_tasks.add(str(tid))
                        else:
                            unmerged_tasks.add(str(tid))
                    for (tid,) in con.execute("SELECT task_id FROM leases WHERE released_at IS NULL").fetchall():
                        run_live_leases.add(str(tid))
                    con.close()
                    fleet_db_ok = True
                except Exception as exc:
                    unread = True               # nobody knows its tasks, so no ref may go
                    summary["errors"].append(f"{run_dir.name} fleet.db: {exc}")

            # 1. Remove detached worktrees of already-merged tasks (even in live runs)
            wt_root = run_dir / "worktrees"
            if has_repo and wt_root.is_dir():
                wt.know_repository(repo_path)
                for tid in sorted(run_merged):
                    if tid in run_live_leases:
                        continue
                    candidate = wt_root / tid
                    if not candidate.exists():
                        continue
                    if wt.task_git(candidate) is None or wt.dirty_paths(candidate):
                        continue
                    if dry_run:
                        summary["merged_worktrees_removed"].append(str(candidate))
                    else:
                        try:
                            wt.remove_worktree(repo_path, candidate)
                            if not candidate.exists():
                                summary["merged_worktrees_removed"].append(str(candidate))
                        except Exception as exc:
                            summary["errors"].append(f"worktree {candidate}: {exc}")

            # 1b. Remove the `.git` entries that the preflight set aside, after a saved ref has all of their content
            for entry in sorted((run_dir / "set-aside").glob("*")) if has_repo else ():
                if entry.name.rpartition("-")[0] not in run_merged - run_live_leases:
                    continue
                try:
                    if not dry_run:
                        _save_aside(repo_path, entry)
                        services.rmtree_force(entry)
                    if dry_run or not os.path.lexists(entry):
                        summary["set_aside_removed"].append(str(entry))
                except (OSError, KeyError, wt.GitError) as exc:
                    summary["errors"].append(f"kept {entry}: {exc}")

            # 2. Remove orphaned service snapshot directories
            svc_root = run_dir / "services"
            if svc_root.is_dir():
                live_prefixes = tuple(
                    f"{re.sub(r'[^A-Za-z0-9-]', '-', tid)[:20]}-"
                    for tid in run_live_leases
                )
                now_ts = time.time()
                for child in sorted(svc_root.iterdir()):
                    if not child.is_dir():
                        continue
                    if child.name in active_leases:
                        continue
                    if not live:
                        can_remove = True
                    elif any(child.name.startswith(f"{tid}-") for tid in run_merged):
                        can_remove = not child.name.startswith(live_prefixes)
                    elif fleet_db_ok and not child.name.startswith(live_prefixes):
                        try:
                            can_remove = (now_ts - child.stat().st_mtime) >= 60.0
                        except OSError:
                            can_remove = False
                    else:
                        can_remove = False
                    if not can_remove:
                        continue
                    if dry_run:
                        summary["service_dirs_removed"].append(str(child))
                    else:
                        services.rmtree_force(child)
                        if not child.exists():
                            summary["service_dirs_removed"].append(str(child))

            # 3. Remove dead ephemeral preview-repo runs (never real target-repo runs)
            if not live and (run_dir / "preview-repo").is_dir():
                if dry_run:
                    summary["ephemeral_runs_removed"].append(str(run_dir))
                else:
                    services.rmtree_force(run_dir)
                    if not run_dir.exists():
                        summary["ephemeral_runs_removed"].append(str(run_dir))

    # 4. Sweep refs/heads/jbi-parked/<task>-<hex> for tasks that each run with that task merged
    if has_repo:
        safe_merged = set() if unread else merged_tasks - unmerged_tasks
        refs = wt.git(repo_path, "for-each-ref", "--format=%(refname:short)", "refs/heads/jbi-parked/", check=False).splitlines()
        for ref in refs:
            short = ref.strip()
            if not short.startswith("jbi-parked/"):
                continue
            tail = short.removeprefix("jbi-parked/")
            # Format: <task_id>-<32_hex_uuid>
            m = re.match(r"^(.+)-[0-9a-f]{8,32}$", tail)
            if not m:
                continue
            tid = m.group(1)
            if tid not in safe_merged:
                continue
            if dry_run:
                summary["parked_refs_removed"].append(short)
            else:
                wt.git(repo_path, "branch", "-D", short, check=False)
                if wt.head(repo_path, f"refs/heads/{short}") is None:
                    summary["parked_refs_removed"].append(short)

        for ref in wt.git(repo_path, "for-each-ref", "--format=%(refname)", f"{wt.SAVED_REFS}/", check=False).splitlines():
            if ref.removeprefix(f"{wt.SAVED_REFS}/").split("/")[0] not in safe_merged:
                continue
            if not dry_run:
                wt.git(repo_path, "update-ref", "-d", ref, check=False)
            summary["saved_refs_removed"].append(ref)

    # 5. Docker cleanup: stale jbi-svc-build-* images, dangling images, and 64-hex anonymous dangling volumes
    if docker:
        try:
            imgs = subprocess.run(
                [docker, "images", "--format", "{{.Repository}}:{{.Tag}}"],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30,
            )
            for tag in [x.strip() for x in (imgs.stdout or "").splitlines() if x.strip()]:
                if tag.startswith("jbi-svc-build-") and tag not in active_images:
                    if dry_run:
                        summary["jbi_build_images_removed"].append(tag)
                    else:
                        rm = subprocess.run([docker, "rmi", "-f", tag], capture_output=True, text=True, timeout=60)
                        if rm.returncode == 0:
                            summary["jbi_build_images_removed"].append(tag)
        except Exception as exc:
            summary["errors"].append(f"docker images: {exc}")

        if not dry_run:
            try:
                subprocess.run([docker, "image", "prune", "-f"], capture_output=True, text=True, timeout=120)
                summary["dangling_images_pruned"] = True
            except Exception as exc:
                summary["errors"].append(f"docker image prune: {exc}")

        try:
            vols = subprocess.run(
                [docker, "volume", "ls", "-qf", "dangling=true"],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60,
            )
            anon = [v.strip() for v in (vols.stdout or "").splitlines() if _ANON_VOL_RE.fullmatch(v.strip())]
            if dry_run:
                summary["anonymous_volumes_removed"] = len(anon)
            else:
                removed = 0
                for i in range(0, len(anon), 200):
                    batch = anon[i : i + 200]
                    rm = subprocess.run([docker, "volume", "rm", *batch], capture_output=True, text=True, timeout=120)
                    if rm.returncode == 0:
                        removed += len([x for x in (rm.stdout or "").splitlines() if x.strip()])
                    else:
                        # Fallback one-by-one if one volume in the batch became busy
                        for v in batch:
                            r1 = subprocess.run([docker, "volume", "rm", v], capture_output=True, text=True, timeout=15)
                            if r1.returncode == 0:
                                removed += 1
                summary["anonymous_volumes_removed"] = removed
        except Exception as exc:
            summary["errors"].append(f"docker volumes: {exc}")

    return summary


def run_cli(args) -> int:
    res = run_gc(
        repo=args.repo,
        runs_dir=args.runs_dir,
        dry_run=bool(args.dry_run),
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        mode = "DRY-RUN" if res["dry_run"] else "GC"
        print(f"JBI {mode} Summary:")
        print(f"  Merged worktrees removed : {len(res['merged_worktrees_removed'])}")
        print(f"  Merged parked refs removed: {len(res['parked_refs_removed'])}")
        print(f"  Merged saved refs removed : {len(res['saved_refs_removed'])}")
        print(f"  Service snapshot dirs    : {len(res['service_dirs_removed'])}")
        print(f"  Set-aside .git entries   : {len(res['set_aside_removed'])}")
        print(f"  Ephemeral preview runs   : {len(res['ephemeral_runs_removed'])}")
        print(f"  Stale JBI build images   : {len(res['jbi_build_images_removed'])}")
        print(f"  Dangling images pruned   : {res['dangling_images_pruned']}")
        print(f"  Anonymous volumes removed: {res['anonymous_volumes_removed']}")
        if res["errors"]:
            print(f"  Warnings/errors ({len(res['errors'])}): {res['errors'][:5]}")
    return 0
