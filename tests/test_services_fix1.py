"""Brief jbi-services-fix1: the verify findings on the fence and services system.

Every probe uses a fixture that the test creates: a listener on a unix socket in a temp
directory, a file under HOME that the test writes, a planted script that writes a marker.
No probe connects to a host daemon or a production port.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import harness as H
from claude_mux_lite import sandbox
from jbi import resume, services as S, worktrees as wt
from tests.test_agent_services import Base, HAS_BWRAP, git, make_repo, run_fenced

PROBE = ("import socket, sys\nfor p in sys.argv[1:]:\n    s = socket.socket(socket.AF_UNIX)\n    s.settimeout(3)\n"
         "    try:\n        s.connect(p); print('REACHED', p)\n    except OSError as e:\n"
         "        print('BLOCKED', p, type(e).__name__)\n")


class Listener:
    """A unix listener that the test owns. It records each accepted connection."""

    def __init__(self, path: Path):
        self.path, self.accepted = Path(path), []
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.bind(str(self.path))
        self.sock.listen(8)
        self.sock.settimeout(0.2)
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stop.is_set():
            try:
                c, _ = self.sock.accept()
                self.accepted.append(True)
                c.close()
            except OSError:
                continue

    def close(self):
        self.stop.set()
        self.sock.close()


def bind_indexes(argv: list[str]) -> list[tuple[int, str, str]]:
    return [(i, argv[i], argv[i + 2]) for i, a in enumerate(argv)
            if a in ("--bind", "--ro-bind") and i + 2 < len(argv)]


class F1Base(Base):
    def forged(self, repo: Path, target: str) -> None:
        """What an agent can do: write a marker and plant a symlink to any host path."""
        d = repo / "src" / "x"
        d.mkdir(parents=True, exist_ok=True)
        (d / ".jbi-linked-deps").write_text("")
        os.symlink(target, d / "evil")
        nm = repo / "node_modules"
        nm.mkdir(exist_ok=True)
        (nm / ".jbi-linked-deps").write_text("")
        os.symlink(target, nm / "evil2")


class F1ForgedMarker(F1Base):
    def test_a_forged_marker_to_the_docker_socket_gives_no_bind(self):
        repo = make_repo(self.tmp)
        self.forged(repo, os.path.realpath("/var/run/docker.sock"))
        self.assertEqual(sandbox.dependency_bind_args(repo), [])

    def test_a_forged_marker_to_the_user_runtime_dir_gives_no_bind(self):
        repo = make_repo(self.tmp)
        self.forged(repo, f"/run/user/{os.getuid()}")
        self.assertEqual(sandbox.dependency_bind_args(repo), [])

    def test_a_forged_marker_to_a_home_dir_outside_the_allowlist_gives_no_bind(self):
        repo = make_repo(self.tmp)
        secret = self.home_fixture("secret")
        (secret / "prod.env").write_text("TOKEN=forged-marker-leak\n")
        self.forged(repo, str(secret))
        self.assertEqual(sandbox.dependency_bind_args(repo), [])
        if HAS_BWRAP:
            with sandbox.LinuxSandbox(repo) as fence:
                out = run_fenced(fence.argv(f"cat {secret}/prod.env || echo HIDDEN"))
            self.assertNotIn("forged-marker-leak", out.stdout)
            self.assertIn("HIDDEN", out.stdout)

    def test_a_forged_record_target_outside_the_source_root_is_refused_at_read(self):
        source = self.home_fixture("src")
        (source / "node_modules" / "pkg").mkdir(parents=True)
        repo = make_repo(self.tmp)
        path = sandbox.write_deps_record(repo, source, [])
        doc = json.loads(path.read_text())
        doc["binds"] = ["/run", str(Path.home()), str(source), str(source / "node_modules")]
        path.write_text(json.dumps(doc))
        self.assertEqual(sandbox.dependency_bind_args(repo),
                         ["--ro-bind", str(source / "node_modules"), str(source / "node_modules")])

    def test_a_bind_target_with_an_env_file_is_refused(self):
        source = self.home_fixture("src")
        (source / "node_modules" / "pkg").mkdir(parents=True)
        (source / "node_modules" / ".env.local").write_text("X=1\n")
        self.assertFalse(sandbox.bind_target_allowed(str(source / "node_modules"), str(source)))
        for bad in ("/run", "/proc", "/etc", "/sys", "/dev"):
            self.assertIsNone(sandbox.safe_source_root(bad))
        self.assertIsNone(sandbox.safe_source_root(Path.home()))

    def test_the_record_lives_outside_the_worktree(self):
        repo = make_repo(self.tmp)
        with mock.patch.dict(os.environ, {"JBI_DEPS_RECORD_DIR": str(repo / ".rec")}):
            self.assertIsNone(sandbox.write_deps_record(repo, self.home_fixture("s"), []))

    @unittest.skipUnless(HAS_BWRAP, "bwrap is required")
    def test_a_real_linked_node_modules_resolves_with_node_require(self):
        if not shutil.which("node"):
            self.skipTest("node is required")
        source = self.home_fixture("deps")
        (source / "node_modules" / "leftpad").mkdir(parents=True)
        (source / "node_modules" / "leftpad" / "index.js").write_text("module.exports = 'require-ok'\n")
        repo = make_repo(self.tmp)
        (repo / ".gitignore").write_text("node_modules/\n")
        git(repo, "add", ".gitignore")
        git(repo, "commit", "-q", "-m", "ignore")
        with mock.patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(source)}):
            self.assertEqual(wt.link_ignored_deps(repo, repo), ["node_modules"])
        with sandbox.LinuxSandbox(repo) as fence:
            out = run_fenced(fence.argv("node -e \"console.log(require('leftpad'))\""))
        self.assertIn("require-ok", out.stdout, out.stdout + out.stderr)

    @unittest.skipUnless(HAS_BWRAP, "bwrap is required")
    def test_every_mask_comes_after_every_bind_in_both_fences(self):
        source = self.home_fixture("deps")
        (source / "node_modules" / "pkg").mkdir(parents=True)
        repo = make_repo(self.tmp)
        (repo / ".gitignore").write_text("node_modules/\n")
        git(repo, "add", ".gitignore")
        git(repo, "commit", "-q", "-m", "ignore")
        with mock.patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(source)}):
            wt.link_ignored_deps(repo, repo)
        services = Path(tempfile.mkdtemp(prefix="jsv-", dir="/tmp"))
        self.addCleanup(lambda: shutil.rmtree(services, ignore_errors=True))
        with sandbox.LinuxSandbox(repo, services_dir=services) as fence:
            agent = fence.argv("true")
        acceptance = sandbox.acceptance_argv("true", repo, services_dir=services)
        for label, argv in (("agent", agent), ("acceptance", acceptance)):
            entries = bind_indexes(argv)
            masks = [i for i, _kind, src_dest in [(i, k, argv[i + 1]) for i, k, _d in entries] if src_dest == "/dev/null"]
            binds = [i for i, _k, _d in entries if argv[i + 1] != "/dev/null"]
            self.assertTrue(masks, label)
            self.assertTrue(any(argv[i + 1] == str(source / "node_modules") for i in binds), label)
            self.assertGreater(min(masks), max(binds), label)
            self.assertIn(os.path.realpath("/run/docker.sock"), [argv[i + 2] for i in masks], label) \
                if os.path.exists("/run/docker.sock") else None


class F1aPreLinkedWorktree(F1Base):
    """fix2: a worktree linked before fix1 already holds node_modules. A relink must still
    record it, when the host marker is there AND every top-level link resolves under the
    deps source root. A marker alone, or a link outside the root, grants nothing."""

    def _setup(self):
        source = self.home_fixture("deps")
        (source / "node_modules" / "pkg").mkdir(parents=True)
        (source / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1\n")
        repo = make_repo(self.tmp)
        (repo / ".gitignore").write_text("node_modules/\n")
        git(repo, "add", ".gitignore")
        git(repo, "commit", "-q", "-m", "ignore")
        return source, repo

    def test_a_pre_linked_node_modules_gets_a_record_and_its_bind(self):
        source, repo = self._setup()
        with mock.patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(source)}):
            wt.link_ignored_deps(repo, repo)
            for rec in Path(os.environ["JBI_DEPS_RECORD_DIR"]).iterdir():
                rec.unlink()                     # the pre-fix1 state: links exist, no record
            wt.link_ignored_deps(repo, repo)
        doc = sandbox.read_deps_record(repo)
        self.assertIsNotNone(doc)
        self.assertEqual(doc["marker_dirs"], ["node_modules"])
        nm = str(source / "node_modules")
        self.assertIn(nm, doc["binds"])
        self.assertEqual(sandbox.dependency_bind_args(repo)[:3], ["--ro-bind", nm, nm])

    def test_a_pre_existing_dir_with_a_link_outside_the_root_is_not_recorded(self):
        source, repo = self._setup()
        (repo / "node_modules").mkdir()
        (repo / "node_modules" / ".jbi-linked-deps").write_text("")
        os.symlink(source / "node_modules" / "pkg", repo / "node_modules" / "pkg")
        os.symlink(os.path.realpath("/var/run/docker.sock"), repo / "node_modules" / "evil")
        self.assertFalse(wt._prelinked_under_root(repo / "node_modules", source, repo))
        # With a real file present (not a stale symlink-only dir), link_ignored_deps leaves it unrecorded.
        (repo / "node_modules" / "real.txt").write_text("x\n")
        with mock.patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(source)}):
            wt.link_ignored_deps(repo, repo)
        doc = sandbox.read_deps_record(repo) or {}
        self.assertEqual(doc.get("marker_dirs", []), [])
        self.assertEqual(sandbox.dependency_bind_args(repo), [])
        # Commit 37bdb85 self-heals a symlink-only dir by removing the tampered dir (and evil link)
        # and linking only under the deps source root.
        (repo / "node_modules" / "real.txt").unlink()
        with mock.patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(source)}):
            wt.link_ignored_deps(repo, repo)
        self.assertFalse(os.path.lexists(repo / "node_modules" / "evil"))
        nm = str(source / "node_modules")
        self.assertEqual(sandbox.dependency_bind_args(repo), ["--ro-bind", nm, nm])

    def test_a_pre_linked_dir_with_a_link_into_the_worktree_is_recorded(self):
        source, repo = self._setup()
        (repo / "tg-ui").mkdir()
        (repo / "node_modules").mkdir()
        (repo / "node_modules" / ".jbi-linked-deps").write_text("")
        os.symlink(source / "node_modules" / "pkg", repo / "node_modules" / "pkg")
        os.symlink(repo / "tg-ui", repo / "node_modules" / "tg-ui")
        (repo / "node_modules" / "@scope").mkdir()
        os.symlink(repo / "tg-ui", repo / "node_modules" / "@scope" / "ui")
        with mock.patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(source)}):
            wt.link_ignored_deps(repo, repo)
        doc = sandbox.read_deps_record(repo) or {}
        self.assertEqual(doc.get("marker_dirs"), ["node_modules"])
        nm = str(source / "node_modules")
        self.assertEqual(sandbox.dependency_bind_args(repo), ["--ro-bind", nm, nm])

    def test_a_pre_existing_dir_without_the_marker_is_not_recorded(self):
        source, repo = self._setup()
        (repo / "node_modules").mkdir()
        os.symlink(source / "node_modules" / "pkg", repo / "node_modules" / "pkg")
        self.assertFalse(wt._prelinked_under_root(repo / "node_modules", source, repo))
        # Commit 37bdb85 self-heals unmarked symlink-only dirs but never records or deletes a real install.
        (repo / "node_modules" / "real.txt").write_text("installed\n")
        with mock.patch.dict(os.environ, {"JBI_DEPS_SOURCE": str(source)}):
            wt.link_ignored_deps(repo, repo)
        self.assertEqual(sandbox.dependency_bind_args(repo), [])


class F8Snapshot(F1Base):
    def test_the_snapshot_drops_a_planted_link_dir_and_its_fence_binds_nothing(self):
        repo = make_repo(self.tmp)
        (repo / ".gitignore").write_text("node_modules/\n")
        git(repo, "add", ".gitignore")
        git(repo, "commit", "-q", "-m", "ignore")
        self.forged(repo, os.path.realpath("/var/run/docker.sock"))
        dest = S.snapshot_tree(repo, self.tmp / "snap")
        self.assertFalse(os.path.lexists(dest / "node_modules"))
        self.assertEqual(sandbox.dependency_bind_args(dest, record_of=repo), [])
        self.assertEqual(sandbox.dependency_bind_args(dest), [])


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class F1F7MaskReach(Base):
    """A later bind of a socket's parent re-opened a /dev/null mask (proven on bwrap 0.9.0).
    A fixture socket under a re-exposed HOME allowlist dir stands in for a daemon socket."""

    def test_a_socket_under_an_allowed_home_dir_is_refused_in_both_fences(self):
        home = Path.home()
        tools = home / f".jf{os.getpid() % 10000}"
        tools.mkdir()
        self.addCleanup(lambda: shutil.rmtree(tools, ignore_errors=True))
        listener = Listener(tools / "d.sock")
        self.addCleanup(listener.close)
        rel = tools.name
        repo = make_repo(self.tmp)
        (repo / "probe.py").write_text(PROBE)
        cmd = f"python3 -I probe.py {listener.path}"
        with sandbox.LinuxSandbox(repo, home_allow=[rel]) as fence:
            agent = run_fenced(fence.argv(cmd))
        acceptance = run_fenced(sandbox.acceptance_argv(cmd, repo, home_allow=[rel]))
        for label, out in (("agent", agent), ("acceptance", acceptance)):
            self.assertIn("BLOCKED", out.stdout, f"{label}: {out.stdout} {out.stderr}")
            self.assertNotIn("REACHED", out.stdout, label)
        self.assertEqual(listener.accepted, [])

    def test_resolved_and_cups_sockets_are_masked_in_both_fences(self):
        # Argv inspection only: the test never connects to a host daemon.
        repo = make_repo(self.tmp)
        with sandbox.LinuxSandbox(repo) as fence:
            agent = fence.argv("true")
        acceptance = sandbox.acceptance_argv("true", repo)
        wanted = [p for p in ("/run/systemd/resolve/io.systemd.Resolve", "/run/cups/cups.sock",
                              "/var/snap/cups/common/run/cups.sock") if os.path.exists(p)]
        if not wanted:
            self.skipTest("no resolved or CUPS socket on this host")
        for label, argv in (("agent", agent), ("acceptance", acceptance)):
            masked = {argv[i + 2] for i, a in enumerate(argv) if a == "--ro-bind" and argv[i + 1] == "/dev/null"}
            for path in wanted:
                if path.startswith("/run/cups"):
                    continue                       # /run is a tmpfs: the CUPS dir is absent there
                self.assertIn(os.path.realpath(path), masked, f"{label} {path}")


class F2RecordUnderLock(unittest.TestCase):
    def test_two_threads_store_the_list_that_the_manager_holds(self):
        stored: list[list[str]] = [[]]
        first = threading.Event()

        def record(jobs):
            ids = [j["id"] for j in jobs]
            if ids == ["a"] and not first.is_set():
                first.set()
                time.sleep(0.3)                    # a slow first writer
            stored[0] = ids

        tmp = Path(tempfile.mkdtemp(prefix="jbi-f2-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        mgr = S.ServiceManager(tmp, run_id="r", record=record, socket_root=tmp)
        lease = S.Lease("t", "l", tmp, tmp)
        spec = S.ServiceSpec("api", "process", 1, start="x")
        a = threading.Thread(target=mgr._register, args=("a", lease, spec, None))
        a.start()
        first.wait(2)
        b = threading.Thread(target=mgr._register, args=("b", lease, spec, None))
        b.start()
        a.join()
        b.join()
        self.assertEqual(stored[0], mgr.gate_ids())
        self.assertEqual(stored[0], ["a", "b"])


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class F3Corepack(Base):
    def test_corepack_yarn_runs_in_a_real_fence(self):
        cache = Path.home() / ".cache" / "node" / "corepack" / "v1" / "yarn"
        versions = sorted(p.name for p in cache.iterdir() if p.is_dir() and p.name[:1].isdigit()) \
            if cache.is_dir() else []
        corepack = shutil.which("corepack", path=H.fence_env()["PATH"])
        if not versions or not corepack:
            self.skipTest("no corepack yarn cache on this host")
        version = versions[-1]
        repo = make_repo(self.tmp)
        (repo / "package.json").write_text(json.dumps({"name": "fx", "packageManager": f"yarn@{version}"}))
        with sandbox.LinuxSandbox(repo) as fence:
            out = run_fenced(fence.argv(f"COREPACK_ENABLE_NETWORK=0 {corepack} yarn --version"), timeout=120)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn(version, out.stdout)


class F5HomeAllowReachesAgentBash(Base):
    def test_a_services_json_entry_is_visible_in_agent_bash(self):
        if not HAS_BWRAP:
            self.skipTest("bwrap is required")
        tools = self.home_fixture("tool")
        (tools / "marker.txt").write_text("allow-visible\n")
        rel = tools.relative_to(Path.home()).as_posix()
        repo = make_repo(self.tmp, {"version": 1, "sandbox": {"home_allow": [rel]},
                                    "services": {"a": {"kind": "process", "start": "x", "port": 1}}})
        config = S.load_config(repo)
        guard = H.BashGuard(repo, ("src",))
        from claude_mux_lite.private_git import PrivateGit
        scratch = Path(tempfile.mkdtemp(prefix="jbi-f5-"))
        self.addCleanup(lambda: shutil.rmtree(scratch, ignore_errors=True))
        private = PrivateGit(guard, scratch)
        self.addCleanup(private.__exit__)
        argv, fence = sandbox.fenced_argv(guard, f"cat {tools}/marker.txt", private, scratch,
                                          home_allow=config.home_allow)
        with fence:
            out = run_fenced(argv)
        self.assertIn("allow-visible", out.stdout, out.stdout + out.stderr)

    def test_lite_harness_bash_sees_its_home_allow_entry(self):
        # Guards the LiteHarness -> fenced_argv link (verify2-B): the harness must pass its list.
        if not HAS_BWRAP:
            self.skipTest("bwrap is required")
        tools = self.home_fixture("lite")
        (tools / "marker.txt").write_text("lite-allow-visible\n")
        rel = tools.relative_to(Path.home()).as_posix()
        repo = make_repo(self.tmp)

        class Tracking:
            def authorize_write(self, *a, **k):
                return None
        lite = H.LiteHarness(workdir=repo, model="m", task_id="t1", tracking=Tracking(), owns=("src",),
                             transport=lambda p: {}, home_allow=(rel,))
        self.addCleanup(lambda: lite._finish(H.HarnessResult()))
        out = lite._t_bash({"command": f"cat {tools}/marker.txt || echo HIDDEN"}, time.monotonic() + 60)
        self.assertIn("lite-allow-visible", out, out)

    def test_the_lite_spec_and_neutral_launch_carry_the_list(self):
        from jbi import shim
        _argv, env = shim.neutral_launch({"cmd": ["py", "-m", "claude_mux_lite", "s.json"], "provider": "glm"},
                                         {"PATH": "/bin", sandbox.HOME_ALLOW_ENV: "tools/x"})
        self.assertEqual(env[sandbox.HOME_ALLOW_ENV], "tools/x")
        src = (Path(H.__file__).parent / "__main__.py").read_text()
        self.assertIn('spec.get("home_allow")', src)
        sup_src = (Path(S.__file__).parent / "supervisor.py").read_text()
        self.assertIn('spec["home_allow"]', sup_src)


NO_TOOL = mock.patch("jbi.tool_fence.run", side_effect=AssertionError("a tool started"))


class F6HostNeverRunsWorktreeTsc(Base):
    def _planted(self):
        repo = make_repo(self.tmp)
        (repo / ".gitignore").write_text("node_modules/\npkg/dist/\n")
        (repo / "pkg" / "src").mkdir(parents=True)
        (repo / "pkg" / "tsconfig.build.json").write_text("{}")
        (repo / "pkg" / "src" / "i.ts").write_text("export const v = 1;\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "pkg")
        marker = self.tmp / "TSC-RAN"
        for where in (repo / "node_modules" / ".bin", repo / "pkg" / "node_modules" / ".bin"):
            where.mkdir(parents=True)
            tsc = where / "tsc"
            tsc.write_text(f"#!/bin/sh\necho host > {marker}\n")
            tsc.chmod(0o755)
        return repo, marker

    def test_a_planted_worktree_tsc_is_never_executed(self):
        repo, marker = self._planted()
        with NO_TOOL:                       # the fence hides the marker, so it cannot show that JBI called the tool
            wt.refresh_linked_workspace_dists(repo)
            self.assertFalse(marker.exists(), "the host ran a tsc from the worktree")
            wt.refresh_linked_workspace_dists(repo, source_root=repo)
            self.assertFalse(marker.exists(), "the host ran a tsc from the worktree as its source root")

    def test_a_link_from_the_source_root_into_the_worktree_is_refused(self):
        repo, marker = self._planted()
        source = self.home_fixture("src")
        (source / "node_modules" / ".bin").mkdir(parents=True)
        os.symlink(repo / "node_modules" / ".bin" / "tsc", source / "node_modules" / ".bin" / "tsc")
        with NO_TOOL:
            wt.refresh_linked_workspace_dists(repo, source_root=source)
        self.assertFalse(marker.exists())

    def test_a_tsc_under_the_deps_source_root_still_rebuilds(self):
        repo, marker = self._planted()
        source = self.home_fixture("src")
        good = repo / "GOOD-TSC"
        (source / "node_modules" / ".bin").mkdir(parents=True)
        tsc = source / "node_modules" / ".bin" / "tsc"
        tsc.write_text(f"#!/bin/sh\nmkdir -p dist && echo x > dist/i.js && echo ok > {good}\n")
        tsc.chmod(0o755)
        self.assertEqual(wt.refresh_linked_workspace_dists(repo, source_root=source), ["pkg/dist"])
        self.assertTrue(good.exists())
        self.assertFalse(marker.exists())


class F6LiteChildIgnoresWorktreeModules(Base):
    def test_a_planted_module_in_the_worktree_never_runs_in_the_lite_child(self):
        from jbi import shim
        repo = make_repo(self.tmp)
        marker = self.tmp / "PLANTED-RAN"
        (repo / "json.py").write_text(f"open({str(marker)!r}, 'w').write('x')\nraise SystemExit(9)\n")
        root = Path(H.__file__).resolve().parent.parent
        argv, env = shim.neutral_launch({"cmd": [sys.executable, "-m", "claude_mux_lite", "/nonexistent.json"],
                                         "provider": "glm", "env": {"PYTHONPATH": str(root)}},
                                        {"PATH": os.environ.get("PATH", "/usr/bin"), "HOME": str(Path.home())})
        subprocess.run(argv, cwd=repo, env=env, capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
        self.assertFalse(marker.exists(), "the host lite child imported a worktree module")


class L1ReaperSeesUse(Base):
    def test_a_bridge_connection_moves_the_idle_clock(self):
        now = [100.0]
        mgr = S.ServiceManager(self.tmp, run_id="r", clock=lambda: now[0], socket_root=self.sockets)
        lease = S.Lease("t", "l", self.tmp, self.sockets, last_used=0.0)
        dial = mgr._touching(lease, lambda: "conn")
        now[0] = 500.0
        self.assertEqual(dial(), "conn")
        self.assertEqual(lease.last_used, 500.0)

    def test_the_reaper_leaves_a_lease_that_an_acceptance_run_holds(self):
        mgr = S.ServiceManager(self.tmp, run_id="r", clock=lambda: 1000.0, socket_root=self.sockets)
        self.addCleanup(mgr._stopping.set)
        down = []
        mgr.down = lambda task, names=None: down.append(task)
        for task in ("held", "idle"):
            mgr.leases[task] = S.Lease(task, task, self.tmp, self.sockets, last_used=0.0)
        mgr.leases["held"].in_use = True
        mgr._ensure_reaper(0.4)
        time.sleep(0.7)
        self.assertIn("idle", down)
        self.assertNotIn("held", down)
        mgr.leases["held"].in_use = False
        time.sleep(0.5)
        self.assertIn("held", down)


class L2ResumeDocker(unittest.TestCase):
    def test_resume_removes_labelled_containers_and_survives_a_hung_docker(self):
        tmp = Path(tempfile.mkdtemp(prefix="jbi-l2-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        log = tmp / "docker.log"
        docker = tmp / "docker"
        docker.write_text(f"#!/bin/sh\necho \"$@\" >> {log}\n[ \"$1\" = ps ] && echo c1\nexit 0\n")
        docker.chmod(0o755)
        report = resume.OrphanReport()
        resume.reclaim_service_containers("r-run", report, docker_path=str(docker))
        self.assertIn("rm -v -f c1", log.read_text())
        self.assertIn("removed service container c1", report.notes)
        orphan = resume.orphaned("r-run", tmp, docker_path=str(docker), gatectl_path=str(docker))
        self.assertIn("removed service container c1", orphan.notes)
        hung = tmp / "hung"
        hung.write_text("#!/bin/sh\nexec sleep 30\n")
        hung.chmod(0o755)
        report = resume.OrphanReport()
        with mock.patch.object(resume, "DOCKER_TIMEOUT", 1):
            start = time.monotonic()
            resume.reclaim_service_containers("r-run", report, docker_path=str(hung))
        self.assertLess(time.monotonic() - start, 10)
        self.assertTrue(any("timed out" in n for n in report.notes), report.notes)


if __name__ == "__main__":
    unittest.main()
