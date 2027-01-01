"""`jbi execute DAG [DAG ...]`: preflight, manifest, ports, signals, restart cap, resume."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, group


def task(tid, deps=()):
    return {"id": tid, "title": tid, "goal": "g", "deps": list(deps), "acceptance": "true"}


def write_dag(dirpath: Path, name: str, tasks, **root) -> Path:
    path = dirpath / name
    path.write_text(json.dumps({"project": name, "tasks": tasks, **root}), encoding="utf-8")
    return path


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)


class Arguments(Base):
    def test_comma_and_space_forms_give_the_same_list(self):
        spaced = group.split_dag_args(["a.json", "b.json", "c.json"])
        comma = group.split_dag_args(["a.json,b.json,c.json"])
        mixed = group.split_dag_args(["a.json,", "b.json", ",c.json"])
        founder = group.split_dag_args(["dag1, dag2, dag3"])
        self.assertEqual(spaced, ["a.json", "b.json", "c.json"])
        self.assertEqual(spaced, comma)
        self.assertEqual(spaced, mixed)
        self.assertEqual(founder, ["dag1", "dag2", "dag3"])

    def test_the_cli_parses_execute_with_both_forms(self):
        one = cli.parse_args(["execute", "a.json", "b.json"])
        two = cli.parse_args(["execute", "a.json,b.json"])
        self.assertEqual(one.command, "execute")
        self.assertEqual(group.split_dag_args(one.dags), group.split_dag_args(two.dags))
        self.assertEqual(cli.parse_args(["execute", "--resume", "g1"]).resume, "g1")


class Preflight(Base):
    def test_a_duplicate_task_id_is_refused(self):
        a = write_dag(self.tmp, "a.json", [task("T1")])
        b = write_dag(self.tmp, "b.json", [task("T1")])
        with self.assertRaisesRegex(group.GroupError, "duplicate task id T1"):
            group.preflight([a, b])

    def test_an_unresolved_dependency_is_refused(self):
        a = write_dag(self.tmp, "a.json", [task("T1", ["NOWHERE"])])
        b = write_dag(self.tmp, "b.json", [task("T2")])
        with self.assertRaisesRegex(group.GroupError, "unresolved dependency.*NOWHERE"):
            group.preflight([a, b])

    def test_a_dependency_listed_as_completed_or_pending_is_not_unresolved(self):
        a = write_dag(self.tmp, "a.json", [task("T1", ["OLD"])], completed_deps=["OLD"])
        b = write_dag(self.tmp, "b.json", [task("T2", ["OUT"])], pending_deps=["OUT"])
        self.assertEqual([m.name for m in group.preflight([a, b])], ["a", "b"])

    def test_a_cycle_across_dags_is_refused(self):
        a = write_dag(self.tmp, "a.json", [task("A", ["B"])], pending_deps=["B"])
        b = write_dag(self.tmp, "b.json", [task("B", ["A"])], pending_deps=["A"])
        with self.assertRaisesRegex(group.GroupError, "cycle"):
            group.preflight([a, b])

    def test_a_cycle_through_undeclared_cross_member_deps_is_refused(self):
        a = write_dag(self.tmp, "a.json", [task("A", ["B"])])      # no pending_deps: the edge comes from the group
        b = write_dag(self.tmp, "b.json", [task("B", ["A"])])
        with self.assertRaisesRegex(group.GroupError, "cycle"):
            group.preflight([a, b])

    def test_members_that_name_different_repos_are_refused(self):
        r1, r2 = self.tmp / "r1", self.tmp / "r2"
        for r in (r1, r2):
            r.mkdir()
            subprocess.run(["git", "init", "-q", str(r)], check=True)
        a = write_dag(self.tmp, "a.json", [task("T1")], repo=str(r1))
        b = write_dag(self.tmp, "b.json", [task("T2")], repo=str(r2))
        with self.assertRaisesRegex(group.GroupError, "different repos"):
            group.preflight([a, b])

    def test_the_same_repo_in_two_members_is_accepted(self):
        r1 = self.tmp / "r1"
        r1.mkdir()
        subprocess.run(["git", "init", "-q", str(r1)], check=True)
        a = write_dag(self.tmp, "a.json", [task("T1")], repo=str(r1))
        b = write_dag(self.tmp, "b.json", [task("T2")], repo=str(r1))
        self.assertEqual(len(group.preflight([a, b])), 2)

    def test_a_cross_member_dependency_is_accepted_and_held_through_pending_deps(self):
        a = write_dag(self.tmp, "a.json", [task("A1")])
        b = write_dag(self.tmp, "b.json", [task("B1", ["A1"])])      # undeclared: the group declares it
        members = group.preflight([a, b])
        self.assertEqual(members[1].undeclared, ["A1"])
        effective = group.effective_dag(members[1], self.tmp / "grp")
        from jbi import dag_loader
        plan = dag_loader.load(effective)
        self.assertEqual(plan["tasks"]["B1"]["status"], "paused")
        self.assertEqual(plan["tasks"]["B1"]["hold"], "waits for A1 to merge")

    def test_a_declared_cross_member_dependency_is_accepted(self):
        a = write_dag(self.tmp, "a.json", [task("A1")])
        b = write_dag(self.tmp, "b.json", [task("B1", ["A1"])], pending_deps=["A1"])
        members = group.preflight([a, b])
        self.assertEqual(members[1].undeclared, [])
        self.assertEqual(group.effective_dag(members[1], self.tmp / "grp"), b.resolve())


class Manifest(Base):
    def test_the_write_is_atomic_and_round_trips(self):
        path = self.tmp / "groups" / "g" / "group.json"
        doc = {"group": "g", "members": [{"name": "a", "port": 8100}]}
        group.write_json_atomic(path, doc)
        self.assertEqual(json.loads(path.read_text()), doc)
        self.assertEqual([p.name for p in path.parent.iterdir()], ["group.json"])   # no temp left
        with mock.patch("jbi.group.os.replace", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                group.write_json_atomic(path, {"group": "changed"})
        self.assertEqual(json.loads(path.read_text()), doc)       # a failed write leaves the old file whole
        self.assertEqual(group.load_manifest(self.tmp, "g")["group"], "g")

    def test_a_missing_group_is_a_clear_refusal(self):
        with self.assertRaisesRegex(group.GroupError, "No stored group"):
            group.load_manifest(self.tmp, "nope")


class Ports(Base):
    def test_ports_and_base_paths_are_unique_per_member(self):
        ports = group.assign_ports(3, 9000, is_free=lambda p: True)
        self.assertEqual(ports, [9000, 9002, 9004])
        busy = group.assign_ports(3, 9000, is_free=lambda p: p != 9002)
        self.assertEqual(busy, [9000, 9004, 9006])
        free = group.assign_ports(3, 0)
        self.assertEqual(len(set(free)), 3)
        paths = {group.base_path_for("g", n) for n in ("a", "b", "c")}
        self.assertEqual(len(paths), 3)
        self.assertEqual(group.base_path_for("g", "a"), "/jbi/g/a")

    def test_a_fresh_manifest_gives_each_member_its_own_port_run_and_base_path(self):
        dags = [write_dag(self.tmp, f"d{i}.json", [task(f"T{i}")]) for i in (1, 2, 3)]
        args = argparse.Namespace(dags=[str(d) for d in dags], name="wv", port=9100, repo=None)
        seen = {}

        def fake(self_sup, resume, install_signals=True):
            seen["m"] = json.loads(json.dumps(self_sup.manifest))
            return 0
        with mock.patch.object(group, "port_is_free", lambda p: True), \
                mock.patch.object(group.Supervisor, "run", fake):
            self.assertEqual(group._fresh(args, self.tmp), 0)
        members = seen["m"]["members"]
        for key in ("port", "run_id", "base_path", "run_dir"):
            self.assertEqual(len({m[key] for m in members}), 3, key)
        self.assertEqual([m["port"] for m in members], [9100, 9102, 9104])
        self.assertTrue((self.tmp / "groups" / "wv" / "group.json").is_file())


FAKE_CHILD = textwrap.dedent("""
    import os, signal, sys, time
    out, mode = sys.argv[1], sys.argv[2]
    def record(signum, frame):
        with open(out, "a") as f:
            f.write(signal.Signals(signum).name + "\\n")
        if mode == "stand-down":
            sys.exit(0)
    signal.signal(signal.SIGTERM, record)
    open(out + ".ready", "w").write("1")
    while True:
        time.sleep(0.05)
""")


def make_supervisor(tmp: Path, names, build, **kw):
    members = [{"name": n, "port": 9000 + 2 * i, "state": "pending", "pid": 0, "restarts": 0}
               for i, n in enumerate(names)]
    manifest = {"group": "g", "state": "pending", "members": members}
    return group.Supervisor(tmp / "g", manifest, build, spawn_gap=0, poll_s=0.02, **kw)


class Signals(Base):
    def test_the_first_signal_forwards_sigterm_and_the_second_forwards_sigkill(self):
        script = self.tmp / "child.py"
        script.write_text(FAKE_CHILD)
        outs = {n: self.tmp / f"{n}.sig" for n in ("a", "b")}

        def build(member, resume):
            return [sys.executable, str(script), str(outs[member["name"]]), "ignore"]
        sup = make_supervisor(self.tmp, ["a", "b"], build, kill_grace=0.3)
        result = {}
        thread = __import__("threading").Thread(
            target=lambda: result.update(rc=sup.run(resume=False, install_signals=False)))
        thread.start()
        deadline = time.time() + 10
        while time.time() < deadline and not all(Path(f"{o}.ready").exists() for o in outs.values()):
            time.sleep(0.05)
        self.assertTrue(all(Path(f"{o}.ready").exists() for o in outs.values()))
        sup.on_signal(signal.SIGINT)                     # first: SIGTERM to every child
        deadline = time.time() + 10
        while time.time() < deadline and not all(o.exists() for o in outs.values()):
            time.sleep(0.05)
        for out in outs.values():
            self.assertEqual(out.read_text().split(), ["SIGTERM"])
        self.assertTrue(thread.is_alive())               # the children ignore SIGTERM: supervisor still waits
        sup.on_signal(signal.SIGINT)                     # second: SIGTERM again, then SIGKILL of the group
        thread.join(8)
        if thread.is_alive():
            for p in list(sup.procs.values()):
                os.killpg(p.pid, signal.SIGKILL)
            thread.join(3)
            self.fail("the second signal did not end the children")
        for out in outs.values():                        # the child's own handler ran a second time
            self.assertEqual(out.read_text().split(), ["SIGTERM", "SIGTERM"])
        self.assertTrue(all(m["state"] == "stopped" for m in sup.members()))
        saved = json.loads((self.tmp / "g" / "group.json").read_text())
        self.assertEqual({m["state"] for m in saved["members"]}, {"stopped"})

    def test_a_child_that_stands_down_ends_the_group_without_a_kill(self):
        script = self.tmp / "child.py"
        script.write_text(FAKE_CHILD)
        outs = {n: self.tmp / f"{n}.sig" for n in ("a", "b")}
        sup = make_supervisor(self.tmp, ["a", "b"], lambda m, r: [
            sys.executable, str(script), str(outs[m["name"]]), "stand-down"])
        thread = __import__("threading").Thread(target=lambda: sup.run(resume=False, install_signals=False))
        thread.start()
        deadline = time.time() + 10
        while time.time() < deadline and not all(Path(f"{o}.ready").exists() for o in outs.values()):
            time.sleep(0.05)
        sup.on_signal(signal.SIGTERM)
        thread.join(15)
        self.assertFalse(thread.is_alive())
        self.assertFalse(sup.killing.is_set())
        for out in outs.values():
            self.assertEqual(out.read_text().split(), ["SIGTERM"])


GROUP_KILL_CHILD = textwrap.dedent("""
    import os, signal, subprocess, sys, time
    out = sys.argv[1]
    grand = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    open(out, "w").write(str(grand.pid))
    signal.signal(signal.SIGTERM, lambda *a: None)
    while True:
        time.sleep(0.05)
""")


class SecondSignal(Base):
    def test_the_second_signal_kills_the_whole_process_group_of_the_child(self):
        script = self.tmp / "child.py"
        script.write_text(GROUP_KILL_CHILD)
        out = self.tmp / "grand.pid"
        sup = make_supervisor(self.tmp, ["a"], lambda m, r: [sys.executable, str(script), str(out)],
                              kill_grace=0.2)
        thread = __import__("threading").Thread(target=lambda: sup.run(resume=False, install_signals=False))
        thread.start()
        deadline = time.time() + 10
        while time.time() < deadline and not out.exists():
            time.sleep(0.05)
        time.sleep(0.2)
        grand = int(out.read_text())
        try:
            sup.on_signal(signal.SIGINT)
            sup.on_signal(signal.SIGINT)
            thread.join(8)
            self.assertFalse(thread.is_alive())
            end = time.time() + 3
            while time.time() < end and os.path.exists(f"/proc/{grand}") and \
                    "Z" not in Path(f"/proc/{grand}/stat").read_text().rsplit(")", 1)[1][:3]:
                time.sleep(0.05)
            alive = os.path.exists(f"/proc/{grand}") and \
                "Z" not in Path(f"/proc/{grand}/stat").read_text().rsplit(")", 1)[1][:3]
            self.assertFalse(alive, "the grandchild of the child survived the second signal")
        finally:
            try:
                os.kill(grand, signal.SIGKILL)
            except OSError:
                pass


class ExitAndSpawn(Base):
    def test_exit_zero_is_done_only_when_every_task_merged(self):
        ok = self.tmp / "ok.py"
        ok.write_text("pass\n")
        for complete, want in ((True, "done"), (False, "stopped")):
            sup = make_supervisor(self.tmp / str(complete), ["a"], lambda m, r: [sys.executable, str(ok)],
                                  is_complete=lambda m, c=complete: c)
            sup.run(resume=False, install_signals=False)
            self.assertEqual(sup.members()[0]["state"], want)

    def test_member_complete_reads_the_run_state(self):
        from jbi import peer_coordination as pc
        for tasks, want in (({"A": {"status": "merged"}, "B": {"status": "merged"}}, True),
                            ({"A": {"status": "merged"}, "B": {"status": "ready"}}, False), ({}, False)):
            with mock.patch.object(pc, "_read_run_state_ro", lambda db, t=tasks: {"plan": {"tasks": t}}):
                self.assertEqual(group.member_complete({"run_dir": "/x"}), want)

    def test_a_child_spawned_while_stopping_gets_sigterm_at_once(self):
        script = self.tmp / "child.py"
        script.write_text(FAKE_CHILD)
        out = self.tmp / "a.sig"
        sup = make_supervisor(self.tmp, ["a"], lambda m, r: [sys.executable, str(script), str(out), "stand-down"])
        sup.stopping.set()                               # the signal came before the spawn finished
        sup._spawn(sup.members()[0], resume=False)
        proc = sup.procs["a"]
        try:
            # SIGTERM can land before the child installs its handler (-15), or after (0)
            self.assertIn(proc.wait(10), (0, -signal.SIGTERM))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)


class Restarts(Base):
    def test_a_child_that_always_fails_is_restarted_three_times_then_marked_failed(self):
        fail = self.tmp / "fail.py"
        fail.write_text("import sys; sys.exit(1)\n")
        ok = self.tmp / "ok.py"
        ok.write_text("import time; time.sleep(1.5)\n")
        starts: list[tuple[str, bool]] = []

        def build(member, resume):
            starts.append((member["name"], resume))
            return [sys.executable, str(fail if member["name"] == "bad" else ok)]
        sup = make_supervisor(self.tmp, ["bad", "good"], build, restart_delay=0.01,
                              is_complete=lambda m: True)
        rc = sup.run(resume=False, install_signals=False)
        states = {m["name"]: m for m in sup.members()}
        self.assertEqual(states["bad"]["state"], "failed")
        self.assertEqual(states["bad"]["restarts"], 3)
        self.assertEqual(states["good"]["state"], "done")          # the sibling is untouched
        self.assertEqual(states["good"]["restarts"], 0)
        bad = [r for n, r in starts if n == "bad"]
        self.assertEqual(bad, [False, True, True, True])           # 1 start, 3 restarts as resume
        self.assertEqual([r for n, r in starts if n == "good"], [False])
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads((self.tmp / "g" / "group.json").read_text())["state"], "failed")


class Resume(Base):
    def _member(self, name):
        return {"name": name, "base_path": f"/jbi/g/{name}", "port": 9000, "run_id": f"r-{name}",
                "run_dir": str(self.tmp / "runs" / f"r-{name}"), "effective_dag": "/x/dag.json"}

    def test_resume_builds_resume_run_dir_commands_never_dag_starts(self):
        member = self._member("a")
        argv = group.resume_command(member, ["--no-tailscale", "--ci-service", "ci-conductor", "--provider", "glm"])
        self.assertIn("resume", argv)
        self.assertEqual(argv[-1], member["run_dir"])
        self.assertNotIn("--dag", argv)
        self.assertNotIn("--start", argv)
        start = group.start_command(member, [])
        self.assertIn("--dag", start)
        self.assertNotIn("resume", start)
        parsed = cli.parse_args(argv[3:])                  # drop: python -m jbi
        self.assertEqual(parsed.command, "resume")
        # Commit 24db8f7 parses resume run_dir as str so `jbi resume all` works.
        self.assertEqual(parsed.run_dir, member["run_dir"])
        self.assertEqual(parsed.base_path, "/jbi/g/a")

    def test_execute_resume_launches_resume_for_every_member(self):
        home = self.tmp / "home"
        members = [self._member(n) for n in ("a", "b")]
        for m in members:
            m["run_dir"] = str(home / "runs" / m["run_id"])
            Path(m["run_dir"]).mkdir(parents=True)
            (Path(m["run_dir"]) / "run.db").write_text("")
            m.update(state="running", pid=0, restarts=2)
        group.write_json_atomic(home / "groups" / "g" / "group.json",
                                {"group": "g", "flags": ["--offline"], "state": "stopped",
                                 "supervisor_pid": 0, "members": members})
        launched = []

        class FakeProc:
            pid = 1

            def poll(self):
                return 0
        with mock.patch.object(group.subprocess, "Popen",
                               lambda argv, **kw: launched.append(argv) or FakeProc()), \
                mock.patch.object(group, "port_is_free", lambda p: True):
            args = argparse.Namespace(resume="g", dags=[], status=None, dry_run=False)
            self.assertEqual(group._resume(args, home), 0)
        self.assertEqual(len(launched), 2)
        for argv, m in zip(launched, members):
            self.assertIn("resume", argv)
            self.assertEqual(argv[-1], m["run_dir"])
            self.assertNotIn("--dag", argv)

    def test_resume_of_a_member_with_no_stored_run_is_refused(self):
        home = self.tmp / "home"
        m = self._member("a")
        group.write_json_atomic(home / "groups" / "g" / "group.json",
                                {"group": "g", "flags": [], "supervisor_pid": 0, "members": [m]})
        with self.assertRaisesRegex(group.GroupError, "no stored run"):
            group._resume(argparse.Namespace(resume="g", dry_run=False), home)


class ResumeSafety(Base):
    def _home(self, members, **top):
        home = self.tmp / "home"
        for m in members:
            m["run_dir"] = str(home / "runs" / m["run_id"])
            Path(m["run_dir"]).mkdir(parents=True)
            (Path(m["run_dir"]) / "run.db").write_text("")
        group.write_json_atomic(home / "groups" / "g" / "group.json",
                                {"group": "g", "flags": ["--offline"], "state": "stopped",
                                 "supervisor_pid": 0, "members": members, **top})
        return home

    def _m(self, name, port=9000, state="running"):
        return {"name": name, "base_path": f"/jbi/g/{name}", "port": port, "run_id": f"r-{name}",
                "effective_dag": "/x.json", "state": state, "pid": 0, "restarts": 0}

    def test_a_live_member_is_adopted_and_never_spawned_or_failed(self):
        home = self._home([self._m("a")])
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "jbi", "r-a"])
        try:
            Path(home / "runs" / "r-a" / "control.json").write_text(json.dumps({"pid": sleeper.pid}))
            spawned = []
            with mock.patch.object(group.subprocess, "Popen", lambda *a, **k: spawned.append(a) or None), \
                    mock.patch.object(group, "port_is_free", lambda p: True):
                sup_run = group.Supervisor.run

                def run(self_sup, resume, install_signals=True):
                    self_sup.poll_s = 0.02
                    def end():
                        self_sup.stopping.set()
                        sleeper.kill()
                    threading_timer = __import__("threading").Timer(0.5, end)
                    threading_timer.start()
                    return sup_run(self_sup, resume=resume, install_signals=False)
                with mock.patch.object(group.Supervisor, "run", run):
                    group._resume(argparse.Namespace(resume="g", dry_run=False), home)
            self.assertEqual(spawned, [])                 # no spawn for a live member
            saved = json.loads((home / "groups" / "g" / "group.json").read_text())
            self.assertNotEqual(saved["members"][0]["state"], "failed")
        finally:
            sleeper.kill()
            sleeper.wait()

    def test_a_dead_control_pid_is_resumed(self):
        home = self._home([self._m("a")])
        Path(home / "runs" / "r-a" / "control.json").write_text(json.dumps({"pid": 2 ** 22 - 3}))
        self.assertEqual(group.live_member_pid({"run_dir": str(home / "runs" / "r-a"), "run_id": "r-a"}), 0)

    def test_a_done_member_is_not_resumed(self):
        home = self._home([self._m("a", state="done"), self._m("b", 9002)])
        launched = []

        class FakeProc:
            pid = 1

            def poll(self):
                return 0
        with mock.patch.object(group.subprocess, "Popen", lambda argv, **kw: launched.append(argv) or FakeProc()), \
                mock.patch.object(group, "port_is_free", lambda p: True):
            group._resume(argparse.Namespace(resume="g", dry_run=False), home)
        self.assertEqual(len(launched), 1)
        self.assertEqual(launched[0][-1], str(home / "runs" / "r-b"))
        saved = json.loads((home / "groups" / "g" / "group.json").read_text())
        self.assertEqual(saved["members"][0]["state"], "done")

    def test_a_busy_stored_port_moves_on_and_a_free_one_is_kept(self):
        home = self._home([self._m("a", 9000), self._m("b", 9002)])
        seen = {}

        def fake(self_sup, resume, install_signals=True):
            seen["ports"] = [m["port"] for m in self_sup.manifest["members"]]
            return 0
        with mock.patch.object(group, "port_is_free", lambda p: p != 9000), \
                mock.patch.object(group.Supervisor, "run", fake):
            group._resume(argparse.Namespace(resume="g", dry_run=False), home)
        ports = seen["ports"]
        self.assertEqual(ports[1], 9002)                  # a free stored port is kept
        self.assertNotEqual(ports[0], 9000)               # the busy one moved
        self.assertEqual(len(set(ports)), 2)


class Flags(Base):
    def test_resume_keeps_cascade_provider_max_sessions_and_preview_flags(self):
        member = {"name": "a", "base_path": "/jbi/g/a", "port": 9000, "run_id": "r-a",
                  "run_dir": "/runs/r-a", "effective_dag": "/x.json"}
        args = cli.parse_args(["execute", "a.json", "--cascade", "glm", "--provider", "glm",
                               "--max-sessions", "5", "--publish-preview", "--registry", "/t/p.json"])
        shared = group._shared_flags(args)
        argv = group.resume_command(member, shared)
        parsed = cli.parse_args(argv[3:])
        self.assertEqual(parsed.command, "resume")
        self.assertEqual(parsed.cascade, "glm")
        self.assertEqual(parsed.provider, "glm")
        self.assertEqual(parsed.max_sessions, 5)
        self.assertTrue(parsed.publish_preview)
        self.assertEqual(parsed.registry, Path("/t/p-a.json"))
        start = cli.parse_args(group.start_command(member, shared)[3:])
        self.assertTrue(start.publish_preview)
        self.assertEqual(start.registry, Path("/t/p-a.json"))

    def test_execute_help_names_publish_preview_and_registry(self):
        text = subprocess.run([sys.executable, "-m", "jbi", "execute", "--help"],
                              capture_output=True, text=True).stdout
        self.assertIn("--publish-preview", text)
        self.assertIn("--registry", text)


class Start(Base):
    def _args(self, dags, **kw):
        return argparse.Namespace(dags=[str(d) for d in dags], name="wv", port=0, repo=None, **kw)

    def test_default_ports_are_deterministic(self):
        seen = []
        dags = [write_dag(self.tmp, f"d{i}.json", [task(f"T{i}")]) for i in (1, 2)]
        for n in (0, 1):
            def fake(self_sup, resume, install_signals=True):
                seen.append([m["port"] for m in self_sup.manifest["members"]])
                return 0
            args = self._args(dags)
            args.name = f"wv{n}"
            with mock.patch.object(group, "port_is_free", lambda p: True), \
                    mock.patch.object(group.Supervisor, "run", fake):
                group._fresh(args, self.tmp)
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0], [group.DEFAULT_PORT, group.DEFAULT_PORT + 2])

    def test_a_group_name_clash_is_refused_by_the_directory_lock(self):
        dags = [write_dag(self.tmp, "d1.json", [task("T1")])]
        (self.tmp / "groups" / "wv").mkdir(parents=True)      # no group.json yet: a start in progress
        with self.assertRaisesRegex(group.GroupError, "exists"):
            group._fresh(self._args(dags), self.tmp)

    def test_the_start_prints_the_original_dag_and_the_copy(self):
        import contextlib, io
        a = write_dag(self.tmp, "a.json", [task("A1")])
        b = write_dag(self.tmp, "b.json", [task("B1", ["A1"])])
        buf = io.StringIO()
        with mock.patch.object(group, "port_is_free", lambda p: True), \
                mock.patch.object(group.Supervisor, "run", lambda self, resume, install_signals=True: 0), \
                contextlib.redirect_stdout(buf):
            group._fresh(self._args([a, b]), self.tmp)
        text = buf.getvalue()
        self.assertIn(str(b.resolve()), text)
        self.assertIn(str(self.tmp / "groups" / "wv" / "dags" / "b.json"), text)


class DagCopy(Base):
    def test_the_copy_loads_to_the_same_plan_as_the_original(self):
        from jbi import dag_loader
        t = lambda i, deps=(): task(i, deps)
        original = self.tmp / "orig.json"
        original.write_text(json.dumps({"project": "p", "pending_deps": ["X1"],
                                        "nodes": {"Z": t("Z"), "A": t("A", ["Z", "Y1"]), "M": t("M", ["X1"])}}))
        other = write_dag(self.tmp, "o.json", [t("X1"), t("Y1")])
        members = group.preflight([original, other])
        copy = group.effective_dag(members[0], self.tmp / "grp")
        self.assertNotEqual(copy, original.resolve())
        self.assertEqual(list(json.loads(copy.read_text())["nodes"]), ["Z", "A", "M"])
        reference = self.tmp / "ref.json"          # the original with the dep declared by hand
        doc = json.loads(original.read_text())
        doc["pending_deps"] = ["X1", "Y1"]
        reference.write_text(json.dumps(doc))
        a, b = dag_loader.load(reference), dag_loader.load(copy)
        self.assertEqual(list(a["tasks"]), list(b["tasks"]))
        self.assertEqual(a["waves"], b["waves"])
        self.assertEqual(b["tasks"]["A"]["hold"], "waits for Y1 to merge")


class Status(Base):
    def test_status_shows_a_bar_for_each_member_a_total_and_the_waiting_holds(self):
        from jbi import peer_coordination as pc
        home = self.tmp / "home"
        members = []
        for name, tasks in (("a", {"A1": {"status": "merged"}, "A2": {"status": "ready"}}),
                            ("b", {"B1": {"status": "paused", "hold": "waits for A2 to merge"}})):
            m = {"name": name, "port": 9000, "state": "running", "pid": 5, "restarts": 0,
                 "run_dir": str(home / "runs" / name), "tasks": list(tasks)}
            m["_t"] = tasks
            members.append(m)
        tasks_by_run = {m["run_dir"]: m.pop("_t") for m in members}
        group.write_json_atomic(home / "groups" / "g" / "group.json",
                                {"group": "g", "state": "running", "supervisor_pid": 7, "members": members})

        def fake_state(db):
            return {"plan": {"tasks": tasks_by_run[str(Path(db).parent)]}}
        with mock.patch.object(pc, "_read_run_state_ro", fake_state):
            text = group.format_status(home, "g")
        self.assertIn("1/2", text)
        self.assertIn("0/1", text)
        self.assertIn("total", text)
        self.assertIn("1/3", text)
        self.assertIn("B1 -> A2 (a)", text)


if __name__ == "__main__":
    unittest.main()
