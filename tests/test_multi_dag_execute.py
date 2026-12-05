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
        sup = make_supervisor(self.tmp, ["a", "b"], build)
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
        sup.on_signal(signal.SIGINT)                     # second: SIGKILL
        thread.join(15)
        self.assertFalse(thread.is_alive())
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
        sup = make_supervisor(self.tmp, ["bad", "good"], build, restart_delay=0.01)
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
        self.assertEqual(parsed.run_dir, Path(member["run_dir"]))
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
