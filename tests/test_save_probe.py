"""No session starts while JBI cannot save the work, and an owed revert reaches no commit (review of keep-work, 2026-12-31)."""
from __future__ import annotations

import os
import subprocess
import time
import unittest
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, engine, registry_tests, rigor, supervisor, worktrees as wt
from tests.test_host_env import write
from tests.test_host_faults import BACKEND, NoFence
from tests.test_work_is_kept import Trees

HDR = f"{BACKEND}/src/platform-direct/native/__tests__/header-census.ts"
FULL = OSError(28, "no space")
STOP = (False, "stopped", "m")


class Probe(NoFence):
    def make(self, *a, **kw):
        sup = super().make(*a, **kw)
        write(self.repo, {"ro.txt": "one\n"})
        wt.commit_all(self.repo, "a file of the base")
        return sup

    def full(self):
        return mock.patch.object(wt.tempfile, "TemporaryDirectory", side_effect=FULL)

    def begin(self, resume_after="acceptance", **kw):
        self.start({"x.txt": "one\n"}, owns=["x.txt"], reads=["ro.txt"], **kw)
        self.sup._sync_with_origin_base = lambda *a: (True, [])
        self.sup._run_near_tests = lambda *a, **k: (True, [])
        self.sup._task_update("a", status="ready", resume_after=resume_after)
        self.clock, self.sessions = time.time(), []

    def sessions_write(self, files, verdict="PASS"):
        """A session writes `files` and a receipt. Each session is one recorded dispatch."""
        where, real = [], briefs.write

        def brief(*a, **k):
            made = real(*a, **k)
            where[:] = [made[1]]
            return made

        def session(task, role, cmd, cwd, provider, model, attempt, **kw):
            self.sessions.append((role, (cwd / "ro.txt").read_text()))
            self.sup._task_update("a", total_dispatches=len(self.sessions))
            write(cwd, {k: v.format(n=len(self.sessions)) for k, v in files.items()})
            where[0].parent.mkdir(parents=True, exist_ok=True)
            where[0].write_text(f"BRIEF {task} | {role} | {verdict}\nDone.\n")
            return mock.Mock(status={"reason": "ended"}, exit_code=0, output="ok", timed_out=False)
        self.sup.run_session = session
        patch = mock.patch.object(briefs, "write", side_effect=brief)
        patch.start()
        self.addCleanup(patch.stop)

    def ticks(self, n):
        with mock.patch.object(supervisor.time, "time", side_effect=lambda: self.clock):
            for _ in range(n):
                self.clock = max(self.clock, float(self.doc().get("infra_retry_at") or 0) + 1)
                self.sup._retry_due_infra_requests()
                if self.doc()["status"] == "ready":
                    self.sup._run_task("a")

    def open_requests(self):
        return {k: v for k, v in (self.store.read("/requests") or {}).items() if v["status"] == "open"}

    # F1
    def test_a_lasting_fault_starts_one_session_and_ends_in_one_request(self):
        self.begin()
        self.sessions_write({"rev.txt": "{n}\n"})
        with self.full():
            self.ticks(1)
            started = len(self.sessions)        # one stage: its reviewers start together
            self.ticks(29)
        self.assertEqual(len(self.sessions), started)
        self.assertEqual({role for role, _text in self.sessions} & {"implement"}, set())
        doc = self.doc()
        self.assertEqual((doc["status"], int(doc.get("attempts") or 0), doc["resume_after"]), ("request", 0, "acceptance"))
        self.assertEqual(doc["save_faults"], supervisor.SAVE_PROBES + 1)
        self.assertTrue((self.tree / "rev.txt").exists())
        (request,) = self.open_requests().values()
        self.assertIn(str(self.tree), request["title"])
        self.assertIn("no space", request["body"])
        self.assertEqual(request["kind"], "environment")
        self.assertIsNone(request.get("auto_retry_at"))
        for answer in ("retry", "resume"):              # the next run is a probe again
            with self.subTest(answer), self.full():
                self.sup.answer(next(iter(self.open_requests())), answer)
                self.store.commit("t", supervisor.Changes().set("requests", {}), {})
                self.ticks(3)
                self.assertEqual((len(self.sessions), self.doc()["status"]), (started, "request"))
                self.assertEqual(len(self.open_requests()), 1)
        self.sup.answer(next(iter(self.open_requests())), "resume")
        self.sup._run_stage = lambda t, stage, *a: self.sessions.append((stage.name, (self.tree / "rev.txt").exists())) or STOP
        self.ticks(1)
        self.assertFalse(self.sessions[started][1])
        self.assertFalse(self.doc().get("save_faults"))
        self.assertTrue(wt.saved_refs(self.tree))

    def test_an_objects_folder_without_a_write_right(self):
        self.begin()
        self.sessions_write({"rev.txt": "{n}\n"})
        folders = [self.repo / ".git/objects", *(p for p in (self.repo / ".git/objects").rglob("*") if p.is_dir())]
        for p in folders:
            p.chmod(0o555)
        try:
            self.ticks(1)
            started = len(self.sessions)
            self.ticks(12)
        finally:
            for p in folders:
                p.chmod(0o755)
        self.assertGreater(started, 0)
        self.assertEqual((len(self.sessions), self.doc()["status"]), (started, "request"))

    def test_a_probe_with_nothing_to_save_still_proves_a_save(self):
        self.begin()
        self.sup._task_update("a", save_faults=1)
        seen = []
        self.sup._run_stage = lambda t, stage, *a: seen.append(stage.name) or STOP
        with self.full():
            self.ticks(1)
        self.assertEqual((seen, self.doc()["save_faults"]), ([], 2))
        self.assertEqual(wt.saved_refs(self.tree), [])

    def test_the_limit_of_sessions_holds_when_each_probe_passes(self):
        self.begin()
        self.sessions_write({"rev.txt": "{n}\n"})
        real = wt.discard_changes

        def discard(path):                      # only the save after a session fails
            if self.sessions and len(self.sessions) > getattr(self, "failed", 0):
                self.failed = len(self.sessions)
                with self.full():
                    return real(path)
            return real(path)
        with mock.patch.object(wt, "discard_changes", side_effect=discard), \
                mock.patch.object(rigor, "MAX_TOTAL_DISPATCHES", 5):
            self.ticks(20)
        self.assertEqual(self.doc()["status"], "request")
        self.assertIn(len(self.sessions), (5, 6, 7))        # the last stage starts up to three reviewers
        (request,) = self.open_requests().values()
        self.assertIn(f"{len(self.sessions)} model sessions", request["body"])

    def test_the_unowned_file_of_an_implementer_goes_before_the_next_session(self):
        self.begin(resume_after=None)
        self.sessions_write({"ro.txt": "stray {n}\n", "x.txt": "work {n}\n"})
        with self.full():
            self.ticks(1)
        self.assertEqual((len(self.sessions), self.doc()["reverts_owed"]), (1, ["ro.txt"]))
        self.assertEqual((self.tree / "ro.txt").read_text(), "stray 1\n")
        self.ticks(1)
        self.assertGreater(len(self.sessions), 1)
        self.assertEqual({text for _role, text in self.sessions}, {"one\n"})
        self.assertEqual(wt.git(self.tree, "show", "HEAD:ro.txt"), "one")

    def test_a_staged_edit_of_a_failed_discard_goes_too(self):
        self.begin()
        write(self.tree, {"x.txt": "reviewer\n", "new.txt": "n\n"})
        wt.git(self.tree, "add", "-A")
        with self.full(), self.assertRaises(wt.SaveError) as caught:
            wt.discard_changes(self.tree)
        self.sup._owe_revert("a", caught.exception)
        self.sup._finish_reverts("a", self.tree)
        self.assertEqual(wt.dirty_paths(self.tree), [])
        self.assertEqual((self.tree / "x.txt").read_text(), "one\n")

    def test_a_discard_that_cannot_list_the_files_owes_all_of_them(self):
        self.begin()
        write(self.tree, {"x.txt": "reviewer\n", "left.txt": "n\n"})
        with mock.patch.object(wt, "dirty_paths", side_effect=wt.GitError("no")), self.assertRaises(wt.SaveError) as caught:
            wt.discard_changes(self.tree)
        self.sup._owe_revert("a", caught.exception)
        self.assertEqual(sorted(wt.not_to_commit(self.tree)), ["left.txt", "x.txt"])
        self.sup._finish_reverts("a", self.tree)
        self.assertEqual((self.tree / "x.txt").read_text(), "one\n")
        self.assertFalse((self.tree / "left.txt").exists())

    def test_an_owed_name_that_looks_like_a_pattern_goes(self):
        self.begin()
        write(self.tree, {"x?txt": "stray\n"})
        self.sup._task_update("a", reverts_owed=["x?txt"])
        self.sup._finish_reverts("a", self.tree)
        self.assertEqual(wt.dirty_paths(self.tree), [])

    def test_an_open_merge_stays_open(self):
        self.begin()
        write(self.repo, {"base.txt": "b\n"})
        wt.commit_all(self.repo, "base moved")
        wt.git(self.tree, "merge", "-q", "--no-commit", "--no-ff", "main")
        self.assertEqual(wt.dirty_paths(self.tree), ["base.txt"])
        self.sup._task_update("a", reverts_owed=["base.txt"])
        self.sup._finish_reverts("a", self.tree)
        self.assertTrue(wt.merge_in_progress(self.tree))

    def test_other_edits_stay_when_one_file_is_owed(self):
        self.begin()
        write(self.tree, {"x.txt": "mine\n", "ro.txt": "owed\n", "new2.txt": "owed\n", "new1.txt": "mine\n"})
        wt.git(self.tree, "add", "-A")
        self.sup._task_update("a", reverts_owed=["ro.txt", "new2.txt"])
        self.sup._finish_reverts("a", self.tree)
        self.assertEqual(((self.tree / "new2.txt").exists(), (self.tree / "new1.txt").exists()), (False, True))
        self.assertIn("A  new1.txt", wt.git(self.tree, "status", "--porcelain"))
        self.assertEqual(((self.tree / "x.txt").read_text(), (self.tree / "ro.txt").read_text()), ("mine\n", "one\n"))

    def test_an_agent_starts_only_after_the_probe(self):
        self.begin()
        self.sessions_write({})
        self.sup._task_update("a", save_faults=1)
        self.sup._reserved_slots["a"] = ("implement", mock.Mock(), slot := mock.Mock())
        with self.full():
            self.assertRaises(wt.SaveError, self.sup._agent_stage, self.doc(), rigor.stage("high", "implement"), self.tree, [])
            self.sup._save_failed("a", wt.SaveError("no"))
        self.assertEqual(self.sessions, [])
        slot.release.assert_called_once()

    def test_a_pause_stays(self):
        self.begin()
        self.sup.control("a", "pause")
        self.sup._task_update("a", save_faults=supervisor.SAVE_PROBES)
        self.sup._stage_position["a"] = ("high", "implement")
        self.sup._save_failed("a", wt.SaveError("no"))
        self.assertEqual((self.doc()["status"], self.open_requests(), self.doc()["resume_after"]), ("paused", {}, "implement"))

    # F2
    def test_no_stop_or_pause_commits_an_owed_file(self):
        self.begin()
        for how in ("model switch", "run pause", "stand down"):
            with self.subTest(how):
                if how == "model switch":
                    self.sup._task_lease("a", self.tree)
                write(self.tree, {"x.txt": "bad hook\n"})
                self.sup._task_update("a", status="running", reverts_owed=["x.txt"])
                self.assertEqual(wt.not_to_commit(self.tree), ["x.txt"])
                if how == "stand down":
                    self.sup._stand_down_task("a")
                elif how == "run pause":
                    self.sup.pause_all(force=True)
                else:
                    ended = mock.Mock(task="a", done=lambda: True)
                    with mock.patch.object(self.sup, "_live_sessions", return_value=[ended]), \
                            mock.patch.object(self.sup, "_signal_single_session"), \
                            mock.patch.object(self.sup, "_session_model_disallowed", return_value=True):
                        self.sup.preempt_disallowed_sessions()
                    self.assertEqual(self.doc()["status"], "ready")
                refs = wt.git(self.repo, "for-each-ref", "--format=%(refname)", "refs/heads/jbi/a", "refs/heads/jbi-parked").split()
                self.assertTrue(refs)
                self.assertEqual({wt.git(self.repo, "show", f"{r}:x.txt") for r in refs}, {"one"})
                self.assertEqual((self.tree / "x.txt").read_text(), "bad hook\n")

    def test_the_stand_down_commits_the_other_owned_files(self):
        self.start({"x.txt": "one\n", "y.txt": "one\n"}, owns=["x.txt", "y.txt"])
        self.sup._task_lease("a", self.tree)
        write(self.tree, {"x.txt": "bad\n", "y.txt": "work\n"})
        self.sup._task_update("a", status="running", reverts_owed=["x.txt"])
        self.sup._stand_down_task("a")
        self.assertEqual([wt.git(self.tree, "show", f"HEAD:{f}") for f in ("x.txt", "y.txt")], ["one", "work"])

    def census(self):
        self.start({HDR: "one\n", "ro.txt": "one\n"}, owns=["x.txt"], reads=["ro.txt"])
        write(self.tree, {HDR: "two\n"})

        def refresh(*_a):
            write(self.tree, {"ro.txt": "hook\n"})
            self.sup._revert_uncommitted_paths(self.tree, ["ro.txt"])
        return mock.patch.object(self.sup, "_refresh_derived_pins", side_effect=refresh)

    def test_the_census_commit_does_not_hide_a_failed_save(self):
        with self.census(), self.full():
            self.assertRaises(wt.SaveError, self.sup._commit_census_pins, "a", self.tree)
        self.assertEqual(self.doc()["reverts_owed"], ["ro.txt"])

    def test_a_failed_discard_of_the_merge_checks_is_owed(self):
        self.start({"x.txt": "one\n"}, owns=["x.txt"])

        def checks(*_a):
            write(self.tree, {"left.txt": "test\n"})
            wt.discard_changes(self.tree)
        with self.full(), mock.patch.object(self.sup, "_fenced_pre_merge_checks", side_effect=checks):
            ok, notes = self.sup._run_host_pre_merge_checks("a", self.tree, "main")
        self.assertFalse(ok)
        self.assertTrue(supervisor._host_fault_of(notes))
        self.assertEqual(self.doc()["reverts_owed"], ["left.txt"])

    def test_no_handover_while_a_revert_is_owed(self):
        self.start({"x.txt": "one\n"}, owns=["x.txt"])
        self.sup._sync_with_origin_base = lambda *a: (True, [])
        self.sup.ci_adapter = mock.Mock(red_record=mock.Mock(return_value=None), place=mock.Mock(return_value=None))
        self.sup.ci_adapter.handover.side_effect = RuntimeError("reached CI")

        def checks(*_a):
            self.sup._task_update("a", reverts_owed=["x.txt"])
            return True, []
        with mock.patch.object(self.sup, "_run_host_pre_merge_checks", side_effect=checks), \
                mock.patch.object(self.sup, "_run_acceptance_command", return_value=(True, "")):
            self.merge()
        self.sup.ci_adapter.handover.assert_not_called()
        doc = self.doc()
        self.assertEqual((doc["status"], int(doc.get("attempts") or 0), doc["infra_faults"]), ("ready", 0, 1))

    def test_the_scope_gap_resolver_waits_for_the_revert(self):
        self.begin(resume_after="implement")
        seen = []

        def sync(tid, tree, _base):
            write(tree, {"ro.txt": "sync\n"})
            self.sup._task_update(tid, reverts_owed=["ro.txt"])
            return True, []
        self.sup._sync_with_origin_base = sync
        self.sup._run_conflict_resolver_subagent = lambda tid, tree, *a, **k: seen.append((tree / "ro.txt").read_text()) or (False, ["stop"])
        self.sup._frontier_resolver_available = lambda: True
        self.sup._run_stage = lambda *a: (False, "need reg.ts", "m")
        with mock.patch.object(supervisor, "_extract_shared_registry_oos_paths", side_effect=[[], ["reg.ts"]] + [[]] * 40), \
                mock.patch.object(supervisor, "_gap_path_patterns", return_value=["reg.ts"]), \
                mock.patch.object(supervisor, "_is_shared_registry_path", return_value=True), \
                mock.patch.object(supervisor, "_resolve_gap_files", return_value=([], ["reg.ts"])):
            self.sup._run_task("a")
        self.assertEqual(seen, ["one\n"])

    def test_an_override_takes_only_the_new_paths_out(self):
        self.begin()
        self.sup._task_update("a", reverts_owed=["ro.txt", "x.txt", "z.txt"])
        eng = engine.Engine(self.store, None)
        for owns, left in ((["x.txt"], ["ro.txt", "x.txt", "z.txt"]), (["x.txt", "z.txt"], ["ro.txt", "x.txt"]),
                           (["x.txt", "ro.txt"], ["x.txt"])):
            eng._task_override("task.override", {"task": "a", "owns": owns})
            self.assertEqual(self.doc()["reverts_owed"], left)
        self.sup._task_update("a", reads=["lib.part.ts"], reverts_owed=["lib.part.ts"])
        eng._task_override("task.override", {"task": "a", "owns": ["lib.ts"]})      # a companion file, but read-only
        self.assertEqual(self.doc()["reverts_owed"], ["lib.part.ts"])

    # F3
    def test_the_park_keeps_the_stage(self):
        self.begin()
        self.sup._stage_position["a"] = ("high", None)
        write(self.tree, {"ro.txt": "stray\n"})
        with self.full(), self.assertRaises(wt.SaveError) as caught:
            self.sup._park_awaiting_review("a", self.tree, "acceptance", "review", "no model")
        self.sup._save_failed("a", caught.exception)
        self.assertEqual((self.doc()["resume_after"], self.doc()["status"]), ("acceptance", "ready"))

    # F5
    def test_the_acceptance_closes_its_row_when_the_discard_fails(self):
        self.begin()
        self.sup._task_lease("a", self.tree)
        with mock.patch.object(wt, "discard_changes", side_effect=wt.SaveError("no")), self.assertRaises(wt.SaveError):
            self.sup._run_acceptance_command({**self.doc(), "acceptance": "true"}, self.tree)
        self.assertEqual(self.sup.active_dispatch, {})
        rows = self.sup.tracking.fleet()["dispatches"]
        self.assertTrue(rows)
        self.assertEqual([r for r in rows if r["finished_at"] is None], [])


class Refs(Trees):
    def test_one_git_call_reads_all_refs(self):
        _top, repo, _host, tree = self.make()
        wt.know_repository(repo)
        calls = []
        for n in (1, 40):
            for _ in range(n):
                wt.save_work(tree, wt.INTERRUPTED_MERGE, probe=True)
            write(tree, {"new.txt": f"{n}\n"})
            with mock.patch.object(wt.subprocess, "run", side_effect=lambda *a, real=subprocess.run, **k: calls.append(a[0]) or real(*a, **k)):
                before = len(calls)
                wt.save_work(tree, "s")
                calls.append(len(calls) - before)
        counts = [c for c in calls if isinstance(c, int)]
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(sum(merge for _ref, merge in wt._saves(tree)), 41)

    def test_a_probe_of_a_clean_tree_keeps_no_copy(self):
        repo = self.repository(self.top, "clean")
        self.assertIsNone(wt.save_work(repo, "probe", probe=True))
        self.assertEqual(wt.saved_refs(repo), [])
        with mock.patch.object(wt, "_index_git", side_effect=wt.GitError("full")):
            self.assertRaises(wt.SaveError, wt.save_work, repo, "probe", probe=True)

    def test_only_the_reason_of_the_commit_names_a_merge(self):
        _top, repo, _host, tree = self.make()
        wt.know_repository(repo)
        wt.save_work(tree, "s", probe=True)
        wt.save_work(tree, wt.INTERRUPTED_MERGE, probe=True)
        self.assertEqual([merge for _ref, merge in wt._saves(tree)], [True, False])


if __name__ == "__main__":
    unittest.main()
