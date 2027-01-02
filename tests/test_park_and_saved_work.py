"""The stop for a person meets the unsaved-work repair: an open input and an owed revert in one task (2027-01-01)."""
from __future__ import annotations

import contextlib
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from claude_mux_lite import heavy
from jbi import supervisor as sup_mod, worktrees as wt
from jbi.protocol import ProtocolError
from tests import test_park_near as park_tests
from tests.test_host_env import write
from tests.test_host_faults import LAST
from tests.test_needs_human import KEY

FULL = OSError(28, "no space")
STOP = (False, "stopped by the test", "m")


class Meet(park_tests.MergeStep):
    # The tests of the class of the stop for a person run in their own file.
    locals().update({n: None for n in dir(park_tests.MergeStep) if n.startswith("test_")})

    def begin(self, resume_after=LAST, **kw):
        sup = self.at_merge(**kw)
        write(self.repo, {"ro.txt": "one\n"})
        wt.commit_all(self.repo, "a file of the base")
        wt.git(self.tree, "merge", "-q", "--no-edit", "main")
        self.head = wt.head(self.tree, "HEAD")
        sup.tracking.record_commit("a", self.head)
        sup._task_update("a", status="ready", resume_after=resume_after, commit=self.head, acceptance_head=self.head,
                         full_review_commit=self.head, reads=["ro.txt"])
        sup._sync_with_origin_base = lambda *a: (True, [])
        return sup

    def full(self):
        return mock.patch.object(wt.tempfile, "TemporaryDirectory", side_effect=FULL)

    def owe(self):
        """A stray edit of a read-only file, whose revert could not be done."""
        write(self.tree, {"ro.txt": "stray\n"})
        self.sup._task_update("a", reverts_owed=["ro.txt"])

    def stray(self):
        return (self.tree / "ro.txt").read_text() == "stray\n"

    def go(self, *, full=False):
        """Run the task until its first stage. Return (stage, a stray file is there), or nothing when no stage starts."""
        seen = []

        def stage(_task, stage, *_a):
            seen.append((stage.name, self.stray()))
            self.sup._refuse_start("a")                     # the task thread ends here and counts no attempt
            return STOP
        self.sup._task_update("a", infra_retry_at=None)
        with mock.patch.object(self.sup, "_run_stage", side_effect=stage):
            if full:
                with self.full():
                    self.sup._run_task("a")
            else:
                self.sup._run_task("a")
        return seen

    def open_kinds(self):
        return [q["kind"] for q in (self.store.read("/requests") or {}).values() if q["status"] == "open"]

    def assert_waits_for_key(self, after=LAST, attempts=0):
        doc = self.doc()
        self.assertEqual((doc["status"], doc["paused_by"], doc["resume_after"], doc["attempts"]), ("paused", "needs-input", after, attempts))
        self.assertEqual(self.open_kinds(), ["needs-input"])

    def scheduler(self):
        """One pass of the scheduler over the parks, with no start of a task."""
        self.sup._reconcile_needs_env(self.store.read("/plan"))

    # park and release
    def test_a_park_while_a_revert_is_owed_and_the_answer_then(self):
        sup = self.begin()
        self.owe()
        self.amend()
        self.assertEqual(self.go(), [])                     # it parks, and it starts no stage and no revert
        self.assert_waits_for_key()
        self.assertEqual((self.doc()["reverts_owed"], self.stray()), (["ro.txt"], True))
        self.assertEqual(self.leased_now(sup), ["a"])       # the file is not saved, so the worktree keeps its lease
        self.answer()
        self.assertEqual((self.doc()["status"], self.doc()["reverts_owed"]), ("ready", ["ro.txt"]))
        self.assertEqual(self.go(full=True), [])            # the save still fails: no stage
        self.assertEqual((self.doc()["status"], self.doc()["save_faults"], self.doc()["resume_after"], self.stray()),
                         ("ready", 1, LAST, True))
        self.assertEqual(self.go(), [("merge", False)])     # the revert comes before the stage
        self.assertFalse(self.doc().get("reverts_owed") or self.doc().get("save_faults"))
        self.assertEqual(wt.git(self.tree, "show", f"{wt.saved_refs(self.tree)[0]}:ro.txt"), "stray")

    def test_a_park_during_a_stage_leaves_the_revert_for_the_time_after_the_answer(self):
        """The stage passes, and its refresh owes a revert. The parked task then tries no save, so a full disk counts no fault."""
        sup = self.begin("implement")

        def stage(*_a):
            self.owe()
            self.amend()
            sup._park_for_input("a")
            return True, "exit 0", None
        with mock.patch.object(sup, "_run_stage", side_effect=stage) as ran, self.full():
            sup._run_task("a")
        ran.assert_called_once()
        self.assert_waits_for_key()                         # the reviews passed before, so the merge is next
        self.assertEqual((self.doc()["reverts_owed"], self.doc().get("save_faults"), self.stray()), (["ro.txt"], None, True))
        self.answer()
        self.assertEqual({stray for _stage, stray in self.go()}, {False})

    def test_a_skip_during_a_stage_tries_no_save_and_a_retry_asks_again(self):
        """A passed stage of a skipped task goes back to the loop. The check of the status comes before the revert there."""
        sup = self.begin("implement")

        def stage(*_a):
            self.owe()
            self.amend()
            self.send("task.skip", task="a")
            return True, "exit 0", None
        with mock.patch.object(sup, "_run_stage", side_effect=stage) as ran, self.full():
            sup._run_task("a")
        ran.assert_called_once()
        self.assertEqual((self.doc()["status"], self.doc()["reverts_owed"], self.doc().get("save_faults"), self.stray()),
                         ("skipped", ["ro.txt"], None, True))
        self.send("task.retry", task="a")
        self.assertEqual(self.go(), [])
        self.assert_waits_for_key(None)
        self.answer()
        self.assertEqual(self.go(), [("implement", False)])

    def test_a_refused_start_whose_discard_fails_parks_and_owes(self):
        """The input stops the acceptance in its wait, and the discard after it cannot save. No result of the two gets lost."""
        for answered in (False, True):
            with self.subTest(answered=answered):
                self.doCleanups()
                self.setUp()
                sup = self.begin(acceptance="echo x > ran")
                sup._task_update("a", resume_after="implement")
                real = sup._refuse_start

                def refuse(tid):
                    said = real(tid)
                    if answered:
                        self.answer()
                    return said

                def wait(*_a, **_k):
                    write(self.tree, {"ro.txt": "stray\n"})
                    self.amend()
                    return contextlib.nullcontext(False)
                with mock.patch.object(heavy, "slot", side_effect=wait), mock.patch.object(sup, "_refuse_start", side_effect=refuse), self.full():
                    sup._run_task("a")
                self.assertEqual((self.doc()["save_faults"], self.doc()["reverts_owed"], self.stray()), (1, ["ro.txt"], True))
                self.assertFalse((self.tree / "ran").exists())
                if answered:
                    self.assertEqual((self.doc()["status"], self.doc()["resume_after"], self.doc()["attempts"]), ("ready", "implement", 0))
                else:
                    self.assert_waits_for_key("implement")
                    self.assertEqual(self.go(), [])
                    self.answer()
                self.assertEqual(self.go(), [("acceptance", False)])

    def test_a_refused_start_in_the_merge_step_or_the_near_run_owes_its_discard(self):
        for where in ("merge step", "near run"):
            with self.subTest(where):
                self.doCleanups()
                self.setUp()
                sup = self.begin(acceptance="true")
                after = LAST if where == "merge step" else "implement"
                sup._task_update("a", resume_after=after, acceptance_head=None)

                def stops(*_a, **_k):
                    write(self.tree, {"ro.txt": "stray\n"})
                    self.amend()
                    return park_tests.rt.NearResult(stopped=True) if where == "near run" else contextlib.nullcontext(False)
                if where == "near run":
                    sup._run_acceptance_command = mock.Mock(return_value=(True, "exit 0"))
                    sup._run_registry_tests = lambda *a, **k: (True, [])
                    patches = [mock.patch.object(park_tests.rt, "load_near", return_value=[mock.Mock()]),
                               mock.patch.object(park_tests.rt, "near", side_effect=stops)]
                else:
                    sup._run_host_pre_merge_checks = lambda *a: (True, [])
                    patches = [mock.patch.object(heavy, "slot", side_effect=stops)]
                with self.full(), contextlib.ExitStack() as stack:
                    for patch in patches:
                        stack.enter_context(patch)
                    sup._run_task("a")
                self.assert_waits_for_key(after)
                self.assertEqual((self.doc()["reverts_owed"], self.stray(), self.queued(), sup._handovers), (["ro.txt"], True, [], {}))
                self.answer()
                self.assertEqual({stray for _stage, stray in self.go()}, {False})

    def test_the_last_probe_opens_no_second_request_for_a_parked_task(self):
        sup = self.begin()
        self.amend()
        sup._park_for_input("a")
        sup._task_update("a", save_faults=sup_mod.SAVE_PROBES)
        sup._save_failed("a", wt.SaveError("no"))
        self.assert_waits_for_key()
        self.assertEqual(self.doc()["save_faults"], sup_mod.SAVE_PROBES + 1)

    def test_an_answer_about_the_disk_does_not_release_the_input(self):
        """The input comes while the task waits on the request for its failed saves. Each of the two needs its own answer."""
        for reply in ("resume", "retry"):
            with self.subTest(reply):
                self.doCleanups()
                self.setUp()
                sup = self.begin()
                self.owe()
                sup._task_update("a", save_faults=sup_mod.SAVE_PROBES)
                self.assertEqual(self.go(full=True), [])
                self.assertEqual((self.doc()["status"], self.open_kinds()), ("request", ["environment"]))
                self.amend()
                self.scheduler()
                (rid,) = [r for r, q in self.store.read("/requests").items() if q["status"] == "open"]
                if self.open_kinds() == ["environment"]:
                    self.send("request.answer", request=rid, answer=reply)
                self.assertEqual(self.go(), [])
                self.assert_waits_for_key(None if reply == "retry" else LAST)
                self.assertTrue(self.stray())
                self.answer()
                self.assertEqual({stray for _stage, stray in self.go()}, {False})

    # the handover
    def test_no_handover_with_an_owed_revert_and_an_input(self):
        """Both stops can come at the same check. No pull request goes out, no attempt counts, and the merge comes later."""
        for order in ("revert, input", "input, revert", "a failed discard, input"):
            with self.subTest(order):
                self.doCleanups()
                self.setUp()
                sup = self.begin()
                sup._turns["a"] = turn = mock.Mock()

                def checks(*_a, order=order):
                    if order.startswith("input"):
                        self.amend()
                    if order.startswith("a failed"):
                        write(self.tree, {"ro.txt": "stray\n"})
                        with self.full():
                            wt.discard_changes(self.tree)
                    self.owe()
                    if not order.startswith("input"):
                        self.amend()
                    return True, []
                if order.startswith("a failed"):
                    patch = mock.patch.object(sup, "_fenced_pre_merge_checks", side_effect=lambda *a: (self.amend(), checks(*a))[1])
                else:
                    patch = mock.patch.object(sup, "_run_host_pre_merge_checks", side_effect=checks)
                with patch, mock.patch.object(sup, "_hand_over", side_effect=AssertionError("a handover")):
                    self.assertEqual(self.merge(), ["merge"])
                self.assertEqual((self.queued(), sup._handovers, sup._handover_lock.locked()), ([], {}, False))
                turn.close.assert_called_once()
                self.assertEqual((self.doc()["status"], self.doc()["infra_faults"], self.doc()["reverts_owed"]), ("ready", 1, ["ro.txt"]))
                self.scheduler()
                self.assert_waits_for_key()
                self.assertTrue(self.stray())
                sup._task_update("a", infra_retry_at=None)
                self.goes_on_at_the_merge()
                self.assertEqual(len(self.queued()), 2)
                self.assertEqual(wt.git(self.repo, "show", "main:ro.txt"), "one")

    def test_an_input_that_stops_the_handover_owes_nothing(self):
        sup = self.begin()
        with mock.patch.object(sup, "_run_host_pre_merge_checks", side_effect=lambda *a: self.amend() or (True, [])):
            self.merge()
        self.assert_waits_for_key()
        self.assertFalse(self.doc().get("reverts_owed") or self.doc().get("save_faults") or self.doc().get("infra_faults"))
        self.assertEqual(self.leased_now(sup), [])

    # pause and stand-down
    def test_a_pause_of_a_parked_task_keeps_the_owed_revert(self):
        self.begin()
        self.owe()
        self.amend()
        self.go()
        self.send("task.pause", task="a", sender="agent6")
        for act in ("task.resume", "task.retry"):
            self.assertRaises(ProtocolError, self.send, act, task="a")
        self.answer()
        self.assertEqual((self.doc()["status"], self.doc()["paused_by"], self.doc()["reverts_owed"]), ("paused", "user", ["ro.txt"]))
        self.assertEqual(self.go(), [])
        self.assertTrue(self.stray())
        self.send("task.resume", task="a")
        self.assertEqual(self.go(), [("merge", False)])

    def test_no_stop_loses_the_input_or_commits_the_owed_file(self):
        for how in ("stand down", "run pause"):
            for kind in ("read-only", "owned"):
                with self.subTest(how=how, kind=kind):
                    self.doCleanups()
                    self.setUp()
                    sup = self.begin()
                    self.owe()
                    if kind == "owned":
                        sup._task_update("a", reads=[])
                    sup._task_update("a", status="running")
                    sup._stage_position["a"] = ("high", LAST)
                    self.amend()
                    if how == "stand down":
                        sup._stand_down_task("a")
                    else:
                        sup.pause_all(force=True)
                    self.assertEqual(wt.git(self.repo, "show", "jbi/a:ro.txt"), "one")
                    self.assertEqual((self.doc()["status"], self.doc()["reverts_owed"], self.stray()), ("paused", ["ro.txt"], True))
                    self.assertEqual([n for n, _ in sup._open_input(self.doc())], [KEY])
                    if how == "stand down":
                        sup._task_update("a", status="ready")       # the next start of the run does this
                    else:
                        sup.resume_all(include_user=True)
                    if self.doc()["status"] != "paused":
                        self.assertEqual(self.go(), [])     # the next run parks it
                    self.scheduler()
                    self.assertEqual((self.doc()["status"], self.open_kinds()), ("paused", ["needs-input"]))
                    self.assertTrue(self.stray())

    # the host commits
    def test_a_host_commit_of_a_task_with_an_input_leaves_the_owed_file_out(self):
        """A refresh of a pin runs in the thread of a task that got an input. Its commit takes no owed file, and the park keeps it."""
        sup = self.begin()
        self.owe()
        write(self.tree, {"pin.txt": "new\n"})
        self.amend()
        paths = ["pin.txt", "ro.txt"]
        head = sup._host_commit_paths(self.tree, None, paths, "a pin")
        self.assertEqual((paths, wt.git(self.tree, "show", f"{head}:ro.txt")), (["pin.txt"], "one"))
        sup._task_update("a", commit=head)                  # each caller records the head in both places
        sup.tracking.record_commit("a", head)
        self.assertEqual(self.go(), [])
        self.assert_waits_for_key()
        self.assertEqual((self.doc()["commit"], self.doc()["reverts_owed"]), (head, ["ro.txt"]))
        self.answer()
        self.assertEqual({stray for _stage, stray in self.go()}, {False})
        self.assertEqual(wt.git(self.repo, "show", f"{self.doc()['commit']}:pin.txt"), "new")

    def test_an_override_of_a_parked_task_makes_the_owed_file_its_work(self):
        self.begin(owns=["a.txt"])
        self.owe()
        self.amend()
        self.go()
        self.send("task.override", task="a", owns=["a.txt", "extra.txt"])
        self.assertEqual(self.doc()["reverts_owed"], ["ro.txt"])
        self.sup._task_update("a", reads=[])
        self.send("task.override", task="a", owns=["a.txt", "extra.txt", "ro.txt"])
        self.assertFalse(self.doc().get("reverts_owed"))
        self.assert_waits_for_key()
        self.answer()
        self.assertEqual({stray for _stage, stray in self.go()}, {True})
