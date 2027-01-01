"""A merge starts only when acceptance and the reviews saw the task work in HEAD (2027-01-01)."""
from __future__ import annotations

import threading
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, resume, rigor, supervisor, worktrees as wt
from tests.test_host_env import write
from tests.test_host_faults import LAST, NoFence

CASCADE = rigor.REVIEW_CASCADE_STAGE
CHECKED = ["acceptance", CASCADE]


class ReviewedHead(NoFence):
    """The stages are stubs that write the records of the real ones. The merge step is real up to the handover."""

    def begin(self, level="high", **values):
        self.start({"x.txt": "one\n"}, owns=["x.txt"])
        self.level, self.seen, self.handed = level, [], []
        self.last = rigor.pipeline(level)[-2].name
        self.store.commit("t", supervisor.Changes().set("config", "rigor", level), {})
        self.sup._task_lease("a", self.tree)
        self.sup.tracking.record_commit("a", self.head)
        self.stub(self.sup)
        self.sup._task_update("a", status="ready", acceptance_head=self.head, full_review_passed=True,
                              full_review_commit=self.head, passed_gates=self.gates(self.head), resume_after=self.last,
                              stages={"review-1": {"status": "passed", "reviewed_commit": self.head}}, **values)

    def gates(self, head, **other):
        """What the real gates write for a pass on `head`."""
        return {**{s.name: head for s in rigor.parallel_gate_stages("high", task={"id": "a"})}, **other}

    def stub(self, sup):
        sup.base_branch = sup.branch = "main"
        sup._sync_with_origin_base = lambda *a: (True, [])
        sup._review_blocked = lambda *a, **k: None
        sup._reclaim_worktree = sup._start_task_services = mock.Mock(return_value=None)
        sup._run_host_pre_merge_checks = lambda *a: (True, [])
        sup._run_acceptance_command = lambda task, tree: self.acceptance(sup, tree)
        sup._ci_refused_head = lambda *a: None
        real = sup._run_stage

        def stage(task, stage, level, tree, findings):
            self.seen.append(stage.name)
            if len(self.seen) > 20:             # the task goes round for ever
                sup._stopping = "quit"
                return False, "a loop", None
            if stage.role == "merge":
                return real(task, stage, level, tree, findings)
            sup._task_update("a", stage=stage.name, status="verifying")
            head = wt.head(tree, "HEAD")
            if stage.name == "acceptance":
                return (*self.acceptance(sup, tree), None)
            if stage.name == CASCADE:
                sup._task_update("a", passed_gates=self.gates(head), failed_gates=[], gate_base_commit=head)
            return True, "ok", None
        sup._run_stage = stage

        def handover(_repo, task, **_k):
            self.handed.append(wt.head(self.repo, "jbi/a"))
            sup._stopping = "quit"              # the test ends here
            raise OSError("no CI in a test")
        sup.ci_adapter = mock.Mock(handover=handover)

    def acceptance(self, sup, tree):
        sup._task_update("a", acceptance_head=wt.head(tree, "HEAD"), acceptance_hash=supervisor._command_hash("true"))
        return True, "exit 0"

    def run_task(self):
        sup = self.sup
        sup._stopping = None if sup._stopping == "quit" else sup._stopping
        self.seen.clear()
        with mock.patch.object(supervisor.models, "blocked", return_value=None), \
                mock.patch.object(sup, "_diagnosis_due", return_value=False):
            sup._run_task("a")
        return self.seen

    def new_process(self):
        """The run starts again: only Git and the records stay."""
        self.sup.tracking.close()
        resume.register_folder(self.run_dir)
        with mock.patch.object(cli, "_reclaim_orphans_on_resume"), mock.patch.object(resume, "why_not_ours", return_value=None):
            cli.prepare_resume(self.store, offline=True)
        self.sup = supervisor.Supervisor(self.store, self.sup.hooks, self.run_dir, self.repo, use_tmux=False)
        self.addCleanup(self.sup.tracking.close)
        self.stub(self.sup)

    def again(self):
        self.tearDown()
        self.doCleanups()
        self.setUp()

    # the five places that commit work in progress
    def model_switch(self):
        ended = mock.Mock(task="a", done=lambda: True)
        with mock.patch.object(self.sup, "_live_sessions", return_value=[ended]), \
                mock.patch.object(self.sup, "_signal_single_session"), \
                mock.patch.object(self.sup, "_session_model_disallowed", return_value=True):
            self.sup.preempt_disallowed_sessions()

    def forced_pause(self):
        self.sup.pause_all(force=True)
        self.store.commit("t", supervisor.Changes().set("run", "operator_pause", None), {})      # the run goes on

    def session_pause(self):
        """What `_agent_stage` does when a pause ends an implement session."""
        wt.commit_all(self.tree, "a: work in progress (operator pause)")
        self.sup.tracking.record_commit("a", wt.head(self.tree, "HEAD"))

    def stand_down(self):
        ended = threading.Thread(target=lambda: None)
        ended.start()
        ended.join()
        self.sup._running["a"] = ended
        self.sup._stop("standdown")

    def stand_down_beside_an_unowned_file(self):
        write(self.tree, {"other.txt": "unowned\n"})
        self.stand_down()
        (self.tree / "other.txt").unlink()

    def test_no_commit_of_work_in_progress_goes_to_a_merge(self):
        places = (self.model_switch, self.forced_pause, self.session_pause, self.stand_down, self.stand_down_beside_an_unowned_file)
        for place in [p.__name__ for p in places]:
            for status in ("running", "request", "skip", "pause"):
                for act in ("resume", "retry", "answer", "restart"):
                    with self.subTest(place=place, status=status, act=act):
                        self.again()
                        self.begin()
                        write(self.tree, {"x.txt": "new\n"})
                        if status in ("skip", "pause"):
                            with mock.patch.object(self.sup, "_release_paused_lease"):
                                self.sup.control("a", status)
                        else:
                            self.sup._task_update("a", status=status)
                        getattr(self, place)()
                        made = wt.git(self.repo, "log", "--all", "--format=%H", "--grep=^a: work in progress")
                        if not made:            # the switch and the forced pause leave an ended task alone
                            self.assertNotEqual(status, "running")
                            continue
                        self.new_process()
                        self.sup._task_update("a", resume_after=LAST)       # the worst position that a thread can leave
                        if act == "answer":
                            self.sup._task_update("a", status="request")
                            self.sup._post_request("a", "r-a-1", "t", "b", kind="defect", reason="r", options=["resume"])
                            self.sup.answer("r-a-1", "resume")
                        elif act != "restart" or self.doc()["status"] != "ready":
                            self.sup.control("a", act if act != "restart" else "resume")
                        attempts = self.doc().get("attempts")
                        seen = self.run_task()
                        self.assertEqual(self.handed, [made])
                        first = [s for s in seen if s in CHECKED]
                        self.assertEqual(first, CHECKED)
                        self.assertLess(seen.index(CASCADE), len(seen) - 1 - seen[::-1].index("merge"))
                        self.assertEqual(seen.count("merge"), 1)
                        self.assertEqual(self.doc().get("attempts") or 0, attempts or 0)
                        self.assertEqual({k: v["status"] for k, v in (self.store.read("/requests") or {}).items() if v["status"] == "open"}, {})

    def test_reviewed_work_goes_straight_to_the_merge(self):
        for level in ("high", "medium", "fast", "wave-epic", "vibe"):
            with self.subTest(level):
                self.again()
                self.begin(level)
                wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "chore(jbi): refresh derived pin via x (y)")
                wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "a: edits of the conflict resolver")
                head = wt.head(self.tree, "HEAD")
                self.assertEqual((self.run_task(), self.handed), (["merge"], [head]))

    def test_each_level_with_a_check_sends_the_work_back(self):
        for level in ("high", "medium", "fast", "wave-epic"):
            with self.subTest(level):
                self.again()
                self.begin(level)
                wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "a: work in progress (stand down)")
                head = wt.head(self.tree, "HEAD")
                names = [s.name for s in rigor.pipeline(level)]
                seen = self.run_task()
                self.assertEqual([s for s in seen if s in ("acceptance", CASCADE, "review-1")],
                                 [s for s in names if s in ("acceptance", CASCADE, "review-1")])
                self.assertEqual((seen.count("merge"), seen[-1], self.handed), (1, "merge", [head]))

    def test_an_implement_commit_that_no_review_saw_goes_back(self):
        self.begin()
        wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "a: implement attempt 2")
        self.assertEqual([s for s in self.run_task() if s in CHECKED], CHECKED)

    def test_a_review_alone_or_an_acceptance_alone_is_not_sufficient(self):
        for field in ("acceptance", "review"):
            with self.subTest(field):
                self.again()
                self.begin()
                wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "a: work in progress (stand down)")
                head = wt.head(self.tree, "HEAD")
                self.sup._task_update("a", **({"acceptance_head": head} if field == "acceptance" else {"passed_gates": self.gates(head)}))
                self.assertEqual([s for s in self.run_task() if s in CHECKED], CHECKED)

    def test_an_old_run_has_no_record_of_the_head(self):
        for title, want in (("a: implement attempt 1", []), ("a: work in progress (stand down)", CHECKED)):
            with self.subTest(title):
                self.again()
                self.begin()
                self.sup._task_update("a", acceptance_head=None, passed_gates=None, stages={})
                wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", title)
                self.assertEqual([s for s in self.run_task() if s in CHECKED], want)
                self.assertEqual(len(self.handed), 1)

    def test_a_dry_run_is_no_review_record(self):
        """The dry run is no required gate. A run that has only its record is an old run, and it must not go round for ever."""
        for title, want in (("a: implement attempt 1", []), ("a: work in progress (stand down)", CHECKED)):
            with self.subTest(title):
                self.again()
                self.begin()
                self.wip(title)
                self.sup._task_update("a", acceptance_head=None, passed_gates=None, stages={LAST: {"status": "passed"}})
                self.assertEqual([s for s in self.run_task() if s in CHECKED], want)
                self.assertEqual(len(self.handed), 1)

    def test_a_failed_fast_review_is_no_review(self):
        self.begin("fast")
        wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "a: work in progress (stand down)")
        head = wt.head(self.tree, "HEAD")
        self.sup._task_update("a", acceptance_head=head, stages={"review-1": {"status": "failed", "reviewed_commit": head}})
        self.assertEqual(self.run_task(), ["acceptance", "review-1", "merge"])
        self.assertEqual(self.doc()["stages"]["review-1"]["reviewed_commit"], head)

    def test_a_commit_during_the_merge_step_goes_back(self):
        self.begin()

        def checks(*_a):
            if not self.handed and "acceptance" not in self.seen:
                wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "a: work in progress (live model switch)")
            return True, []
        self.sup._run_host_pre_merge_checks = checks
        self.assertEqual([s for s in self.run_task() if s in CHECKED], CHECKED)
        self.assertEqual(self.handed, [wt.head(self.repo, "jbi/a") or wt.head(self.tree, "HEAD")])

    def test_a_git_fault_starts_no_merge(self):
        for lasts in (True, False):
            with self.subTest(lasts=lasts):
                self.again()
                self.begin()
                wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "a: implement attempt 2")
                real, faults = wt.git, []

                def fault(path, *args, **kw):
                    if args[:2] == ("log", "--first-parent") and (lasts or not faults):
                        faults.append(1)
                        raise wt.GitError("disk fault")
                    return real(path, *args, **kw)
                with mock.patch.object(wt, "git", fault):
                    self.assertEqual((self.run_task(), self.doc()["status"]), ([], "ready"))     # no session starts
                    for _ in range(3):
                        if self.doc()["status"] == "ready" and not self.handed:
                            seen = list(self.run_task())
                if lasts:
                    self.assertEqual((seen, self.handed, self.doc()["status"]), ([], [], "failed"))
                else:
                    self.assertEqual((seen[:2], len(self.handed)), (CHECKED, 1))
                self.assertFalse(self.doc().get("attempts"))

    def test_a_record_of_a_lost_commit_is_no_proof(self):
        self.begin()
        self.sup._task_update("a", passed_gates=self.gates("d" * 40))
        self.assertEqual([s for s in self.run_task() if s in CHECKED], CHECKED)

    def test_a_branch_that_starts_again_on_the_base_shows_no_work_of_another_task(self):
        self.begin()
        write(self.repo, {"base.txt": "moved\n"})
        wt.commit_all(self.repo, "b: implement attempt 1 (#7)")
        wt.git(self.repo, "update-ref", "refs/remotes/origin/main", "main")
        wt.git(self.tree, "reset", "-q", "--hard", "main")
        wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "chore(jbi): refresh derived pin via x (y)")
        self.assertEqual(self.run_task(), ["merge"])

    def test_the_commit_of_an_agent_and_a_merge_of_the_base(self):
        for name, want in (("agent", CHECKED), ("merge", []), ("work in a merge", CHECKED)):
            with self.subTest(name):
                self.again()
                self.begin()
                if name == "agent":
                    wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "Add the panel")
                else:
                    write(self.repo, {"base.txt": "moved\n"})
                    wt.commit_all(self.repo, "another task")
                    title = "Merge main" if name == "merge" else "a: work in progress (operator pause)"
                    wt.git(self.tree, "merge", "-q", "--no-ff", "-m", title, "main")
                self.assertEqual([s for s in self.run_task() if s in CHECKED], want)

    def test_the_first_merge_step_does_not_record_unchecked_work_as_reviewed(self):
        self.begin()
        self.sup._task_update("a", full_review_passed=None, full_review_commit=None)
        wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "a: work in progress (stand down)")
        self.assertEqual([s for s in self.run_task() if s in CHECKED], CHECKED)

    def test_an_order_during_the_merge_step_stays(self):
        for order in ("pause", "skip", "finish"):
            with self.subTest(order):
                self.again()
                self.begin()

                def checks(*_a):
                    if self.seen == ["merge"]:
                        wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", "a: work in progress (stand down)")
                        if order == "finish":
                            self.sup._stopping = "finish"
                        else:
                            with mock.patch.object(self.sup, "_release_paused_lease"):      # the task thread is live
                                self.sup.control("a", order)
                    return True, []
                self.sup._run_host_pre_merge_checks = checks
                seen = self.run_task()
                if order == "finish":
                    self.assertEqual(([s for s in seen if s in CHECKED], len(self.handed)), (CHECKED, 1))
                else:
                    self.assertEqual((seen, self.handed), (["merge"], []))
                    self.assertEqual(self.doc()["status"], {"pause": "paused", "skip": "skipped"}[order])
                self.assertFalse(self.doc().get("attempts"))

    def wip(self, title="a: work in progress (stand down)"):
        wt.git(self.tree, "commit", "-q", "--allow-empty", "-m", title)
        return wt.head(self.tree, "HEAD")

    def test_each_required_gate_must_pass_on_the_work(self):
        for gate in self.gates(""):
            for value in ("old head", None):
                with self.subTest(gate=gate, value=value):
                    self.again()
                    self.begin()
                    old, head = self.head, self.wip("a: implement attempt 2")
                    passed = self.gates(head, **{gate: old if value else None})
                    self.sup._task_update("a", acceptance_head=head, passed_gates=passed)
                    self.assertEqual([s for s in self.run_task() if s in CHECKED], CHECKED)
                    self.assertEqual(self.handed, [head])

    def test_a_tier_2_task_needs_the_separate_methodology_audit(self):
        self.begin()
        with mock.patch.object(self.sup, "_task_touches_tier2", return_value=True):
            self.assertIsNone(self.sup._reviewed_heads("a", "high", self.tree))
            self.sup._task_update("a", passed_gates=self.gates(self.head, **{rigor.METHODOLOGY_AUDIT_STAGE: self.head}))
            self.assertEqual(set(self.sup._reviewed_heads("a", "high", self.tree)), {self.head})

    def test_a_tier_2_file_that_only_the_sync_brought_needs_no_new_gate(self):
        self.begin()
        write(self.repo, {"scripts/lib/ci-tier2-paths": "auth\n", "auth/x.py": "1\n"})
        wt.commit_all(self.repo, "another task")
        wt.git(self.repo, "update-ref", "refs/remotes/origin/main", "main")
        wt.git(self.tree, "merge", "-q", "--no-ff", "-m", "chore(jbi): sync origin/main (1)", "main")
        wt.git(self.repo, "reset", "-q", "--hard", "HEAD~1")        # the local base is old, as after a fetch
        self.assertTrue(self.sup._task_touches_tier2(self.tree, self.doc(), "main"))
        self.assertEqual(self.run_task(), ["merge"])

    def test_a_failed_gate_or_a_lost_record_is_not_an_old_run(self):
        red = {"status": "failed", "detail": "x"}
        for name, values in (("a failed gate", {"failed_gates": [rigor.SECURITY_STAGE]}),
                             ("no record, a gate failed", {"passed_gates": None, "failed_gates": [CASCADE], "stages": {}}),
                             ("no record, a review ran", {"passed_gates": None, "stages": {CASCADE: {"status": "passed"}}}),
                             ("no record, a review was red", {"passed_gates": {}, "stages": {rigor.SECURITY_STAGE: red}})):
            for title in ("a: implement attempt 2", "chore(jbi): refresh derived pin via x (y)", None):
                with self.subTest(name, title=title):
                    self.again()
                    self.begin()
                    if title:
                        self.wip(title)
                    self.sup._task_update("a", **values)
                    self.assertEqual([s for s in self.run_task() if s in CHECKED], CHECKED)
                    self.assertEqual(len(self.handed), 1)

    def test_a_stop_between_two_gates_does_not_start_again_at_the_merge(self):
        """Security is red on the new head, and the stop comes before the loop reads the verdict."""
        for level in ("high", "fast"):
            with self.subTest(level):
                self.again()
                self.begin(level)
                head, real = self.wip(), self.sup._run_stage

                def stage(task, stage, lvl, tree, findings):
                    if stage.name not in (CASCADE, "review-1"):
                        return real(task, stage, lvl, tree, findings)
                    self.sup._task_update("a", stage=stage.name, passed_gates={CASCADE: head}, failed_gates=[rigor.SECURITY_STAGE],
                                          stages={stage.name: {"status": "failed", "reviewed_commit": head}})
                    self.sup._stopping = "quit"
                    return False, "security: red", "m"
                self.sup._run_stage = stage
                self.run_task()
                self.assertIsNone(self.doc()["resume_after"])
                self.new_process()
                seen = self.run_task()
                self.assertNotEqual(seen[0], "merge")
                self.assertTrue({"acceptance", CASCADE if level == "high" else "review-1"} <= set(seen[:seen.index("merge")]), seen)

    def test_the_first_commit_of_a_shallow_repository_is_read(self):
        self.begin()
        self.wip()
        (Path(wt.git(self.repo, "rev-parse", "--absolute-git-dir")) / "shallow").write_text(wt.head(self.tree, "HEAD") + "\n")
        self.assertEqual(wt.git(self.tree, "log", "--format=%P"), "")
        self.assertFalse(self.sup._work_was_checked("a", "high", self.tree))
        self.sup._task_update("a", acceptance_head=None, passed_gates=None, stages={})
        self.assertFalse(self.sup._work_was_checked("a", "high", self.tree))

    def test_acceptance_records_only_the_head_that_it_tested(self):
        self.begin()
        del self.sup._run_acceptance_command
        self.sup._task_update("a", acceptance="true", acceptance_head=None)
        real = supervisor.run_command
        for moves in (True, False):
            with self.subTest(moves=moves):
                def command(*a, **k):
                    done = real(*a, **k)
                    if moves:
                        self.wip()
                    return done
                with mock.patch.object(supervisor, "run_command", command):
                    self.assertTrue(self.sup._run_acceptance_command(self.doc(), self.tree)[0])
                self.assertEqual(self.doc()["acceptance_head"], None if moves else wt.head(self.tree, "HEAD"))

    def test_the_record_of_a_fast_review_names_the_head_that_the_review_read(self):
        for cached in (False, True):
            with self.subTest(cached=cached):
                self.again()
                self.begin("fast")
                self.sup._task_update("a", stages={}, resume_after="acceptance")
                real, started = self.sup._run_stage, self.head

                def stage(task, stage, *a):
                    got = real(task, stage, *a)
                    if stage.name == "review-1" and self.seen.count("review-1") == 1:
                        self.wip()              # a model switch commits while the review ends
                        self.sup._task_update("a", acceptance_head=wt.head(self.tree, "HEAD"))      # only the review is old
                    return got
                self.sup._run_stage = stage
                hit = supervisor.taskkey.Hit("k", "review-1", "r", started, "cached", "m")
                with mock.patch.object(supervisor.taskkey, "consult",
                                       lambda _c, _k, st, **_kw: hit if cached and st.name == "review-1" else None):
                    seen = list(self.run_task())
                self.assertEqual(seen, ["merge"] if cached else ["review-1", "acceptance", "review-1", "merge"])
                self.assertEqual(self.doc()["stages"]["review-1"]["reviewed_commit"], self.handed[0])

    def test_an_order_wins_over_the_way_back(self):
        """Both readers: the merge stage, and a task that CI holds (`next_stage` is None)."""
        for in_ci in (False, True):
            for order in ("pause", "skip", "quit", "standdown", "run pause", "finish", None):
                with self.subTest(in_ci=in_ci, order=order):
                    self.again()
                    self.begin()
                    if in_ci:
                        self.sup._task_update("a", resume_after="merge")
                        self.sup._handovers["a"] = mock.Mock()
                    started = []

                    def merge(*_a):
                        if started:
                            self.sup._stopping = "quit"
                            return False
                        started.append(1)
                        self.sup._task_update("a", status="queued")
                        if order in ("pause", "skip"):
                            with mock.patch.object(self.sup, "_release_paused_lease"):
                                self.sup.control("a", order)
                        elif order == "run pause":
                            self.sup._operator_paused = True
                        elif order:
                            self.sup._stopping = order
                        self.sup._base_conflict.add("a")
                        return False
                    self.sup._merge = merge
                    seen = [s for s in self.run_task() if s != "merge"]
                    want = {"pause": "paused", "skip": "skipped", "run pause": "ready", "quit": "queued", "standdown": "queued"}
                    if order in want:
                        self.assertEqual((seen, self.doc()["status"]), ([], want[order]))
                    else:
                        self.assertEqual(seen, ["acceptance"])      # the reviews passed on this head
                    if order == "run pause":
                        self.assertEqual(self.doc()["resume_after"], "implement")
                    self.assertFalse(self.doc().get("attempts"))

    def test_a_task_with_no_repository_has_no_commit_to_check(self):
        self.begin()
        self.assertTrue(self.sup._work_was_checked("a", "high", self.run_dir))

    # Review 2. The records have the form that cfc17d5 wrote: a passed `review-1` has no commit.
    def old_fast(self, state):
        self.begin("fast")
        old = {"status": "passed", "detail": "ok", "model": "m", "provider": "simulator"}
        self.sup._task_update("a", status="merging", stage="merge", stages={n: dict(old) for n in ("implement", "acceptance", "review-1")})
        if state:
            self.sup.tracking.record_ci("a", pr_number=9, head_sha=self.head, base_commit=wt.head(self.repo, "main"), state=state,
                                        green_run="g" if state == "green" else None, service_reply={"job": "j"})

    def test_an_old_fast_task_keeps_its_ci_run(self):
        for state in ("submitted", "green"):
            for moved in (False, True):
                with self.subTest(state=state, moved=moved):
                    self.again()
                    self.old_fast(state)
                    if moved:
                        write(self.repo, {"base.txt": "moved\n"})
                        wt.commit_all(self.repo, "b: implement attempt 1 (#7)")
                        wt.git(self.repo, "update-ref", "refs/remotes/origin/main", "main")
                    self.new_process()
                    syncs, asked = [], []
                    self.sup._sync_with_origin_base = lambda *a: (syncs.append(1), (True, []))[1]
                    self.sup._ci_place = lambda _pr: "lane"

                    def confirm(_repo, handover, **_k):
                        asked.append(handover.head_sha)
                        self.sup._stopping = "quit"
                        raise OSError("the test ends here")
                    self.sup.ci_adapter.confirm_merge = self.sup.ci_adapter.pending = confirm
                    self.sup._merge_retry_backoffs = ()
                    self.assertEqual(self.run_task(), ["merge"])
                    self.assertEqual((self.handed, wt.head(self.tree, "HEAD"), self.doc().get("attempts") or 0), ([], self.head, 0))
                    self.assertEqual(set(asked), {self.head})
                    if state == "submitted":
                        self.assertEqual(syncs, [])

    def test_an_old_fast_record_with_no_proof_goes_back(self):
        for state, title in ((None, None), ("failed", None), ("submitted", "a: work in progress (stand down)"), ("green", "a: implement attempt 2")):
            with self.subTest(state=state, title=title):
                self.again()
                self.old_fast(state)
                head = self.wip(title) if title else self.head
                self.new_process()
                self.assertEqual(self.run_task(), ["acceptance", "review-1", "merge"])
                self.assertEqual(self.handed, [head])

    def test_a_red_dry_run_on_this_work_starts_no_merge(self):
        red = {"status": "failed", "detail": "x", "model": "m", "provider": "simulator"}
        for later, runs in ((None, True), ("chore(jbi): refresh derived pin via x (y)", True), ("a: implement attempt 2", False)):
            with self.subTest(later=later):
                self.again()
                self.begin()
                self.sup._task_update("a", stages={LAST: {**red, "reviewed_commit": self.head}})
                head = self.wip(later) if later else self.head
                self.sup._task_update("a", acceptance_head=head, passed_gates=self.gates(head))
                seen = self.run_task()
                self.assertEqual(seen, ["acceptance", CASCADE, LAST, "merge"] if runs else ["merge"])

    def test_a_failed_sync_stores_the_way_back(self):
        self.begin()
        self.sup._sync_with_origin_base = lambda *a: (False, ["conflict in x.txt"])
        seen = []

        def stage(task, stage, *_a):
            seen.append((stage.name, self.doc()["resume_after"], self.doc()["findings"]))
            raise SystemExit("the process ends here")
        self.sup._run_stage = stage
        with self.assertRaises(SystemExit):
            self.run_task()
        self.assertEqual(seen, [("implement", None, ["conflict in x.txt"])])
        self.new_process()
        self.assertEqual(self.run_task()[0], "implement")

    def test_a_position_that_a_person_names_needs_a_review_record(self):
        from jbi.engine import Engine
        for level, position, record in (("high", LAST, False), ("high", CASCADE, False), ("fast", "review-1", False), ("high", LAST, True)):
            with self.subTest(level=level, position=position, record=record):
                self.again()
                self.begin(level)
                head = self.wip("a: implement attempt 1")
                self.sup._task_update("a", status="paused", full_review_passed=None, full_review_commit=None, acceptance_head=head,
                                      passed_gates=self.gates(head) if record else None, stages={}, resume_after="implement")
                engine = Engine(self.store, mock.Mock())
                engine.runtime = self.sup
                engine._task_control("task.resume", {"task": "a", "resume_after": position})
                self.assertEqual((self.doc()["resume_after"], self.doc()["status"]), (position if record else "implement", "ready"))
                seen = self.run_task()
                review = CASCADE if level == "high" else "review-1"
                self.assertEqual(seen[:1] if record else seen[:2], ["merge"] if record else ["acceptance", review])
                self.assertEqual(self.handed, [head])

    def test_a_red_dry_run_record_alone_is_no_old_run(self):
        self.begin()
        self.wip("a: implement attempt 1")
        self.sup._task_update("a", acceptance_head=None, passed_gates=None,
                              stages={LAST: {"status": "failed", "detail": "x", "model": "m", "reviewed_commit": "0" * 40}})
        self.assertEqual(self.run_task()[:2], ["acceptance", CASCADE])

    def test_a_gate_with_no_record_asks_after_three_returns(self):
        self.begin()
        real = self.sup._run_stage
        self.sup._run_stage = lambda task, stage, *a: (self.seen.append(stage.name) or (True, "ok", "m")) if stage.name == CASCADE \
            else real(task, stage, *a)
        self.sup._task_update("a", passed_gates={}, failed_gates=[rigor.SECURITY_STAGE])
        seen = list(self.run_task())
        self.assertEqual((seen.count(CASCADE), seen.count("merge"), self.handed), (supervisor.SENT_BACK_MAX, 0, []))
        (request,) = [q for q in self.store.read("/requests").values() if q["status"] == "open"]
        self.assertIn("sent the same commit back", request["title"])
        self.assertEqual((self.doc()["status"], self.doc().get("attempts") or 0), ("request", 0))
        self.new_process()
        self.assertEqual(self.doc()["status"], "request")

    def test_a_new_commit_starts_the_count_again(self):
        self.begin()
        for number in range(supervisor.SENT_BACK_MAX + 2):
            self.wip(f"a: implement attempt {number}")
            self.assertTrue(self.sup._back_to_acceptance("a"))
            self.assertEqual(self.doc()["sent_back"]["count"], 1)
        for _ in range(supervisor.SENT_BACK_MAX - 1):
            self.assertTrue(self.sup._back_to_acceptance("a"))
        self.assertFalse(self.sup._back_to_acceptance("a"))

    def test_a_cached_cascade_writes_the_record_of_each_gate(self):
        self.begin()
        head = self.wip()
        hit = supervisor.taskkey.Hit("k", CASCADE, "r", head, "cached", "m")
        with mock.patch.object(supervisor.taskkey, "consult", lambda _c, _k, st, **_kw: hit if st.name == CASCADE else None):
            self.assertEqual(self.run_task(), ["acceptance", "merge"])
        self.assertEqual((self.doc()["passed_gates"], self.handed), (self.gates(head), [head]))

    # F4 of review 8
    def test_a_skip_stays_after_a_stand_down_and_a_restart(self):
        for owed in ([], ["x.txt"]):
            with self.subTest(owed=owed):
                self.again()
                self.begin()
                write(self.tree, {"x.txt": "new\n"})
                with mock.patch.object(self.sup, "_release_paused_lease"):
                    self.sup.control("a", "skip")
                self.sup._task_update("a", reverts_owed=owed)
                self.stand_down()
                self.assertEqual(self.doc()["status"], "skipped")
                if owed:
                    self.assertEqual((self.tree / "x.txt").read_text(), "new\n")
                else:
                    (ref,) = wt.git(self.repo, "for-each-ref", "--format=%(refname)", "refs/heads/jbi-parked/").splitlines()
                    self.assertEqual(wt.git(self.repo, "show", f"{ref}:x.txt"), "new")
                self.new_process()
                self.assertEqual(self.doc()["status"], "skipped")

    def test_an_open_request_stays_after_a_stand_down(self):
        self.begin()
        self.sup._task_update("a", status="request")
        self.stand_down()
        self.assertEqual(self.doc()["status"], "request")


for _name in [n for n in dir(NoFence) if n.startswith("test_")]:
    setattr(ReviewedHead, _name, None)          # they run in their own module
del NoFence

if __name__ == "__main__":
    unittest.main()
