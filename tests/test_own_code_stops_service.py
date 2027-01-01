"""A task whose own code stops a service at start gets an agent with the error, not an endless retry."""
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import worktrees as wt
from tests.test_runtime import RunFixture, task as make_task, wait_for

ENDED = "backend: backend: exited before listening on port 4517 (rc={})\nNest can't resolve dependencies of X"


class OwnCodeStopsService(RunFixture):
    def drive(self, failure, change=True):
        sup = self.make([make_task("a", owns=["src/a.ts"])], rigor="vibe")
        seen, deferred = [], []

        def start(tid, worktree):
            if change and not (Path(worktree) / "src" / "a.ts").exists():
                (Path(worktree) / "src").mkdir(exist_ok=True)
                (Path(worktree) / "src" / "a.ts").write_text("export const a = 1;\n")
                sup.tracking.record_commit(tid, wt.commit_all(Path(worktree), "a: work"))
            return failure

        def run_stage(task_, stage, level, worktree, findings):
            seen.append(list(findings))
            sup._stopping = "quit"
            return False, "stop here", "sim"

        def defer(*args):
            deferred.append(args)
            sup._stopping = "quit"

        sup._start_task_services, sup._run_stage, sup._defer_infra_fault = start, run_stage, defer
        sup.start_execution()
        self.assertTrue(wait_for(lambda: seen or deferred, 20), self.store.read("/plan/tasks/a"))
        return seen, deferred

    def test_the_agent_gets_the_start_error(self):
        seen, deferred = self.drive(ENDED.format(1))
        self.assertEqual(deferred, [])
        self.assertIn("Nest can't resolve dependencies of X", seen[0][0])

    def test_a_kill_stays_an_infrastructure_fault(self):
        seen, deferred = self.drive(ENDED.format(137))
        self.assertEqual((seen, len(deferred)), ([], 1))

    def test_a_branch_with_no_change_stays_an_infrastructure_fault(self):
        seen, deferred = self.drive(ENDED.format(1), change=False)
        self.assertEqual((seen, len(deferred)), ([], 1))
