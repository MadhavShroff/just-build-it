"""R8 and R9: the size of new tasks, the reason a ready task did not start, and leases of long model waits."""
from __future__ import annotations

import threading
import time
from unittest import mock

import pytest

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import cli, dag_lint, dag_loader, inspect_cli, supervisor as sup_mod, waves, worktrees as wt
from jbi.engine import Engine
from jbi.protocol import ProtocolError
from tests.test_runtime import RunFixture, task


def big(tid: str, count: int, **extra) -> dict:
    return {**task(tid, owns=[f"src/{tid}/{n}.ts" for n in range(count)]),
            "goal": "Build the part that this test needs.", "acceptance": "npx jest a.spec.ts",
            "contracts": ["Port"], **extra}


@pytest.mark.parametrize("count, extra, codes", [
    (8, {}, []), (9, {}, ["L034"]), (12, {}, ["L034"]), (13, {}, ["L033"]), (13, {"size_reason": " "}, ["L033"]),
    (13, {"size_reason": "One generated file set."}, ["L034"]),
])
def test_the_limits(count: int, extra: dict, codes: list[str]) -> None:
    assert [f.code for f in dag_lint.task_size([big("a", count, **extra)])] == codes


def test_a_new_plan_is_refused_and_the_reason_survives_compilation() -> None:
    with pytest.raises(dag_loader.Invalid, match="L033 a: the task owns 13 paths"):
        dag_loader.refuse_lint_errors({"tasks": [big("a", 13)]})
    doc = {"tasks": [big("a", 13, size_reason="One generated file set.")]}
    assert [f.code for f in dag_loader.refuse_lint_errors(doc)] == ["L034"]
    assert waves.normalize(doc["tasks"][0])["size_reason"] == "One generated file set."


class Runs(RunFixture):
    def execute(self) -> None:
        self.store.commit("run.phase", [{"op": "replace", "path": "/run/phase", "value": "execute"}], {})

    def test_task_add_refuses_a_large_task(self):
        sup = self.make([task("a")])
        engine = Engine(self.store, completer=None, runtime=sup)
        with pytest.raises(ProtocolError, match="L033"):
            engine._task_add("task.add", {"spec": big("n", 13), "reason": "r"})
        engine._task_add("task.add", {"spec": big("n", 13, size_reason="Generated."), "reason": "r"})
        self.assertEqual(self.store.read("/plan/tasks/n/size_reason"), "Generated.")

    def test_a_stored_plan_with_a_large_task_still_resumes(self):
        self.make([big("a", 40)])
        errors, warnings = cli._lint_open_tasks(self.store)
        self.assertEqual([f.code for f in [*errors, *warnings] if f.code in ("L033", "L034")], [])

    def test_the_reason_is_written_once_for_each_change_and_shown(self):
        sup = self.make([task("a", owns=["x.ts"]), task("b", owns=["x.ts"]), task("c", owns=["y.ts"])], max_sessions=1)
        self.execute()
        release = threading.Event()
        self.addCleanup(release.set)
        with mock.patch.object(sup, "_run_task", side_effect=lambda tid: release.wait(20)):
            for _ in range(5):
                sup._admit()
            reasons = {t: (self.store.read(f"/plan/tasks/{t}").get("not_started") or {}).get("reason") for t in "abc"}
            self.assertEqual(reasons, {"a": None, "b": "all 1 session places are in use",
                                       "c": "all 1 session places are in use"})
            self.assertEqual(self.events(), 1)
            self.store.commit("run.config", [{"op": "replace", "path": "/config/max_sessions", "value": 3}], {})
            for _ in range(5):
                sup._admit()
            self.assertEqual(self.store.read("/plan/tasks/b/not_started/reason"), "a holds a path that this task owns")
            self.assertIsNone(self.store.read("/plan/tasks/c/not_started"))
            self.assertEqual(self.events(), 2)
        text = inspect_cli.format_summary(inspect_cli.build_summary({"state": self.store.snapshot()[1]}))
        self.assertIn("b [not started: a holds a path that this task owns]", text)

    def events(self) -> int:
        return self.store._db.execute("SELECT COUNT(*) FROM events WHERE type='task.not_started'").fetchone()[0]

    def waiting(self):
        sup = self.make([task("a", owns=["x.ts"]), task("b", owns=["x.ts"])], rigor="high")
        base = wt.head(self.repo, "main")
        tree = wt.create_worktree(self.repo, "a", base, sup.run_dir / "worktrees")
        sup._task_lease("a", tree)
        (tree / "x.ts").write_text("the work\n")
        commit = wt.commit_all(tree, "a: work")
        sup.tracking.record_commit("a", wt.head(tree, "HEAD"))
        sup._task_update("a", status="waiting-model", waiting_reason="no quota", resume_after="implement")
        return sup, tree, base, commit

    def live(self, sup) -> list[str]:
        return [r["task_id"] for r in sup.tracking.fleet()["leases"] if r["released_at"] is None]

    def test_a_long_model_wait_frees_the_paths_and_the_commit_comes_back(self):
        sup, tree, base, _ = self.waiting()
        head = wt.head(tree, "HEAD")
        sup._release_long_model_waits(self.store.read("/plan"))
        self.assertEqual(self.live(sup), ["a"], "one hour has not passed")
        sup._model_wait_from["a"] = time.monotonic() - sup_mod.MODEL_WAIT_LEASE_S - 1
        sup._release_long_model_waits(self.store.read("/plan"))
        self.assertEqual(self.live(sup), [])
        self.assertEqual(sup._initial_lease_conflicts("b", ["x.ts"]), [])
        self.assertEqual(self.store.read("/plan/tasks/a/resume_after"), "implement")
        back = wt.restore_worktree(self.repo, "a", base, sup.run_dir / "worktrees",
                                   expected_head=sup.tracking.get_task("a")["head_commit"])
        self.assertEqual((wt.head(back, "HEAD"), (back / "x.ts").read_text()), (head, "the work\n"))
        sup._task_lease("a", back)
        self.assertEqual(self.live(sup), ["a"])

    def test_uncommitted_work_keeps_the_lease_and_the_file(self):
        sup, tree, _, _ = self.waiting()
        (tree / "x.ts").write_text("not committed\n")
        sup._release_long_model_waits(self.store.read("/plan"))
        sup._model_wait_from["a"] = time.monotonic() - sup_mod.MODEL_WAIT_LEASE_S - 1
        sup._release_long_model_waits(self.store.read("/plan"))
        self.assertEqual((self.live(sup), (tree / "x.ts").read_text()), (["a"], "not committed\n"))


del RunFixture
