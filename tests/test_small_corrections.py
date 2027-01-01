"""R11 (small part) and R12: few snapshots, whole specifications, and helpers that fit the task."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import briefs, store as store_mod
from jbi.store import Changes, Store
from tests.test_runtime import RunFixture, task


def seqs(path: Path) -> list[int]:
    with sqlite3.connect(path) as db:
        return [r[0] for r in db.execute("SELECT seq FROM snapshots ORDER BY seq")]


def test_new_snapshots_are_kept_three_deep_and_old_ones_stay(tmp_path: Path) -> None:
    path = tmp_path / "run.db"
    with mock.patch.object(store_mod, "SNAPSHOT_EVERY", 5):
        store = Store(path, {"n": 0})
        for n in range(1, 41):
            store.commit("t", Changes().set("n", n))
        assert seqs(path) == [30, 35, 40]
        store.close()                                       # writes 41
        old = [1, 2, 3, 4]                                  # a database of an earlier version
        with sqlite3.connect(path) as db:
            db.executemany("INSERT INTO snapshots VALUES (?, '{}')", [(s,) for s in old])
        before = seqs(path)
        store = Store(path)
        assert store.read("/n") == 40
        for n in range(41, 81):
            store.commit("t", Changes().set("n", n))
        assert seqs(path) == [*before, 70, 75, 80]
        del store
    again = Store(path)
    assert (again.read("/n"), again.seq) == (80, 81)
    again.close()


def test_a_long_brief_keeps_every_specification_line() -> None:
    spec = {k: [f"{k} line {n}" for n in range(30)]
            for k in ("spec_details", "contracts", "invariants", "test_cases", "done_criteria")}
    doc = {**task("a"), **spec, "owns": [f"src/f{n}.ts" for n in range(30)]}
    for role, stage in (("implement", "implement"), ("review", "review-cascade")):
        text = briefs.render(task=doc, role=role, stage=stage, attempt=1, receipt=Path("/r"),
                             findings=[f"finding {n}" for n in range(60)] if role == "implement" else None,
                             shared_helpers=["shared/x.ts"])
        missing = [line for lines in [*spec.values(), doc["owns"]] for line in lines if f"- {line}\n" not in text]
        assert missing == []
        assert "Repository Map" not in text and "(truncated)" not in text


class Helpers(RunFixture):
    def test_the_owned_paths_choose_the_helpers(self):
        sup = self.make([task("a", owns=["tangram-ui/x.tsx"])], rigor="high")
        with mock.patch.object(briefs, "discover_shared_helpers", side_effect=RuntimeError("stop")) as found:
            with self.assertRaises(RuntimeError):
                sup._agent_stage_with_choice(self.store.read("/plan/tasks/a"), mock.Mock(role="implement"),
                                             self.repo, [], state={}, choice=None)
        self.assertEqual(list(found.call_args.args[1]), ["tangram-ui/x.tsx"])


del RunFixture
