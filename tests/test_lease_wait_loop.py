"""Two tasks that wait for the files of each other must not wait for ever (2026-12-27: S04-FX1 and S04-FX3)."""
import threading
from pathlib import Path

from tests.test_lease_wait_frees_services import _sup, _wait_for


def _start(sup, tid, path, holder, out):
    thread = threading.Thread(target=lambda: out.update({tid: sup._wait_for_sibling_leases(tid, [(path, holder)])}), daemon=True)
    thread.start()
    return thread


def _lease(sup, *tids):
    for tid in tids:
        (sup.run_dir / "worktrees" / tid).mkdir(parents=True, exist_ok=True)
        sup._task_lease(tid)


def test_a_wait_loop_ends_with_one_shared_file(tmp_path: Path) -> None:
    sup, store = _sup(tmp_path)
    out: dict = {}
    try:
        _lease(sup, "A", "B")
        first = _start(sup, "A", "src/b.ts", "B", out)
        assert _wait_for(lambda: sup.services.end_task.called)
        second = _start(sup, "B", "src/a.ts", "A", out)
        assert _wait_for(lambda: len(out) == 1), "both tasks still wait"
        (done, ok), = out.items()
        assert ok
        other, shared = ("B", "src/b.ts") if done == "A" else ("A", "src/a.ts")
        assert shared in store.read(f"/plan/tasks/{done}/owns")
        # The other task still waits: only one file is shared, and only while both tasks are open.
        assert (first if other == "A" else second).is_alive()
        assert sup._additive_paths() == (shared,)
        assert sup._widen_unleased_or_collect_conflicts(done, ["src/new.ts"]) == (["src/new.ts"], [])
        sup._task_update(done, status="merged")
        assert sup._additive_paths() == ()
    finally:
        sup._stopping = True
        store.close()


def test_a_wait_without_a_loop_shares_nothing(tmp_path: Path) -> None:
    sup, store = _sup(tmp_path)
    out: dict = {}
    try:
        _lease(sup, "A", "B")
        _start(sup, "A", "src/b.ts", "B", out)
        assert not _wait_for(lambda: out, 0.5)
        assert not (sup.run_dir / "shared-files.json").exists()
    finally:
        sup._stopping = True
        store.close()
