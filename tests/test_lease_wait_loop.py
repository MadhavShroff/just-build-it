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


def _loop_with(tmp_path: Path, held_by_b: str, wanted_by_a: str, held_by_a: str = "src/a.ts", wanted_by_b: str = "src/a.ts"):
    """B waits for a path of A. A then asks for a path of B."""
    sup, store = _sup(tmp_path)
    sup._task_update("A", owns=[held_by_a])
    sup._task_update("B", owns=[held_by_b])
    _lease(sup, "A", "B")
    out: dict = {}
    _start(sup, "B", wanted_by_b, "A", out)
    assert _wait_for(lambda: sup.services.end_task.called)
    _start(sup, "A", wanted_by_a, "B", out)
    return sup, store, out


def _ends(store) -> int:
    return sum("ends a wait loop" in e.get("text", "") for e in store.read("/timeline") or [])


def test_the_spec_of_a_held_file_ends_a_wait_loop(tmp_path: Path) -> None:
    """2026-12-29: PST-B2 asked for the spec of a file of PST-B3. The share did not free it, and PST-B2 never ran."""
    spec = "src/__tests__/tools.service.integration.spec.ts"
    sup, store, out = _loop_with(tmp_path, "src/tools.service.ts", spec)
    try:
        assert _wait_for(lambda: out.get("A")), "A still waits"
        assert spec in store.read("/plan/tasks/A/owns")
        assert _ends(store) == 1
        assert sup._widen_unleased_or_collect_conflicts("A", ["src/tools.service.ts"])[1] == [("src/tools.service.ts", "B")]
    finally:
        sup._stopping = True
        store.close()


def test_a_share_that_frees_nothing_does_not_spin(tmp_path: Path) -> None:
    sup, store, out = _loop_with(tmp_path, "src/two/**", "src/two/x.ts", "src/one/**", "src/one/x.ts")
    try:
        assert not _wait_for(lambda: out, 0.5)
        assert _ends(store) == 0 and not (sup.run_dir / "shared-files.json").exists()
    finally:
        sup._stopping = True
        store.close()
