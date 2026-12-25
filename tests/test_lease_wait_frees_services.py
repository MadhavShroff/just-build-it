"""A task that waits for the lease of a sibling holds no service (2026-12-25: L02-FX5 held 2.75 CPUs for an idle wait)."""
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

from tests.test_autonomous_recovery import _make_repo_with_origin, _make_supervisor


def _sup(tmp_path: Path):
    _origin, repo, _base = _make_repo_with_origin(tmp_path, branch="develop")
    sup, store = _make_supervisor(
        tmp_path, repo,
        [{"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"], "acceptance": "true"},
         {"id": "B", "title": "B", "goal": "G", "deps": [], "owns": ["src/b.ts"], "acceptance": "true"}],
        rigor_level="vibe", name="wait-services", base_branch="develop", enable_agy=True)
    sup.sibling_lease_poll_interval = 0.02
    sup.services = MagicMock()
    sup.services.end_task.return_value = ["mongo", "backend"]
    return sup, store


def _wait_for(check, seconds: float = 5.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.02)
    return False


def test_services_stop_once_while_the_task_waits(tmp_path: Path) -> None:
    sup, store = _sup(tmp_path)
    try:
        held = {"rows": [{"task_id": "B", "owns": ["src/x.ts"], "released_at": None}]}
        sup.tracking.fleet = lambda: {"leases": held["rows"]}
        result = {}
        waiter = threading.Thread(target=lambda: result.update(ok=sup._wait_for_sibling_leases("A", [("src/x.ts", "B")])))
        waiter.start()
        stopped = _wait_for(lambda: sup.services.end_task.called)
        time.sleep(0.2)                                     # several polls
        held["rows"] = []
        waiter.join(timeout=5)
        assert stopped, "the services stayed up during the wait"
        assert result == {"ok": True}
        sup.services.end_task.assert_called_once_with("A")
        assert any("services down for the lease wait: mongo, backend" in e.get("text", "")
                   for e in store.read("/timeline") or [])
    finally:
        store.close()


def test_a_free_path_keeps_the_services(tmp_path: Path) -> None:
    sup, store = _sup(tmp_path)
    try:
        sup.tracking.fleet = lambda: {"leases": []}
        assert sup._wait_for_sibling_leases("A", [("src/x.ts", "B")])
        sup.services.end_task.assert_not_called()
    finally:
        store.close()
