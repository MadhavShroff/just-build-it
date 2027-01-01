"""Regression tests for _admit() overlapping-task and lease-waiter deadlocks."""

from __future__ import annotations

import threading
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import jsonpatch as jp, supervisor, tracking as tracking_mod
from tests.fixtures.fake_supervisor import make_fake_supervisor


class _FakeStore:
    def __init__(self, state: dict) -> None:
        self._state = state
        self.seq = 1
        self.logs: list[tuple[str, str, str | None]] = []

    def read(self, path: str):
        cur = self._state
        for part in path.strip("/").split("/"):
            if not part:
                continue
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
        return cur

    def snapshot(self):
        return self.seq, self._state

    def log(self, kind: str, text: str, task: str | None = None) -> None:
        self.logs.append((kind, text, task))

    def commit(self, _etype: str, ops, _meta: dict | None = None) -> None:
        raw = ops.ops if hasattr(ops, "ops") else list(ops)
        jp.apply(self._state, raw)
        self.seq += 1

    def wait(self, _seq: int, _timeout: float) -> None:
        self._state["plan"]["tasks"]["W02-B5"]["status"] = "paused"


class _FakeTracking:
    def __init__(self, leases: list[dict]) -> None:
        self._leases = leases

    def fleet(self) -> dict:
        return {"leases": list(self._leases)}

    def get_task(self, _tid: str) -> dict | None:
        return None

    def release(self, tid: str, **_kw) -> None:
        for row in self._leases:
            if row.get("task_id") == tid and row.get("released_at") is None:
                row["released_at"] = "now"


class _FakeThread:
    def __init__(self, alive: bool = True) -> None:
        self._alive = alive

    def is_alive(self) -> bool:
        return self._alive


def _make_supervisor(tasks: dict, leases: list[dict], max_sessions: int = 6) -> supervisor.Supervisor:
    return make_fake_supervisor(
        cooldowns=mock.MagicMock(),
        sibling_lease_poll_interval=0.01,
        store=_FakeStore({
            "plan": {"tasks": tasks, "order": list(tasks)},
            "config": {"rigor": "high", "profile": "balanced", "max_sessions": max_sessions,
                       "max_load_per_cpu": 0.0, "min_free_mem_mb": 0},
            "accounts": {"simulator": {"label": "Simulator", "enabled": True, "status": "ok"}},
            "requests": {},
            "run": {},
        }),
        tracking=_FakeTracking(leases),
        _reconcile_quota_pause=lambda: False,
        _is_merge_only=lambda _tid, _doc, _cfg: False,
    )


class TestAdmitLeaseDeadlock(unittest.TestCase):
    def test_admit_does_not_launch_two_overlapping_tasks_in_one_pass(self) -> None:
        tasks = {
            "R01-B6": {
                "id": "R01-B6", "status": "ready", "deps": [], "wave": 1,
                "owns": ["src/tp-agent/__tests__/debug.spec.ts"],
            },
            "W02-B5": {
                "id": "W02-B5", "status": "ready", "deps": [], "wave": 1,
                "owns": ["src/tp-agent/__tests__/**"],
            },
            "D07-B6": {
                "id": "D07-B6", "status": "ready", "deps": [], "wave": 1,
                "owns": ["src/native-chart/chart.ts"],
            },
        }
        sup = _make_supervisor(tasks, leases=[])
        started: list[str] = []

        def _fake_thread(*, target, args, name, daemon):
            tid = args[0]
            t = mock.MagicMock()
            t.is_alive.return_value = True
            t.start.side_effect = lambda: started.append(tid)
            return t

        with mock.patch("jbi.supervisor.wt.host_admission_check", return_value=None), \
             mock.patch("jbi.supervisor.threading.Thread", side_effect=_fake_thread):
            sup._admit()

        self.assertEqual(len(started), 2)
        self.assertIn("D07-B6", started)
        self.assertEqual(len({"R01-B6", "W02-B5"} & set(started)), 1)

    def test_lease_waiter_does_not_deadlock_lease_holder_readmission(self) -> None:
        tasks = {
            "R01-B6": {
                "id": "R01-B6", "status": "ready", "deps": [], "wave": 1,
                "owns": ["src/tp-agent/__tests__/debug.spec.ts"],
            },
            "W02-B5": {
                "id": "W02-B5", "status": "ready", "deps": [], "wave": 1,
                "owns": ["src/tp-agent/__tests__/**"],
            },
        }
        leases = [{
            "task_id": "R01-B6",
            "owns": ["src/tp-agent/__tests__/debug.spec.ts"],
            "released_at": None,
        }]
        sup = _make_supervisor(tasks, leases=leases, max_sessions=1)
        sup._running["W02-B5"] = _FakeThread(alive=True)
        sup._waiting_for_lease.add("W02-B5")

        started: list[str] = []

        def _fake_thread(*, target, args, name, daemon):
            tid = args[0]
            t = mock.MagicMock()
            t.is_alive.return_value = True
            t.start.side_effect = lambda: started.append(tid)
            return t

        with mock.patch("jbi.supervisor.wt.host_admission_check", return_value=None), \
             mock.patch("jbi.supervisor.threading.Thread", side_effect=_fake_thread):
            sup._admit()

        self.assertEqual(started, ["R01-B6"])

    def test_acquire_task_lease_or_wait_tracks_and_clears_waiting_set(self) -> None:
        tasks = {
            "W02-B5": {
                "id": "W02-B5", "status": "ready", "deps": [], "wave": 1,
                "owns": ["src/tp-agent/__tests__/**"],
            },
        }
        leases = [{
            "task_id": "R01-B6",
            "owns": ["src/tp-agent/__tests__/debug.spec.ts"],
            "released_at": None,
        }]
        sup = _make_supervisor(tasks, leases=leases)
        seen_waiting: list[bool] = []

        def _fail_lease(_tid: str, _wt: Path) -> None:
            raise tracking_mod.LeaseError("overlap")

        def _wait_capture(_seq: int, _timeout: float) -> None:
            seen_waiting.append("W02-B5" in sup._waiting_for_lease)
            sup.store._state["plan"]["tasks"]["W02-B5"]["status"] = "paused"

        sup._task_lease = _fail_lease
        sup.store.wait = _wait_capture

        acquired = sup._acquire_task_lease_or_wait("W02-B5", Path("/tmp"))
        self.assertFalse(acquired)
        self.assertEqual(seen_waiting, [True])
        self.assertNotIn("W02-B5", sup._waiting_for_lease)


if __name__ == "__main__":
    unittest.main()
