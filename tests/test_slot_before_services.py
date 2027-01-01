"""A task that waits for a model slot holds no service, and it keeps the slot that it reserved."""
from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import model_slots, models, rigor

from tests.test_agent_services import HAS_BWRAP
from tests.test_task_services import TaskServicesBase, lines

STAGE = next(s for s in rigor.pipeline("fast") if s.role == "implement")


@unittest.skipUnless(HAS_BWRAP, "bwrap is required")
class SlotBeforeServices(TaskServicesBase):
    def setUp(self):
        super().setUp()
        self.sup, self.store = self.build()
        self.sup._slot_poll_interval = 0.02
        self.choice = models.Choice(provider="glm", model="m1", tier="standard")
        self.original = models.ordered_candidates
        models.ordered_candidates = lambda *a, **k: [self.choice]
        self.addCleanup(setattr, models, "ordered_candidates", self.original)
        caps = Path(self.tmp) / "caps.json"
        caps.write_text(json.dumps({"implement:glm/m1": 1}), encoding="utf-8")
        self.sup.model_slots = model_slots.ModelSlotPool(slots_dir=Path(self.tmp) / "slots", caps_file=caps)

    def take(self):
        return self.sup.model_slots.try_acquire("glm", "m1", role="implement")

    def test_a_waiting_task_stops_its_services_and_then_reserves_the_free_slot(self):
        self.sup._start_task_services("T1", self.sup.repo)
        self.assertTrue(self.sup.services.running().get("T1"))
        other = self.take()
        waiter = threading.Thread(target=self.sup._reserve_model_slot, args=("T1", STAGE), daemon=True)
        waiter.start()
        deadline = time.monotonic() + 10
        while self.sup.services.running().get("T1") and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(self.sup.services.running().get("T1"))
        self.assertTrue(waiter.is_alive())
        self.assertTrue(any("waits for a free model slot with no services up" in t for t in lines(self.store)))
        other.release()
        waiter.join(10)
        self.assertFalse(waiter.is_alive())
        self.assertIsNone(self.take())                      # the reservation holds the only slot
        self.sup._drop_reserved_slot("T1")
        self.take().release()

    def test_a_waiting_task_shows_the_stage_that_it_waits_for(self):
        """2026-12-26: a task kept `verifying` after its failed acceptance and held back a restart for hours."""
        self.sup._task_update("T1", status="verifying", stage="acceptance")
        other = self.take()
        waiter = threading.Thread(target=self.sup._reserve_model_slot, args=("T1", STAGE), daemon=True)
        waiter.start()
        deadline = time.monotonic() + 10
        while self.store.read("/plan/tasks/T1/stage") != "implement" and time.monotonic() < deadline:
            time.sleep(0.02)
        task = self.store.read("/plan/tasks/T1")
        other.release()
        waiter.join(10)
        self.sup._drop_reserved_slot("T1")
        self.assertEqual((task["stage"], task["status"]), ("implement", "running"))

    def test_the_agent_stage_uses_the_reserved_slot_and_frees_it(self):
        self.sup._reserve_model_slot("T1", STAGE)
        used = []
        self.sup._agent_stage_with_choice = lambda *a, choice, **k: used.append(choice) or (True, "ok", "m1")
        task = {**self.store.read("/plan/tasks/T1"), "id": "T1"}
        self.assertEqual(self.sup._agent_stage(task, STAGE, self.sup.repo, []), (True, "ok", "m1"))
        self.assertEqual(used, [self.choice])
        self.take().release()

    def test_a_pause_ends_the_wait_of_a_task_and_releases_its_paths(self):
        """2026-12-27: C01-B3a and R02-B2a were paused in this wait and kept the paths of S04-B3b."""
        started = []
        self.sup._agent_stage_with_choice = lambda *a, **k: started.append(1) or (True, "ok", "m1")
        live = lambda: [r["task_id"] for r in self.sup.tracking.fleet()["leases"] if r["released_at"] is None]
        other = self.take()
        runner = threading.Thread(target=self.sup._run_task, args=("T1",), daemon=True)
        self.sup._running["T1"] = runner
        runner.start()
        deadline = time.monotonic() + 20
        while (not any("waits for a free model slot" in t for t in lines(self.store))
               and time.monotonic() < deadline):
            time.sleep(0.02)
        self.assertEqual(live(), ["T1"])
        self.sup.control("T1", "pause")
        runner.join(10)
        self.assertFalse(runner.is_alive())
        task = self.store.read("/plan/tasks/T1")
        self.assertEqual((task["status"], task["paused_by"], task["attempts"]), ("paused", "user", 0))
        self.assertEqual((live(), started), ([], []))
        other.release()

    def test_a_stop_ends_the_wait(self):
        other = self.take()
        waiter = threading.Thread(target=self.sup._reserve_model_slot, args=("T1", STAGE), daemon=True)
        waiter.start()
        time.sleep(0.1)
        self.sup._stopping = "quit"
        waiter.join(5)
        self.assertFalse(waiter.is_alive())
        self.assertNotIn("T1", self.sup._reserved_slots)
        other.release()


if __name__ == "__main__":
    unittest.main()
