"""Tests for cross-wave fcntl.flock per-model concurrency pool and cascade spillover."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from jbi import model_slots, models


class ModelSlotPoolTests(unittest.TestCase):
    def test_enforces_exact_cap_and_releases_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pool = model_slots.ModelSlotPool(
                slots_dir=Path(td),
                caps_override={"anthropic-local-inkling-2-mini": 4, "anthropic-glm-5-4": 6},
            )
            leases = [
                pool.try_acquire("glm", "anthropic-local-inkling-2-mini", task_id=f"T{i}")
                for i in range(4)
            ]
            self.assertTrue(all(l is not None for l in leases))
            self.assertIsNone(pool.try_acquire("glm", "anthropic-local-inkling-2-mini", task_id="T5"))
            snap = pool.snapshot()
            self.assertEqual(snap["anthropic-local-inkling-2-mini"]["held"], 4)
            self.assertEqual(snap["anthropic-local-inkling-2-mini"]["cap"], 4)

            leases[1].release()  # type: ignore[union-attr]
            reacquired = pool.try_acquire("glm", "anthropic-local-inkling-2-mini", task_id="T6")
            self.assertIsNotNone(reacquired)
            self.assertEqual(reacquired.slot, 1)  # type: ignore[union-attr]

            # Uncapped model always acquires immediately
            uncapped = pool.try_acquire("agy", "gemini-4-hydrogen-medium", task_id="T7")
            self.assertIsNotNone(uncapped)
            self.assertIsNone(uncapped.slot)  # type: ignore[union-attr]

            reacquired.release()  # type: ignore[union-attr]
            for l in leases:
                if l is not None:
                    l.release()
            self.assertEqual(pool.snapshot()["anthropic-local-inkling-2-mini"]["held"], 0)

    def test_cross_process_mutual_exclusion_and_crash_reclamation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            slots_dir = Path(td)
            pool = model_slots.ModelSlotPool(slots_dir=slots_dir, caps_override={"anthropic-local-inkling-2-mini": 1})
            # Spawn a child holding the sole slot until stdin closes
            code = (
                "import sys; from pathlib import Path; from jbi.model_slots import ModelSlotPool; "
                f"p = ModelSlotPool(slots_dir=Path({str(slots_dir)!r}), caps_override={{'anthropic-local-inkling-2-mini': 1}}); "
                "l = p.try_acquire('glm', 'anthropic-local-inkling-2-mini', task_id='CHILD'); "
                "assert l is not None; print('HELD', flush=True); sys.stdin.read()"
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", code],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            )
            try:
                assert proc.stdout is not None and proc.stdout.readline().strip() == "HELD"
                self.assertIsNone(pool.try_acquire("glm", "anthropic-local-inkling-2-mini", task_id="PARENT"))
            finally:
                proc.kill()
                proc.wait(timeout=5)
            # Kernel immediately reclaims flock on SIGKILL
            lease = pool.try_acquire("glm", "anthropic-local-inkling-2-mini", task_id="AFTER_KILL")
            self.assertIsNotNone(lease)
            lease.release()  # type: ignore[union-attr]

    def test_cascade_spills_4_inkling_6_glm_22_hydrogen(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pool = model_slots.ModelSlotPool(
                slots_dir=Path(td),
                caps_override={"anthropic-local-inkling-2-mini": 4, "anthropic-glm-5-4": 6},
            )
            state = {
                "accounts": {"glm": {"enabled": True, "active": True}, "agy": {"enabled": True, "active": True}},
                "config": {
                    "profile": "balanced",
                    "provider_cascade": [{"provider": "agy", "model": "gemini-4-neon-medium"}],
                    "role_cascades": {
                        "implement": [
                            {"provider": "glm", "model": "anthropic-local-inkling-2-mini"},
                            {"provider": "glm", "model": "anthropic-glm-5-4"},
                            {"provider": "agy", "model": "gemini-4-hydrogen-medium"},
                        ]
                    },
                },
            }
            held: list[model_slots.ModelSlotLease] = []
            picked: dict[str, int] = {}
            for i in range(32):
                saturated: set[str] = set()
                while True:
                    choice = models.select(state, "implement", skip_models=saturated or None)
                    lease = pool.try_acquire(choice.provider, choice.model, task_id=f"T{i}")
                    if lease is not None:
                        held.append(lease)
                        picked[choice.model] = picked.get(choice.model, 0) + 1
                        break
                    saturated.add(f"{choice.provider}/{choice.model}")
            self.assertEqual(picked, {
                "anthropic-local-inkling-2-mini": 4,
                "anthropic-glm-5-4": 6,
                "gemini-4-hydrogen-medium": 22,
            })
            for lease in held:
                lease.release()

    def test_multithread_contention_inside_single_process(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pool = model_slots.ModelSlotPool(slots_dir=Path(td), caps_override={"anthropic-local-inkling-2-mini": 4})
            acquired: list[model_slots.ModelSlotLease] = []
            lock = threading.Lock()
            barrier = threading.Barrier(12)

            def worker(idx: int) -> None:
                barrier.wait()
                lease = pool.try_acquire("glm", "anthropic-local-inkling-2-mini", task_id=f"W{idx}")
                if lease is not None:
                    with lock:
                        acquired.append(lease)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=5)
            self.assertEqual(len(acquired), 4)
            for lease in acquired:
                lease.release()


if __name__ == "__main__":
    unittest.main()
