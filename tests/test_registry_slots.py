"""The heavy census runs alone; the light registry tests do not wait for it (2026-12-25)."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import registry_tests as rt

CENSUS = "src/projects/storage/__tests__/p02-source-census.spec.ts"
LIGHT = "src/__tests__/unit-lane-purity.spec.ts"


class RegistrySlots(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patch = mock.patch.object(rt, "LOCK_FILE", Path(tmp.name) / "registry.lock")
        patch.start()
        self.addCleanup(patch.stop)

    def _enters(self, tests):
        """True when a second run gets its slot within one second. Returns the event and the thread."""
        entered = threading.Event()

        def run():
            with rt._host_slot(tests):
                entered.set()
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return entered.wait(1.0), entered, thread

    def test_a_light_run_does_not_wait_for_the_census(self):
        with rt._host_slot([CENSUS]):
            self.assertTrue(self._enters([LIGHT])[0])

    def test_a_second_census_waits_for_the_first(self):
        with rt._host_slot([CENSUS]):
            now, entered, thread = self._enters([LIGHT, CENSUS])
            self.assertFalse(now)
        self.assertTrue(entered.wait(3.0))
        thread.join(3.0)

    def test_the_light_runs_stop_at_their_limit(self):
        with rt._host_slot([LIGHT]), rt._host_slot([LIGHT]):
            now, entered, thread = self._enters([LIGHT])
            self.assertFalse(now)
        self.assertTrue(entered.wait(3.0))
        thread.join(3.0)


if __name__ == "__main__":
    unittest.main()
