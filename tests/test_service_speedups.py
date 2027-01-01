"""Unit tests for JBI service speedups (no core-0 pinning + image container reuse)."""
from __future__ import annotations

import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import services as services_mod


class ServiceSpeedupTests(unittest.TestCase):
    def test_uses_full_workload_cpuset_not_single_core0_pinning(self) -> None:
        src = Path(services_mod.__file__).read_text(encoding="utf-8")
        self.assertIn('"--cpuset-cpus", "0-17"', src)
        self.assertNotIn('else "0"', src)

    def test_stop_code_backed_keeps_image_containers_and_stops_process_and_build_context(self) -> None:
        mgr = object.__new__(services_mod.ServiceManager)
        mgr._lock = threading.Lock()
        mgr._task_locks = {}
        stopped_names: list[str] = []
        mgr._stop_one = lambda r: stopped_names.append(r.spec.name)
        mgr._write_manifest = lambda lease: None

        mongo_spec = SimpleNamespace(name="mongo", kind="container", build_context=None)
        redis_spec = SimpleNamespace(name="redis", kind="container", build_context=None)
        typst_spec = SimpleNamespace(name="typst", kind="container", build_context="pods/typst")
        backend_spec = SimpleNamespace(name="backend", kind="process", build_context=None)

        lease = SimpleNamespace(running={
            "mongo": SimpleNamespace(spec=mongo_spec),
            "redis": SimpleNamespace(spec=redis_spec),
            "typst": SimpleNamespace(spec=typst_spec),
            "backend": SimpleNamespace(spec=backend_spec),
        })
        mgr.leases = {"T1": lease}

        got = mgr.stop_code_backed("T1")
        self.assertEqual(set(got), {"typst", "backend"})
        self.assertEqual(set(stopped_names), {"typst", "backend"})
        self.assertEqual(set(lease.running.keys()), {"mongo", "redis"})


if __name__ == "__main__":
    unittest.main()
