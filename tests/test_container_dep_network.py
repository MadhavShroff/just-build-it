"""Regression tests for hermetic container-to-container loopback sharing via depends_on."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jbi import services as svc


class _FakeGate:
    def __init__(self) -> None:
        self.commands: list[tuple[str, str]] = []
        self._next = 1

    def run(self, name: str, command: str, mem: float, cpus: float) -> str:
        self.commands.append((name, command))
        gid = str(self._next)
        self._next += 1
        return gid

    def stop(self, _gid: str) -> None:
        pass


class TestContainerDepNetwork(unittest.TestCase):
    def test_parse_allows_single_container_dep_and_rejects_invalid_cases(self) -> None:
        base = {
            "version": 1,
            "services": {
                "minio": {"kind": "container", "image": "minio/minio:latest", "port": 9191, "health": {"kind": "tcp"}},
                "typst": {
                    "kind": "container",
                    "image": "tangram-typst-compiler:sparky",
                    "port": 51053,
                    "depends_on": ["minio"],
                    "health": {"kind": "tcp"},
                },
            },
        }
        cfg = svc.parse_config(base)
        self.assertEqual(cfg.order(["typst"]), ["minio", "typst"])

        # Port collision rejected
        bad_port = {
            "version": 1,
            "services": {
                "minio": {"kind": "container", "image": "minio/minio:latest", "port": 9191, "health": {"kind": "tcp"}},
                "typst": {
                    "kind": "container",
                    "image": "tangram-typst-compiler:sparky",
                    "port": 9191,
                    "depends_on": ["minio"],
                    "health": {"kind": "tcp"},
                },
            },
        }
        with self.assertRaises(svc.ServicesConfigError):
            svc.parse_config(bad_port)

        # Process dependency rejected for container
        bad_kind = {
            "version": 1,
            "services": {
                "backend": {"kind": "process", "start": "true", "port": 4517, "health": {"kind": "tcp"}},
                "typst": {
                    "kind": "container",
                    "image": "tangram-typst-compiler:sparky",
                    "port": 51053,
                    "depends_on": ["backend"],
                    "health": {"kind": "tcp"},
                },
            },
        }
        with self.assertRaises(svc.ServicesConfigError):
            svc.parse_config(bad_kind)

        # Multiple dependencies rejected for container
        bad_multi = {
            "version": 1,
            "services": {
                "a": {"kind": "container", "image": "alpine:latest", "port": 9191, "health": {"kind": "tcp"}},
                "b": {"kind": "container", "image": "alpine:latest", "port": 9192, "health": {"kind": "tcp"}},
                "typst": {
                    "kind": "container",
                    "image": "tangram-typst-compiler:sparky",
                    "port": 51053,
                    "depends_on": ["a", "b"],
                    "health": {"kind": "tcp"},
                },
            },
        }
        with self.assertRaises(svc.ServicesConfigError):
            svc.parse_config(bad_multi)

    def test_start_container_uses_container_dep_network_namespace(self) -> None:
        cfg = svc.parse_config({
            "version": 1,
            "services": {
                "minio": {"kind": "container", "image": "minio/minio:latest", "port": 9191, "health": {"kind": "tcp"}},
                "typst": {
                    "kind": "container",
                    "image": "tangram-typst-compiler:sparky",
                    "port": 51053,
                    "depends_on": ["minio"],
                    "health": {"kind": "tcp"},
                },
            },
        })
        gate = _FakeGate()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = svc.ServiceManager(root / "run", run_id="r-test", gate=gate, socket_root=root / "sock")
            lease = mgr._new_lease("D07-B6")
            lease.running["minio"] = svc.Running(
                cfg.services["minio"], "1", root / "minio.log", root / "minio.sock", "http://127.0.0.1:9191",
                container="jbi-svc-minio12345",
            )
            with mock.patch.object(mgr, "_alive", return_value=True), \
                 mock.patch.object(mgr, "_wait_health", return_value=None), \
                 mock.patch("jbi.services.Bridge", return_value=mock.MagicMock()):
                mgr._start_container(
                    lease,
                    cfg.services["typst"],
                    {"minio": {"uri": "http://127.0.0.1:9191", "host": "127.0.0.1", "port": "9191", "name": "minio"}},
                    {"host": "127.0.0.1", "port": "51053", "name": "typst", "data": ""},
                    root / "typst.log",
                    root / "typst.sock",
                    "127.0.0.1:51053",
                    "jbi-svc-typst",
                    lambda _m: None,
                )
            self.assertEqual(len(gate.commands), 1)
            self.assertIn("--network container:jbi-svc-minio12345", gate.commands[0][1])


if __name__ == "__main__":
    unittest.main()
