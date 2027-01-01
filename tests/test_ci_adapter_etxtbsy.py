"""Regression tests for ETXTBSY retry in ci_adapter.default_runner."""

from __future__ import annotations

import errno
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import ci_adapter


class TestCIAdapterEtxtbsy(unittest.TestCase):
    def test_default_runner_retries_etxtbsy_and_succeeds(self) -> None:
        calls = 0

        def _flaky_run(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            if calls < 3:
                raise OSError(errno.ETXTBSY, "Text file busy", "ci-conductor")
            return subprocess.CompletedProcess(["ci-conductor"], 0, '{"type":"ok"}', "")

        with mock.patch("jbi.ci_adapter.subprocess.run", side_effect=_flaky_run), \
             mock.patch("jbi.ci_adapter.time.sleep") as sleep_mock:
            res = ci_adapter.default_runner(["ci-conductor", "status"], Path("/tmp"))
        self.assertEqual(res.returncode, 0)
        self.assertEqual(calls, 3)
        self.assertEqual(sleep_mock.call_count, 2)

    def test_default_runner_does_not_retry_other_oserrors(self) -> None:
        with mock.patch("jbi.ci_adapter.subprocess.run", side_effect=OSError(errno.ENOENT, "No such file")), \
             mock.patch("jbi.ci_adapter.time.sleep") as sleep_mock:
            with self.assertRaises(OSError) as ctx:
                ci_adapter.default_runner(["missing-bin"], Path("/tmp"))
        self.assertEqual(ctx.exception.errno, errno.ENOENT)
        self.assertEqual(sleep_mock.call_count, 0)


if __name__ == "__main__":
    unittest.main()
