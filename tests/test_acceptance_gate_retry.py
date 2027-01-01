"""Regression test: acceptance retries transient GATE capacity refusals instead of failing."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import services as services_mod
from jbi import worktrees as wt
from tests.test_services_round2b import _make_repo_with_origin, _make_supervisor


class AcceptanceGateRetryTests(unittest.TestCase):
    def test_acceptance_retries_transient_gate_priority_refusal_and_passes(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jbi-acc-gate-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        _origin, repo, base = _make_repo_with_origin(tmp)
        sup, store = _make_supervisor(tmp, repo, [
            {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"],
             "acceptance": "true", "services": ["mongo"]},
        ], rigor_level="vibe", name="acc-gate-retry")
        self.addCleanup(store.close)
        self.addCleanup(sup.tracking.close)
        sup._gate_retry_interval = 0.01
        sup.services_config = mock.MagicMock(home_allow=[])
        tree = wt.restore_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(tree, repo)

        calls = {"up": 0}
        fake_lease = mock.MagicMock(sock_dir=tmp)
        fake_lease.env.return_value = {}

        def fake_up(*_a, **_kw):
            calls["up"] += 1
            if calls["up"] == 1:
                raise services_mod.ServiceError(
                    "GATE refused jbi-svc-A-mongo: rejected: held for a higher-priority waiting job (train ci-train)"
                )
            return fake_lease

        fake_run = mock.MagicMock(returncode=0, output="ok")
        with mock.patch.object(sup.services, "end_task"), \
             mock.patch.object(sup.services, "up", side_effect=fake_up), \
             mock.patch("jbi.supervisor.run_command", return_value=fake_run), \
             mock.patch("claude_mux_lite.sandbox.acceptance_argv", return_value=["true"]):
            ok, detail = sup._run_acceptance_command(store.read("/plan/tasks/A"), tree)

        self.assertTrue(ok, detail)
        self.assertEqual(calls["up"], 2)


if __name__ == "__main__":
    unittest.main()
