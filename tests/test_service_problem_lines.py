"""A red acceptance run shows the warnings of the servers, whose logs go away with them (2026-12-28: D09-B6)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import tests  # noqa: F401  (a temporary JBI home, before jbi reads it)
from jbi import supervisor as sup_mod, worktrees as wt
from tests.test_services_round2b import _make_repo_with_origin, _make_supervisor


def test_the_findings_hold_the_last_different_server_warnings(tmp_path: Path) -> None:
    _origin, repo, base = _make_repo_with_origin(tmp_path)
    sup, store = _make_supervisor(tmp_path, repo, [
        {"id": "A", "title": "A", "goal": "G", "deps": [], "owns": ["src/a.ts"],
         "acceptance": "true", "services": ["backend"]}], rigor_level="vibe", name="problem-lines")
    log, other = tmp_path / "service.log", tmp_path / "mongo.log"
    log.write_text("\x1b[33m[Nest] 7  - \x1b[39m WARN [Charts] chart embed infrastructure failure: MongoError\n" * 3
                   + "[Nest] 7  -  LOG [Charts] ready\n" * 50)
    other.write_text("ERROR of a database\n")
    try:
        sup.services_config = mock.MagicMock(home_allow=[])
        tree = wt.restore_worktree(repo, "A", base, sup.run_dir / "worktrees")
        wt.pin_git_metadata(tree, repo)
        lease = mock.MagicMock(sock_dir=tmp_path, running={
            "backend": SimpleNamespace(gate_id="1", log=log, container=None),
            "mongo": SimpleNamespace(gate_id="2", log=other, container="c1")})
        lease.env.return_value = {}
        with mock.patch.object(sup.services, "up", return_value=lease), \
             mock.patch.object(sup.services, "release_after_acceptance"), \
             mock.patch.object(sup.services, "stop_code_backed"), \
             mock.patch.object(sup.services, "memory_killed", return_value=[]), \
             mock.patch.dict(sup.services.leases, {"A": lease}), \
             mock.patch("jbi.supervisor.run_command",
                        return_value=mock.MagicMock(returncode=1, output="Received: 503\n" * 400)), \
             mock.patch("claude_mux_lite.sandbox.acceptance_argv", return_value=["true"]):
            ok, detail = sup._run_acceptance_command(store.read("/plan/tasks/A"), tree)
        said = [x for x in sup_mod._summarize_findings(detail) if x.startswith(("backend:", "mongo:"))]
        assert not ok and detail.startswith("exit 1\n")
        assert said == ["backend: WARN [Charts] chart embed infrastructure failure: MongoError"]
        assert sup_mod._infra_fault("acceptance", detail) is None
    finally:
        store.close()
        sup.tracking.close()
