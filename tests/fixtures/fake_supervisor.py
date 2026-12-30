"""Shared fake Supervisor builder for unit tests that bypass Supervisor.__init__."""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from typing import Any

from jbi import model_slots, models, supervisor


def make_fake_supervisor(run_dir: Path | None = None, **overrides: Any) -> supervisor.Supervisor:
    """Create a bare Supervisor with the runtime attributes current methods read."""
    sup = object.__new__(supervisor.Supervisor)
    resolved_dir = Path(run_dir) if run_dir is not None else (Path(tempfile.gettempdir()) / "jbi-fake-run-none")
    sup.run_dir = resolved_dir
    sup._repo = resolved_dir / "repo"
    sup._lock = threading.RLock()
    sup._wake = threading.Event()
    sup._stopping = None
    sup._stopped = False
    sup._operator_paused = False
    sup._running = {}
    sup._waiting_for_lease = set()
    sup._lease_waits = {}
    sup._lease_keep_logged = {}
    sup._paused_interrupting = set()
    sup._turns = {}
    sup._model_switch_preempted = set()
    sup._handovers = {}
    sup._guard_failed = set()
    sup._zero_work_reroute = set()
    sup._base_conflict = set()
    sup._last_gate_results = {}
    sup._stage_position = {}
    sup._folded_methodology = {}
    sup._reserved_slots = {}
    sup.sessions = {}
    sup.cooldowns = models.ProviderCooldowns()
    sup.model_slots = model_slots.ModelSlotPool(
        slots_dir=(resolved_dir / "slots") if run_dir is not None else None,
        caps_override={},
    )
    sup.provider_pool = None
    sup.services_config = None
    sup.branch = "main"
    sup.base_branch = "main"
    for key, value in overrides.items():
        setattr(sup, key, value)
    return sup
