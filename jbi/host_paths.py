"""Contracted host helper paths outside a JBI run directory.

Every path in this module belongs to an external host helper or cross-run host ledger,
never to an external fleet store, slot registry, or ownership registry:
- ci_evidence_run_log: ci-conductor writes CI logs under <home>/<HOST_HELPER_DIR>/evidence/<folder>/run.log.
- provenance_ledger: cross-run merge model-lineage ledger under <home>/<HOST_HELPER_DIR>/evidence/model-provenance.jsonl.
- host_guard_log: external host memguard kill log under <home>/<HOST_HELPER_DIR>/memguard.log.
"""

from __future__ import annotations

import os
from pathlib import Path

# Single named constant for the contracted external host helper directory.
HOST_HELPER_DIR = ".tangram-dev"


def ci_evidence_root() -> Path:
    """Return the folder where ci-conductor keeps one folder for each run."""
    return Path.home() / HOST_HELPER_DIR / "evidence"


def ci_evidence_run_log(folder: str) -> Path:
    """Return the contracted ci-conductor run.log path for `folder`."""
    return ci_evidence_root() / folder / "run.log"


def provenance_ledger() -> Path:
    """Return the cross-run merge provenance JSONL ledger path (override: JBI_PROVENANCE_LEDGER)."""
    raw_path = os.environ.get("JBI_PROVENANCE_LEDGER")
    if raw_path:
        return Path(raw_path)
    return Path.home() / HOST_HELPER_DIR / "evidence" / "model-provenance.jsonl"


def host_guard_log() -> Path:
    """Return the external host memguard kill log path (override: JBI_HOST_GUARD_LOG)."""
    return Path(os.environ.get("JBI_HOST_GUARD_LOG") or Path.home() / HOST_HELPER_DIR / "memguard.log")
