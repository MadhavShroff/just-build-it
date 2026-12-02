"""Deterministic + trigger-based lifecycle metrics for `just-build-it` runs.

Captures every task's full journey from `implement` through `merge`:
- Wall-clock duration per stage (`implement`, `acceptance`, `review-cascade`,
  `security`, `test-audit`, `methodology-audit`, `dry-run`, `merge`), lease waits,
  and CI submission waits.
- Iteration counts (`attempts`, `implement_passes`, `acceptance_passes`,
  `review_rounds`, `ci_submissions`, `ci_failures`, `cache_hits`).
- Deterministic issue extraction at every stage by severity (`critical`, `high`,
  `medium`, `low`, `error`) and failure category (`typecheck/lint`, `test-failure`,
  `review-defect`, `security`, `methodology/test-audit`, `ownership-gap`,
  `bash-fence`, `gate/capacity`, `host-preflight`, `ci-red`, `ci-void`,
  `ci-grant-missing`, `merge-conflict`, `provider/quota`).
- Terminal task triggers (`merged` / `request`) writing per-task dossiers at
  `<run_dir>/metrics/tasks/<tid>.json` and an optional post-completion LLM
  reflection (strictly post-processing, never during generation-time reasoning).
- Retroactive synthesis from `run.db` + `fleet.db` so live and historical runs
  (such as Wave 5 and Wave 6) produce full iteration and issue statistics via
  `jbi metrics <run_dir>`.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ts(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


_SEVERITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("critical", re.compile(r"(?:\[\s*CRITICAL\s*\]|\bCRITICAL\s*:|\bseverity\s*[:=]\s*critical\b|\bP0\b)", re.I)),
    ("high", re.compile(r"(?:\[\s*HIGH\s*\]|\bHIGH\s*:|\bseverity\s*[:=]\s*high\b|\bBLOCKER\b|\bP1\b)", re.I)),
    ("medium", re.compile(r"(?:\[\s*MEDIUM\s*\]|\bMEDIUM\s*:|\bseverity\s*[:=]\s*medium\b|\bP2\b)", re.I)),
    ("low", re.compile(r"(?:\[\s*(?:LOW|NIT|MINOR|INFO|ADVISORY)\s*\]|\b(?:LOW|NIT)\s*:)", re.I)),
)

_CATEGORY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ownership-gap", re.compile(r"OUT_OF_SCOPE|outside the task lease|not leased|ownership gap", re.I)),
    ("bash-fence", re.compile(r"command refused by the fence|shell heredocs are refused|bash fence", re.I)),
    ("gate/capacity", re.compile(r"GATE refused|free CPU budget|held for a higher-priority|thermal_abort", re.I)),
    ("ci-grant-missing", re.compile(r"grant-missing|pre-merge-grant-check", re.I)),
    ("ci-void", re.compile(r"\bVOID\b|partner-red|record not complete|run-did-not-finish", re.I)),
    ("merge-conflict", re.compile(r"merge conflict|^CONFLICT\s*\(|diverged before", re.I | re.M)),
    ("host-preflight", re.compile(r"e01-census|guard-preflight|census-repin|p02-source-census", re.I)),
    ("provider/quota", re.compile(r"HTTP 429|HTTP 529|rate limit|quota|exhausted|cooldown", re.I)),
    ("typecheck/lint", re.compile(r"error TS\d+:|eslint|shellcheck|tsc\b|SyntaxError|CompileError", re.I)),
    ("security", re.compile(r"security:|vulnerability|injection|tenant isolation|PII|secret", re.I)),
    ("methodology/test-audit", re.compile(r"test-audit:|methodology-audit:|mock|tautolog|assertion", re.I)),
    ("test-failure", re.compile(r"^\s*FAIL\b|^\s*not ok\b|AssertionError|expect\(.+\)\.|Tests:\s+\d+ failed", re.I | re.M)),
    ("ci-red", re.compile(r"RED\s+job|failed gates:|CI red|merge failed", re.I)),
    ("review-defect", re.compile(r"review-cascade:|\[CRITICAL\]|\[HIGH\]|\[MEDIUM\]|\[LOW\]", re.I)),
)


def classify_category(stage: str, text: str) -> str:
    for cat, pat in _CATEGORY_RULES:
        if pat.search(text):
            return cat
    low = str(stage or "").lower()
    if low == "security":
        return "security"
    if low in ("test-audit", "methodology-audit"):
        return "methodology/test-audit"
    if low == "review-cascade":
        return "review-defect"
    if low == "merge":
        return "ci-red"
    if low == "acceptance":
        return "test-failure"
    return "other"


def extract_issues(stage: str, detail: str, *, max_items: int = 40) -> list[dict[str, str]]:
    """Deterministically extract structured issue items from a failed stage's output."""
    text = str(detail or "").strip()
    if not text:
        return []
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        matched_sev: str | None = None
        for sev, pat in _SEVERITY_PATTERNS:
            if pat.search(line):
                matched_sev = sev
                break
        is_fail_line = bool(
            re.search(
                r"(?:^FAIL\b|^not ok\b|\berror TS\d+:|OUT_OF_SCOPE|command refused by the fence|"
                r"GATE refused|guard-preflight:|e01-census|grant-missing|VOID\b|RED job|^CONFLICT\s*\()",
                line,
                re.I,
            )
        )
        if matched_sev or is_fail_line:
            snippet = line[:260]
            if snippet in seen:
                continue
            seen.add(snippet)
            found.append({
                "severity": matched_sev or "error",
                "category": classify_category(stage, line),
                "message": snippet,
            })
            if len(found) >= max_items:
                break
    if not found:
        headline = next((ln.strip()[:260] for ln in text.splitlines() if ln.strip()), text[:260])
        found.append({
            "severity": "error",
            "category": classify_category(stage, text),
            "message": headline,
        })
    return found


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * pct))))
    return round(float(s[idx]), 2)


class RunMetrics:
    """Thread-safe append-only telemetry writer and terminal-task trigger manager."""

    def __init__(self, run_dir: Path | str):
        self.run_dir = Path(run_dir)
        self.metrics_dir = self.run_dir / "metrics"
        self.tasks_dir = self.metrics_dir / "tasks"
        self.events_path = self.metrics_dir / "events.jsonl"
        self.summary_path = self.metrics_dir / "summary.json"
        self._lock = threading.Lock()

    def _append(self, event: dict[str, Any]) -> None:
        payload = {"ts": _utc_now(), **event}
        with self._lock:
            self.metrics_dir.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, sort_keys=True) + "\n")

    def record_stage(
        self,
        tid: str,
        stage: str,
        *,
        role: str,
        attempt: int,
        ok: bool,
        duration_s: float,
        detail: str = "",
        model: str | None = None,
        provider: str | None = None,
        cache_hit: bool = False,
        gate_results: dict[str, tuple[bool, str]] | None = None,
    ) -> dict[str, Any]:
        issues: list[dict[str, str]] = []
        if gate_results:
            for gname, (g_ok, g_detail) in gate_results.items():
                if not g_ok:
                    for item in extract_issues(gname, g_detail):
                        issues.append({**item, "gate": gname})
        elif not ok:
            issues = extract_issues(stage, detail)
        sev_counts = dict(Counter(i["severity"] for i in issues))
        cat_counts = dict(Counter(i["category"] for i in issues))
        ev = {
            "type": "stage.end",
            "task": tid,
            "stage": stage,
            "role": role,
            "attempt": int(attempt),
            "ok": bool(ok),
            "duration_s": round(max(0.0, float(duration_s)), 2),
            "model": model,
            "provider": provider,
            "cache_hit": bool(cache_hit),
            "issue_count": len(issues),
            "severity_counts": sev_counts,
            "category_counts": cat_counts,
            "issues": issues[:20],
        }
        self._append(ev)
        return ev

    def record_lease_wait(self, tid: str, holder: str, path: str, wait_s: float) -> None:
        self._append({
            "type": "lease.wait",
            "task": tid,
            "holder": holder,
            "path": path,
            "wait_s": round(max(0.0, float(wait_s)), 2),
        })

    def record_ci_outcome(
        self,
        tid: str,
        *,
        pr_number: int | None,
        head_sha: str | None,
        state: str,
        duration_s: float,
        detail: str = "",
    ) -> None:
        issues = [] if state == "green" else extract_issues("merge", detail)
        self._append({
            "type": "ci.outcome",
            "task": tid,
            "pr_number": pr_number,
            "head_sha": head_sha,
            "state": state,
            "duration_s": round(max(0.0, float(duration_s)), 2),
            "issue_count": len(issues),
            "category_counts": dict(Counter(i["category"] for i in issues)),
            "issues": issues[:15],
        })

    def on_task_terminal(
        self,
        tid: str,
        outcome: str,
        task_doc: dict[str, Any],
        *,
        fleet_dispatches: list[dict[str, Any]] | None = None,
        fleet_leases: list[dict[str, Any]] | None = None,
        fleet_ci: list[dict[str, Any]] | None = None,
        llm_reflect: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Terminal trigger (`merged` or `request`): build deterministic dossier + optional LLM reflection."""
        events = self._read_events(tid=tid)
        dossier = build_task_dossier(
            tid,
            task_doc,
            outcome=outcome,
            events=events,
            dispatches=fleet_dispatches or [],
            leases=fleet_leases or [],
            ci_rows=fleet_ci or [],
        )
        if llm_reflect is not None:
            try:
                reflection = llm_reflect(dossier)
                if isinstance(reflection, dict):
                    dossier["llm_postmortem"] = reflection
            except Exception as exc:
                dossier["llm_postmortem_error"] = f"{type(exc).__name__}: {exc}"
        with self._lock:
            self.tasks_dir.mkdir(parents=True, exist_ok=True)
            (self.tasks_dir / f"{tid}.json").write_text(
                json.dumps(dossier, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        self._append({
            "type": "task.terminal",
            "task": tid,
            "outcome": outcome,
            "total_iterations": dossier["iterations"]["attempts"],
            "review_rounds": dossier["iterations"]["review_rounds"],
            "total_issues": dossier["issues"]["total"],
            "active_stage_s": dossier["timings"]["active_stage_s"],
        })
        return dossier

    def _read_events(self, tid: str | None = None) -> list[dict[str, Any]]:
        if not self.events_path.is_file():
            return []
        out: list[dict[str, Any]] = []
        try:
            with self.events_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if tid is None or row.get("task") == tid:
                        out.append(row)
        except OSError:
            return []
        return out


def build_task_dossier(
    tid: str,
    task_doc: dict[str, Any],
    *,
    outcome: str | None = None,
    events: list[dict[str, Any]] | None = None,
    dispatches: list[dict[str, Any]] | None = None,
    leases: list[dict[str, Any]] | None = None,
    ci_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble one task's complete deterministic timing, iteration, and issue dossier."""
    ev_list = list(events or ())
    disp_list = list(dispatches or ())
    lease_list = list(leases or ())
    ci_list = list(ci_rows or ())

    stage_durations: dict[str, float] = defaultdict(float)
    stage_runs: Counter[str] = Counter()
    stage_failures: Counter[str] = Counter()
    issues_by_stage: dict[str, dict[str, Any]] = {}
    sev_total: Counter[str] = Counter()
    cat_total: Counter[str] = Counter()
    total_issues = 0
    cache_hits = 0
    lease_wait_s = 0.0

    for ev in ev_list:
        et = ev.get("type")
        if et == "stage.end":
            sname = str(ev.get("stage") or "unknown")
            stage_durations[sname] += float(ev.get("duration_s") or 0.0)
            stage_runs[sname] += 1
            if ev.get("cache_hit"):
                cache_hits += 1
            if not ev.get("ok"):
                stage_failures[sname] += 1
            ic = int(ev.get("issue_count") or 0)
            if ic > 0:
                total_issues += ic
                bucket = issues_by_stage.setdefault(
                    sname, {"total": 0, "severities": Counter(), "categories": Counter()}
                )
                bucket["total"] += ic
                for k, v in (ev.get("severity_counts") or {}).items():
                    bucket["severities"][k] += int(v)
                    sev_total[k] += int(v)
                for k, v in (ev.get("category_counts") or {}).items():
                    bucket["categories"][k] += int(v)
                    cat_total[k] += int(v)
        elif et == "lease.wait":
            lease_wait_s += float(ev.get("wait_s") or 0.0)

    # Backfill from attempt_history when live events.jsonl had not yet started (Wave 5/6 history).
    if not ev_list:
        for entry in task_doc.get("attempt_history") or ():
            sname = str((entry or {}).get("stage") or "unknown")
            stage_failures[sname] += 1
            findings_txt = "\n".join(str(x) for x in ((entry or {}).get("findings") or ()))
            extracted = extract_issues(sname, findings_txt)
            bucket = issues_by_stage.setdefault(
                sname, {"total": 0, "severities": Counter(), "categories": Counter()}
            )
            bucket["total"] += len(extracted)
            total_issues += len(extracted)
            for item in extracted:
                bucket["severities"][item["severity"]] += 1
                bucket["categories"][item["category"]] += 1
                sev_total[item["severity"]] += 1
                cat_total[item["category"]] += 1

    # Dispatch and lease wall times from fleet.db.
    agent_s = 0.0
    for d in disp_list:
        t0, t1 = _parse_ts(d.get("started_at")), _parse_ts(d.get("finished_at"))
        if t0 and t1:
            agent_s += max(0.0, (t1 - t0).total_seconds())

    lease_s = 0.0
    for l in lease_list:
        t0, t1 = _parse_ts(l.get("granted_at")), _parse_ts(l.get("released_at"))
        if t0 and t1:
            lease_s += max(0.0, (t1 - t0).total_seconds())

    ci_s = 0.0
    ci_failed = 0
    for c in ci_list:
        if c.get("state") == "failed":
            ci_failed += 1
        t0, t1 = _parse_ts(c.get("created_at")), _parse_ts(c.get("updated_at"))
        if t0 and t1:
            ci_s += max(0.0, (t1 - t0).total_seconds())

    review_rounds = int(task_doc.get("review_rounds") or 0)
    if review_rounds == 0:
        review_rounds = max(
            stage_runs.get("review-cascade", 0),
            stage_failures.get("review-cascade", 0) + (1 if task_doc.get("status") == "merged" else 0),
        )

    issues_by_stage_clean = {
        sname: {
            "total": b["total"],
            "severities": dict(b["severities"]),
            "categories": dict(b["categories"]),
        }
        for sname, b in sorted(issues_by_stage.items())
    }
    top_cat = cat_total.most_common(1)[0][0] if cat_total else "none"
    attempts = int(task_doc.get("attempts") or 0)
    status = outcome or str(task_doc.get("status") or "unknown")
    active_stage_s = round(sum(stage_durations.values()) if stage_durations else agent_s, 2)
    det_summary = (
        f"Task {tid} ({status}): {attempts} retry attempt(s), {review_rounds} review pass(es), "
        f"{len(ci_list)} CI submission(s) ({ci_failed} failed), {total_issues} issue(s) reported "
        f"(top category: {top_cat}); active stage time {active_stage_s / 60.0:.1f}m, "
        f"lease hold {lease_s / 60.0:.1f}m."
    )
    return {
        "task": tid,
        "title": str(task_doc.get("title") or tid),
        "status": status,
        "generated_at": _utc_now(),
        "iterations": {
            "attempts": attempts,
            "dispatches": len(disp_list),
            "implement_passes": max(stage_runs.get("implement", 0), stage_failures.get("implement", 0) + (1 if status == "merged" else 0)),
            "review_rounds": review_rounds,
            "ci_submissions": len(ci_list),
            "ci_failures": ci_failed,
            "cache_hits": cache_hits,
        },
        "timings": {
            "active_stage_s": active_stage_s,
            "agent_dispatch_s": round(agent_s, 2),
            "lease_hold_s": round(lease_s, 2),
            "lease_wait_s": round(lease_wait_s, 2),
            "ci_wait_s": round(ci_s, 2),
            "by_stage_s": {k: round(v, 2) for k, v in sorted(stage_durations.items())},
        },
        "issues": {
            "total": total_issues,
            "by_severity": dict(sev_total),
            "by_category": dict(cat_total),
            "by_stage": issues_by_stage_clean,
            "stage_failures": dict(stage_failures),
        },
        "deterministic_summary": det_summary,
    }


def summarize_run(run_dir: Path | str, *, task_filter: str | None = None, write_summary: bool = False) -> dict[str, Any]:
    """Synthesize complete run + per-task lifecycle metrics from run.db, fleet.db, and metrics/."""
    from .store import Store

    rdir = Path(run_dir)
    st = Store(rdir / "run.db")
    try:
        state = st.snapshot()[1]
    finally:
        st.close()
    tasks = (state.get("plan") or {}).get("tasks") or {}
    run_meta = state.get("run") or {}

    disp_by_task: dict[str, list[dict]] = defaultdict(list)
    lease_by_task: dict[str, list[dict]] = defaultdict(list)
    ci_by_task: dict[str, list[dict]] = defaultdict(list)
    fleet_path = rdir / "fleet.db"
    if fleet_path.is_file():
        fdb = sqlite3.connect(str(fleet_path))
        fdb.row_factory = sqlite3.Row
        try:
            for r in fdb.execute("SELECT * FROM dispatches"):
                disp_by_task[str(r["task_id"])].append(dict(r))
            for r in fdb.execute("SELECT * FROM leases"):
                lease_by_task[str(r["task_id"])].append(dict(r))
            for r in fdb.execute("SELECT * FROM ci_submissions"):
                ci_by_task[str(r["task_id"])].append(dict(r))
        finally:
            fdb.close()

    rm = RunMetrics(rdir)
    ev_by_task: dict[str, list[dict]] = defaultdict(list)
    for ev in rm._read_events():
        if ev.get("task"):
            ev_by_task[str(ev["task"])].append(ev)

    dossiers: dict[str, dict[str, Any]] = {}
    tids = [task_filter] if (task_filter and task_filter in tasks) else sorted(tasks)
    for tid in tids:
        dossiers[tid] = build_task_dossier(
            tid,
            tasks[tid],
            events=ev_by_task.get(tid),
            dispatches=disp_by_task.get(tid),
            leases=lease_by_task.get(tid),
            ci_rows=ci_by_task.get(tid),
        )

    merged_d = [d for d in dossiers.values() if d["status"] == "merged"]
    all_d = list(dossiers.values())
    cat_agg: Counter[str] = Counter()
    sev_agg: Counter[str] = Counter()
    stage_fail_agg: Counter[str] = Counter()
    for d in all_d:
        cat_agg.update(d["issues"]["by_category"])
        sev_agg.update(d["issues"]["by_severity"])
        stage_fail_agg.update(d["issues"]["stage_failures"])

    report = {
        "run_id": run_meta.get("id") or rdir.name,
        "name": run_meta.get("name") or rdir.name,
        "generated_at": _utc_now(),
        "counts": {
            "total_tasks": len(tasks),
            "merged_tasks": len(merged_d),
            "total_dispatches": sum(d["iterations"]["dispatches"] for d in all_d),
            "total_retries": sum(d["iterations"]["attempts"] for d in all_d),
            "total_ci_submissions": sum(d["iterations"]["ci_submissions"] for d in all_d),
            "total_ci_failures": sum(d["iterations"]["ci_failures"] for d in all_d),
            "total_issues_reported": sum(d["issues"]["total"] for d in all_d),
            "total_cache_hits": sum(d["iterations"]["cache_hits"] for d in all_d),
        },
        "footprint": {
            "total_agent_hours": round(sum(d["timings"]["agent_dispatch_s"] for d in all_d) / 3600.0, 2),
            "total_lease_hours": round(sum(d["timings"]["lease_hold_s"] for d in all_d) / 3600.0, 2),
            "total_ci_hours": round(sum(d["timings"]["ci_wait_s"] for d in all_d) / 3600.0, 2),
            "total_lease_wait_hours": round(sum(d["timings"]["lease_wait_s"] for d in all_d) / 3600.0, 2),
        },
        "per_merged_task": {
            "attempts_median": _percentile([float(d["iterations"]["attempts"]) for d in merged_d], 0.5),
            "attempts_p90": _percentile([float(d["iterations"]["attempts"]) for d in merged_d], 0.9),
            "review_rounds_median": _percentile([float(d["iterations"]["review_rounds"]) for d in merged_d], 0.5),
            "review_rounds_p90": _percentile([float(d["iterations"]["review_rounds"]) for d in merged_d], 0.9),
            "ci_submissions_median": _percentile([float(d["iterations"]["ci_submissions"]) for d in merged_d], 0.5),
            "issues_median": _percentile([float(d["issues"]["total"]) for d in merged_d], 0.5),
            "issues_p90": _percentile([float(d["issues"]["total"]) for d in merged_d], 0.9),
            "agent_min_median": _percentile([d["timings"]["agent_dispatch_s"] / 60.0 for d in merged_d], 0.5),
            "lease_min_median": _percentile([d["timings"]["lease_hold_s"] / 60.0 for d in merged_d], 0.5),
            "lease_min_p90": _percentile([d["timings"]["lease_hold_s"] / 60.0 for d in merged_d], 0.9),
        },
        "issues": {
            "by_severity": dict(sev_agg.most_common()),
            "by_category": dict(cat_agg.most_common()),
            "stage_failures": dict(stage_fail_agg.most_common()),
        },
        "top_iteration_tasks": [
            {
                "task": d["task"],
                "status": d["status"],
                "attempts": d["iterations"]["attempts"],
                "review_rounds": d["iterations"]["review_rounds"],
                "ci_submissions": d["iterations"]["ci_submissions"],
                "issues": d["issues"]["total"],
                "agent_min": round(d["timings"]["agent_dispatch_s"] / 60.0, 1),
                "lease_min": round(d["timings"]["lease_hold_s"] / 60.0, 1),
            }
            for d in sorted(all_d, key=lambda x: (-x["iterations"]["attempts"], -x["issues"]["total"]))[:10]
            if d["iterations"]["attempts"] > 0 or d["issues"]["total"] > 0
        ],
        "tasks": dossiers,
    }
    if write_summary:
        rm.metrics_dir.mkdir(parents=True, exist_ok=True)
        rm.summary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def format_metrics(report: dict[str, Any], *, task_filter: str | None = None) -> str:
    if task_filter and task_filter in report.get("tasks", {}):
        d = report["tasks"][task_filter]
        lines = [
            f"JBI Task Metrics: {d['task']} ({d['status']})",
            f"  {d['deterministic_summary']}",
            f"  Iterations: attempts={d['iterations']['attempts']} review_rounds={d['iterations']['review_rounds']} "
            f"ci_submissions={d['iterations']['ci_submissions']} (failed={d['iterations']['ci_failures']}) "
            f"cache_hits={d['iterations']['cache_hits']}",
            f"  Issues ({d['issues']['total']}): severities={d['issues']['by_severity']} categories={d['issues']['by_category']}",
            f"  Stage failures: {d['issues']['stage_failures']}",
        ]
        return "\n".join(lines)
    c = report["counts"]
    f = report["footprint"]
    pm = report["per_merged_task"]
    lines = [
        f"JBI Metrics — {report['name']} ({report['run_id']})",
        f"  Progress: {c['merged_tasks']}/{c['total_tasks']} merged | {c['total_dispatches']} dispatches | "
        f"{c['total_retries']} retries | {c['total_ci_submissions']} CI runs ({c['total_ci_failures']} failed) | "
        f"{c['total_issues_reported']} issues reported",
        f"  Footprint: {f['total_agent_hours']}h agent | {f['total_lease_hours']}h lease | "
        f"{f['total_ci_hours']}h CI wait | {f['total_lease_wait_hours']}h lease wait",
        f"  Per merged task (median / P90): attempts={pm['attempts_median']}/{pm['attempts_p90']} | "
        f"reviews={pm['review_rounds_median']}/{pm['review_rounds_p90']} | "
        f"issues={pm['issues_median']}/{pm['issues_p90']} | "
        f"lease={pm['lease_min_median']}m/{pm['lease_min_p90']}m",
        f"  Stage failures: {report['issues']['stage_failures']}",
        f"  Top issue categories: {report['issues']['by_category']}",
    ]
    if report["top_iteration_tasks"]:
        lines.append("  Highest-iteration tasks:")
        for row in report["top_iteration_tasks"][:8]:
            lines.append(
                f"    - {row['task']} ({row['status']}): attempts={row['attempts']} reviews={row['review_rounds']} "
                f"ci={row['ci_submissions']} issues={row['issues']} agent={row['agent_min']}m lease={row['lease_min']}m"
            )
    return "\n".join(lines)
