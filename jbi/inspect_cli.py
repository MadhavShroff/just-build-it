"""Pull-based inspection and task-control CLI affordances for JBI.

Lets any operator, Claude session, or AGY session inspect live run progress,
blockers, paused tasks, open requests, exhaustion/cascade state, and per-task
details, and pause/unpause/retry/skip tasks or answer requests directly via
the `jbi` CLI without push relays or hand-written JSON payloads.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from . import models as models_mod, tracking as tracking_mod


def _as_map(raw: Any) -> dict[str, dict]:
    if isinstance(raw, dict):
        return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    if isinstance(raw, list):
        return {str(item["id"]): item for item in raw if isinstance(item, dict) and item.get("id")}
    return {}


def _bar(done: int, total: int, width: int = 20) -> str:
    filled = round(width * done / total) if total else 0
    pct = round(100 * done / total) if total else 0
    return f"[{'#' * filled}{'-' * (width - filled)}] {done}/{total} ({pct}%)"


def pause_text(task: dict) -> str:
    """Who paused a task and why. The old value "user" names no person, so it never reads as the founder."""
    record = task.get("pause_record") or {}
    by = task.get("paused_by")
    if task.get("needs_input") or by == "needs-input":
        return str(task.get("hold") or "needs input from a person")
    if not by:
        return str(task.get("hold") or "")
    if by in ("run_pause", "hold"):
        return str(task.get("hold") or {"run_pause": "the whole run was paused"}.get(by, ""))
    sender = record.get("sender") or (by if by != "user" else None)
    who = f"sent by {sender}" if sender else "sender unknown (`user` does not mean the founder)"
    return who + (f" at {record['at']}" if record.get("at") else "") + f": {record.get('reason') or 'no reason given'}"


def _open_requests_for_tasks(state: dict, tasks: dict[str, dict]) -> list[dict]:
    """Strictly open requests on non-merged tasks, sorted by id."""
    requests = _as_map(state.get("requests"))
    out: list[dict] = []
    for rid in sorted(requests):
        req = requests[rid]
        if req.get("status") != "open":
            continue
        if req.get("answer"):
            continue
        tid = str(req.get("task") or "")
        if tid and tid in tasks and tasks[tid].get("status") == "merged":
            continue
        out.append({"id": rid, **req})
    return out


def _live_sessions_by_task(state: dict) -> dict[str, dict]:
    sessions = _as_map(state.get("sessions"))
    live: dict[str, dict] = {}
    for sid, sess in sessions.items():
        if sess.get("status") != "running":
            continue
        tid = str(sess.get("task") or "")
        if not tid and sid.startswith("s-"):
            parts = sid.split("-")
            if len(parts) >= 3:
                tid = f"{parts[1]}-{parts[2]}"
        if tid:
            live[tid] = {
                "id": sid,
                "role": sess.get("role") or (sid.split("-")[3] if len(sid.split("-")) >= 4 else ""),
                "provider": sess.get("provider"),
                "model": sess.get("model"),
                "started": sess.get("started"),
            }
    return live


def _cascade_snapshot(state: dict, info: dict | None = None) -> dict:
    cfg = state.get("config") or {}
    saved_cd = cfg.get("cooldowns") or {}
    cd = models_mod.ProviderCooldowns()
    cd.restore(saved_cd)
    for lane, secs in ((info or {}).get("cooldowns") or {}).items():
        if isinstance(secs, (int, float)) and secs > 0 and not cd.cooling(lane):
            cd.mark(str(lane), float(secs))
    cs = models_mod.cascade_status(state, cd, role="implement")
    cs_rev = models_mod.review_family_status(state, cd)
    return {
        "provider_cascade": cfg.get("provider_cascade") or [],
        "role_cascades": cfg.get("role_cascades") or {},
        "implement_ahead": cfg.get("implement_ahead") is not False,
        "active_model": (
            {"provider": cs.active.provider, "model": cs.active.model}
            if cs.active is not None else None
        ),
        "all_exhausted": cs.all_exhausted,
        "implement_active": (
            {"provider": cs.active.provider, "model": cs.active.model}
            if cs.active is not None else None
        ),
        "implement_exhausted": cs.configured and cs.all_exhausted,
        "review_active": (
            {"provider": cs_rev.active.provider, "model": cs_rev.active.model}
            if cs_rev.active is not None else None
        ),
        "review_exhausted": cs_rev.configured and cs_rev.all_exhausted,
        "rungs": cs.rungs,
        "review_rungs": cs_rev.rungs,
        "cooldowns": cd.snapshot(),
        "quota_pause": (state.get("run") or {}).get("quota_pause"),
    }


def build_summary(envelope: dict) -> dict:
    """Build a structured run summary from a `client.state()` response envelope."""
    state = envelope.get("state") or {}
    info = envelope.get("info") or {}
    run = state.get("run") or {}
    tasks = _as_map((state.get("plan") or {}).get("tasks"))
    live = _live_sessions_by_task(state)
    open_reqs = _open_requests_for_tasks(state, tasks)
    req_count: dict[str, int] = {}
    for r in open_reqs:
        tid = str(r.get("task") or "")
        if tid:
            req_count[tid] = req_count.get(tid, 0) + 1

    total = len(tasks)
    merged = sum(1 for t in tasks.values() if t.get("status") == "merged")
    nodes: dict[str, dict[str, int]] = {}
    for tid, t in sorted(tasks.items()):
        prefix = tid.split("-", 1)[0] if "-" in tid else tid
        rec = nodes.setdefault(prefix, {"merged": 0, "total": 0})
        rec["total"] += 1
        if t.get("status") == "merged":
            rec["merged"] += 1

    order = ["running", "verifying", "merging", "awaiting_review", "request", "waiting-model", "ready", "paused", "failed", "blocked", "skipped"]
    extra = sorted({str(t.get("status") or "unknown") for t in tasks.values()} - set(order) - {"merged"})
    by_status: dict[str, list[dict]] = {}
    for st in order + extra:
        entries = []
        for tid in sorted(k for k, v in tasks.items() if v.get("status") == st):
            t = tasks[tid]
            item: dict[str, Any] = {"id": tid, "attempts": int(t.get("attempts") or 0)}
            if tid in live:
                item["session"] = live[tid]
            if req_count.get(tid):
                item["open_requests"] = req_count[tid]
            if t.get("paused_by"):
                item["paused_by"] = t["paused_by"]
            if t.get("waiting_reason"):
                item["waiting_reason"] = t["waiting_reason"]
            if t.get("not_started"):
                item["not_started"] = t["not_started"]
            if t.get("lease_wait"):
                item["lease_wait"] = t["lease_wait"]
            if t.get("awaiting_review_commit"):
                item["awaiting_review_commit"] = t["awaiting_review_commit"]
            if t.get("awaiting_review_since"):
                item["awaiting_review_since"] = t["awaiting_review_since"]
            entries.append(item)
        if entries:
            by_status[st] = entries

    op_pause = run.get("operator_pause")
    is_op_paused = bool(isinstance(op_pause, dict) and op_pause.get("paused"))
    cfg = state.get("config") or {}
    return {
        "run_id": run.get("id"),
        "name": run.get("name"),
        "phase": run.get("phase"),
        "operator_pause": op_pause if is_op_paused else None,
        "max_sessions": cfg.get("max_sessions"),
        "rigor": cfg.get("rigor"),
        "url": (info or {}).get("url"),
        "run_dir": (info or {}).get("run_dir"),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "progress": {"merged": merged, "total": total, "percent": round(100 * merged / total) if total else 0},
        "nodes": nodes,
        "by_status": by_status,
        "open_requests": len(open_reqs),
        "cascade": _cascade_snapshot(state, info),
    }


def lease_wait_text(holders: dict[str, str]) -> str:
    """Name each file that a live task waits for, and the task that holds it."""
    return "waits for " + ", ".join(f"{path} ({holder} holds it)" for path, holder in holders.items())


def format_summary(data: dict) -> str:
    """Render `build_summary()` as a compact, human-readable status block."""
    prog = data["progress"]
    op_pause = data.get("operator_pause")
    badge = " [PAUSED]" if op_pause else ""
    lines = [
        f"JBI {data.get('name') or data.get('run_id') or 'run'} ({data.get('phase') or '?'}){badge}, {data['timestamp']}",
        f"Total  {_bar(prog['merged'], prog['total'], 20)}",
    ]
    nodes = data.get("nodes") or {}
    if len(nodes) > 1:
        for node in sorted(nodes):
            rec = nodes[node]
            lines.append(f"{node:<6} {_bar(rec['merged'], rec['total'], 10)}")

    labels = {
        "running": "Running",
        "verifying": "In review",
        "merging": "Merging",
        "awaiting_review": "Awaiting review",
        "request": "Waits on an answer",
        "waiting-model": "Waiting for model",
        "ready": "Ready",
        "paused": "Paused",
        "failed": "Failed",
        "blocked": "Blocked by dependency",
        "skipped": "Skipped",
    }
    for st, items in (data.get("by_status") or {}).items():
        parts = []
        for item in items:
            s = item["id"]
            sess = item.get("session")
            if sess:
                s += f" ({sess.get('role') or '?'}, {sess.get('model') or '?'})"
            if item.get("paused_by"):
                s += f" [paused_by={item['paused_by']}]"
            if item.get("open_requests"):
                s += f" [{item['open_requests']} open req]"
            if item.get("waiting_reason") and (st != "awaiting_review" or models_mod.REFUSED in item["waiting_reason"]):
                s += f" [{item['waiting_reason']}]"
            elif item.get("not_started") and st != "awaiting_review":
                s += f" [not started: {item['not_started']['reason']}]"
            if item.get("lease_wait"):
                s += f" [{lease_wait_text(item['lease_wait'])}]"
            parts.append(s)
        lines.append(f"{labels.get(st, st)} ({len(items)}): {', '.join(parts)}")

    cas = data.get("cascade") or {}
    rungs = cas.get("provider_cascade") or []
    role_cascades = cas.get("role_cascades") or {}
    if rungs or role_cascades:
        if rungs:
            r_str = ", ".join(
                f"{e['provider']}/{e['model']}" if e.get("model") else f"{e['provider']} (by tier)"
                for e in rungs
            )
        else:
            seen_entries: list[str] = []
            for entries in role_cascades.values():
                if not isinstance(entries, list):
                    continue
                for e in entries:
                    if isinstance(e, dict) and e.get("provider"):
                        label = f"{e['provider']}/{e['model']}" if e.get("model") else f"{e['provider']} (by tier)"
                        if label not in seen_entries:
                            seen_entries.append(label)
            r_str = ", ".join(seen_entries) or "role_cascades"
        impl_act = cas.get("implement_active")
        rev_act = cas.get("review_active")
        if cas.get("review_exhausted") and impl_act:
            impl_str = f"{impl_act['provider']}/{impl_act['model']}"
            lines.append(f"Cascade: {r_str}  [implement active: {impl_str}, review: cooling/awaiting]")
        elif cas.get("implement_exhausted") and rev_act:
            rev_str = f"{rev_act['provider']}/{rev_act['model']}"
            lines.append(f"Cascade: {r_str}  [implement: cooling, review active: {rev_str}]")
        else:
            active = cas.get("active_model")
            active_str = f"{active['provider']}/{active['model']}" if active else "NONE (all exhausted)"
            lines.append(f"Cascade: {r_str}  [active: {active_str}]")
    qp = cas.get("quota_pause")
    if isinstance(op_pause, dict) and op_pause.get("paused"):
        lines.append(f"OPERATOR PAUSE: paused since {op_pause.get('since') or '?'} (resume with: jbi resume all)")
    if isinstance(qp, dict) and qp.get("paused"):
        lines.append(f"QUOTA PAUSE: {qp.get('reason') or 'all cascade models exhausted'}")
    cooling = cas.get("cooldowns") or {}
    if cooling:
        c_parts = [
            f"{k} ({'retired' if v.get('retired') else str(v.get('remaining_s')) + 's'})"
            for k, v in sorted(cooling.items())
        ]
        lines.append(f"Cooling: {', '.join(c_parts)}")
    return "\n".join(lines)


def _lease_conflicts(tasks: dict[str, dict], fleet: dict | None,
                     additive: tuple[str, ...] = ()) -> list[dict]:
    if not isinstance(fleet, dict):
        return []
    live_leases = [
        row for row in (fleet.get("leases") or [])
        if isinstance(row, dict) and row.get("released_at") is None
    ]
    if not live_leases:
        return []
    out: list[dict] = []
    for tid in sorted(tasks):
        task = tasks[tid]
        if task.get("status") != "ready":
            continue
        owns = task.get("owns") or []
        if not owns:
            continue
        by_holder: dict[str, list[str]] = {}
        for lease in live_leases:
            holder = str(lease.get("task_id") or "")
            if not holder or holder == tid:
                continue
            held_paths = lease.get("owns") or lease.get("paths") or []
            for p in owns:
                for hp in held_paths:
                    if tracking_mod.paths_conflict(str(p), str(hp), additive):
                        by_holder.setdefault(holder, []).append(str(p))
                        break
        for holder, paths in sorted(by_holder.items()):
            out.append({"task": tid, "blocked_by": holder, "paths": sorted(set(paths))})
    return out


def build_blockers(envelope: dict, fleet: dict | None = None) -> dict:
    """Collect every active blocker in the run (requests, pauses, failures, exhaustion, leases)."""
    state = envelope.get("state") or {}
    info = envelope.get("info") or {}
    run = state.get("run") or {}
    tasks = _as_map((state.get("plan") or {}).get("tasks"))
    cas = _cascade_snapshot(state, info)

    open_requests = [
        {
            "id": r["id"],
            "task": r.get("task"),
            "title": r.get("title") or "",
            "options": r.get("options") or [],
            "body": str(r.get("body") or "")[:500],
            **({"details": str(r["details"])} if r.get("details") else {}),
        }
        for r in _open_requests_for_tasks(state, tasks)
    ]

    paused_tasks = []
    waiting_model_tasks = []
    awaiting_review_tasks = []
    failed_tasks = []
    for tid in sorted(tasks):
        t = tasks[tid]
        st = t.get("status")
        findings = t.get("findings") or []
        last_finding = str(findings[-1])[:300] if findings else ""
        if st == "paused":
            paused_tasks.append({
                "id": tid,
                "paused_by": t.get("paused_by"),
                "reason": pause_text(t),
                "stage": t.get("stage"),
                "attempts": int(t.get("attempts") or 0),
                "hold": t.get("hold"),
                "last_finding": last_finding,
            })
        elif st == "waiting-model":
            waiting_model_tasks.append({
                "id": tid,
                "waiting_reason": t.get("waiting_reason") or "",
                "resume_after": t.get("resume_after"),
                "attempts": int(t.get("attempts") or 0),
            })
        elif st == "awaiting_review":
            awaiting_review_tasks.append({
                "id": tid,
                "commit": t.get("awaiting_review_commit") or t.get("commit"),
                "since": t.get("awaiting_review_since"),
                "waiting_reason": t.get("waiting_reason") or "",
                "attempts": int(t.get("attempts") or 0),
            })
        elif st == "failed":
            failed_tasks.append({
                "id": tid,
                "stage": t.get("stage"),
                "attempts": int(t.get("attempts") or 0),
                "last_finding": last_finding,
            })

    repo = run.get("target") or run.get("repo") or info.get("repo")
    additive = tracking_mod.load_additive_paths(repo)
    leases = _lease_conflicts(tasks, fleet, additive=additive)
    qp = cas.get("quota_pause")
    qp_active = qp if (isinstance(qp, dict) and qp.get("paused")) else None
    exhausted_lanes = cas.get("cooldowns") or {}

    blocker_count = (
        (1 if qp_active else 0)
        + len(open_requests)
        + len(paused_tasks)
        + len(waiting_model_tasks)
        + len(awaiting_review_tasks)
        + len(failed_tasks)
        + len(leases)
    )
    return {
        "run_id": run.get("id"),
        "blocker_count": blocker_count,
        "quota_pause": qp_active,
        "exhausted_lanes": exhausted_lanes,
        "open_requests": open_requests,
        "paused_tasks": paused_tasks,
        "waiting_model_tasks": waiting_model_tasks,
        "awaiting_review_tasks": awaiting_review_tasks,
        "failed_tasks": failed_tasks,
        "lease_conflicts": leases,
    }


def format_blockers(data: dict) -> str:
    """Render `build_blockers()` cleanly for operators and coding sessions."""
    if data["blocker_count"] == 0 and not data.get("exhausted_lanes"):
        return "No active blockers."
    lines: list[str] = [f"Blockers ({data['blocker_count']}) for run {data.get('run_id') or '?'}:"]
    qp = data.get("quota_pause")
    if qp:
        lines.append(f"  [QUOTA PAUSE] {qp.get('reason') or 'all cascade models exhausted'}")
    if data.get("exhausted_lanes"):
        lines.append("  Cooling / exhausted lanes:")
        for lane, meta in sorted(data["exhausted_lanes"].items()):
            state = "retired" if meta.get("retired") else (f"resets {meta['reset_at']}" if meta.get("reset_at") else f"{meta.get('remaining_s')}s")
            reason = f" — {meta['reason']}" if meta.get("reason") else ""
            lines.append(f"    - {lane}: {state}{reason}")
        if data.get("awaiting_review_tasks"):
            lines.append(f"    Awaiting review ({len(data['awaiting_review_tasks'])}):")
            for t in data["awaiting_review_tasks"]:
                sha = str(t.get("commit") or "")[:10] or "-"
                since = f" since {t['since']}" if t.get("since") else ""
                lines.append(f"      - {t['id']}: commit={sha}{since}")
    elif data.get("awaiting_review_tasks"):
        lines.append("  Cooling / unavailable review lanes:")
        lines.append(f"    Awaiting review ({len(data['awaiting_review_tasks'])}):")
        for t in data["awaiting_review_tasks"]:
            sha = str(t.get("commit") or "")[:10] or "-"
            since = f" since {t['since']}" if t.get("since") else ""
            lines.append(f"      - {t['id']}: commit={sha}{since}")
    if data["open_requests"]:
        lines.append(f"  Open requests ({len(data['open_requests'])}):")
        for r in data["open_requests"]:
            opts = "/".join(r.get("options") or [])
            first_line = (r.get("body") or "").splitlines()[0][:140] if r.get("body") else ""
            lines.append(f"    - {r['id']} ({r.get('task') or '?'}): {r['title']} [{opts}]")
            if first_line:
                lines.append(f"      {first_line}")
    if data["paused_tasks"]:
        lines.append(f"  Paused tasks ({len(data['paused_tasks'])}):")
        for t in data["paused_tasks"]:
            extra = f" paused_by={t['paused_by']}" if t.get("paused_by") else ""
            lines.append(f"    - {t['id']}: stage={t.get('stage') or '-'} attempts={t['attempts']}{extra}")
            if t.get("reason"):
                lines.append(f"      reason: {t['reason'][:400]}")
            if t.get("last_finding"):
                lines.append(f"      {t['last_finding'][:160]}")
    if data["waiting_model_tasks"]:
        lines.append(f"  Waiting for model ({len(data['waiting_model_tasks'])}):")
        for t in data["waiting_model_tasks"]:
            lines.append(f"    - {t['id']}: {t.get('waiting_reason') or 'waiting'} (resume_after={t.get('resume_after') or 'start'})")
    if data["failed_tasks"]:
        lines.append(f"  Failed tasks ({len(data['failed_tasks'])}):")
        for t in data["failed_tasks"]:
            lines.append(f"    - {t['id']}: stage={t.get('stage') or '-'} attempts={t['attempts']}")
            if t.get("last_finding"):
                lines.append(f"      {t['last_finding'][:160]}")
    if data["lease_conflicts"]:
        lines.append(f"  Lease conflicts ({len(data['lease_conflicts'])}):")
        for c in data["lease_conflicts"]:
            lines.append(f"    - {c['task']} waits on {c['blocked_by']} ({', '.join(c['paths'][:4])})")
    return "\n".join(lines)


def _tail_latest_task_log(run_dir: Path | None, task_id: str, tail_lines: int) -> tuple[str | None, list[str]]:
    if run_dir is None or tail_lines <= 0:
        return None, []
    sess_dir = run_dir / "sessions"
    if not sess_dir.is_dir():
        return None, []
    logs = sorted(sess_dir.glob(f"s-{task_id}-*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not logs:
        return None, []
    latest = logs[0]
    try:
        lines = latest.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return str(latest), []
    return str(latest), lines[-tail_lines:]


def build_task_detail(envelope: dict, task_id: str, *, run_dir: Path | None = None, tail_lines: int = 15) -> dict | None:
    """Build a detailed inspection record for one task, or None if not found."""
    state = envelope.get("state") or {}
    tasks = _as_map((state.get("plan") or {}).get("tasks"))
    task = tasks.get(task_id)
    if task is None:
        return None
    live = _live_sessions_by_task(state).get(task_id)
    open_reqs = [r for r in _open_requests_for_tasks(state, tasks) if r.get("task") == task_id]
    deps = [{"id": d, "status": (tasks.get(d) or {}).get("status", "unknown")} for d in (task.get("deps") or [])]
    log_path, log_tail = _tail_latest_task_log(run_dir, task_id, tail_lines)
    return {
        "id": task_id,
        "title": task.get("title") or "",
        "status": task.get("status"),
        "wave": task.get("wave"),
        "stage": task.get("stage"),
        "resume_after": task.get("resume_after"),
        "attempts": int(task.get("attempts") or 0),
        "paused_by": task.get("paused_by"),
        "pause_reason": pause_text(task) if task.get("status") == "paused" else "",
        "waiting_reason": task.get("waiting_reason"),
        "lease_wait": task.get("lease_wait"),
        "awaiting_review_commit": task.get("awaiting_review_commit"),
        "awaiting_review_since": task.get("awaiting_review_since"),
        "branch": task.get("branch"),
        "commit": task.get("commit"),
        "deps": deps,
        "services": task.get("services") or [],
        "override": task.get("override") or {},
        "owns_count": len(task.get("owns") or []),
        "owns": list(task.get("owns") or []),
        "acceptance": task.get("acceptance") or "",
        "stages": task.get("stages") or {},
        "findings": list(task.get("findings") or [])[-10:],
        "live_session": live,
        "open_requests": [
            {"id": r["id"], "title": r.get("title") or "", "options": r.get("options") or [], "body": r.get("body") or "",
             **({"details": str(r["details"])} if r.get("details") else {})}
            for r in open_reqs
        ],
        "latest_log": log_path,
        "log_tail": log_tail,
    }


def format_task_detail(data: dict) -> str:
    """Render `build_task_detail()` for operators and coding sessions."""
    lines = [
        f"Task {data['id']}: {data['title']}",
        f"  Status: {data['status']}  Wave: {data.get('wave')}  Stage: {data.get('stage') or '-'}  Attempts: {data['attempts']}",
    ]
    if data.get("paused_by"):
        lines.append(f"  Paused by: {data['paused_by']}" + (f" ({data['pause_reason']})" if data.get("pause_reason") else ""))
    if data.get("waiting_reason"):
        lines.append(f"  Waiting: {data['waiting_reason']}")
    if data.get("lease_wait"):
        lines.append(f"  Lease: {lease_wait_text(data['lease_wait'])}")
    if data.get("awaiting_review_commit") or data.get("awaiting_review_since"):
        lines.append(
            f"  Awaiting review: commit={str(data.get('awaiting_review_commit') or '-')[:12]}"
            + (f" since {data['awaiting_review_since']}" if data.get("awaiting_review_since") else "")
        )
    if data.get("resume_after"):
        lines.append(f"  Resume after: {data['resume_after']}")
    if data.get("live_session"):
        s = data["live_session"]
        lines.append(f"  Live session: {s['id']} ({s.get('role')}, {s.get('provider')}/{s.get('model')})")
    if data.get("deps"):
        dep_str = ", ".join(f"{d['id']}={d['status']}" for d in data["deps"])
        lines.append(f"  Deps: {dep_str}")
    if data.get("services"):
        lines.append(f"  Services: {', '.join(data['services'])}")
    if data.get("override"):
        lines.append(f"  Override: {json.dumps(data['override'])}")
    lines.append(f"  Owns ({data['owns_count']}): {', '.join(data['owns'][:8])}{' ...' if data['owns_count'] > 8 else ''}")
    lines.append(f"  Acceptance: {data['acceptance']}")
    if data.get("stages"):
        lines.append("  Stages:")
        for name, st in data["stages"].items():
            if isinstance(st, dict):
                lines.append(f"    - {name}: {st.get('status')} ({st.get('model') or '-'})")
    if data.get("open_requests"):
        lines.append("  Open requests:")
        for r in data["open_requests"]:
            lines.append(f"    - {r['id']}: {r['title']} [{'/'.join(r.get('options') or [])}]")
            if r.get("body"):
                lines.append(f"      {str(r['body']).splitlines()[0][:200]}")
    if data.get("findings"):
        lines.append("  Recent findings:")
        for f in data["findings"][-5:]:
            lines.append(f"    {str(f)[:200]}")
    if data.get("log_tail"):
        lines.append(f"  Latest log ({Path(data['latest_log']).name if data.get('latest_log') else '?'}):")
        for ln in data["log_tail"]:
            lines.append(f"    {ln[:200]}")
    return "\n".join(lines)


def format_status_page(
    envelopes: list[tuple[Path | None, dict]],
    *,
    model_slots_snap: dict | None = None,
) -> str:
    """Render a human-readable status page for one or more running JBI instances."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    if not envelopes:
        return f"JBI Status ({now_str}): no running JBI instances found."

    summaries = [(rdir, env, build_summary(env)) for rdir, env in envelopes]
    paused_cnt = sum(1 for _, _, s in summaries if s.get("operator_pause"))
    total_merged = sum(s["progress"]["merged"] for _, _, s in summaries)
    total_tasks = sum(s["progress"]["total"] for _, _, s in summaries)
    lines: list[str] = []

    if len(summaries) > 1 or model_slots_snap:
        state_note = f"{paused_cnt} paused, {len(summaries) - paused_cnt} active" if paused_cnt else f"{len(summaries)} active"
        pct = round(100 * total_merged / total_tasks) if total_tasks else 0
        lines.append(
            f"JBI Status — {len(summaries)} instance(s) ({state_note}) · "
            f"Fleet {total_merged}/{total_tasks} ({pct}%) · {now_str}"
        )
        if isinstance(model_slots_snap, dict):
            slot_parts = []
            for k, v in sorted(model_slots_snap.items()):
                if not isinstance(v, dict):
                    continue
                cap = int(v.get("cap") or 0)
                held = int(v.get("held") or 0)
                if cap > 0 or held > 0:
                    holders = [str(h.get("task") or "?") for h in (v.get("holders") or []) if isinstance(h, dict)]
                    h_txt = f" [{', '.join(holders)}]" if holders else ""
                    slot_parts.append(f"{k} {held}/{cap}{h_txt}")
            if slot_parts:
                lines.append(f"Model slots: {' · '.join(slot_parts)}")
        lines.append("")

    for idx, (rdir, env, summ) in enumerate(summaries):
        if idx > 0:
            lines.append("")
        op_p = summ.get("operator_pause")
        qp = (summ.get("cascade") or {}).get("quota_pause")
        if op_p:
            state_badge = "PAUSED"
        elif isinstance(qp, dict) and qp.get("paused"):
            state_badge = "QUOTA-PAUSED"
        elif summ.get("phase") == "complete":
            state_badge = "COMPLETE"
        else:
            state_badge = "ACTIVE"
        name = summ.get("name") or summ.get("run_id") or (rdir.name if rdir else "run")
        rid = summ.get("run_id") or (rdir.name if rdir else "")
        title = f"{name} ({rid})" if rid and rid != name else str(name)
        meta_parts = [f"phase={summ.get('phase') or '?'}"]
        if summ.get("max_sessions") is not None:
            meta_parts.append(f"max_sessions={summ['max_sessions']}")
        if summ.get("rigor"):
            meta_parts.append(f"rigor={summ['rigor']}")
        url = summ.get("url") or ((env.get("info") or {}).get("url"))
        if url:
            meta_parts.append(f"url={url}")
        lines.append(f"=== {title} [{state_badge}] ({', '.join(meta_parts)}) ===")
        body_lines = format_summary(summ).splitlines()
        # Skip format_summary's first header line since we printed the richer section header above
        lines.extend("  " + bl for bl in body_lines[1:])

    return "\n".join(lines)
