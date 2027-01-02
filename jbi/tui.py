"""Live auto-updating terminal UI (`jbi watch`) for just-build-it.

Standard library only (ANSI + termios + select). Never uses curses, so narrow
mobile terminals (e.g. Termius on iPad) and tmux panes resize cleanly without
overflow errors. Supports `--once` for non-TTY captures and tests.
"""

from __future__ import annotations

import os
import re
import select
import shutil
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import inspect_cli

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - non-POSIX fallback
    termios = None  # type: ignore[assignment]
    tty = None      # type: ignore[assignment]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
REV = "\x1b[7m"
RED = "\x1b[31m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
BLUE = "\x1b[34m"
MAGENTA = "\x1b[35m"
CYAN = "\x1b[36m"

ALT_ON = "\x1b[?1049h\x1b[?25l"
ALT_OFF = "\x1b[?25h\x1b[?1049l"
HOME_CLEAR = "\x1b[H\x1b[2J"

STATUS_ORDER = (
    "running",
    "verifying",
    "merging",
    "awaiting_review",
    "request",
    "waiting-model",
    "failed",
    "paused",
    "ready",
    "blocked",
    "skipped",
    "merged",
)

STATUS_BADGE = {
    "running": ("RUN ", GREEN),
    "verifying": ("REV ", CYAN),
    "merging": ("MRG ", MAGENTA),
    "awaiting_review": ("AWRV", YELLOW),
    "request": ("REQ ", RED),
    "waiting-model": ("WAIT", YELLOW),
    "failed": ("FAIL", RED),
    "paused": ("PAUS", YELLOW),
    "ready": ("RDY ", BLUE),
    "blocked": ("BLK ", DIM),
    "skipped": ("SKIP", DIM),
    "merged": ("DONE", GREEN),
}


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def _clip(line: str, width: int) -> str:
    """Clip a line (preserving ANSI SGR escapes) to at most `width` visible columns."""
    if width <= 0:
        return ""
    if len(_strip_ansi(line)) <= width:
        return line
    out: list[str] = []
    vis = 0
    i = 0
    n = len(line)
    target = max(1, width - 1)
    while i < n and vis < target:
        if line[i] == "\x1b":
            m = ANSI_RE.match(line, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
        out.append(line[i])
        vis += 1
        i += 1
    out.append("…")
    if "\x1b[" in "".join(out):
        out.append(RESET)
    return "".join(out)


def _age_str(iso_ts: str | None) -> str:
    if not iso_ts:
        return "-"
    try:
        dt = datetime.fromisoformat(str(iso_ts).replace("Z", "+00:00"))
        secs = max(0, int((datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds()))
    except ValueError:
        return "-"
    if secs < 60:
        return f"{secs}s"
    if secs < 3600:
        return f"{secs // 60}m{secs % 60:02d}s"
    return f"{secs // 3600}h{(secs % 3600) // 60:02d}m"


def _latest_log_line(run_dir: Path | None, task_id: str) -> str:
    _, tail = inspect_cli._tail_latest_task_log(run_dir, task_id, 1)
    if not tail:
        return ""
    line = tail[-1].strip()
    if line.startswith("[jbi.lite]"):
        line = line[len("[jbi.lite]"):].strip()
    return line


def _ordered_tasks(tasks: dict[str, dict], *, show_merged: bool) -> list[dict]:
    rank = {st: idx for idx, st in enumerate(STATUS_ORDER)}
    rows = [
        {"id": tid, **doc}
        for tid, doc in tasks.items()
        if show_merged or doc.get("status") != "merged"
    ]
    rows.sort(key=lambda r: (rank.get(str(r.get("status") or ""), 99), r["id"]))
    return rows


class TuiState:
    def __init__(self) -> None:
        self.selected: int = 0
        self.inspect_task: str | None = None
        self.show_blockers: bool = True
        self.show_timeline: bool = True
        self.show_merged: bool = False
        self.error: str | None = None
        self.last_envelope: dict | None = None
        self.last_fleet: dict | None = None
        self.last_ok_at: float | None = None


def render_frame(
    envelope: dict | None,
    fleet: dict | None,
    ui: TuiState,
    *,
    width: int,
    height: int,
    interval: float,
    color: bool = True,
    run_dir: Path | None = None,
) -> str:
    """Render one complete terminal frame clipped cleanly to `(width, height)`."""
    def c(code: str, text: str) -> str:
        return f"{code}{text}{RESET}" if color else text

    lines: list[str] = []
    now_str = datetime.now().strftime("%H:%M:%S")

    if envelope is None:
        lines.append(c(BOLD + CYAN, f" JBI WATCH  ·  {now_str}  ·  refresh {interval:g}s "))
        lines.append("")
        lines.append(c(YELLOW, f"  Waiting for dashboard: {ui.error or 'connecting...'}"))
        lines.append("")
        lines.append(c(DIM, "  [r] refresh   [q] quit"))
        return "\n".join(_clip(ln, width) for ln in lines[:height])

    summary = inspect_cli.build_summary(envelope)
    state = envelope.get("state") or {}
    tasks = inspect_cli._as_map((state.get("plan") or {}).get("tasks"))
    live = inspect_cli._live_sessions_by_task(state)
    info_dir = (envelope.get("info") or {}).get("run_dir")
    resolved_dir = run_dir or (Path(info_dir) if info_dir else None)

    prog = summary["progress"]
    title = f" JBI WATCH · {summary.get('name') or summary.get('run_id') or 'run'} ({summary.get('phase') or '?'}) "
    right = f" {prog['merged']}/{prog['total']} ({prog['percent']}%) · {now_str} · {interval:g}s "
    pad = max(1, width - len(title) - len(right))
    lines.append(c(BOLD + REV, f"{title}{' ' * pad}{right}"))

    if ui.error:
        lines.append(c(YELLOW, f" ⚠ Reconnecting ({ui.error}) — showing last snapshot"))

    # Detail view for a selected task
    if ui.inspect_task:
        detail = inspect_cli.build_task_detail(
            envelope, ui.inspect_task, run_dir=resolved_dir, tail_lines=max(8, height - 18)
        )
        if detail is None:
            lines.append(c(RED, f"  Task {ui.inspect_task!r} no longer in plan."))
        else:
            for ln in inspect_cli.format_task_detail(detail).splitlines():
                lines.append(" " + ln)
        footer = " [Esc/b] back   [r] refresh   [q] quit "
        body_max = max(1, height - 1)
        clipped = [_clip(ln, width) for ln in lines[:body_max]]
        while len(clipped) < body_max:
            clipped.append("")
        clipped.append(_clip(c(DIM + REV, footer.ljust(width)), width))
        return "\n".join(clipped)

    # Progress bar + per-node summary
    bar_w = min(28, max(10, width - 35))
    lines.append(f" Progress {c(GREEN, inspect_cli._bar(prog['merged'], prog['total'], bar_w))}  Open reqs: {summary['open_requests']}")
    nodes = summary.get("nodes") or {}
    if len(nodes) > 1:
        node_bits = []
        for name in sorted(nodes):
            rec = nodes[name]
            tone = GREEN if rec["merged"] == rec["total"] else CYAN
            ratio = f"{rec['merged']}/{rec['total']}"
            node_bits.append(f"{c(BOLD, name)} {c(tone, ratio)}")
        lines.append(" Nodes    " + "  ".join(node_bits))

    # Cascade & quota pause
    cas = summary.get("cascade") or {}
    rungs = cas.get("rungs") or []
    if rungs:
        rung_bits = []
        active = cas.get("active_model")
        for r in rungs:
            label = f"{r['provider']}/{r['model']}"
            is_active = bool(active and active["provider"] == r["provider"] and active["model"] == r["model"])
            st = r.get("state")
            if is_active:
                rung_bits.append(c(GREEN + BOLD, f"● {label}"))
            elif st == "ready":
                rung_bits.append(c(CYAN, f"○ {label}"))
            elif st in ("exhausted", "cooling"):
                rem = f" {r.get('reset_at') or (str(r.get('remaining_s')) + 's')}"
                rung_bits.append(c(YELLOW, f"◌ {label}({rem.strip()})"))
            else:
                rung_bits.append(c(DIM, f"✕ {label}({st})"))
        lines.append(" Cascade  " + "  →  ".join(rung_bits))
    qp = cas.get("quota_pause")
    if isinstance(qp, dict) and qp.get("paused"):
        lines.append(c(RED + BOLD, f" ⏸ QUOTA PAUSE: {qp.get('reason') or 'all cascade models exhausted'}"))

    lines.append(c(DIM, "─" * max(1, width)))

    # Ordered task list
    ordered = _ordered_tasks(tasks, show_merged=ui.show_merged)
    if ordered:
        ui.selected = max(0, min(ui.selected, len(ordered) - 1))
    else:
        ui.selected = 0

    blockers = inspect_cli.build_blockers(envelope, fleet=fleet) if ui.show_blockers else None
    blocker_lines: list[str] = []
    if blockers is not None:
        if blockers["blocker_count"] > 0 or blockers.get("exhausted_lanes"):
            blocker_lines.append(c(YELLOW + BOLD, f" Blockers ({blockers['blocker_count']})"))
            for r in blockers["open_requests"][:4]:
                first = (r.get("body") or "").splitlines()[0][:80] if r.get("body") else ""
                blocker_lines.append(f"  {c(RED, 'REQ')} {r['id']} ({r.get('task')}): {r['title']}  {c(DIM, first)}")
            for t in blockers["paused_tasks"][:4]:
                blocker_lines.append(f"  {c(YELLOW, 'PAUS')} {t['id']} (by={t.get('paused_by') or '?'}, att={t['attempts']}) {c(DIM, (t.get('reason') or t.get('last_finding', ''))[:70])}")
            for t in blockers.get("awaiting_review_tasks", [])[:4]:
                blocker_lines.append(f"  {c(YELLOW, 'AWRV')} {t['id']}: commit={str(t.get('commit') or '-')[:10]}")
            for t in blockers["waiting_model_tasks"][:4]:
                blocker_lines.append(f"  {c(YELLOW, 'WAIT')} {t['id']}: {t.get('waiting_reason', '')}")
            for lc in blockers["lease_conflicts"][:3]:
                blocker_lines.append(f"  {c(CYAN, 'LEASE')} {lc['task']} waits on {lc['blocked_by']} ({', '.join(lc['paths'][:2])})")
            if blockers.get("exhausted_lanes"):
                lanes_txt = ", ".join(
                    f"{k} ({v.get('reset_at') or (str(v.get('remaining_s')) + 's')})"
                    for k, v in sorted(blockers["exhausted_lanes"].items())
                )
                blocker_lines.append(f"  {c(YELLOW, 'COOL')} {lanes_txt}")
        else:
            blocker_lines.append(c(GREEN, " Blockers: none"))

    timeline_lines: list[str] = []
    if ui.show_timeline:
        tl = (state.get("timeline") or [])[-5:]
        if tl:
            timeline_lines.append(c(DIM, "─" * max(1, width)))
            timeline_lines.append(c(BOLD, " Recent events"))
            for ev in reversed(tl):
                ts = str(ev.get("ts") or "")[11:19]
                kind = str(ev.get("kind") or "")[:8]
                txt = str(ev.get("text") or "").replace("\n", " ")
                timeline_lines.append(f"  {c(DIM, ts)} {c(CYAN, f'{kind:<8}')} {txt}")

    reserved = 1 + (len(blocker_lines) + 1 if blocker_lines else 0) + len(timeline_lines)
    task_budget = max(3, height - len(lines) - reserved - 1)

    header_label = f" Tasks ({len(ordered)} shown" + ("" if ui.show_merged else f", {prog['merged']} merged hidden") + ")"
    lines.append(c(BOLD, header_label))
    if not ordered:
        lines.append(c(GREEN, "  All tasks merged."))
    else:
        start_idx = max(0, ui.selected - task_budget + 1)
        window = ordered[start_idx:start_idx + task_budget]
        for offset, row in enumerate(window):
            idx = start_idx + offset
            tid = row["id"]
            st = str(row.get("status") or "?")
            badge, tone = STATUS_BADGE.get(st, (st[:4].upper().ljust(4), DIM))
            sess = live.get(tid)
            stage = (sess.get("role") if sess else None) or row.get("stage") or "-"
            model = (sess.get("model") if sess else None) or "-"
            age = _age_str(sess.get("started")) if sess else "-"
            att = int(row.get("attempts") or 0)
            note = ""
            if sess:
                note = _latest_log_line(resolved_dir, tid)
            elif row.get("waiting_reason"):
                note = str(row["waiting_reason"])
            elif row.get("paused_by"):
                note = f"paused_by={row['paused_by']} {inspect_cli.pause_text(row)}"[:120]
            pointer = c(CYAN + BOLD, "▸") if idx == ui.selected else " "
            tid_col = c(BOLD, f"{tid:<8}") if idx == ui.selected else f"{tid:<8}"
            line = (
                f" {pointer} {c(tone + BOLD, badge)} {tid_col} "
                f"{stage:<14} {model:<20} att={att:<2} {age:<6} {c(DIM, note)}"
            )
            lines.append(line)

    if blocker_lines:
        lines.append(c(DIM, "─" * max(1, width)))
        lines.extend(blocker_lines)
    if timeline_lines:
        lines.extend(timeline_lines)

    body_max = max(1, height - 1)
    clipped = [_clip(ln, width) for ln in lines[:body_max]]
    while len(clipped) < body_max:
        clipped.append("")
    footer = " [↑/↓ j/k] select  [Enter] inspect  [b] blockers  [t] timeline  [m] merged  [r] refresh  [q] quit "
    clipped.append(_clip(c(DIM + REV, footer.ljust(width)), width))
    return "\n".join(clipped)


def _read_key(fd: int, timeout: float) -> str | None:
    if timeout < 0:
        timeout = 0.0
    ready, _, _ = select.select([fd], [], [], timeout)
    if not ready:
        return None
    raw = os.read(fd, 8)
    if not raw:
        return None
    text = raw.decode("utf-8", errors="ignore")
    if text.startswith("\x1b[A"):
        return "UP"
    if text.startswith("\x1b[B"):
        return "DOWN"
    if text == "\x1b":
        return "ESC"
    return text[0]


def run_watch(
    client_factory: Callable[[], Any],
    *,
    run_dir: Path | None = None,
    interval: float = 2.0,
    once: bool = False,
    color: bool | None = None,
) -> int:
    """Run the auto-updating JBI TUI until quit (`q` / Ctrl+C) or one frame (`--once`)."""
    is_tty = sys.stdout.isatty() and sys.stdin.isatty()
    use_color = is_tty if color is None else bool(color)
    interval = max(0.5, float(interval))
    ui = TuiState()

    def refresh() -> None:
        try:
            client = client_factory()
            ui.last_envelope = client.state()
            try:
                ui.last_fleet = client.fleet()
            except Exception:
                ui.last_fleet = None
            ui.error = None
            ui.last_ok_at = time.monotonic()
        except Exception as exc:
            ui.error = f"{type(exc).__name__}: {exc}"

    refresh()
    size = shutil.get_terminal_size((120, 36))
    if once or not is_tty:
        print(render_frame(
            ui.last_envelope, ui.last_fleet, ui,
            width=size.columns, height=size.lines, interval=interval,
            color=use_color, run_dir=run_dir,
        ))
        return 0 if ui.last_envelope is not None else 1

    stop = False
    resized = False

    def _on_sigint(_sig, _frame) -> None:
        nonlocal stop
        stop = True

    def _on_winch(_sig, _frame) -> None:
        nonlocal resized
        resized = True

    prev_int = signal.signal(signal.SIGINT, _on_sigint)
    prev_term = signal.signal(signal.SIGTERM, _on_sigint)
    prev_winch = signal.signal(signal.SIGWINCH, _on_winch) if hasattr(signal, "SIGWINCH") else None
    fd = sys.stdin.fileno()
    old_tty = termios.tcgetattr(fd) if termios is not None else None
    try:
        if tty is not None and termios is not None:
            tty.setcbreak(fd)
        sys.stdout.write(ALT_ON)
        sys.stdout.flush()
        next_refresh = time.monotonic() + interval
        dirty = True
        while not stop:
            now_m = time.monotonic()
            if now_m >= next_refresh:
                refresh()
                next_refresh = time.monotonic() + interval
                dirty = True
            if resized:
                resized = False
                dirty = True
            if dirty:
                size = shutil.get_terminal_size((120, 36))
                frame = render_frame(
                    ui.last_envelope, ui.last_fleet, ui,
                    width=size.columns, height=size.lines, interval=interval,
                    color=use_color, run_dir=run_dir,
                )
                sys.stdout.write(HOME_CLEAR + frame)
                sys.stdout.flush()
                dirty = False
            wait = max(0.05, min(0.25, next_refresh - time.monotonic()))
            key = _read_key(fd, wait)
            if key is None:
                continue
            if key in ("q", "Q", "\x03"):
                break
            if key in ("r", "R"):
                refresh()
                next_refresh = time.monotonic() + interval
                dirty = True
            elif ui.inspect_task is not None:
                if key in ("ESC", "b", "B", "\x7f", "\x08"):
                    ui.inspect_task = None
                    dirty = True
            else:
                if key in ("DOWN", "j", "J"):
                    ui.selected += 1
                    dirty = True
                elif key in ("UP", "k", "K"):
                    ui.selected = max(0, ui.selected - 1)
                    dirty = True
                elif key in ("\r", "\n"):
                    if ui.last_envelope is not None:
                        tasks = inspect_cli._as_map((ui.last_envelope.get("state") or {}).get("plan", {}).get("tasks"))
                        ordered = _ordered_tasks(tasks, show_merged=ui.show_merged)
                        if ordered and 0 <= ui.selected < len(ordered):
                            ui.inspect_task = ordered[ui.selected]["id"]
                            dirty = True
                elif key in ("b", "B"):
                    ui.show_blockers = not ui.show_blockers
                    dirty = True
                elif key in ("t", "T"):
                    ui.show_timeline = not ui.show_timeline
                    dirty = True
                elif key in ("m", "M"):
                    ui.show_merged = not ui.show_merged
                    dirty = True
    finally:
        sys.stdout.write(ALT_OFF)
        sys.stdout.flush()
        if old_tty is not None and termios is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        if prev_winch is not None and hasattr(signal, "SIGWINCH"):
            signal.signal(signal.SIGWINCH, prev_winch)
    return 0
