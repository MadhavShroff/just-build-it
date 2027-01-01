"""The model catalog and model selection.

Selection is a pure function of the state document: the enabled accounts, the task's
effective profile, the role and the attempt count. The runtime and the planner both
call `select`, so they always agree on which model a stage uses.
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable

from . import policy_files, rigor

CATALOG_PATH = Path(__file__).parent / "data" / "models.json"
# The providers a stage can actually dispatch on: agents.command builds an argument
# list only for these. A provider that can name a model but start no agent is never a
# routing target, however healthy its account probe reads.
AGENT_PROVIDERS = ("agy", "glm", "claude", "codex", "openai-compatible")
# The order in which enabled providers are tried. The simulator is always last.
# agy is FIRST: founder order 2026-11-17 puts the DAG execution nodes on agy, and
# founder order 2026-11-13 puts no Claude model in any subagent. Claude is kept on
# the list because a run may name it explicitly; it is not the default.
# glm comes after the original order: it is never the default, but `usable` must list it so
# a cascade or a reviewer override that names it can run (2026-11-28).
PREFERENCE = ("agy", "codex", "claude", "openai-compatible", "glm", "simulator")
# The founder cascade, amended 2026-12-12: opus 5.5 first, then Gemini Neon.
# Gemini Carbon (gemini-4-carbon-*) is banned by founder rule 2026-12-12.
# No morph model is in it: morph answers 401, and nothing in jbi may depend on it.
FOUNDER_CASCADE = (
    {"provider": "claude", "model": "claude-opus-5-5"},
    {"provider": "agy", "model": "gemini-4-neon-high"},
)
# The reason of the mark that the start preflight sets on a model its provider does not list.
NOT_LISTED = "not in provider live model list"
REVIEW_FAMILY_ROLES: tuple[str, ...] = (
    "review",
    "security",
    "test-audit",
    "methodology-audit",
    "dry-run",
)


@dataclass(frozen=True)
class Choice:
    provider: str
    model: str
    tier: str


def _iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_NAMED_TZ_OFFSETS_MIN: dict[str, int] = {
    "UTC": 0,
    "GMT": 0,
    "Z": 0,
    "IST": 330,
    "EST": -300,
    "EDT": -240,
    "CST": -360,
    "CDT": -300,
    "MST": -420,
    "MDT": -360,
    "PST": -480,
    "PDT": -420,
}

_REL_DURATION_RE = re.compile(
    r"^\+?\s*(?:(?P<d>\d+(?:\.\d+)?)\s*d(?:ays?)?\s*)?"
    r"(?:(?P<h>\d+(?:\.\d+)?)\s*h(?:(?:ou)?rs?)?\s*)?"
    r"(?:(?P<m>\d+(?:\.\d+)?)\s*m(?:in(?:ute)?s?)?\s*)?"
    r"(?:(?P<s>\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?\s*)?$",
    re.I,
)


def parse_until_spec(spec: str, *, now_epoch: float | None = None) -> float:
    """Parse an operator resume time spec into a future Unix epoch timestamp (seconds).

    Accepts:
    - Relative durations: '25h', '+25h', '1d2h', '90m', '3600s'
    - ISO-8601 timestamps: '2026-12-24T11:00:00+05:30', '2026-12-24T05:30:00Z'
    - Date/day + clock + optional timezone:
      '2026-12-24 11:00 IST', 'tomorrow 11am IST', '11am IST tomorrow', '11:00 IST'
    """
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError("missing resume time specification")
    now_val = float(time.time() if now_epoch is None else now_epoch)

    # 1. Pure relative duration (e.g. '25h', '+1h30m', '90m')
    rel_m = _REL_DURATION_RE.match(raw)
    if rel_m and any(rel_m.group(k) is not None for k in ("d", "h", "m", "s")):
        total_s = (
            float(rel_m.group("d") or 0.0) * 86400.0
            + float(rel_m.group("h") or 0.0) * 3600.0
            + float(rel_m.group("m") or 0.0) * 60.0
            + float(rel_m.group("s") or 0.0)
        )
        if total_s <= 0:
            raise ValueError(f"duration must be positive: {spec!r}")
        return round(now_val + total_s, 3)

    # 2. Standard ISO-8601 (with 'Z' or +/-HH:MM or naive local)
    iso_cand = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) and " " not in raw[:-1] else raw
    try:
        dt = datetime.fromisoformat(iso_cand)
        if dt.tzinfo is None:
            local_tz = datetime.fromtimestamp(now_val).astimezone().tzinfo or timezone.utc
            dt = dt.replace(tzinfo=local_tz)
        ep = dt.timestamp()
        if ep <= now_val:
            raise ValueError(f"scheduled resume time {spec!r} is in the past")
        return round(ep, 3)
    except ValueError as exc:
        if "in the past" in str(exc):
            raise

    # 3. Natural day/date + time + optional timezone (e.g. 'tomorrow 11am IST', '2026-12-24 11:00 IST')
    work = re.sub(r"\bat\b", " ", raw, flags=re.I)
    work = re.sub(r"\s+", " ", work).strip()

    tz_obj = datetime.fromtimestamp(now_val).astimezone().tzinfo or timezone.utc
    tz_match = re.search(r"(?:\b(UTC|GMT|IST|EST|EDT|CST|CDT|MST|MDT|PST|PDT)\b|([+-]\d{2}):?(\d{2}))\s*$", work, re.I)
    if not tz_match:
        # Also allow timezone token before trailing 'tomorrow'/'today' (e.g. '11am IST tomorrow')
        tz_match = re.search(r"\b(UTC|GMT|IST|EST|EDT|CST|CDT|MST|MDT|PST|PDT)\b", work, re.I)
    if tz_match:
        if tz_match.group(1):
            mins = _NAMED_TZ_OFFSETS_MIN[tz_match.group(1).upper()]
            tz_obj = timezone(timedelta(minutes=mins))
        else:
            hh_off = int(tz_match.group(2))
            mm_off = int(tz_match.group(3))
            sign = -1 if hh_off < 0 or str(tz_match.group(2)).startswith("-") else 1
            tz_obj = timezone(timedelta(minutes=sign * (abs(hh_off) * 60 + mm_off)))
        work = (work[:tz_match.start()] + " " + work[tz_match.end():]).strip()

    day_offset: int | None = None
    explicit_date: tuple[int, int, int] | None = None
    date_m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", work)
    if date_m:
        explicit_date = (int(date_m.group(1)), int(date_m.group(2)), int(date_m.group(3)))
        work = (work[:date_m.start()] + " " + work[date_m.end():]).strip()
    elif re.search(r"\btomorrow\b", work, re.I):
        day_offset = 1
        work = re.sub(r"\btomorrow\b", " ", work, flags=re.I).strip()
    elif re.search(r"\btoday\b", work, re.I):
        day_offset = 0
        work = re.sub(r"\btoday\b", " ", work, flags=re.I).strip()

    time_m = re.fullmatch(
        r"\s*(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*(am|pm)?\s*",
        work,
        re.I,
    )
    if not time_m:
        raise ValueError(
            f"cannot parse resume time {spec!r}; use ISO-8601 (e.g. '2026-12-24T11:00:00+05:30'), "
            "'2026-12-24 11:00 IST', 'tomorrow 11am IST', or a duration like '25h'"
        )
    hour = int(time_m.group(1))
    minute = int(time_m.group(2) or 0)
    second = int(time_m.group(3) or 0)
    ampm = (time_m.group(4) or "").lower()
    if ampm:
        if hour < 1 or hour > 12:
            raise ValueError(f"invalid 12-hour clock hour in {spec!r}")
        if ampm == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
    elif hour > 23:
        raise ValueError(f"invalid 24-hour clock hour in {spec!r}")
    if minute > 59 or second > 59:
        raise ValueError(f"invalid minute/second in {spec!r}")

    now_in_tz = datetime.fromtimestamp(now_val, tz=tz_obj)
    if explicit_date is not None:
        target_dt = datetime(explicit_date[0], explicit_date[1], explicit_date[2], hour, minute, second, tzinfo=tz_obj)
    else:
        base_date = now_in_tz.date() + timedelta(days=(day_offset or 0))
        target_dt = datetime(base_date.year, base_date.month, base_date.day, hour, minute, second, tzinfo=tz_obj)
        if day_offset is None and target_dt.timestamp() <= now_val:
            next_date = base_date + timedelta(days=1)
            target_dt = datetime(next_date.year, next_date.month, next_date.day, hour, minute, second, tzinfo=tz_obj)

    ep = target_dt.timestamp()
    if ep <= now_val:
        raise ValueError(f"scheduled resume time {spec!r} is in the past")
    return round(ep, 3)


def normalize_pause_target(raw: str) -> tuple[str, str]:
    """Normalize a provider or model target string into `(cooldown_key, scope)`."""
    val = str(raw or "").strip().lower()
    if not val:
        raise ValueError("missing provider or model target")
    known_providers = set(AGENT_PROVIDERS) | {"simulator"}
    if val in known_providers:
        return val, "provider"
    if "/" in val:
        prov, mod = val.split("/", 1)
        prov, mod = prov.strip(), mod.strip()
        if prov not in known_providers or not mod:
            raise ValueError(f"unknown provider in target {raw!r}; expected one of {sorted(known_providers)}")
        return f"{prov}/{mod}", "lane"
    if val.startswith("gemini-"):
        return f"agy/{val}", "lane"
    if val.startswith("anthropic-"):
        return f"glm/{val}", "lane"
    if val.startswith("claude-"):
        return f"claude/{val}", "lane"
    raise ValueError(f"unknown provider or model target {raw!r}")


@dataclass(frozen=True)
class CascadeStatus:
    """Snapshot of the run's provider_cascade availability and refresh schedule."""
    configured: bool
    active: Choice | None
    all_exhausted: bool
    earliest_reset_s: float | None = None
    earliest_reset_epoch: float | None = None
    rungs: list[dict] = field(default_factory=list)


REFUSED_STEPS_S: tuple[float, ...] = (1800.0, 3600.0, 7200.0, 14400.0)   # one wait for each refusal in a row
REFUSED_ASK_S = 14400.0          # ask a person when each lane stays refused for longer than this
REFUSED_IDLE_S = 3600.0          # a lane that nothing tried for this long after its wait starts at the first step again
REFUSED = "the provider does not know the model"


class ProviderCooldowns:
    """Thread-safe per-provider and per-lane cooldown/exhaustion tracker."""

    CIRCUIT_WINDOW_S: float = 600.0
    CIRCUIT_THRESHOLD: int = 3
    CIRCUIT_COOLDOWNS: tuple[float, ...] = (300.0, 900.0, 3600.0)

    def __init__(self, clock=time.monotonic, wall_clock=time.time) -> None:
        self._clock = clock
        self._wall_clock = wall_clock
        self._lock = threading.Lock()
        self._until: dict[str, float] = {}
        self._meta: dict[str, dict] = {}
        self._expired_reprobes: set[str] = set()
        self._fail_timestamps: dict[str, list[float]] = {}
        self._trip_count: dict[str, int] = {}
        self._refused: dict[str, dict] = {}         # lane -> refusals in a row, the first time and the end of the wait

    def refuse(self, lane: str) -> float:
        """Cool `lane`, because its provider does not know the model. Returns the seconds of the wait.

        The provider can serve the model again some minutes later (2026-12-09), so the wait always ends. Sessions
        that the provider refuses during one wait count as one refusal."""
        with self._lock:
            now = self._wall_clock()
            rec = self._refused_unlocked(now).get(lane)
            if rec is None or now >= rec["until"]:
                count = rec["count"] + 1 if rec else 1
                rec = {"count": count, "since": rec["since"] if rec else now,
                       "until": now + REFUSED_STEPS_S[min(count, len(REFUSED_STEPS_S)) - 1]}
                self._refused[lane] = rec
            wait = rec["until"] - now
        self.mark(lane, wait, reason=f"{REFUSED} ({rec['count']} in a row)", scope="lane")
        return wait

    def _refused_unlocked(self, now: float) -> dict[str, dict]:
        return {lane: rec for lane, rec in self._refused.items() if now <= rec["until"] + REFUSED_IDLE_S}

    def refused(self) -> dict[str, dict]:
        """Each lane that its provider refused and that passed no session since: `count`, `since` and `until`."""
        with self._lock:
            return {lane: dict(rec) for lane, rec in sorted(self._refused_unlocked(self._wall_clock()).items())}

    def restore_refused(self, saved: object) -> None:
        """Restore the refusals of an earlier process. `restore` brings the waits back."""
        with self._lock:
            for lane, rec in (saved.items() if isinstance(saved, dict) else ()):
                if isinstance(rec, dict) and all(
                        isinstance(rec.get(k), (int, float)) for k in ("count", "since", "until")):
                    self._refused[lane] = {"count": int(rec["count"]), "since": float(rec["since"]),
                                           "until": float(rec["until"])}

    def record_failure(self, provider: str, model: str, reason: str = "") -> float | None:
        """Record a non-passing verdict on `(provider, model)` within a 10-minute window.

        After 3 consecutive failures on a lane, places that lane on exponential cooldown
        (300s -> 900s -> 3600s) and returns the cooldown duration in seconds.
        """
        if not provider or provider == "simulator":
            return None
        lane = f"{provider}/{model}" if model else provider
        cooldown_s: float | None = None
        with self._lock:
            now = self._clock()
            recent = [t for t in self._fail_timestamps.get(lane, ()) if (now - t) <= self.CIRCUIT_WINDOW_S]
            recent.append(now)
            if len(recent) >= self.CIRCUIT_THRESHOLD:
                trips = self._trip_count.get(lane, 0)
                cooldown_s = self.CIRCUIT_COOLDOWNS[min(trips, len(self.CIRCUIT_COOLDOWNS) - 1)]
                self._trip_count[lane] = trips + 1
                self._fail_timestamps[lane] = []
            else:
                self._fail_timestamps[lane] = recent
        if cooldown_s is not None:
            self.mark(
                lane,
                cooldown_s,
                exhausted=False,
                reason=reason or "consecutive failures",
                scope="lane",
            )
        return cooldown_s

    def record_success(self, provider: str, model: str) -> None:
        """Reset consecutive-failure circuit-breaker state for `(provider, model)`."""
        if not provider:
            return
        lane = f"{provider}/{model}" if model else provider
        with self._lock:
            self._fail_timestamps.pop(lane, None)
            self._trip_count.pop(lane, None)
            rec, meta = self._refused.pop(lane, None), self._meta.get(lane) or {}
            epoch = meta.get("until_epoch")
            # End only the wait of the refusal. An operator pause or a longer limit on the lane stays.
            if rec and not meta.get("scheduled") and isinstance(epoch, (int, float)) and epoch <= rec["until"] + 1:
                self._until.pop(lane, None)
                self._meta.pop(lane, None)

    def mark(
        self,
        provider: str,
        seconds: float,
        *,
        exhausted: bool = False,
        reason: str = "",
        scope: str = "lane",
        reprobe: bool = False,
        scheduled: bool = False,
        overwrite: bool = False,
        exact_until_epoch: float | None = None,
    ) -> None:
        if seconds <= 0:
            return
        with self._lock:
            now_mono = self._clock()
            now_wall = self._wall_clock()
            new_until = math.inf if math.isinf(seconds) else (now_mono + seconds)
            prev_until = self._until.get(provider, 0.0)
            prev_meta = self._meta.get(provider) or {}
            if overwrite:
                self._until[provider] = new_until
            else:
                self._until[provider] = max(prev_until, new_until)
            if math.isinf(seconds) or math.isinf(self._until[provider]):
                until_epoch = None
            elif exact_until_epoch is not None and overwrite:
                until_epoch = float(exact_until_epoch)
            else:
                cand_epoch = float(exact_until_epoch) if exact_until_epoch is not None else (now_wall + seconds)
                prev_epoch = prev_meta.get("until_epoch")
                until_epoch = (
                    cand_epoch
                    if overwrite or not isinstance(prev_epoch, (int, float))
                    else max(prev_epoch, cand_epoch)
                )
            self._meta[provider] = {
                "until_epoch": until_epoch,
                "exhausted": bool(exhausted if overwrite else (exhausted or prev_meta.get("exhausted", False))),
                "reason": str(reason if (overwrite and reason) else (reason or prev_meta.get("reason") or "")),
                "scope": str(scope if overwrite else (scope or prev_meta.get("scope") or "lane")),
                "reprobe": bool(reprobe if overwrite else (reprobe or prev_meta.get("reprobe", False))),
                "scheduled": bool(scheduled if overwrite else (scheduled or prev_meta.get("scheduled", False))),
            }

    def schedule_pause(
        self,
        target: str,
        until_epoch: float,
        *,
        reason: str = "",
        scope: str | None = None,
    ) -> dict:
        """Schedule an operator-controlled pause on `target` until exact wall-clock `until_epoch`."""
        norm_target, inferred_scope = normalize_pause_target(target)
        use_scope = scope or inferred_scope
        now_wall = self._wall_clock()
        rem_s = float(until_epoch) - now_wall
        if rem_s <= 0:
            raise ValueError(f"scheduled resume time {_iso_utc(until_epoch)} is in the past")
        use_reason = reason or f"scheduled operator pause until {_iso_utc(until_epoch)}"
        self.mark(
            norm_target,
            rem_s,
            exhausted=True,
            reason=use_reason,
            scope=use_scope,
            reprobe=False,
            scheduled=True,
            overwrite=True,
            exact_until_epoch=float(until_epoch),
        )
        return self.snapshot().get(norm_target) or {
            "until_epoch": round(float(until_epoch), 3),
            "reset_at": _iso_utc(float(until_epoch)),
            "scheduled": True,
            "scope": use_scope,
            "reason": use_reason,
        }

    def resume_target(self, target: str) -> list[str]:
        """Clear scheduled and transient cooldowns for `target` (and `target/*` when a provider)."""
        norm_target, scope = normalize_pause_target(target)
        with self._lock:
            keys = set(self._until) | set(self._meta) | set(self._refused)
            to_clear = [
                k for k in sorted(keys)
                if k == norm_target or (scope == "provider" and k.startswith(f"{norm_target}/"))
            ]
        if to_clear:
            self.clear(to_clear, include_scheduled=True)
        return to_clear

    def _is_expired_unlocked(self, provider: str, now_mono: float | None = None, now_wall: float | None = None) -> bool:
        until = self._until.get(provider, 0.0)
        mono = self._clock() if now_mono is None else now_mono
        if until <= mono:
            return True
        if math.isinf(until):
            return False
        meta = self._meta.get(provider) or {}
        if meta.get("scheduled"):
            ep = meta.get("until_epoch")
            if isinstance(ep, (int, float)) and not isinstance(ep, bool):
                wall = self._wall_clock() if now_wall is None else now_wall
                if wall >= float(ep):
                    return True
        return False

    def cooling(self, provider: str) -> bool:
        with self._lock:
            if self._is_expired_unlocked(provider):
                self._until.pop(provider, None)
                meta = self._meta.pop(provider, None)
                if isinstance(meta, dict) and meta.get("reprobe"):
                    self._expired_reprobes.add(provider)
                return False
            return True

    def remaining(self, provider: str) -> float:
        with self._lock:
            until = self._until.get(provider, 0.0)
            if math.isinf(until):
                return math.inf
            if self._is_expired_unlocked(provider):
                return 0.0
            meta = self._meta.get(provider) or {}
            if meta.get("scheduled") and isinstance(meta.get("until_epoch"), (int, float)):
                return max(0.0, float(meta["until_epoch"]) - self._wall_clock())
            return max(0.0, until - self._clock())

    def until_epoch(self, provider: str) -> float | None:
        with self._lock:
            until = self._until.get(provider, 0.0)
            if math.isinf(until) or self._is_expired_unlocked(provider):
                return None
            meta = self._meta.get(provider) or {}
            ep = meta.get("until_epoch")
            if isinstance(ep, (int, float)):
                return float(ep)
            return self._wall_clock() + max(0.0, until - self._clock())

    def prune(self) -> list[str]:
        """Remove expired cooldowns and return the sorted list of expired keys."""
        with self._lock:
            now_mono = self._clock()
            now_wall = self._wall_clock()
            expired = sorted(
                lane for lane in list(self._until)
                if self._is_expired_unlocked(lane, now_mono=now_mono, now_wall=now_wall)
            )
            for lane in expired:
                self._until.pop(lane, None)
                meta = self._meta.pop(lane, None)
                if isinstance(meta, dict) and meta.get("reprobe"):
                    self._expired_reprobes.add(lane)
            return expired

    def pop_expired_reprobes(self) -> list[str]:
        """Pop and return sorted provider/lane keys whose re-probe cooldown expired."""
        with self._lock:
            out = sorted(self._expired_reprobes)
            self._expired_reprobes.clear()
            return out

    def lanes(self) -> dict[str, float]:
        """Every lane still cooling, with its remaining seconds. Never raises."""
        with self._lock:
            now_mono = self._clock()
            now_wall = self._wall_clock()
            out: dict[str, float] = {}
            for lane, until in self._until.items():
                if self._is_expired_unlocked(lane, now_mono=now_mono, now_wall=now_wall):
                    continue
                if math.isinf(until):
                    out[lane] = math.inf
                else:
                    meta = self._meta.get(lane) or {}
                    if meta.get("scheduled") and isinstance(meta.get("until_epoch"), (int, float)):
                        out[lane] = round(max(0.0, float(meta["until_epoch"]) - now_wall), 1)
                    else:
                        out[lane] = round(max(0.0, until - now_mono), 1)
            return out

    def snapshot(self) -> dict[str, dict]:
        """Serializable snapshot of all active cooldowns/exhaustions for store persistence."""
        with self._lock:
            now_mono = self._clock()
            now_wall = self._wall_clock()
            out: dict[str, dict] = {}
            for lane in sorted(self._until):
                until = self._until[lane]
                if self._is_expired_unlocked(lane, now_mono=now_mono, now_wall=now_wall):
                    continue
                meta = self._meta.get(lane) or {}
                is_sched = bool(meta.get("scheduled", False))
                if math.isinf(until):
                    out[lane] = {
                        "remaining_s": None,
                        "until_epoch": None,
                        "reset_at": None,
                        "exhausted": bool(meta.get("exhausted", False)),
                        "retired": True,
                        "scheduled": is_sched,
                        "reason": str(meta.get("reason") or ""),
                        "scope": str(meta.get("scope") or "lane"),
                        "reprobe": bool(meta.get("reprobe", False)),
                    }
                else:
                    ep = meta.get("until_epoch")
                    rem = (
                        max(0.0, float(ep) - now_wall)
                        if (is_sched and isinstance(ep, (int, float)))
                        else max(0.0, until - now_mono)
                    )
                    epoch = float(ep) if isinstance(ep, (int, float)) else (now_wall + rem)
                    out[lane] = {
                        "remaining_s": round(rem, 1),
                        "until_epoch": round(epoch, 3),
                        "reset_at": _iso_utc(epoch),
                        "exhausted": bool(meta.get("exhausted", False)),
                        "retired": False,
                        "scheduled": is_sched,
                        "reason": str(meta.get("reason") or ""),
                        "scope": str(meta.get("scope") or "lane"),
                        "reprobe": bool(meta.get("reprobe", False)),
                    }
            return out

    def restore(self, saved: dict | None) -> int:
        """Restore unexpired cooldowns from a persisted snapshot. Returns count restored."""
        if not isinstance(saved, dict):
            return 0
        count = 0
        now_wall = self._wall_clock()
        for lane, entry in saved.items():
            if not isinstance(lane, str) or not lane or not isinstance(entry, dict):
                continue
            is_sched = bool(entry.get("scheduled", False))
            if entry.get("retired"):
                if "anthropic-local-" in lane and entry.get("reason") == NOT_LISTED:
                    continue
                self.mark(
                    lane, math.inf,
                    exhausted=bool(entry.get("exhausted", False)),
                    reason=str(entry.get("reason") or ""),
                    scope=str(entry.get("scope") or "lane"),
                    reprobe=bool(entry.get("reprobe", False)),
                    scheduled=is_sched,
                )
                count += 1
                continue
            ep = entry.get("until_epoch")
            if not isinstance(ep, (int, float)) or isinstance(ep, bool):
                continue
            remaining = float(ep) - now_wall
            if remaining <= 0:
                if entry.get("reprobe"):
                    with self._lock:
                        self._expired_reprobes.add(lane)
                continue
            self.mark(
                lane, remaining,
                exhausted=bool(entry.get("exhausted", False)),
                reason=str(entry.get("reason") or ""),
                scope=str(entry.get("scope") or "lane"),
                reprobe=bool(entry.get("reprobe", False)),
                scheduled=is_sched,
                overwrite=is_sched,
                exact_until_epoch=float(ep),
            )
            count += 1
        return count

    def clear(self, lanes: Iterable[str] | None = None, *, include_scheduled: bool = False) -> None:
        """Clear cooldowns for the named lanes, or all lanes when lanes is None.

        Operator-scheduled pauses (`scheduled=True`) stay intact across cascade switches
        and task retries unless `include_scheduled=True` is passed explicitly.
        """
        with self._lock:
            if lanes is None:
                if include_scheduled:
                    self._until.clear()
                    self._meta.clear()
                    self._expired_reprobes.clear()
                    self._fail_timestamps.clear()
                    self._trip_count.clear()
                    self._refused.clear()
                    return
                targets = [
                    k for k in list(self._until)
                    if not (self._meta.get(k) or {}).get("scheduled")
                ]
            else:
                targets = [
                    lane for lane in lanes
                    if include_scheduled or not (self._meta.get(lane) or {}).get("scheduled")
                ]
            for lane in targets:
                self._until.pop(lane, None)
                self._meta.pop(lane, None)
                self._expired_reprobes.discard(lane)
                self._fail_timestamps.pop(lane, None)
                self._trip_count.pop(lane, None)
                self._refused.pop(lane, None)


class ProviderPool:
    """Weighted multi-provider round-robin pool (provider retry helper).

    Entries are `(provider, model_or_none)` tuples. Repeating an entry creates a weighted
    ratio (for example, 2:1 agy:claude). Rate-limited providers are skipped while cooling.
    """

    def __init__(self, entries: Iterable[tuple[str, str | None]] = ()) -> None:
        self._entries = [(str(p), str(m) if m else None) for p, m in entries if p]
        self._lock = threading.Lock()
        self._cursor = 0

    def __bool__(self) -> bool:
        return bool(self._entries)

    def next(self, usable_providers: Iterable[str], tier: str, *,
             cooldowns: ProviderCooldowns | None = None) -> Choice | None:
        allowed = set(usable_providers)
        if not self._entries or not allowed:
            return None
        with self._lock:
            n = len(self._entries)
            for offset in range(n):
                idx = (self._cursor + offset) % n
                provider, model = self._entries[idx]
                if provider not in allowed:
                    continue
                if cooldowns is not None and cooldowns.cooling(provider):
                    continue
                self._cursor = (idx + 1) % n
                resolved = model or catalog()["providers"][provider]["models"][tier]
                return _choice(provider, resolved, tier)
            # Every pooled provider is cooling: fall back to the least-cooled usable one.
            usable_entries = [(i, p, m) for i, (p, m) in enumerate(self._entries) if p in allowed]
            if not usable_entries:
                return None
            idx, provider, model = min(
                usable_entries,
                key=lambda item: cooldowns.remaining(item[1]) if cooldowns else 0.0,
            )
            self._cursor = (idx + 1) % n
            resolved = model or catalog()["providers"][provider]["models"][tier]
            return _choice(provider, resolved, tier)


def _parse_catalog(text: str) -> dict:
    doc = json.loads(text)
    if not isinstance(doc, dict) or not isinstance(doc.get("providers"), dict):
        raise ValueError("models.json must contain a JSON object with a 'providers' map")
    return doc


def catalog(*, warn: Callable[[str], None] | None = None) -> dict:
    """Read `jbi/data/models.json`, reloading on mtime or size change and keeping the last valid catalog."""
    return policy_files.DEFAULT.load(
        CATALOG_PATH,
        _parse_catalog,
        lambda: {"tiers": {}, "providers": {}, "reviewers": {}},
        key="models-catalog",
        warn=warn,
    )


catalog.cache_clear = lambda: policy_files.DEFAULT.clear(CATALOG_PATH)  # type: ignore[attr-defined]


def reviewer_overrides() -> dict[str, tuple[str, str]]:
    """The catalog's `reviewers` map: stage name -> (provider, model).

    The parallel review step names one model per reviewer stage here, so four
    reviewers read four ways instead of four identical ways. A stage the map does
    not name runs the routing default and may read as a duplicate."""
    raw = catalog().get("reviewers") or {}
    out: dict[str, tuple[str, str]] = {}
    for name, want in raw.items():
        if isinstance(want, dict) and want.get("provider") and want.get("model"):
            out[str(name)] = (str(want["provider"]).strip().lower(), str(want["model"]))
    return out


def usable(state: dict) -> list[str]:
    """Enabled providers whose last probe did not fail, in preference order."""
    accounts = state.get("accounts", {})
    names = [p for p in PREFERENCE
             if accounts.get(p, {}).get("enabled") and accounts[p].get("status") not in ("failed", "missing")]
    return names or ["simulator"]


def _cascade_usable(state: dict) -> list[str]:
    """Providers usable inside an explicit cascade or preference list (includes simulator when enabled)."""
    up = [name for name in usable(state) if name in AGENT_PROVIDERS]
    sim = (state.get("accounts") or {}).get("simulator") or {}
    if sim.get("enabled") and sim.get("status") not in ("failed", "missing") and "simulator" not in up:
        up.append("simulator")
    return up


def _choice(provider: str, model: str, tier: str) -> Choice:
    return Choice(provider, model, tier)


def _resolved_model(provider: str, model: str | None, tier: str) -> str:
    if model:
        return str(model)
    return str(catalog()["providers"][provider]["models"][tier])


def cascade_for_role(
    state: dict,
    role: str = "implement",
    *,
    stage: str | None = None,
) -> list[dict] | None:
    """Resolve the explicit cascade for `role`/`stage`, falling back to `provider_cascade`.

    Review-family roles (`review`, `security`, `test-audit`, `methodology-audit`,
    `dry-run`) never fall back to the `implement` role cascade, and `implement`
    never consults review-family role cascades.
    """
    cfg = state.get("config") or {}
    rc_raw = cfg.get("role_cascades")
    role_cascades = rc_raw if isinstance(rc_raw, dict) else {}
    if stage:
        stage_key = str(stage).strip().lower()
        cand = role_cascades.get(stage_key)
        if isinstance(cand, list) and cand:
            return cand
    role_key = str(role or "implement").strip().lower()
    cand = role_cascades.get(role_key)
    if isinstance(cand, list) and cand:
        return cand
    if role_key in ("test-audit", "methodology-audit", "dry-run"):
        rev_cand = role_cascades.get("review")
        if isinstance(rev_cand, list) and rev_cand:
            return rev_cand
    default_cascade = cfg.get("provider_cascade")
    if isinstance(default_cascade, list) and default_cascade:
        return default_cascade
    if role_key in REVIEW_FAMILY_ROLES or role_key == "verify":
        rev_cand = role_cascades.get("review")
        if isinstance(rev_cand, list) and rev_cand:
            return rev_cand
    return None


def cascade_status(
    state: dict,
    cooldowns: ProviderCooldowns | None = None,
    *,
    role: str = "implement",
    stage: str | None = None,
    task: dict | None = None,
    attempts: int = 0,
) -> CascadeStatus:
    """Evaluate the effective cascade for `role`/`stage` against enabled accounts and live cooldowns.

    Reports the first available rung (`active`), whether every configured rung is
    exhausted/unavailable (`all_exhausted`), and the earliest finite limit-refresh time.
    """
    cascade = cascade_for_role(state, role, stage=stage)
    if not (isinstance(cascade, list) and cascade):
        return CascadeStatus(configured=False, active=None, all_exhausted=False)

    profile = (state.get("config") or {}).get("profile") or "balanced"
    override = (task or {}).get("override") or {}
    profile = override.get("profile") or profile
    tier = rigor.tier_for(profile, role, attempts, complexity=(task or {}).get("complexity"))
    up = _cascade_usable(state)
    accounts = state.get("accounts") or {}
    snap = cooldowns.snapshot() if cooldowns is not None else {}

    active: Choice | None = None
    earliest_s: float | None = None
    earliest_ep: float | None = None
    rungs: list[dict] = []

    for want in cascade:
        if not isinstance(want, dict):
            continue
        provider = str(want.get("provider") or "").strip().lower()
        if not provider:
            continue
        raw_model = want.get("model")
        model = _resolved_model(provider, raw_model, tier) if provider in catalog()["providers"] else str(raw_model or "")
        lane = f"{provider}/{model}" if model else provider
        is_usable = provider in up
        lane_cooling = bool(cooldowns is not None and model and cooldowns.cooling(lane))
        prov_cooling = bool(cooldowns is not None and cooldowns.cooling(provider))

        if not is_usable:
            acc_enabled = bool((accounts.get(provider) or {}).get("enabled"))
            if acc_enabled and (lane_cooling or prov_cooling) and cooldowns is not None:
                rem_lane = cooldowns.remaining(lane) if lane_cooling else 0.0
                rem_prov = cooldowns.remaining(provider) if prov_cooling else 0.0
                effective_rem = max(rem_lane, rem_prov)
                if not math.isinf(effective_rem) and effective_rem > 0:
                    ep_lane = cooldowns.until_epoch(lane) if lane_cooling else None
                    ep_prov = cooldowns.until_epoch(provider) if prov_cooling else None
                    epochs = [e for e in (ep_lane, ep_prov) if isinstance(e, (int, float))]
                    effective_ep = max(epochs) if epochs else None
                    if earliest_s is None or effective_rem < earliest_s:
                        earliest_s = effective_rem
                        earliest_ep = effective_ep
                    meta = snap.get(provider) or snap.get(lane) or {}
                    rungs.append({
                        "provider": provider,
                        "model": model,
                        "state": "cooling",
                        "remaining_s": round(effective_rem, 1),
                        "reset_at": _iso_utc(effective_ep) if effective_ep is not None else meta.get("reset_at"),
                        "reason": meta.get("reason") or "provider probe failed; scheduled for re-probe",
                    })
                    continue
            rungs.append({"provider": provider, "model": model, "state": "disabled", "remaining_s": None, "reset_at": None, "reason": "provider disabled or probe failed"})
            continue

        if not lane_cooling and not prov_cooling:
            if active is None:
                active = _choice(provider, model, tier)
            rungs.append({"provider": provider, "model": model, "state": "ready", "remaining_s": 0.0, "reset_at": None, "reason": ""})
            continue

        # A rung becomes available again only when BOTH its lane cooldown and provider cooldown clear.
        rem_lane = cooldowns.remaining(lane) if (cooldowns is not None and lane_cooling) else 0.0
        rem_prov = cooldowns.remaining(provider) if (cooldowns is not None and prov_cooling) else 0.0
        effective_rem = max(rem_lane, rem_prov)
        governing_key = lane if rem_lane >= rem_prov else provider
        meta = snap.get(governing_key) or snap.get(lane) or snap.get(provider) or {}
        if math.isinf(effective_rem):
            rungs.append({
                "provider": provider, "model": model, "state": "retired",
                "remaining_s": None, "reset_at": None, "reason": meta.get("reason") or "retired",
            })
        else:
            ep_lane = cooldowns.until_epoch(lane) if (cooldowns is not None and lane_cooling) else None
            ep_prov = cooldowns.until_epoch(provider) if (cooldowns is not None and prov_cooling) else None
            epochs = [e for e in (ep_lane, ep_prov) if isinstance(e, (int, float))]
            effective_ep = max(epochs) if epochs else None
            if earliest_s is None or effective_rem < earliest_s:
                earliest_s = effective_rem
                earliest_ep = effective_ep
            rungs.append({
                "provider": provider,
                "model": model,
                "state": "exhausted" if meta.get("exhausted") else "cooling",
                "remaining_s": round(effective_rem, 1),
                "reset_at": _iso_utc(effective_ep) if effective_ep is not None else meta.get("reset_at"),
                "reason": meta.get("reason") or "",
            })

    return CascadeStatus(
        configured=True,
        active=active,
        all_exhausted=active is None,
        earliest_reset_s=round(earliest_s, 1) if earliest_s is not None else None,
        earliest_reset_epoch=round(earliest_ep, 3) if earliest_ep is not None else None,
        rungs=rungs,
    )


def review_family_status(
    state: dict,
    cooldowns: ProviderCooldowns | None = None,
    *,
    roles: Iterable[str | tuple[str, str | None]] = REVIEW_FAMILY_ROLES,
    task: dict | None = None,
    attempts: int = 0,
) -> CascadeStatus:
    """Aggregate availability across the required review-family role cascades.

    `roles` accepts role names (e.g. `"review"`, `"security"`, `"test-audit"`) or
    `(role, stage_name)` pairs. Review is considered exhausted/unavailable whenever
    any configured required review role cascade has `all_exhausted == True`.
    """
    statuses: list[CascadeStatus] = []
    for item in roles:
        if isinstance(item, tuple):
            role_name, stage_name = item
        else:
            role_name, stage_name = str(item), str(item)
        statuses.append(
            cascade_status(
                state, cooldowns, role=role_name, stage=stage_name, task=task, attempts=attempts,
            )
        )
    configured_list = [cs for cs in statuses if cs.configured]
    if not configured_list:
        return CascadeStatus(configured=False, active=None, all_exhausted=False)
    exhausted_list = [cs for cs in configured_list if cs.all_exhausted]
    merged_rungs: list[dict] = []
    seen_rungs: set[tuple[str, str]] = set()
    for cs in configured_list:
        for r in cs.rungs:
            key = (str(r.get("provider") or ""), str(r.get("model") or ""))
            if key not in seen_rungs:
                seen_rungs.add(key)
                merged_rungs.append(r)
    if exhausted_list:
        reset_s: float | None = None
        reset_ep: float | None = None
        if all(cs.earliest_reset_s is not None for cs in exhausted_list):
            bottleneck = max(exhausted_list, key=lambda cs: cs.earliest_reset_s or 0.0)
            reset_s = bottleneck.earliest_reset_s
            reset_ep = bottleneck.earliest_reset_epoch
        else:
            finite = [cs for cs in exhausted_list if cs.earliest_reset_s is not None]
            if finite:
                earliest = min(finite, key=lambda cs: cs.earliest_reset_s or 0.0)
                reset_s = earliest.earliest_reset_s
                reset_ep = earliest.earliest_reset_epoch
        return CascadeStatus(
            configured=True,
            active=None,
            all_exhausted=True,
            earliest_reset_s=reset_s,
            earliest_reset_epoch=reset_ep,
            rungs=merged_rungs,
        )
    first_active = next((cs.active for cs in configured_list if cs.active is not None), None)
    return CascadeStatus(
        configured=True,
        active=first_active,
        all_exhausted=first_active is None,
        earliest_reset_s=None,
        earliest_reset_epoch=None,
        rungs=merged_rungs,
    )


def select(state: dict, role: str, *, task: dict | None = None, attempts: int = 0,
           pool: ProviderPool | None = None, cooldowns: ProviderCooldowns | None = None,
           skip_models: set[str] | None = None, stage: str | None = None) -> Choice:
    """The provider and model for one stage.

    The scheduler picks a model in this order: the task pin, the run cascade,
    the task preference list, the provider pool, then the enabled account preference.

    pin      the task names ONE provider and model and runs on nothing else. The
             stage does not start until that model is available. `blocked()`
             answers that question for the supervisor.
    cascade  the run names providers in order (`--cascade founder` or `jbi model`).
             The first usable, non-cooling entry wins. When every entry in an
             explicit cascade is cooling, `blocked()` pauses execution until a
             limit refreshes rather than jumping to an unconfigured provider.
    prefer   the task names providers in order. The first usable one wins.
    pool     the weighted provider pool, when one is supplied.
    default  the first enabled provider in PREFERENCE order.
    """
    profile = state["config"]["profile"]
    override = (task or {}).get("override") or {}
    profile = override.get("profile") or profile
    tier = rigor.tier_for(profile, role, attempts, complexity=(task or {}).get("complexity"))

    up = usable(state)

    # Only providers supported by the neutral subprocess may dispatch production work.
    # Provider-configured credentials pass through the process environment, not the
    # brief, store, or command arguments. A direct provider CLI is not a fallback.
    up = [name for name in up if name in AGENT_PROVIDERS]

    # A PIN runs on one model only, and waits for it. The provider name is
    # normalized the same way the cascade and prefer paths normalize it.
    pinned = override.get("pin")
    if isinstance(pinned, dict) and pinned.get("provider") and pinned.get("model"):
        return _choice(str(pinned["provider"]).strip().lower(), str(pinned["model"]), tier)

    # An explicit role cascade outranks the default run cascade, which outranks soft
    # task preferences. Only a hard PIN outranks the run/role cascade.
    cascade = cascade_for_role(state, role, stage=stage)
    has_cascade = isinstance(cascade, list) and bool(cascade)
    prefer = cascade if has_cascade else override.get("prefer")
    if isinstance(prefer, list) and prefer:
        prefer_up = _cascade_usable(state)
        def lane_burned(want: dict, respect_provider_cooldown: bool) -> bool:
            provider = str(want.get("provider") or "").strip().lower()
            model = want.get("model")
            if not model and provider in catalog()["providers"]:
                # A provider-only entry runs the tier model: that lane's own cooldown counts too.
                model = catalog()["providers"][provider]["models"].get(tier)
            if model and cooldowns is not None and cooldowns.cooling(f"{provider}/{model}"):
                return True
            return bool(respect_provider_cooldown and cooldowns is not None
                        and cooldowns.cooling(provider))

        def lane_skipped(provider: str, model: str) -> bool:
            if not skip_models:
                return False
            p, m = provider.strip().lower(), str(model).strip().lower()
            return f"{p}/{m}" in skip_models or m in skip_models

        for want in prefer:
            if not isinstance(want, dict):
                continue
            provider = str(want.get("provider") or "").strip().lower()
            model = want.get("model")
            if provider and provider in prefer_up and not lane_burned(want, True):
                model = model or catalog()["providers"][provider]["models"][tier]
                if lane_skipped(provider, str(model)):
                    continue
                return _choice(provider, str(model), tier)
        if has_cascade:
            # Every usable entry in the explicit cascade is cooling: pick the least-cooled
            # usable cascade entry (never fall off an explicit cascade to an unconfigured
            # provider). The scheduler uses `blocked()` / `cascade_status()` to pause first.
            usable_rungs: list[tuple[float, str, str]] = []
            for want in prefer:
                if not isinstance(want, dict):
                    continue
                provider = str(want.get("provider") or "").strip().lower()
                if provider and provider in prefer_up:
                    model = str(want.get("model") or catalog()["providers"][provider]["models"][tier])
                    rem = max(
                        cooldowns.remaining(f"{provider}/{model}") if cooldowns is not None else 0.0,
                        cooldowns.remaining(provider) if cooldowns is not None else 0.0,
                    )
                    usable_rungs.append((rem, provider, model))
            if usable_rungs:
                _rem, provider, model = min(usable_rungs, key=lambda item: item[0])
                return _choice(provider, model, tier)
            # Every configured provider in the explicit cascade is disabled/failed: keep the
            # first configured cascade entry rather than falling off onto an unconfigured
            # provider or another role's cascade. `blocked()` prevents dispatch until usable.
            for want in prefer:
                if not isinstance(want, dict):
                    continue
                provider = str(want.get("provider") or "").strip().lower()
                if provider:
                    raw_m = want.get("model")
                    resolved_m = _resolved_model(provider, raw_m, tier) if provider in catalog()["providers"] else str(raw_m or "")
                    return _choice(provider, resolved_m, tier)
        else:
            for want in prefer:
                if not isinstance(want, dict):
                    continue
                provider = str(want.get("provider") or "").strip().lower()
                model = want.get("model")
                if provider and provider in prefer_up and not lane_burned(want, False):
                    model = model or catalog()["providers"][provider]["models"][tier]
                    return _choice(provider, str(model), tier)
        # None of the preferred providers is usable. Fall through to the pool or the account preference.

    if pool:
        pooled = pool.next(up, tier, cooldowns=cooldowns)
        if pooled is not None:
            return pooled

    healthy = [p for p in up if cooldowns is None or not cooldowns.cooling(p)]
    provider = (healthy or up or ["simulator"])[0]
    return _choice(provider, catalog()["providers"][provider]["models"][tier], tier)


def ordered_candidates(
    state: dict,
    role: str,
    *,
    task: dict | None = None,
    attempts: int = 0,
    pool: ProviderPool | None = None,
    cooldowns: ProviderCooldowns | None = None,
    skip_models: set[str] | None = None,
    stage: str | None = None,
) -> list[Choice]:
    """Return the ordered priority queue of healthy `Choice` candidates for `role`/`stage`.

    Walks the role's configured cascade (or task `prefer` list) in priority order,
    skipping disabled, cooling/exhausted, skipped, and banned (`gemini-4-carbon-*`)
    rungs. A hard `pin` returns only the pinned choice. Falls back to `[select(...)]`
    when no explicit cascade/prefer list yields a healthy rung.
    """
    profile = state["config"]["profile"]
    override = (task or {}).get("override") or {}
    profile = override.get("profile") or profile
    tier = rigor.tier_for(profile, role, attempts, complexity=(task or {}).get("complexity"))

    pinned = override.get("pin")
    if isinstance(pinned, dict) and pinned.get("provider") and pinned.get("model"):
        return [_choice(str(pinned["provider"]).strip().lower(), str(pinned["model"]), tier)]

    cascade = cascade_for_role(state, role, stage=stage)
    has_cascade = isinstance(cascade, list) and bool(cascade)
    prefer = cascade if has_cascade else override.get("prefer")
    if isinstance(prefer, list) and prefer:
        prefer_up = _cascade_usable(state)
        out: list[Choice] = []
        seen: set[tuple[str, str]] = set()
        for want in prefer:
            if not isinstance(want, dict):
                continue
            provider = str(want.get("provider") or "").strip().lower()
            if not provider or provider not in prefer_up:
                continue
            raw_model = want.get("model")
            model = str(raw_model or catalog()["providers"][provider]["models"][tier])
            if "gemini-4-carbon" in model.casefold():
                continue
            if cooldowns is not None and (cooldowns.cooling(f"{provider}/{model}") or cooldowns.cooling(provider)):
                continue
            if skip_models:
                p_low, m_low = provider.lower(), model.strip().lower()
                if f"{p_low}/{m_low}" in skip_models or m_low in skip_models:
                    continue
            key = (provider, model)
            if key in seen:
                continue
            seen.add(key)
            out.append(_choice(provider, model, tier))
        if out:
            return out

    return [
        select(
            state,
            role,
            task=task,
            attempts=attempts,
            pool=pool,
            cooldowns=cooldowns,
            skip_models=skip_models,
            stage=stage,
        )
    ]


def parse_cascade(spec: str | list[dict]) -> list[dict[str, str]]:
    """Parse a live or startup cascade specification into normalized {provider, model} entries.

    Accepts 'founder', a JSON list of {provider, model} objects, or comma-separated
    'provider/model' or 'provider:model' shorthand entries.
    """
    import json
    known = set(catalog()["providers"])
    from_json_list = isinstance(spec, list)
    if isinstance(spec, list):
        raw_entries = spec
    else:
        text = (spec or "").strip()
        if not text:
            raise ValueError("cascade_invalid: cascade must not be empty")
        if text == "founder":
            raw_entries = [dict(entry) for entry in FOUNDER_CASCADE]
        elif text.startswith("["):
            from_json_list = True
            try:
                raw_entries = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"cascade_invalid: cascade is 'founder', a JSON list, or provider/model entries: {error.msg}"
                ) from error
            if not isinstance(raw_entries, list) or not raw_entries:
                raise ValueError("cascade_invalid: cascade must be a non-empty list")
        else:
            raw_entries = []
            for part in text.split(","):
                item = part.strip()
                if not item:
                    continue
                if "/" in item:
                    prov, mod = item.split("/", 1)
                elif ":" in item:
                    prov, mod = item.split(":", 1)
                else:
                    raise ValueError(
                        f"cascade_invalid: entry {item!r} must use 'provider/model' or 'provider:model'"
                    )
                raw_entries.append({"provider": prov.strip().lower(), "model": mod.strip()})
            if not raw_entries:
                raise ValueError("cascade_invalid: cascade must name at least one provider/model")

    entries: list[dict[str, str]] = []
    for entry in raw_entries:
        if not isinstance(entry, dict) or not str(entry.get("provider") or "").strip():
            raise ValueError("cascade_invalid: every cascade entry names a provider")
        raw_provider = str(entry["provider"]).strip()
        provider = raw_provider.lower()
        has_model_key = "model" in entry and entry.get("model") is not None
        model = str(entry.get("model") or "").strip()
        if "morph" in model.casefold() or "morph" in provider.casefold():
            raise ValueError(
                f"morph_refused: cascade entry '{provider}/{model}' is a morph model; "
                "morph answers 401 and nothing in jbi may depend on it"
            )
        if "gemini-4-carbon" in model.casefold():
            raise ValueError(
                "gemini-4-carbon-* is banned by founder rule 2026-12-12; "
                "use gemini-4-neon-* or gemini-4-hydrogen-*"
            )
        if provider not in known:
            raise ValueError(
                f"cascade_invalid: unknown provider {provider!r} (known: {', '.join(sorted(known))})"
            )
        if not model:
            if from_json_list and not has_model_key:
                entries.append({"provider": raw_provider})
                continue
            raise ValueError(f"cascade_invalid: entry for provider {provider!r} needs a model name")
        entries.append({"provider": raw_provider if from_json_list else provider, "model": model})
    return entries


def refused_note(cooldowns: ProviderCooldowns | None, lanes: Iterable[str]) -> str:
    """The lanes that wait because their provider does not know the model, each with its next try. Else ""."""
    refused = cooldowns.refused() if cooldowns is not None else {}
    named = [f"{lane}, next try {_iso_utc(refused[lane]['until'])}" for lane in dict.fromkeys(lanes) if lane in refused]
    return f"; {REFUSED}: {'; '.join(named)}" if named else ""


def blocked(
    state: dict,
    task: dict | None = None,
    *,
    cooldowns: ProviderCooldowns | None = None,
    role: str = "implement",
    stage: str | None = None,
    attempts: int = 0,
) -> str | None:
    """Why a task must wait for `role`/`stage`, or None when that role may start.

    A hard PIN waits when its provider is unavailable or cooling/exhausted.
    An explicit role or run cascade waits when every model in that cascade is
    exhausted, cooling, or disabled until the earliest limit refreshes.
    """
    override = (task or {}).get("override") or {}
    pinned = override.get("pin")
    if isinstance(pinned, dict) and pinned.get("provider"):
        provider = str(pinned["provider"]).strip().lower()
        model = str(pinned.get("model") or "?")
        if provider not in usable(state):
            return "pinned to %s / %s, which is not available" % (provider, model)
        if cooldowns is not None:
            lane = f"{provider}/{model}"
            if cooldowns.cooling(lane) or cooldowns.cooling(provider):
                rem = max(cooldowns.remaining(lane), cooldowns.remaining(provider))
                if math.isinf(rem):
                    return "pinned to %s / %s, which is retired" % (provider, model)
                ep = max(
                    (e for e in (cooldowns.until_epoch(lane), cooldowns.until_epoch(provider))
                     if isinstance(e, (int, float))),
                    default=None,
                )
                if ep is not None:
                    return (f"pinned to {provider} / {model}, exhausted until {_iso_utc(ep)}"
                            + refused_note(cooldowns, [lane]))
                return f"pinned to {provider} / {model}, exhausted (resets in {int(rem)}s)"
        return None

    cs = cascade_status(state, cooldowns, role=role, stage=stage, task=task, attempts=attempts)
    if cs.configured and cs.all_exhausted:
        if cs.earliest_reset_epoch is not None:
            return (f"all cascade models exhausted; paused until {_iso_utc(cs.earliest_reset_epoch)}"
                    + refused_note(cooldowns, [f"{r['provider']}/{r['model']}" for r in cs.rungs]))
        return "all cascade models exhausted or unavailable; update cascade with 'jbi model'"
    return None
