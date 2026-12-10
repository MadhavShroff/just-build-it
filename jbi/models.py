"""The model catalog and model selection.

Selection is a pure function of the state document: the enabled accounts, the task's
effective profile, the role and the attempt count. The runtime and the planner both
call `select`, so they always agree on which model a stage uses.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from . import rigor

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
# The founder cascade, amended 2026-11-24: opus 5.5 first, then Gemini Neon, falling
# back to Carbon. `--cascade founder` installs it as the run's provider order. No
# morph model is in it: morph answers 401, and nothing in jbi may depend on it.
FOUNDER_CASCADE = (
    {"provider": "claude", "model": "claude-opus-5-5"},
    {"provider": "agy", "model": "gemini-4-neon-high"},
    {"provider": "agy", "model": "gemini-4-carbon-high"},
)


@dataclass(frozen=True)
class Choice:
    provider: str
    model: str
    tier: str


def _iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class CascadeStatus:
    """Snapshot of the run's provider_cascade availability and refresh schedule."""
    configured: bool
    active: Choice | None
    all_exhausted: bool
    earliest_reset_s: float | None = None
    earliest_reset_epoch: float | None = None
    rungs: list[dict] = field(default_factory=list)


class ProviderCooldowns:
    """Thread-safe per-provider and per-lane cooldown/exhaustion tracker."""

    def __init__(self, clock=time.monotonic, wall_clock=time.time) -> None:
        self._clock = clock
        self._wall_clock = wall_clock
        self._lock = threading.Lock()
        self._until: dict[str, float] = {}
        self._meta: dict[str, dict] = {}

    def mark(
        self,
        provider: str,
        seconds: float,
        *,
        exhausted: bool = False,
        reason: str = "",
        scope: str = "lane",
    ) -> None:
        if seconds <= 0:
            return
        with self._lock:
            now_mono = self._clock()
            now_wall = self._wall_clock()
            new_until = math.inf if math.isinf(seconds) else (now_mono + seconds)
            prev_until = self._until.get(provider, 0.0)
            self._until[provider] = max(prev_until, new_until)
            prev_meta = self._meta.get(provider) or {}
            if math.isinf(seconds) or math.isinf(self._until[provider]):
                until_epoch = None
            else:
                cand_epoch = now_wall + seconds
                prev_epoch = prev_meta.get("until_epoch")
                until_epoch = max(prev_epoch, cand_epoch) if isinstance(prev_epoch, (int, float)) else cand_epoch
            self._meta[provider] = {
                "until_epoch": until_epoch,
                "exhausted": bool(exhausted or prev_meta.get("exhausted", False)),
                "reason": str(reason or prev_meta.get("reason") or ""),
                "scope": str(scope or prev_meta.get("scope") or "lane"),
            }

    def cooling(self, provider: str) -> bool:
        with self._lock:
            until = self._until.get(provider, 0.0)
            if until <= self._clock():
                self._until.pop(provider, None)
                self._meta.pop(provider, None)
                return False
            return True

    def remaining(self, provider: str) -> float:
        with self._lock:
            until = self._until.get(provider, 0.0)
            if math.isinf(until):
                return math.inf
            return max(0.0, until - self._clock())

    def until_epoch(self, provider: str) -> float | None:
        with self._lock:
            until = self._until.get(provider, 0.0)
            if until <= self._clock() or math.isinf(until):
                return None
            meta = self._meta.get(provider) or {}
            ep = meta.get("until_epoch")
            if isinstance(ep, (int, float)):
                return float(ep)
            return self._wall_clock() + max(0.0, until - self._clock())

    def prune(self) -> list[str]:
        """Remove expired cooldowns and return the sorted list of expired keys."""
        with self._lock:
            now = self._clock()
            expired = sorted(lane for lane, until in self._until.items() if until <= now)
            for lane in expired:
                self._until.pop(lane, None)
                self._meta.pop(lane, None)
            return expired

    def lanes(self) -> dict[str, float]:
        """Every lane still cooling, with its remaining seconds. Never raises."""
        with self._lock:
            now = self._clock()
            out: dict[str, float] = {}
            for lane, until in self._until.items():
                if until > now:
                    out[lane] = math.inf if math.isinf(until) else round(max(0.0, until - now), 1)
            return out

    def snapshot(self) -> dict[str, dict]:
        """Serializable snapshot of all active cooldowns/exhaustions for store persistence."""
        with self._lock:
            now_mono = self._clock()
            now_wall = self._wall_clock()
            out: dict[str, dict] = {}
            for lane in sorted(self._until):
                until = self._until[lane]
                if until <= now_mono:
                    continue
                meta = self._meta.get(lane) or {}
                if math.isinf(until):
                    out[lane] = {
                        "remaining_s": None,
                        "until_epoch": None,
                        "reset_at": None,
                        "exhausted": bool(meta.get("exhausted", False)),
                        "retired": True,
                        "reason": str(meta.get("reason") or ""),
                        "scope": str(meta.get("scope") or "lane"),
                    }
                else:
                    rem = max(0.0, until - now_mono)
                    ep = meta.get("until_epoch")
                    epoch = float(ep) if isinstance(ep, (int, float)) else (now_wall + rem)
                    out[lane] = {
                        "remaining_s": round(rem, 1),
                        "until_epoch": round(epoch, 3),
                        "reset_at": _iso_utc(epoch),
                        "exhausted": bool(meta.get("exhausted", False)),
                        "retired": False,
                        "reason": str(meta.get("reason") or ""),
                        "scope": str(meta.get("scope") or "lane"),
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
            if entry.get("retired"):
                self.mark(
                    lane, math.inf,
                    exhausted=bool(entry.get("exhausted", False)),
                    reason=str(entry.get("reason") or ""),
                    scope=str(entry.get("scope") or "lane"),
                )
                count += 1
                continue
            ep = entry.get("until_epoch")
            if not isinstance(ep, (int, float)) or isinstance(ep, bool):
                continue
            remaining = float(ep) - now_wall
            if remaining <= 0:
                continue
            self.mark(
                lane, remaining,
                exhausted=bool(entry.get("exhausted", False)),
                reason=str(entry.get("reason") or ""),
                scope=str(entry.get("scope") or "lane"),
            )
            count += 1
        return count

    def clear(self, lanes: Iterable[str] | None = None) -> None:
        """Clear cooldowns for the named lanes, or all lanes when lanes is None."""
        with self._lock:
            if lanes is None:
                self._until.clear()
                self._meta.clear()
                return
            for lane in lanes:
                self._until.pop(lane, None)
                self._meta.pop(lane, None)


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


@lru_cache(maxsize=1)
def catalog() -> dict:
    return json.loads(CATALOG_PATH.read_text())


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


def _choice(provider: str, model: str, tier: str) -> Choice:
    return Choice(provider, model, tier)


def _resolved_model(provider: str, model: str | None, tier: str) -> str:
    if model:
        return str(model)
    return str(catalog()["providers"][provider]["models"][tier])


def cascade_status(
    state: dict,
    cooldowns: ProviderCooldowns | None = None,
    *,
    role: str = "implement",
    task: dict | None = None,
    attempts: int = 0,
) -> CascadeStatus:
    """Evaluate the run's `provider_cascade` against enabled accounts and live cooldowns.

    Reports the first available rung (`active`), whether every configured rung is
    exhausted/unavailable (`all_exhausted`), and the earliest finite limit-refresh time.
    """
    cascade = (state.get("config") or {}).get("provider_cascade")
    if not (isinstance(cascade, list) and cascade):
        return CascadeStatus(configured=False, active=None, all_exhausted=False)

    profile = (state.get("config") or {}).get("profile") or "balanced"
    override = (task or {}).get("override") or {}
    profile = override.get("profile") or profile
    tier = rigor.tier_for(profile, role, attempts, complexity=(task or {}).get("complexity"))
    up = [name for name in usable(state) if name in AGENT_PROVIDERS]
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


def select(state: dict, role: str, *, task: dict | None = None, attempts: int = 0,
           pool: ProviderPool | None = None, cooldowns: ProviderCooldowns | None = None,
           skip_models: set[str] | None = None) -> Choice:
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

    # An explicit role cascade (e.g. Fable 5.2 for review/security) outranks the
    # default run cascade, which outranks soft task preferences. Only a hard PIN
    # outranks the run/role cascade.
    cfg = state.get("config") or {}
    role_cascades = cfg.get("role_cascades")
    role_cascade = role_cascades.get(role) if isinstance(role_cascades, dict) else None
    cascade = role_cascade if (isinstance(role_cascade, list) and role_cascade) else cfg.get("provider_cascade")
    has_cascade = isinstance(cascade, list) and bool(cascade)
    prefer = cascade if has_cascade else override.get("prefer")
    if isinstance(prefer, list) and prefer:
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
            if provider and provider in up and not lane_burned(want, True):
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
                if provider and provider in up:
                    model = str(want.get("model") or catalog()["providers"][provider]["models"][tier])
                    rem = max(
                        cooldowns.remaining(f"{provider}/{model}") if cooldowns is not None else 0.0,
                        cooldowns.remaining(provider) if cooldowns is not None else 0.0,
                    )
                    usable_rungs.append((rem, provider, model))
            if usable_rungs:
                _rem, provider, model = min(usable_rungs, key=lambda item: item[0])
                return _choice(provider, model, tier)
        else:
            for want in prefer:
                if not isinstance(want, dict):
                    continue
                provider = str(want.get("provider") or "").strip().lower()
                model = want.get("model")
                if provider and provider in up and not lane_burned(want, False):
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


def blocked(
    state: dict,
    task: dict | None = None,
    *,
    cooldowns: ProviderCooldowns | None = None,
    role: str = "implement",
    attempts: int = 0,
) -> str | None:
    """Why a task must wait, or None when it may start.

    A hard PIN waits when its provider is unavailable or cooling/exhausted.
    An explicit `provider_cascade` waits (pauses JBI) when every model in the
    cascade is exhausted/cooling until the earliest limit refreshes.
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
                    return f"pinned to {provider} / {model}, exhausted until {_iso_utc(ep)}"
                return f"pinned to {provider} / {model}, exhausted (resets in {int(rem)}s)"
        return None

    if cooldowns is not None:
        cs = cascade_status(state, cooldowns, role=role, task=task, attempts=attempts)
        if cs.all_exhausted:
            if cs.earliest_reset_epoch is not None:
                return f"all cascade models exhausted; paused until {_iso_utc(cs.earliest_reset_epoch)}"
            return "all cascade models exhausted or unavailable; update cascade with 'jbi model'"
    return None
