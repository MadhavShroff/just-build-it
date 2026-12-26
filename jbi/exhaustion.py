"""Subscription-usage exhaustion detector for JBI provider harnesses.

Inspects ONLY harness failure lines before `AGENT_TEXT_MARKER` (`\\nLast agent text:`),
never agent prose. Separates subscription/quota exhaustion (which switches cascade
rungs and pauses the run until limits refresh) from transient rate-limit throttling
(which takes a short 120s lane cooldown).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# claude_mux_lite appends the agent's last text after this marker. That text is task
# output, so a lane cools only on the harness text before the first marker.
AGENT_TEXT_MARKER = "\nLast agent text:"

# Only the harness's own HTTP 429 failure line (optionally prefixed with a JBI
# parallel gate stage name such as `review-cascade: ` or `security: `) counts as a provider 429 line.
_GATE_STAGE_PREFIX = r"(?:(?:review-[a-z0-9_-]+|security|test-audit|methodology-audit|dry-run|verify):\s+)?"
QUOTA_FAILURE_LINE = re.compile(
    rf"^{_GATE_STAGE_PREFIX}ERROR: HTTP 429: (?P<body>.*)$",
    re.MULTILINE,
)
HARNESS_ERROR_LINE = re.compile(
    rf"^{_GATE_STAGE_PREFIX}ERROR:\s*(?P<body>.*)$",
    re.MULTILINE,
)

# Relative duration: "Resets in 113h33m28s", "resets in 2d 4h", "resets in 170043s", "Resets in 500ms".
QUOTA_RESET = re.compile(
    r"\bresets?\s+in\s+(?P<span>(?:\d+\s*(?:ms|[dhms])(?![a-z])\s*)+)",
    re.IGNORECASE,
)
QUOTA_RESET_PART = re.compile(r"(\d+)\s*(ms|[dhms])(?![a-z])", re.IGNORECASE)
QUOTA_RESET_UNITS = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}

# Z.ai code 1308/1310 states a clock time in UTC+8: "Your limit will reset at 2026-11-29 02:45:22".
QUOTA_RESET_AT = re.compile(
    r"\breset\s+at\s+(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})",
    re.IGNORECASE,
)
QUOTA_RESET_AT_UTC_OFFSET_H = 8.0

# Claude human-readable calendar stamp with explicit month, day, and IANA timezone:
# "resets Dec 3, 12:30am (Asia/Kolkata)". Bare "resets 3pm" without date+tz is NOT matched
# here so `quota_reset_seconds` never guesses a timezone.
_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
QUOTA_RESET_CALENDAR = re.compile(
    r"\bresets?\s+(?P<mon>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+"
    r"(?P<day>\d{1,2}),?\s+(?P<hour>\d{1,2})(?::(?P<min>\d{2}))?\s*(?P<ampm>am|pm)\s*"
    r"\((?P<tz>[A-Za-z0-9_./+-]+)\)",
    re.IGNORECASE,
)

# Structured JSON reset fields (e.g., Codex/OpenAI usage_limit_reached payloads).
QUOTA_RESET_JSON_SECONDS = re.compile(r'"resets?_in_seconds"\s*:\s*(?P<secs>\d+(?:\.\d+)?)', re.IGNORECASE)
QUOTA_RESET_JSON_EPOCH = re.compile(r'"resets?_at"\s*:\s*(?P<epoch>\d{10,13})', re.IGNORECASE)

QUOTA_RESET_MARGIN_S = 300.0
QUOTA_RESET_CEILING_S = 8 * 86400.0
# Fallback refresh probe delay when a clear subscription-usage exhaustion error
# does not include a parseable reset timestamp.
QUOTA_FALLBACK_COOLDOWN_S = 900.0
# Billing/entitlement failures (e.g., payment past due) require operator renewal;
# circuit-break for 24h instead of thrashing every 900s (`jbi model` clears immediately).
BILLING_CIRCUIT_BREAK_S = 86400.0
# Sign-in / expired-session errors (e.g., `agy` "Please sign in") cool the provider lane
# for a short re-probe window so JBI notices sign-in recovery and resumes reviews automatically.
AUTH_REPROBE_COOLDOWN_S = 300.0
AUTH_SIGNIN_RE = re.compile(
    r"please\s+sign\s+in"
    r"|not\s+signed\s+in"
    r"|sign[- ]in\s+(?:required|with|to|first)"
    r"|login\s+required"
    r"|agy\s+lists\s+no\s+models"
    r"|auth(?:entication)?\s+(?:required|expired)"
    r"|\bunauthenticated\b",
    re.IGNORECASE,
)
AGY_AUTH_ERROR_RE = re.compile(
    r"\b(?:http\s+401|401\s+unauthorized|authentication_error)\b",
    re.IGNORECASE,
)
BILLING_ERROR_RE = re.compile(
    r"can't\s+use\s+your\s+claude\s+subscription"
    r"|payment\s+is\s+past\s+due"
    r"|subscription.{0,30}past\s+due",
    re.IGNORECASE,
)

# Transient server throttling that explicitly states it is NOT an account usage limit.
TRANSIENT_LIMIT_RE = re.compile(
    r"temporarily limiting requests|not your usage limit",
    re.IGNORECASE,
)

# Explicit upstream Z.ai / provider exhaustion markers that still count as subscription
# exhaustion even when wrapped inside a generic "temporarily limiting requests" prefix
# (observed live 2026-12-01 on GLM 5.4: "[1310][Weekly/Monthly Limit Exhausted. Your limit will reset at ...]").
HARD_EXHAUSTION_OVERRIDE_RE = re.compile(
    r"\[1308\]|\[1310\]|weekly/monthly\s+limit\s+exhausted|your\s+limit\s+will\s+reset\s+at\b",
    re.IGNORECASE,
)

# Unambiguous subscription / account / model usage exhaustion markers.
SUBSCRIPTION_EXHAUSTION_RE = re.compile(
    r"hit your\b.{0,40}\blimit\b"
    r"|usage[ _]limit[ _]reached"
    r"|weekly/monthly\s+limit\s+exhausted"
    r"|\b(?:weekly|monthly|daily|5-hour|session|opus|sonnet|haiku|fable)\s+limit\b"
    r"|\[1308\]|\[1310\]"
    r"|individual\s+quota\s+reached"
    r"|quota\s+(?:exceeded|exhausted|reached|depleted)"
    r"|exceeded\s+your\s+current\s+quota"
    r"|insufficient_quota"
    r"|credit\s+balance\s+is\s+too\s+low"
    r"|out\s+of\s+credits"
    r"|spending\s+limit\s+reached"
    r"|billing\s+limit"
    r"|can't\s+use\s+your\s+claude\s+subscription"
    r"|payment\s+is\s+past\s+due"
    r"|subscription.{0,30}past\s+due",
    re.IGNORECASE,
)

# Model-scoped limits cool only `provider/model` so another model on the same provider
# in the cascade (for example, Opus -> Sonnet or agy neon -> agy hydrogen) can still run.
MODEL_SCOPED_LIMIT_RE = re.compile(
    r"\b(?:opus|sonnet|haiku|fable)\s+limit\b"
    r"|\bseven_day_(?:opus|sonnet)\b"
    r"|\bmodel\s+quota\b"
    r"|\bquota\s+for\s+model\b"
    r"|third[- ]party\s+usage\s+limit"
    r"|individual\s+quota\s+reached",
    re.IGNORECASE,
)

ACCOUNT_WIDE_LIMIT_RE = re.compile(
    r"\b(?:weekly|monthly|daily|5-hour|session|usage)\s+limit\b"
    r"|usage[ _]limit[ _]reached"
    r"|\[1308\]|\[1310\]"
    r"|credit\s+balance\s+is\s+too\s+low"
    r"|spending\s+limit\s+reached"
    r"|can't\s+use\s+your\s+claude\s+subscription"
    r"|payment\s+is\s+past\s+due"
    r"|subscription.{0,30}past\s+due",
    re.IGNORECASE,
)

_DETAIL_EXIT = re.compile(r"\(exit (?P<code>-?\d+|None)(?:, [\w-]+)?\)\s*$")


@dataclass(frozen=True)
class ExhaustionEvent:
    """Detected subscription-usage exhaustion for a provider/model lane."""
    provider: str
    model: str
    lane: str
    scope: str                       # "lane" | "provider"
    reason: str
    reset_seconds: float | None      # stated seconds until reset, or None if estimated
    cooldown_seconds: float          # cooldown duration to apply (includes safety margin)
    reset_estimated: bool = False
    auth_reprobe: bool = False


def harness_text(detail: str) -> str:
    """The harness's own failure text: `detail` up to the first agent-text marker."""
    return str(detail).split(AGENT_TEXT_MARKER, 1)[0]


def _parse_reset_body(body: str, now: datetime | None = None) -> float | None:
    """Extract seconds until reset from one harness failure line body, else None."""
    match = QUOTA_RESET.search(body)
    if match:
        total = sum(
            int(n) * QUOTA_RESET_UNITS[u.lower()]
            for n, u in QUOTA_RESET_PART.findall(match.group("span"))
        )
        if total > 0:
            return float(min(total, QUOTA_RESET_CEILING_S))

    at = QUOTA_RESET_AT.search(body)
    if at:
        try:
            stamp = datetime.fromisoformat(at.group("ts").replace(" ", "T"))
            reset = (stamp - timedelta(hours=QUOTA_RESET_AT_UTC_OFFSET_H)).replace(tzinfo=timezone.utc)
        except (ValueError, OverflowError):
            reset = None
        if reset is not None:
            total = (reset - (now or datetime.now(timezone.utc))).total_seconds()
            if total > 0:
                return float(min(total, QUOTA_RESET_CEILING_S))

    cal = QUOTA_RESET_CALENDAR.search(body)
    if cal:
        try:
            tz = ZoneInfo(cal.group("tz"))
            ref_utc = now or datetime.now(timezone.utc)
            ref_local = ref_utc.astimezone(tz)
            month = _MONTHS[cal.group("mon").lower()]
            day = int(cal.group("day"))
            hour = int(cal.group("hour"))
            minute = int(cal.group("min") or 0)
            ampm = cal.group("ampm").lower()
            if not (1 <= hour <= 12 and 0 <= minute <= 59):
                raise ValueError("bad hour/minute")
            hour24 = 0 if (hour == 12 and ampm == "am") else (12 if (hour == 12 and ampm == "pm") else (hour + 12 if ampm == "pm" else hour))
            year = ref_local.year
            candidate = datetime(year, month, day, hour24, minute, tzinfo=tz)
            if (candidate - ref_local).total_seconds() < -30 * 86400:
                candidate = datetime(year + 1, month, day, hour24, minute, tzinfo=tz)
            total = (candidate.astimezone(timezone.utc) - ref_utc).total_seconds()
            if total > 0:
                return float(min(total, QUOTA_RESET_CEILING_S))
        except (ValueError, OverflowError, KeyError, ZoneInfoNotFoundError):
            pass

    jsec = QUOTA_RESET_JSON_SECONDS.search(body)
    if jsec:
        try:
            total = float(jsec.group("secs"))
            if total > 0:
                return float(min(total, QUOTA_RESET_CEILING_S))
        except ValueError:
            pass

    jepoch = QUOTA_RESET_JSON_EPOCH.search(body)
    if jepoch:
        try:
            raw = int(jepoch.group("epoch"))
            epoch_s = raw / 1000.0 if raw >= 10**12 else float(raw)
            ref_utc = now or datetime.now(timezone.utc)
            total = epoch_s - ref_utc.timestamp()
            if total > 0:
                return float(min(total, QUOTA_RESET_CEILING_S))
        except (ValueError, OverflowError):
            pass

    return None


def quota_reset_seconds(detail: str, now: datetime | None = None) -> float | None:
    """Seconds until a provider quota resets, when the harness's HTTP 429 line states it. Else None.

    `now` is an aware UTC datetime for clock-time forms (default: the real clock).
    Only inspects harness text before `AGENT_TEXT_MARKER`.
    """
    text = harness_text(detail)
    for line in QUOTA_FAILURE_LINE.finditer(text):
        seconds = _parse_reset_body(line.group("body"), now=now)
        if seconds is not None:
            return seconds
    return None


def _short_reason(body: str) -> str:
    clean = " ".join(body.split())
    return clean[:180] if len(clean) > 180 else clean


def _scope_for(body: str, provider: str = "") -> str:
    # Multi-bucket providers (`agy` serves independent Gemini vs third-party Claude/GPT quotas;
    # `glm` serves remote Z.ai models alongside local Sparky `anthropic-local-inkling-2-mini`)
    # must cool only the exhausted `provider/model` lane on usage limits so sibling buckets
    # in the priority queue continue running.
    if provider in ("agy", "glm"):
        return "lane"
    if MODEL_SCOPED_LIMIT_RE.search(body) and not ACCOUNT_WIDE_LIMIT_RE.search(body):
        return "lane"
    return "provider"


def detect_exhaustion(
    detail: str,
    *,
    provider: str = "",
    model: str = "",
    exit_code: int | None = None,
    now: datetime | None = None,
    fallback_cooldown_s: float = QUOTA_FALLBACK_COOLDOWN_S,
) -> ExhaustionEvent | None:
    """Detect whether a stage failure represents subscription-usage exhaustion.

    Returns an `ExhaustionEvent` when the provider/model subscription usage is
    exhausted, else `None`. Never triggers on agent text after `AGENT_TEXT_MARKER`,
    on exit code 0, on worktree/fence/prompt-size refusals, or on transient
    server rate-limiting without an embedded quota exhaustion error.
    """
    if exit_code == 0:
        return None
    text = str(detail or "")
    exit_match = _DETAIL_EXIT.search(text)
    if exit_match and exit_match.group("code") == "0":
        return None
    lower = text.lower()
    if "before_run refused" in lower or "prompt too large" in lower:
        return None

    harness = harness_text(text)
    prov = str(provider or "").strip().lower()
    mod = str(model or "").strip()
    lane = f"{prov}/{mod}" if prov and mod else (prov or mod)

    # Pass 1: harness HTTP 429 lines with an explicit reset time.
    for match in QUOTA_FAILURE_LINE.finditer(harness):
        body = match.group("body")
        if TRANSIENT_LIMIT_RE.search(body) and not HARD_EXHAUSTION_OVERRIDE_RE.search(body):
            continue
        reset_s = _parse_reset_body(body, now=now)
        if reset_s is not None:
            return ExhaustionEvent(
                provider=prov,
                model=mod,
                lane=lane,
                scope=_scope_for(body, prov),
                reason=_short_reason(body),
                reset_seconds=reset_s,
                cooldown_seconds=reset_s + QUOTA_RESET_MARGIN_S,
                reset_estimated=False,
            )

    # Pass 2: harness ERROR lines (429 or explicit provider CLI quota/auth error) that
    # clearly indicate subscription/usage exhaustion or sign-in outage.
    for match in HARNESS_ERROR_LINE.finditer(harness):
        body = match.group("body")
        if TRANSIENT_LIMIT_RE.search(body) and not HARD_EXHAUSTION_OVERRIDE_RE.search(body):
            continue
        is_auth = bool(AUTH_SIGNIN_RE.search(body) or (prov == "agy" and AGY_AUTH_ERROR_RE.search(body)))
        if not SUBSCRIPTION_EXHAUSTION_RE.search(body) and not is_auth:
            continue
        reset_s = _parse_reset_body(body, now=now)
        if reset_s is not None:
            cooldown_s = reset_s + QUOTA_RESET_MARGIN_S
        elif is_auth:
            cooldown_s = AUTH_REPROBE_COOLDOWN_S
        elif BILLING_ERROR_RE.search(body):
            cooldown_s = BILLING_CIRCUIT_BREAK_S
        else:
            cooldown_s = float(fallback_cooldown_s)
        return ExhaustionEvent(
            provider=prov,
            model=mod,
            lane=lane,
            scope="provider" if is_auth else _scope_for(body, prov),
            reason=_short_reason(body),
            reset_seconds=reset_s,
            cooldown_seconds=cooldown_s,
            reset_estimated=reset_s is None,
            auth_reprobe=is_auth,
        )

    # Pass 3: raw provider sign-in failure of a process that FAILED. Review findings use the same words
    # ("an unauthenticated caller"), and they carry no exit code.
    if exit_code is not None or exit_match:
        failed_text = harness
    else:
        failed_text = "\n".join(line for line in harness.splitlines()
                                if (m := _DETAIL_EXIT.search(line)) and m.group("code") != "0")
    if AUTH_SIGNIN_RE.search(failed_text):
        return ExhaustionEvent(
            provider=prov,
            model=mod,
            lane=lane,
            scope="provider",
            reason=_short_reason(harness),
            reset_seconds=None,
            cooldown_seconds=AUTH_REPROBE_COOLDOWN_S,
            reset_estimated=True,
            auth_reprobe=True,
        )

    return None
