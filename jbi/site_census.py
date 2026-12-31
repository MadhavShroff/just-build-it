"""Line numbers in the Tangram list of scheduled sites (`SCHEDULED_SITE_CENSUS`)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from .worktrees import inside

BACKEND = "tangram-backend/nest-backend/src/"
CENSUS = BACKEND + "bootstrap/startup-assertions.service.ts"
_ROW_RE = re.compile(r"(\{ site: ')([^':]+):(\d+)(')")


def sites(text: str) -> list[tuple[int, str]]:
    """The line number and the text of each timer, by the rule of the test r01-t20-scheduler-lease."""
    found = []
    for number, line in enumerate(text.split("\n"), 1):
        body = line.strip()
        if body.startswith(("//", "*", "/*")):
            continue
        if re.match(r"@(Cron|Interval)\(", body) or re.search(r"\bsetInterval\(", body):
            found.append((number, body))
    return found


def refresh(census: str, root: Path, before: Callable[[str], str]) -> str:
    """`census` with correct line numbers. `before(path)` gives the text of a file at the base commit.

    A file changes only when it has the same timers in the same order as at the base commit, and one row
    for each timer. Then only the lines moved."""
    rows: dict[str, list[int]] = {}
    for match in _ROW_RE.finditer(census):
        rows.setdefault(match[2], []).append(int(match[3]))
    moved: dict[tuple[str, int], int] = {}
    for rel, numbers in rows.items():
        path = root / BACKEND / rel
        if not path.is_file() or not inside(root, path):
            continue
        now = sites(path.read_text(encoding="utf-8"))
        if sorted(numbers) == [n for n, _ in now] or len(numbers) != len(now) or len(set(numbers)) != len(numbers):
            continue
        if [t for _, t in now] != [t for _, t in sites(before(BACKEND + rel))]:
            continue
        moved.update({(rel, old): new for old, (new, _) in zip(sorted(numbers), now)})
    return _ROW_RE.sub(lambda m: f"{m[1]}{m[2]}:{moved.get((m[2], int(m[3])), int(m[3]))}{m[4]}", census)
