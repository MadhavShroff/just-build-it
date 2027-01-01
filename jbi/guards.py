"""Structural error-prevention guards for smaller models (structural checks).

Catch syntax errors, destructive file truncations, invalid JSON, and edit-string
mismatches in milliseconds instead of waiting for a 10-minute test suite to fail.
"""

from __future__ import annotations

import ast
import difflib
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Iterable

from . import tool_fence, worktrees as wt

PROTECTED_EXACT = frozenset({
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "tsconfig.json",
    "pyproject.toml",
    "requirements.txt",
    "Cargo.toml",
})
PROTECTED_GLOBS = ("jest-*.json", "tsconfig.*.json")


def is_protected(path: Path | str) -> bool:
    name = Path(path).name
    if name in PROTECTED_EXACT:
        return True
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in PROTECTED_GLOBS)


_REGEX_PREV_CHARS = frozenset("=(,[!&|?:;{}~^+-*%<>")
_REGEX_PREV_WORDS = frozenset({
    "return", "throw", "case", "typeof", "void", "delete",
    "in", "of", "instanceof", "new", "yield", "await", "else", "do",
})


def _can_start_regex(text: str, pos: int) -> bool:
    j = pos - 1
    while j >= 0 and text[j] in " \t\r\n":
        j -= 1
    if j < 0:
        return True
    if text[j] in _REGEX_PREV_CHARS:
        return True
    if text[j].isalpha() or text[j] in "_$":
        end = j + 1
        while j >= 0 and (text[j].isalnum() or text[j] in "_$"):
            j -= 1
        return text[j + 1:end] in _REGEX_PREV_WORDS
    return False


def _balanced_delimiters(text: str) -> str | None:
    """Fast lexical delimiter balance check for JS/TS files, handling strings, templates, regexes, and comments."""
    pairs = {"{": "}", "[": "]", "(": ")"}
    closing = {"}": "{", "]": "[", ")": "("}
    stack: list[tuple[str, int]] = []
    line = 1
    i = 0
    n = len(text)
    state = "code"
    regex_in_class = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "\n":
            line += 1
            if state in ("line_comment", "regex"):
                state = "code"
                regex_in_class = False
            i += 1
            continue
        if state == "line_comment":
            i += 1
            continue
        if state == "block_comment":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
            else:
                i += 1
            continue
        if state == "regex":
            if ch == "\\":
                if nxt == "\n":
                    line += 1
                i += 2
                continue
            if ch == "[":
                regex_in_class = True
            elif ch == "]" and regex_in_class:
                regex_in_class = False
            elif ch == "/" and not regex_in_class:
                state = "code"
            i += 1
            continue
        if state in ("single", "double"):
            if ch == "\\":
                if nxt == "\n":
                    line += 1
                i += 2
                continue
            if (state == "single" and ch == "'") or (state == "double" and ch == '"'):
                state = "code"
            i += 1
            continue
        if state == "template":
            if ch == "\\":
                if nxt == "\n":
                    line += 1
                i += 2
                continue
            if ch == "$" and nxt == "{":
                stack.append(("${", line))
                state = "code"
                i += 2
                continue
            if ch == "`":
                state = "code"
            i += 1
            continue
        if ch == "/" and nxt == "/":
            state = "line_comment"
            i += 2
            continue
        if ch == "/" and nxt == "*":
            state = "block_comment"
            i += 2
            continue
        if ch == "/" and _can_start_regex(text, i):
            state = "regex"
            regex_in_class = False
            i += 1
            continue
        if ch == "'":
            state = "single"
            i += 1
            continue
        if ch == '"':
            state = "double"
            i += 1
            continue
        if ch == "`":
            state = "template"
            i += 1
            continue
        if ch in pairs:
            stack.append((ch, line))
        elif ch in closing:
            if not stack:
                return f"unmatched '{ch}' at line {line}"
            top, top_line = stack.pop()
            if top == "${" and ch == "}":
                state = "template"
                i += 1
                continue
            if top != closing[ch]:
                return f"mismatched '{ch}' at line {line} (opened '{top}' at line {top_line})"
        i += 1
    if stack:
        top, top_line = stack[-1]
        return f"unclosed '{top}' opened at line {top_line}"
    return None


_inside = wt.inside


NODE_CHECK_TIMEOUT = 30.0


def _say(line: str) -> None:
    print(f"[jbi.guards] {line}", file=sys.stderr, flush=True)


def check_syntax(path: Path, log: Callable[[str], None] = _say) -> str | None:
    """Return None when `path` passes a fast syntax check, or a concise error string."""
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    if suffix not in (".json", ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx"):
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return f"{path.name}: unreadable ({exc})"
    if suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as exc:
            return f"{path.name}: invalid JSON at line {exc.lineno} col {exc.colno}: {exc.msg}"
        return None
    if suffix == ".py":
        try:
            ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            return f"{path.name}: Python syntax error at line {exc.lineno}: {exc.msg}"
        return None
    if suffix in (".js", ".mjs", ".cjs"):
        node = shutil.which("node")
        if node:
            try:        # node only parses the file here
                proc = subprocess.run([node, "--check", str(path)], capture_output=True, text=True,
                                      stdin=subprocess.DEVNULL, env=wt.host_tool_env(), timeout=NODE_CHECK_TIMEOUT)
            except subprocess.TimeoutExpired:
                proc = None                 # a slow host is no fault of the file: use the check below
                log(f"{path.name}: syntax not checked: node --check reached its limit of {NODE_CHECK_TIMEOUT:g} s")
            if proc is not None and proc.returncode != 0:
                first = (proc.stderr or proc.stdout).strip().splitlines()[:3]
                return f"{path.name}: JS syntax error: {' | '.join(first)}"
            if proc is not None:
                return None
        err = _balanced_delimiters(text)
        return f"{path.name}: {err}" if err else None
    if suffix == ".ts":
        err = _balanced_delimiters(text)
        return f"{path.name}: {err}" if err else None
    if suffix == ".tsx":
        return None
    return None


def guard_write(target: Path, new_content: str, *, max_shrink_ratio: float = 0.5,
                min_existing_chars: int = 500) -> str | None:
    """Refuse invalid JSON or destructive truncation before writing `target`."""
    if target.suffix.lower() == ".json":
        try:
            json.loads(new_content)
        except json.JSONDecodeError as exc:
            return f"ERROR: Refused writing invalid JSON to {target.name} (line {exc.lineno}: {exc.msg})"
    if target.is_file():
        try:
            existing = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            existing = ""
        protected = is_protected(target)
        threshold = 1 if protected else min_existing_chars
        if len(existing) >= threshold and len(new_content) < len(existing) * max_shrink_ratio:
            return (f"ERROR: Refused destructive truncation of {target.name} "
                    f"({len(existing)} -> {len(new_content)} chars; floor {int(len(existing) * max_shrink_ratio)})")
    return None


def safe_edit_hint(content: str, old_text: str, filename: str = "file") -> str:
    """Return a targeted hint for `edit_file` failures so smaller models fix mismatches in one turn."""
    if not old_text:
        return "ERROR: old_text cannot be empty."
    count = content.count(old_text)
    if count == 1:
        return "OK"
    if count > 1:
        lines: list[int] = []
        start = 0
        while True:
            idx = content.find(old_text, start)
            if idx < 0:
                break
            lines.append(content.count("\n", 0, idx) + 1)
            start = idx + 1
        return (f"ERROR: old_text matched {count} times in {filename} "
                f"(lines {', '.join(str(n) for n in lines[:10])}). Include 2-3 surrounding lines.")
    content_lines = content.splitlines()
    needle_lines = [ln.strip() for ln in old_text.splitlines() if ln.strip()]
    if not content_lines or not needle_lines:
        return f"ERROR: old_text not found verbatim in {filename}."
    first_needle = needle_lines[0]
    best_idx, best_score = 0, -1.0
    for idx, line in enumerate(content_lines):
        score = difflib.SequenceMatcher(None, first_needle, line.strip()).ratio()
        if score > best_score:
            best_score, best_idx = score, idx
    s0 = max(0, best_idx - 2)
    s1 = min(len(content_lines), best_idx + max(4, len(needle_lines) + 2))
    ctx = "\n".join(f"{n}: {content_lines[n - 1]}" for n in range(s0 + 1, s1 + 1))
    return f"ERROR: old_text not found verbatim in {filename}. Closest region (lines {s0 + 1}-{s1}):\n{ctx}"


# Founder order 2026-12-24: "Lets raise that limit to 200 lines, that 100 is an arbitrary number."
# The limit was 100 until that day.
MAX_FUNCTION_LINES = 200
MAX_CYCLOMATIC_COMPLEXITY = 15
MAX_NEW_FILE_LINES = 450
LARGE_EXISTING_FILE_LINES = 800
MAX_APPEND_TO_LARGE_FILE = 150
COPY_PASTE_WINDOW = 6

_QUALITY_SUFFIXES = frozenset({".ts", ".tsx", ".py"})
_TEST_DIR_PARTS = frozenset({"test", "tests", "__tests__", "e2e", "__mocks__", "fixtures"})
_TEST_SUFFIXES = (
    ".spec.ts", ".spec.tsx", ".spec.js", ".spec.mjs",
    ".test.ts", ".test.tsx", ".test.js", ".test.mjs",
    ".e2e-spec.ts", "_test.py", "_test.go",
)
_TS_FUNC_HEADER_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:function\s+(?P<fname>[A-Za-z_$][\w$]*)\s*\("
    r"|(?:const|let|var)\s+(?P<aname>[A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>\s*\{"
    r"|(?:public|private|protected|static|readonly|override|async|\s)*?(?P<mname>[A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\([^)]*\)\s*(?::\s*[^{;]+)?\{)"
)
_TS_CONTROL_KEYWORDS = frozenset({"if", "for", "while", "switch", "catch", "else", "do", "try", "finally", "with"})
_TS_COMPLEXITY_RE = re.compile(r"\b(?:if|for|while|case|catch)\b|&&|\|\||\?\?|\?(?![.?])")
_TS_LOOP_RE = re.compile(r"\b(?:for|while)\s*\(")
_TS_STRING_OR_COMMENT_RE = re.compile(
    r"//[^\n]*|/\*[\s\S]*?\*/|'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`(?:\\.|[^`\\])*`"
)
_TRIVIAL_LINE_RE = re.compile(r"^(?:[{}\[\]();,]+|import\b.*|from\b.*|export\s+\{.*|//.*|#.*|/\*.*|\*.*)$")


_GENERATED_HEADER_MARKERS = (
    "GENERATED by ",
    "AUTO-GENERATED",
    "@generated",
    "Do not edit by hand",
)
_GENERATED_OR_REGISTRY_TAILS = (
    "/generated/",
    "project-store-paths.ts",
    "project-store-census.ts",
    "deletion-attestation.registry.ts",
    "pii-collections.ts",
    "boot-collections.ts",
    "boot-index-roster.ts",
)


def _is_generated_or_registry_source(rel: str, text: str = "") -> bool:
    clean = rel.replace("\\", "/").lstrip("./")
    if any(clean.endswith(t) or t in f"/{clean}" for t in _GENERATED_OR_REGISTRY_TAILS):
        return True
    if text:
        head = "\n".join(text.splitlines()[:25])
        if any(marker in head for marker in _GENERATED_HEADER_MARKERS):
            return True
    return False


def _is_test_source(rel: str) -> bool:
    clean = rel.replace("\\", "/").lstrip("./")
    parts = clean.split("/")
    if any(p in _TEST_DIR_PARTS for p in parts[:-1]):
        return True
    name = parts[-1]
    return name.startswith("test_") or name.endswith(_TEST_SUFFIXES)


def _await_statement(lines: list[str], start: int, limit: int = 12) -> str:
    """The lines of the call that starts at `start`. A formatter puts the comment of a long call on its last line."""
    depth = 0
    for end in range(start, min(len(lines), start + limit)):
        code = _strip_ts_literals(lines[end])
        depth += code.count("(") + code.count("[") - code.count(")") - code.count("]")
        if depth <= 0:
            return "\n".join(lines[start:end + 1])
    return lines[start]


def _strip_ts_literals(text: str) -> str:
    return _TS_STRING_OR_COMMENT_RE.sub(" ", text)


def _git_head_line_count(worktree: Path, rel: str, ref: str = "HEAD") -> int | None:
    if not (worktree / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", *wt.HOST_CONFIG, "-C", str(worktree), "show", f"{ref}:{rel}"],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False,
        env=wt.task_env(worktree),
    )
    if proc.returncode != 0:
        return None
    return len(proc.stdout.splitlines())


def _py_cyclomatic_complexity(func_node: ast.AST) -> int:
    cc = 1
    for node in ast.walk(func_node):
        if node is func_node:
            continue
        if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler,
                             ast.With, ast.AsyncWith, ast.IfExp)):
            cc += 1
        elif isinstance(node, ast.comprehension):
            cc += 1 + len(node.ifs)
        elif isinstance(node, ast.BoolOp):
            cc += max(0, len(node.values) - 1)
        elif type(node).__name__ == "match_case":
            cc += 1
    return cc


def _check_python_quality(rel: str, text: str, *, is_test: bool) -> list[str]:
    if is_test:
        return []
    findings: list[str] = []
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError:
        return findings
    lines = text.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_lineno = getattr(node, "end_lineno", node.lineno) or node.lineno
            length = end_lineno - node.lineno + 1
            if length > MAX_FUNCTION_LINES:
                findings.append(
                    f"{rel}:{node.lineno}: function '{node.name}' is {length} lines (max {MAX_FUNCTION_LINES})"
                )
            cc = _py_cyclomatic_complexity(node)
            if cc > MAX_CYCLOMATIC_COMPLEXITY:
                findings.append(
                    f"{rel}:{node.lineno}: function '{node.name}' has cyclomatic complexity {cc} "
                    f"(max {MAX_CYCLOMATIC_COMPLEXITY})"
                )
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            loop_line = lines[node.lineno - 1] if 0 < node.lineno <= len(lines) else ""
            for child in ast.walk(node):
                if isinstance(child, ast.Await):
                    await_line = lines[child.lineno - 1] if 0 < child.lineno <= len(lines) else ""
                    if "sequential-ok:" not in loop_line and "sequential-ok:" not in await_line:
                        findings.append(
                            f"{rel}:{child.lineno}: await inside loop without 'sequential-ok:' comment"
                        )
    return findings


def _extract_ts_functions(lines: list[str]) -> list[tuple[str, int, int]]:
    """Return list of (name, start_line_1based, end_line_1based) for TS/TSX functions/methods."""
    funcs: list[tuple[str, int, int]] = []
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]
        m = _TS_FUNC_HEADER_RE.match(line)
        if not m:
            i += 1
            continue
        name = m.group("fname") or m.group("aname") or m.group("mname") or "<anonymous>"
        if name in _TS_CONTROL_KEYWORDS:
            i += 1
            continue
        # Find opening brace on this line or within next 3 lines
        brace_line = -1
        for k in range(i, min(n, i + 4)):
            cleaned = _strip_ts_literals(lines[k])
            if "{" in cleaned:
                brace_line = k
                break
            if ";" in cleaned:
                break
        if brace_line < 0:
            i += 1
            continue
        depth = 0
        end_line = brace_line
        for j in range(brace_line, n):
            cleaned = _strip_ts_literals(lines[j])
            depth += cleaned.count("{") - cleaned.count("}")
            end_line = j
            if depth <= 0:
                break
        funcs.append((name, i + 1, end_line + 1))
        i = brace_line + 1
    return funcs


def _check_ts_quality(rel: str, text: str, *, is_test: bool) -> list[str]:
    if is_test:
        return []
    findings: list[str] = []
    lines = text.splitlines()
    for name, start_line, end_line in _extract_ts_functions(lines):
        length = end_line - start_line + 1
        if length > MAX_FUNCTION_LINES:
            findings.append(
                f"{rel}:{start_line}: function '{name}' is {length} lines (max {MAX_FUNCTION_LINES})"
            )
        body = "\n".join(lines[start_line - 1:end_line])
        cc = 1 + len(_TS_COMPLEXITY_RE.findall(_strip_ts_literals(body)))
        if cc > MAX_CYCLOMATIC_COMPLEXITY:
            findings.append(
                f"{rel}:{start_line}: function '{name}' has cyclomatic complexity {cc} "
                f"(max {MAX_CYCLOMATIC_COMPLEXITY})"
            )

    # Check await inside for/while loops without // sequential-ok:
    n = len(lines)
    for idx, raw_line in enumerate(lines):
        cleaned = _strip_ts_literals(raw_line)
        if not _TS_LOOP_RE.search(cleaned):
            continue
        loop_comment_ok = "sequential-ok:" in raw_line
        brace_depth = 0
        entered = False
        for j in range(idx, n):
            c_line = _strip_ts_literals(lines[j])
            if "{" in c_line:
                entered = True
            brace_depth += c_line.count("{") - c_line.count("}")
            if re.search(r"\bawait\b", c_line):
                if not loop_comment_ok and "sequential-ok:" not in _await_statement(lines, j):
                    findings.append(
                        f"{rel}:{j + 1}: await inside loop without '// sequential-ok:' comment"
                    )
            if entered and brace_depth <= 0:
                break
            if not entered and j > idx + 2:
                break

    # Check Mongoose .find( without .limit( (exclude Array.prototype.find callbacks and MikroORM em.find)
    for idx, raw_line in enumerate(lines):
        cleaned = _strip_ts_literals(raw_line)
        if ".find(" not in cleaned:
            continue
        window = "\n".join(lines[idx:min(n, idx + 8)])
        stmt = _strip_ts_literals(window).split(";", 1)[0]
        pos = stmt.find(".find(")
        if pos < 0:
            continue
        before_find = stmt[:pos]
        after_find = stmt[pos + len(".find("):].lstrip()
        # Array.prototype.find((x) => ...) or .find(function ...)
        if "=>" in after_find or after_find.startswith("function"):
            continue
        # MikroORM EntityManager.find(EntityClass, filter, options?)
        if re.search(r"(?:\bem|\bfork\s*\(\s*\))\s*$", before_find) or re.match(
            r"^[A-Z][A-Za-z0-9_$]*\s*,", after_find
        ):
            continue
        # A class's own lookup method, or a query whose caller passes the options that hold the limit
        # (2026-12-24: five false findings used one attempt of S04-B3b).
        if re.search(r"\bthis\s*$", before_find) or re.match(r"[^;]*,\s*options\b", after_find):
            continue
        # A long filter puts `.limit()` past the first 8 lines, so read the whole statement here.
        whole = _strip_ts_literals("\n".join(lines[idx:min(n, idx + 40)])).split(";", 1)[0]
        if ".limit(" not in whole and not re.search(r"\blimit\s*:", whole):
            findings.append(f"{rel}:{idx + 1}: Mongoose .find() without .limit()")
    return findings


def _top_package(rel: str) -> str:
    return rel.split("/", 1)[0] if "/" in rel else ""


_IMPORT_START_RE = re.compile(r"^\s*(?:import\b(?!\s*\()|export\s+(?:type\s+)?\{|from\s+\S+\s+import\b)")


def _import_lines(text: str) -> set[int]:
    """The line numbers of import and re-export statements, with each name in a list of several lines."""
    found: set[int] = set()
    depth = 0
    for lineno, line in enumerate(text.splitlines(), start=1):
        if depth > 0 or _IMPORT_START_RE.match(line):
            found.add(lineno)
            depth = max(0, depth + line.count("{") + line.count("(") - line.count("}") - line.count(")"))
    return found


def _check_intra_diff_duplication(
    file_texts: dict[str, str],
    changed_by_file: dict[str, set[int] | None] | None = None,
) -> list[str]:
    """Detect >= COPY_PASTE_WINDOW consecutive normalized non-trivial lines duplicated across sibling files in the same package."""
    seen: dict[tuple[str, tuple[str, ...]], tuple[str, int]] = {}
    reported_pairs: set[tuple[str, str]] = set()
    findings: list[str] = []
    for rel in sorted(file_texts):
        pkg = _top_package(rel)
        changed_set = (changed_by_file or {}).get(rel)
        norm_lines: list[tuple[int, str]] = []
        imports = _import_lines(file_texts[rel])     # two files may import the same names (2026-12-24: CAL-B1)
        for lineno, raw in enumerate(file_texts[rel].splitlines(), start=1):
            if lineno in imports or (changed_set is not None and lineno not in changed_set):
                continue
            stripped = re.sub(r"\s+", " ", raw.strip())
            if not stripped or len(stripped) < 12 or _TRIVIAL_LINE_RE.match(stripped):
                continue
            norm_lines.append((lineno, stripped))
        for i in range(0, len(norm_lines) - COPY_PASTE_WINDOW + 1):
            window = tuple(norm_lines[j][1] for j in range(i, i + COPY_PASTE_WINDOW))
            lineno = norm_lines[i][0]
            key = (pkg, window)
            prev = seen.get(key)
            if prev is None:
                seen[key] = (rel, lineno)
            elif prev[0] != rel:
                pair = (min(prev[0], rel), max(prev[0], rel))
                if pair not in reported_pairs:
                    reported_pairs.add(pair)
                    findings.append(
                        f"{rel}:{lineno}: duplicated {COPY_PASTE_WINDOW}+ consecutive lines "
                        f"also in {prev[0]}:{prev[1]}"
                    )
    return findings


_HUNK_NEW_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_FINDING_LINE_RE = re.compile(r"^[^:]+:(\d+):")


def _git_changed_line_numbers(worktree: Path, rel: str, base_ref: str = "HEAD") -> set[int] | None:
    """Return 1-based working-tree line numbers added or modified vs `base_ref` for `rel`, or None if unavailable."""
    try:
        diff = wt.git(worktree, "diff", "-U0", base_ref, "--", rel, check=False)
    except Exception:
        return None
    if not diff:
        return set()
    changed: set[int] = set()
    for line in diff.splitlines():
        m = _HUNK_NEW_RE.match(line)
        if not m:
            continue
        start = int(m.group(1))
        count = int(m.group(2)) if m.group(2) is not None else 1
        for ln in range(start, start + max(count, 0)):
            changed.add(ln)
    return changed


def check_code_quality(
    worktree: Path,
    changed_paths: Iterable[str],
    *,
    base_ref: str = "HEAD",
) -> list[str]:
    """Run deterministic AST/static quality gates on changed/added .ts, .tsx, and .py files."""
    findings: list[str] = []
    file_texts: dict[str, str] = {}
    changed_by_file: dict[str, set[int] | None] = {}
    compare_ref = "HEAD"
    if base_ref != "HEAD" and (worktree / ".git").exists():
        compare_ref = wt.git(worktree, "merge-base", base_ref, "HEAD", check=False).strip() or base_ref
    for rel in changed_paths:
        path = worktree / rel
        if not path.is_file() or not _inside(worktree, path):
            continue
        suffix = path.suffix.lower()
        if suffix not in _QUALITY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        file_texts[rel] = text
        line_count = len(text.splitlines())
        old_lines = _git_head_line_count(worktree, rel, ref=compare_ref)
        changed_lines = _git_changed_line_numbers(worktree, rel, base_ref=compare_ref) if old_lines is not None else None
        changed_by_file[rel] = changed_lines
        is_test = _is_test_source(rel)
        is_generated = _is_generated_or_registry_source(rel, text)
        if not is_test and not is_generated:
            if old_lines is None:
                if line_count > MAX_NEW_FILE_LINES:
                    findings.append(
                        f"{rel}:1: new file has {line_count} lines (max {MAX_NEW_FILE_LINES})"
                    )
            elif old_lines > LARGE_EXISTING_FILE_LINES and (line_count - old_lines) > MAX_APPEND_TO_LARGE_FILE:
                findings.append(
                    f"{rel}:1: appended {line_count - old_lines} lines to {old_lines}-line file "
                    f"(max +{MAX_APPEND_TO_LARGE_FILE} for files > {LARGE_EXISTING_FILE_LINES} lines)"
                )
        if suffix == ".py":
            file_findings = _check_python_quality(rel, text, is_test=is_test)
        else:
            file_findings = _check_ts_quality(rel, text, is_test=is_test)
        if changed_lines is not None and file_findings:
            file_findings = [
                f for f in file_findings
                if (m := _FINDING_LINE_RE.match(f)) and int(m.group(1)) in changed_lines
            ]
        findings.extend(file_findings)

    non_test_texts = {
        rel: text
        for rel, text in file_texts.items()
        if not _is_test_source(rel) and not _is_generated_or_registry_source(rel, text)
    }
    if len(non_test_texts) >= 2:
        findings.extend(_check_intra_diff_duplication(non_test_texts, changed_by_file))
    return findings


_INLINE_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]+")
_INLINE_FILE_PREFIX_RE = re.compile(r"^(?:\S+|[^\s/]+/.+)\.[A-Za-z][A-Za-z0-9]{0,7}$", re.DOTALL)
_INLINE_QUALITY_RULES = (
    (r"^new file has ", "max-new-file-lines", "split into smaller modules"),
    (r"^appended ", "max-append-to-large-file", "extract new code to a helper module"),
    (r"^function '[^']+' has cyclomatic complexity ", "max-cyclomatic-complexity", "simplify branches or extract helpers"),
    (r"^function '[^']+' is \d+ lines \(max ", "max-function-lines", "split into smaller helpers"),
    (r"^await inside loop", "no-await-in-loop", "batch awaits or add sequential-ok:"),
    (r"^Mongoose \.find\(\)", "mongoose-find-limit", "add .limit() or a limit option"),
)


def _split_inline_finding(raw: str, rel: str) -> tuple[str, str, str, str, str]:
    """Split one raw quality finding into clean single-line `(file, line, detail, rule, hint)` fields.

    Findings without a leading `file:line:` prefix keep `rel` with no line number. Control chars
    collapse to spaces while file names keep brackets intact so dynamic route paths stay readable.
    """
    text = str(raw)
    file_raw, lineno, detail_raw = rel, "", text
    if rel and text.startswith(rel + ":"):
        rest = text[len(rel) + 1:]
        m = re.match(r"^(\d+):\s*(.*)$", rest, re.DOTALL)
        lineno, detail_raw = (m.group(1), m.group(2)) if m else ("", rest)
    else:
        prefix = re.match(r"^([^\s:]+\.[A-Za-z][A-Za-z0-9]{0,7}):(\d+):\s+(.*)$", text, re.DOTALL)
        if prefix is not None:
            file_raw, lineno, detail_raw = prefix.group(1), prefix.group(2), prefix.group(3)
        else:
            for m in re.finditer(r"(?<=[\s\S]):(\d+):\s*", text):
                cand_path = text[:m.start()]
                if not _INLINE_FILE_PREFIX_RE.match(cand_path):
                    continue
                cand = " ".join(_INLINE_CTRL_RE.sub(" ", text[m.end():]).split())
                if any(re.search(pat, cand) for pat, _, _ in _INLINE_QUALITY_RULES):
                    file_raw, lineno, detail_raw = cand_path, m.group(1), text[m.end():]
                    break
    detail = " ".join(_INLINE_CTRL_RE.sub(" ", detail_raw).split())
    rule, hint = next(
        ((r, h) for pat, r, h in _INLINE_QUALITY_RULES if re.search(pat, detail)),
        ("code-quality", "fix this quality guard finding"),
    )
    detail = detail.replace("[", "(").replace("]", ")")
    file_name = _INLINE_CTRL_RE.sub(" ", file_raw).strip() or "?"
    return (file_name, lineno, detail, rule, hint)


def _cap_inline_line(
    line: str,
    raw_prefix: str,
    raw_tail: str,
    max_chars: int,
    redact_fn: Callable[[str], str] | None,
) -> str:
    """Trim one already-redacted finding line to at most `max_chars` characters."""
    red_prefix = _INLINE_CTRL_RE.sub(" ", redact_fn(raw_prefix)) if redact_fn is not None else raw_prefix
    red_tail = _INLINE_CTRL_RE.sub(" ", redact_fn(raw_tail)) if redact_fn is not None else raw_tail
    keep_tail = f"...{red_tail}"
    head_len = max_chars - len(keep_tail)
    if line.startswith(red_prefix) and line.endswith(red_tail) and head_len > len(red_prefix):
        return line[:head_len] + keep_tail
    return line[:max_chars]


def check_file_quality_block(
    worktree: Path,
    rel: str,
    *,
    max_lines: int = 8,
    max_chars: int = 1200,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Run `check_code_quality` on one non-test file and format clean, bounded, redacted finding lines."""
    if max_lines <= 0 or max_chars <= 0 or _is_test_source(rel):
        return ""
    findings = check_code_quality(worktree, [rel])
    if not findings:
        return ""
    lines: list[str] = []
    used = 0
    for raw in findings:
        if len(lines) >= max_lines:
            break
        file_name, lineno, detail, rule, hint = _split_inline_finding(str(raw), rel)
        if not detail:
            continue
        loc = f"{file_name}:{lineno}" if lineno else file_name
        raw_prefix = f"[quality:{rule}] {loc}: "
        raw_tail = f" Hint: {hint}."
        line = f"{raw_prefix}{detail}.{raw_tail}"
        if redact_fn is not None:
            line = _INLINE_CTRL_RE.sub(" ", redact_fn(line))
        sep = 1 if lines else 0
        if used + sep + len(line) > max_chars:
            if lines:
                break
            line = _cap_inline_line(line, raw_prefix, raw_tail, max_chars, redact_fn)
        lines.append(line)
        used += sep + len(line)
    return "\n".join(lines)


_AUTOFIX_SUFFIXES = frozenset({".ts", ".tsx", ".js", ".jsx", ".json"})
ESLINT_TIMEOUT = 90          # the backend lint needs 28 s on an idle machine (2026-12-31)
_ESLINT_SUFFIXES = frozenset({".ts", ".tsx", ".js", ".jsx"})
_SOURCE_CODE_SUFFIXES = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".py", ".go", ".rs"})


def _enclosing_package_dir(wt_root: Path, file_path: Path) -> Path:
    """Return the nearest ancestor directory with `package.json` or `node_modules/.bin`, up to `wt_root`."""
    cur = file_path.parent
    while True:
        if (cur / "package.json").is_file() or (cur / "node_modules" / ".bin").is_dir():
            return cur
        if cur == wt_root or wt_root not in cur.parents:
            return wt_root
        cur = cur.parent


def _find_autofix_bin(
    wt_root: Path,
    pkg_dir: Path,
    tool_name: str,
    source_root: Path | None = None,
) -> str | None:
    """Locate `eslint` or `prettier` in package/root `node_modules/.bin`.

    When `source_root` is supplied, resolves strictly under `source_root` and outside
    `wt_root` (never executing agent-writable binaries inside the worktree).
    """
    wt_real = Path(os.path.realpath(wt_root))
    ancestors: list[Path] = []
    cur = pkg_dir
    while True:
        ancestors.append(cur)
        if cur == wt_root or wt_root not in cur.parents:
            break
        cur = cur.parent

    if source_root is not None:
        src_real = Path(os.path.realpath(source_root))
        if (
            src_real == wt_real
            or not src_real.is_dir()
            or src_real in wt_real.parents
            or wt_real in src_real.parents
        ):
            return None
        for anc in ancestors:
            try:
                rel_anc = anc.relative_to(wt_root)
            except ValueError:
                continue
            cand_raw = (src_real / rel_anc / "node_modules" / ".bin" / tool_name)
            cand = Path(os.path.realpath(cand_raw))
            if not (cand == src_real or src_real in cand.parents) or wt_real in cand.parents:
                continue
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        return None

    for anc in ancestors:
        cand = anc / "node_modules" / ".bin" / tool_name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _run_fixer(argv: list[str], wt_root: Path, pkg_dir: Path, rels: list[str], *, timeout: int, env: dict[str, str],
               source_root: Path | None, finished: tuple[int, ...], log: Callable[[str], None],
               allowed: Callable[[str], bool]) -> bool:
    """Run one tool that writes to `rels`. False when it did not finish: `log` then gets one line without tool output."""
    name = Path(argv[0]).name
    # The last step before the start of the tool. Put no other work between this check and the call.
    safe = [str((wt_root / r).relative_to(pkg_dir)) for r in rels if allowed(r)]
    if not safe:
        return True
    try:
        code = tool_fence.run([*argv, *safe], wt_root, cwd=pkg_dir, timeout=timeout, env=env, source_root=source_root,
                              text=False).returncode
    except tool_fence.FenceError as error:
        log(f"host autofix: {name} did not run: {error}")
        return False
    except subprocess.TimeoutExpired:
        log(f"host autofix: {name} passed its limit of {timeout} s on {len(safe)} file(s); the task continues without it")
        return False
    except OSError as error:
        log(f"host autofix: {name} did not start ({type(error).__name__}); the task continues without it")
        return False
    if code not in finished:
        log(f"host autofix: {name} stopped with exit {code} on {len(safe)} file(s); the task continues without it")
    return code in finished


def _may_format(root: Path, rel: str, owns: list[str], reads: list[str]) -> str | None:
    """The real place of `rel` in the worktree when the task may format it, else None. A folder can be a link, so
    the given name and the real place must both pass each rule."""
    real = Path(os.path.realpath(root / rel))
    if not real.is_relative_to(root):
        return None
    place = real.relative_to(root).as_posix()
    for name in (rel, place):
        if (any(p in (".git", "node_modules", "dist") for p in name.split("/")) or is_protected(name)
                or (owns and not wt.path_owned(name, owns)) or (reads and is_read_only_path(name, owns, reads))):
            return None
    return place


def _put_back(wt_root: Path, texts: dict[str, bytes], allowed: Callable[[str], bool]) -> None:
    for rel, data in texts.items():
        target = wt_root / rel
        try:
            if allowed(rel) and target.read_bytes() != data:
                target.write_bytes(data)
        except OSError:
            pass


def _kept(root: Path, log: Callable[[str], None]) -> bool:
    """Save the work before the host rewrites a file. False: the save failed, so the file stays as it is."""
    try:
        wt.save_work(root, "before the host formats")
    except wt.SaveError as error:
        log(f"host format: skipped: {error}")
        return False
    return True


def autofix_worktree_edits(
    worktree: Path,
    dirty_paths: Iterable[str],
    owns: Iterable[str] = (),
    *,
    reads: Iterable[str] = (),
    timeout: int = 30,
    eslint_timeout: int = ESLINT_TIMEOUT,
    source_root: Path | None = None,
    log: Callable[[str], None] = lambda _line: None,
) -> list[str]:
    """Run local `eslint --fix` and `prettier --write` on owned dirty JS/TS/JSON files.

    Strictly scoped to owned dirty `.ts`/`.tsx`/`.js`/`.jsx`/`.json` regular non-protected
    files that are not declared read-only in `reads`. Fail-safe and non-blocking when a
    binary is absent, times out, or exits non-zero. `log` gets one line for a tool that did not finish.
    Each path is checked again immediately before each tool: a folder can become a link at any time.
    Returns sorted repository-relative paths whose contents changed.
    """
    wt_root = Path(worktree).resolve()
    if not wt_root.is_dir():
        return []
    is_git_wt = (wt_root / ".git").exists()
    owns_list = [p for p in owns if isinstance(p, str) and p.strip()]
    reads_list = [p for p in reads if isinstance(p, str) and p.strip()]

    def allowed(rel: str) -> bool:
        """True when the task may format `rel` as a whole file."""
        place = _may_format(wt_root, rel, owns_list, reads_list)
        if place is None:
            return False
        # Never whole-file reformat pre-existing tracked files in a git worktree:
        # whole-file Prettier/ESLint wrapping bloats large legacy files past
        # MAX_APPEND_TO_LARGE_FILE and breaks regex-pinned boot-chain source specs.
        return not (is_git_wt and any(_git_head_line_count(wt_root, n, ref="HEAD") is not None for n in (rel, place)))

    by_pkg: dict[Path, list[str]] = {}
    seen: set[str] = set()
    for raw in dirty_paths:
        rel = wt._strip_dot_slash(str(raw or "").strip().replace("\\", "/"))
        if not rel or rel in seen:
            continue
        seen.add(rel)
        target = wt_root / rel
        if not target.is_file() or target.is_symlink():
            continue
        if target.suffix.lower() not in _AUTOFIX_SUFFIXES:
            continue
        if not allowed(rel):
            continue
        pkg_dir = _enclosing_package_dir(wt_root, target)
        by_pkg.setdefault(pkg_dir, []).append(rel)

    if not by_pkg or ((is_git_wt or wt.task_git(wt_root)) and not _kept(wt_root, log)):
        return []

    modified: list[str] = []
    for pkg_dir, rels in by_pkg.items():
        before_bytes: dict[str, bytes] = {}
        valid_json_before: dict[str, bool] = {}
        for rel in rels:
            target = wt_root / rel
            if not allowed(rel):
                continue
            try:
                data = target.read_bytes()
            except OSError:
                continue
            before_bytes[rel] = data
            if target.suffix.lower() == ".json":
                try:
                    json.loads(data.decode("utf-8"))
                    valid_json_before[rel] = True
                except Exception:
                    valid_json_before[rel] = False

        active_rels = [r for r in rels if r in before_bytes]
        if not active_rels:
            continue

        eslint_bin = _find_autofix_bin(wt_root, pkg_dir, "eslint", source_root=source_root)
        prettier_bin = _find_autofix_bin(wt_root, pkg_dir, "prettier", source_root=source_root)

        eslint_rels = [r for r in active_rels if (wt_root / r).suffix.lower() in _ESLINT_SUFFIXES]
        # An abort or a timeout can leave a part of a file, so the text from before the lint comes back.
        if eslint_bin and not _run_fixer([eslint_bin, "--fix"], wt_root, pkg_dir, eslint_rels, timeout=eslint_timeout,
                                         env=wt.host_tool_env(), source_root=source_root, finished=(0, 1), log=log,
                                         allowed=allowed):
            _put_back(wt_root, {r: before_bytes[r] for r in eslint_rels}, allowed)
        if prettier_bin:
            _run_fixer([prettier_bin, "--write"], wt_root, pkg_dir, active_rels, timeout=timeout,
                       env=wt._host_env(), source_root=source_root, finished=(0, 1, 2), log=log, allowed=allowed)

        for rel in active_rels:
            target = wt_root / rel
            if not allowed(rel):
                continue
            try:
                after = target.read_bytes()
            except OSError:
                continue
            if after == before_bytes[rel]:
                continue
            # Fail-safe rollback if a tool truncated a non-empty file or broke valid JSON.
            broken = (len(before_bytes[rel]) > 0 and len(after) == 0)
            if not broken and valid_json_before.get(rel):
                try:
                    json.loads(after.decode("utf-8"))
                except Exception:
                    broken = True
            if broken:
                _put_back(wt_root, {rel: before_bytes[rel]}, allowed)
                continue
            modified.append(rel)

    return sorted(modified)


def _format_text(prettier: str, pkg_dir: Path, name: Path, text: str, root: Path, source_root: Path | None,
                 log: Callable[[str], None]) -> str | None:
    try:
        proc = tool_fence.run([prettier, "--stdin-filepath", str(name)], root, cwd=pkg_dir, stdin=text, timeout=60,
                              env=wt._host_env(), source_root=source_root)
    except tool_fence.FenceError as error:
        log(f"host reformat check: prettier did not run: {error}")
        return None
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 and proc.stdout else None


def undo_reformatting(worktree: Path, base_ref: str, owns: Iterable[str] = (), *,
                      reads: Iterable[str] = (), source_root: Path | None = None,
                      log: Callable[[str], None] = lambda _line: None) -> list[str]:
    """Remove whole-file reformatting of old files and keep every real edit. Return the changed paths.

    Most old files do not follow the formatter. An agent that formats one adds hundreds of lines, and
    the size rule then rejects a small edit (2026-12-24: four tasks, 5 to 23 attempts). A file is
    rewritten only when the formatter gives the same text for the old and the new content, which
    proves that only the layout differs."""
    root = Path(worktree).resolve()
    base = wt.git(root, "merge-base", base_ref, "HEAD", check=False).strip()
    if not base:
        return []
    owns_list = [p for p in owns if isinstance(p, str) and p.strip()]
    reads_list = [p for p in reads if isinstance(p, str) and p.strip()]
    done: list[str] = wt.drop_install_state(root, base, owns_list)
    kept = False
    for line in wt.git(root, "diff", "--numstat", "--no-renames", base, check=False).splitlines():
        added, rel = line.split("\t")[0], line.split("\t")[-1]
        path = root / rel
        if (not added.isdigit() or int(added) <= 40 or path.suffix.lower() not in {".ts", ".tsx"}
                or path.is_symlink() or not path.is_file() or _may_format(root, rel, owns_list, reads_list) is None):
            continue
        pkg = _enclosing_package_dir(root, path)
        prettier = _find_autofix_bin(root, pkg, "prettier", source_root=source_root)
        show = subprocess.run(["git", *wt.HOST_CONFIG, "-C", str(root), "show", f"{base}:{rel}"],
                              capture_output=True, stdin=subprocess.DEVNULL, env=wt.task_env(root), check=False)
        if not prettier or show.returncode:
            continue
        try:
            old, new = show.stdout.decode("utf-8"), path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        old_fmt, new_fmt = (_format_text(prettier, pkg, path, t, root, source_root, log) for t in (old, new))
        if old_fmt is None or new_fmt is None or old_fmt == old:
            continue
        with tempfile.TemporaryDirectory(prefix="jbi-fmt-") as tmp:
            names = [Path(tmp) / n for n in ("old", "base", "new")]
            for name, text in zip(names, (old, old_fmt, new_fmt)):
                name.write_text(text, encoding="utf-8")
            merged = subprocess.run(["git", "merge-file", "-p", "-q", "--theirs", *map(str, names)],
                                    capture_output=True, text=True, check=False).stdout
        before = len(new.splitlines()) - len(old.splitlines())
        if (merged and merged != new and len(merged.splitlines()) - len(old.splitlines()) < before
                and _format_text(prettier, pkg, path, merged, root, source_root, log) == new_fmt
                and _may_format(root, rel, owns_list, reads_list) is not None      # the formatter can move a folder
                and (kept := kept or _kept(root, log))):
            path.write_text(merged, encoding="utf-8")
            done.append(rel)
    return done


def _resolve_methodology_base(
    wt_root: Path,
    task: dict | None,
    base_branch: str | None = None,
) -> str | None:
    """Resolve the best git base ref to diff `HEAD` against for mechanical methodology checks."""
    candidates: list[str] = []
    if base_branch:
        b = base_branch.strip()
        if b and not b.startswith("origin/") and len(b) < 40:
            candidates.append(f"origin/{b}")
        if b:
            candidates.append(b)
    if isinstance(task, dict):
        for key in ("base_branch", "base_commit", "base"):
            val = task.get(key)
            if isinstance(val, str) and val.strip():
                v = val.strip()
                if not v.startswith("origin/") and len(v) < 40:
                    candidates.append(f"origin/{v}")
                candidates.append(v)
    candidates.extend(["origin/develop", "develop", "origin/main", "main"])
    seen: set[str] = set()
    for ref in candidates:
        if ref in seen:
            continue
        seen.add(ref)
        if wt.head(wt_root, ref):
            return ref
    return None


def _path_declared(path: str, patterns: Iterable[str]) -> bool:
    """Return True when `path` directly matches an entry, directory prefix, or glob in `patterns`."""
    return wt._path_declared(path, patterns)


def is_read_only_path(path: str, owns: Iterable[str] = (), reads: Iterable[str] = ()) -> bool:
    """Return True when `path` matches `reads` and is not explicitly declared in `owns`."""
    return wt.is_read_only_path(path, owns, reads)


def check_mechanical_methodology(
    worktree: Path,
    task: dict | None,
    owns: Iterable[str] = (),
    *,
    base_branch: str | None = None,
    reads: Iterable[str] = (),
) -> list[str]:
    """Run deterministic host mechanical methodology checks on a committed task worktree.

    Verifies:
    1. Valid git worktree and readable HEAD commit.
    2. Clean working tree and no unfinished merge.
    3. Zero git conflict markers across tracked and dirty files.
    4. Non-empty diff against base.
    5. Only owned paths (and never read-only `reads` paths) changed against base.
    6. Static AST code quality gate (`check_code_quality`) clean on branch diff.
    7. Test coverage presence when non-test source files changed.
    """
    findings: list[str] = []
    wt_root = Path(worktree)
    if not wt_root.is_dir() or not (wt_root / ".git").exists():
        return [f"invalid git worktree: {wt_root}"]
    try:
        wt.git(wt_root, "rev-parse", "--git-dir")
    except wt.GitError as exc:
        return [f"invalid git worktree metadata: {exc}"]
    head_sha = wt.head(wt_root, "HEAD")
    if not head_sha:
        return ["missing valid HEAD commit in worktree"]

    if wt.merge_in_progress(wt_root):
        findings.append("unfinished git merge in progress (MERGE_HEAD present)")

    dirty = [
        p for p in wt.dirty_paths(wt_root)
        if p != ".yarn/install-state.gz" and not p.endswith("/.yarn/install-state.gz")
    ]
    if dirty:
        findings.append(f"working tree is not clean: uncommitted changes in {', '.join(dirty[:10])}")

    markers = list(dict.fromkeys([
        *wt.has_conflict_markers(wt_root),
        *(wt.has_conflict_markers(wt_root, dirty) if dirty else []),
    ]))
    if markers:
        findings.append(f"unresolved conflict markers in {', '.join(markers[:10])}")

    base_ref = _resolve_methodology_base(wt_root, task, base_branch=base_branch)
    changed_files: list[str] = []
    if base_ref:
        raw_changed = wt.git(wt_root, "diff", "--name-only", f"{base_ref}...HEAD", check=False)
        changed_files = [p.strip() for p in raw_changed.splitlines() if p.strip()]
        if not changed_files:
            findings.append(f"empty diff against {base_ref}: HEAD ({head_sha[:9]}) has no committed changes")
    else:
        raw_changed = wt.git(wt_root, "show", "--name-only", "--pretty=format:", "HEAD", check=False)
        changed_files = [p.strip() for p in raw_changed.splitlines() if p.strip()]
        if not changed_files:
            findings.append(f"empty commit at HEAD ({head_sha[:9]})")

    owns_list = [p for p in owns if isinstance(p, str) and p.strip()]
    if not owns_list and isinstance(task, dict):
        owns_list = [p for p in (task.get("owns") or ()) if isinstance(p, str) and p.strip()]
    reads_list = [p for p in reads if isinstance(p, str) and p.strip()]
    if not reads_list and isinstance(task, dict):
        reads_list = [p for p in (task.get("reads") or ()) if isinstance(p, str) and p.strip()]

    if changed_files:
        unowned: list[str] = []
        if owns_list:
            unowned = [p for p in changed_files if not wt.path_owned(p, owns_list)]
        if reads_list:
            for p in changed_files:
                if p not in unowned and is_read_only_path(p, owns_list, reads_list):
                    unowned.append(p)
        if unowned:
            findings.append(f"modified unowned path(s) vs {base_ref or 'base'}: {', '.join(unowned[:10])}")

    if changed_files:
        quality_base = base_ref or "HEAD~1"
        if quality_base == "HEAD~1" and not wt.head(wt_root, "HEAD~1"):
            quality_base = "HEAD"
        findings.extend(check_code_quality(wt_root, changed_files, base_ref=quality_base))

        non_test_sources = [
            p for p in changed_files
            if Path(p).suffix.lower() in _SOURCE_CODE_SUFFIXES
            and not p.endswith(".d.ts")
            and not _is_test_source(p)
        ]
        no_tests_ok = bool(isinstance(task, dict) and task.get("no_tests_ok"))
        if non_test_sources and not no_tests_ok and not any(_is_test_source(p) for p in changed_files):
            findings.append(
                f"missing test coverage: non-test source file(s) changed without test files in diff "
                f"({', '.join(non_test_sources[:5])})"
            )

    return findings


def validate_worktree_edits(
    worktree: Path, owns: Iterable[str] = (), *, reads: Iterable[str] = (), log: Callable[[str], None] = _say,
) -> list[str]:
    """Validate ownership (including read-only `reads` paths), fast syntax, and static code quality."""
    errors: list[str] = []
    owns_list = [p for p in owns if isinstance(p, str) and p.strip()]
    reads_list = [p for p in reads if isinstance(p, str) and p.strip()]
    dirty = wt.dirty_paths(worktree)
    restored = False
    for rel in list(dirty):
        if (rel == ".yarn/install-state.gz" or rel.endswith("/.yarn/install-state.gz")) \
                and (not owns_list or not wt.path_owned(rel, owns_list)):
            wt.git(worktree, "checkout", "--", rel, check=False)
            restored = True
    if restored:
        dirty = wt.dirty_paths(worktree)
    unowned: list[str] = []
    if owns_list:
        unowned = [p for p in dirty if not wt.path_owned(p, owns_list)]
    if reads_list:
        for p in dirty:
            if p not in unowned and is_read_only_path(p, owns_list, reads_list):
                unowned.append(p)
    if unowned:
        errors.append(f"modified unowned path {', '.join(unowned)}")
    for rel in dirty:
        syntax_err = check_syntax(worktree / rel, log) if _inside(worktree, worktree / rel) else None
        if syntax_err:
            errors.append(syntax_err)
    errors.extend(check_code_quality(worktree, dirty))
    return errors
