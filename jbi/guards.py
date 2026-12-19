"""Structural error-prevention guards for smaller models (structural checks).

Catch syntax errors, destructive file truncations, invalid JSON, and edit-string
mismatches in milliseconds instead of waiting for a 10-minute test suite to fail.
"""

from __future__ import annotations

import ast
import difflib
import fnmatch
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

from . import worktrees as wt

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


def check_syntax(path: Path) -> str | None:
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
            proc = subprocess.run([node, "--check", str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if proc.returncode != 0:
                first = (proc.stderr or proc.stdout).strip().splitlines()[:3]
                return f"{path.name}: JS syntax error: {' | '.join(first)}"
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


MAX_FUNCTION_LINES = 100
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
    ".e2e-spec.ts", "_test.py",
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


def _is_test_source(rel: str) -> bool:
    clean = rel.replace("\\", "/").lstrip("./")
    parts = clean.split("/")
    if any(p in _TEST_DIR_PARTS for p in parts[:-1]):
        return True
    name = parts[-1]
    return name.startswith("test_") or name.endswith(_TEST_SUFFIXES)


def _strip_ts_literals(text: str) -> str:
    return _TS_STRING_OR_COMMENT_RE.sub(" ", text)


def _git_head_line_count(worktree: Path, rel: str) -> int | None:
    if not (worktree / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(worktree), "show", f"HEAD:{rel}"],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False,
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
        if not is_test and isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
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

    if is_test:
        return findings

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
                if not loop_comment_ok and "sequential-ok:" not in lines[j]:
                    findings.append(
                        f"{rel}:{j + 1}: await inside loop without '// sequential-ok:' comment"
                    )
            if entered and brace_depth <= 0:
                break
            if not entered and j > idx + 2:
                break

    # Check Mongoose .find( without .limit(
    for idx, raw_line in enumerate(lines):
        cleaned = _strip_ts_literals(raw_line)
        if ".find(" not in cleaned:
            continue
        window = "\n".join(lines[idx:min(n, idx + 6)])
        stmt = _strip_ts_literals(window).split(";", 1)[0]
        if ".limit(" not in stmt:
            findings.append(f"{rel}:{idx + 1}: Mongoose .find() without .limit()")
    return findings


def _top_package(rel: str) -> str:
    return rel.split("/", 1)[0] if "/" in rel else ""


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
        for lineno, raw in enumerate(file_texts[rel].splitlines(), start=1):
            if changed_set is not None and lineno not in changed_set:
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


def _git_changed_line_numbers(worktree: Path, rel: str) -> set[int] | None:
    """Return 1-based line numbers added or modified vs HEAD for `rel`, or None if untracked/unavailable."""
    try:
        diff = wt.git(worktree, "diff", "-U0", "HEAD", "--", rel, check=False)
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


def check_code_quality(worktree: Path, changed_paths: Iterable[str]) -> list[str]:
    """Run deterministic AST/static quality gates on changed/added .ts, .tsx, and .py files."""
    findings: list[str] = []
    file_texts: dict[str, str] = {}
    changed_by_file: dict[str, set[int] | None] = {}
    for rel in changed_paths:
        path = worktree / rel
        if not path.is_file():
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
        old_lines = _git_head_line_count(worktree, rel)
        changed_lines = _git_changed_line_numbers(worktree, rel) if old_lines is not None else None
        changed_by_file[rel] = changed_lines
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
        is_test = _is_test_source(rel)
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

    non_test_texts = {rel: text for rel, text in file_texts.items() if not _is_test_source(rel)}
    if len(non_test_texts) >= 2:
        findings.extend(_check_intra_diff_duplication(non_test_texts, changed_by_file))
    return findings


def validate_worktree_edits(worktree: Path, owns: Iterable[str] = ()) -> list[str]:
    """Validate ownership, fast syntax, and static code quality across all dirty paths in `worktree`."""
    errors: list[str] = []
    owns_list = [p for p in owns if isinstance(p, str) and p.strip()]
    dirty = wt.dirty_paths(worktree)
    restored = False
    for rel in list(dirty):
        if (rel == ".yarn/install-state.gz" or rel.endswith("/.yarn/install-state.gz")) \
                and (not owns_list or not wt.path_owned(rel, owns_list)):
            wt.git(worktree, "checkout", "--", rel, check=False)
            restored = True
    if restored:
        dirty = wt.dirty_paths(worktree)
    if owns_list:
        unowned = [p for p in dirty if not wt.path_owned(p, owns_list)]
        if unowned:
            errors.append(f"modified unowned path {', '.join(unowned)}")
    for rel in dirty:
        syntax_err = check_syntax(worktree / rel)
        if syntax_err:
            errors.append(syntax_err)
    errors.extend(check_code_quality(worktree, dirty))
    return errors
