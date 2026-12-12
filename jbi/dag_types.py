"""Generate TypeScript types for the schema v2 DAG from `data/dag.schema.json`.

The JSON file stays the stored format; this module gives a TS or JS tool (the outcome deck, a query
script) exact types with no second hand-written copy. `python3 -m jbi.dag_types` rewrites
`data/dag.d.ts`; `tests/test_dag_types.py` refuses a `dag.d.ts` that differs from the generated text.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, TypedDict

from .schema_check import SCHEMA_PATH

FEATURE_REQUIRED_FIELDS = ("id", "title", "tasks", "e2e_acceptance", "test_surface")


class FeatureSpec(TypedDict):
    id: str
    title: str
    tasks: list[str]
    e2e_acceptance: str
    test_surface: str

OUT_PATH = SCHEMA_PATH.with_name("dag.d.ts")
HEADER = ("// GENERATED from dag.schema.json by `python3 -m jbi.dag_types`. Do not edit by hand.\n"
          "// A list section that holds nothing holds exactly one None entry: [{ none: \"<reason>\" }].\n")


def _name(ref_or_key: str) -> str:
    key = ref_or_key.rsplit("/", 1)[-1]
    return "".join(part[:1].upper() + part[1:] for part in re.split(r"[_\-]", key))


def _ts(schema: dict[str, Any], indent: str = "") -> str:
    if "$ref" in schema:
        return _name(schema["$ref"])
    if "const" in schema:
        return json.dumps(schema["const"])
    if "enum" in schema:
        return " | ".join(json.dumps(v) for v in schema["enum"])
    if "oneOf" in schema:
        return " | ".join(_ts(s, indent) for s in schema["oneOf"])
    kind = schema.get("type")
    if isinstance(kind, list):
        return " | ".join(_ts({**schema, "type": k}, indent) for k in kind)
    if kind == "string":
        return "string"
    if kind in ("integer", "number"):
        return "number"
    if kind == "boolean":
        return "boolean"
    if kind == "null":
        return "null"
    if kind == "array":
        item = _ts(schema.get("items", {}), indent)
        return f"Array<{item}>"
    if kind == "object" or "properties" in schema:
        return _object(schema, indent)
    return "unknown"


def _object(schema: dict[str, Any], indent: str) -> str:
    required = set(schema.get("required", ()))
    inner = indent + "  "
    lines = ["{"]
    for key, sub in schema.get("properties", {}).items():
        prop = key if re.fullmatch(r"[A-Za-z_$][\w$]*", key) else json.dumps(key)
        lines.append(f"{inner}{prop}{'' if key in required else '?'}: {_ts(sub, inner)};")
    if schema.get("additionalProperties") is not False:
        lines.append(f"{inner}[key: string]: unknown;")
    lines.append(indent + "}")
    return "\n".join(lines)


def generate(schema: dict[str, Any] | None = None) -> str:
    schema = schema or json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    out = [HEADER]
    for key, sub in schema.get("$defs", {}).items():
        body = _ts(sub)
        keyword = "interface" if body.startswith("{") else "type"
        sep = " " if keyword == "interface" else " = "
        out.append(f"export {keyword} {_name(key)}{sep}{body}{'' if keyword == 'interface' else ';'}\n")
    out.append(f"export interface Dag {_object(schema, '')}\n")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    text = generate()
    if argv and argv[0] == "--check":
        same = OUT_PATH.exists() and OUT_PATH.read_text(encoding="utf-8") == text
        print("dag.d.ts is current" if same else "dag.d.ts is stale; run python3 -m jbi.dag_types")
        return 0 if same else 1
    OUT_PATH.write_text(text, encoding="utf-8")
    print(f"wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
