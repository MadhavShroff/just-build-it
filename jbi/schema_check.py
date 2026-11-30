"""A standard-library validator for the JSON Schema subset that `jbi/data/dag.schema.json` uses.

JBI imports only the standard library (SPEC.md, Requirements), so the package cannot import
`jsonschema`. This module implements exactly the keywords the DAG schema uses and REFUSES a schema
that uses any other keyword, so a schema edit can never be silently ignored. A test runs the real
`jsonschema` package, when it is installed, over the same documents and requires the same verdicts.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

SCHEMA_PATH = Path(__file__).with_name("data") / "dag.schema.json"

# Annotation keywords carry no assertion. Every other keyword must be implemented below.
ANNOTATIONS = {"$schema", "$id", "title", "description", "$defs"}
ASSERTIONS = {"$ref", "type", "const", "enum", "pattern", "minLength", "maxLength", "minItems",
              "maxItems", "minimum", "items", "required", "properties", "additionalProperties",
              "oneOf", "if", "then"}

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


class SchemaError(Exception):
    """The schema itself uses a keyword this validator does not implement."""


def _check_keywords(node: Any, where: str = "#") -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key not in ANNOTATIONS and key not in ASSERTIONS:
                raise SchemaError(f"schema keyword '{key}' at {where} is not implemented")
            if key in ("properties", "$defs"):
                for name, sub in value.items():
                    _check_keywords(sub, f"{where}/{key}/{name}")
            elif key in ("items", "if", "then", "additionalProperties") and isinstance(value, dict):
                _check_keywords(value, f"{where}/{key}")
            elif key == "oneOf":
                for i, sub in enumerate(value):
                    _check_keywords(sub, f"{where}/oneOf/{i}")


@lru_cache(maxsize=1)
def load_schema() -> dict[str, Any]:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    _check_keywords(schema)
    return schema


def _equal(a: Any, b: Any) -> bool:
    # JSON Schema equality: true is not 1, and 1 equals 1.0.
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def _resolve(root: dict, ref: str) -> dict:
    if not ref.startswith("#/"):
        raise SchemaError(f"only local $ref is supported, not '{ref}'")
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def _errors(value: Any, schema: dict, root: dict, path: str) -> Iterator[str]:
    if "$ref" in schema:
        yield from _errors(value, _resolve(root, schema["$ref"]), root, path)
    if "type" in schema:
        allowed = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_TYPES[t](value) for t in allowed):
            yield f"{path}: expected {' or '.join(allowed)}"
            return
    if "const" in schema and not _equal(value, schema["const"]):
        yield f"{path}: must equal {json.dumps(schema['const'])}"
    if "enum" in schema and not any(_equal(value, e) for e in schema["enum"]):
        yield f"{path}: must be one of {', '.join(json.dumps(e) for e in schema['enum'])}"
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            yield f"{path}: shorter than {schema['minLength']} characters"
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            yield f"{path}: longer than {schema['maxLength']} characters"
        if "pattern" in schema and not re.search(schema["pattern"], value):
            yield f"{path}: does not match {schema['pattern']}"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            yield f"{path}: less than {schema['minimum']}"
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            yield f"{path}: fewer than {schema['minItems']} item(s)"
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            yield f"{path}: more than {schema['maxItems']} item(s)"
        if isinstance(schema.get("items"), dict):
            for i, item in enumerate(value):
                yield from _errors(item, schema["items"], root, f"{path}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                yield f"{path}: missing required field '{name}'"
        for name, sub in value.items():
            if name in props:
                yield from _errors(sub, props[name], root, f"{path}.{name}")
            elif schema.get("additionalProperties") is False:
                yield f"{path}: unknown field '{name}'"
    if "oneOf" in schema:
        results = [list(_errors(value, sub, root, path)) for sub in schema["oneOf"]]
        passing = [r for r in results if not r]
        if len(passing) != 1:
            if not passing:
                best = min(results, key=len)
                yield from best if len(results) == 1 else [f"{path}: matches no allowed form; nearest: {best[0]}"]
            else:
                yield f"{path}: matches {len(passing)} forms, exactly one is allowed"
    if "if" in schema and not list(_errors(value, schema["if"], root, path)):
        if "then" in schema:
            yield from _errors(value, schema["then"], root, path)


def errors(document: Any, schema: dict | None = None) -> list[str]:
    """Return every schema violation in `document`, as `<json path>: <reason>` lines."""
    root = schema if schema is not None else load_schema()
    if schema is not None:
        _check_keywords(root)
    return list(_errors(document, root, root, "$"))
