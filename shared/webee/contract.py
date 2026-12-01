"""Contract checks between the mirrored models and real website responses.

Response models ignore unknown fields at runtime. Contract tests call
`find_unknown_fields` on recorded responses so a field added by the website
is noticed (and mirrored) instead of silently dropped.
"""

from __future__ import annotations

import types
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel


def find_unknown_fields(model: type[BaseModel], data: Any, path: str = "$") -> list[str]:
    """JSON paths present in `data` but not declared by `model` (recursively)."""
    if not isinstance(data, dict):
        return []
    known: dict[str, Any] = {}
    for name, field in model.model_fields.items():
        known[field.alias or name] = field.annotation
    found: list[str] = []
    for key, value in data.items():
        if key not in known:
            found.append(f"{path}.{key}")
            continue
        found.extend(_walk(known[key], value, f"{path}.{key}"))
    return found


def _walk(annotation: Any, value: Any, path: str) -> list[str]:
    if value is None:
        return []
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        results = [_walk(arg, value, path) for arg in get_args(annotation) if arg is not type(None)]
        return min(results, key=len) if results else []
    if origin is list and isinstance(value, list):
        (inner,) = get_args(annotation) or (Any,)
        return [p for i, item in enumerate(value) for p in _walk(inner, item, f"{path}[{i}]")]
    if origin is dict and isinstance(value, dict):
        args = get_args(annotation)
        inner = args[1] if len(args) == 2 else Any
        return [p for k, item in value.items() for p in _walk(inner, item, f"{path}.{k}")]
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return find_unknown_fields(annotation, value, path)
    return []
