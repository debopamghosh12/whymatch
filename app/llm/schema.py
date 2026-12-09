"""Pydantic model -> JSON schema for provider-enforced ("strict") structured output.

Strict mode (Groq, OpenAI) needs every property listed in `required` and
`additionalProperties: false` on every object. Fields that default to None become
nullable; fields with another default are simply required (the model must give a value).
Length/count limits and defaults are dropped from the sent schema (support varies by
provider); pydantic still validates the reply against the full model.

Free-form objects (dict[str, Any]) can't be strict: `NotStrictCompatible` is raised and
the caller falls back to JSON object mode.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

_DROP = {"default", "title", "maxItems", "minItems", "maxLength", "minLength", "description"}


class NotStrictCompatible(ValueError):
    pass


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    return _strict(model.model_json_schema())


def _strict(node: Any) -> Any:
    if isinstance(node, list):
        return [_strict(x) for x in node]
    if not isinstance(node, dict):
        return node
    if node.get("type") == "object" and "properties" not in node:
        raise NotStrictCompatible("free-form object (dict) in schema")
    out = {k: _strict(v) for k, v in node.items() if k not in _DROP}
    if out.get("type") == "object":
        required = set(node.get("required", []))
        props = {}
        for name, prop in out["properties"].items():
            original = node["properties"][name]
            # nullable only when the default is None (default_factory lists etc. have no "default" key)
            optional_none = name not in required and "default" in original and original["default"] is None
            if optional_none and not _nullable(prop):
                prop = {"anyOf": [prop, {"type": "null"}]}
            props[name] = prop
        out["properties"] = props
        out["required"] = list(props)
        out["additionalProperties"] = False
    return out


def _nullable(prop: dict[str, Any]) -> bool:
    if prop.get("type") == "null":
        return True
    return any(isinstance(p, dict) and p.get("type") == "null" for p in prop.get("anyOf", []))
