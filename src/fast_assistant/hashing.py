"""Canonical JSON and domain-separated content hashing.

One canonicalization contract for artifacts, state fingerprints, provenance
records and record/replay keys:

- sorted keys, compact separators, UTF-8, finite JSON numbers only;
- Pydantic models are traversed recursively field-by-field; models may declare
  ``transient_fields`` (volatile timestamps/ids) to exclude from hashing;
- ``content_hash`` is bare sha256 hex; ``domain_hash`` prefixes ``sha256:`` and
  hashes a domain prefix together with the canonical JSON; verification uses
  ``hmac.compare_digest``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from datetime import date, datetime, time
from enum import Enum
from typing import Any

from pydantic import BaseModel

CANONICAL_SCHEME = "fast_assistant-canonical-v1"
HASH_PREFIX = "sha256:"

STATE_DOMAIN = "fast_assistant-state-v1"
PROVENANCE_RECORD_DOMAIN = "fast_assistant-provenance-v1"
LLM_CALL_DOMAIN = "fast_assistant-llm-call-v1"
TOOL_CALL_DOMAIN = "fast_assistant-tool-call-v1"
OUTBOX_ACTION_DOMAIN = "fast_assistant-outbox-action-v1"


class CanonicalizationError(TypeError):
    """A value cannot be represented in the canonical JSON profile."""


def _transient_fields(value: Any) -> set[str]:
    names = getattr(type(value), "transient_fields", ()) or ()
    return {str(name) for name in names}


def _model_payload(value: BaseModel) -> dict[str, Any]:
    excluded = _transient_fields(value)
    payload: dict[str, Any] = {}
    for name in type(value).model_fields:
        if name in excluded:
            continue
        payload[name] = getattr(value, name)
    extra = getattr(value, "model_extra", None)
    if extra:
        for name, item in extra.items():
            if name not in excluded and name not in payload:
                payload[name] = item
    return payload


def _dataclass_payload(value: Any) -> dict[str, Any]:
    excluded = _transient_fields(value)
    payload: dict[str, Any] = {}
    for item in dataclass_fields(value):
        if item.name in excluded or item.metadata.get("transient"):
            continue
        payload[item.name] = getattr(value, item.name)
    return payload


def canonicalize(value: Any) -> Any:
    """Normalize supported values into canonical JSON-compatible structures.

    Recursively handles mappings, sequences, sets, enums, dates/times, bytes,
    dataclasses and Pydantic models. Pydantic ``transient_fields``/ClassVar and
    dataclass ``transient_fields`` or ``field(metadata={"transient": True})``
    are excluded at every nesting level.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Enum):
        return canonicalize(value.value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise CanonicalizationError("NaN and Infinity are not canonical JSON")
        return value
    if isinstance(value, BaseModel):
        return canonicalize(_model_payload(value))
    if is_dataclass(value) and not isinstance(value, type):
        return canonicalize(_dataclass_payload(value))
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            key_text = key if isinstance(key, str) else str(key)
            if key_text in result:
                raise CanonicalizationError(
                    f"mapping keys collide after string conversion: {key_text!r}"
                )
            result[key_text] = canonicalize(item)
        return result
    if isinstance(value, (list, tuple)):
        return [canonicalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [canonicalize(item) for item in value]
        return sorted(
            items,
            key=lambda item: json.dumps(
                item,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ),
        )
    raise CanonicalizationError(
        f"cannot canonicalize value of type {type(value).__name__}; "
        "convert it to JSON-safe data or a Pydantic model"
    )


def canonical_json(value: Any) -> str:
    """Return canonical JSON text (sorted keys, compact, finite numbers)."""
    return json.dumps(
        canonicalize(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def content_hash(value: Any, *, domain: str | None = None) -> str:
    """Bare sha256 hex of canonical JSON, optionally domain-separated."""
    payload = canonical_json(value)
    if domain is not None:
        payload = f"{domain}\n{payload}"
    return sha256_hex(payload)


def domain_hash(domain: str, value: Any) -> str:
    """Prefixed ``sha256:<hex>`` digest of canonical JSON under a domain."""
    return f"{HASH_PREFIX}{content_hash(value, domain=domain)}"


def verify_domain_hash(digest: str, domain: str, value: Any) -> bool:
    """Constant-time verification that ``digest`` matches domain_hash."""
    return hmac.compare_digest(digest, domain_hash(domain, value))


__all__ = [
    "CANONICAL_SCHEME",
    "HASH_PREFIX",
    "LLM_CALL_DOMAIN",
    "OUTBOX_ACTION_DOMAIN",
    "PROVENANCE_RECORD_DOMAIN",
    "STATE_DOMAIN",
    "TOOL_CALL_DOMAIN",
    "CanonicalizationError",
    "canonical_json",
    "canonicalize",
    "content_hash",
    "domain_hash",
    "sha256_hex",
    "verify_domain_hash",
]
