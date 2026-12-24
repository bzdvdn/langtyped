"""Deterministic, schema-aware state fingerprints."""

from __future__ import annotations

import hmac
from collections.abc import Mapping
from typing import Any

from ..hashing import (
    STATE_DOMAIN,
    CanonicalizationError,
    canonical_json,
    canonicalize,
    content_hash,
)
from ..outbox import OUTBOX_CHANNEL
from ..state.channels import (
    PROVENANCE_CHANNEL,
    SIDECAR_PROVENANCE_MODE,
    sidecar_heads,
    type_label,
)
from .provenance_normalize import canonical_provenance_records
from .schema import schema_fields


def state_hash(
    state: Mapping[str, Any] | Any,
    state_schema: type[Any],
    *,
    include_provenance: bool = False,
    include_outbox: bool = False,
    exclude_fields: tuple[str, ...] = (),
) -> str:
    """Stable sha256 fingerprint of the business state against its schema.

    By default only declared user fields are hashed. Set
    ``include_provenance``/``include_outbox`` (or use :func:`audit_hash`) to
    fold the normalized/sorted audit channels into the fingerprint; sidecar
    provenance contributes its compact committed-heads ledger. Timestamps and
    LangGraph task/checkpoint ids never affect the result.
    """
    fields = schema_fields(state_schema)
    excluded = set(exclude_fields) | {PROVENANCE_CHANNEL}
    if not include_outbox:
        excluded.add(OUTBOX_CHANNEL)
    definitions: list[dict[str, Any]] = []
    values: list[dict[str, Any]] = []
    for name, field in sorted(fields.items()):
        if name in excluded:
            continue
        raw = (
            state.get(name)
            if isinstance(state, Mapping)
            else getattr(state, name, None)
        )
        definitions.append(
            {
                "channel": name,
                "type": type_label(field.element_type),
                "collection": field.collection,
            }
        )
        canonical_value = canonicalize(raw)
        if name == OUTBOX_CHANNEL and isinstance(canonical_value, list):
            canonical_value = sorted(canonical_value, key=canonical_json)
        values.append({"channel": name, "value": canonical_value})
    payload: dict[str, Any] = {"schema": definitions, "fields": values}
    if include_provenance:
        raw_records = (
            state.get(PROVENANCE_CHANNEL)
            if isinstance(state, Mapping)
            else getattr(state, PROVENANCE_CHANNEL, None)
        )
        if (
            isinstance(raw_records, Mapping)
            and raw_records.get("mode") == SIDECAR_PROVENANCE_MODE
        ):
            payload["provenance"] = {
                "mode": SIDECAR_PROVENANCE_MODE,
                "heads": sorted(sidecar_heads(raw_records)),
            }
        else:
            payload["provenance"] = canonical_provenance_records(raw_records)
    return content_hash(payload, domain=STATE_DOMAIN)


def audit_hash(
    state: Mapping[str, Any] | Any,
    state_schema: type[Any],
    *,
    exclude_fields: tuple[str, ...] = (),
) -> str:
    """Fingerprint including business fields plus provenance/outbox audit state."""
    return state_hash(
        state,
        state_schema,
        include_provenance=True,
        include_outbox=True,
        exclude_fields=exclude_fields,
    )


def verify_state_hash(
    state: Mapping[str, Any] | Any,
    state_schema: type[Any],
    expected: str,
    *,
    include_provenance: bool = False,
    include_outbox: bool = False,
    exclude_fields: tuple[str, ...] = (),
) -> bool:
    """Constant-time check that ``state`` matches its expected fingerprint."""
    try:
        actual = state_hash(
            state,
            state_schema,
            include_provenance=include_provenance,
            include_outbox=include_outbox,
            exclude_fields=exclude_fields,
        )
    except CanonicalizationError:
        return False
    return hmac.compare_digest(actual, expected)


__all__ = ["audit_hash", "state_hash", "verify_state_hash"]
