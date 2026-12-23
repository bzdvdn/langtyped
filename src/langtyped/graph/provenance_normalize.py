"""Normalization of provenance records for stable state fingerprints."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..hashing import canonical_json
from ..state.channels import as_items

VOLATILE_PROVENANCE_KEYS = frozenset(
    {
        "task_id",
        "trace_id",
        "run_id",
        "thread_id",
        "timestamp",
        "created_at",
        "duration_ms",
    }
)


def clean_provenance(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): clean_provenance(item)
            for key, item in value.items()
            if str(key) not in VOLATILE_PROVENANCE_KEYS
        }
    if isinstance(value, list):
        return [clean_provenance(item) for item in value]
    return value


def canonical_provenance_records(raw: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in as_items(raw):
        if not isinstance(record, Mapping):
            continue
        cleaned = clean_provenance(record)
        normalized = dict(cleaned)
        for key in ("inputs", "outputs"):
            items = normalized.get(key)
            if isinstance(items, list):
                normalized[key] = sorted(items, key=canonical_json)
        text = canonical_json(normalized)
        if text in seen:
            continue
        seen.add(text)
        records.append(normalized)
    records.sort(key=canonical_json)
    return records


__all__ = [
    "VOLATILE_PROVENANCE_KEYS",
    "canonical_provenance_records",
    "clean_provenance",
]
