"""Provenance queries, audit reports and verification over graph state."""

from __future__ import annotations

import hmac
from collections.abc import Mapping
from typing import Any, get_origin

from pydantic import BaseModel

from ..hashing import (
    CanonicalizationError,
    canonical_json,
)
from ..state.channels import (
    PROVENANCE_CHANNEL,
    as_items,
    make_coercer,
    sidecar_heads,
    type_label,
)
from ..state.provenance import (
    ArtifactRef,
    ProvenanceEntry,
    ProvenanceGraph,
    ProvenanceReport,
    ReportEdge,
    artifact_key,
    build_provenance_graph,
    make_ref,
    provenance_record_id,
)
from ..state.provenance_store import (
    ProvenanceSidecar,
    load_sidecar_records,
)
from .provenance_normalize import clean_provenance
from .schema import StateField, schema_fields, types_match
from .state_hash import audit_hash as _audit_hash
from .state_hash import state_hash


def _sidecar_config(state_schema: type[Any]) -> ProvenanceSidecar | None:
    field = schema_fields(state_schema).get(PROVENANCE_CHANNEL)
    if field is None:
        return None
    for item in field.metadata:
        if isinstance(item, ProvenanceSidecar):
            return item
    return None


def _raw_provenance(state: Mapping[str, Any] | Any) -> Any:
    if isinstance(state, Mapping):
        return state.get(PROVENANCE_CHANNEL)
    return getattr(state, PROVENANCE_CHANNEL, None)


def _provenance_records(
    state: Mapping[str, Any] | Any,
    state_schema: type[Any],
    *,
    strict: bool = True,
) -> list[dict[str, Any]]:
    config = _sidecar_config(state_schema)
    raw = _raw_provenance(state)
    if config is not None:
        heads = sidecar_heads(raw)
        if not heads:
            return []
        return load_sidecar_records(config.store, heads, strict=strict)
    return [record for record in as_items(raw) if isinstance(record, dict)]


def provenance_record_count(
    state: Mapping[str, Any] | Any,
    state_schema: type[Any],
) -> int:
    """Number of provenance records represented by ``state`` (inline or sidecar)."""
    if _sidecar_config(state_schema) is not None:
        try:
            return len(_provenance_records(state, state_schema, strict=False))
        except (KeyError, ValueError):
            return 0
    return len(
        [
            record
            for record in as_items(_raw_provenance(state))
            if isinstance(record, dict)
        ]
    )


def state_provenance(
    state: Mapping[str, Any],
    state_schema: type[Any],
    target: Any,
) -> ProvenanceGraph:
    """Query provenance for an artifact in a ``typed_node`` graph's state.

    ``state_schema`` is the existing StateGraph schema (with an optional
    ``__langtyped_provenance__`` field). ``target`` can be a field name, a
    model type (when unique in the schema) or an artifact value.
    """
    fields = schema_fields(state_schema)

    def state_items(field: StateField) -> list[Any]:
        raw = (
            state.get(field.name)
            if isinstance(state, Mapping)
            else getattr(state, field.name, None)
        )
        return as_items(raw)

    def coerce(field: StateField, raw: Any) -> Any:
        try:
            return make_coercer(field.element_type)(raw)
        except Exception:  # noqa: BLE001 - keep raw value on coercion failure
            return raw

    def fields_by_type(expected: Any) -> list[StateField]:
        exact = [field for field in fields.values() if field.element_type == expected]
        if exact:
            return exact
        return [
            field
            for field in fields.values()
            if types_match(expected, field.element_type)
        ]

    if isinstance(target, ArtifactRef):
        ref = target
    else:
        if isinstance(target, str):
            field = fields.get(target)
            if field is None:
                raise KeyError(f"State schema has no field {target!r}")
        elif isinstance(target, type) or get_origin(target) is not None:
            matches = fields_by_type(target)
            if not matches:
                raise KeyError(f"No state field carries type {type_label(target)}")
            if len(matches) > 1:
                names = ", ".join(sorted(field.name for field in matches))
                raise ValueError(
                    f"Several state fields carry type {type_label(target)} "
                    f"({names}); pass the field name instead"
                )
            field = matches[0]
        else:
            matches = [
                candidate
                for candidate in fields.values()
                if isinstance(candidate.element_type, type)
                and isinstance(target, candidate.element_type)
            ]
            if len(matches) != 1:
                raise ValueError(
                    "Pass a field name or model type when the state has "
                    "several fields of that artifact type"
                )
            field = matches[0]
        items = state_items(field)
        if not items:
            raise KeyError(f"State field {field.name!r} has no artifacts")
        value = coerce(field, items[-1])
        ref = make_ref(field.name, type_label(field.element_type), value)

    values: dict[ArtifactRef, Any] = {}
    for field in fields.values():
        if field.name == PROVENANCE_CHANNEL:
            continue
        for raw in state_items(field):
            value = coerce(field, raw)
            values.setdefault(
                make_ref(field.name, type_label(field.element_type), value),
                value,
            )
    records = _provenance_records(state, state_schema)
    return build_provenance_graph(ref, records, values)


def _collect_sources(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, BaseModel):
        for attribute in ("source", "locator", "url"):
            item = getattr(value, attribute, None)
            if isinstance(item, str) and item:
                found.add(item)
    elif isinstance(value, Mapping):
        for key in ("source", "locator", "url"):
            item = value.get(key)
            if isinstance(item, str) and item:
                found.add(item)
    return found


def provenance_report(
    state: Mapping[str, Any],
    state_schema: type[Any],
    target: Any,
) -> ProvenanceReport:
    """Build a verifiable audit report for one artifact in state."""
    graph = state_provenance(state, state_schema, target)
    records = _provenance_records(state, state_schema)
    producers: dict[ArtifactRef, set[str]] = {}
    for record in records:
        node = record.get("node")
        if not isinstance(node, str):
            continue
        for raw_ref in record.get("outputs", ()):
            if not isinstance(raw_ref, Mapping):
                continue
            try:
                ref = ArtifactRef.from_dict(raw_ref)
            except KeyError:
                continue
            producers.setdefault(ref, set()).add(node)

    def entry_for(ref: ArtifactRef) -> ProvenanceEntry:
        return ProvenanceEntry(
            channel=ref.channel,
            data_type=ref.type,
            sha256=ref.hash,
            produced_by=", ".join(sorted(producers.get(ref, ()))),
        )

    all_refs = sorted(graph.nodes, key=lambda ref: (ref.channel, ref.type, ref.hash))
    target_entry = entry_for(graph.target)
    entries = tuple(entry_for(ref) for ref in all_refs if ref != graph.target)
    relations = tuple(
        ReportEdge(
            source=artifact_key(edge.source),
            relation=edge.relation,
            target=artifact_key(edge.target),
        )
        for edge in graph.edges
    )
    sources: set[str] = set()
    for ref in all_refs:
        try:
            value = graph.value(ref)
        except KeyError:
            continue
        sources.update(_collect_sources(value))
    return ProvenanceReport(
        schema_version=1,
        state_hash=state_hash(state, state_schema),
        target=target_entry,
        provenance=entries,
        relations=relations,
        sources=tuple(sorted(sources)),
        audit_hash=_audit_hash(state, state_schema),
    )


def verify_provenance(
    state: Mapping[str, Any],
    state_schema: type[Any],
    target: Any,
    *,
    expected_state_hash: str | None = None,
) -> bool:
    """Verify report hashes/edges against the state (best effort for compacted state)."""
    try:
        report = provenance_report(state, state_schema, target)
        graph = state_provenance(state, state_schema, target)
    except (KeyError, ValueError, CanonicalizationError):
        return False
    config = _sidecar_config(state_schema)
    raw_value = _raw_provenance(state)
    records: list[dict[str, Any]] = []
    loaded_ids: set[str] = set()
    if config is not None:
        heads = sidecar_heads(raw_value)
        try:
            records = load_sidecar_records(config.store, heads, strict=True)
        except (KeyError, ValueError):
            return False
        loaded_ids = {str(record.get("id")) for record in records}
        if not set(heads) <= loaded_ids:
            return False
    else:
        records = [
            dict(record)
            for record in as_items(raw_value)
            if isinstance(record, Mapping)
        ]
    for raw in records:
        cleaned = clean_provenance(raw)
        raw_inputs = cleaned.get("inputs", [])
        raw_outputs = cleaned.get("outputs", [])
        inputs = (
            sorted(raw_inputs, key=canonical_json)
            if isinstance(raw_inputs, list)
            else []
        )
        outputs = (
            sorted(raw_outputs, key=canonical_json)
            if isinstance(raw_outputs, list)
            else []
        )
        node = str(cleaned.get("node") or "")
        if config is not None:
            raw_parents = cleaned.get("parents")
            if not isinstance(raw_parents, list):
                return False
            parents = [str(parent) for parent in raw_parents]
            if not set(parents) <= loaded_ids:
                return False
            expected_id = provenance_record_id(node, inputs, outputs, parents=parents)
        else:
            expected_id = provenance_record_id(node, inputs, outputs)
        if raw.get("id") != expected_id:
            return False
    if expected_state_hash is not None and not hmac.compare_digest(
        report.state_hash, expected_state_hash
    ):
        return False
    if report.target.sha256 != graph.target.hash:
        return False
    keys = {entry.key for entry in (report.target, *report.provenance)}
    if any(
        edge.source not in keys or edge.target not in keys for edge in report.relations
    ):
        return False
    for entry in (report.target, *report.provenance):
        ref = ArtifactRef(entry.channel, entry.data_type, entry.sha256)
        try:
            value = graph.value(ref)
        except KeyError:
            continue  # compacted/older version no longer present in state
        try:
            actual = make_ref(entry.channel, entry.data_type, value).hash
        except CanonicalizationError:
            return False
        if actual != entry.sha256:
            return False
    return True


__all__ = [
    "provenance_record_count",
    "provenance_report",
    "state_provenance",
    "verify_provenance",
]
