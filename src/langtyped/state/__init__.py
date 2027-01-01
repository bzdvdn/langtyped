"""Typed channel registry, reducers, artifact refs and provenance graphs."""

from __future__ import annotations

from .agent import agent_state
from .channels import (
    DEFAULT_RELATION,
    PROVENANCE_CHANNEL,
    ChannelError,
    ChannelRegistry,
    ChannelSpec,
    append_reducer,
    as_items,
    bounded_provenance_reducer,
    is_list_annotation,
    make_coercer,
    provenance_reducer,
    sidecar_heads,
    sidecar_ledger,
    sidecar_provenance_reducer,
    snake_case,
    type_label,
)
from .compose import StateExtension, StateFieldSpec, TypedDictExtension, compose_state
from .extensions import (
    OutboxExtension,
    ProvenanceExtension,
    ProvenanceReducer,
    outbox,
)
from .provenance import (
    ArtifactRef,
    ProvenanceEdge,
    ProvenanceEntry,
    ProvenanceGraph,
    ProvenanceReport,
    ReportEdge,
    artifact_key,
    build_provenance_graph,
    canonical_hash,
    make_ref,
)
from .provenance_postgres import PostgresProvenanceStore
from .provenance_store import (
    ProvenanceSidecar,
    ProvenanceStore,
    SqliteProvenanceStore,
    load_sidecar_records,
    open_provenance_store,
)
from .schema import assistant_state

__all__ = [
    "ArtifactRef",
    "OutboxExtension",
    "ProvenanceExtension",
    "ProvenanceReducer",
    "StateExtension",
    "StateFieldSpec",
    "TypedDictExtension",
    "ProvenanceEntry",
    "ProvenanceReport",
    "ReportEdge",
    "artifact_key",
    "ChannelError",
    "ChannelRegistry",
    "ChannelSpec",
    "DEFAULT_RELATION",
    "PROVENANCE_CHANNEL",
    "ProvenanceEdge",
    "ProvenanceGraph",
    "PostgresProvenanceStore",
    "ProvenanceSidecar",
    "ProvenanceStore",
    "SqliteProvenanceStore",
    "append_reducer",
    "agent_state",
    "assistant_state",
    "bounded_provenance_reducer",
    "compose_state",
    "as_items",
    "build_provenance_graph",
    "canonical_hash",
    "is_list_annotation",
    "make_coercer",
    "load_sidecar_records",
    "make_ref",
    "open_provenance_store",
    "outbox",
    "provenance_reducer",
    "sidecar_heads",
    "sidecar_ledger",
    "sidecar_provenance_reducer",
    "snake_case",
    "type_label",
]
