"""Content-addressed artifact refs, canonical hashing and provenance queries."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from pydantic import BaseModel

from ..hashing import PROVENANCE_RECORD_DOMAIN, canonical_json, content_hash


@dataclass(frozen=True)
class ArtifactRef:
    """Identity of a produced artifact value: channel + declared type + content hash."""

    channel: str
    type: str
    hash: str

    @property
    def short(self) -> str:
        return self.hash[:8]

    def to_dict(self) -> dict[str, str]:
        return {"channel": self.channel, "type": self.type, "hash": self.hash}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ArtifactRef:
        return cls(
            channel=str(raw["channel"]),
            type=str(raw.get("type", "")),
            hash=str(raw["hash"]),
        )


@dataclass(frozen=True)
class ProvenanceEdge:
    """A lineage edge ``source --relation--> target`` (output -> consumed input)."""

    source: ArtifactRef
    relation: str
    target: ArtifactRef


@dataclass(frozen=True)
class ProvenanceEntry:
    """One artifact in an audit/provenance report."""

    channel: str
    data_type: str
    sha256: str
    produced_by: str = ""

    @property
    def key(self) -> str:
        return artifact_key(ArtifactRef(self.channel, self.data_type, self.sha256))

    def to_dict(self) -> dict[str, str]:
        return {
            "channel": self.channel,
            "data_type": self.data_type,
            "sha256": self.sha256,
            "produced_by": self.produced_by,
        }


@dataclass(frozen=True)
class ReportEdge:
    source: str
    relation: str
    target: str

    def to_dict(self) -> dict[str, str]:
        return {
            "source": self.source,
            "relation": self.relation,
            "target": self.target,
        }


@dataclass(frozen=True)
class ProvenanceReport:
    """Auditable, reproducible provenance report for one state artifact."""

    schema_version: int
    state_hash: str
    target: ProvenanceEntry
    provenance: tuple[ProvenanceEntry, ...] = ()
    relations: tuple[ReportEdge, ...] = ()
    sources: tuple[str, ...] = ()
    audit_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "state_hash": self.state_hash,
            "target": self.target.to_dict(),
            "audit_hash": self.audit_hash,
            "provenance": [entry.to_dict() for entry in self.provenance],
            "relations": [edge.to_dict() for edge in self.relations],
            "sources": list(self.sources),
        }

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    def to_markdown(self) -> str:
        lines = [
            "# Provenance report",
            "",
            f"- schema version: {self.schema_version}",
            f"- state sha256: `{self.state_hash}`",
            f"- audit sha256: `{self.audit_hash}`",
            "",
            "## Target",
            "",
            f"- `{self.target.key}` ({self.target.data_type})",
            f"- sha256: `{self.target.sha256}`",
            f"- produced by: {self.target.produced_by or '(seed)'}",
            "",
            "## Provenance",
            "",
            "| artifact | type | sha256 | produced by |",
            "| --- | --- | --- | --- |",
            f"| `{self.target.key}` | {self.target.data_type} | "
            f"`{self.target.sha256[:12]}…` | {self.target.produced_by or '(seed)'} |",
        ]
        for entry in self.provenance:
            lines.append(
                f"| `{entry.key}` | {entry.data_type} | "
                f"`{entry.sha256[:12]}…` | {entry.produced_by or '(seed)'} |"
            )
        if self.relations:
            lines += ["", "## Edges", ""]
            lines += [
                f"- `{edge.source}` —{edge.relation}→ `{edge.target}`"
                for edge in self.relations
            ]
        if self.sources:
            lines += ["", "## Sources", ""]
            lines += [f"- `{source}`" for source in self.sources]
        return "\n".join(lines) + "\n"


def artifact_key(ref: ArtifactRef) -> str:
    return f"{ref.channel}:{ref.type}:{ref.hash}"


def _canonical_hash_uncached(value: Any) -> str:
    return content_hash(value)


@lru_cache(maxsize=4096)
def _cached_model_hash(model: BaseModel) -> str:
    """Content hash cached for hashable frozen Pydantic models."""
    return _canonical_hash_uncached(model)


def _is_frozen_model(value: Any) -> bool:
    if not isinstance(value, BaseModel):
        return False
    config = getattr(type(value), "model_config", None) or {}
    return bool(config.get("frozen"))


def canonical_hash(value: Any) -> str:
    """Stable sha256 of the canonical JSON form of an artifact value.

    Uses the shared canonical JSON profile (sorted keys, compact UTF-8, finite
    numbers, ``transient_fields`` excluded from Pydantic models). Hashable
    frozen Pydantic models are LRU-cached by value.
    """
    if _is_frozen_model(value):
        try:
            hash(value)
        except TypeError:
            pass
        else:
            return _cached_model_hash(value)
    return _canonical_hash_uncached(value)


def make_ref(channel: str, element_type: str, value: Any) -> ArtifactRef:
    return ArtifactRef(channel=channel, type=element_type, hash=canonical_hash(value))


def provenance_record_id(
    node: str,
    inputs: Sequence[Mapping[str, Any]],
    outputs: Sequence[Mapping[str, Any]],
    *,
    parents: Sequence[str] | None = None,
) -> str:
    """Deterministic id of a provenance record.

    Inline records omit ``parents`` to keep the original content-addressed id;
    sidecar records include their parent head ids so each committed chain node
    has a unique, reproducible identity.
    """
    payload: dict[str, Any] = {
        "node": node,
        "inputs": list(inputs),
        "outputs": list(outputs),
    }
    if parents is not None:
        payload["parents"] = sorted(dict.fromkeys(str(parent) for parent in parents))
    return f"{node}:{content_hash(payload, domain=PROVENANCE_RECORD_DOMAIN)[:24]}"


class ProvenanceGraph:
    """Traversable "why / from what" graph for one artifact in a finished run."""

    def __init__(
        self,
        *,
        target: ArtifactRef,
        edges: tuple[ProvenanceEdge, ...],
        values: Mapping[ArtifactRef, Any],
    ) -> None:
        self.target = target
        self.edges = edges
        self._values = dict(values)
        nodes: set[ArtifactRef] = {target}
        for edge in edges:
            nodes.add(edge.source)
            nodes.add(edge.target)
        self.nodes: frozenset[ArtifactRef] = frozenset(nodes)

    def value(self, ref: ArtifactRef) -> Any:
        """The artifact value from this run (available for seeds and typed nodes)."""
        try:
            return self._values[ref]
        except KeyError as exc:
            raise KeyError(
                f"Value for artifact {ref} is not present in final state"
            ) from exc

    def related(
        self, source: ArtifactRef | None = None, relation: str | None = None
    ) -> tuple[ProvenanceEdge, ...]:
        """Edges leaving ``source`` (the target by default), optionally filtered."""
        src = source or self.target
        return tuple(
            edge
            for edge in self.edges
            if edge.source == src and (relation is None or edge.relation == relation)
        )

    def __iter__(self) -> Iterator[ProvenanceEdge]:
        return iter(self.edges)

    def __len__(self) -> int:
        return len(self.edges)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target.to_dict(),
            "nodes": [ref.to_dict() for ref in sorted(self.nodes, key=_ref_sort_key)],
            "edges": [
                {
                    "source": edge.source.to_dict(),
                    "relation": edge.relation,
                    "target": edge.target.to_dict(),
                }
                for edge in self.edges
            ],
        }

    def to_mermaid(self) -> str:
        lines = ["flowchart TD"]
        ids = {ref: _mermaid_id(ref) for ref in self.nodes}
        for ref in sorted(self.nodes, key=_ref_sort_key):
            label = f"{ref.type or 'artifact'}<br/>#{ref.short}"
            lines.append(f'    {ids[ref]}["{label}"]')
        for edge in sorted(self.edges, key=_edge_sort_key):
            lines.append(
                f"    {ids[edge.source]} -->|{_escape_label(edge.relation)}| "
                f"{ids[edge.target]}"
            )
        return "\n".join(lines)


def build_provenance_graph(
    target: ArtifactRef,
    records: list[dict[str, Any]],
    values: Mapping[ArtifactRef, Any],
) -> ProvenanceGraph:
    produced_by: dict[ArtifactRef, list[dict[str, Any]]] = {}
    for record in records:
        for raw in record.get("outputs", ()):
            produced_by.setdefault(ArtifactRef.from_dict(raw), []).append(record)

    edges: set[ProvenanceEdge] = set()
    seen: set[ArtifactRef] = set()
    stack: list[ArtifactRef] = [target]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        for record in produced_by.get(current, ()):
            for raw in record.get("inputs", ()):
                ref = ArtifactRef.from_dict(raw)
                relation = str(raw.get("relation") or "derived_from")
                edge = ProvenanceEdge(source=current, relation=relation, target=ref)
                if edge not in edges:
                    edges.add(edge)
                stack.append(ref)
    ordered = tuple(sorted(edges, key=_edge_sort_key))
    return ProvenanceGraph(target=target, edges=ordered, values=values)


def _ref_sort_key(ref: ArtifactRef) -> tuple[str, str, str]:
    return (ref.channel, ref.type, ref.hash)


def _edge_sort_key(edge: ProvenanceEdge) -> tuple[Any, ...]:
    return (
        _ref_sort_key(edge.source),
        edge.relation,
        _ref_sort_key(edge.target),
    )


def _mermaid_id(ref: ArtifactRef) -> str:
    safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in ref.channel)
    return f"{safe}_{ref.hash[:10]}"


def _escape_label(text: str) -> str:
    return text.replace('"', "&quot;").replace("\n", " ").replace("|", "/")


__all__ = [
    "ArtifactRef",
    "ProvenanceEdge",
    "ProvenanceEntry",
    "ProvenanceGraph",
    "ProvenanceReport",
    "ReportEdge",
    "artifact_key",
    "build_provenance_graph",
    "canonical_hash",
    "make_ref",
    "provenance_record_id",
]
