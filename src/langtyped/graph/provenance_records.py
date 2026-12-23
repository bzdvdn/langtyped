"""Provenance record construction and LangGraph Command channel merging."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langgraph.types import Command

from ..hashing import canonical_json
from ..outbox import OUTBOX_CHANNEL
from ..state.channels import (
    PROVENANCE_CHANNEL,
    as_items,
    type_label,
)
from ..state.provenance import (
    ArtifactRef,
    make_ref,
    provenance_record_id,
)
from .signature import NodeSpec


def build_provenance_record(
    spec: NodeSpec,
    consumed: list[tuple[ArtifactRef, str]],
    output_refs: list[ArtifactRef],
    runtime: Any = None,
    *,
    parents: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build one deterministic, content-addressed provenance record.

    ``runtime`` is accepted for call-site compatibility but its volatile task
    ids are deliberately not part of the state record: identical derivations
    produce identical records and state hashes across runs. Execution ids stay
    in tracing spans. Passing ``parents`` builds a sidecar record chained to
    committed parent head ids; inline records omit it.
    """
    input_entries: list[dict[str, str]] = []
    seen_inputs: set[tuple[str, str, str]] = set()
    for ref, relation in sorted(
        consumed,
        key=lambda item: (item[0].channel, item[0].type, item[0].hash, item[1]),
    ):
        key = (ref.channel, ref.hash, relation)
        if key in seen_inputs:
            continue
        seen_inputs.add(key)
        input_entries.append(
            {
                "channel": ref.channel,
                "type": ref.type,
                "hash": ref.hash,
                "relation": relation,
            }
        )
    input_entries.sort(key=canonical_json)
    output_entries = [
        ref.to_dict()
        for ref in sorted(
            output_refs, key=lambda item: (item.channel, item.type, item.hash)
        )
    ]
    output_entries.sort(key=canonical_json)
    record_id = provenance_record_id(
        spec.name,
        input_entries,
        output_entries,
        parents=parents,
    )
    record: dict[str, Any] = {
        "id": record_id,
        "node": spec.name,
        "inputs": input_entries,
        "outputs": output_entries,
    }
    if parents is not None:
        record["parents"] = sorted(dict.fromkeys(str(parent) for parent in parents))
    return record


def infer_output_refs(
    update: Any, channel_types: Mapping[str, Any] | None
) -> list[ArtifactRef]:
    """Infer produced artifact refs from a Command/update payload."""
    if not channel_types:
        return []
    pairs: list[tuple[Any, Any]] = []
    if isinstance(update, Mapping):
        pairs = list(update.items())
    elif isinstance(update, (list, tuple)):
        for item in update:
            if isinstance(item, tuple) and len(item) == 2:
                pairs.append((item[0], item[1]))
    refs: list[ArtifactRef] = []
    seen: set[tuple[str, str]] = set()
    for key, value in pairs:
        if not isinstance(key, str) or key in (PROVENANCE_CHANNEL, OUTBOX_CHANNEL):
            continue
        if key not in channel_types:
            continue
        element_type = channel_types[key]
        for item in as_items(value):
            ref = make_ref(key, type_label(element_type), item)
            if (ref.channel, ref.hash) in seen:
                continue
            seen.add((ref.channel, ref.hash))
            refs.append(ref)
    return refs


def attach_command_channel(command: Any, channel: str, items: list[Any]) -> Any:
    """Return a copy of a Command with ``items`` merged into ``channel``."""
    if not items:
        return command
    update = getattr(command, "update", None)
    merged: Any
    if update is None:
        merged = {channel: list(items)}
    elif isinstance(update, Mapping):
        merged = dict(update)
        existing = as_items(merged.get(channel))
        merged[channel] = [*existing, *items]
    elif isinstance(update, (list, tuple)) and all(
        isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
        for item in update
    ):
        merged_list: list[tuple[Any, Any]] = []
        found = False
        for key, value in update:
            if key == channel:
                merged_list.append((key, [*as_items(value), *items]))
                found = True
            else:
                merged_list.append((key, value))
        if not found:
            merged_list.append((channel, list(items)))
        merged = merged_list
    else:
        return command
    return Command(
        graph=getattr(command, "graph", None),
        update=merged,
        resume=getattr(command, "resume", None),
        goto=getattr(command, "goto", ()),
    )


def attach_command_provenance(command: Any, record: dict[str, Any]) -> Any:
    """Return a copy of a LangGraph Command with the provenance record merged."""
    return attach_command_channel(command, PROVENANCE_CHANNEL, [record])


def attach_command_outbox(command: Any, actions: list[Any]) -> Any:
    """Return a copy of a LangGraph Command with outbox actions merged."""
    return attach_command_channel(command, OUTBOX_CHANNEL, list(actions))


__all__ = [
    "NodeSpec",
    "attach_command_channel",
    "attach_command_outbox",
    "attach_command_provenance",
    "build_provenance_record",
    "infer_output_refs",
]
