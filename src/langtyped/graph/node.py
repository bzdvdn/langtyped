"""Compatibility facade for node signature analysis and provenance records."""

from __future__ import annotations

from ..errors import ContractError, MissingInputError
from .provenance_records import (
    attach_command_channel,
    attach_command_outbox,
    attach_command_provenance,
    build_provenance_record,
    infer_output_refs,
)
from .signature import (
    NodeSpec,
    OutputSpec,
    ParamSpec,
    analyze_node,
    parse_annotation,
)

__all__ = [
    "ContractError",
    "MissingInputError",
    "NodeSpec",
    "OutputSpec",
    "ParamSpec",
    "analyze_node",
    "attach_command_channel",
    "attach_command_outbox",
    "attach_command_provenance",
    "build_provenance_record",
    "infer_output_refs",
    "parse_annotation",
]
