"""Compilation of a typed handler signature into an executable node plan."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..errors import ContractError
from ..injection import ResourceRegistry
from ..outbox import OUTBOX_CHANNEL
from ..state.channels import (
    PROVENANCE_CHANNEL,
    ChannelRegistry,
    make_coercer,
)
from ..state.provenance_store import ProvenanceSidecar
from .schema import (
    OutputBinding,
    StateField,
    bind_output,
    bind_param,
    schema_fields,
)
from .signature import NodeSpec, ParamSpec, analyze_node

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


@dataclass(frozen=True)
class NodePlan:
    """Validated, schema-bound recipe for wrapping one handler as a node."""

    target_name: str
    func: Callable[..., Any]
    spec: NodeSpec
    fields: Mapping[str, StateField]
    target_registry: ResourceRegistry
    resource_params: tuple[ParamSpec, ...]
    param_fields: Mapping[str, StateField]
    param_coercers: Mapping[str, Callable[[Any], Any]]
    output_bindings: tuple[OutputBinding, ...]
    write_provenance: bool
    uses_outbox: bool
    channel_types: Mapping[str, Any]
    channel_param_names: tuple[str, ...]
    provenance_sidecar: ProvenanceSidecar | None = None
    router: bool = False


def compile_node_plan(
    func: Callable[..., Any],
    *,
    state_schema: Any,
    resources: Mapping[Any, Any] | None = None,
    registry: ResourceRegistry | None = None,
    context_schema: Any | None = None,
    name: str | None = None,
    router: bool = False,
) -> NodePlan:
    if state_schema is None:
        raise TypeError("typed_node() requires state_schema=...")
    fields = schema_fields(state_schema)
    known_fields = {field.name: field.element_type for field in fields.values()}
    target_name = name or getattr(func, "__name__", None)
    if not target_name or target_name == "<lambda>":
        raise ContractError(
            f"{'typed_router' if router else 'typed_node'}() requires a named "
            "function or explicit name='...'"
        )
    target_registry = registry if registry is not None else ResourceRegistry()
    if resources:
        for key, value in resources.items():
            target_registry.register(key, value)
    channels = ChannelRegistry()
    issues: list[str] = []
    try:
        spec = analyze_node(
            target_name,
            func,
            target_registry,
            channels,
            issues=issues,
            localns=_capture_localns(func),
            context_schema=context_schema,
            known_fields=known_fields,
            router=router,
        )
    except ContractError as exc:
        issues.append(str(exc))
        spec = None
    if issues:
        raise ContractError(
            f"Invalid {'typed_router' if router else 'typed_node'} definition:\n"
            + "\n".join(f"- {issue}" for issue in issues)
        )
    assert spec is not None

    resource_params = tuple(p for p in spec.params if p.kind == "resource")
    param_fields: dict[str, StateField] = {}
    param_coercers: dict[str, Callable[[Any], Any]] = {}
    for param in spec.params:
        if param.kind != "channel":
            continue
        param_fields[param.name] = bind_param(param, fields, target_name)
        param_coercers[param.name] = make_coercer(param.element_type)

    output_bindings: list[OutputBinding] = []
    if not router:
        for output in spec.outputs:
            field = bind_output(output, spec.return_annotation, fields, target_name)
            output_bindings.append(
                OutputBinding(
                    output=output,
                    field=field,
                    coercer=make_coercer(output.element_type),
                )
            )
    if router:
        disallowed = [
            param
            for param in spec.params
            if param.kind == "builtin" and param.builtin not in ("config", "runtime")
        ]
        if disallowed:
            names = ", ".join(repr(param.name) for param in disallowed)
            raise ContractError(
                f"typed_router {target_name!r}: parameter {names} is not "
                "available to routers; routers may receive typed state fields, "
                "DI resources, Runtime and RunnableConfig"
            )

    prov_field = fields.get(PROVENANCE_CHANNEL)
    provenance_sidecar: ProvenanceSidecar | None = None
    if not router and prov_field is not None:
        provenance_sidecar = next(
            (
                item
                for item in prov_field.metadata
                if isinstance(item, ProvenanceSidecar)
            ),
            None,
        )
        if provenance_sidecar is None and not prov_field.collection:
            raise ContractError(
                f"typed_node {target_name!r}: state field {PROVENANCE_CHANNEL!r} "
                "must be a list (use Annotated[list[dict[str, Any]], "
                "provenance_reducer]) or sidecar ledger"
            )
    write_provenance = False if router else prov_field is not None
    outbox_field = fields.get(OUTBOX_CHANNEL)
    if not router and outbox_field is not None and not outbox_field.collection:
        raise ContractError(
            f"typed_node {target_name!r}: state field {OUTBOX_CHANNEL!r} "
            "must be a list (use Annotated[list[OutboxAction], "
            "outbox_reducer])"
        )
    if (
        not router
        and outbox_field is not None
        and not any(callable(item) for item in outbox_field.metadata)
    ):
        raise ContractError(
            f"typed_node {target_name!r}: state field {OUTBOX_CHANNEL!r} "
            "must declare a reducer (use Annotated[list[OutboxAction], "
            "outbox_reducer])"
        )
    outbox_params = [
        param
        for param in spec.params
        if param.kind == "builtin" and param.builtin == "outbox"
    ]
    uses_outbox = False if router else bool(outbox_params)
    if uses_outbox and (outbox_field is None or not outbox_field.collection):
        names = ", ".join(repr(param.name) for param in outbox_params)
        raise ContractError(
            f"typed_node {target_name!r}: parameter {names} injects Outbox, "
            f"but state schema has no list field {OUTBOX_CHANNEL!r}; declare "
            f"__langtyped_outbox__: Annotated[list[OutboxAction], "
            "outbox_reducer]"
        )

    return NodePlan(
        target_name=target_name,
        func=func,
        spec=spec,
        fields=fields,
        target_registry=target_registry,
        resource_params=resource_params,
        param_fields=param_fields,
        param_coercers=param_coercers,
        output_bindings=tuple(output_bindings),
        write_provenance=write_provenance,
        uses_outbox=uses_outbox,
        channel_types={field.name: field.element_type for field in fields.values()},
        channel_param_names=tuple(param_fields),
        provenance_sidecar=provenance_sidecar,
        router=router,
    )


def _capture_localns(func: Callable[..., Any]) -> dict[str, Any]:
    """Snapshot caller locals referenced by string annotations (local imports)."""
    annotations = getattr(func, "__annotations__", None) or {}
    if not any(isinstance(value, str) for value in annotations.values()):
        return {}
    names: set[str] = set()
    for value in annotations.values():
        if isinstance(value, str):
            names.update(_IDENTIFIER.findall(value))
    if not names:
        return {}
    frame = inspect.currentframe()
    try:
        current = frame.f_back if frame is not None else None
        found: dict[str, Any] = {}
        seen_frames = 0
        while current is not None and len(found) < len(names):
            module_name = str(current.f_globals.get("__name__", ""))
            if not module_name.startswith("langtyped"):
                for name in names:
                    if name not in found and name in current.f_locals:
                        found[name] = current.f_locals[name]
                seen_frames += 1
                if seen_frames >= 8:
                    break
            current = current.f_back
        return found
    finally:
        del frame
        del current


__all__ = ["NodePlan", "compile_node_plan"]
