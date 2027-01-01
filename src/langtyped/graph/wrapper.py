"""Compilation of typed handlers into LangGraph node callables."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.types import Command, Send

from ..annotations import ResourceKey
from ..errors import MissingInputError, MissingResourceError
from ..injection import (
    ResourceRegistry,
    resolve_dependency_async,
    resolve_dependency_sync,
    resolve_resource,
    resolve_resource_async,
)
from ..outbox import OUTBOX_CHANNEL, Outbox
from ..state.channels import (
    PROVENANCE_CHANNEL,
    as_items,
    sidecar_heads,
    sidecar_ledger,
    type_label,
)
from ..state.provenance import ArtifactRef, make_ref
from ..tracing import current_trace, span
from .compiler import NodePlan, compile_node_plan
from .provenance_records import (
    attach_command_channel,
    attach_command_outbox,
    attach_command_provenance,
    build_provenance_record,
    infer_output_refs,
)
from .schema import MISSING, StateField, state_get


def _resolve_kwargs(
    plan: NodePlan,
    state: Any,
    runtime: Any,
    config: Any,
    collector: Outbox | None,
) -> tuple[dict[str, Any], list[tuple[ArtifactRef, str]]]:
    entity = "typed_router" if plan.router else "typed_node"
    kwargs: dict[str, Any] = {}
    consumed: list[tuple[ArtifactRef, str]] = []
    for param in plan.spec.params:
        if param.kind == "channel":
            field: StateField = plan.param_fields[param.name]
            raw = state_get(state, field.name)
            coercer = plan.param_coercers[param.name]
            if field.collection:
                items = as_items(raw) if raw is not MISSING else []
                if param.collection:
                    if not items:
                        if param.optional:
                            kwargs[param.name] = None
                            continue
                        kwargs[param.name] = []
                        continue
                    values = [coercer(item) for item in items]
                else:
                    if not items:
                        if param.optional:
                            kwargs[param.name] = None
                            continue
                        raise MissingInputError(
                            f"Missing input in {entity} "
                            f"{plan.target_name!r}: parameter {param.name!r} "
                            f"expects {type_label(param.element_type)} on "
                            f"state field {field.name!r}, but it is empty."
                        )
                    values = [coercer(items[-1])]
            else:
                if raw is MISSING or raw is None:
                    if param.optional:
                        kwargs[param.name] = None
                        continue
                    raise MissingInputError(
                        f"Missing input in {entity} {plan.target_name!r}: "
                        f"parameter {param.name!r} expects "
                        f"{type_label(param.element_type)} on state field "
                        f"{field.name!r}, but it is absent."
                    )
                values = [coercer(raw)]
            kwargs[param.name] = values if param.collection else values[0]
            if plan.write_provenance:
                for value in values:
                    consumed.append(
                        (
                            make_ref(
                                field.name,
                                type_label(field.element_type),
                                value,
                            ),
                            param.relation,
                        )
                    )
        elif param.kind == "resource":
            # Resolved by the wrapper (sync or async) after this pass.
            continue
        else:
            builtin = param.builtin
            if builtin == "runtime":
                kwargs[param.name] = runtime
            elif builtin == "config":
                kwargs[param.name] = config
            elif builtin == "writer":
                kwargs[param.name] = runtime.stream_writer
            elif builtin == "store":
                store = runtime.store
                if store is None and not param.optional:
                    raise MissingResourceError(
                        f"typed_node {plan.target_name!r} parameter "
                        f"{param.name!r} requires BaseStore, but no store "
                        "is configured in the graph"
                    )
                kwargs[param.name] = store
            elif builtin == "outbox":
                if collector is None:  # pragma: no cover - defensive
                    raise MissingResourceError(
                        f"typed_node {plan.target_name!r} parameter "
                        f"{param.name!r} requires an Outbox collector"
                    )
                kwargs[param.name] = collector
            else:  # pragma: no cover - defensive
                raise MissingResourceError(
                    f"Unknown builtin {builtin!r} in typed_node {plan.target_name!r}"
                )
    return kwargs, consumed


def _config_thread_id(config: Any) -> str | None:
    if not isinstance(config, Mapping):
        return None
    configurable = config.get("configurable")
    if isinstance(configurable, Mapping) and configurable.get("thread_id") is not None:
        return str(configurable["thread_id"])
    return None


def _provenance_parents(plan: NodePlan, state: Any) -> list[str] | None:
    if plan.provenance_sidecar is None:
        return None
    return sidecar_heads(state_get(state, PROVENANCE_CHANNEL))


def _persist_sidecar_record(plan: NodePlan, record: dict[str, Any], config: Any) -> str:
    sidecar = plan.provenance_sidecar
    if sidecar is None:  # pragma: no cover - defensive
        return str(record["id"])
    sidecar.store.put_record(record, thread_id=_config_thread_id(config))
    return str(record["id"])


def _provenance_update(
    plan: NodePlan,
    record: dict[str, Any],
    parents: list[str] | None,
    config: Any,
) -> Any:
    if plan.provenance_sidecar is not None:
        record_id = _persist_sidecar_record(plan, record, config)
        return sidecar_ledger(record_id, parents or [])
    return [record]


def _build_updates(
    plan: NodePlan,
    result: Any,
    consumed: list[tuple[ArtifactRef, str]],
    runtime: Any,
    collector: Outbox | None,
    state: Any = None,
    config: Any = None,
) -> Any:
    spec = plan.spec
    target_name = plan.target_name
    outbox_items = collector._take() if collector is not None else []
    if spec.return_mode == "passthrough":
        if isinstance(result, Send):
            if outbox_items:
                raise RuntimeError(
                    f"typed_node {target_name!r}: outbox actions cannot be "
                    "committed when the node returns Send (no state update); "
                    "return a Command/Send from a separate node."
                )
            return result
        if isinstance(result, Command):
            updated = result
            if plan.write_provenance:
                command_refs = infer_output_refs(result.update, plan.channel_types)
                parents = _provenance_parents(plan, state)
                record = build_provenance_record(
                    spec, consumed, command_refs, runtime, parents=parents
                )
                if plan.provenance_sidecar is not None:
                    update = _provenance_update(plan, record, parents, config)
                    updated = attach_command_channel(
                        updated, PROVENANCE_CHANNEL, [update]
                    )
                else:
                    updated = attach_command_provenance(updated, record)
            if outbox_items:
                updated = attach_command_outbox(updated, outbox_items)
            return updated
        raise TypeError(
            f"typed_node {target_name!r} is annotated to return "
            f"Command/Send but returned {type(result).__name__}"
        )
    outputs_by_field: dict[str, list[Any]] = {}
    if spec.return_mode != "none" and result is not None:
        for binding in plan.output_bindings:
            if binding.output.collection:
                if not isinstance(result, list):
                    raise TypeError(
                        f"typed_node {target_name!r} is annotated to "
                        f"return list[{type_label(binding.output.element_type)}] "
                        f"but returned {type(result).__name__}"
                    )
                items = [binding.coercer(item) for item in result]
            else:
                items = [binding.coercer(result)]
            outputs_by_field.setdefault(binding.field.name, []).extend(items)
    elif spec.return_mode != "none" and result is None and not spec.return_optional:
        raise TypeError(
            f"typed_node {target_name!r} returned None but its return type "
            "is not optional; annotate it as T | None to allow skipping"
        )

    updates: dict[str, Any] = {}
    output_refs: list[ArtifactRef] = []
    seen_outputs: set[tuple[str, str]] = set()
    for field_name, values in outputs_by_field.items():
        if not values:
            continue
        field = plan.fields[field_name]
        updates[field_name] = values if field.collection else values[0]
        if plan.write_provenance:
            for value in values:
                ref = make_ref(field_name, type_label(field.element_type), value)
                if (ref.channel, ref.hash) in seen_outputs:
                    continue
                seen_outputs.add((ref.channel, ref.hash))
                output_refs.append(ref)
    if plan.write_provenance:
        parents = _provenance_parents(plan, state)
        record = build_provenance_record(
            spec, consumed, output_refs, runtime, parents=parents
        )
        updates[PROVENANCE_CHANNEL] = _provenance_update(plan, record, parents, config)
    if outbox_items:
        updates[OUTBOX_CHANNEL] = outbox_items
    return updates


def _node_artifact_reads(
    plan: NodePlan, kwargs: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """State artifacts actually consumed by this invocation."""
    reads: list[dict[str, Any]] = []
    seen: set[tuple[str, str, bool, str]] = set()
    for param in plan.spec.params:
        if param.kind != "channel":
            continue
        field = plan.param_fields.get(param.name)
        if field is None:
            continue
        value = kwargs.get(param.name)
        if value is None:
            continue
        if field.collection and isinstance(value, list) and not value:
            continue
        key = (
            field.name,
            type_label(field.element_type),
            field.collection,
            param.relation,
        )
        if key in seen:
            continue
        seen.add(key)
        reads.append(
            {
                "channel": field.name,
                "type": type_label(field.element_type),
                "collection": field.collection,
                "relation": param.relation,
            }
        )
    return reads


def _node_artifact_writes(plan: NodePlan, result: Any) -> list[dict[str, Any]]:
    """State artifacts written by this invocation."""
    if plan.spec.return_mode == "none" or result is None:
        return []
    binding_names: set[str] | None = None
    if plan.spec.return_mode == "passthrough":
        if isinstance(result, Send):
            return []
        if isinstance(result, Command) and isinstance(result.update, Mapping):
            binding_names = {str(key) for key in result.update}
        else:
            return []
    writes: list[dict[str, Any]] = []
    seen: set[tuple[str, str, bool]] = set()
    for binding in plan.output_bindings:
        field_name = binding.field.name
        if binding_names is not None and field_name not in binding_names:
            continue
        key = (
            field_name,
            type_label(binding.output.element_type),
            binding.output.collection,
        )
        if key in seen:
            continue
        seen.add(key)
        writes.append(
            {
                "channel": field_name,
                "type": type_label(binding.output.element_type),
                "collection": binding.output.collection,
            }
        )
    return writes


def _span_input(plan: NodePlan, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: kwargs.get(name) for name in plan.channel_param_names if name in kwargs
    }


def _node_span_metadata(plan: NodePlan) -> dict[str, Any]:
    """Type names for the node span header/chips, derived from annotations."""
    input_fields: dict[str, str] = {}
    input_types: list[str] = []
    for name, field in plan.param_fields.items():
        label = type_label(field.element_type)
        input_fields[name] = label
        if label not in input_types:
            input_types.append(label)
    output_types: list[str] = []
    for binding in plan.output_bindings:
        label = type_label(binding.output.element_type)
        if label not in output_types:
            output_types.append(label)
    metadata: dict[str, Any] = {
        "step": plan.target_name,
        "input_types": input_types,
        "input_fields": input_fields,
    }
    if output_types:
        metadata["output_types"] = output_types
    return metadata


def node_contract_types(plan: NodePlan) -> tuple[Any, ...]:
    """Actual input/output annotation types for contracts structure lookup."""
    found: list[Any] = []
    for param in plan.spec.params:
        element_type = param.element_type
        if element_type is not None and element_type not in found:
            found.append(element_type)
    for binding in plan.output_bindings:
        element_type = binding.output.element_type
        if element_type is not None and element_type not in found:
            found.append(element_type)
    return tuple(found)


def _resource_label(key: Any) -> str:
    if isinstance(key, ResourceKey):
        return f"ResourceKey({key.name!r})"
    if isinstance(key, type):
        return key.__name__
    return str(key)


def node_contract_metadata(
    plan: NodePlan,
    *,
    routes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """JSON-safe description of a compiled node contract for contracts/docs."""
    inputs: list[dict[str, Any]] = []
    for param in plan.spec.params:
        if param.kind == "channel":
            field = plan.param_fields[param.name]
            inputs.append(
                {
                    "parameter": param.name,
                    "kind": "channel",
                    "type": type_label(param.element_type),
                    "channel": field.name,
                    "collection": param.collection,
                    "optional": param.optional,
                    "relation": param.relation,
                }
            )
        elif param.kind == "resource":
            inputs.append(
                {
                    "parameter": param.name,
                    "kind": "dependency" if param.provider is not None else "resource",
                    "type": type_label(param.element_type),
                    "resource": _resource_label(param.resource_key),
                    "optional": param.optional,
                    "provider": (
                        getattr(param.provider, "__name__", repr(param.provider))
                        if param.provider is not None
                        else None
                    ),
                    "scope": param.provider_scope
                    if param.provider is not None
                    else None,
                }
            )
        else:
            inputs.append(
                {
                    "parameter": param.name,
                    "kind": "builtin",
                    "type": type_label(param.element_type),
                    "optional": param.optional,
                    "builtin": param.builtin,
                }
            )
    outputs = [
        {
            "type": type_label(binding.output.element_type),
            "channel": binding.field.name,
            "collection": binding.output.collection,
        }
        for binding in plan.output_bindings
    ]
    metadata: dict[str, Any] = {
        "name": plan.target_name,
        "kind": "router" if plan.router else "node",
        "inputs": inputs,
        "outputs": outputs,
    }
    if routes is not None:
        metadata["routes"] = list(routes)
    return metadata


def _run_cleanups_sync(cleanups: Sequence[Callable[[], Any]]) -> None:
    for cleanup in reversed(cleanups):
        cleanup()


async def _run_cleanups_async(cleanups: Sequence[Callable[[], Any]]) -> None:
    for cleanup in reversed(cleanups):
        result = cleanup()
        if inspect.isawaitable(result):
            await result


def _resolve_resource_params_sync(
    plan: NodePlan,
    kwargs: dict[str, Any],
    runtime: Any,
    config: Any,
) -> list[Callable[[], Any]]:
    cleanups: list[Callable[[], Any]] = []
    try:
        for param in plan.resource_params:
            if param.provider is not None:
                kwargs[param.name] = resolve_dependency_sync(
                    param.provider,
                    registry=plan.target_registry,
                    runtime=runtime,
                    config=config,
                    scope=param.provider_scope,
                    resource_key=param.resource_key,
                    cleanups=cleanups,
                    node=plan.target_name,
                    parameter=param.name,
                )
            else:
                kwargs[param.name] = resolve_resource(
                    param.resource_key,
                    plan.target_registry,
                    runtime,
                    config,
                    node=plan.target_name,
                    parameter=param.name,
                    optional=param.optional,
                )
    except BaseException:
        _run_cleanups_sync(cleanups)
        raise
    return cleanups


async def _resolve_resource_params_async(
    plan: NodePlan,
    kwargs: dict[str, Any],
    runtime: Any,
    config: Any,
) -> list[Callable[[], Any]]:
    cleanups: list[Callable[[], Any]] = []
    try:
        for param in plan.resource_params:
            if param.provider is not None:
                kwargs[param.name] = await resolve_dependency_async(
                    param.provider,
                    registry=plan.target_registry,
                    runtime=runtime,
                    config=config,
                    scope=param.provider_scope,
                    resource_key=param.resource_key,
                    cleanups=cleanups,
                    node=plan.target_name,
                    parameter=param.name,
                )
            else:
                kwargs[param.name] = await resolve_resource_async(
                    param.resource_key,
                    plan.target_registry,
                    runtime,
                    config,
                    node=plan.target_name,
                    parameter=param.name,
                    optional=param.optional,
                )
    except BaseException:
        await _run_cleanups_async(cleanups)
        raise
    return cleanups


def _make_async_wrapper(plan: NodePlan) -> Callable[..., Any]:
    spec = plan.spec
    target_name = plan.target_name

    async def async_wrapper(
        state: Any, runtime: Runtime[Any], config: RunnableConfig
    ) -> Any:
        collector = Outbox() if plan.uses_outbox else None
        if current_trace() is not None:
            with span(target_name, kind="node") as node_span:
                node_span.add_metadata(**_node_span_metadata(plan))
                kwargs, consumed = _resolve_kwargs(
                    plan, state, runtime, config, collector
                )
                cleanups = await _resolve_resource_params_async(
                    plan, kwargs, runtime, config
                )
                try:
                    node_span.add_metadata(reads=_node_artifact_reads(plan, kwargs))
                    node_span.set_input(_span_input(plan, kwargs))
                    result = await spec.fn(**kwargs)
                    node_span.add_metadata(writes=_node_artifact_writes(plan, result))
                    node_span.set_output(result)
                    return _build_updates(
                        plan, result, consumed, runtime, collector, state, config
                    )
                finally:
                    await _run_cleanups_async(cleanups)
        kwargs, consumed = _resolve_kwargs(plan, state, runtime, config, collector)
        cleanups = await _resolve_resource_params_async(plan, kwargs, runtime, config)
        try:
            result = await spec.fn(**kwargs)
            return _build_updates(
                plan, result, consumed, runtime, collector, state, config
            )
        finally:
            await _run_cleanups_async(cleanups)

    async_wrapper.__annotations__ = {
        "state": dict[str, Any],
        "runtime": Runtime[Any],
        "config": RunnableConfig,
        "return": Any,
    }
    async_wrapper.__name__ = target_name
    async_wrapper.__doc__ = getattr(plan.func, "__doc__", None)
    return async_wrapper


def _make_sync_wrapper(plan: NodePlan) -> Callable[..., Any]:
    spec = plan.spec
    target_name = plan.target_name

    def sync_wrapper(state: Any, runtime: Runtime[Any], config: RunnableConfig) -> Any:
        collector = Outbox() if plan.uses_outbox else None
        if current_trace() is not None:
            with span(target_name, kind="node") as node_span:
                node_span.add_metadata(**_node_span_metadata(plan))
                kwargs, consumed = _resolve_kwargs(
                    plan, state, runtime, config, collector
                )
                cleanups = _resolve_resource_params_sync(plan, kwargs, runtime, config)
                try:
                    node_span.add_metadata(reads=_node_artifact_reads(plan, kwargs))
                    node_span.set_input(_span_input(plan, kwargs))
                    result = spec.fn(**kwargs)
                    node_span.add_metadata(writes=_node_artifact_writes(plan, result))
                    node_span.set_output(result)
                    return _build_updates(
                        plan, result, consumed, runtime, collector, state, config
                    )
                finally:
                    _run_cleanups_sync(cleanups)
        kwargs, consumed = _resolve_kwargs(plan, state, runtime, config, collector)
        cleanups = _resolve_resource_params_sync(plan, kwargs, runtime, config)
        try:
            result = spec.fn(**kwargs)
            return _build_updates(
                plan, result, consumed, runtime, collector, state, config
            )
        finally:
            _run_cleanups_sync(cleanups)

    sync_wrapper.__annotations__ = {
        "state": dict[str, Any],
        "runtime": Runtime[Any],
        "config": RunnableConfig,
        "return": Any,
    }
    sync_wrapper.__name__ = target_name
    sync_wrapper.__doc__ = getattr(plan.func, "__doc__", None)
    return sync_wrapper


def build_typed_node(
    fn: Callable[..., Any],
    *,
    state_schema: Any,
    resources: Mapping[Any, Any] | None = None,
    registry: ResourceRegistry | None = None,
    context_schema: Any | None = None,
    name: str | None = None,
) -> Callable[..., Any]:
    """Compile one typed handler into a normal LangGraph node callable."""
    plan = compile_node_plan(
        fn,
        state_schema=state_schema,
        resources=resources,
        registry=registry,
        context_schema=context_schema,
        name=name,
    )
    wrapper = (
        _make_async_wrapper(plan) if plan.spec.is_async else _make_sync_wrapper(plan)
    )
    wrapper_any: Any = wrapper
    wrapper_any.__langtyped_contract__ = node_contract_metadata(plan)
    wrapper_any.__langtyped_contract_types__ = node_contract_types(plan)
    return wrapper


__all__ = ["build_typed_node", "node_contract_metadata", "node_contract_types"]
