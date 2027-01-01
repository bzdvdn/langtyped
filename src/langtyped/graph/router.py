"""Typed conditional-edge routers for LangGraph graphs."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from enum import Enum
from typing import Any, Literal, get_args, get_origin, overload

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime

from ..errors import ContractError
from ..injection import ResourceRegistry
from .compiler import NodePlan, compile_node_plan
from .signature import parse_annotation
from .wrapper import (
    _resolve_kwargs,
    _resolve_resource_params_async,
    _resolve_resource_params_sync,
    _run_cleanups_async,
    _run_cleanups_sync,
    node_contract_metadata,
    node_contract_types,
)


def route_options_from_annotation(
    annotation: Any, *, name: str
) -> tuple[str, ...] | None:
    """Extract statically declared route values from a router return annotation."""
    base, _metadata, optional = parse_annotation(annotation)
    if optional:
        raise ContractError(
            f"router {name!r}: return annotation must not be optional; "
            "return a concrete route or use a fallback route"
        )
    origin = get_origin(base)
    if origin is Literal:
        values = get_args(base)
        if not values or not all(isinstance(value, str) for value in values):
            raise ContractError(
                f"router {name!r}: Literal return annotation must contain "
                f"one or more string routes, got {annotation!r}"
            )
        return tuple(dict.fromkeys(values))
    if isinstance(base, type) and issubclass(base, Enum):
        route_values: list[str] = []
        for member in base:
            if not isinstance(member.value, str):
                raise ContractError(
                    f"router {name!r}: Enum routes must have string values, "
                    f"got {member.value!r}"
                )
            route_values.append(member.value)
        if not route_values:
            raise ContractError(f"router {name!r}: Enum return type has no routes")
        return tuple(dict.fromkeys(route_values))
    if base is str:
        return None
    raise ContractError(
        f"router {name!r}: return annotation must be str, Literal[...] or a "
        f"str Enum, got {annotation!r}"
    )


def _normalize_route(result: Any, *, options: tuple[str, ...] | None, name: str) -> str:
    value = result.value if isinstance(result, Enum) else result
    if not isinstance(value, str):
        raise ContractError(
            f"typed_router {name!r} must return a route string or str Enum, "
            f"got {type(result).__name__}"
        )
    if options is not None and value not in options:
        raise ContractError(
            f"typed_router {name!r} returned route {value!r}; declared routes: "
            f"{list(options)}"
        )
    return value


def _resolve_router_kwargs_sync(
    plan: NodePlan,
    state: Any,
    runtime: Any,
    config: Any,
) -> tuple[dict[str, Any], list[Callable[[], Any]]]:
    kwargs, _consumed = _resolve_kwargs(plan, state, runtime, config, None)
    cleanups = _resolve_resource_params_sync(plan, kwargs, runtime, config)
    return kwargs, cleanups


async def _resolve_router_kwargs_async(
    plan: NodePlan,
    state: Any,
    runtime: Any,
    config: Any,
) -> tuple[dict[str, Any], list[Callable[[], Any]]]:
    kwargs, _consumed = _resolve_kwargs(plan, state, runtime, config, None)
    cleanups = await _resolve_resource_params_async(plan, kwargs, runtime, config)
    return kwargs, cleanups


def _make_sync_router_wrapper(
    plan: NodePlan, options: tuple[str, ...] | None
) -> Callable[..., Any]:
    target_name = plan.target_name

    def router_wrapper(
        state: Any,
        runtime: Runtime[Any] | None = None,
        config: RunnableConfig | None = None,
    ) -> Any:
        resolved_config = config if config is not None else {}
        kwargs, cleanups = _resolve_router_kwargs_sync(
            plan, state, runtime, resolved_config
        )
        try:
            result = plan.func(**kwargs)
            if inspect.isawaitable(result):
                close = getattr(result, "close", None)
                if callable(close):
                    close()
                raise ContractError(
                    f"typed_router {target_name!r} returned an awaitable from a sync "
                    "function; declare it async def or return a route directly"
                )
            return _normalize_route(result, options=options, name=target_name)
        finally:
            _run_cleanups_sync(cleanups)

    router_wrapper.__annotations__ = {
        "state": dict[str, Any],
        "runtime": Runtime[Any],
        "config": RunnableConfig,
        "return": plan.spec.return_annotation,
    }
    router_wrapper.__name__ = target_name
    router_wrapper.__doc__ = getattr(plan.func, "__doc__", None)
    router_any: Any = router_wrapper
    router_any.fn = plan.func
    router_any.__langtyped_typed_router__ = True
    router_any.__langtyped_router_name__ = target_name
    router_any.__langtyped_route_options__ = options
    return router_wrapper


def _make_async_router_wrapper(
    plan: NodePlan, options: tuple[str, ...] | None
) -> Callable[..., Any]:
    target_name = plan.target_name

    async def router_wrapper(
        state: Any,
        runtime: Runtime[Any] | None = None,
        config: RunnableConfig | None = None,
    ) -> Any:
        resolved_config = config if config is not None else {}
        kwargs, cleanups = await _resolve_router_kwargs_async(
            plan, state, runtime, resolved_config
        )
        try:
            result = plan.func(**kwargs)
            if inspect.isawaitable(result):
                result = await result
            return _normalize_route(result, options=options, name=target_name)
        finally:
            await _run_cleanups_async(cleanups)

    router_wrapper.__annotations__ = {
        "state": dict[str, Any],
        "runtime": Runtime[Any],
        "config": RunnableConfig,
        "return": plan.spec.return_annotation,
    }
    router_wrapper.__name__ = target_name
    router_wrapper.__doc__ = getattr(plan.func, "__doc__", None)
    router_any: Any = router_wrapper
    router_any.fn = plan.func
    router_any.__langtyped_typed_router__ = True
    router_any.__langtyped_router_name__ = target_name
    router_any.__langtyped_route_options__ = options
    return router_wrapper


def build_typed_router(
    fn: Callable[..., Any],
    *,
    state_schema: Any,
    resources: Mapping[Any, Any] | None = None,
    registry: ResourceRegistry | None = None,
    context_schema: Any | None = None,
    name: str | None = None,
) -> Callable[..., Any]:
    """Compile a typed router into a LangGraph conditional-edge path callable."""
    plan = compile_node_plan(
        fn,
        state_schema=state_schema,
        resources=resources,
        registry=registry,
        context_schema=context_schema,
        name=name,
        router=True,
    )
    options = route_options_from_annotation(
        plan.spec.return_annotation, name=plan.target_name
    )
    wrapper = (
        _make_async_router_wrapper(plan, options)
        if plan.spec.is_async
        else _make_sync_router_wrapper(plan, options)
    )
    wrapper_any: Any = wrapper
    wrapper_any.__langtyped_contract__ = node_contract_metadata(
        plan, routes=list(options) if options is not None else None
    )
    wrapper_any.__langtyped_contract_types__ = node_contract_types(plan)
    return wrapper


@overload
def typed_router(
    fn: Callable[..., Any],
    *,
    state_schema: Any,
    resources: Mapping[Any, Any] | None = None,
    registry: ResourceRegistry | None = None,
    context_schema: Any | None = None,
    name: str | None = None,
) -> Callable[..., Any]: ...


@overload
def typed_router(
    fn: None = None,
    *,
    state_schema: Any,
    resources: Mapping[Any, Any] | None = None,
    registry: ResourceRegistry | None = None,
    context_schema: Any | None = None,
    name: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...


def typed_router(
    fn: Callable[..., Any] | None = None,
    *,
    state_schema: Any,
    resources: Mapping[Any, Any] | None = None,
    registry: ResourceRegistry | None = None,
    context_schema: Any | None = None,
    name: str | None = None,
) -> Any:
    """Wrap a typed conditional-edge router for an existing state schema.

    Router parameters resolve exactly like ``typed_node`` inputs (typed state
    fields, Pydantic coercion, DI resources and context), while the return
    annotation must be ``str``, ``Literal[...]`` or a str ``Enum``. No state
    update, provenance or outbox record is written by a router.

    Use it as ``@typed_router(state_schema=State)`` or wrap a function directly,
    then pass the result to ``StateGraph.add_conditional_edges`` (or
    ``TypedGraph.add_conditional_edges``, which also auto-builds/validates
    ``path_map`` from ``Literal``/``Enum`` return annotations).
    """
    if state_schema is None:
        raise TypeError("typed_router() requires state_schema=...")
    if fn is not None:
        return build_typed_router(
            fn,
            state_schema=state_schema,
            resources=resources,
            registry=registry,
            context_schema=context_schema,
            name=name,
        )

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        return build_typed_router(
            func,
            state_schema=state_schema,
            resources=resources,
            registry=registry,
            context_schema=context_schema,
            name=name,
        )

    return decorate


__all__ = [
    "build_typed_router",
    "route_options_from_annotation",
    "typed_router",
]
