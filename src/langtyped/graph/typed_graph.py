"""Thin graph-level composition facade for typed nodes and resources."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal, Self, overload

from langgraph.graph import StateGraph

from ..errors import ContractError, MissingDispatcherError
from ..injection import ResourceRegistry
from ..outbox import (
    Dispatcher,
    DispatchErrorHandler,
    OutboxAction,
    OutboxDrainReport,
)
from ..outbox import aretry_failed as _aretry_failed
from ..outbox import drain_outbox as _drain_outbox
from ..outbox import drain_outbox_sync as _drain_outbox_sync
from ..outbox import retry_failed as _retry_failed
from .router import build_typed_router
from .wrapper import build_typed_node


class TypedGraph:
    """Composition root for one schema, its resources, nodes and dispatchers.

    This is a thin authoring facade, not a replacement runtime: every typed
    node is compiled into a normal LangGraph node and registered on a real
    ``StateGraph``. ``builder`` exposes the native graph for raw nodes and
    advanced topology; ``compile()`` returns the normal compiled LangGraph
    graph. Execution, checkpointer, streaming and interrupts stay native.
    """

    def __init__(
        self,
        state_schema: Any,
        *,
        registry: ResourceRegistry | None = None,
        resources: Mapping[Any, Any] | None = None,
        context_schema: Any | None = None,
        dispatchers: Mapping[str, Dispatcher] | None = None,
        default_dispatcher: Dispatcher | None = None,
    ) -> None:
        if state_schema is None:
            raise TypeError("TypedGraph() requires state_schema=...")
        self.state_schema = state_schema
        self.context_schema = context_schema
        self.registry = registry if registry is not None else ResourceRegistry()
        if resources:
            for key, value in resources.items():
                self.registry.register(key, value)
        self._builder: Any = StateGraph(
            state_schema,
            context_schema=context_schema,
        )
        self._dispatchers: dict[str, Dispatcher] = {}
        self._default_dispatcher: Dispatcher | None = None
        if dispatchers:
            for kind, dispatcher in dispatchers.items():
                self.register_dispatcher(str(kind), dispatcher)
        if default_dispatcher is not None:
            self.default_dispatcher(default_dispatcher)

    @property
    def builder(self) -> Any:
        """The underlying native LangGraph ``StateGraph``."""
        return self._builder

    @property
    def dispatchers(self) -> Mapping[str, Dispatcher]:
        """A snapshot of registered outbox dispatchers by action kind."""
        return dict(self._dispatchers)

    def register(self, key: Any, value: Any) -> Self:
        """Register a static DI resource for every node in this graph."""
        self.registry.register(key, value)
        return self

    def override(self, key: Any, value: Any) -> Self:
        """Replace or add a static DI resource (useful for tests)."""
        self.registry.override(key, value)
        return self

    def factory(
        self,
        key: Any,
        fn: Callable[..., Any],
        *,
        scope: Literal["run", "call"] = "run",
    ) -> Self:
        """Register a run/call-scoped resource factory."""
        self.registry.factory(key, fn, scope=scope)
        return self

    @overload
    def typed_node(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
    ) -> Callable[..., Any]: ...

    @overload
    def typed_node(
        self,
        fn: None = None,
        *,
        name: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...

    def typed_node(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
    ) -> Any:
        """Wrap a handler with this graph's schema/resources and add the node.

        Works both as ``@graph.typed_node`` and
        ``@graph.typed_node(name="custom")``; ``graph.typed_node(fn)`` returns
        the compiled wrapper after registering it on ``builder``.
        """

        def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
            wrapper = build_typed_node(
                func,
                state_schema=self.state_schema,
                registry=self.registry,
                context_schema=self.context_schema,
                name=name,
            )
            self._builder.add_node(wrapper.__name__, wrapper)
            return wrapper

        if fn is not None:
            return decorate(fn)
        return decorate

    @overload
    def typed_router(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
    ) -> Callable[..., Any]: ...

    @overload
    def typed_router(
        self,
        fn: None = None,
        *,
        name: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...

    def typed_router(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
    ) -> Any:
        """Wrap a typed conditional-edge router with this graph's schema/resources.

        Works as ``@graph.typed_router`` or ``graph.typed_router(fn)``; the
        returned callable is passed to :meth:`add_conditional_edges` (or the
        native builder). Routers read typed state fields/DI resources and return
        a route string, ``Literal[...]`` value or str ``Enum`` member.
        """

        def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
            return build_typed_router(
                func,
                state_schema=self.state_schema,
                registry=self.registry,
                context_schema=self.context_schema,
                name=name,
            )

        if fn is not None:
            return decorate(fn)
        return decorate

    def add_edge(self, start_key: Any, end_key: Any) -> Self:
        """Add a native LangGraph edge and return ``self`` for chaining."""
        self._builder.add_edge(start_key, end_key)
        return self

    def add_typed_conditional_edges(
        self,
        source: str,
        router: Callable[..., Any],
        path_map: Any = None,
        *,
        name: str | None = None,
    ) -> Self:
        """Wrap an undecorated typed router and add conditional edges.

        Equivalent to decorating ``router`` with :meth:`typed_router` and
        calling :meth:`add_conditional_edges`, without a decorator::

            def choose_approval(decision: Decision) -> Literal["approval", "finalize"]:
                return "approval" if decision.requires_approval else "finalize"

            tg.add_typed_conditional_edges("decide", choose_approval)

        The router is compiled with this graph's schema, resources and context;
        ``Literal``/str ``Enum`` return annotations auto-build and validate
        ``path_map``. Already-wrapped typed routers are accepted too.
        """
        if not callable(router):
            raise TypeError("router must be callable")
        if getattr(router, "__langtyped_typed_router__", False) and name is None:
            wrapped = router
        else:
            original = getattr(router, "fn", router)
            wrapped = build_typed_router(
                original,
                state_schema=self.state_schema,
                registry=self.registry,
                context_schema=self.context_schema,
                name=name,
            )
        return self.add_conditional_edges(source, wrapped, path_map)

    def add_conditional_edges(
        self,
        source: str,
        path: Any,
        path_map: Any = None,
    ) -> Self:
        """Add conditional edges; auto-map/validate typed router routes.

        Raw path callables behave exactly like native LangGraph. For a router
        created with :meth:`typed_router`/``typed_router``, a ``Literal``/str
        ``Enum`` return annotation supplies the default identity ``path_map``;
        an explicit ``path_map`` must contain exactly those route keys.
        """
        if getattr(path, "__langtyped_typed_router__", False):
            router_name = str(
                getattr(
                    path,
                    "__langtyped_router_name__",
                    getattr(path, "__name__", "router"),
                )
            )
            options = getattr(path, "__langtyped_route_options__", None)
            if options is not None:
                option_set = set(options)
                if path_map is None:
                    path_map = {option: option for option in options}
                elif isinstance(path_map, Mapping):
                    mapping = {str(key): str(value) for key, value in path_map.items()}
                    missing = [option for option in options if option not in mapping]
                    extra = [key for key in mapping if key not in option_set]
                    if missing:
                        raise ContractError(
                            f"typed_router {router_name!r} can return routes "
                            f"{missing} missing from path_map"
                        )
                    if extra:
                        raise ContractError(
                            f"typed_router {router_name!r} path_map contains "
                            f"routes {extra} not declared by its return annotation"
                        )
                    path_map = mapping
                elif isinstance(path_map, (list, tuple)):
                    names = [str(item) for item in path_map]
                    missing = [option for option in options if option not in names]
                    extra = [name for name in names if name not in option_set]
                    if missing:
                        raise ContractError(
                            f"typed_router {router_name!r} can return routes "
                            f"{missing} missing from path_map"
                        )
                    if extra:
                        raise ContractError(
                            f"typed_router {router_name!r} path_map contains "
                            f"routes {extra} not declared by its return annotation"
                        )
                    path_map = {name: name for name in names}
                else:
                    raise ContractError(
                        f"typed_router {router_name!r}: path_map must be a "
                        "mapping, a sequence of node names or None"
                    )
        self._builder.add_conditional_edges(source, path, path_map)
        return self

    def compile(self, **kwargs: Any) -> Any:
        """Compile the underlying ``StateGraph`` and return LangGraph's graph."""
        return self._builder.compile(**kwargs)

    def register_dispatcher(self, kind: str, fn: Dispatcher) -> Self:
        """Register the outbox dispatcher for one ``OutboxAction.kind``."""
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("dispatcher kind must be a non-empty string")
        if not callable(fn):
            raise TypeError("dispatcher must be callable")
        self._dispatchers[kind] = fn
        return self

    def default_dispatcher(self, fn: Dispatcher) -> Self:
        """Register a fallback dispatcher for kinds without a specific one."""
        if not callable(fn):
            raise TypeError("dispatcher must be callable")
        self._default_dispatcher = fn
        return self

    def dispatch(self, action: OutboxAction) -> Any:
        """Route one outbox action by kind; supports sync and async handlers."""
        handler = self._dispatchers.get(action.kind) or self._default_dispatcher
        if handler is None:
            raise MissingDispatcherError(
                f"no outbox dispatcher registered for kind {action.kind!r} "
                f"(action {action.id!r}); register_dispatcher() or "
                "default_dispatcher() first"
            )
        return handler(action)

    def drain_outbox_sync(
        self,
        graph: Any,
        config: Mapping[str, Any],
        *,
        on_error: DispatchErrorHandler | None = None,
        as_node: str | None = None,
    ) -> OutboxDrainReport:
        """Drain committed outbox actions using registered dispatchers."""
        return _drain_outbox_sync(
            graph,
            config,
            self.dispatch,
            on_error=on_error,
            as_node=as_node,
        )

    async def drain_outbox(
        self,
        graph: Any,
        config: Mapping[str, Any],
        *,
        on_error: DispatchErrorHandler | None = None,
        as_node: str | None = None,
    ) -> OutboxDrainReport:
        """Async drain committed outbox actions using registered dispatchers."""
        return await _drain_outbox(
            graph,
            config,
            self.dispatch,
            on_error=on_error,
            as_node=as_node,
        )

    adrain_outbox = drain_outbox

    def retry_failed(
        self,
        graph: Any,
        config: Mapping[str, Any],
        *,
        as_node: str | None = None,
    ) -> tuple[str, ...]:
        """Reset failed outbox actions to pending via the module helper."""
        return _retry_failed(graph, config, as_node=as_node)

    async def aretry_failed(
        self,
        graph: Any,
        config: Mapping[str, Any],
        *,
        as_node: str | None = None,
    ) -> tuple[str, ...]:
        """Async reset of failed outbox actions."""
        return await _aretry_failed(graph, config, as_node=as_node)


__all__ = ["TypedGraph"]
