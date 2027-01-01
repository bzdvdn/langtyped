"""Thin graph-level composition facade for typed nodes and resources."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal, Self, overload

from langgraph.graph import StateGraph

from ..errors import ContractError, MissingDispatcherError
from ..injection import ResourceRegistry
from ..outbox import (
    OUTBOX_CHANNEL,
    Dispatcher,
    DispatchErrorHandler,
    OutboxAction,
    OutboxDrainReport,
)
from ..outbox import aretry_failed as _aretry_failed
from ..outbox import drain_outbox as _drain_outbox
from ..outbox import drain_outbox_sync as _drain_outbox_sync
from ..outbox import retry_failed as _retry_failed
from ..state.channels import (
    PROVENANCE_CHANNEL,
    type_label,
)
from ..state.provenance_store import ProvenanceSidecar
from .router import build_typed_router
from .schema import schema_fields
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
        self._ignore_contracts: bool = False
        self._contracts_nodes: list[dict[str, Any]] = []
        self._contract_types: dict[str, tuple[Any, ...]] = {}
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

    def _remember_contract(self, wrapper: Any) -> None:
        contract = getattr(wrapper, "__langtyped_contract__", None)
        if not isinstance(contract, Mapping):
            return
        data = dict(contract)
        name = str(data.get("name") or "")
        if not name:
            return
        self._contracts_nodes = [
            item for item in self._contracts_nodes if item.get("name") != name
        ]
        self._contracts_nodes.append(data)
        raw_types = getattr(wrapper, "__langtyped_contract_types__", ()) or ()
        if isinstance(raw_types, tuple):
            self._contract_types[name] = raw_types

    @overload
    def typed_node(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        **node_options: Any,
    ) -> Callable[..., Any]: ...

    @overload
    def typed_node(
        self,
        fn: None = None,
        *,
        name: str | None = None,
        **node_options: Any,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]: ...

    def typed_node(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        **node_options: Any,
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
            self._remember_contract(wrapper)
            self._builder.add_node(wrapper.__name__, wrapper, **node_options)
            return wrapper

        if fn is not None:
            return decorate(fn)
        return decorate

    def node(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        **node_options: Any,
    ) -> Any:
        """Alias for :meth:`typed_node` accepting native LangGraph node options."""
        return self.typed_node(fn, name=name, **node_options)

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
            wrapper = build_typed_router(
                func,
                state_schema=self.state_schema,
                registry=self.registry,
                context_schema=self.context_schema,
                name=name,
            )
            self._remember_contract(wrapper)
            return wrapper

        if fn is not None:
            return decorate(fn)
        return decorate

    def router(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
    ) -> Any:
        """Alias for :meth:`typed_router`."""
        return self.typed_router(fn, name=name)

    def add_edge(self, start_key: Any, end_key: Any) -> Self:
        """Add a native LangGraph edge and return ``self`` for chaining."""
        self._builder.add_edge(start_key, end_key)
        return self

    def chain(self, *nodes: Any) -> Self:
        """Add sequential edges ``START -> a -> b -> END``; returns ``self``."""
        if len(nodes) < 2:
            raise ValueError("chain() requires at least two nodes")
        for left, right in zip(nodes, nodes[1:], strict=False):
            self._builder.add_edge(left, right)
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
        self._remember_contract(wrapped)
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
            self._remember_contract(path)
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

    def contracts(self) -> dict[str, Any]:
        """JSON-safe contract description of schema, nodes, edges and DI."""
        from pydantic import TypeAdapter

        from .contracts_schema import build_type_registry

        fields = schema_fields(self.state_schema)
        field_rows: list[dict[str, Any]] = []
        for name, field in fields.items():
            field_rows.append(
                {
                    "name": name,
                    "type": type_label(field.element_type),
                    "type_ref": type_label(field.element_type),
                    "collection": field.collection,
                    "internal": name in (PROVENANCE_CHANNEL, OUTBOX_CHANNEL),
                }
            )
        public_schema: dict[str, Any] = {}
        try:
            raw_schema = TypeAdapter(self.state_schema).json_schema()
            if isinstance(raw_schema, Mapping):
                public_schema = dict(raw_schema)
        except Exception:  # noqa: BLE001 - best-effort schema for exotic schemas
            public_schema = {
                "title": getattr(self.state_schema, "__name__", "State"),
                "type": "object",
                "properties": {
                    name: {"title": name, "type": "string"}
                    for name, field in fields.items()
                    if name not in (PROVENANCE_CHANNEL, OUTBOX_CHANNEL)
                },
            }
        props = public_schema.get("properties")
        if isinstance(props, dict):
            for hidden in (PROVENANCE_CHANNEL, OUTBOX_CHANNEL):
                props.pop(hidden, None)
        required = public_schema.get("required")
        if isinstance(required, list):
            public_schema["required"] = [
                item
                for item in required
                if item not in (PROVENANCE_CHANNEL, OUTBOX_CHANNEL)
            ]

        prov_field = fields.get(PROVENANCE_CHANNEL)
        if prov_field is None:
            provenance = "off"
        elif any(isinstance(m, ProvenanceSidecar) for m in prov_field.metadata):
            provenance = "sidecar"
        else:
            provenance = "inline"
        outbox = "on" if OUTBOX_CHANNEL in fields else "off"

        node_map: dict[str, dict[str, Any]] = {
            str(item.get("name")): dict(item) for item in self._contracts_nodes
        }
        builder_nodes = getattr(self._builder, "nodes", {}) or {}
        for node_name in builder_nodes:
            text = str(node_name)
            if text.startswith("__") or text in node_map:
                continue
            if text in ("START", "END"):
                continue
            node_map[text] = {
                "name": text,
                "kind": "raw",
                "inputs": [],
                "outputs": [],
            }

        edges: list[dict[str, str]] = []
        raw_edges = getattr(self._builder, "edges", ()) or ()
        for edge in raw_edges:
            if isinstance(edge, tuple) and len(edge) == 2:
                edges.append({"source": str(edge[0]), "target": str(edge[1])})
        edges.sort(key=lambda item: (item["source"], item["target"]))

        branches: list[dict[str, Any]] = []
        raw_branches = getattr(self._builder, "branches", {}) or {}
        if isinstance(raw_branches, Mapping):
            for source, specs in raw_branches.items():
                if not isinstance(specs, Mapping):
                    continue
                for branch_name, branch in specs.items():
                    ends = getattr(branch, "ends", None)
                    routes = (
                        sorted(str(value) for value in ends.values())
                        if isinstance(ends, Mapping)
                        else None
                    )
                    branches.append(
                        {
                            "source": str(source),
                            "name": str(branch_name),
                            "routes": routes,
                        }
                    )

        for node_data in node_map.values():
            for key in ("inputs", "outputs"):
                entries = node_data.get(key)
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if isinstance(entry, dict) and isinstance(entry.get("type"), str):
                        entry["type_ref"] = entry["type"]

        type_roots: list[Any] = [
            field.element_type
            for name, field in fields.items()
            if name not in (PROVENANCE_CHANNEL, OUTBOX_CHANNEL)
        ]
        if self.context_schema is not None:
            type_roots.append(self.context_schema)
        for node_types in self._contract_types.values():
            type_roots.extend(node_types)
        type_registry = build_type_registry(type_roots)

        resources: list[dict[str, Any]] = []
        for key in tuple(self.registry.keys()):
            factory = self.registry.factory_for(key)
            label = (
                f"ResourceKey({key.name!r})"
                if hasattr(key, "name") and type(key).__name__ == "ResourceKey"
                else getattr(key, "__name__", str(key))
            )
            resources.append(
                {
                    "key": label,
                    "kind": "factory" if factory is not None else "value",
                }
            )
        return {
            "name": getattr(self.state_schema, "__name__", str(self.state_schema)),
            "state_schema": getattr(
                self.state_schema, "__qualname__", str(self.state_schema)
            ),
            "context_schema": (
                getattr(self.context_schema, "__name__", str(self.context_schema))
                if self.context_schema is not None
                else None
            ),
            "fields": field_rows,
            "input_schema": public_schema,
            "output_schema": public_schema,
            "types": type_registry,
            "nodes": [node_map[name] for name in sorted(node_map)],
            "edges": edges,
            "branches": branches,
            "resources": resources,
            "provenance": provenance,
            "outbox": outbox,
        }

    def contracts_json(self, *, indent: int = 2) -> str:
        """Serialize :meth:`contracts` as JSON."""
        import json

        return json.dumps(self.contracts(), ensure_ascii=False, indent=indent)

    def chat(self, **kwargs: Any) -> Any:
        """Build a :class:`ChatAssistant` from this graph (lazy import)."""
        from ..chat import ChatAssistant

        return ChatAssistant.from_typed_graph(self, **kwargs)

    def fastapi(
        self,
        *,
        input_builder: Callable[[Any], Any] | None = None,
        input_model: type[Any] | None = None,
        input_field: str | None = None,
        output_field: str = "reply",
        checkpointer: Any | None = None,
        trace_store: Any = ":memory:",
        session_store: Any | None = None,
        budget: Any | None = None,
        pricing: Any | None = None,
        title: str = "langtyped",
        **app_kwargs: Any,
    ) -> Any:
        """Compose a FastAPI app around this graph (requires ``web`` extra)."""
        from ..web import create_chat_app

        assistant = self.chat(
            input_builder=input_builder,
            input_model=input_model,
            input_field=input_field,
            output_field=output_field,
            checkpointer=checkpointer,
            trace_store=trace_store,
            session_store=session_store,
            budget=budget,
            pricing=pricing,
        )
        return create_chat_app(assistant, title=title, **app_kwargs)

    def mcp(
        self,
        *,
        input_builder: Callable[[Any], Any] | None = None,
        input_model: type[Any] | None = None,
        input_field: str | None = None,
        output_field: str = "reply",
        checkpointer: Any | None = None,
        trace_store: Any = ":memory:",
        trace_name: str = "chat",
        session_store: Any | None = None,
        budget: Any | None = None,
        pricing: Any | None = None,
        **server_kwargs: Any,
    ) -> Any:
        """Expose this graph as an MCP server (requires ``mcp`` extra).

        Builds a :class:`ChatAssistant` via :meth:`chat` with the same input,
        session and trace options as :meth:`fastapi`, then returns a FastMCP
        server. Server keyword arguments are forwarded to
        :func:`langtyped.mcp.create_mcp_server`.
        """
        from ..mcp import create_mcp_server

        assistant = self.chat(
            input_builder=input_builder,
            input_model=input_model,
            input_field=input_field,
            output_field=output_field,
            checkpointer=checkpointer,
            trace_store=trace_store,
            trace_name=trace_name,
            session_store=session_store,
            budget=budget,
            pricing=pricing,
        )
        return create_mcp_server(assistant, **server_kwargs)

    def test_client(
        self,
        *,
        overrides: Mapping[Any, Any] | None = None,
        checkpointer: Any | None = None,
        trace_store: Any | None = None,
        config: Mapping[str, Any] | None = None,
        compile_kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        """Return a :class:`GraphTestClient` wired to this graph."""
        from ..testing import GraphTestClient

        return GraphTestClient(
            self,
            overrides=overrides,
            checkpointer=checkpointer,
            trace_store=trace_store,
            config=config,
            compile_kwargs=compile_kwargs,
        )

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
