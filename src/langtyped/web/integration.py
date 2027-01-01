"""Embed langtyped routers into an existing FastAPI application (no new app)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

from .._extras import require_extra
from ..tracing.store import open_trace_store
from .chat import create_chat_router
from .contracts import create_contracts_router
from .knowledge import create_knowledge_router
from .trace import create_trace_router


class LangtypedIntegration:
    """Composable chat/trace/contracts/knowledge routers for an existing app.

    The existing FastAPI app keeps ownership of its routes, middleware, auth,
    static files, ``/docs`` and lifespan. ``integration.router`` contains only
    langtyped routes under configurable prefixes; ``integration.lifespan()``
    closes resources owned by the integration (or compose it with
    :func:`compose_lifespan`). Group dependencies can protect chat and admin
    routes with the host app's own FastAPI auth dependencies.
    """

    def __init__(
        self,
        assistant: Any | None = None,
        *,
        contracts: Any | None = None,
        trace_store: Any | None = None,
        chat_prefix: str = "/langtyped/api",
        admin_prefix: str = "/langtyped",
        trace_prefix: str | None = None,
        contracts_prefix: str | None = None,
        knowledge_prefix: str | None = None,
        chat_routes: Any | None = None,
        chat_dependencies: Sequence[Any] | None = None,
        admin_dependencies: Sequence[Any] | None = None,
        knowledge_dependencies: Sequence[Any] | None = None,
        request_factory: Any | None = None,
        request_overrides: Any | None = None,
        with_health: bool = True,
        trace_columns: Sequence[Any] | None = None,
        export_limit: int = 500,
        max_detail_spans: int = 500,
        sse_poll_interval: float = 0.5,
        sse_heartbeat_interval: float = 15.0,
        knowledge: Any | None = None,
        knowledge_connectors: Mapping[str, Any] | None = None,
        knowledge_sync: Mapping[str, Callable[[], Any]] | None = None,
        include_chat: bool = True,
        include_trace: bool = True,
        include_contracts: bool = True,
        include_contracts_ui: bool = True,
        include_knowledge: bool = True,
        username: str | None = None,
        password: str | None = None,
        close_assistant: bool = True,
        close_trace_store: bool = False,
    ) -> None:
        require_extra("web.LangtypedIntegration", "fastapi", "web")
        from fastapi import APIRouter

        if (username is None) != (password is None):
            raise ValueError("username and password must be provided together")
        if include_chat and assistant is None:
            raise ValueError("include_chat=True requires an assistant")
        self.assistant = assistant
        self._close_assistant = bool(close_assistant and assistant is not None)
        self._closed = False
        self._owned_trace_store: Any = None
        self._close_trace_store = close_trace_store

        contracts_provider = (
            contracts
            if contracts is not None
            else getattr(assistant, "typed_graph", None)
        )
        trace_source = (
            trace_store
            if trace_store is not None
            else getattr(assistant, "store", None)
        )
        if include_trace and trace_source is None:
            raise ValueError("include_trace=True requires trace_store=... or assistant")
        self.trace_store: Any = trace_source
        if include_trace and trace_source is not None:
            if isinstance(trace_source, (str, Path)):
                self.trace_store = open_trace_store(trace_source)
                self._owned_trace_store = self.trace_store
            elif close_trace_store:
                self._close_trace_store = True
            elif (
                assistant is not None
                and getattr(assistant, "store", None) is trace_source
            ):
                self._close_trace_store = False
        elif not include_trace and trace_source is not None and close_trace_store:
            self.trace_store = trace_source

        self.chat_router: Any = None
        self.trace_router: Any = None
        self.contracts_router: Any = None
        self.knowledge_router: Any = None

        if include_chat and assistant is not None:
            self.chat_router = create_chat_router(
                assistant,
                prefix=chat_prefix,
                routes=chat_routes,
                with_health=with_health,
                request_factory=request_factory,
                request_overrides=request_overrides,
            )

        contracts_link = bool(
            include_contracts
            and include_contracts_ui
            and contracts_provider is not None
        )
        if include_trace and self.trace_store is not None:
            self.trace_router = create_trace_router(
                self.trace_store,
                username=username,
                password=password,
                prefix=trace_prefix if trace_prefix is not None else admin_prefix,
                export_limit=export_limit,
                max_detail_spans=max_detail_spans,
                sse_poll_interval=sse_poll_interval,
                sse_heartbeat_interval=sse_heartbeat_interval,
                columns=trace_columns,
                assistant=assistant,
                contracts=None,
                include_contracts=False,
                show_contracts_link=contracts_link,
            )

        if include_contracts and contracts_provider is not None:
            self.contracts_router = create_contracts_router(
                contracts_provider,
                prefix=contracts_prefix
                if contracts_prefix is not None
                else admin_prefix,
                username=username,
                password=password,
                include_ui=include_contracts_ui,
            )

        if include_knowledge and knowledge is not None:
            self.knowledge_router = create_knowledge_router(
                knowledge,
                connectors=knowledge_connectors,
                sync=knowledge_sync,
                username=username,
                password=password,
                prefix=knowledge_prefix
                if knowledge_prefix is not None
                else admin_prefix,
            )

        router = APIRouter()
        if self.chat_router is not None:
            router.include_router(
                self.chat_router,
                dependencies=list(chat_dependencies or ()),
            )
        if self.trace_router is not None:
            router.include_router(
                self.trace_router,
                dependencies=list(admin_dependencies or ()),
            )
        if self.contracts_router is not None:
            router.include_router(
                self.contracts_router,
                dependencies=list(admin_dependencies or ()),
            )
        if self.knowledge_router is not None:
            deps = (
                knowledge_dependencies
                if knowledge_dependencies is not None
                else admin_dependencies
            )
            router.include_router(
                self.knowledge_router,
                dependencies=list(deps or ()),
            )
        self.router = router
        routers: dict[str, Any] = {}
        for name, value in (
            ("chat", self.chat_router),
            ("trace", self.trace_router),
            ("contracts", self.contracts_router),
            ("knowledge", self.knowledge_router),
        ):
            if value is not None:
                routers[name] = value
        self.routers = routers

    @asynccontextmanager
    async def lifespan(self) -> AsyncIterator[None]:
        """Close owned resources when the host app shuts down."""
        try:
            yield
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        assistant_store = (
            getattr(self.assistant, "store", None)
            if self.assistant is not None
            else None
        )
        if self._close_assistant and self.assistant is not None:
            self.assistant.close()
        if self._owned_trace_store is not None:
            self._owned_trace_store.close()
        elif (
            self._close_trace_store
            and self.trace_store is not None
            and self.trace_store is not assistant_store
            and callable(getattr(self.trace_store, "close", None))
        ):
            self.trace_store.close()

    def __enter__(self) -> LangtypedIntegration:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def compose_lifespan(
    existing: Callable[[Any], Any] | Any | None = None,
    *managers: Any,
    **kwargs: Any,
) -> Callable[[Any], Any]:
    """Compose an existing FastAPI lifespan with LangtypedIntegration(s).

    ``managers`` may be :class:`LangtypedIntegration` instances, lifespan
    callables taking ``app``, or async context manager objects. Extra keyword
    args are forwarded to the existing lifespan callable if present.
    """

    @asynccontextmanager
    async def lifespan(app: Any) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            if existing is not None:
                entered = existing(app, **kwargs) if callable(existing) else existing
                await stack.enter_async_context(entered)
            for manager in managers:
                if isinstance(manager, LangtypedIntegration):
                    await stack.enter_async_context(manager.lifespan())
                elif callable(manager):
                    await stack.enter_async_context(manager(app))
                else:
                    await stack.enter_async_context(manager)
            yield

    return lifespan


__all__ = ["LangtypedIntegration", "compose_lifespan"]
