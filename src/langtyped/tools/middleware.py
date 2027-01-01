"""LangChain middleware adapter for :class:`ToolCatalog` (optional extra)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from .catalog import ToolCatalog, ToolFilter


def _last_text(messages: Any) -> str:
    if not isinstance(messages, (list, tuple)):
        return ""
    for message in reversed(messages):
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    text = block.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            text = "".join(parts).strip()
            if text:
                return text
    return ""


class CatalogMiddleware(AgentMiddleware[Any, Any]):
    """Refresh ``request.tools`` from the catalog before every model call.

    This makes deferred tool groups actually reach the model on the next round
    after ``load_tools`` activates them. An optional ``selector`` callback maps
    the latest user message to a :class:`ToolFilter` for per-question visibility.
    """

    def __init__(
        self,
        catalog: ToolCatalog,
        *,
        selector: Callable[[str], ToolFilter | None] | None = None,
    ) -> None:
        super().__init__()
        self.catalog = catalog
        self.selector = selector

    def _request(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        tool_filter = (
            self.selector(_last_text(getattr(request, "messages", ())))
            if self.selector is not None
            else None
        )
        raw_tools = list(self.catalog.visible_tools(tool_filter).values())
        tools: list[Any] = list(raw_tools)
        return request.override(tools=tools)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        return handler(self._request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Any],
    ) -> Any:
        return await handler(self._request(request))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        tool_call = getattr(request, "tool_call", None)
        name = tool_call.get("name") if isinstance(tool_call, dict) else None
        if isinstance(name, str) and name:
            target = self.catalog.resolve_sync(name)
            if target is not None:
                return handler(request.override(tool=target))
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Any],
    ) -> Any:
        tool_call = getattr(request, "tool_call", None)
        name = tool_call.get("name") if isinstance(tool_call, dict) else None
        if isinstance(name, str) and name:
            target = await self.catalog.resolve(name)
            if target is not None:
                return await handler(request.override(tool=target))
        return await handler(request)


__all__ = ["CatalogMiddleware"]
