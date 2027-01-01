"""LangChain middleware adapter for :class:`ToolCatalog` (optional extra)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.types import Command

from ..injection import use_resources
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
                request = request.override(tool=target)
        if self.catalog.resources is not None:
            with use_resources(self.catalog.resources):
                return handler(request)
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
                request = request.override(tool=target)
        if self.catalog.resources is not None:
            with use_resources(self.catalog.resources):
                return await handler(request)
        return await handler(request)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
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
                elif block.get("type") == "text" and isinstance(
                    block.get("content"), str
                ):
                    parts.append(block["content"])
            else:
                parts.append(str(block))
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _truncate_text(text: str, limit: int | None) -> str:
    if limit is None or len(text) <= limit:
        return text
    if limit <= 0:
        return ""
    marker = f"\n… [truncated: {len(text) - max(0, limit)} chars omitted]"
    if len(marker) >= limit:
        return text[:limit]
    keep = max(0, limit - len(marker))
    return text[:keep].rstrip() + marker


class ToolLoopMiddleware(AgentMiddleware[Any, Any]):
    """Bound tool observations and fold older results between model calls.

    Designed for LangChain ``create_agent`` tool loops:

    - each tool result returned to the model is truncated to
      ``max_observation_chars`` (a tool's own ``metadata``/attribute
      ``max_observation_chars`` overrides the default);
    - older ``ToolMessage`` results beyond ``keep_recent_observations`` are
      replaced with a compact summary before each model call;
    - optionally, after ``max_rounds`` tool rounds the model is called with no
      tools and a force-final instruction so the loop always terminates.

    Full transcript messages are not mutated in place; model requests receive
    copied/updated messages.
    """

    def __init__(
        self,
        *,
        max_observation_chars: int | None = 16_000,
        keep_recent_observations: int | None = 2,
        max_rounds: int | None = None,
        force_final_prompt: str = (
            "Tool budget reached. Answer the user's request using the "
            "observations already gathered; do not call tools."
        ),
    ) -> None:
        super().__init__()
        if max_observation_chars is not None and max_observation_chars < 1:
            raise ValueError("max_observation_chars must be >= 1 or None")
        if keep_recent_observations is not None and keep_recent_observations < 0:
            raise ValueError("keep_recent_observations must be >= 0 or None")
        if max_rounds is not None and max_rounds < 1:
            raise ValueError("max_rounds must be >= 1 or None")
        self.max_observation_chars = max_observation_chars
        self.keep_recent_observations = keep_recent_observations
        self.max_rounds = max_rounds
        self.force_final_prompt = force_final_prompt

    @staticmethod
    def _metadata_value(value: Any, key: str, default: Any = None) -> Any:
        metadata = getattr(value, "metadata", None)
        if isinstance(metadata, dict) and key in metadata:
            return metadata[key]
        return getattr(value, key, default)

    def _limit_for_tool(self, tool: Any, default: int | None) -> int | None:
        if tool is None:
            return default
        value = self._metadata_value(tool, "max_observation_chars", None)
        if value is None:
            return default
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return default
        return parsed if parsed > 0 else default

    def _truncate_message(
        self, message: ToolMessage, *, limit: int | None
    ) -> ToolMessage:
        text = _content_text(message.content)
        clipped = _truncate_text(text, limit)
        if clipped == text:
            return message
        metadata = dict(getattr(message, "response_metadata", None) or {})
        metadata.update(
            {
                "langtyped_truncated": True,
                "langtyped_full_chars": len(text),
            }
        )
        return message.model_copy(
            update={"content": clipped, "response_metadata": metadata}
        )

    def _fold_messages(self, messages: Any) -> Any:
        if not isinstance(messages, (list, tuple)):
            return messages
        tool_indices = [
            index
            for index, message in enumerate(messages)
            if isinstance(message, ToolMessage)
        ]
        keep = self.keep_recent_observations
        folded: set[int] = set()
        if keep is not None:
            if keep == 0:
                folded = set(tool_indices)
            elif len(tool_indices) > keep:
                folded = set(tool_indices[: len(tool_indices) - keep])
        updated: list[Any] = []
        for index, message in enumerate(messages):
            if not isinstance(message, ToolMessage):
                updated.append(message)
                continue
            if index in folded:
                text = _content_text(message.content)
                name = getattr(message, "name", "") or "tool"
                summary = f"[earlier tool result omitted: {name}, {len(text)} chars]"
                metadata = dict(getattr(message, "response_metadata", None) or {})
                metadata["langtyped_folded"] = True
                updated.append(
                    message.model_copy(
                        update={"content": summary, "response_metadata": metadata}
                    )
                )
            else:
                updated.append(
                    self._truncate_message(message, limit=self.max_observation_chars)
                )
        return updated

    @staticmethod
    def _tool_rounds(messages: Any) -> int:
        if not isinstance(messages, (list, tuple)):
            return 0
        rounds = 0
        for message in messages:
            tool_calls = getattr(message, "tool_calls", None)
            if isinstance(tool_calls, list) and tool_calls:
                rounds += 1
        return rounds

    def _request(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        messages = self._fold_messages(list(request.messages))
        overrides: dict[str, Any] = {"messages": messages}
        if (
            self.max_rounds is not None
            and self._tool_rounds(messages) >= self.max_rounds
        ):
            overrides["tools"] = []
            existing = request.system_message
            prompt = self.force_final_prompt
            if existing is None:
                overrides["system_message"] = SystemMessage(content=prompt)
            else:
                content = _content_text(existing.content)
                overrides["system_message"] = existing.model_copy(
                    update={"content": f"{content}\n\n{prompt}".strip()}
                )
        return request.override(**overrides)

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

    def _tool_request(self, request: ToolCallRequest, result: Any) -> Any:
        if isinstance(result, ToolMessage):
            tool = getattr(request, "tool", None)
            cap = self._limit_for_tool(tool, self.max_observation_chars)
            return self._truncate_message(result, limit=cap)
        update = getattr(result, "update", None)
        if isinstance(update, dict) and isinstance(update.get("messages"), list):
            tool = getattr(request, "tool", None)
            cap = self._limit_for_tool(tool, self.max_observation_chars)
            messages = [
                self._truncate_message(item, limit=cap)
                if isinstance(item, ToolMessage)
                else item
                for item in update["messages"]
            ]
            update = {**update, "messages": messages}
            return type(result)(update=update)
        return result

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        return cast(
            "ToolMessage | Command[Any]",
            self._tool_request(request, handler(request)),
        )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Any],
    ) -> Any:
        result = await handler(request)
        return self._tool_request(request, result)


__all__ = ["CatalogMiddleware", "ToolLoopMiddleware"]
