"""Typed LangChain tool decorator with built-in record/replay helpers."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast, overload

from langchain_core.tools import StructuredTool

from ..replay.tools import RecordingTool, ReplayTool

ToolFunction = Callable[..., Any]


class TypedTool(StructuredTool):
    """LangChain-compatible ``StructuredTool`` produced by :func:`typed_tool`.

    Behaves like a normal LangChain tool (usable directly with
    ``create_agent``, ``ToolNode``, callbacks and tracing) and additionally
    exposes langtyped record/replay wrappers:
    ``tool.recording(path)`` -> :class:`RecordingTool` and
    ``tool.replaying(path)`` -> :class:`ReplayTool`.
    """

    def recording(self, path: str | Path) -> RecordingTool:
        """Return a recording wrapper for this tool call."""
        return RecordingTool(self, path)

    def replaying(self, path: str | Path) -> ReplayTool:
        """Return a replay wrapper for this tool call."""
        return ReplayTool(self, path)


def _build_tool(
    func: ToolFunction,
    *,
    name: str | None,
    description: str | None,
    args_schema: Any,
    return_direct: bool,
    response_format: Literal["content", "content_and_artifact"],
    parse_docstring: bool,
    error_on_invalid_docstring: bool,
    tags: list[str] | None,
    metadata: dict[str, Any] | None,
    extras: dict[str, Any] | None,
) -> TypedTool:
    tool_name = name or getattr(func, "__name__", None)
    if not tool_name or not isinstance(tool_name, str):
        raise ValueError("typed_tool requires a function with __name__ or name=...")
    tool_func: ToolFunction | None
    coroutine: ToolFunction | None
    if inspect.iscoroutinefunction(func):
        tool_func = None
        coroutine = func
    else:
        tool_func = func
        coroutine = None
    kwargs: dict[str, Any] = {}
    if tags is not None:
        kwargs["tags"] = tags
    if metadata is not None:
        kwargs["metadata"] = metadata
    if extras is not None:
        kwargs["extras"] = extras
    return cast(
        TypedTool,
        TypedTool.from_function(
            tool_func,
            coroutine,
            name=tool_name,
            description=description,
            return_direct=return_direct,
            args_schema=args_schema,
            response_format=response_format,
            parse_docstring=parse_docstring,
            error_on_invalid_docstring=error_on_invalid_docstring,
            **kwargs,
        ),
    )


@overload
def typed_tool(
    func: ToolFunction,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
) -> TypedTool: ...


@overload
def typed_tool(
    func: None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
) -> Callable[[ToolFunction], TypedTool]: ...


def typed_tool(
    func: ToolFunction | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
) -> TypedTool | Callable[[ToolFunction], TypedTool]:
    """Turn a typed function into a LangChain ``TypedTool``.

    Drop-in replacement for LangChain's ``@tool`` decorator in langtyped
    projects. Schema inference, docstring descriptions, sync/async functions,
    validation errors and callbacks behave like ``StructuredTool``; in
    addition the returned tool has ``.recording(path)`` and
    ``.replaying(path)`` helpers for langtyped record/replay.
    """

    def decorate(target: ToolFunction) -> TypedTool:
        return _build_tool(
            target,
            name=name,
            description=description,
            args_schema=args_schema,
            return_direct=return_direct,
            response_format=response_format,
            parse_docstring=parse_docstring,
            error_on_invalid_docstring=error_on_invalid_docstring,
            tags=tags,
            metadata=metadata,
            extras=extras,
        )

    if func is not None:
        if not callable(func):
            raise TypeError("typed_tool expects a callable")
        return decorate(func)
    return decorate


@overload
def tool(
    func: ToolFunction,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
) -> TypedTool: ...


@overload
def tool(
    func: None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
) -> Callable[[ToolFunction], TypedTool]: ...


def tool(
    func: ToolFunction | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    args_schema: Any = None,
    return_direct: bool = False,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = True,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extras: dict[str, Any] | None = None,
) -> TypedTool | Callable[[ToolFunction], TypedTool]:
    """Friendly drop-in alias for :func:`typed_tool`.

    ``@tool`` / ``@tool(name=..., description=...)`` behaves like LangChain's
    decorator and returns a :class:`TypedTool` with recording/replay helpers.
    """

    def decorate(target: ToolFunction) -> TypedTool:
        return typed_tool(
            target,
            name=name,
            description=description,
            args_schema=args_schema,
            return_direct=return_direct,
            response_format=response_format,
            parse_docstring=parse_docstring,
            error_on_invalid_docstring=error_on_invalid_docstring,
            tags=tags,
            metadata=metadata,
            extras=extras,
        )

    if func is not None:
        if not callable(func):
            raise TypeError("tool expects a callable")
        return decorate(func)
    return decorate


__all__ = ["ToolFunction", "TypedTool", "tool", "typed_tool"]
