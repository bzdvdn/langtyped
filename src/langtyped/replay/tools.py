"""Record/replay wrappers for LangChain tools."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ConfigDict, PrivateAttr

from ..hashing import TOOL_CALL_DOMAIN, content_hash
from ..tracing.serialize import to_jsonable
from .common import _RECORD_LOCK, ReplayMiss, _append_jsonl, _load_jsonl


def _tool_call_key(tool_name: str, input_value: Any) -> str:
    return content_hash(
        {"tool": tool_name, "input": to_jsonable(input_value)},
        domain=TOOL_CALL_DOMAIN,
    )


def _is_tool_call_input(input_value: Any) -> bool:
    return (
        isinstance(input_value, Mapping)
        and "args" in input_value
        and ("name" in input_value or "type" in input_value)
    )


def _normalize_tool_input(input_value: Any) -> Any:
    """Unwrap a LangGraph/LangChain ToolCall dict into its ``args`` mapping."""
    if _is_tool_call_input(input_value):
        args = input_value["args"]
        return dict(args) if isinstance(args, Mapping) else args
    return input_value


def _replay_output(output: Any, original_input: Any) -> Any:
    """Restore a ToolMessage when replaying a LangGraph ToolCall invocation."""
    if isinstance(output, Mapping):
        message = ToolMessage.model_validate(dict(output))
        if _is_tool_call_input(original_input):
            call_id = original_input.get("id")
            if call_id is not None:
                message = message.model_copy(update={"tool_call_id": str(call_id)})
            return message
    if _is_tool_call_input(original_input):
        call_id = str(original_input.get("id", ""))
        return ToolMessage(
            content=str(output),
            name=str(original_input.get("name", "")),
            tool_call_id=call_id,
        )
    return output


class _ReplayToolBase(BaseTool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: Any
    recording_path: str
    mode: Literal["record", "replay"]
    _pending: dict[str, list[dict[str, Any]]] = PrivateAttr(default_factory=dict)

    @classmethod
    def wrap(
        cls,
        tool: BaseTool,
        recording_path: str | Path,
        *,
        mode: Literal["record", "replay"],
    ) -> _ReplayToolBase:
        data: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description or "",
            "args_schema": tool.args_schema,
            "return_direct": getattr(tool, "return_direct", False),
            "response_format": getattr(tool, "response_format", "content"),
            "inner": tool,
            "recording_path": str(recording_path),
            "mode": mode,
            "metadata": getattr(tool, "metadata", None),
        }
        return cls(**data)

    def _record(self, key: str, payload: Mapping[str, Any]) -> None:
        _append_jsonl(Path(self.recording_path), {"key": key, **payload})

    def _load_pending(self) -> None:
        if self._pending:
            return
        pending: dict[str, list[dict[str, Any]]] = {}
        for entry in _load_jsonl(Path(self.recording_path)):
            key = entry.get("key")
            if isinstance(key, str):
                pending.setdefault(key, []).append(entry)
        self._pending = pending

    def _pop_replay(self, key: str) -> dict[str, Any]:
        with _RECORD_LOCK:
            self._load_pending()
            entries = self._pending.get(key)
            if not entries:
                raise ReplayMiss(
                    f"tool {self.name!r} call was not recorded for these args; "
                    "re-record with RecordingTool or check the tool input."
                )
            return entries.pop(0)

    def _run(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        input_value: Any = (
            kwargs
            if not args
            else (
                args[0]
                if len(args) == 1 and not kwargs
                else {"args": list(args), **kwargs}
            )
        )
        key = _tool_call_key(self.name, input_value)
        if self.mode == "record":
            try:
                result = self.inner.invoke(input_value)
            except BaseException as exc:
                self._record(
                    key,
                    {
                        "tool": self.name,
                        "exception": f"{type(exc).__name__}: {exc}",
                    },
                )
                raise
            self._record(
                key,
                {"tool": self.name, "output": to_jsonable(result)},
            )
            return result
        entry = self._pop_replay(key)
        if "exception" in entry:
            raise RuntimeError(f"replayed tool error: {entry['exception']}")
        return _replay_output(entry.get("output"), input)

    async def _arun(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        input_value: Any = (
            kwargs
            if not args
            else (
                args[0]
                if len(args) == 1 and not kwargs
                else {"args": list(args), **kwargs}
            )
        )
        key = _tool_call_key(self.name, input_value)
        if self.mode == "record":
            try:
                result = await self.inner.ainvoke(input_value)
            except BaseException as exc:
                self._record(
                    key,
                    {
                        "tool": self.name,
                        "exception": f"{type(exc).__name__}: {exc}",
                    },
                )
                raise
            self._record(
                key,
                {"tool": self.name, "output": to_jsonable(result)},
            )
            return result
        entry = self._pop_replay(key)
        if "exception" in entry:
            raise RuntimeError(f"replayed tool error: {entry['exception']}")
        return _replay_output(entry.get("output"), input)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        arg_input = _normalize_tool_input(input)
        key = _tool_call_key(self.name, arg_input)
        if self.mode == "record":
            try:
                result = self.inner.invoke(input, config=config, **kwargs)
            except BaseException as exc:
                self._record(
                    key,
                    {
                        "tool": self.name,
                        "exception": f"{type(exc).__name__}: {exc}",
                    },
                )
                raise
            self._record(key, {"tool": self.name, "output": to_jsonable(result)})
            return result
        entry = self._pop_replay(key)
        if "exception" in entry:
            raise RuntimeError(f"replayed tool error: {entry['exception']}")
        return _replay_output(entry.get("output"), input)

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        arg_input = _normalize_tool_input(input)
        key = _tool_call_key(self.name, arg_input)
        if self.mode == "record":
            try:
                result = await self.inner.ainvoke(input, config=config, **kwargs)
            except BaseException as exc:
                self._record(
                    key,
                    {
                        "tool": self.name,
                        "exception": f"{type(exc).__name__}: {exc}",
                    },
                )
                raise
            self._record(key, {"tool": self.name, "output": to_jsonable(result)})
            return result
        entry = self._pop_replay(key)
        if "exception" in entry:
            raise RuntimeError(f"replayed tool error: {entry['exception']}")
        return _replay_output(entry.get("output"), input)


class RecordingTool(_ReplayToolBase):
    """Wrap a LangChain ``BaseTool`` recording each call (name+input→output/error)."""

    def __init__(self, tool: BaseTool, recording_path: str | Path) -> None:
        if not isinstance(tool, BaseTool):
            raise TypeError("RecordingTool expects a LangChain BaseTool")
        wrapped = _ReplayToolBase.wrap(tool, recording_path, mode="record")
        data: dict[str, Any] = {
            "name": wrapped.name,
            "description": wrapped.description,
            "args_schema": wrapped.args_schema,
            "return_direct": wrapped.return_direct,
            "response_format": wrapped.response_format,
            "inner": tool,
            "recording_path": str(recording_path),
            "mode": "record",
            "metadata": getattr(tool, "metadata", None),
        }
        BaseTool.__init__(self, **data)


class ReplayTool(_ReplayToolBase):
    """Wrap a LangChain ``BaseTool`` schema, replaying calls from a recording."""

    def __init__(self, tool: BaseTool, recording_path: str | Path) -> None:
        if not isinstance(tool, BaseTool):
            raise TypeError("ReplayTool expects a LangChain BaseTool")
        wrapped = _ReplayToolBase.wrap(tool, recording_path, mode="replay")
        data: dict[str, Any] = {
            "name": wrapped.name,
            "description": wrapped.description,
            "args_schema": wrapped.args_schema,
            "return_direct": wrapped.return_direct,
            "response_format": wrapped.response_format,
            "inner": tool,
            "recording_path": str(recording_path),
            "mode": "replay",
            "metadata": getattr(tool, "metadata", None),
        }
        BaseTool.__init__(self, **data)


__all__ = ["RecordingTool", "ReplayTool"]
