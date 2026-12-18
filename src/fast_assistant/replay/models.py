"""Record/replay wrappers for LangChain chat models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict

from ..hashing import LLM_CALL_DOMAIN, content_hash
from ..tracing.serialize import to_jsonable
from .common import ReplayMiss, _append_jsonl, _load_jsonl


def _message_payload(message: BaseMessage) -> dict[str, Any]:
    data = message.model_dump(mode="json")
    # Exclude provider-assigned/volatile fields that are not part of the input.
    for key in ("id", "response_metadata", "usage_metadata"):
        data.pop(key, None)
    return cast(dict[str, Any], to_jsonable(data))


def _model_call_key(
    messages: Sequence[BaseMessage],
    *,
    model_label: str | None,
    stop: Sequence[str] | None,
    kwargs: Mapping[str, Any],
) -> str:
    payload = {
        "model": model_label or "",
        "messages": [_message_payload(message) for message in messages],
        "stop": to_jsonable(stop),
        "kwargs": to_jsonable(kwargs),
    }
    return content_hash(payload, domain=LLM_CALL_DOMAIN)


def _serialize_chat_result(result: ChatResult) -> dict[str, Any]:
    generations: list[dict[str, Any]] = []
    for generation in result.generations:
        message = getattr(generation, "message", None)
        generations.append(
            {
                "text": getattr(generation, "text", None),
                "generation_info": to_jsonable(
                    getattr(generation, "generation_info", None)
                ),
                "message": (
                    to_jsonable(message.model_dump(mode="json"))
                    if isinstance(message, BaseModel)
                    else None
                ),
            }
        )
    return {
        "generations": generations,
        "llm_output": to_jsonable(getattr(result, "llm_output", None)),
    }


def _message_from_payload(data: Mapping[str, Any]) -> BaseMessage:
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

    payload = dict(data)
    message_type = payload.pop("type", "ai")
    classes: dict[str, type[BaseMessage]] = {
        "ai": AIMessage,
        "human": HumanMessage,
        "system": SystemMessage,
        "tool": ToolMessage,
    }
    cls = classes.get(str(message_type))
    if cls is None:
        return AIMessage(content=str(payload.get("content", "")))
    if payload.get("id") is None:
        payload.pop("id", None)
    if payload.get("name") is None:
        payload.pop("name", None)
    return cls(**payload)


def _deserialize_chat_result(data: Mapping[str, Any]) -> ChatResult:
    generations: list[ChatGeneration] = []
    for item in data.get("generations") or []:
        message_data = item.get("message")
        if isinstance(message_data, Mapping):
            message: Any = _message_from_payload(message_data)
        else:
            message = str(item.get("text") or "")
        generation_info = item.get("generation_info")
        generations.append(
            ChatGeneration(
                message=message,
                generation_info=generation_info
                if isinstance(generation_info, dict)
                else None,
            )
        )
    if not generations:
        generations.append(ChatGeneration(message=AIMessage(content="")))
    return ChatResult(
        generations=generations,
        llm_output=data.get("llm_output")
        if isinstance(data.get("llm_output"), dict)
        else None,
    )


def _bind_tools(
    model: BaseChatModel,
    tools: Sequence[Any],
    *,
    tool_choice: str | None = None,
    **kwargs: Any,
) -> Any:
    """Bind tool definitions as deterministic, replay-keyed model kwargs.

    The wrapper avoids delegating to ``inner.bind_tools`` so the recording or
    replay wrapper stays in the call path; tool schemas are normalized to the
    OpenAI-compatible shape shared by both sides of the recording.
    """
    formatted = [
        item if isinstance(item, dict) else convert_to_openai_tool(item)
        for item in tools
    ]
    bound_kwargs: dict[str, Any] = {"tools": formatted, **kwargs}
    if tool_choice is not None:
        bound_kwargs["tool_choice"] = tool_choice
    return model.bind(**bound_kwargs)


class RecordingChatModel(BaseChatModel):
    """Record every LangChain chat-model call into a JSONL file.

    Wrap a real model, run your graph, then swap in :class:`ReplayChatModel`
    pointing at the same file. Bound kwargs (``tools``, ``temperature``,
    ``response_format``…), ``stop`` and messages are part of the call key.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: Any
    recording_path: str
    model_label: str | None = None

    def __init__(
        self,
        inner: BaseChatModel,
        recording_path: str | Path,
        *,
        model_label: str | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(inner, BaseChatModel):
            raise TypeError(
                "RecordingChatModel expects a LangChain BaseChatModel as inner"
            )
        data: dict[str, Any] = {
            **kwargs,
            "inner": inner,
            "recording_path": str(recording_path),
            "model_label": model_label,
        }
        super().__init__(**data)

    @property
    def _llm_type(self) -> str:
        return "fast_assistant-recording-chat"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Any:
        return _bind_tools(self, tools, tool_choice=tool_choice, **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        key = _model_call_key(
            messages, model_label=self.model_label, stop=stop, kwargs=kwargs
        )
        result = cast(
            ChatResult,
            self.inner._generate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            ),
        )
        _append_jsonl(
            Path(self.recording_path),
            {
                "key": key,
                "model": self.model_label,
                "response": _serialize_chat_result(result),
            },
        )
        return result

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        key = _model_call_key(
            messages, model_label=self.model_label, stop=stop, kwargs=kwargs
        )
        result = cast(
            ChatResult,
            await self.inner._agenerate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            ),
        )
        _append_jsonl(
            Path(self.recording_path),
            {
                "key": key,
                "model": self.model_label,
                "response": _serialize_chat_result(result),
            },
        )
        return result


class ReplayChatModel(BaseChatModel):
    """Replay a :class:`RecordingChatModel` recording; misses raise ``ReplayMiss``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    recording_path: str
    model_label: str | None = None

    def __init__(
        self,
        recording_path: str | Path,
        *,
        model_label: str | None = None,
        **kwargs: Any,
    ) -> None:
        data: dict[str, Any] = {
            **kwargs,
            "recording_path": str(recording_path),
            "model_label": model_label,
        }
        super().__init__(**data)

    @property
    def _llm_type(self) -> str:
        return "fast_assistant-replay-chat"

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Any:
        return _bind_tools(self, tools, tool_choice=tool_choice, **kwargs)

    def _entry(self, key: str) -> dict[str, Any] | None:
        entries = _load_jsonl(Path(self.recording_path))
        for entry in entries:
            if entry.get("key") == key:
                return entry
        return None

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        key = _model_call_key(
            messages, model_label=self.model_label, stop=stop, kwargs=kwargs
        )
        entry = self._entry(key)
        if entry is None:
            raise ReplayMiss(
                "the run diverged from the recording: no matching LLM call for "
                f"model={self.model_label!r}; re-record or check prompt/tools."
            )
        return _deserialize_chat_result(entry.get("response") or {})

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


__all__ = ["RecordingChatModel", "ReplayChatModel"]
