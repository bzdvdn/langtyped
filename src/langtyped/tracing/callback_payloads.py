"""Payload extraction helpers for LangChain callback spans."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult


def _llm_name(
    serialized: dict[str, Any] | None, metadata: dict[str, Any] | None
) -> str:
    meta = metadata or {}
    for key in ("ls_model_name", "model_name", "model"):
        value = meta.get(key)
        if isinstance(value, str) and value:
            return value
    if serialized:
        name = serialized.get("name")
        if isinstance(name, str) and name:
            return name
        identifier = serialized.get("id")
        if isinstance(identifier, list) and identifier:
            return str(identifier[-1])
    return "llm"


def _tool_name(
    serialized: dict[str, Any] | None, metadata: dict[str, Any] | None
) -> str:
    meta = metadata or {}
    tool_name = meta.get("tool_name")
    if isinstance(tool_name, str) and tool_name:
        return tool_name
    if serialized:
        name = serialized.get("name")
        if isinstance(name, str) and name:
            return name
        identifier = serialized.get("id")
        if isinstance(identifier, list) and identifier:
            return str(identifier[-1])
    return "tool"


def _retriever_name(
    serialized: dict[str, Any] | None, metadata: dict[str, Any] | None
) -> str:
    meta = metadata or {}
    name_value = meta.get("retriever_name") or meta.get("name")
    if isinstance(name_value, str) and name_value:
        return name_value
    if serialized:
        name = serialized.get("name")
        if isinstance(name, str) and name:
            return name
        identifier = serialized.get("id")
        if isinstance(identifier, list) and identifier:
            return str(identifier[-1])
    return "retriever"


def _document_preview(doc: Any, *, max_chars: int = 300) -> dict[str, Any]:
    if isinstance(doc, Mapping):
        content = doc.get("page_content", doc.get("content", ""))
        metadata = doc.get("metadata")
    else:
        content = getattr(doc, "page_content", getattr(doc, "content", ""))
        metadata = getattr(doc, "metadata", None)
    text = str(content)
    preview = text if len(text) <= max_chars else text[:max_chars] + "…"
    meta = dict(metadata) if isinstance(metadata, Mapping) else {}
    source = (
        meta.get("source")
        or meta.get("file_path")
        or meta.get("title")
        or meta.get("url")
    )
    return {"source": source, "preview": preview, "metadata": meta}


def _retriever_output(documents: Any) -> dict[str, Any]:
    docs = list(documents or [])
    return {
        "count": len(docs),
        "documents": [_document_preview(doc) for doc in docs[:10]],
    }


def _messages_payload(messages: list[list[BaseMessage]]) -> Any:
    def message_item(message: Any) -> dict[str, Any]:
        if isinstance(message, BaseMessage):
            item: dict[str, Any] = {
                "role": getattr(message, "type", type(message).__name__),
                "content": message.content,
            }
            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                item["tool_calls"] = tool_calls
            return item
        return {"message": message}

    batches = [[message_item(message) for message in batch] for batch in messages]
    if len(batches) == 1:
        return {"messages": batches[0]}
    return {"batches": batches}


def _llm_output(response: LLMResult) -> tuple[Any, dict[str, Any]]:
    texts: list[Any] = []
    for batch in response.generations or []:
        for generation in batch:
            text = getattr(generation, "text", None)
            if text is None:
                message = getattr(generation, "message", None)
                text = getattr(message, "content", None)
            if text is not None:
                texts.append(text)
    output: Any
    if len(texts) == 0:
        output = None
    elif len(texts) == 1:
        output = texts[0]
    else:
        output = texts

    usage: dict[str, Any] | None = None
    llm_output = response.llm_output or {}
    raw_usage = llm_output.get("token_usage") or llm_output.get("usage")
    if isinstance(raw_usage, dict):
        usage = _normalize_usage(raw_usage)
    if usage is None:
        for batch in response.generations or []:
            for generation in batch:
                message = getattr(generation, "message", None)
                message_usage = getattr(message, "usage_metadata", None)
                if isinstance(message_usage, dict):
                    usage = _normalize_usage(message_usage)
                    break
            if usage is not None:
                break
    metadata: dict[str, Any] = {}
    if usage:
        metadata["token_usage"] = usage
    return output, metadata


def _normalize_usage(raw: dict[str, Any]) -> dict[str, Any]:
    prompt = raw.get("prompt_tokens", raw.get("input_tokens"))
    completion = raw.get("completion_tokens", raw.get("output_tokens"))
    total = raw.get("total_tokens")
    if total is None and prompt is not None and completion is not None:
        try:
            total = int(prompt) + int(completion)
        except (TypeError, ValueError):
            total = None
    usage: dict[str, Any] = {}
    if prompt is not None:
        usage["prompt_tokens"] = prompt
    if completion is not None:
        usage["completion_tokens"] = completion
    if total is not None:
        usage["total_tokens"] = total
    return usage


__all__ = [
    "_document_preview",
    "_llm_name",
    "_llm_output",
    "_messages_payload",
    "_normalize_usage",
    "_retriever_name",
    "_retriever_output",
    "_tool_name",
]
