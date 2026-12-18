"""JSON-safe payload serialization for traces and eval reports."""

from __future__ import annotations

import dataclasses
import json
import traceback
from datetime import date, datetime, time
from enum import Enum
from typing import Any

from pydantic import BaseModel

TRUNCATED_KEY = "__fast_assistant_truncated__"


def to_jsonable(value: Any) -> Any:
    """Convert Pydantic/dataclass/enum/LangGraph values into JSON-safe data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(dataclasses.asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if isinstance(value, (set, frozenset)):
            items.sort(key=repr)
        return [to_jsonable(item) for item in items]
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return to_jsonable(value.model_dump(mode="json"))
        except Exception:  # noqa: BLE001
            pass
    return repr(value)


def dumps_payload(value: Any, *, max_chars: int = 4000) -> str:
    """Serialize a payload to JSON text, bounding large payloads."""
    try:
        text = json.dumps(to_jsonable(value), ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001 - fall back to repr, never fail tracing
        text = json.dumps(repr(value), ensure_ascii=False)
    if max_chars > 0 and len(text) > max_chars:
        return json.dumps(
            {
                TRUNCATED_KEY: True,
                "original_chars": len(text),
                "preview": text[:max_chars],
            },
            ensure_ascii=False,
        )
    return text


def format_error(exc: BaseException, *, max_chars: int = 4000) -> str:
    """Render an exception type/message with a bounded traceback."""
    try:
        text = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__, limit=8)
        ).strip()
    except Exception:  # noqa: BLE001
        text = f"{type(exc).__name__}: {exc}"
    if not text:
        text = f"{type(exc).__name__}: {exc}"
    if max_chars > 0 and len(text) > max_chars:
        return text[:max_chars] + "…"
    return text


__all__ = [
    "TRUNCATED_KEY",
    "dumps_payload",
    "format_error",
    "to_jsonable",
]
