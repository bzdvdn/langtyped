"""Request/pending payload filtering and redaction policy."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import Any

from ..tracing.redact import Redactor, redact_value
from ..tracing.serialize import to_jsonable
from .types import PendingAnswer


def strip_keys(value: Any, keys: frozenset[str]) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): strip_keys(item, keys)
            for key, item in value.items()
            if str(key) not in keys
        }
    if isinstance(value, list):
        return [strip_keys(item, keys) for item in value]
    return value


class PayloadSanitizer:
    """JSON-normalize, filter and redact request/pending payloads."""

    def __init__(
        self,
        *,
        request_filter: (
            Callable[[Mapping[str, Any]], Mapping[str, Any]] | None
        ) = None,
        exclude_keys: Collection[str] = (),
        redactor: Redactor | None = None,
    ) -> None:
        self.request_filter = request_filter
        self.exclude_keys = frozenset(str(key) for key in exclude_keys)
        self.redactor = redactor

    def sanitize_mapping(
        self, value: Mapping[str, Any], *, is_request: bool = False
    ) -> dict[str, Any]:
        source: Mapping[str, Any] = value
        if is_request and self.request_filter is not None:
            filtered = self.request_filter(dict(source))
            if not isinstance(filtered, Mapping):
                raise TypeError("request_filter must return a mapping")
            source = filtered
        result = to_jsonable(dict(source))
        if not isinstance(result, dict):
            result = {}
        if self.exclude_keys:
            result = strip_keys(result, self.exclude_keys)
            if not isinstance(result, dict):
                result = {}
        if self.redactor is not None:
            result = redact_value(self.redactor, result)
            if not isinstance(result, dict):
                result = {}
        return result

    def sanitize_value(self, value: Any) -> Any:
        result = to_jsonable(value)
        if self.exclude_keys:
            result = strip_keys(result, self.exclude_keys)
        if self.redactor is not None:
            result = redact_value(self.redactor, result)
        return result

    def pending_record(
        self, pending: PendingAnswer, *, persist_context: bool = True
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "kind": pending.kind,
            "request": self.sanitize_value(pending.request),
            "session_id": pending.session_id,
            "user_scope": pending.user_scope,
            "message": pending.message,
            "turn_id": pending.turn_id,
        }
        if pending.turn_request is not None:
            record["turn_request"] = self.sanitize_mapping(
                pending.turn_request, is_request=True
            )
        if pending.context is not None and persist_context:
            record["context"] = self.sanitize_value(pending.context)
        return record


__all__ = ["PayloadSanitizer", "strip_keys"]
