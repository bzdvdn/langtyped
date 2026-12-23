"""Secret redaction for trace and span payloads."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .serialize import to_jsonable

DEFAULT_KEY_PATTERN = (
    r"(?i)(?:(?:^|[_-])(?:api[_-]?key|apikey|secret|client[_-]?secret|password|"
    r"passwd|authorization|cookie|set[_-]?cookie|access[_-]?token|"
    r"refresh[_-]?token|id[_-]?token|auth[_-]?token|private[_-]?key|credential)"
    r"(?:$|[_-])|(?:^|[_-])token(?!_usage|_count|s)(?:$|[_-]))"
)

DEFAULT_VALUE_PATTERNS = (
    r"sk-(?:ant-)?[A-Za-z0-9_\-]{8,}",
    r"AKIA[0-9A-Z]{16}",
    r"ghp_[A-Za-z0-9]{20,}",
    r"(?i)Bearer\s+[A-Za-z0-9._\-]{8,}",
    r"eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+",
)


class Redactor:
    """Recursive payload redactor.

    Redacts mapping keys matching ``keys`` (sensitive names) and text values
    matching ``patterns`` (API keys, Bearer tokens, JWTs). Conversion first
    normalizes Pydantic/dataclass payloads with :func:`to_jsonable`.
    """

    def __init__(
        self,
        *,
        keys: str | None = DEFAULT_KEY_PATTERN,
        patterns: Sequence[str] | None = None,
        replacement: str = "[redacted]",
    ) -> None:
        self._key_re = re.compile(keys) if keys else None
        source_patterns = (
            tuple(DEFAULT_VALUE_PATTERNS) if patterns is None else tuple(patterns)
        )
        self._value_patterns = [re.compile(pattern) for pattern in source_patterns]
        self.replacement = replacement

    def redact_text(self, text: str) -> str:
        for pattern in self._value_patterns:
            text = pattern.sub(self.replacement, text)
        return text

    def redact(self, value: Any) -> Any:
        return self._walk(to_jsonable(value))

    def _walk(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            for key, item in value.items():
                key_text = str(key)
                if self._key_re is not None and self._key_re.search(key_text):
                    result[key_text] = self.replacement
                else:
                    result[key_text] = self._walk(item)
            return result
        if isinstance(value, list):
            return [self._walk(item) for item in value]
        return value


def redact_value(redactor: Redactor | None, value: Any) -> Any:
    return value if redactor is None else redactor.redact(value)


def redact_text_value(redactor: Redactor | None, text: str) -> str:
    return text if redactor is None else redactor.redact_text(text)


__all__ = [
    "DEFAULT_KEY_PATTERN",
    "DEFAULT_VALUE_PATTERNS",
    "Redactor",
    "redact_text_value",
    "redact_value",
]
