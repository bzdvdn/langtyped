"""Guarded LLM reply polishing: the model may phrase, never change the facts."""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Protocol

from .models import Reply

log = logging.getLogger(__name__)

ORDER_TOKEN_RE = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
MONEY_TOKEN_RE = re.compile(r"[$€£]\s?\d[\d,]*(?:\.\d+)?")
PROMPT_VERSION = "support-reply-v1"

SYSTEM_PROMPT = (
    "You polish a customer-support refund reply. Keep every order id, money "
    "amount, currency symbol and numeric token exactly as in the draft. Do not "
    "add, remove or reformat amounts or order ids, and do not change whether "
    "the refund was approved, declined, denied or is waiting for approval. "
    "Return only the polished reply text."
)


class LLMBackend(Protocol):
    @property
    def enabled(self) -> bool: ...

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 300,
        temperature: float = 0.0,
    ) -> str: ...

    def status(self) -> dict[str, Any]: ...


def fact_tokens(text: str) -> tuple[Counter[str], Counter[str]]:
    """Order ids and exact money tokens the reply is allowed to contain."""
    orders = Counter(match.group(0).upper() for match in ORDER_TOKEN_RE.finditer(text))
    money = Counter(
        match.group(0).replace(" ", "") for match in MONEY_TOKEN_RE.finditer(text)
    )
    return orders, money


def polish_is_safe(candidate: str, draft: str) -> bool:
    """True only when the candidate preserves the draft's fact-token multiset."""
    text = candidate.strip()
    if not text or len(text) > 2000 or "\x00" in text:
        return False
    return fact_tokens(text) == fact_tokens(draft)


class Polisher:
    """Apply optional LLM polish with deterministic fallback on unsafe output."""

    def __init__(self, llm: LLMBackend | None = None) -> None:
        self.llm = llm
        self.prompt_version = PROMPT_VERSION

    @property
    def enabled(self) -> bool:
        return bool(self.llm is not None and getattr(self.llm, "enabled", False))

    def status(self) -> dict[str, Any]:
        if self.llm is None:
            return {
                "enabled": False,
                "provider": "offline",
                "model": "deterministic",
                "base_url": "",
                "timeout_s": 0.0,
            }
        return dict(self.llm.status())

    def polish(self, draft: Reply) -> tuple[str, str]:
        """Return ``(text, mode)`` where mode is deterministic/llm/fallback."""
        if not self.enabled:
            return draft.text, "deterministic"
        assert self.llm is not None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Draft reply:\n" + draft.text},
        ]
        try:
            raw = self.llm.complete(messages, max_tokens=300, temperature=0.0)
        except Exception as exc:  # noqa: BLE001 - model failure must fall back
            log.warning("support reply polish failed; keeping draft: %s", exc)
            return draft.text, "fallback"
        candidate = str(raw).strip()
        if not polish_is_safe(candidate, draft.text):
            log.warning(
                "support reply polish rejected unsafe model output; keeping draft"
            )
            return draft.text, "fallback"
        return candidate, "llm"


__all__ = [
    "LLMBackend",
    "MONEY_TOKEN_RE",
    "ORDER_TOKEN_RE",
    "PROMPT_VERSION",
    "Polisher",
    "SYSTEM_PROMPT",
    "fact_tokens",
    "polish_is_safe",
]
