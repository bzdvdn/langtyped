"""History compaction helpers for :class:`~langtyped.chat.ChatAssistant`.

Compactors are plain callables (sync or async) receiving the current history
list and returning a replacement list. The built-ins here cover deterministic
summarization, token-budget heuristics and optional LangChain model summaries.
"""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

HistoryItem = dict[str, Any]
HistoryCompactorResult = Sequence[Mapping[str, Any]]
HistoryCompactor = Callable[
    [list[HistoryItem]], HistoryCompactorResult | Awaitable[HistoryCompactorResult]
]
TokenCounter = Callable[[list[HistoryItem]], int]


def estimate_text_tokens(text: str) -> int:
    """Cheap deterministic token estimate (about four characters per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def default_token_counter(items: Sequence[Mapping[str, Any]]) -> int:
    """Estimate tokens for history items using serialized JSON length."""
    total = 0
    for item in items:
        try:
            text = json.dumps(item, ensure_ascii=False, default=str)
        except Exception:  # noqa: BLE001 - defensive fallback
            text = str(item)
        total += estimate_text_tokens(text)
    return total


def estimate_history_tokens(
    items: Sequence[Mapping[str, Any]],
    token_counter: TokenCounter | None = None,
) -> int:
    """Return estimated tokens using ``token_counter`` or the built-in heuristic."""
    list_items = [dict(item) for item in items]
    counter = token_counter or default_token_counter
    try:
        return max(0, int(counter(list_items)))
    except Exception:  # noqa: BLE001 - metrics/estimates must be best-effort
        logger.warning("history token counter failed; using heuristic", exc_info=True)
        return default_token_counter(list_items)


def _item_text(item: Mapping[str, Any]) -> str:
    for key in ("text", "content", "message"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    try:
        return " ".join(json.dumps(item, ensure_ascii=False, default=str).split())
    except Exception:  # noqa: BLE001
        return " ".join(str(item).split())


def _clip(text: str, limit: int) -> str:
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    if limit <= 1:
        return clean[:limit]
    return clean[: limit - 1].rstrip() + "…"


def _split_history(
    items: Sequence[Mapping[str, Any]],
    *,
    keep_last: int,
    max_items: int | None,
) -> tuple[list[HistoryItem], list[HistoryItem]]:
    current = [dict(item) for item in items]
    if not current:
        return [], []
    if max_items is None:
        if len(current) <= keep_last:
            return [], current
        keep = keep_last
    else:
        if len(current) <= max_items:
            return [], current
        keep = min(keep_last, max(0, max_items - 1))
    keep = min(keep, max(0, len(current) - 1))
    if keep <= 0:
        return current, []
    return current[:-keep], current[-keep:]


def _render_older(older: Sequence[Mapping[str, Any]], max_chars: int) -> str:
    lines = [
        f"- {str(item.get('role') or 'message')}: {_item_text(item)}" for item in older
    ]
    return _clip("\n".join(lines), max_chars)


def _summary_item(
    older: Sequence[Mapping[str, Any]], summary_text: str, *, max_chars: int
) -> HistoryItem:
    return {
        "role": "summary",
        "kind": "summary",
        "text": _clip(summary_text, max_chars),
        "compacted_count": len(older),
        "source_roles": [
            str(item.get("role") or "")
            for item in older
            if item.get("role") is not None
        ],
    }


class SummaryHistoryCompactor:
    """Deterministic offline compactor folding older items into one summary."""

    def __init__(
        self,
        *,
        keep_last: int = 4,
        max_summary_chars: int = 1200,
        max_items: int | None = None,
        summarize: Callable[[list[HistoryItem]], str] | None = None,
        prefix: str = "Earlier conversation summary:",
    ) -> None:
        if keep_last < 0:
            raise ValueError("keep_last must be >= 0")
        if max_summary_chars < 1:
            raise ValueError("max_summary_chars must be >= 1")
        if max_items is not None and max_items < 1:
            raise ValueError("max_items must be >= 1 or None")
        if summarize is not None and not callable(summarize):
            raise TypeError("summarize must be callable or None")
        self.keep_last = keep_last
        self.max_summary_chars = max_summary_chars
        self.max_items = max_items
        self.summarize = summarize
        self.prefix = prefix

    def __call__(self, items: Sequence[Mapping[str, Any]]) -> list[HistoryItem]:
        older, recent = _split_history(
            items, keep_last=self.keep_last, max_items=self.max_items
        )
        if not older:
            return [dict(item) for item in recent]
        if self.summarize is not None:
            text = str(self.summarize([dict(item) for item in older]))
        else:
            text = _render_older(older, max(1, self.max_summary_chars - 200))
        if self.prefix and self.prefix not in text:
            text = f"{self.prefix}\n{text}"
        return [
            _summary_item(older, text, max_chars=self.max_summary_chars),
            *recent,
        ]


class TokenBudgetHistoryCompactor:
    """Run a summary compactor until item count and token budget are satisfied."""

    def __init__(
        self,
        max_tokens: int,
        *,
        keep_last: int = 4,
        max_summary_chars: int = 1200,
        max_items: int | None = None,
        token_counter: TokenCounter | None = None,
        summary_compactor: Callable[
            [Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]
        ]
        | None = None,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if keep_last < 0:
            raise ValueError("keep_last must be >= 0")
        if max_summary_chars < 1:
            raise ValueError("max_summary_chars must be >= 1")
        if max_items is not None and max_items < 1:
            raise ValueError("max_items must be >= 1 or None")
        if token_counter is not None and not callable(token_counter):
            raise TypeError("token_counter must be callable or None")
        if summary_compactor is not None and not callable(summary_compactor):
            raise TypeError("summary_compactor must be callable or None")
        self.max_tokens = max_tokens
        self.keep_last = keep_last
        self.max_summary_chars = max_summary_chars
        self.max_items = max_items
        self.token_counter = token_counter
        self.summary_compactor = summary_compactor

    def _over_budget(self, items: Sequence[Mapping[str, Any]]) -> bool:
        if self.max_items is not None and len(items) > self.max_items:
            return True
        return estimate_history_tokens(items, self.token_counter) > self.max_tokens

    def _shrink_summary(self, items: list[HistoryItem]) -> list[HistoryItem]:
        result = [dict(item) for item in items]
        if result and (
            result[0].get("kind") == "summary" or result[0].get("role") == "summary"
        ):
            text = str(result[0].get("text") or "")
            while text and self._over_budget(result):
                chunk = max(1, len(text) // 4)
                text = text[:-chunk]
                updated = dict(result[0])
                updated["text"] = text
                result[0] = updated
        while len(result) > 1 and self._over_budget(result):
            result.pop(1)
        return result

    def __call__(self, items: Sequence[Mapping[str, Any]]) -> list[HistoryItem]:
        current = [dict(item) for item in items]
        if not current or not self._over_budget(current):
            return current
        if self.summary_compactor is not None:
            candidate = self.summary_compactor(current)
            result = [dict(item) for item in candidate]
        else:
            result = current
            for keep in range(self.keep_last, -1, -1):
                compactor = SummaryHistoryCompactor(
                    keep_last=keep,
                    max_summary_chars=self.max_summary_chars,
                    max_items=self.max_items,
                )
                candidate = compactor(result)
                if candidate == result:
                    break
                result = candidate
                if not self._over_budget(result):
                    break
        if self._over_budget(result):
            result = self._shrink_summary(result)
        return result


class ModelSummaryCompactor:
    """Async LLM-backed history summarizer with deterministic fallback."""

    def __init__(
        self,
        model: Any,
        *,
        keep_last: int = 4,
        max_summary_chars: int = 1200,
        max_items: int | None = None,
        system_prompt: str | None = None,
        fallback: SummaryHistoryCompactor | None = None,
    ) -> None:
        if keep_last < 0:
            raise ValueError("keep_last must be >= 0")
        if max_summary_chars < 1:
            raise ValueError("max_summary_chars must be >= 1")
        if max_items is not None and max_items < 1:
            raise ValueError("max_items must be >= 1 or None")
        self.model = model
        self.keep_last = keep_last
        self.max_summary_chars = max_summary_chars
        self.max_items = max_items
        self.system_prompt = system_prompt
        self.fallback = fallback or SummaryHistoryCompactor(
            keep_last=keep_last,
            max_summary_chars=max_summary_chars,
            max_items=max_items,
        )

    @staticmethod
    def _content_text(result: Any) -> str:
        if isinstance(result, str):
            return result.strip()
        content = getattr(result, "content", None)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                    parts.append(str(item["text"]))
            return " ".join(parts).strip()
        return str(result).strip()

    def _prompt(self, older: Sequence[Mapping[str, Any]]) -> str:
        body = _render_older(older, max(self.max_summary_chars * 4, 2000))
        instruction = (
            "Summarize the earlier conversation faithfully in at most "
            f"{self.max_summary_chars} characters. Preserve decisions, facts, "
            "identifiers and open questions. Return plain text only."
        )
        if self.system_prompt:
            instruction = f"{self.system_prompt.strip()}\n\n{instruction}"
        return f"{instruction}\n\nConversation:\n{body}"

    async def __call__(self, items: Sequence[Mapping[str, Any]]) -> list[HistoryItem]:
        older, recent = _split_history(
            items, keep_last=self.keep_last, max_items=self.max_items
        )
        if not older:
            return [dict(item) for item in recent]
        prompt = self._prompt(older)
        summary_text: str | None = None
        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            messages: list[Any] = []
            if self.system_prompt:
                messages.append(SystemMessage(content=self.system_prompt))
            messages.append(HumanMessage(content=prompt))
            ainvoke = getattr(self.model, "ainvoke", None)
            if callable(ainvoke):
                result = ainvoke(messages)
                if inspect.isawaitable(result):
                    result = await result
            else:
                invoke = getattr(self.model, "invoke", None)
                if not callable(invoke):
                    raise TypeError("model must expose invoke/ainvoke")
                result = invoke(messages)
                if inspect.isawaitable(result):
                    result = await result
            summary_text = self._content_text(result)
        except Exception:  # noqa: BLE001 - summarization failure falls back
            logger.warning(
                "model history summary failed; using fallback", exc_info=True
            )
        if not summary_text:
            return self.fallback(items)
        return [
            _summary_item(older, summary_text, max_chars=self.max_summary_chars),
            *recent,
        ]


__all__ = [
    "HistoryCompactor",
    "HistoryCompactorResult",
    "HistoryItem",
    "ModelSummaryCompactor",
    "SummaryHistoryCompactor",
    "TokenBudgetHistoryCompactor",
    "TokenCounter",
    "default_token_counter",
    "estimate_history_tokens",
    "estimate_text_tokens",
]
