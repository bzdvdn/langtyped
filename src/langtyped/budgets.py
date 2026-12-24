"""Run budgets: cost/token/time/call limits enforced through callbacks."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler, BaseCallbackManager
from langchain_core.outputs import LLMResult

from .tracing.callback_payloads import _llm_name, _llm_output
from .tracing.pricing import Pricing


@dataclass(frozen=True)
class RunBudget:
    """Limits for one logical run/thread turn (all optional, must be positive)."""

    max_cost_usd: float | None = None
    max_tokens: int | None = None
    max_seconds: float | None = None
    max_llm_calls: int | None = None
    max_tool_calls: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_cost_usd", "max_seconds"):
            value = getattr(self, name)
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number or None")
        for name in ("max_tokens", "max_llm_calls", "max_tool_calls"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer or None")


@dataclass(frozen=True)
class BudgetUsage:
    """Observed usage snapshot for a :class:`BudgetGuard`."""

    llm_calls: int = 0
    tool_calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "tokens": self.tokens,
            "cost_usd": self.cost_usd,
            "elapsed_seconds": self.elapsed_seconds,
        }


class BudgetExceeded(RuntimeError):
    """A run exceeded one of its :class:`RunBudget` limits."""

    def __init__(
        self,
        limit: str,
        used: float | int,
        maximum: float | int,
        usage: BudgetUsage,
        budget: RunBudget,
    ) -> None:
        self.limit = limit
        self.used = used
        self.maximum = maximum
        self.usage = usage
        self.budget = budget
        super().__init__(
            f"Run budget exceeded: {limit}={used} > {maximum} (usage={usage.to_dict()})"
        )


class _BudgetCallbackHandler(BaseCallbackHandler):
    raise_error = True
    run_inline = True

    def __init__(self, guard: BudgetGuard) -> None:
        super().__init__()
        self._guard = guard

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        self._guard._on_llm_start(
            run_id,
            model=_llm_name(serialized, metadata),
            metadata=metadata,
        )
        return None

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        self._guard._on_llm_start(
            run_id,
            model=_llm_name(serialized, metadata),
            metadata=metadata,
        )
        return None

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        self._guard._on_llm_end(run_id, response)
        return None

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        self._guard._on_llm_error(run_id)
        return None

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        self._guard._on_tool_start()
        return None


class BudgetGuard:
    """Thread-safe budget tracker attached to LangChain via callbacks.

    Use :meth:`with_callbacks` on any LangGraph/Runnable config or as a context
    manager for post-run time checks::

        guard = BudgetGuard(RunBudget(max_cost_usd=0.05, max_seconds=30))
        result = graph.invoke(
            input,
            config=guard.with_callbacks({"configurable": {"thread_id": "t"}}),
        )
        guard.usage
    """

    def __init__(
        self,
        budget: RunBudget,
        *,
        pricing: Pricing | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(budget, RunBudget):
            raise TypeError("BudgetGuard requires a RunBudget")
        self.budget = budget
        self.pricing = (
            pricing
            if pricing is not None
            else (Pricing.default() if budget.max_cost_usd is not None else None)
        )
        self._clock = clock
        self._lock = threading.RLock()
        self._started = clock()
        self._finished: float | None = None
        self._llm_calls = 0
        self._tool_calls = 0
        self._tokens = 0
        self._cost_usd = 0.0
        self._models: dict[UUID, str] = {}
        self._handler = _BudgetCallbackHandler(self)

    def reset(self) -> None:
        with self._lock:
            self._started = self._clock()
            self._finished = None
            self._llm_calls = 0
            self._tool_calls = 0
            self._tokens = 0
            self._cost_usd = 0.0
            self._models.clear()

    @property
    def handler(self) -> BaseCallbackHandler:
        return self._handler

    def _elapsed_locked(self) -> float:
        end = self._finished if self._finished is not None else self._clock()
        return max(0.0, end - self._started)

    @property
    def usage(self) -> BudgetUsage:
        with self._lock:
            return BudgetUsage(
                llm_calls=self._llm_calls,
                tool_calls=self._tool_calls,
                tokens=self._tokens,
                cost_usd=round(self._cost_usd, 10),
                elapsed_seconds=round(self._elapsed_locked(), 6),
            )

    def _check_locked(self) -> None:
        usage = BudgetUsage(
            llm_calls=self._llm_calls,
            tool_calls=self._tool_calls,
            tokens=self._tokens,
            cost_usd=round(self._cost_usd, 10),
            elapsed_seconds=round(self._elapsed_locked(), 6),
        )
        budget = self.budget
        if (
            budget.max_seconds is not None
            and usage.elapsed_seconds > budget.max_seconds
        ):
            raise BudgetExceeded(
                "max_seconds",
                usage.elapsed_seconds,
                budget.max_seconds,
                usage,
                budget,
            )
        if budget.max_tokens is not None and self._tokens > budget.max_tokens:
            raise BudgetExceeded(
                "max_tokens", self._tokens, budget.max_tokens, usage, budget
            )
        if budget.max_cost_usd is not None and self._cost_usd > budget.max_cost_usd:
            raise BudgetExceeded(
                "max_cost_usd",
                round(self._cost_usd, 10),
                budget.max_cost_usd,
                usage,
                budget,
            )
        if budget.max_llm_calls is not None and self._llm_calls > budget.max_llm_calls:
            raise BudgetExceeded(
                "max_llm_calls",
                self._llm_calls,
                budget.max_llm_calls,
                usage,
                budget,
            )
        if (
            budget.max_tool_calls is not None
            and self._tool_calls > budget.max_tool_calls
        ):
            raise BudgetExceeded(
                "max_tool_calls",
                self._tool_calls,
                budget.max_tool_calls,
                usage,
                budget,
            )

    def check(self) -> None:
        """Raise :class:`BudgetExceeded` if current usage exceeds any limit."""
        with self._lock:
            self._check_locked()

    def _on_llm_start(
        self,
        run_id: UUID,
        *,
        model: str,
        metadata: Mapping[str, Any] | None,
    ) -> None:
        with self._lock:
            self._models[run_id] = model
            self._llm_calls += 1
            self._check_locked()

    def _on_llm_end(self, run_id: UUID, response: LLMResult) -> None:
        with self._lock:
            model = self._models.pop(run_id, "llm")
            _output, meta = _llm_output(response)
            usage = meta.get("token_usage")
            if isinstance(usage, Mapping):
                raw_total = usage.get("total_tokens")
                if raw_total is None:
                    raw_total = _as_float(usage.get("prompt_tokens")) + _as_float(
                        usage.get("completion_tokens")
                    )
                self._tokens += int(_as_float(raw_total))
                if self.pricing is not None:
                    cost = self.pricing.cost_usd(model, usage)
                    if cost is not None:
                        self._cost_usd += cost
            self._check_locked()

    def _on_llm_error(self, run_id: UUID) -> None:
        with self._lock:
            self._models.pop(run_id, None)

    def _on_tool_start(self) -> None:
        with self._lock:
            self._tool_calls += 1
            self._check_locked()

    def with_callbacks(self, config: Any = None) -> dict[str, Any]:
        """Return config copy with this guard's callback handler attached."""
        merged: dict[str, Any] = dict(config or {})
        existing = merged.get("callbacks")
        handler = self._handler
        if existing is None:
            merged["callbacks"] = [handler]
        elif isinstance(existing, (list, tuple)):
            callbacks = list(existing)
            if not any(item is handler for item in callbacks):
                callbacks.append(handler)
            merged["callbacks"] = callbacks
        elif isinstance(existing, BaseCallbackManager):
            manager = existing.copy()
            manager.add_handler(handler, inherit=True)
            merged["callbacks"] = manager
        elif isinstance(existing, BaseCallbackHandler):
            merged["callbacks"] = (
                [existing] if existing is handler else [existing, handler]
            )
        else:
            merged["callbacks"] = [existing, handler]
        return merged

    def __enter__(self) -> BudgetGuard:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with self._lock:
            if self._finished is None:
                self._finished = self._clock()
            if exc_type is None:
                self._check_locked()


def _as_float(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


__all__ = [
    "BudgetExceeded",
    "BudgetGuard",
    "BudgetUsage",
    "RunBudget",
]
