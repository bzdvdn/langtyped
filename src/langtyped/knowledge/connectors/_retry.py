"""Retry/backoff policy shared by source connectors."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from ..errors import SourceError

T = TypeVar("T")

DEFAULT_RETRY_STATUSES: tuple[int, ...] = (408, 425, 429, 500, 502, 503, 504)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Bounded exponential backoff for transient connector failures.

    ``attempts`` includes the initial try. ``retry_after`` from HTTP headers
    is honoured when present (capped by ``max_delay``). ``base_delay=0`` keeps
    tests and offline scripts instant.
    """

    attempts: int = 3
    base_delay: float = 0.25
    max_delay: float = 8.0
    multiplier: float = 2.0
    jitter: float = 0.0
    statuses: tuple[int, ...] = DEFAULT_RETRY_STATUSES

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValueError("attempts must be >= 1")
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("delays must be >= 0")
        if self.multiplier < 1:
            raise ValueError("multiplier must be >= 1")
        if not 0 <= self.jitter <= 1:
            raise ValueError("jitter must be between 0 and 1")
        if any(status < 100 or status > 599 for status in self.statuses):
            raise ValueError("statuses must contain valid HTTP status codes")

    def should_retry_status(self, status: int) -> bool:
        return status in self.statuses

    def delay(self, attempt: int, *, retry_after: float | None = None) -> float:
        """Delay after failed 1-based ``attempt`` before the next try."""
        if retry_after is not None and retry_after >= 0:
            return min(self.max_delay, retry_after)
        raw = self.base_delay * (self.multiplier ** max(0, attempt - 1))
        raw = min(self.max_delay, raw)
        if self.jitter:
            raw = raw * (1.0 + random.uniform(-self.jitter, self.jitter))
        return max(0.0, raw)


DEFAULT_RETRY = RetryPolicy()


def parse_retry_after(value: str | None) -> float | None:
    """Parse a numeric ``Retry-After`` header value (seconds)."""
    if not value:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


async def request_with_retry(
    request: Callable[[], Awaitable[Any]],
    *,
    policy: RetryPolicy | None,
    feature: str,
    label: str,
    method: str,
    url: str,
    http_error: type[BaseException],
    allow_statuses: tuple[int, ...] = (),
    sleep: Callable[[float], Awaitable[None]] | None = None,
) -> Any:
    """Run an HTTP request with retry/backoff and convert failures to SourceError."""
    attempts = policy.attempts if policy is not None else 1
    sleeper = sleep or asyncio.sleep
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = await request()
        except http_error as exc:
            last_error = exc
            if attempt < attempts and policy is not None:
                await sleeper(policy.delay(attempt))
                continue
            raise SourceError(f"{label} {method} {url} failed: {exc}") from exc
        status = int(getattr(response, "status_code", 0))
        if status < 400 or status in allow_statuses:
            return response
        if (
            attempt < attempts
            and policy is not None
            and policy.should_retry_status(status)
        ):
            headers = getattr(response, "headers", {})
            retry_after = parse_retry_after(headers.get("retry-after"))
            await sleeper(policy.delay(attempt, retry_after=retry_after))
            continue
        raise SourceError(
            f"{label} {method} {url} returned {status}",
            status_code=status,
        )
    raise SourceError(f"{label} {method} {url} failed: {last_error}")


def call_sync_with_retry(
    operation: Callable[[], T],
    *,
    policy: RetryPolicy | None,
) -> T:
    """Run a blocking provider call with retry/backoff."""
    attempts = policy.attempts if policy is not None else 1
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception:
            if attempt >= attempts or policy is None:
                raise
            time.sleep(policy.delay(attempt))
    raise AssertionError("unreachable")  # pragma: no cover


__all__ = [
    "DEFAULT_RETRY",
    "DEFAULT_RETRY_STATUSES",
    "RetryPolicy",
    "call_sync_with_retry",
    "parse_retry_after",
    "request_with_retry",
]
