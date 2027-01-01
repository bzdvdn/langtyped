"""Single-flight background refresh for knowledge ingestion/state."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ..logging import get_logger

logger = get_logger(__name__)

RefreshFn = Callable[[], Awaitable[Any] | Any]


class KnowledgeRefresher:
    """One in-flight refresh plus optional startup/interval loop.

    ``refresh()`` returns the result of the refresh callable (waiting for an
    in-flight run first), while ``running``/``scheduled`` expose state for
    readiness and HTTP ``409`` handling. ``aclose()`` stops the loop without
    closing the knowledge resources it calls.
    """

    def __init__(
        self,
        refresh: RefreshFn,
        *,
        interval_seconds: float = 0.0,
        run_on_start: bool = True,
    ) -> None:
        if interval_seconds < 0:
            raise ValueError("interval_seconds must be >= 0")
        self._refresh = refresh
        self.interval_seconds = float(interval_seconds)
        self.run_on_start = bool(run_on_start)
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self.last_result: Any = None
        self.last_error: str | None = None

    @property
    def running(self) -> bool:
        """Whether a refresh call is currently in flight."""
        return self._lock.locked()

    @property
    def scheduled(self) -> bool:
        """Whether the periodic loop task is active."""
        return self._task is not None and not self._task.done()

    async def refresh(self) -> Any:
        """Run one refresh, waiting for any in-flight refresh first."""
        async with self._lock:
            result = self._refresh()
            if inspect.isawaitable(result):
                result = await result
            self.last_result = result
            self.last_error = None
            return result

    def start(self) -> None:
        """Start the loop when enabled. Must be called in a running event loop."""
        if self.scheduled:
            return
        if not self.run_on_start and self.interval_seconds <= 0:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError as exc:
            raise RuntimeError(
                "KnowledgeRefresher.start() requires a running event loop"
            ) from exc
        self._task = asyncio.create_task(self._loop(), name="knowledge-refresh")

    async def aclose(self) -> None:
        """Stop the background loop (does not close resources/pipelines)."""
        task = self._task
        self._task = None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def _loop(self) -> None:
        if self.run_on_start:
            await self._safe_refresh("startup")
        if self.interval_seconds <= 0:
            return
        while True:
            await asyncio.sleep(self.interval_seconds)
            await self._safe_refresh("interval")

    async def _safe_refresh(self, trigger: str) -> None:
        try:
            result = await self.refresh()
            logger.info("knowledge refresh (%s): %r", trigger, result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - one cycle must not kill the app
            self.last_error = str(exc)
            logger.exception("knowledge refresh (%s) failed: %s", trigger, exc)


@dataclass
class KnowledgeResources:
    """Generic container for process-shared knowledge collaborators."""

    knowledge_store: Any = None
    archive_store: Any = None
    providers: list[Any] = field(default_factory=list)
    settings: Any = None
    refresher: KnowledgeRefresher | None = None


# Friendly alias for applications that want explicit shared-state naming.
SharedKnowledgeState = KnowledgeResources


__all__ = [
    "KnowledgeRefresher",
    "KnowledgeResources",
    "RefreshFn",
    "SharedKnowledgeState",
]
