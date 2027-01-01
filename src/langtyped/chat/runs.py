"""Session locking, active-run registry and checkpoint thread cleanup."""

from __future__ import annotations

import asyncio
import inspect
import threading
from collections.abc import Mapping
from typing import Any

from ..budgets import RunBudget
from .payloads import make_thread_id, request_scope
from .types import ActiveRun


def effective_turn_timeout(
    turn_timeout: float | None, budget: RunBudget | None
) -> float | None:
    if turn_timeout is not None:
        return turn_timeout
    if budget is not None and budget.max_seconds is not None:
        return float(budget.max_seconds)
    return None


class RunRegistry:
    """Tracks active runs, per-session locks and known checkpoint threads."""

    def __init__(
        self,
        *,
        thread_mode: str,
        lock: threading.RLock | None = None,
        metrics: Any | None = None,
    ) -> None:
        self.thread_mode = thread_mode
        self._lock = lock or threading.RLock()
        self._active_gauge = (
            metrics.gauge("active_runs", "Active chat turns")
            if metrics is not None
            else None
        )
        self._active_runs: dict[str, ActiveRun] = {}
        self._session_locks: dict[str, tuple[Any, asyncio.Lock]] = {}
        self._session_threads: dict[str, set[str]] = {}

    # ------------------------------------------------------------ active runs
    def _sync_active_gauge_locked(self) -> None:
        if self._active_gauge is not None:
            self._active_gauge.set(float(len(self._active_runs)))

    def register(self, run_id: str, run: ActiveRun) -> None:
        with self._lock:
            self._active_runs[run_id] = run
            self._sync_active_gauge_locked()

    def unregister(self, run_id: str) -> None:
        with self._lock:
            self._active_runs.pop(run_id, None)
            self._sync_active_gauge_locked()

    def active_runs(self) -> list[ActiveRun]:
        with self._lock:
            return list(self._active_runs.values())

    def cancel_run(self, run_or_session_id: str) -> int:
        cancelled = 0
        with self._lock:
            matches = [
                run
                for run in self._active_runs.values()
                if run_or_session_id in (run.run_id, run.session_id, run.thread_id)
            ]
        for run in matches:
            run.cancel_requested = True
            run.cancel_reason = "cancelled"
            task = run.task
            if (
                task is not None
                and not task.done()
                and task is not asyncio.current_task()
            ):
                task.cancel()
                cancelled += 1
        return cancelled

    def cancel_state_for_current_task(self) -> tuple[bool, str | None]:
        current = asyncio.current_task()
        with self._lock:
            for run in self._active_runs.values():
                if run.task is current and run.cancel_requested:
                    return True, run.cancel_reason
        return False, None

    async def wait_for_active(self, timeout: float = 5.0) -> None:
        with self._lock:
            tasks = [
                run.task
                for run in self._active_runs.values()
                if run.task is not None and not run.task.done()
            ]
        if not tasks:
            return
        _, pending = await asyncio.wait(tasks, timeout=max(0.0, timeout))
        if pending:
            with self._lock:
                for run in self._active_runs.values():
                    if run.task in pending:
                        run.cancel_requested = True
                        run.cancel_reason = "shutdown"
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    # --------------------------------------------------------------- sessions
    def session_lock(self, session_id: str) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        with self._lock:
            entry = self._session_locks.get(session_id)
            if entry is None or entry[0] is not loop:
                lock = asyncio.Lock()
                self._session_locks[session_id] = (loop, lock)
                return lock
            return entry[1]

    def remember_thread(self, session_id: str, thread_id: str) -> None:
        with self._lock:
            self._session_threads.setdefault(session_id, set()).add(thread_id)

    def candidate_threads(
        self, session_id: str, request: Mapping[str, Any] | None
    ) -> set[str]:
        with self._lock:
            threads = set(self._session_threads.pop(session_id, set()))
        if self.thread_mode == "session":
            scope = request_scope(request)
            threads.add(make_thread_id(self.thread_mode, session_id, scope, ""))
        return threads


def delete_thread_sync(graph: Any, thread_id: str) -> None:
    checkpointer = getattr(graph, "checkpointer", None)
    for target in (checkpointer, graph):
        fn = getattr(target, "delete_thread", None)
        if callable(fn):
            try:
                fn(thread_id)
                return
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass


async def delete_thread_async(graph: Any, thread_id: str) -> None:
    checkpointer = getattr(graph, "checkpointer", None)
    for target in (checkpointer, graph):
        afn = getattr(target, "adelete_thread", None)
        if callable(afn):
            try:
                result = afn(thread_id)
                if inspect.isawaitable(result):
                    await result
                return
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
        fn = getattr(target, "delete_thread", None)
        if callable(fn):
            try:
                fn(thread_id)
                return
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass


__all__ = [
    "RunRegistry",
    "delete_thread_async",
    "delete_thread_sync",
    "effective_turn_timeout",
]
