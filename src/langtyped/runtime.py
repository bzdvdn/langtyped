"""Process/conversation runtime helpers: active-run draining helpers."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import Any


async def drain_in_flight_turns(
    assistant: Any = None,
    *,
    timeout: float = 5.0,
    runs: Iterable[Any] | None = None,
) -> list[Any]:
    """Wait up to ``timeout`` for active turns, then cancel stragglers.

    ``runs`` may be supplied directly (objects exposing ``run_id`` and/or
    ``task``) for tests; otherwise active runs are read from
    ``assistant.active_runs()``. ``timeout <= 0`` skips waiting entirely.
    """
    if timeout <= 0:
        return []
    active = list(
        runs
        if runs is not None
        else (assistant.active_runs() if assistant is not None else [])
    )
    if not active:
        return []
    tasks = [
        task
        for item in active
        if (task := getattr(item, "task", None)) is not None and not task.done()
    ]
    if tasks:
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        ran_out = list(pending)
    else:
        # Fake/opaque active-run handles without tasks: emulate a bounded wait
        # so drain callers still cancel stragglers at the deadline.
        await asyncio.sleep(max(0.0, timeout))
        ran_out = list(active)
    cancelled: list[Any] = []
    for item in active:
        run_id = getattr(item, "run_id", None)
        if run_id is None:
            continue
        task = getattr(item, "task", None)
        if (
            assistant is not None
            and hasattr(assistant, "cancel_run")
            and (task is None or task in ran_out)
        ):
            assistant.cancel_run(str(run_id))
            cancelled.append(item)
        elif task is None or task in ran_out:
            if task is not None and not task.done():
                task.cancel()
            cancelled.append(item)
    return cancelled


__all__ = ["drain_in_flight_turns"]
