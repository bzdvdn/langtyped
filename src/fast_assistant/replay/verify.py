"""Deterministic repeated-run verification over state hashes."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..graph.typed_node import state_hash


@dataclass(frozen=True)
class ReproReport:
    """Outcome of :func:`verify_run`: were repeated state hashes identical?"""

    ok: bool
    hashes: list[str]
    repeat: int
    recording: str | None = None

    def assert_ok(self) -> None:
        if not self.ok:
            raise AssertionError(
                f"state hashes diverged across {self.repeat} runs: {self.hashes}"
            )


async def _awaitable(value: Any) -> Any:
    return await value


def _run_once_sync(
    run: Callable[[], Any], state_schema: type[Any], **hash_kwargs: Any
) -> str:
    result = run()
    if inspect.isawaitable(result):
        try:
            result = asyncio.run(_awaitable(result))
        except RuntimeError as exc:  # pragma: no cover - event loop present
            raise RuntimeError(
                "verify_run() cannot await inside an active event loop; "
                "use averify_run()"
            ) from exc
    return state_hash(result, state_schema, **hash_kwargs)


def verify_run(
    run: Callable[[], Any],
    *,
    state_schema: type[Any],
    repeat: int = 2,
    recording: str | Path | None = None,
    include_provenance: bool = True,
    exclude_fields: tuple[str, ...] = (),
) -> ReproReport:
    """Run ``run()`` several times and compare deterministic ``state_hash``."""
    if repeat < 2:
        raise ValueError("verify_run needs repeat >= 2 to compare runs")
    hashes: list[str] = []
    for _ in range(repeat):
        hashes.append(
            _run_once_sync(
                run,
                state_schema,
                include_provenance=include_provenance,
                exclude_fields=exclude_fields,
            )
        )
    return ReproReport(
        ok=len(set(hashes)) == 1,
        hashes=hashes,
        repeat=repeat,
        recording=str(recording) if recording is not None else None,
    )


async def averify_run(
    run: Callable[[], Any],
    *,
    state_schema: type[Any],
    repeat: int = 2,
    recording: str | Path | None = None,
    include_provenance: bool = True,
    exclude_fields: tuple[str, ...] = (),
) -> ReproReport:
    """Async form of :func:`verify_run`; awaits async/awaiting run builders."""
    if repeat < 2:
        raise ValueError("verify_run needs repeat >= 2 to compare runs")
    hashes: list[str] = []
    for _ in range(repeat):
        result = run()
        if inspect.isawaitable(result):
            result = await result
        hashes.append(
            state_hash(
                result,
                state_schema,
                include_provenance=include_provenance,
                exclude_fields=exclude_fields,
            )
        )
    return ReproReport(
        ok=len(set(hashes)) == 1,
        hashes=hashes,
        repeat=repeat,
        recording=str(recording) if recording is not None else None,
    )


__all__ = ["ReproReport", "averify_run", "verify_run"]
