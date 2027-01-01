"""Stage event helper shared by typed nodes."""

from __future__ import annotations

from langtyped import emit

from .models import StageEvent


def announce(stage: str, label: str) -> None:
    emit(StageEvent(stage=stage, label=label))


__all__ = ["announce"]
