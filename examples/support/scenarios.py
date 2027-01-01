"""Declarative scenarios for ``langtyped check`` and tests."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langtyped.testing import Scenario

from .graph import build_support_typed_graph

#: Import-friendly graph target for:
#: ``langtyped check examples.support.scenarios:graph \
#:    --scenarios examples.support.scenarios:SCENARIOS``
graph = build_support_typed_graph()


def _reply_field(reply: Any, name: str) -> Any:
    if isinstance(reply, Mapping):
        return reply.get(name)
    return getattr(reply, name, None)


SCENARIOS: list[Scenario] = [
    Scenario(
        "auto-refund",
        input={"question": {"text": "Where is my refund for ORD-1042?"}},
        expect={
            "reply": lambda reply: (
                _reply_field(reply, "approved") is True
                and _reply_field(reply, "amount_cents") == 8900
                and "$89.00" in str(_reply_field(reply, "text"))
                and "ORD-1042" in str(_reply_field(reply, "text"))
            )
        },
    ),
    Scenario(
        "outside-window-denied",
        input={"question": {"text": "Refund ORD-3301 please"}},
        expect={
            "reply": lambda reply: (
                _reply_field(reply, "approved") is False
                and "outside the 30-day" in str(_reply_field(reply, "text"))
            )
        },
    ),
    Scenario(
        "in-transit-not-refundable",
        input={"question": {"text": "Status of ORD-4410?"}},
        expect={
            "reply": lambda reply: (
                _reply_field(reply, "approved") is False
                and "transit" in str(_reply_field(reply, "text"))
            )
        },
    ),
    Scenario(
        "unknown-order",
        input={"question": {"text": "Refund ORD-9999"}},
        expect={
            "reply": lambda reply: (
                _reply_field(reply, "approved") is False
                and "couldn't find order ORD-9999" in str(_reply_field(reply, "text"))
            )
        },
    ),
]

__all__ = ["SCENARIOS", "graph"]
