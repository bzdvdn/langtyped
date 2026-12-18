"""Shared fast_assistant exceptions."""

from __future__ import annotations


class ContractError(ValueError):
    """The graph/typed-node definition is invalid (raised before compile)."""


class MissingInputError(RuntimeError):
    """A typed node parameter has no artifact/state field value."""


class MissingResourceError(LookupError):
    """A required injected resource is not registered or missing at runtime."""


class MissingDispatcherError(LookupError):
    """No outbox dispatcher is registered for an action kind."""


class GateFailure(RuntimeError):
    """An eval report did not satisfy its gate thresholds."""


class JudgeBudgetExceeded(RuntimeError):
    """An LLM-judge call would exceed the configured call/char budget."""


__all__ = [
    "ContractError",
    "GateFailure",
    "JudgeBudgetExceeded",
    "MissingDispatcherError",
    "MissingInputError",
    "MissingResourceError",
]
