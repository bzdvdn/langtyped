"""Example TraceColumn configuration for the DevOps traces dashboard.

These columns demonstrate the main ``TraceColumn`` features:

- ``Question``: session-scoped read (first turn's input) from the ``route`` span.
- ``Intent``: latest session-scoped value from the ``route`` output.
- ``Tool``: tool-span metadata selector (latest Kubernetes/GitLab/Ansible call).
- ``LLM``: LLM-span model metadata (defaults to ``offline`` deterministic mode).
- ``Reply``: trace/span output from the ``respond`` node.
"""

from __future__ import annotations

from fast_assistant import TraceColumn

DEVOPS_TRACE_COLUMNS: tuple[TraceColumn, ...] = (
    TraceColumn(
        label="Question",
        span="route",
        field="message.text",
        direction="input",
        index=0,
        scope="session",
    ),
    TraceColumn(
        label="Intent",
        span="route",
        field="domain",
        direction="output",
        index=-1,
        scope="session",
    ),
    TraceColumn(
        label="Tool",
        kind="tool",
        field="tool",
        direction="metadata",
        index=-1,
        default="—",
    ),
    TraceColumn(
        label="LLM",
        kind="llm",
        field="model",
        direction="metadata",
        index=-1,
        default="offline",
    ),
    TraceColumn(
        label="Reply",
        span="respond",
        field="text",
        direction="output",
        default="—",
    ),
)

__all__ = ["DEVOPS_TRACE_COLUMNS"]
