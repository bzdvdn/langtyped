"""Domain assembly for the DevOps assistant example.

Both transports (``python -m examples.devops`` and ``examples.devops.demo``)
build the same graph, context and ``ChatAssistant`` here; transport modules
only carry their own concerns.
"""

from __future__ import annotations

from pathlib import Path

from langtyped.chat import ChatAssistant, ChatTurn

from .graph import build_ops_typed_graph
from .llm import LLMClient, resolve_llm_config
from .memory import MemoryStore
from .models import OpsContext, UserMsg
from .policy import USERS


def build_components(
    trace_store: str = ":memory:",
    *,
    offline: bool = False,
    llm: LLMClient | None = None,
    env_file: str | Path | None = None,
) -> tuple[ChatAssistant, MemoryStore, LLMClient]:
    """Build the assistant graph, context builder and memory."""
    memory = MemoryStore()
    if llm is None:
        config = None if offline else resolve_llm_config(env_file=env_file)
        llm = LLMClient(config)
    typed_graph = build_ops_typed_graph(memory, llm)

    def build_context(turn: ChatTurn) -> OpsContext:
        username = str((turn.request or {}).get("user", "admin1"))
        if username not in USERS:
            raise KeyError(f"unknown devops user {username!r}")
        return OpsContext(user=USERS[username])

    assistant = ChatAssistant.from_typed_graph(
        typed_graph,
        input_builder=lambda turn: {
            "message": UserMsg(
                text=turn.message,
                session_id=turn.session_id,
                turn_id=turn.turn_id,
            )
        },
        context_builder=build_context,
        trace_name="devops",
        trace_store=trace_store,
    )
    return assistant, memory, llm


__all__ = ["build_components"]
