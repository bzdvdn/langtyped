"""Built-in offline demo app for ``langtyped demo --web``."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START
from pydantic import BaseModel, Field

from .chat import ChatAssistant
from .graph.typed_graph import TypedGraph
from .interaction import ask
from .state.schema import assistant_state
from .streaming import emit


class DemoMessage(BaseModel):
    text: str = Field(description="User message sent from the demo chat")


class DemoReply(BaseModel):
    text: str
    kind: str = "text"


class DemoStage(BaseModel):
    stage: str
    label: str


class DemoApprovalRequest(BaseModel):
    title: str
    detail: str


class DemoApprovalDecision(BaseModel):
    approved: bool
    note: str = ""


@assistant_state(provenance_limit=20, outbox=True)
class DemoState(TypedDict, total=False):
    message: DemoMessage
    reply: DemoReply


def _stage(stage: str, label: str) -> None:
    emit(DemoStage(stage=stage, label=label))


def demo_turn(message: DemoMessage) -> DemoReply:
    text = message.text.strip()
    lower = text.lower()
    _stage("handle", "Running the offline demo graph…")
    if any(word in lower for word in ("refund", "approve", "approval")):
        _stage("approval", "Waiting for human approval…")
        decision = ask(
            DemoApprovalRequest(
                title="Approve the demo refund?",
                detail=f"This is a simulated approval for: {text}",
            ),
            response_model=DemoApprovalDecision,
            kind="approval",
        )
        if decision.approved:
            note = f" Note: {decision.note}" if decision.note else ""
            return DemoReply(
                text=f"Approved — demo refund completed.{note}",
                kind="report",
            )
        return DemoReply(text="Declined — no action was taken.", kind="report")
    if lower in {"help", "?", "what can you do"}:
        return DemoReply(
            text=(
                "Offline langtyped demo. Try 'Where is ORD-1?' or send "
                "'refund ORD-1' to see a human approval step."
            )
        )
    return DemoReply(
        text=(
            f"Offline demo reply: {text}\n"
            "Try 'Where is ORD-1?' or 'refund ORD-1' to trigger HITL approval."
        )
    )


def build_demo_typed_graph() -> TypedGraph:
    tg = TypedGraph(DemoState)
    tg.typed_node(demo_turn)
    tg.add_edge(START, "demo_turn").add_edge("demo_turn", END)
    return tg


def build_demo_assistant(
    trace_store: str = ":memory:",
) -> tuple[ChatAssistant, TypedGraph]:
    tg = build_demo_typed_graph()
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {
            "message": DemoMessage(text=turn.message),
        },
        output_field="reply",
        trace_store=trace_store,
        trace_name="demo",
    )
    return assistant, tg


def build_demo_app() -> Any:
    """Build the offline FastAPI demo showcase (requires the ``web`` extra)."""
    from .web import create_chat_app

    assistant, tg = build_demo_assistant(":memory:")
    return create_chat_app(
        assistant,
        title="langtyped demo",
        contracts=tg,
    )


__all__ = [
    "DemoApprovalDecision",
    "DemoApprovalRequest",
    "DemoMessage",
    "DemoReply",
    "DemoStage",
    "DemoState",
    "build_demo_app",
    "build_demo_assistant",
    "build_demo_typed_graph",
    "demo_turn",
]
