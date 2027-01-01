"""Outer TypedGraph workflow integrating LangChain ``create_agent``."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.graph import END, START

from langtyped import TypedGraph
from langtyped.state import bounded_provenance_reducer
from langtyped.streaming import emit

from .agent import AgentGateway, build_support_agent
from .models import AgentReply, FinalAnswer, Question, StageEvent, TicketIntent

_ORDER_ID = re.compile(r"\bORD-\d+\b", re.IGNORECASE)


class AgentWorkflowState(TypedDict, total=False):
    question: Question
    intent: TicketIntent
    agent_reply: AgentReply
    answer: FinalAnswer
    __langtyped_provenance__: Annotated[
        list[dict[str, Any]], bounded_provenance_reducer(30)
    ]


def _stage(stage: str, label: str) -> None:
    emit(StageEvent(stage=stage, label=label))


def classify(question: Question) -> TicketIntent:
    _stage("classify", "Extracting the order id and topic...")
    match = _ORDER_ID.search(question.text)
    order_id = match.group(0).upper() if match is not None else None
    topic = "refund" if "refund" in question.text.lower() else "order"
    return TicketIntent(order_id=order_id, topic=topic)


def run_agent(
    question: Question,
    intent: TicketIntent,
    gateway: AgentGateway,
    config: RunnableConfig,
) -> AgentReply:
    _stage("agent", "Running LangChain create_agent...")
    return gateway.ask(question.text, config=config)


def finalize(intent: TicketIntent, agent_reply: AgentReply) -> FinalAnswer:
    _stage("finalize", "Finalizing typed answer...")
    return FinalAnswer(
        text=agent_reply.text,
        order_id=intent.order_id or agent_reply.order_id,
        used_tools=agent_reply.used_tools,
    )


def build_typed_agent_workflow(
    *,
    model: BaseChatModel | None = None,
    tools: Sequence[BaseTool] | None = None,
    gateway: AgentGateway | None = None,
) -> tuple[TypedGraph, Any, AgentGateway]:
    if gateway is None:
        agent = build_support_agent(model, tools=tools)
        gateway = AgentGateway(agent)
    graph = TypedGraph(
        AgentWorkflowState,
        resources={AgentGateway: gateway},
    )
    graph.typed_node(classify)
    graph.typed_node(run_agent)
    graph.typed_node(finalize)
    graph.add_edge(START, "classify").add_edge("classify", "run_agent")
    graph.add_edge("run_agent", "finalize").add_edge("finalize", END)
    return graph, graph.compile(), gateway


__all__ = [
    "AgentWorkflowState",
    "build_typed_agent_workflow",
    "classify",
    "finalize",
    "run_agent",
]
