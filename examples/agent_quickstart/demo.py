"""Run a tool-using LangChain create_agent offline with a scripted model."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from langtyped import ChatAssistant
from langtyped.testing import scripted_agent_model

from .tools import issue_refund, lookup_order

DEMO_TOOLS = [lookup_order, issue_refund]
APPROVAL_TOOLS = ["issue_refund"]


def build_demo_assistant() -> ChatAssistant:
    model = scripted_agent_model(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_order",
                        "args": {"order_id": "ORD-1042"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Order ORD-1042 is delivered."),
        ]
    )
    graph = create_agent(
        model,
        tools=DEMO_TOOLS,
        system_prompt="Use lookup_order for order questions.",
        middleware=[
            HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True}),
        ],
        checkpointer=InMemorySaver(),
        name="quickstart-agent",
    )
    return ChatAssistant.from_agent(
        graph,
        trace_store=":memory:",
        trace_name="quickstart-agent",
    )


def run_demo() -> dict[str, Any]:
    assistant = build_demo_assistant()
    try:
        event = asyncio.run(assistant.invoke("Where is ORD-1042?"))
        return {
            "answer": event.message,
            "tools": [tool.name for tool in DEMO_TOOLS],
            "approvals": list(APPROVAL_TOOLS),
            "trace_id": event.data.get("trace_id"),
        }
    finally:
        assistant.close()


def main() -> None:
    result = run_demo()
    print("answer:", result["answer"])
    print("tools:", ", ".join(result["tools"]))
    print("approval tools:", ", ".join(result["approvals"]))
    print("trace:", result["trace_id"])


if __name__ == "__main__":
    main()
