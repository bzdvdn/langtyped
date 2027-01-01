"""Stage 01 — smallest useful agent: create_agent + ChatAssistant.from_agent."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from langtyped import ChatAssistant, tool
from langtyped.testing import scripted_agent_model


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id."""
    return f"{order_id}: delivered"


def run() -> dict[str, Any]:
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
        tools=[lookup_order],
        system_prompt="Use lookup_order for order questions.",
        checkpointer=InMemorySaver(),
        name="tour-agent",
    )
    assistant = ChatAssistant.from_agent(
        graph,
        trace_store=":memory:",
        trace_name="tour-agent",
    )
    try:
        event = asyncio.run(assistant.invoke("Where is ORD-1042?", "tour-1"))
        result = {
            "answer": event.message,
            "tool": lookup_order.name,
            "trace_id": event.data.get("trace_id"),
        }
        print(f"answer: {result['answer']}")
        print(f"tool:   {result['tool']}")
        print(f"trace:  {result['trace_id']}")
        return result
    finally:
        assistant.close()


if __name__ == "__main__":
    run()
