"""Stage 02 — HITL approval + structured output with LangChain middleware."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from langtyped import ChatAssistant, tool
from langtyped.testing import scripted_agent_model


class Reply(BaseModel):
    text: str


@tool
def issue_refund(order_id: str) -> str:
    """Issue a refund for an order."""
    return f"refunded:{order_id}"


def _call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


def run() -> dict[str, Any]:
    model = scripted_agent_model(
        [
            _call("issue_refund", {"order_id": "ORD-7"}, "call_1"),
            _call("Reply", {"text": "Refund completed for ORD-7."}, "call_2"),
        ]
    )
    graph = create_agent(
        model,
        tools=[issue_refund],
        system_prompt="Issue refunds only after explicit approval.",
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})],
        response_format=Reply,
        checkpointer=InMemorySaver(),
        name="tour-hitl",
    )
    assistant = ChatAssistant.from_agent(
        graph,
        trace_store=":memory:",
        trace_name="tour-hitl",
    )

    async def scenario() -> dict[str, Any]:
        first = await assistant.invoke("Refund ORD-7", "tour-2")
        if first.kind != "approval":
            raise AssertionError(f"expected approval, got {first.kind}")
        thread_id = str(first.data["thread_id"])
        events = [
            event
            async for event in assistant.answer(
                thread_id,
                approved=True,
                note="tour approval",
            )
        ]
        return {
            "approval": first.message,
            "reply": events[-1].message,
            "trace_id": events[-1].data.get("trace_id"),
        }

    try:
        result = asyncio.run(scenario())
        print(f"approval: {result['approval']}")
        print(f"reply:    {result['reply']}")
        print(f"trace:    {result['trace_id']}")
        return result
    finally:
        assistant.close()


if __name__ == "__main__":
    run()
