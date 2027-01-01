"""Stage 08 — expose the same TypedGraph as an MCP server (mcp extra)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from .common import Question, build_typed_graph


def run() -> dict[str, Any]:
    tg = build_typed_graph()
    server = tg.mcp(
        input_model=Question,
        output_field="answer",
        trace_store=":memory:",
        trace_name="tour-mcp",
    )

    async def scenario() -> tuple[dict[str, Any], str]:
        _content, structured = await server.call_tool(
            "chat",
            {"message": "hello MCP", "session_id": "tour-8"},
        )
        reply = dict(structured)
        resources = await server.read_resource("langtyped://contracts")
        contracts = json.loads(str(resources[0].content))
        return reply, str(contracts.get("name") or "")

    reply, contracts_name = asyncio.run(scenario())
    result = {
        "server": server.name,
        "status": reply["status"],
        "reply": reply["message"],
        "session_id": reply["session_id"],
        "thread_id": reply["thread_id"],
        "contracts": contracts_name,
    }
    print(f"server:    {result['server']}")
    print(f"status:    {result['status']}")
    print(f"reply:     {result['reply']}")
    print(f"session:   {result['session_id']}")
    print(f"contracts: {result['contracts']}")
    return result


if __name__ == "__main__":
    run()
