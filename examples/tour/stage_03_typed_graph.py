"""Stage 03 — TypedGraph + typed_node, contracts and artifact flow."""

from __future__ import annotations

import asyncio
from typing import Any

from langtyped import ChatAssistant

from .common import Question, build_typed_graph


def run() -> dict[str, Any]:
    tg = build_typed_graph()
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        output_field="answer",
        trace_store=":memory:",
        trace_name="tour-typed",
    )
    try:
        event = asyncio.run(assistant.invoke("hello typed graph", "tour-3"))
        trace_id = str(event.data.get("trace_id") or "")
        trace = assistant.store.get_trace(trace_id)
        contracts = tg.contracts()
        flow = [
            {
                "artifact": item["artifact"],
                "producers": [ref["name"] for ref in item["producers"]],
                "consumers": [ref["name"] for ref in item["consumers"]],
            }
            for item in (trace or {}).get("artifact_flow", [])
        ]
        result = {
            "answer": event.message,
            "trace_id": trace_id,
            "contracts": {
                "name": contracts["name"],
                "fields": [
                    field["name"]
                    for field in contracts["fields"]
                    if not field.get("internal")
                ],
                "nodes": [node["name"] for node in contracts["nodes"]],
                "types": sorted(contracts["types"]),
            },
            "artifact_flow": flow,
        }
        print(f"answer:    {result['answer']}")
        print(f"contracts: {result['contracts']}")
        print(f"flow:      {flow}")
        return result
    finally:
        assistant.close()


if __name__ == "__main__":
    run()
