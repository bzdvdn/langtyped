"""Stage 04 — ToolCatalog: deferred groups, search and invoke_tool."""

from __future__ import annotations

import json
from typing import Any

from langtyped import DeferredToolGroup, ToolCatalog, tool


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id."""
    return f"{order_id}: delivered"


@tool(
    metadata={
        "title": "Issue refund",
        "group": "billing-mutating",
        "tags": ["billing", "mutating"],
        "keywords": ["refund", "money"],
        "when_to_use": "when a customer asks for a refund",
        "mutating": True,
        "requires_approval": True,
    }
)
def issue_refund(order_id: str) -> str:
    """Issue a refund (approval-gated mutating tool)."""
    return f"refunded:{order_id}"


def _load_billing() -> list[Any]:
    return [issue_refund]


def run() -> dict[str, Any]:
    catalog = ToolCatalog(
        tools=[lookup_order],
        groups=[
            DeferredToolGroup(
                group_id="billing-mutating",
                display_name="Billing mutations",
                description="Refunds and billing changes",
                tool_names=["issue_refund"],
                loader=_load_billing,
                tags=("mutating",),
                keywords=("refund",),
                when_to_use="when money must be moved",
            )
        ],
    )
    before = sorted(catalog.visible_tools())
    tools = catalog.visible_tools()
    load_result = json.loads(
        tools["load_tools"].invoke({"group_id": "billing-mutating"})
    )
    after = sorted(catalog.visible_tools())
    search_result = json.loads(tools["search_tools"].invoke({"query": "refund"}))
    invoke_result = json.loads(
        tools["invoke_tool"].invoke(
            {
                "name": "lookup_order",
                "arguments": {"order_id": "ORD-42"},
            }
        )
    )
    result = {
        "visible_before": before,
        "loaded": load_result["activated"],
        "visible_after": after,
        "search": [item["name"] for item in search_result["items"]],
        "invoked": invoke_result["result"],
        "middleware": type(catalog.middleware()).__name__,
    }
    print(f"visible before: {before}")
    print(f"loaded:         {result['loaded']}")
    print(f"visible after:  {after}")
    print(f"search refund:  {result['search']}")
    print(f"invoke_order:   {result['invoked']}")
    print(f"middleware:     {result['middleware']}")
    print("prompt:\n" + catalog.render_prompt())
    return result


if __name__ == "__main__":
    run()
