from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from langtyped import DeferredToolGroup, ToolCatalog, tool
from langtyped.testing import scripted_agent_model
from langtyped.tools import ToolCatalog as ToolsModuleCatalog
from langtyped.tools import ToolCatalogError, ToolFilter


def _catalog(*, async_loader: bool = False) -> ToolCatalog:
    @tool
    def lookup_order(order_id: str) -> str:
        """Look up an order by id."""
        return f"{order_id}: delivered"

    @tool(
        metadata={
            "title": "Issue refund",
            "group": "billing-mutating",
            "tags": ["billing"],
            "keywords": ["refund", "money"],
            "when_to_use": "when a customer asks for a refund",
            "mutating": True,
            "requires_approval": True,
        }
    )
    def issue_refund(order_id: str, reason: str = "") -> str:
        """Issue a refund (mutating)."""
        return f"refunded:{order_id}:{reason}"

    def load_billing() -> list[Any]:
        return [issue_refund]

    async def load_billing_async() -> list[Any]:
        await asyncio.sleep(0)
        return [issue_refund]

    group = DeferredToolGroup(
        group_id="billing-mutating",
        display_name="Billing mutations",
        description="Refunds and billing changes",
        tool_names=["issue_refund"],
        loader=load_billing_async if async_loader else load_billing,
        title="Billing mutations",
        tags=("mutating",),
        keywords=("refund",),
        when_to_use="when money must be moved",
    )
    return ToolCatalog(tools=[lookup_order], groups=[group])


def test_catalog_search_load_filter_invoke_and_prompt() -> None:
    assert ToolsModuleCatalog is ToolCatalog
    catalog = _catalog()
    assert sorted(catalog.visible_tools()) == [
        "invoke_tool",
        "load_tools",
        "lookup_order",
        "search_tools",
    ]
    assert catalog.known_names() == ("issue_refund", "lookup_order")
    assert catalog.group_counts() == {"billing-mutating": 1}

    # Deferred tools are hidden until loaded, then become visible/searchable.
    assert catalog.search("refund") == []
    loaded = asyncio.run(catalog.load("billing-mutating"))
    assert [item.name for item in loaded] == ["issue_refund"]
    assert "issue_refund" in catalog.visible_tools()
    found = catalog.search("refund", include_schema=True)
    assert [item["name"] for item in found] == ["issue_refund"]
    assert found[0]["mutating"] is True
    assert found[0]["requires_approval"] is True
    assert found[0]["group"] == "billing-mutating"
    assert "order_id" in found[0]["schema"]["properties"]
    assert "refund" in catalog.search("money", tags=["mutating"])[0]["name"]
    assert catalog.search("missing") == []

    filtered = catalog.visible_tools(ToolFilter(groups=["billing-mutating"]))
    assert set(filtered) == {
        "issue_refund",
        "search_tools",
        "invoke_tool",
        "load_tools",
    }
    excluded = catalog.visible_tools(ToolFilter(exclude=["issue_refund"]))
    assert "issue_refund" not in excluded and "lookup_order" in excluded
    assert "refund" in catalog.render_prompt().lower()

    out = asyncio.run(
        catalog.ainvoke_tool(
            "issue_refund",
            {"order_id": "ORD-1", "reason": "damaged"},
        )
    )
    assert out == "refunded:ORD-1:damaged"
    assert catalog.invoke_tool_sync("lookup_order", {"order_id": "ORD-2"}) == (
        "ORD-2: delivered"
    )
    with pytest.raises(ToolCatalogError, match="Unknown tool"):
        asyncio.run(catalog.ainvoke_tool("missing", {}))

    # Built-in LangChain tools callable through normal invoke/ainvoke paths.
    search_tool = catalog.visible_tools()["search_tools"]
    search_payload = json.loads(search_tool.invoke({"query": "issue"}))
    assert search_payload["items"][0]["name"] == "issue_refund"
    invoke_tool = catalog.visible_tools()["invoke_tool"]
    invoked = json.loads(
        invoke_tool.invoke(
            {
                "name": "lookup_order",
                "arguments": {"order_id": "ORD-3"},
            }
        )
    )
    assert invoked == {
        "ok": True,
        "tool": "lookup_order",
        "result": "ORD-3: delivered",
    }
    error = json.loads(invoke_tool.invoke({"name": "missing", "arguments": {}}))
    assert error["ok"] is False and error["code"] == "UNKNOWN_TOOL"

    fork = catalog.fork()
    assert fork.loaded_group_ids == ()
    assert "issue_refund" not in fork.visible_tools()

    @tool(name="search_tools")
    def reserved_tool(order_id: str) -> str:
        """Reserved-builtin test tool."""
        return order_id

    with pytest.raises(ValueError, match="reserved"):
        ToolCatalog(tools=[reserved_tool])


def test_catalog_selective_load_errors_and_async_loader() -> None:
    catalog = _catalog(async_loader=True)
    activated = asyncio.run(
        catalog.load("billing-mutating", tool_names=["issue_refund"])
    )
    assert [item.name for item in activated] == ["issue_refund"]
    with pytest.raises(ToolCatalogError) as unknown_group:
        asyncio.run(catalog.load("missing"))
    assert unknown_group.value.code == "UNKNOWN_GROUP"
    with pytest.raises(ToolCatalogError) as unknown_tool:
        asyncio.run(catalog.load("billing-mutating", tool_names=["bad"]))
    assert unknown_tool.value.code == "UNKNOWN_TOOL"
    with pytest.raises(ToolCatalogError) as bad_args:
        asyncio.run(catalog.load("billing-mutating", tool_names=[""]))
    assert bad_args.value.code == "BAD_ARGS"

    sync_catalog = _catalog()
    sync_catalog.load_sync("billing-mutating")
    assert "issue_refund" in sync_catalog.visible_tools()
    # Sync loading can bridge an async loader when no event loop is running.
    async_loaded = _catalog(async_loader=True)
    async_loaded.load_sync("billing-mutating")
    assert "issue_refund" in async_loaded.visible_tools()


def test_catalog_resolver_and_filter_include() -> None:
    @tool
    def remote_tool(value: str) -> str:
        """Remote tool."""
        return "remote:" + value

    catalog = ToolCatalog(
        tools=[], resolver=lambda name: remote_tool if name == "remote" else None
    )
    filtered = catalog.visible_tools(ToolFilter(include=["none"]))
    assert set(filtered) == {"search_tools", "invoke_tool"}
    assert asyncio.run(catalog.ainvoke_tool("remote", {"value": "x"})) == "remote:x"
    assert catalog.resolve_sync("nope") is None


def test_catalog_with_create_agent_invoke_tool_and_middleware() -> None:
    catalog = _catalog()
    model = scripted_agent_model(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "invoke_tool",
                        "args": {
                            "name": "issue_refund",
                            "arguments": {
                                "order_id": "ORD-9",
                                "reason": "demo",
                            },
                        },
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    graph = create_agent(
        model,
        tools=list(catalog.visible_tools().values()),
        middleware=[catalog.middleware()],
        checkpointer=InMemorySaver(),
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="refund ORD-9")]},
        {"configurable": {"thread_id": "catalog-1"}},
    )
    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert tool_messages
    payload = json.loads(str(tool_messages[0].content))
    assert payload["ok"] is True
    assert payload["result"] == "refunded:ORD-9:demo"


def test_catalog_middleware_exposes_loaded_group_tools_to_agent() -> None:
    catalog = _catalog()
    model = scripted_agent_model(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "load_tools",
                        "args": {"group_id": "billing-mutating"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "issue_refund",
                        "args": {"order_id": "ORD-11", "reason": "loaded"},
                        "id": "call_2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    graph = create_agent(
        model,
        tools=list(catalog.visible_tools().values()),
        middleware=[catalog.middleware()],
        checkpointer=InMemorySaver(),
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="refund ORD-11")]},
        {"configurable": {"thread_id": "catalog-2"}},
    )
    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert any(
        "refunded:ORD-11:loaded" in str(message.content) for message in tool_messages
    )
