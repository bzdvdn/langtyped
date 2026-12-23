from __future__ import annotations

import asyncio
from enum import Enum, StrEnum
from typing import Any, Literal, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import StreamWriter
from pydantic import BaseModel

from langtyped import (
    ContractError,
    MissingInputError,
    ResourceRegistry,
    TypedGraph,
    typed_node,
    typed_router,
)


class Item(BaseModel):
    value: int


class Decision(BaseModel):
    requires_approval: bool


class State(TypedDict, total=False):
    item: Item
    decision: Decision
    result: str


class Flags:
    def __init__(self, force_approve: bool = False) -> None:
        self.force_approve = force_approve


class Route(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"


def _build_approval_graph(*, registry: ResourceRegistry | None = None) -> TypedGraph:
    tg = TypedGraph(State, registry=registry)

    @tg.typed_node
    def decide(item: Item) -> Decision:
        return Decision(requires_approval=item.value > 100)

    @tg.typed_router
    def route(decision: Decision) -> Literal["approve", "reject"]:
        return "approve" if decision.requires_approval else "reject"

    @tg.typed_node(name="approve")
    def approve(item: Item) -> str:
        return f"approved:{item.value}"

    @tg.typed_node(name="reject")
    def reject(item: Item) -> str:
        return f"rejected:{item.value}"

    tg.add_edge(START, "decide")
    tg.add_conditional_edges("decide", route)
    tg.add_edge("approve", END).add_edge("reject", END)
    return tg


def test_typed_graph_router_auto_path_map_and_wrapper_metadata() -> None:
    tg = _build_approval_graph()
    compiled = tg.compile()
    assert compiled.invoke({"item": {"value": 150}})["result"] == "approved:150"
    assert compiled.invoke({"item": {"value": 10}})["result"] == "rejected:10"

    # The original typed function stays directly callable/testable via .fn.
    branch_path = tg.builder.branches["decide"]["route"].path
    route = branch_path.func
    assert getattr(route, "__langtyped_typed_router__", False) is True
    assert getattr(route, "__langtyped_route_options__", None) == ("approve", "reject")
    router_fn = route.fn
    assert router_fn(Decision(requires_approval=True)) == "approve"
    assert router_fn(Decision(requires_approval=False)) == "reject"

    # The wrapper itself accepts a state mapping and validates missing inputs.
    wrapped = typed_router(router_fn, state_schema=State)
    assert wrapped({"decision": {"requires_approval": True}}) == "approve"
    with pytest.raises(MissingInputError, match="typed_router 'route'"):
        wrapped({})


def test_typed_router_explicit_path_map_validation_and_bad_route() -> None:
    tg = TypedGraph(State)

    @tg.typed_node
    def start(item: Item) -> Decision:
        return Decision(requires_approval=item.value > 0)

    @tg.typed_router
    def route(decision: Decision) -> Literal["approve", "reject"]:
        return "approve" if decision.requires_approval else "reject"

    @tg.typed_node(name="yes")
    def yes(item: Item) -> str:
        return f"yes:{item.value}"

    @tg.typed_node(name="no")
    def no(item: Item) -> str:
        return f"no:{item.value}"

    tg.add_edge(START, "start")
    with pytest.raises(ContractError, match="missing from path_map"):
        tg.add_conditional_edges("start", route, {"approve": "yes"})
    with pytest.raises(ContractError, match="not declared"):
        tg.add_conditional_edges(
            "start", route, {"approve": "yes", "reject": "no", "other": "yes"}
        )
    with pytest.raises(ContractError, match="path_map must be"):
        tg.add_conditional_edges("start", route, "bad")
    tg.add_conditional_edges("start", route, {"approve": "yes", "reject": "no"})
    tg.add_edge("yes", END).add_edge("no", END)
    compiled = tg.compile()
    assert compiled.invoke({"item": {"value": 1}})["result"] == "yes:1"
    assert compiled.invoke({"item": {"value": -1}})["result"] == "no:-1"

    bad_graph = TypedGraph(State)

    @bad_graph.typed_node
    def start_bad(item: Item) -> Decision:
        return Decision(requires_approval=True)

    @bad_graph.typed_router
    def bad_route(decision: Decision) -> Literal["approve", "reject"]:
        return "other"  # type: ignore[return-value]

    @bad_graph.typed_node(name="approve")
    def approve(item: Item) -> str:
        return "approved"

    @bad_graph.typed_node(name="reject")
    def reject(item: Item) -> str:
        return "rejected"

    bad_graph.add_edge(START, "start_bad")
    bad_graph.add_conditional_edges("start_bad", bad_route)
    bad_graph.add_edge("approve", END).add_edge("reject", END)
    bad_compiled = bad_graph.compile()
    with pytest.raises(ContractError, match="returned route 'other'"):
        bad_compiled.invoke({"item": {"value": 1}})


def test_typed_router_enum_di_resources_and_standalone_builder() -> None:
    registry = ResourceRegistry()
    registry.register(Flags, Flags(force_approve=True))
    tg = TypedGraph(State, registry=registry)

    @tg.typed_node
    def decide(item: Item) -> Decision:
        return Decision(requires_approval=item.value > 100)

    @tg.typed_router
    def route(decision: Decision, flags: Flags) -> Route:
        return (
            Route.APPROVE
            if flags.force_approve or decision.requires_approval
            else Route.REJECT
        )

    @tg.typed_node(name="approve")
    def approve(item: Item) -> str:
        return f"approved:{item.value}"

    @tg.typed_node(name="reject")
    def reject(item: Item) -> str:
        return f"rejected:{item.value}"

    tg.add_edge(START, "decide")
    tg.add_conditional_edges("decide", route)
    tg.add_edge("approve", END).add_edge("reject", END)
    assert tg.compile().invoke({"item": {"value": 1}})["result"] == "approved:1"

    def raw_start(item: Item) -> Decision:
        return Decision(requires_approval=item.value > 0)

    def raw_route(decision: Decision) -> Literal["approve", "reject"]:
        return "approve" if decision.requires_approval else "reject"

    def raw_approve(item: Item) -> str:
        return f"raw-approved:{item.value}"

    def raw_reject(item: Item) -> str:
        return f"raw-rejected:{item.value}"

    builder = StateGraph(State)
    builder.add_node("start", typed_node(raw_start, state_schema=State))
    builder.add_node("approve", typed_node(raw_approve, state_schema=State))
    builder.add_node("reject", typed_node(raw_reject, state_schema=State))
    builder.add_edge(START, "start")
    builder.add_conditional_edges("start", typed_router(raw_route, state_schema=State))
    builder.add_edge("approve", END).add_edge("reject", END)
    raw_compiled = builder.compile()
    assert raw_compiled.invoke({"item": {"value": 1}})["result"] == "raw-approved:1"
    assert raw_compiled.invoke({"item": {"value": 0}})["result"] == "raw-rejected:0"


def test_typed_router_validation_errors_and_async_router() -> None:
    tg = TypedGraph(State)

    with pytest.raises(ContractError, match="return annotation"):

        @tg.typed_router
        def bad_return(item: Item) -> int:  # type: ignore[return-value]
            return 1

    with pytest.raises(ContractError, match="missing return annotation"):

        @tg.typed_router
        def missing_return(item: Item):  # type: ignore[no-untyped-def]
            return "approve"

    with pytest.raises(ContractError, match="optional"):

        @tg.typed_router
        def optional_return(
            item: Item,
        ) -> Literal["approve", "reject"] | None:
            return "approve"

    class BadEnum(Enum):
        YES = 1

    with pytest.raises(ContractError, match="string values"):

        @tg.typed_router
        def enum_return(item: Item) -> BadEnum:
            return BadEnum.YES

    with pytest.raises(ContractError, match="not available to routers"):

        @tg.typed_router
        def writer_router(item: Item, writer: StreamWriter) -> Literal["approve"]:
            return "approve"

    class MissingResource:
        pass

    with pytest.raises(ContractError, match="requires resource"):

        @tg.typed_router
        def resource_router(
            item: Item, resource: MissingResource
        ) -> Literal["approve"]:
            return "approve"

    @tg.typed_node
    def decide(item: Item) -> Decision:
        return Decision(requires_approval=item.value > 0)

    @tg.typed_router
    async def async_route(decision: Decision) -> Literal["yes", "no"]:
        await asyncio.sleep(0)
        return "yes" if decision.requires_approval else "no"

    @tg.typed_node(name="yes")
    def yes(item: Item) -> str:
        return f"yes:{item.value}"

    @tg.typed_node(name="no")
    def no(item: Item) -> str:
        return f"no:{item.value}"

    tg.add_edge(START, "decide")
    tg.add_conditional_edges("decide", async_route)
    tg.add_edge("yes", END).add_edge("no", END)
    compiled = tg.compile()
    result: Any = asyncio.run(compiled.ainvoke({"item": {"value": 1}}))
    assert result["result"] == "yes:1"


def test_add_typed_conditional_edges_without_decorator() -> None:
    tg = TypedGraph(State)

    @tg.typed_node
    def decide(item: Item) -> Decision:
        return Decision(requires_approval=item.value > 100)

    def choose_approval(decision: Decision) -> Literal["approve", "reject"]:
        return "approve" if decision.requires_approval else "reject"

    @tg.typed_node(name="approve")
    def approve(item: Item) -> str:
        return f"approved:{item.value}"

    @tg.typed_node(name="reject")
    def reject(item: Item) -> str:
        return f"rejected:{item.value}"

    tg.add_edge(START, "decide")
    with pytest.raises(ContractError, match="missing from path_map"):
        tg.add_typed_conditional_edges(
            "decide", choose_approval, {"approve": "approve"}
        )
    assert tg.add_typed_conditional_edges("decide", choose_approval) is tg
    tg.add_edge("approve", END).add_edge("reject", END)
    compiled = tg.compile()
    assert compiled.invoke({"item": {"value": 150}})["result"] == "approved:150"
    assert compiled.invoke({"item": {"value": 10}})["result"] == "rejected:10"

    # Explicit path_map, name override and already-wrapped routers are accepted.
    tg2 = TypedGraph(State)

    @tg2.typed_node
    def start(item: Item) -> Decision:
        return Decision(requires_approval=item.value > 0)

    @tg2.typed_node(name="yes")
    def yes(item: Item) -> str:
        return f"yes:{item.value}"

    @tg2.typed_node(name="no")
    def no(item: Item) -> str:
        return f"no:{item.value}"

    def route(decision: Decision) -> Literal["approve", "reject"]:
        return "approve" if decision.requires_approval else "reject"

    tg2.add_edge(START, "start")
    tg2.add_typed_conditional_edges(
        "start",
        route,
        {"approve": "yes", "reject": "no"},
        name="approval_branch",
    )
    tg2.add_edge("yes", END).add_edge("no", END)
    assert tg2.compile().invoke({"item": {"value": 1}})["result"] == "yes:1"

    tg3 = TypedGraph(State)

    def start3(item: Item) -> Decision:
        return Decision(requires_approval=item.value > 0)

    def approve3(item: Item) -> str:
        return "yes"

    def reject3(item: Item) -> str:
        return "no"

    def route3(decision: Decision) -> Literal["approve", "reject"]:
        return "approve" if decision.requires_approval else "reject"

    tg3.typed_node(start3, name="start")
    tg3.typed_node(approve3, name="approve")
    tg3.typed_node(reject3, name="reject")
    tg3.add_edge(START, "start")
    wrapped = typed_router(route3, state_schema=State)
    tg3.add_typed_conditional_edges("start", wrapped)
    tg3.add_edge("approve", END).add_edge("reject", END)
    assert tg3.compile().invoke({"item": {"value": 1}})["result"] == "yes"
    with pytest.raises(TypeError, match="callable"):
        tg3.add_typed_conditional_edges("start", "not-callable")  # type: ignore[arg-type]
