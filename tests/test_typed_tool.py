from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from langtyped import typed_tool
from langtyped.replay import RecordingTool, ReplayMiss, ReplayTool
from langtyped.tools import TypedTool


def test_typed_tool_decorator_sync_async_schema_and_options() -> None:
    @typed_tool
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    assert isinstance(add, TypedTool)
    assert isinstance(add, StructuredTool)
    assert isinstance(add, BaseTool)
    assert add.name == "add"
    assert add.description == "Add two integers."
    schema = add.args_schema.model_json_schema()
    assert set(schema["properties"]) == {"a", "b"}
    assert add.invoke({"a": 2, "b": 3}) == 5
    assert add.invoke({"a": -1, "b": 1}) == 0

    @typed_tool()
    def greet(name: str) -> str:
        """Greet a person."""
        return f"hello {name}"

    assert isinstance(greet, TypedTool)
    assert greet.invoke({"name": "Ada"}) == "hello Ada"

    @typed_tool(
        name="echo_async",
        description="Echo text asynchronously.",
        tags=["demo"],
        metadata={"owner": "tests"},
    )
    async def echo(text: str) -> str:
        """Original docstring."""
        return f"echo:{text}"

    assert isinstance(echo, TypedTool)
    assert echo.name == "echo_async"
    assert echo.description == "Echo text asynchronously."
    assert echo.tags == ["demo"]
    assert echo.metadata == {"owner": "tests"}
    assert asyncio.run(echo.ainvoke({"text": "hi"})) == "echo:hi"

    class AddInput(BaseModel):
        a: int = Field(description="first number")
        b: int = Field(description="second number")

    @typed_tool(args_schema=AddInput, description="Add numbers via schema.")
    def add_schema(a: int, b: int) -> int:
        return a + b

    assert add_schema.args_schema is AddInput
    assert add_schema.description == "Add numbers via schema."
    assert add_schema.invoke({"a": 4, "b": 5}) == 9


def test_typed_tool_description_validation_and_explicit_name() -> None:
    with pytest.raises(ValueError, match="docstring"):
        typed_tool(lambda value: value)  # type: ignore[arg-type,return-value]

    @typed_tool(name="renamed", description="Explicit description.")
    def original(value: str) -> str:
        return value.upper()

    assert isinstance(original, TypedTool)
    assert original.name == "renamed"
    assert original.invoke({"value": "abc"}) == "ABC"


def test_typed_tool_recording_and_replaying_helpers(tmp_path: Path) -> None:
    @typed_tool
    def lookup_order(order_id: str) -> str:
        """Look up an order."""
        return f"order:{order_id}"

    @typed_tool
    def fragile(code: str) -> str:
        """Always fail for the given code."""
        raise ValueError(code)

    path = tmp_path / "tools.jsonl"
    call = {
        "name": "lookup_order",
        "args": {"order_id": "ORD-1"},
        "id": "call_1",
        "type": "tool_call",
    }
    recorder: Any = lookup_order.recording(path)
    assert isinstance(recorder, RecordingTool)
    recorded = recorder.invoke(call)
    assert getattr(recorded, "content", None) == "order:ORD-1"
    assert getattr(recorded, "tool_call_id", None) == "call_1"

    replay: Any = lookup_order.replaying(path)
    assert isinstance(replay, ReplayTool)
    replayed = replay.invoke(call)
    assert getattr(replayed, "content", None) == "order:ORD-1"
    assert getattr(replayed, "tool_call_id", None) == "call_1"
    with pytest.raises(ReplayMiss):
        replay.invoke({**call, "args": {"order_id": "ORD-2"}})

    failing_recorder = fragile.recording(path)
    with pytest.raises(ValueError, match="E1"):
        failing_recorder.invoke({"code": "E1"})
    failing_replay = fragile.replaying(path)
    with pytest.raises(RuntimeError, match="E1"):
        failing_replay.invoke({"code": "E1"})
