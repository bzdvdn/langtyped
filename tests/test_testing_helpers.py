from __future__ import annotations

import asyncio
from typing import TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import ResourceRegistry, TypedGraph
from langtyped.testing import (
    FaultyChatModel,
    FaultyTool,
    Scenario,
    ScenarioFailure,
    arun_scenario,
    arun_scenarios,
    faulty_chat_model,
    faulty_tool,
    run_scenario,
    run_scenarios,
    scripted_chat_model,
)


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class Greeter:
    def __init__(self, prefix: str = "hello") -> None:
        self.prefix = prefix

    def greet(self, text: str) -> str:
        return f"{self.prefix}:{text}"


class ChatState(TypedDict, total=False):
    question: Question
    answer: Answer


def _build_graph() -> tuple[TypedGraph, ResourceRegistry]:
    registry = ResourceRegistry()
    registry.register(Greeter, Greeter())
    tg = TypedGraph(ChatState, registry=registry)

    @tg.typed_node
    def answer(question: Question, greeter: Greeter) -> Answer:
        return Answer(text=greeter.greet(question.text))

    tg.add_edge(START, "answer").add_edge("answer", END)
    return tg, registry


def test_faulty_chat_model_schedule_async_and_scripted_model() -> None:
    inner = FakeListChatModel(responses=["first", "second", "third"])
    model = faulty_chat_model(inner, fail_times=1, error=TimeoutError("model down"))
    assert isinstance(model, FaultyChatModel)
    with pytest.raises(TimeoutError, match="model down"):
        model.invoke([HumanMessage(content="hi")])
    assert model.calls == 1
    result = model.invoke([HumanMessage(content="hi")])
    assert isinstance(result, AIMessage) and result.content == "first"
    async_result = asyncio.run(model.ainvoke([HumanMessage(content="again")]))
    assert async_result.content == "second"  # type: ignore[union-attr]
    assert model.calls == 3

    always = faulty_chat_model(inner, always_fail=True)
    with pytest.raises(RuntimeError, match="injected chat model failure"):
        always.invoke([HumanMessage(content="x")])
    with pytest.raises(ValueError, match="fail_times"):
        faulty_chat_model(inner, fail_times=-1)
    with pytest.raises(TypeError, match="error"):
        faulty_chat_model(inner, error=123)  # type: ignore[arg-type]

    scripted = scripted_chat_model(["one", AIMessage(content="two")])
    assert scripted.invoke([HumanMessage(content="x")]).content == "one"
    assert scripted.invoke([HumanMessage(content="x")]).content == "two"


def test_faulty_tool_sync_async_and_validation() -> None:
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    flaky = faulty_tool(add, fail_times=1, error=ValueError("tool down"))
    assert isinstance(flaky, FaultyTool)
    with pytest.raises(ValueError, match="tool down"):
        flaky.invoke({"a": 1, "b": 2})
    assert flaky.calls == 1
    assert flaky.invoke({"a": 2, "b": 3}) == 5
    async_result = asyncio.run(flaky.ainvoke({"a": 3, "b": 4}))
    assert async_result == 7
    assert flaky.calls == 3
    broken = faulty_tool(add, always_fail=True, error="always bad")
    with pytest.raises(RuntimeError, match="always bad"):
        broken.invoke({"a": 1, "b": 1})
    with pytest.raises(ValueError, match="fail_times"):
        faulty_tool(add, fail_times=-1)


def test_scenarios_checks_overrides_and_failures() -> None:
    tg, _registry = _build_graph()
    graph = tg.compile()
    override = Greeter("override")
    scenarios = [
        Scenario(
            "plain",
            input={"question": {"text": "hi"}},
            expect={"answer": Answer(text="hello:hi")},
        ),
        Scenario(
            "override-and-callable",
            input={"question": {"text": "hi"}},
            overrides={Greeter: override},
            expect={"answer": Answer(text="override:hi")},
            assertions=(lambda state: state["answer"].text.startswith("override"),),
            metadata={"suite": "override"},
        ),
        Scenario(
            "callable-expect",
            input={"question": {"text": "yo"}},
            expect=lambda state: state["answer"].text == "hello:yo",
        ),
    ]
    report = run_scenarios(graph, scenarios, name="demo")
    assert report.ok and report.total == 3 and report.passed == 3
    assert report.pass_rate == 1.0
    report.assert_all_passed()
    payload = report.to_dict()
    assert payload["results"][1]["metadata"] == {"suite": "override"}

    failing = [
        Scenario(
            "bad-expect",
            input={"question": {"text": "x"}},
            expect={"answer": Answer(text="nope")},
        ),
        Scenario(
            "missing-key", input={"question": {"text": "x"}}, expect={"missing": 1}
        ),
        Scenario(
            "bad-assertion",
            input={"question": {"text": "x"}},
            assertions=(
                lambda _state: (_ for _ in ()).throw(ValueError("assertion boom")),
            ),
        ),
    ]
    bad = run_scenarios(graph, failing)
    assert bad.failed == 3 and not bad.ok
    assert "expected" in (bad.results[0].error or "")
    assert "missing field" in (bad.results[1].error or "")
    assert "assertion boom" in (bad.results[2].error or "")
    with pytest.raises(ScenarioFailure) as exc_info:
        bad.assert_all_passed()
    assert exc_info.value.report is bad


def test_scenario_expect_error_and_callable_and_async() -> None:
    def boom(_payload: object) -> object:
        raise ValueError("plain boom")

    passed = run_scenario(
        boom, Scenario("raises", input={"x": 1}, expect_error=ValueError)
    )
    assert passed.passed and "plain boom" in (passed.error or "")
    wrong = run_scenario(
        boom, Scenario("wrong-error", input={"x": 1}, expect_error=TypeError)
    )
    assert not wrong.passed
    unexpected = run_scenario(
        lambda _payload: {"ok": True},
        Scenario("expected-error", expect_error=RuntimeError),
    )
    assert not unexpected.passed and "expected" in (unexpected.error or "")
    single = run_scenario(
        lambda payload: {"echo": payload},
        Scenario("echo", input={"a": 1}, expect={"echo": {"a": 1}}),
    )
    assert single.passed

    async def async_target(payload: dict[str, int]) -> dict[str, int]:
        await asyncio.sleep(0)
        return {"value": payload["n"] * 2}

    async def scenario() -> None:
        result = await arun_scenario(
            async_target,
            Scenario(
                "async-ok",
                input={"n": 2},
                expect={"value": 4},
                assertions=(
                    lambda state: asyncio.sleep(0, result=state["value"] == 4),
                ),
            ),
        )
        assert result.passed, result.error
        report = await arun_scenarios(
            async_target,
            [Scenario("a", input={"n": 1}, expect={"value": 2})],
        )
        assert report.ok

    asyncio.run(scenario())
