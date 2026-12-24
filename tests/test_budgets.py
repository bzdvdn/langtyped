from __future__ import annotations

import asyncio
import time
from typing import Any, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import (
    ChatAssistant,
    RunBudget,
    TypedGraph,
    assistant_state,
)
from langtyped.budgets import BudgetExceeded, BudgetGuard, BudgetUsage
from langtyped.tracing.pricing import ModelPrice, Pricing


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class UsageModel(FakeListChatModel):
    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Any:
        result = super()._generate(
            messages, stop=stop, run_manager=run_manager, **kwargs
        )
        result.generations[0].message.usage_metadata = {
            "input_tokens": 3,
            "output_tokens": 5,
            "total_tokens": 8,
        }
        return result


def test_run_budget_validation_and_usage_helpers() -> None:
    with pytest.raises(ValueError, match="max_cost_usd"):
        RunBudget(max_cost_usd=0)
    with pytest.raises(ValueError, match="max_seconds"):
        RunBudget(max_seconds=float("inf"))
    with pytest.raises(ValueError, match="max_seconds"):
        RunBudget(max_seconds=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_tokens"):
        RunBudget(max_tokens=0)
    with pytest.raises(ValueError, match="max_tool_calls"):
        RunBudget(max_tool_calls=True)  # type: ignore[arg-type]
    budget = RunBudget(max_tokens=100)
    guard = BudgetGuard(budget)
    usage = guard.usage
    assert isinstance(usage, BudgetUsage)
    assert usage.llm_calls == 0 and usage.tokens == 0
    assert usage.to_dict()["cost_usd"] == 0.0
    with pytest.raises(TypeError, match="RunBudget"):
        BudgetGuard("bad")  # type: ignore[arg-type]


def test_budget_llm_calls_tokens_and_cost() -> None:
    model = UsageModel(responses=["one", "two", "three"])
    guard = BudgetGuard(
        RunBudget(max_llm_calls=2, max_tokens=20),
        pricing=Pricing(
            fallback=ModelPrice(
                input_per_million=1_000_000, output_per_million=1_000_000
            )
        ),
    )
    config = guard.with_callbacks({"metadata": {"ls_model_name": "budget-model"}})
    assert model.invoke([HumanMessage(content="hi")], config=config).content == "one"  # type: ignore[union-attr]
    assert guard.usage.llm_calls == 1
    assert guard.usage.tokens == 8
    assert guard.usage.cost_usd == pytest.approx(8.0)
    model.invoke([HumanMessage(content="hi")], config=config)
    with pytest.raises(BudgetExceeded) as exc_info:
        model.invoke([HumanMessage(content="hi")], config=config)
    exc = exc_info.value
    assert exc.limit == "max_llm_calls"
    assert exc.budget == guard.budget
    assert exc.usage.llm_calls == 3

    token_guard = BudgetGuard(
        RunBudget(max_tokens=4),
        pricing=Pricing(
            fallback=ModelPrice(
                input_per_million=1_000_000, output_per_million=1_000_000
            )
        ),
    )
    with pytest.raises(BudgetExceeded) as token_exc_info:
        model.invoke([HumanMessage(content="hi")], config=token_guard.with_callbacks())
    assert token_exc_info.value.limit == "max_tokens"
    assert "max_llm_calls" not in str(token_exc_info.value)

    cost_guard = BudgetGuard(
        RunBudget(max_cost_usd=0.000001),
        pricing=Pricing(
            fallback=ModelPrice(
                input_per_million=1_000_000, output_per_million=1_000_000
            )
        ),
    )
    with pytest.raises(BudgetExceeded) as cost_exc_info:
        model.invoke(
            [HumanMessage(content="hi")],
            config=cost_guard.with_callbacks({"metadata": {"ls_model_name": "m"}}),
        )
    assert cost_exc_info.value.limit == "max_cost_usd"
    assert cost_exc_info.value.usage.cost_usd > 0


def test_budget_tool_calls_and_time_and_context() -> None:
    @tool
    def echo(text: str) -> str:
        """Echo text."""
        return text

    guard = BudgetGuard(RunBudget(max_tool_calls=1))
    assert echo.invoke({"text": "a"}, config=guard.with_callbacks()) == "a"
    assert guard.usage.tool_calls == 1
    with pytest.raises(BudgetExceeded) as exc_info:
        echo.invoke({"text": "b"}, config=guard.with_callbacks())
    assert exc_info.value.limit == "max_tool_calls"

    now = [0.0]
    timed = BudgetGuard(RunBudget(max_seconds=1.0), clock=lambda: now[0])
    now[0] = 0.5
    timed.check()
    now[0] = 2.0
    with pytest.raises(BudgetExceeded) as time_exc:
        timed.check()
    assert time_exc.value.limit == "max_seconds"
    assert timed.usage.elapsed_seconds == 2.0
    with pytest.raises(BudgetExceeded, match="max_seconds"), timed:
        pass

    ok_guard = BudgetGuard(RunBudget(max_seconds=5.0))
    with ok_guard as active:
        assert active is ok_guard
    assert ok_guard.usage.elapsed_seconds >= 0.0
    ok_guard.reset()
    assert ok_guard.usage.llm_calls == 0

    manager_cfg = ok_guard.with_callbacks()
    assert manager_cfg["callbacks"] == [ok_guard.handler]
    again = ok_guard.with_callbacks(manager_cfg)
    assert again["callbacks"].count(ok_guard.handler) == 1
    from langchain_core.callbacks import BaseCallbackHandler

    other = BaseCallbackHandler()
    combined = ok_guard.with_callbacks({"callbacks": other})
    assert combined["callbacks"] == [other, ok_guard.handler]


def test_chat_assistant_budget_turns_into_error_event() -> None:
    @assistant_state(provenance=False, outbox=False)
    class CalendarState(TypedDict, total=False):
        question: Question
        reply: Answer

    tg = TypedGraph(CalendarState)

    @tg.typed_node
    def slow(question: Question) -> Answer:
        time.sleep(0.03)
        return Answer(text=question.text)

    tg.add_edge(START, "slow").add_edge("slow", END)
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_model=Question,
        output_field="reply",
        budget=RunBudget(max_seconds=0.001),
        session_store=None,
    )
    try:
        event = asyncio.run(assistant.invoke("hi", "tiny"))
        assert event.kind == "error"
        assert "Run budget exceeded" in event.message
    finally:
        assistant.close()
