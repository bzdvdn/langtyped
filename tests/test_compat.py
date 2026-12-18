from __future__ import annotations

import asyncio
import operator
from typing import Annotated, Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from fast_assistant import (
    PROVENANCE_CHANNEL,
    Channel,
    ContractError,
    MissingInputError,
    provenance_reducer,
    typed_node,
)


class Question(BaseModel):
    text: str


class Evidence(BaseModel):
    source: str
    text: str


class Answer(BaseModel):
    text: str


class FakeLLM:
    def complete(self, prompt: str) -> str:
        return "LLM:" + prompt


class ExistingState(TypedDict, total=False):
    question: Question
    evidence: Annotated[list[Evidence], operator.add]
    answer: Answer
    count: int
    __fast_assistant_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]


def test_typed_node_wraps_one_node_in_existing_state_graph() -> None:
    llm = FakeLLM()

    def bump(question: Question) -> int:
        return 42

    def retrieve(question: Question, llm: FakeLLM, count: int) -> Evidence:
        assert isinstance(count, int)
        return Evidence(source="store", text=llm.complete(question.text))

    def answer(evidence: list[Evidence]) -> Answer:
        return Answer(text=evidence[-1].text)

    builder = StateGraph(ExistingState)
    builder.add_node("bump", typed_node(bump, state_schema=ExistingState))
    builder.add_node(
        "retrieve",
        typed_node(retrieve, state_schema=ExistingState, resources={FakeLLM: llm}),
    )
    builder.add_node("answer", typed_node(answer, state_schema=ExistingState))
    builder.add_edge(START, "bump")
    builder.add_edge("bump", "retrieve")
    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", END)

    graph = builder.compile()
    state = graph.invoke({"question": Question(text="why")})
    assert state["count"] == 42
    assert state["evidence"] == [Evidence(source="store", text="LLM:why")]
    assert state["answer"] == Answer(text="LLM:why")

    records = state[PROVENANCE_CHANNEL]
    assert [record["node"] for record in records] == [
        "bump",
        "retrieve",
        "answer",
    ]
    assert records[1]["outputs"][0]["channel"] == "evidence"
    assert records[2]["inputs"][0]["channel"] == "evidence"


def test_typed_node_decorator_and_async_node() -> None:
    class AsyncState(TypedDict, total=False):
        question: Question
        answer: Answer

    @typed_node(state_schema=AsyncState, resources={FakeLLM: FakeLLM()})
    async def answer(question: Question, llm: FakeLLM) -> Answer:
        return Answer(text=llm.complete(question.text))

    builder = StateGraph(AsyncState)
    builder.add_node("answer", answer)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    graph = builder.compile()

    state = asyncio.run(graph.ainvoke({"question": Question(text="go")}))
    assert state["answer"] == Answer(text="LLM:go")


def test_param_name_disambiguates_same_type_fields() -> None:
    class TwoEvidence(TypedDict, total=False):
        left: Evidence
        right: Evidence
        answer: Answer

    def merge(left: Evidence, right: Evidence) -> Answer:
        return Answer(text=f"{left.text}+{right.text}")

    builder = StateGraph(TwoEvidence)
    builder.add_node("merge", typed_node(merge, state_schema=TwoEvidence))
    builder.add_edge(START, "merge")
    builder.add_edge("merge", END)
    graph = builder.compile()

    state = graph.invoke(
        {
            "left": Evidence(source="a", text="L"),
            "right": Evidence(source="b", text="R"),
        }
    )
    assert state["answer"] == Answer(text="L+R")


def test_return_channel_marker_targets_specific_same_type_field() -> None:
    class TwoAnswers(TypedDict, total=False):
        question: Question
        draft: Answer
        final: Answer

    def answer(question: Question) -> Annotated[Answer, Channel("final")]:
        return Answer(text=question.text)

    builder = StateGraph(TwoAnswers)
    builder.add_node("answer", typed_node(answer, state_schema=TwoAnswers))
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    graph = builder.compile()

    state = graph.invoke({"question": Question(text="final")})
    assert state["final"] == Answer(text="final")
    assert "draft" not in state


def test_ambiguous_return_type_requires_channel_marker() -> None:
    class TwoAnswers(TypedDict, total=False):
        question: Question
        draft: Answer
        final: Answer

    def answer(question: Question) -> Answer:
        return Answer(text=question.text)

    with pytest.raises(ContractError) as error:
        typed_node(answer, state_schema=TwoAnswers)
    message = str(error.value)
    assert "several state fields match type" in message
    assert "Channel('field_name')" in message


def test_list_output_to_single_field_is_rejected() -> None:
    class SingleState(TypedDict, total=False):
        question: Question
        answer: Answer

    def answer(question: Question) -> list[Answer]:
        return [Answer(text=question.text)]

    with pytest.raises(ContractError) as error:
        typed_node(answer, state_schema=SingleState)
    assert "returns a list" in str(error.value)
    assert "single value" in str(error.value)


def test_missing_field_and_missing_resource_are_rejected() -> None:
    class OnlyQuestion(TypedDict, total=False):
        question: Question

    def answer(question: Question) -> Answer:
        return Answer(text=question.text)

    with pytest.raises(ContractError, match="state schema has no field of this type"):
        typed_node(answer, state_schema=OnlyQuestion)

    class NeedsLLM(TypedDict, total=False):
        question: Question
        answer: Answer

    def ask_llm(question: Question, llm: FakeLLM) -> Answer:
        return Answer(text=llm.complete(question.text))

    with pytest.raises(ContractError, match="requires resource"):
        typed_node(ask_llm, state_schema=NeedsLLM)


def test_typed_node_provenance_including_command_update() -> None:
    from typing import Literal

    from langgraph.types import Command

    class CommandState(TypedDict, total=False):
        question: Question
        answer: Answer
        __fast_assistant_provenance__: Annotated[
            list[dict[str, Any]], provenance_reducer
        ]

    def route(question: Question) -> Command[Literal["reply"]]:
        return Command(
            goto="reply",
            update={"answer": Answer(text="routed:" + question.text)},
        )

    def reply(answer: Answer) -> Answer:
        return Answer(text="reply:" + answer.text)

    builder = StateGraph(CommandState)
    builder.add_node("route", typed_node(route, state_schema=CommandState))
    builder.add_node("reply", typed_node(reply, state_schema=CommandState))
    builder.add_edge(START, "route")
    builder.add_edge("reply", END)
    graph = builder.compile()
    state = graph.invoke({"question": Question(text="q")})
    assert state["answer"] == Answer(text="reply:routed:q")
    records = state[PROVENANCE_CHANNEL]
    route_record = next(record for record in records if record["node"] == "route")
    assert route_record["outputs"][0]["channel"] == "answer"
    assert record_has_output(route_record)


def record_has_output(record: dict[str, Any]) -> bool:
    return len(record.get("outputs", [])) == 1


def test_missing_input_in_state_field_raises_clear_error() -> None:
    class EmptyState(TypedDict, total=False):
        question: Question
        answer: Answer

    def answer(question: Question) -> Answer:
        return Answer(text=question.text)

    builder = StateGraph(EmptyState)
    builder.add_node("answer", typed_node(answer, state_schema=EmptyState))
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    with pytest.raises(MissingInputError, match="state field 'question'"):
        builder.compile().invoke({})
