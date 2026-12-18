"""Evals and CI gate over an existing LangGraph graph with typed_node.

Run:
    .venv/bin/python examples/eval_gate.py
    .venv/bin/python -m fast_assistant.evals run examples/eval_config.json
    .venv/bin/python -m fast_assistant.evals gate eval_report.json --min-pass-rate 1
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from fast_assistant import (
    Gate,
    check_gate,
    evaluate_graph,
    exact_match,
    load_cases,
    typed_node,
)


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class State(TypedDict, total=False):
    question: Question
    answer: Answer


@typed_node(state_schema=State)
def answer(question: Question) -> Answer:
    return Answer(text="A:" + question.text)


builder = StateGraph(State)
builder.add_node("answer", answer)
builder.add_edge(START, "answer")
builder.add_edge("answer", END)
graph = builder.compile()

CASES_PATH = Path(__file__).with_name("eval_gate_cases.json")
CASES = load_cases(CASES_PATH)

if __name__ == "__main__":
    report = evaluate_graph(
        graph,
        CASES,
        extract="answer",
        metrics={"exact_match": exact_match()},
    )
    report.save("eval_report.json")
    gate = check_gate(
        report,
        Gate(
            min_pass_rate=1.0,
            min_scores={"exact_match": 1.0},
            max_errors=0,
        ),
    )
    print(
        f"{report.passed}/{report.total} passed, exact_match="
        f"{report.metric_score('exact_match'):.2f}, gate="
        f"{'PASS' if gate.passed else 'FAIL'}"
    )
    gate.assert_passed()
    print("saved eval_report.json")
