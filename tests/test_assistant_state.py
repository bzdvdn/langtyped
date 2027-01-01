from __future__ import annotations

from typing import (
    Annotated,
    Any,
    NotRequired,
    Required,
    TypedDict,
    get_args,
    get_origin,
    get_type_hints,
)

import pytest
from langgraph.graph import END, START
from pydantic import BaseModel, TypeAdapter
from typing_extensions import is_typeddict

from langtyped import TypedGraph, assistant_state
from langtyped.graph import state_hash, state_provenance
from langtyped.graph.schema import schema_fields
from langtyped.outbox import OUTBOX_CHANNEL, Outbox, outbox_actions
from langtyped.state import (
    PROVENANCE_CHANNEL,
    bounded_provenance_reducer,
    provenance_reducer,
)


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class Step2(BaseModel):
    text: str


class Step3(BaseModel):
    text: str


class Final(BaseModel):
    text: str


def _metadata(annotation: Any) -> Any:
    while get_origin(annotation) in (Required, NotRequired):
        annotation = get_args(annotation)[0]
    return annotation.__metadata__[-1]


def test_assistant_state_decorator_adds_hidden_channels_and_preserves_fields() -> None:
    @assistant_state(provenance_limit=3, outbox=True)
    class SupportState(TypedDict, total=False):
        """Support state docstring."""

        question: Question
        answer: Answer

    assert is_typeddict(SupportState)
    assert SupportState.__name__ == "SupportState"
    assert SupportState.__qualname__.endswith("SupportState")
    assert SupportState.__doc__ == "Support state docstring."
    assert SupportState.__total__ is False
    assert SupportState.__required_keys__ == frozenset()
    assert SupportState.__optional_keys__ == frozenset(
        {"question", "answer", PROVENANCE_CHANNEL, OUTBOX_CHANNEL}
    )
    hints = get_type_hints(SupportState, include_extras=True)
    assert set(hints) == {"question", "answer", PROVENANCE_CHANNEL, OUTBOX_CHANNEL}
    provenance_meta = _metadata(hints[PROVENANCE_CHANNEL])
    assert len(provenance_meta([], [{"id": str(i)} for i in range(5)])) == 3
    outbox_meta = _metadata(hints[OUTBOX_CHANNEL])
    assert outbox_meta is not None
    fields = schema_fields(SupportState)
    assert fields["question"].element_type is Question
    assert fields[PROVENANCE_CHANNEL].collection is True
    assert fields[OUTBOX_CHANNEL].element_type.__name__ == "OutboxAction"
    schema_props = TypeAdapter(SupportState).json_schema()["properties"]
    assert "question" in schema_props and "answer" in schema_props
    assert PROVENANCE_CHANNEL not in schema_props
    assert OUTBOX_CHANNEL not in schema_props


def test_assistant_state_decorator_total_true_required_not_required_and_custom_reducers() -> (
    None
):
    calls: list[tuple[Any, Any]] = []

    def custom_reducer(left: Any, right: Any) -> list[dict[str, Any]]:
        calls.append((left, right))
        return [*(left or []), *(right or [])]

    @assistant_state(provenance_reducer=custom_reducer, outbox=False)
    class StrictState(TypedDict):
        question: Question
        note: NotRequired[str]

    assert StrictState.__total__ is True
    assert StrictState.__required_keys__ == frozenset({"question"})
    assert StrictState.__optional_keys__ == frozenset({"note", PROVENANCE_CHANNEL})
    hints = get_type_hints(StrictState, include_extras=True)
    assert OUTBOX_CHANNEL not in hints
    assert _metadata(hints[PROVENANCE_CHANNEL]) is custom_reducer
    fields = schema_fields(StrictState)
    assert fields["question"].element_type is Question
    assert fields[PROVENANCE_CHANNEL].collection is True
    assert custom_reducer([], [{"id": "a"}]) == [{"id": "a"}]
    assert calls

    @assistant_state(provenance_limit=None, outbox=False)
    class UnboundedState(TypedDict, total=False):
        question: Question

    unbounded = _metadata(
        get_type_hints(UnboundedState, include_extras=True)[PROVENANCE_CHANNEL]
    )
    assert unbounded is provenance_reducer

    @assistant_state(provenance=False, outbox=True)
    class OutboxOnlyState(TypedDict, total=False):
        question: Question

    outbox_only_hints = get_type_hints(OutboxOnlyState, include_extras=True)
    assert PROVENANCE_CHANNEL not in outbox_only_hints
    assert OUTBOX_CHANNEL in outbox_only_hints

    @assistant_state
    class DefaultState(TypedDict, total=False):
        question: Question

    default_hints = get_type_hints(DefaultState, include_extras=True)
    assert PROVENANCE_CHANNEL in default_hints
    assert OUTBOX_CHANNEL in default_hints
    default_reducer = _metadata(default_hints[PROVENANCE_CHANNEL])
    assert len(default_reducer([], [{"id": str(i)} for i in range(105)])) == 100

    class ManualState(TypedDict, total=False):
        __langtyped_provenance__: Annotated[
            list[dict[str, Any]], bounded_provenance_reducer(1)
        ]
        question: Question

    replaced = assistant_state(ManualState, provenance_limit=5)
    replaced_reducer = _metadata(
        get_type_hints(replaced, include_extras=True)[PROVENANCE_CHANNEL]
    )
    assert len(replaced_reducer([], [{"id": str(i)} for i in range(9)])) == 5


def test_assistant_state_integrates_with_typed_graph_provenance_outbox_and_hash() -> (
    None
):
    @assistant_state(provenance_limit=2, outbox=True)
    class TrackedState(TypedDict, total=False):
        start: Question
        step2: Step2
        step3: Step3
        final: Final

    tg = TypedGraph(TrackedState)

    @tg.typed_node
    def one(start: Question, outbox: Outbox) -> Step2:
        outbox.act("notify", key="step:1", payload={"text": start.text})
        return Step2(text=start.text + "-2")

    @tg.typed_node
    def two(step2: Step2) -> Step3:
        return Step3(text=step2.text + "-3")

    @tg.typed_node
    def three(step3: Step3) -> Final:
        return Final(text=step3.text + "-final")

    tg.add_edge(START, "one").add_edge("one", "two").add_edge("two", "three")
    tg.add_edge("three", END)
    compiled = tg.compile()
    assert PROVENANCE_CHANNEL not in compiled.get_input_jsonschema()["properties"]
    assert PROVENANCE_CHANNEL not in compiled.get_output_jsonschema()["properties"]
    assert OUTBOX_CHANNEL not in compiled.get_input_jsonschema()["properties"]
    assert OUTBOX_CHANNEL not in compiled.get_output_jsonschema()["properties"]
    state = compiled.invoke({"start": {"text": "q"}})
    assert state["final"] == Final(text="q-2-3-final")
    records = state[PROVENANCE_CHANNEL]
    assert len(records) == 2  # bounded_provenance_reducer(2) kept the last two
    assert records[-1]["node"] == "three"
    actions = outbox_actions(state)
    assert len(actions) == 1
    assert actions[0].kind == "notify"
    assert state_provenance(state, TrackedState, Final).target.channel == "final"
    first_hash = state_hash(state, TrackedState)
    assert first_hash == state_hash(state, TrackedState)
    assert state_hash(state, TrackedState, include_provenance=True) != first_hash
    assert (
        state_hash(state, TrackedState, include_provenance=True, include_outbox=True)
        != first_hash
    )


def test_assistant_state_decorator_validation_errors() -> None:
    with pytest.raises(TypeError, match="TypedDict"):

        @assistant_state
        class NotTypedDict:  # type: ignore[misc]
            x: int

    with pytest.raises(
        ValueError, match="either provenance_limit or provenance_reducer"
    ):
        assistant_state(provenance_limit=10, provenance_reducer=provenance_reducer)

    for bad_limit in (0, -1, True, "10"):
        with pytest.raises(ValueError, match="positive integer"):
            assistant_state(provenance_limit=bad_limit)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="callable"):
        assistant_state(provenance_reducer="nope")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="TypedDict"):
        assistant_state(object)  # type: ignore[arg-type]
