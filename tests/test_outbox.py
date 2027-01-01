from __future__ import annotations

import asyncio
import warnings
from typing import Annotated, Any, Literal, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from langtyped import typed_node
from langtyped.errors import ContractError
from langtyped.graph import audit_hash, state_hash, verify_state_hash
from langtyped.outbox import (
    OUTBOX_CHANNEL,
    Outbox,
    OutboxAction,
    OutboxCompactionReport,
    OutboxDrainReport,
    acompact_outbox,
    bounded_outbox_reducer,
    compact_outbox,
    compact_outbox_actions,
    drain_outbox,
    drain_outbox_sync,
    outbox_actions,
    outbox_reducer,
    pending_outbox,
    retry_failed,
)
from langtyped.replay import checkpoint_history, state_at_checkpoint, verify_run


class Receipt(BaseModel):
    order_id: str


class Decision(BaseModel):
    approved: bool


class OutboxState(TypedDict, total=False):
    order_id: str
    receipt: Receipt
    decision: Decision
    __langtyped_outbox__: Annotated[list[OutboxAction], outbox_reducer]


def _config(thread_id: str = "outbox-thread") -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _invoke_with_warnings(graph: Any, payload: Any, config: dict[str, Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return graph.invoke(payload, config)


def _get_state_with_warnings(graph: Any, config: dict[str, Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return graph.get_state(config)


def test_outbox_action_ids_payload_and_reducer_transitions() -> None:
    first = OutboxAction.create(
        "notify",
        "notify:42",
        payload={"to": "a@example.com", "order": 42},
    )
    second = OutboxAction.create(
        "notify",
        "notify:42",
        payload={"order": 42, "to": "a@example.com"},
    )
    other_kind = OutboxAction.create("refund", "notify:42")
    other_key = OutboxAction.create("notify", "notify:43")
    assert first.id == second.id
    assert first.id.startswith("outbox:")
    assert len({first.id, other_kind.id, other_key.id}) == 3
    assert first.status == "pending"
    assert first.attempts == 0
    assert first.error is None
    explicit = OutboxAction.create("notify", "k", id="custom-id")
    assert explicit.id == "custom-id"

    with pytest.raises(ValueError, match="kind"):
        OutboxAction.create("", "k")
    with pytest.raises(ValueError, match="key"):
        OutboxAction.create("k", " ")

    collector = Outbox()
    a1 = collector.act("notify", "k:1", payload={"x": 1})
    a2 = collector.act("notify", "k:1", payload={"x": 999})
    b1 = collector.act("notify", "k:2")
    assert a1 == a2
    assert len(collector) == 2
    assert [action.id for action in collector.pending()] == [a1.id, b1.id]
    raw_dict = {"id": "raw", "kind": "x", "key": "k:x", "payload": {"a": 1}}
    enqueued = collector.enqueue(raw_dict)
    assert isinstance(enqueued, OutboxAction)
    assert len(collector.actions) == 3

    # Duplicates inside one side collapse too.
    merged = outbox_reducer([first, first], [second])
    assert [action.id for action in merged] == [first.id]

    dispatched = first.model_copy(
        update={"status": "dispatched", "attempts": 1, "error": None}
    )
    # A re-emitted pending intent cannot undo dispatched.
    assert outbox_reducer([dispatched], [first])[0].status == "dispatched"

    failed = first.model_copy(
        update={"status": "failed", "attempts": 1, "error": "RuntimeError: down"}
    )
    # A node re-emission has attempts=0 and must preserve the failure.
    preserved = outbox_reducer([failed], [first])[0]
    assert preserved.status == "failed"
    assert preserved.error == "RuntimeError: down"
    # E explicit retry preserves attempts, so it resets failed -> pending.
    retry = failed.model_copy(update={"status": "pending", "error": None})
    reset = outbox_reducer([failed], [retry])[0]
    assert reset.status == "pending"
    assert reset.attempts == 1
    assert reset.error is None
    # Reducer accepts raw mapping values (e.g. hand-built initial state).
    raw_pending = {
        "id": "raw-pending",
        "kind": "x",
        "key": "k:raw",
        "payload": {},
    }
    coerced = outbox_reducer(None, [raw_pending])
    assert isinstance(coerced[0], OutboxAction)


def test_typed_node_commits_pending_action_and_drain_sends_once() -> None:
    sent: list[tuple[str, str, Any]] = []

    def process(order_id: str, outbox: Outbox) -> Receipt:
        outbox.act(
            "notify",
            key=f"notify:{order_id}",
            payload={"order_id": order_id, "to": "customer@example.com"},
        )
        return Receipt(order_id=order_id)

    builder = StateGraph(OutboxState)
    builder.add_node("process", typed_node(process, state_schema=OutboxState))
    builder.add_edge(START, "process")
    builder.add_edge("process", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = _config()

    state = _invoke_with_warnings(graph, {"order_id": "42"}, config)
    assert state["receipt"] == Receipt(order_id="42")
    actions = outbox_actions(state)
    assert len(actions) == 1
    action = actions[0]
    assert action.kind == "notify"
    assert action.key == "notify:42"
    assert action.status == "pending"
    assert action.payload == {"order_id": "42", "to": "customer@example.com"}
    assert sent == []
    assert [item.id for item in pending_outbox(state)] == [action.id]

    def dispatcher(item: OutboxAction) -> None:
        if item.key not in [existing[1] for existing in sent]:
            sent.append((item.kind, item.key, item.payload))

    report = drain_outbox_sync(graph, config, dispatcher)
    assert isinstance(report, OutboxDrainReport)
    assert report.ok is True
    assert report.dispatched == (action.id,)
    assert report.failed == ()
    assert report.remaining == ()
    assert sent == [
        (
            "notify",
            "notify:42",
            {"order_id": "42", "to": "customer@example.com"},
        )
    ]

    after = _get_state_with_warnings(graph, config).values
    assert outbox_actions(after)[0].status == "dispatched"
    assert outbox_actions(after)[0].attempts == 1
    assert outbox_actions(after)[0].error is None
    assert pending_outbox(after) == []

    second = drain_outbox_sync(graph, config, dispatcher)
    assert second.dispatched == ()
    assert len(sent) == 1
    assert state_hash(state, OutboxState) == state_hash(state, OutboxState)
    assert verify_state_hash(state, OutboxState, state_hash(state, OutboxState))


def test_parallel_producers_dedupe_and_reemission_does_not_resend() -> None:
    def producer_a(order_id: str, outbox: Outbox) -> None:
        outbox.act("notify", key=f"notify:{order_id}", payload={"order": order_id})

    def producer_b(order_id: str, outbox: Outbox) -> None:
        outbox.act("notify", key=f"notify:{order_id}", payload={"order": order_id})

    builder = StateGraph(OutboxState)
    builder.add_node("a", typed_node(producer_a, state_schema=OutboxState))
    builder.add_node("b", typed_node(producer_b, state_schema=OutboxState))
    builder.add_edge(START, "a")
    builder.add_edge(START, "b")
    builder.add_edge("a", END)
    builder.add_edge("b", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = _config("parallel")

    state = _invoke_with_warnings(graph, {"order_id": "7"}, config)
    actions = outbox_actions(state)
    assert len(actions) == 1
    assert actions[0].status == "pending"

    sent: list[str] = []
    report = drain_outbox_sync(graph, config, lambda item: sent.append(item.key))
    assert report.dispatched == (actions[0].id,)
    assert sent == ["notify:7"]

    # Re-running the same derivation re-emits pending; dispatched bookkeeping wins.
    re_run = _invoke_with_warnings(graph, {"order_id": "7"}, config)
    assert outbox_actions(re_run)[0].status == "dispatched"
    again = drain_outbox_sync(graph, config, lambda item: sent.append(item.key))
    assert again.dispatched == ()
    assert sent == ["notify:7"]


def test_command_passthrough_commits_outbox_and_interrupt_discards_it() -> None:
    def route(order_id: str, outbox: Outbox) -> Command[Literal["confirm"]]:
        outbox.act("notify", key=f"route:{order_id}", payload={"order": order_id})
        return Command(
            goto="confirm",
            update={"receipt": Receipt(order_id=order_id)},
        )

    def confirm(receipt: Receipt) -> Receipt:
        return Receipt(order_id="confirmed:" + receipt.order_id)

    builder = StateGraph(OutboxState)
    builder.add_node("route", typed_node(route, state_schema=OutboxState))
    builder.add_node("confirm", typed_node(confirm, state_schema=OutboxState))
    builder.add_edge(START, "route")
    builder.add_edge("confirm", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    state = _invoke_with_warnings(graph, {"order_id": "1"}, _config("cmd"))
    assert state["receipt"] == Receipt(order_id="confirmed:1")
    assert [action.key for action in outbox_actions(state)] == ["route:1"]

    def ask_approval(order_id: str, outbox: Outbox) -> Decision:
        outbox.act("notify", key=f"approval:{order_id}")
        answer = interrupt({"question": f"approve {order_id}?"})
        return Decision(approved=bool(answer))

    builder2 = StateGraph(OutboxState)
    builder2.add_node("approval", typed_node(ask_approval, state_schema=OutboxState))
    builder2.add_edge(START, "approval")
    builder2.add_edge("approval", END)
    graph2 = builder2.compile(checkpointer=InMemorySaver())
    config2 = _config("interrupt")
    interrupted = _invoke_with_warnings(graph2, {"order_id": "2"}, config2)
    assert interrupted["__interrupt__"]
    assert outbox_actions(interrupted) == []

    resumed = _invoke_with_warnings(graph2, Command(resume=True), config2)
    assert resumed["decision"] == Decision(approved=True)
    assert [action.key for action in pending_outbox(resumed)] == ["approval:2"]


def test_node_exception_discards_collected_actions() -> None:
    def explode(order_id: str, outbox: Outbox) -> Receipt:
        outbox.act("notify", key=f"explode:{order_id}")
        raise RuntimeError("boom")

    builder = StateGraph(OutboxState)
    builder.add_node("explode", typed_node(explode, state_schema=OutboxState))
    builder.add_edge(START, "explode")
    builder.add_edge("explode", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = _config("explode")
    with pytest.raises(RuntimeError, match="boom"):
        _invoke_with_warnings(graph, {"order_id": "3"}, config)
    snapshot = _get_state_with_warnings(graph, config)
    assert outbox_actions(snapshot.values) == []


def test_async_outbox_drain_supports_async_and_sync_dispatchers() -> None:
    async def process(order_id: str, outbox: Outbox) -> Receipt:
        outbox.act("notify", key=f"async:{order_id}", payload={"order": order_id})
        return Receipt(order_id=order_id)

    builder = StateGraph(OutboxState)
    builder.add_node("process", typed_node(process, state_schema=OutboxState))
    builder.add_edge(START, "process")
    builder.add_edge("process", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = _config("async")

    async def scenario() -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = await graph.ainvoke({"order_id": "9"}, config)
        action_id = outbox_actions(state)[0].id
        sent: list[str] = []

        async def async_dispatcher(item: OutboxAction) -> None:
            await asyncio.sleep(0)
            sent.append(item.key)

        report = await drain_outbox(graph, config, async_dispatcher)
        assert report.dispatched == (action_id,)
        assert sent == ["async:9"]

        # Sync dispatcher also works with the async drain.
        async def second_scenario() -> None:
            builder2 = StateGraph(OutboxState)
            builder2.add_node("process", typed_node(process, state_schema=OutboxState))
            builder2.add_edge(START, "process")
            builder2.add_edge("process", END)
            graph2 = builder2.compile(checkpointer=InMemorySaver())
            config2 = _config("async-sync")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                await graph2.ainvoke({"order_id": "10"}, config2)
            report2 = await drain_outbox(
                graph2, config2, lambda item: sent.append("sync:" + item.key)
            )
            assert report2.dispatched
            assert sent[-1] == "sync:async:10"

        await second_scenario()

    asyncio.run(scenario())

    # Sync drain accepts an async dispatcher when no event loop is active.
    async def second_async_dispatcher(item: OutboxAction) -> None:
        await asyncio.sleep(0)

    def sync_process(order_id: str, outbox: Outbox) -> Receipt:
        outbox.act("notify", key=f"sync-await:{order_id}")
        return Receipt(order_id=order_id)

    builder3 = StateGraph(OutboxState)
    builder3.add_node("process", typed_node(sync_process, state_schema=OutboxState))
    builder3.add_edge(START, "process")
    builder3.add_edge("process", END)
    graph3 = builder3.compile(checkpointer=InMemorySaver())
    config3 = _config("sync-await")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph3.invoke({"order_id": "11"}, config3)
    report3 = drain_outbox_sync(graph3, config3, second_async_dispatcher)
    assert len(report3.dispatched) == 1


def test_failure_is_recorded_fail_loud_and_retry_delivers_remaining() -> None:
    def process(order_id: str, outbox: Outbox) -> Receipt:
        outbox.act("first", key=f"first:{order_id}")
        outbox.act("second", key=f"second:{order_id}")
        return Receipt(order_id=order_id)

    builder = StateGraph(OutboxState)
    builder.add_node("process", typed_node(process, state_schema=OutboxState))
    builder.add_edge(START, "process")
    builder.add_edge("process", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = _config("fail")
    _invoke_with_warnings(graph, {"order_id": "5"}, config)

    seen_errors: list[tuple[str, BaseException]] = []

    def broken(item: OutboxAction) -> None:
        raise RuntimeError("smtp unavailable")

    with pytest.raises(RuntimeError, match="smtp unavailable"):
        drain_outbox_sync(
            graph,
            config,
            broken,
            on_error=lambda action, exc: seen_errors.append((action.id, exc)),
        )
    actions = outbox_actions(_get_state_with_warnings(graph, config).values)
    first, second = actions
    assert first.status == "failed"
    assert first.attempts == 1
    assert first.error == "RuntimeError: smtp unavailable"
    assert second.status == "pending"
    assert seen_errors and seen_errors[0][0] == first.id

    retried = retry_failed(graph, config)
    assert retried == (first.id,)
    after_retry = outbox_actions(_get_state_with_warnings(graph, config).values)
    assert after_retry[0].status == "pending"
    assert after_retry[0].attempts == 1
    assert after_retry[0].error is None
    assert retry_failed(graph, config) == ()

    sent: list[str] = []
    report = drain_outbox_sync(graph, config, lambda item: sent.append(item.key))
    assert report.dispatched == (first.id, second.id)
    assert sent == ["first:5", "second:5"]
    final_actions = outbox_actions(_get_state_with_warnings(graph, config).values)
    assert [item.status for item in final_actions] == ["dispatched", "dispatched"]
    assert [item.attempts for item in final_actions] == [2, 1]


def test_async_failure_can_be_retried_with_aretry_failed() -> None:
    def process(order_id: str, outbox: Outbox) -> Receipt:
        outbox.act("notify", key=f"retry:{order_id}")
        return Receipt(order_id=order_id)

    builder = StateGraph(OutboxState)
    builder.add_node("process", typed_node(process, state_schema=OutboxState))
    builder.add_edge(START, "process")
    builder.add_edge("process", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = _config("async-retry")
    _invoke_with_warnings(graph, {"order_id": "6"}, config)

    async def scenario() -> None:
        from langtyped.outbox import aretry_failed

        async def broken(item: OutboxAction) -> None:
            raise ValueError("nope")

        with pytest.raises(ValueError, match="nope"):
            await drain_outbox(graph, config, broken)
        assert len(await aretry_failed(graph, config)) == 1
        sent: list[str] = []

        async def good(item: OutboxAction) -> None:
            sent.append(item.key)

        report = await drain_outbox(graph, config, good)
        assert len(report.dispatched) == 1
        assert sent == ["retry:6"]

    asyncio.run(scenario())


def test_checkpoint_reads_and_verify_run_never_dispatch() -> None:
    def process(order_id: str, outbox: Outbox) -> Receipt:
        outbox.act("notify", key=f"notify:{order_id}", payload={"order": order_id})
        return Receipt(order_id=order_id)

    builder = StateGraph(OutboxState)
    builder.add_node("process", typed_node(process, state_schema=OutboxState))
    builder.add_edge(START, "process")
    builder.add_edge("process", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = _config("history")
    _invoke_with_warnings(graph, {"order_id": "12"}, config)

    sent: list[str] = []
    views = checkpoint_history(graph, config, state_schema=OutboxState)
    assert views
    pending_view = next(view for view in views if pending_outbox(view.values))
    reconstructed = state_at_checkpoint(
        graph, config, pending_view.checkpoint_id, state_schema=OutboxState
    )
    assert reconstructed is not None
    assert [action.key for action in pending_outbox(reconstructed.values)] == [
        "notify:12"
    ]
    assert sent == []

    no_checkpoint_builder = StateGraph(OutboxState)
    no_checkpoint_builder.add_node(
        "process", typed_node(process, state_schema=OutboxState)
    )
    no_checkpoint_builder.add_edge(START, "process")
    no_checkpoint_builder.add_edge("process", END)
    plain = no_checkpoint_builder.compile()
    report = verify_run(
        lambda: plain.invoke({"order_id": "12"}),
        state_schema=OutboxState,
        repeat=2,
    )
    assert report.ok is True
    assert sent == []

    drained = drain_outbox_sync(graph, config, lambda item: sent.append(item.key))
    assert drained.dispatched
    assert sent == ["notify:12"]
    old_read = state_at_checkpoint(
        graph, config, pending_view.checkpoint_id, state_schema=OutboxState
    )
    assert old_read is not None
    assert pending_outbox(old_read.values)
    assert sent == ["notify:12"]


def test_outbox_state_hash_normalizes_action_order() -> None:
    a = OutboxAction.create("notify", "k:1", payload={"x": 1})
    b = OutboxAction.create("notify", "k:2", payload={"x": 2})
    state_a: OutboxState = {"order_id": "1", OUTBOX_CHANNEL: [a, b]}
    state_b: OutboxState = {"order_id": "1", OUTBOX_CHANNEL: [b, a]}
    assert audit_hash(state_a, OutboxState) == audit_hash(state_b, OutboxState)
    changed: OutboxState = {
        "order_id": "1",
        OUTBOX_CHANNEL: [a, b.model_copy(update={"status": "dispatched"})],
    }
    assert audit_hash(changed, OutboxState) != audit_hash(state_a, OutboxState)
    # Business state hash ignores outbox bookkeeping by default.
    assert state_hash(changed, OutboxState) == state_hash(state_a, OutboxState)
    assert state_hash(changed, OutboxState, include_outbox=True) != state_hash(
        state_a, OutboxState, include_outbox=True
    )


def test_outbox_requires_list_channel_and_send_cannot_commit_actions() -> None:
    def process(order_id: str, outbox: Outbox) -> Receipt:
        outbox.act("notify", key=f"k:{order_id}")
        return Receipt(order_id=order_id)

    class NoOutboxState(TypedDict, total=False):
        order_id: str
        receipt: Receipt

    with pytest.raises(ContractError, match="__langtyped_outbox__"):
        typed_node(process, state_schema=NoOutboxState)

    class BadOutboxState(TypedDict, total=False):
        order_id: str
        receipt: Receipt
        __langtyped_outbox__: OutboxAction

    with pytest.raises(ContractError, match="must be a list"):
        typed_node(process, state_schema=BadOutboxState)

    class NoReducerOutboxState(TypedDict, total=False):
        order_id: str
        receipt: Receipt
        __langtyped_outbox__: list[OutboxAction]

    with pytest.raises(ContractError, match="reducer"):
        typed_node(process, state_schema=NoReducerOutboxState)

    from langgraph.types import Send

    def fan(order_id: str, outbox: Outbox) -> Command[Any] | Send:
        outbox.act("notify", key=f"fan:{order_id}")
        return Send("process", {"order_id": order_id})

    builder = StateGraph(OutboxState)
    builder.add_node("fan", typed_node(fan, state_schema=OutboxState))
    builder.add_node("process", typed_node(process, state_schema=OutboxState))
    builder.add_edge(START, "fan")
    builder.add_edge("process", END)
    graph = builder.compile()
    with pytest.raises(RuntimeError, match="Send"):
        graph.invoke({"order_id": "8"})


def test_bounded_outbox_reducer_keeps_pending_and_recent_dispatched() -> None:
    pending = OutboxAction.create("notify", "pending")
    failed = OutboxAction.create("notify", "failed").model_copy(
        update={"status": "failed", "attempts": 1, "error": "RuntimeError: x"}
    )
    dispatched = [
        OutboxAction.create("notify", f"sent:{i}", payload={"i": i}).model_copy(
            update={"status": "dispatched", "attempts": 1}
        )
        for i in range(4)
    ]
    actions = [
        dispatched[0],
        pending,
        dispatched[1],
        failed,
        dispatched[2],
        dispatched[3],
    ]
    compacted = compact_outbox_actions(actions, keep_dispatched=2)
    assert [action.key for action in compacted] == [
        "pending",
        "failed",
        "sent:2",
        "sent:3",
    ]
    assert compacted[1].status == "failed"
    assert compacted[1].payload == {}
    assert compacted[2].payload == {}
    assert compacted[3].payload == {}
    # keep_dispatched=0 drops all dispatched tombstones but keeps pending/failed.
    assert [a.key for a in compact_outbox_actions(actions, keep_dispatched=0)] == [
        "pending",
        "failed",
    ]
    with pytest.raises(ValueError, match="keep_dispatched"):
        compact_outbox_actions(actions, keep_dispatched=-1)
    with pytest.raises(TypeError, match="keep_dispatched"):
        compact_outbox_actions(actions, keep_dispatched=True)  # type: ignore[arg-type]

    reducer = bounded_outbox_reducer(1)
    merged = reducer(actions, [pending])
    dispatched_left = [a for a in merged if a.status == "dispatched"]
    assert len(dispatched_left) == 1
    assert dispatched_left[0].key == "sent:3"
    assert dispatched_left[0].payload == {}
    assert [a.key for a in merged if a.status != "dispatched"] == [
        "pending",
        "failed",
    ]


def test_compact_outbox_graph_rewrites_state_and_payloads() -> None:
    def process(order_id: str, outbox: Outbox) -> Receipt:
        outbox.act("notify", key=f"a:{order_id}", payload={"big": "x" * 100})
        outbox.act("notify", key=f"b:{order_id}", payload={"big": "y" * 100})
        return Receipt(order_id=order_id)

    builder = StateGraph(OutboxState)
    builder.add_node("process", typed_node(process, state_schema=OutboxState))
    builder.add_edge(START, "process")
    builder.add_edge("process", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = _config("compact")
    _invoke_with_warnings(graph, {"order_id": "1"}, config)
    drain_outbox_sync(graph, config, lambda action: None)
    before = outbox_actions(_get_state_with_warnings(graph, config).values)
    assert len(before) == 2
    assert all(action.status == "dispatched" for action in before)
    assert all(action.payload for action in before)

    report = compact_outbox(graph, config, keep_dispatched=1)
    assert isinstance(report, OutboxCompactionReport)
    assert report.before == 2 and report.after == 1 and report.updated is True
    after = outbox_actions(_get_state_with_warnings(graph, config).values)
    assert len(after) == 1
    assert after[0].key == "b:1"
    assert after[0].payload == {}
    second = compact_outbox(graph, config, keep_dispatched=1)
    assert second.updated is False


def test_assistant_state_outbox_limit_and_async_compaction() -> None:
    from langtyped import assistant_state

    @assistant_state(provenance=False, outbox=True, outbox_limit=1)
    class AutoBoundedState(TypedDict, total=False):
        n: int
        receipt: Receipt

    def first(n: int, outbox: Outbox) -> Receipt:
        outbox.act("notify", key="first", payload={"x": 1})
        return Receipt(order_id="1")

    def second(receipt: Receipt, outbox: Outbox) -> Receipt:
        outbox.act("notify", key="second", payload={"x": 2})
        return Receipt(order_id="2")

    builder = StateGraph(AutoBoundedState)
    builder.add_node("first", typed_node(first, state_schema=AutoBoundedState))
    builder.add_node("second", typed_node(second, state_schema=AutoBoundedState))
    builder.add_edge(START, "first").add_edge("first", "second").add_edge("second", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = _config("auto-bounded")
    _invoke_with_warnings(graph, {"n": 1}, config)
    before = outbox_actions(_get_state_with_warnings(graph, config).values)
    assert len(before) == 2
    assert all(action.status == "pending" for action in before)

    drain_outbox_sync(graph, config, lambda action: None)
    after = outbox_actions(_get_state_with_warnings(graph, config).values)
    assert len(after) == 1
    assert after[0].key == "second"
    assert after[0].status == "dispatched"
    assert after[0].payload == {}

    async def scenario() -> None:
        report = await acompact_outbox(graph, config, keep_dispatched=0)
        assert report.before == 1 and report.after == 0 and report.updated is True
        assert outbox_actions(_get_state_with_warnings(graph, config).values) == []

    asyncio.run(scenario())
