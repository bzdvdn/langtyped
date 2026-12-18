"""Micro-benchmark: fast_assistant wrapper overhead and checkpoint state size.

Run:  .venv/bin/python benchmarks/benchmark_overhead.py --nodes 50 --iterations 100
"""

from __future__ import annotations

import argparse
import json
import operator
import time
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from fast_assistant import (
    PROVENANCE_CHANNEL,
    bounded_provenance_reducer,
    provenance_reducer,
    typed_node,
)


class Counter(BaseModel):
    n: int


class RawState(TypedDict, total=False):
    counter: int


class RawHistoryState(TypedDict, total=False):
    counter: int
    history: Annotated[list[int], operator.add]


class TypedFullState(TypedDict, total=False):
    counter: Counter
    __fast_assistant_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]


class TypedBoundedState(TypedDict, total=False):
    counter: Counter
    __fast_assistant_provenance__: Annotated[
        list[dict[str, Any]], bounded_provenance_reducer(20)
    ]


def _raw_node() -> Callable[[RawState], dict[str, int]]:
    def node(state: RawState) -> dict[str, int]:
        return {"counter": state["counter"] + 1}

    return node


def _raw_history_node() -> Callable[[RawHistoryState], dict[str, Any]]:
    def node(state: RawHistoryState) -> dict[str, Any]:
        value = state["counter"] + 1
        return {"counter": value, "history": [value]}

    return node


def build_raw_graph(nodes: int, *, with_history: bool = False) -> Any:
    state = RawHistoryState if with_history else RawState
    builder = StateGraph(state)
    for index in range(nodes):
        fn = _raw_history_node() if with_history else _raw_node()
        name = f"raw_{index}"
        builder.add_node(name, fn)
        if index == 0:
            builder.add_edge(START, name)
        else:
            builder.add_edge(f"raw_{index - 1}", name)
    builder.add_edge(f"raw_{nodes - 1}", END)
    return builder.compile()


def build_typed_graph(nodes: int, state: type[Any]) -> Any:
    builder = StateGraph(state)
    for index in range(nodes):
        step = index + 1

        def make_node(increment: int) -> Callable[[Counter], Counter]:
            def node(counter: Counter) -> Counter:
                return Counter(n=counter.n + increment)

            return node

        name = f"typed_{index}"
        builder.add_node(
            name,
            typed_node(
                make_node(step),
                state_schema=state,
                name=name,
            ),
        )
        if index == 0:
            builder.add_edge(START, name)
        else:
            builder.add_edge(f"typed_{index - 1}", name)
    builder.add_edge(f"typed_{nodes - 1}", END)
    return builder.compile()


def time_ms(fn: Callable[[], Any], iterations: int) -> float:
    for _ in range(min(5, iterations)):
        fn()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    return (time.perf_counter() - start) * 1000.0 / iterations


def json_bytes(value: Any) -> int:
    def default(obj: Any) -> Any:
        if isinstance(obj, BaseModel):
            return obj.model_dump(mode="json")
        return str(obj)

    return len(
        json.dumps(value, default=default, separators=(",", ":")).encode("utf-8")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--size-nodes", type=int, default=100)
    args = parser.parse_args()

    raw = build_raw_graph(args.nodes)
    raw_with_history = build_raw_graph(args.nodes, with_history=True)
    typed_full = build_typed_graph(args.nodes, TypedFullState)
    typed_bounded = build_typed_graph(args.nodes, TypedBoundedState)

    raw_ms = time_ms(lambda: raw.invoke({"counter": 0}), args.iterations)
    raw_hist_ms = time_ms(
        lambda: raw_with_history.invoke({"counter": 0, "history": []}),
        args.iterations,
    )
    typed_full_ms = time_ms(
        lambda: typed_full.invoke({"counter": Counter(n=0)}), args.iterations
    )
    typed_bounded_ms = time_ms(
        lambda: typed_bounded.invoke({"counter": Counter(n=0)}), args.iterations
    )

    expected = Counter(n=sum(range(1, args.nodes + 1)))
    assert raw.invoke({"counter": 0})["counter"] == args.nodes
    assert typed_full.invoke({"counter": Counter(n=0)})["counter"] == expected
    assert typed_bounded.invoke({"counter": Counter(n=0)})["counter"] == expected

    print(f"nodes={args.nodes} iterations={args.iterations}")
    print(
        f"raw minimal graph:          {raw_ms:8.3f} ms/run  "
        f"({raw_ms * 1000 / args.nodes:6.1f} us/node)"
    )
    print(
        f"raw graph + list history:   {raw_hist_ms:8.3f} ms/run  "
        f"({raw_hist_ms * 1000 / args.nodes:6.1f} us/node)"
    )
    print(
        f"fast_assistant (full provenance):{typed_full_ms:8.3f} ms/run  "
        f"({typed_full_ms * 1000 / args.nodes:6.1f} us/node)"
    )
    print(
        f"fast_assistant (bounded 20):     {typed_bounded_ms:8.3f} ms/run  "
        f"({typed_bounded_ms * 1000 / args.nodes:6.1f} us/node)"
    )
    print(f"overhead vs raw minimal:    {typed_full_ms / raw_ms:8.2f}x")
    print(f"overhead vs raw list hist:  {typed_full_ms / raw_hist_ms:8.2f}x")

    print()
    size_nodes = args.size_nodes
    raw_small = build_raw_graph(size_nodes)
    raw_hist_small = build_raw_graph(size_nodes, with_history=True)
    typed_small = build_typed_graph(size_nodes, TypedFullState)
    typed_bounded_small = build_typed_graph(size_nodes, TypedBoundedState)

    raw_state = raw_small.invoke({"counter": 0})
    raw_hist_state = raw_hist_small.invoke({"counter": 0, "history": []})
    typed_full_state = typed_small.invoke({"counter": Counter(n=0)})
    typed_bounded_state = typed_bounded_small.invoke({"counter": Counter(n=0)})
    print(f"final JSON state bytes after {size_nodes} nodes:")
    print(f"  raw minimal:               {json_bytes(raw_state):9d}")
    print(f"  raw + list history:        {json_bytes(raw_hist_state):9d}")
    print(f"  fast_assistant full provenance: {json_bytes(typed_full_state):9d}")
    print(f"  fast_assistant bounded (20):    {json_bytes(typed_bounded_state):9d}")
    print(
        "  fast_assistant provenance records: "
        f"full={len(typed_full_state[PROVENANCE_CHANNEL])}, "
        f"bounded={len(typed_bounded_state[PROVENANCE_CHANNEL])}"
    )


if __name__ == "__main__":
    main()
