"""Offline DevOps assistant demo using the transport-independent ChatAssistant.

Run: .venv/bin/python -m examples.devops.demo
"""

from __future__ import annotations

import argparse
import asyncio

from langtyped.chat import ChatEvent

from .assistant import build_components
from .columns import DEVOPS_TRACE_COLUMNS


def _terminal(events: list[ChatEvent]) -> ChatEvent | None:
    for event in reversed(events):
        if event.kind == "reply" or event.kind in {"approval", "question"}:
            return event
    return None


async def _run(
    *,
    offline: bool = True,
    env_file: str | None = None,
    trace_store: str = "devops_traces.db",
) -> None:
    assistant, memory, llm = build_components(
        trace_store, offline=offline, env_file=env_file
    )
    status = llm.status()
    if status["enabled"]:
        print(f"LLM: {status['provider']} / {status['model']}")
    else:
        print("LLM: offline deterministic (no API key configured)")
    scenarios = [
        ("admin1", "pods are crashlooping", [("text", "production")]),
        (
            "admin1",
            "restart api in production CHG-2048",
            [("approved", True, "change approved")],
        ),
        ("admin1", "restart api in production", []),
        ("admin1", "show merge requests in platform/api", []),
        ("admin1", "run playbook deploy.yml on web hosts", []),
        ("admin2", "run playbook deploy.yml on web hosts", []),
    ]
    try:
        for index, (user, prompt, answers) in enumerate(scenarios, start=1):
            print(f"--- scenario {index} ({user}): {prompt}")
            events = [
                event
                async for event in assistant.stream(
                    prompt,
                    session_id=f"demo-{index}",
                    request={"user": user},
                )
            ]
            terminal = _terminal(events)
            for kind, *values in answers:
                if terminal is None or terminal.kind not in {"approval", "question"}:
                    break
                thread_id = str(terminal.data["thread_id"])
                if kind == "text":
                    resumed = [
                        event
                        async for event in assistant.answer(
                            thread_id,
                            text=str(values[0]),
                            request={"user": user},
                        )
                    ]
                else:
                    resumed = [
                        event
                        async for event in assistant.answer(
                            thread_id,
                            approved=bool(values[0]),
                            note=str(values[1]) if len(values) > 1 else "",
                            request={"user": user},
                        )
                    ]
                terminal = _terminal(resumed)
            if terminal is not None and terminal.kind == "reply":
                print(terminal.message)
                print(
                    f"  trace={terminal.data['trace_id']} "
                    f"provenance={terminal.data['provenance_records']}"
                )
            elif terminal is not None:
                print(f"waiting: {terminal.kind}: {terminal.message}")
        print(f"\ntraces recorded: {len(assistant.store.list_traces(limit=100))}")
        print(f"memory entries (admin1): {len(memory.entries('admin1'))}")
        examples = assistant.store.query_traces(limit=2, columns=DEVOPS_TRACE_COLUMNS)[
            "items"
        ]
        print("custom TraceColumn examples:")
        for row in examples:
            print(f"  {row['name']}: {row['fields']}")
        print(
            f"traces saved to {trace_store}; open /traces in the web app "
            "to inspect Tool/LLM spans and TraceColumn fields."
        )
    finally:
        assistant.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline/live DevOps demo")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use DeepSeek/OpenRouter from env or .env when configured",
    )
    parser.add_argument("--env-file", default=None, help="Path to a .env file")
    parser.add_argument(
        "--db",
        default="devops_traces.db",
        help="SQLite trace database shared with the web app (use :memory: for ephemeral)",
    )
    args = parser.parse_args()
    asyncio.run(
        _run(
            offline=not args.live,
            env_file=args.env_file,
            trace_store=args.db,
        )
    )


if __name__ == "__main__":
    main()
