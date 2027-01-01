"""Offline CLI walkthrough for Northstar Support (also seeds traces)."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping
from typing import Any

from langtyped import ChatEvent

from .assistant import build_components
from .columns import SUPPORT_TRACE_COLUMNS


def _terminal(events: list[ChatEvent]) -> ChatEvent | None:
    for event in reversed(events):
        if event.kind == "reply" or event.kind in {"approval", "question"}:
            return event
    return None


def _reply_from_event(event: ChatEvent) -> dict[str, Any]:
    payload = event.data.get("reply")
    return dict(payload) if isinstance(payload, Mapping) else {}


async def _run_demo(trace_store: str = ":memory:") -> dict[str, Any]:
    comps = build_components(trace_store=trace_store, offline=True)
    assistant = comps.assistant
    results: dict[str, Any] = {}
    try:
        scenarios: list[tuple[str, str, list[tuple[str, Any]]]] = [
            ("auto", "Where is my refund for ORD-1042?", []),
            (
                "decline",
                "Can I refund ORD-2087?",
                [("decision", (False, "outside promo"))],
            ),
            (
                "approve",
                "Can I refund ORD-2087?",
                [("decision", (True, "good will"))],
            ),
            (
                "duplicate",
                "I still need the refund for ORD-2087",
                [("decision", (True, "second approval"))],
            ),
            ("window", "Refund ORD-3301 please", []),
            ("transit", "Status of ORD-4410?", []),
            ("unknown", "Refund ORD-9999", []),
        ]
        for name, prompt, answers in scenarios:
            session_id = f"demo-{name}"
            print(f"--- {name}: {prompt}")
            events = [
                event async for event in assistant.stream(prompt, session_id=session_id)
            ]
            terminal = _terminal(events)
            for kind, answer in answers:
                if terminal is None or terminal.kind != "approval":
                    break
                thread_id = str(terminal.data["thread_id"])
                print(f"  approval requested: {terminal.message}")
                approved, note = answer if kind == "decision" else (True, "")
                resumed = [
                    event
                    async for event in assistant.answer(
                        thread_id,
                        approved=bool(approved),
                        note=str(note),
                    )
                ]
                terminal = _terminal(resumed)
            if terminal is None:
                print("  no terminal event")
                continue
            if terminal.kind == "reply":
                reply = _reply_from_event(terminal)
                print(f"  reply: {terminal.message}")
                receipt = comps.receipts.get(session_id)
                if receipt is not None:
                    print(f"  receipt: {receipt.summary()}")
                results[name] = {
                    "reply": reply,
                    "trace_id": terminal.data.get("trace_id"),
                    "state_hash": terminal.data.get("state_hash"),
                    "provenance_records": terminal.data.get("provenance_records"),
                    "receipt": (
                        receipt.model_dump(mode="json") if receipt is not None else None
                    ),
                }
            else:
                print(f"  waiting: {terminal.kind}: {terminal.message}")
        ledger = comps.ledger.list_intents()
        print(f"\nledger entries: {len(ledger)}")
        for intent in ledger:
            print(
                f"  {intent.refund_key}: "
                f"${intent.amount_cents / 100:.2f} {intent.currency} "
                f"policy={intent.policy_version}"
            )
        traces = assistant.store.query_traces(limit=3, columns=SUPPORT_TRACE_COLUMNS)[
            "items"
        ]
        print("trace columns:")
        for row in traces:
            print(f"  {row['name']}: {row['fields']}")
        results["ledger"] = [intent.model_dump(mode="json") for intent in ledger]
        return results
    finally:
        assistant.close()


def run_demo(trace_store: str = ":memory:") -> dict[str, Any]:
    return asyncio.run(_run_demo(trace_store))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Offline Northstar Support demo")
    parser.add_argument(
        "--db",
        default="support_traces.db",
        help="SQLite trace database shared with the web app (:memory: for ephemeral)",
    )
    args = parser.parse_args(argv)
    results = run_demo(args.db)
    print(f"traces saved to {args.db}; open /traces in the web app to inspect them.")
    if not results:
        raise SystemExit("demo produced no results")


if __name__ == "__main__":
    main()
