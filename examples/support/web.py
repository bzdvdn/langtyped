"""FastAPI web console and API for the Northstar Support flagship example."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from .assistant import build_components
from .columns import SUPPORT_TRACE_COLUMNS

WEB_DIR = Path(__file__).parent / "web"


def create_app(
    *,
    trace_store: str | None = None,
    traces_db: str = "support_traces.db",
    ledger_db: str = "support_ledger.db",
    offline: bool = False,
    env_file: str | Path | None = None,
) -> Any:
    from langtyped.web import create_chat_app

    comps = build_components(
        trace_store if trace_store is not None else traces_db,
        offline=offline,
        env_file=env_file,
        ledger_path=ledger_db,
    )
    assistant = comps.assistant
    router = APIRouter(prefix="/api/support", tags=["Support"])

    @router.get("/config")
    def config() -> dict[str, Any]:
        rules = comps.policies.current_rules()
        return {
            "llm": comps.polisher.status(),
            "policy_version": rules.policy_version,
            "policy": {
                "window_days": rules.window_days,
                "approval_threshold_cents": rules.approval_threshold_cents,
                "currency": rules.currency,
                "approval_ttl_seconds": rules.approval_ttl_seconds,
            },
        }

    @router.get("/receipt/{key}")
    def receipt(key: str) -> dict[str, Any]:
        item = comps.receipts.get(key)
        if item is None:
            raise HTTPException(status_code=404, detail="receipt not found")
        return item.model_dump(mode="json")

    @router.get("/receipts")
    def receipts() -> dict[str, Any]:
        return {
            "items": [item.model_dump(mode="json") for item in comps.receipts.list()]
        }

    @router.get("/ledger")
    def ledger() -> dict[str, Any]:
        return {
            "items": [
                intent.model_dump(mode="json") for intent in comps.ledger.list_intents()
            ],
            "count": comps.ledger.count(),
        }

    @router.get("/ledger/{order_id}")
    def ledger_entry(order_id: str) -> dict[str, Any]:
        key = order_id if order_id.startswith("refund:") else f"refund:{order_id}"
        item = comps.ledger.get(key)
        if item is None:
            raise HTTPException(status_code=404, detail="refund intent not found")
        return item.model_dump(mode="json")

    return create_chat_app(
        assistant,
        title="Northstar Support",
        static_dir=WEB_DIR,
        trace_columns=SUPPORT_TRACE_COLUMNS,
        contracts=assistant.typed_graph,
        extra_routers=[router],
    )


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Northstar Support web console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--traces-db", default="support_traces.db")
    parser.add_argument("--ledger-db", default="support_ledger.db")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--timeout-graceful-shutdown",
        type=int,
        default=3,
    )
    args = parser.parse_args(argv)
    try:
        app = create_app(
            traces_db=args.traces_db,
            ledger_db=args.ledger_db,
            offline=args.offline,
            env_file=args.env_file,
        )
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=args.timeout_graceful_shutdown,
    )


if __name__ == "__main__":
    main()
