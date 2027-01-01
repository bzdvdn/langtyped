"""Audit receipts for successful support turns and a small receipt store."""

from __future__ import annotations

import importlib.metadata
import os
import threading
from collections.abc import Mapping
from datetime import UTC
from typing import Any

from .models import Reply, SupportReceipt
from .polish import Polisher
from .services import Clock, RefundLedger


class ReceiptStore:
    """In-memory latest-per-session and trace-id receipt index."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_session: dict[str, SupportReceipt] = {}
        self._by_trace: dict[str, SupportReceipt] = {}

    def save(self, receipt: SupportReceipt) -> None:
        with self._lock:
            self._by_session[receipt.session_id] = receipt
            if receipt.trace_id:
                self._by_trace[receipt.trace_id] = receipt

    def get(self, key: str) -> SupportReceipt | None:
        with self._lock:
            return self._by_trace.get(key) or self._by_session.get(key)

    def latest(self, session_id: str) -> SupportReceipt | None:
        with self._lock:
            return self._by_session.get(session_id)

    def list(self) -> list[SupportReceipt]:
        with self._lock:
            return list(self._by_session.values())


def _code_version() -> str:
    override = os.environ.get("SUPPORT_CODE_VERSION") or os.environ.get(
        "LANGTYPED_CODE_VERSION"
    )
    if override:
        return override.strip()
    try:
        return importlib.metadata.version("langtyped")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "dev"


def build_receipt(
    *,
    session_id: str,
    reply: Reply,
    event_data: Mapping[str, Any],
    ledger: RefundLedger,
    polisher: Polisher,
    clock: Clock,
) -> SupportReceipt:
    status = polisher.status()
    ledger_record = ledger.get(reply.refund_key) if reply.refund_key else None
    return SupportReceipt(
        session_id=session_id,
        trace_id=str(event_data.get("trace_id") or ""),
        thread_id=str(event_data.get("thread_id") or ""),
        order_id=reply.order_id,
        approved=reply.approved,
        amount_cents=reply.amount_cents,
        currency=reply.currency,
        refund_key=reply.refund_key,
        decision_hash=reply.decision_hash,
        policy_version=reply.policy_version,
        approval_state=reply.approval_state,
        approval_note=reply.approval_note,
        citations=list(reply.citations),
        polish=reply.polish,
        state_hash=(
            str(event_data["state_hash"])
            if event_data.get("state_hash") is not None
            else None
        ),
        provenance_records=int(event_data.get("provenance_records") or 0),
        outbox_warning=(
            str(event_data["outbox_warning"])
            if event_data.get("outbox_warning")
            else None
        ),
        ledger=ledger_record,
        provider=str(status.get("provider") or "offline"),
        model=str(status.get("model") or "deterministic"),
        prompt_version=polisher.prompt_version,
        code_version=_code_version(),
        created_at=clock.now().astimezone(UTC).isoformat(),
    )


__all__ = ["ReceiptStore", "build_receipt"]
