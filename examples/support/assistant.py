"""Application assembly and receipt-capturing assistant for Northstar Support."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langtyped import ChatAssistant, ChatEvent, TypedGraph

from .graph import build_support_typed_graph
from .llm import SupportLLM, resolve_llm_config
from .models import Question, Reply
from .polish import Polisher
from .receipts import ReceiptStore, build_receipt
from .services import Clock, OrderRepository, PolicyBook, RefundLedger

_UNSET = object()


class SupportAssistant(ChatAssistant):
    """ChatAssistant that records an audit receipt for every terminal reply."""

    receipts: ReceiptStore | None = None
    ledger: RefundLedger | None = None
    polisher: Polisher | None = None
    clock: Clock | None = None

    def configure_receipts(
        self,
        *,
        receipts: ReceiptStore,
        ledger: RefundLedger,
        polisher: Polisher,
        clock: Clock,
    ) -> None:
        self.receipts = receipts
        self.ledger = ledger
        self.polisher = polisher
        self.clock = clock

    def _session_for_thread(self, thread_id: str) -> str:
        for item in self.pending_questions():
            if item.get("thread_id") == thread_id:
                return str(item.get("session_id") or "support")
        return "support"

    def _observe(
        self, events: AsyncIterator[ChatEvent], session_id: str
    ) -> AsyncIterator[ChatEvent]:
        async def tapped() -> AsyncIterator[ChatEvent]:
            async for event in events:
                if event.kind == "reply":
                    self._record_receipt(session_id, event)
                yield event

        return tapped()

    def _record_receipt(self, session_id: str, event: ChatEvent) -> None:
        if self.receipts is None or self.ledger is None or self.clock is None:
            return
        payload = event.data.get("reply")
        if not isinstance(payload, Mapping):
            return
        try:
            reply = Reply.model_validate(dict(payload))
        except Exception:  # noqa: BLE001 - defensive; custom replies may differ
            return
        polisher = self.polisher or Polisher(None)
        receipt = build_receipt(
            session_id=session_id,
            reply=reply,
            event_data=event.data,
            ledger=self.ledger,
            polisher=polisher,
            clock=self.clock,
        )
        self.receipts.save(receipt)

    def stream(
        self,
        message: str,
        session_id: str = "demo",
        *,
        request: Mapping[str, Any] | None = None,
        overrides: Mapping[Any, Any] | None = None,
    ) -> AsyncIterator[ChatEvent]:
        normalized = session_id.strip() or "demo"
        events = super().stream(
            message,
            session_id,
            request=request,
            overrides=overrides,
        )
        return self._observe(events, normalized)

    def answer(
        self,
        thread_id: str,
        *,
        approved: bool | None = None,
        text: str = "",
        note: str = "",
        value: Any = _UNSET,
        request: Mapping[str, Any] | None = None,
        overrides: Mapping[Any, Any] | None = None,
    ) -> AsyncIterator[ChatEvent]:
        session_id = self._session_for_thread(thread_id)
        kwargs: dict[str, Any] = {
            "approved": approved,
            "text": text,
            "note": note,
            "request": request,
            "overrides": overrides,
        }
        if value is not _UNSET:
            kwargs["value"] = value
        events = super().answer(thread_id, **kwargs)
        return self._observe(events, session_id)

    def close(self) -> None:
        super().close()
        if self.ledger is not None:
            self.ledger.close()


@dataclass
class SupportComponents:
    assistant: SupportAssistant
    typed_graph: TypedGraph
    orders: OrderRepository
    policies: PolicyBook
    ledger: RefundLedger
    receipts: ReceiptStore
    polisher: Polisher
    clock: Clock


def build_components(
    trace_store: str = ":memory:",
    *,
    offline: bool = False,
    llm: SupportLLM | None = None,
    polisher: Polisher | None = None,
    env_file: str | Path | None = None,
    ledger_path: str | Path = ":memory:",
    clock: Clock | None = None,
    orders: OrderRepository | None = None,
    policies: PolicyBook | None = None,
) -> SupportComponents:
    """Build graph, services, receipts and the receipt-capturing assistant."""
    if polisher is None:
        if llm is None:
            config = None if offline else resolve_llm_config(env_file=env_file)
            llm = SupportLLM(config)
        polisher = Polisher(llm)
    clock_client = clock or Clock()
    orders_client = orders or OrderRepository.from_file()
    policy_book = policies or PolicyBook.from_file()
    ledger = RefundLedger(ledger_path)
    typed_graph = build_support_typed_graph(
        orders=orders_client,
        policies=policy_book,
        ledger=ledger,
        polisher=polisher,
        clock=clock_client,
    )
    assistant = SupportAssistant.from_typed_graph(
        typed_graph,
        input_builder=lambda turn: {
            "question": Question(
                text=turn.message,
                session_id=turn.session_id,
                turn_id=turn.turn_id,
            )
        },
        output_field="reply",
        trace_name="support",
        trace_store=trace_store,
    )
    receipts = ReceiptStore()
    assistant.configure_receipts(
        receipts=receipts,
        ledger=ledger,
        polisher=polisher,
        clock=clock_client,
    )
    return SupportComponents(
        assistant=assistant,
        typed_graph=typed_graph,
        orders=orders_client,
        policies=policy_book,
        ledger=ledger,
        receipts=receipts,
        polisher=polisher,
        clock=clock_client,
    )


__all__ = ["SupportAssistant", "SupportComponents", "build_components"]
