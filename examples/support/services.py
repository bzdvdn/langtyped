"""Replaceable services behind the flagship support flow.

These are the CRM, policy-knowledge and refund-ledger boundaries. The graph
nodes depend on them by type through langtyped DI, so tests can swap them
without patching node internals and production can replace each adapter.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from langtyped.hashing import content_hash
from langtyped.knowledge import (
    HashEmbedder,
    KnowledgeBase,
    MemoryIndex,
    SectionsChunker,
)
from langtyped.outbox import OutboxAction

from .models import Order, Policy, RefundIntent

ORDER_ID_RE = re.compile(r"\bORD-\d+\b", re.IGNORECASE)
DEFAULT_DATA = Path(__file__).resolve().parent / "data"


def format_cents(cents: int) -> str:
    return f"${cents / 100:.2f}"


class Clock:
    """Injectable clock for approval TTL tests and deterministic receipts."""

    def now(self) -> datetime:
        return datetime.now(UTC)


class OrderRepository:
    """Read-only order book (the CRM boundary in miniature)."""

    def __init__(self, path: str | Path = DEFAULT_DATA / "orders.json") -> None:
        self.path = Path(path)
        rows = json.loads(self.path.read_text(encoding="utf-8"))
        self._orders = {
            str(row["order_id"]).upper(): Order.model_validate(row) for row in rows
        }

    @classmethod
    def from_file(
        cls, path: str | Path = DEFAULT_DATA / "orders.json"
    ) -> OrderRepository:
        return cls(path)

    @staticmethod
    def order_id_in(text: str) -> str:
        match = ORDER_ID_RE.search(text)
        return match.group(0).upper() if match else ""

    def lookup(self, text: str) -> Order:
        requested = self.order_id_in(text)
        order = self._orders.get(requested)
        return (
            order
            if order is not None
            else Order(order_id=requested or "unknown", status="not_found")
        )


class PolicyBook:
    """Refund rules + Markdown policy retrieval through langtyped knowledge.

    ``policy.json`` owns the executable rules and rule version; ``policy.md`` is
    ingested lazily into a traced ``KnowledgeBase`` so policy retrieval appears
    as nested knowledge/embedding/index operations under the graph node.
    """

    def __init__(self, data_dir: str | Path = DEFAULT_DATA) -> None:
        self.data_dir = Path(data_dir)
        raw = json.loads((self.data_dir / "policy.json").read_text(encoding="utf-8"))
        self._version_label = str(raw.get("version", ""))
        self._window_days = int(raw["window_days"])
        self._approval_threshold_cents = int(raw["approval_threshold_cents"])
        self._currency = str(raw.get("currency", "USD"))
        self._approval_ttl_seconds = int(raw.get("approval_ttl_seconds", 900))
        self._excerpt = str(raw.get("excerpt", ""))
        self._policy_markdown = (self.data_dir / "policy.md").read_text(
            encoding="utf-8"
        )
        self._lock = threading.RLock()
        self._kb: KnowledgeBase | None = None

    @classmethod
    def from_file(cls, path: str | Path = DEFAULT_DATA / "policy.json") -> PolicyBook:
        return cls(Path(path).parent)

    def _rules(self) -> dict[str, Any]:
        return {
            "version": self._version_label,
            "window_days": self._window_days,
            "approval_threshold_cents": self._approval_threshold_cents,
            "currency": self._currency,
        }

    @property
    def policy_version(self) -> str:
        return content_hash(self._rules())[:16]

    @property
    def approval_ttl_seconds(self) -> int:
        with self._lock:
            return self._approval_ttl_seconds

    def current_rules(self) -> Policy:
        with self._lock:
            return Policy(
                window_days=self._window_days,
                approval_threshold_cents=self._approval_threshold_cents,
                currency=self._currency,
                excerpt=self._excerpt,
                citations=["policy.md"],
                policy_version=self.policy_version,
                approval_ttl_seconds=self._approval_ttl_seconds,
            )

    def _knowledge(self) -> KnowledgeBase:
        with self._lock:
            if self._kb is None:
                kb = KnowledgeBase(
                    MemoryIndex(),
                    HashEmbedder(dimensions=128),
                    chunker=SectionsChunker(max_tokens=160, overlap=30),
                )
                kb.add_markdown(
                    self._policy_markdown,
                    uri="policy.md",
                    title="Northstar Refund Policy",
                    source_id="policy",
                    metadata={"version": self._version_label},
                )
                self._kb = kb
            return self._kb

    def update_rules(
        self,
        *,
        window_days: int | None = None,
        approval_threshold_cents: int | None = None,
        approval_ttl_seconds: int | None = None,
    ) -> Policy:
        """Simulate a policy change between an approval request and resume."""
        with self._lock:
            if window_days is not None:
                self._window_days = int(window_days)
            if approval_threshold_cents is not None:
                self._approval_threshold_cents = int(approval_threshold_cents)
            if approval_ttl_seconds is not None:
                self._approval_ttl_seconds = int(approval_ttl_seconds)
            return self.current_rules()

    def lookup(self, text: str) -> Policy:
        kb = self._knowledge()
        query = text.strip() or "refund policy"
        with self._lock:
            hits = kb.search(query, top_k=2, hybrid=True, source_id="policy")
            rules = self.current_rules()
        citations: list[str] = []
        for hit in hits:
            if hit.source_uri not in citations:
                citations.append(hit.source_uri)
        body = hits[0].text.strip() if hits and hits[0].text.strip() else ""
        if len(body) > 280:
            body = body[:279].rstrip() + "…"
        return rules.model_copy(
            update={
                "excerpt": body or self._excerpt,
                "citations": citations or ["policy.md"],
            }
        )


class RefundLedger:
    """Business-keyed refund intent ledger populated through the outbox.

    The outbox action key and ledger primary key are both ``refund:<order_id>``.
    Replaying the same approved refund from another session/retry returns the
    original intent instead of creating a second refund.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:" and not self.path.startswith("file:"):
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS refund_intents (
                    refund_key TEXT PRIMARY KEY,
                    intent_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def reserve(self, intent: RefundIntent) -> tuple[RefundIntent, bool]:
        """Idempotently reserve the business-keyed refund intent."""
        with self._lock:
            existing = self.get(intent.refund_key)
            if existing is not None:
                return existing, False
            self._conn.execute(
                "INSERT INTO refund_intents (refund_key, intent_json, created_at) "
                "VALUES (?, ?, ?)",
                (
                    intent.refund_key,
                    intent.model_dump_json(),
                    datetime.now(UTC).isoformat(),
                ),
            )
            self._conn.commit()
            return intent, True

    def get(self, refund_key: str) -> RefundIntent | None:
        if not refund_key:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT intent_json FROM refund_intents WHERE refund_key = ?",
                (refund_key,),
            ).fetchone()
        if row is None:
            return None
        return RefundIntent.model_validate_json(row["intent_json"])

    def list_intents(self) -> list[RefundIntent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT intent_json FROM refund_intents ORDER BY created_at, refund_key"
            ).fetchall()
        return [RefundIntent.model_validate_json(row["intent_json"]) for row in rows]

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM refund_intents"
            ).fetchone()
        return int(row["n"]) if row is not None else 0

    def dispatch(self, action: OutboxAction) -> None:
        if action.kind != "refund.reserve":
            raise ValueError(f"unexpected refund ledger action kind {action.kind!r}")
        payload = action.payload
        if not isinstance(payload, Mapping):
            raise TypeError("refund.reserve payload must be a mapping")
        self.reserve(RefundIntent.model_validate(dict(payload)))

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()


def approval_deadline(clock: Clock, ttl_seconds: int) -> str:
    return (clock.now() + timedelta(seconds=max(0, ttl_seconds))).isoformat()


__all__ = [
    "Clock",
    "DEFAULT_DATA",
    "ORDER_ID_RE",
    "OrderRepository",
    "PolicyBook",
    "RefundLedger",
    "approval_deadline",
    "format_cents",
]
