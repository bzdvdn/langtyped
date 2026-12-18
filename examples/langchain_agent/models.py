"""Typed models for the LangChain create_agent integration example."""

from __future__ import annotations

from pydantic import BaseModel


class Question(BaseModel):
    text: str


class TicketIntent(BaseModel):
    order_id: str | None = None
    topic: str = "order"


class AgentReply(BaseModel):
    text: str
    order_id: str | None = None
    used_tools: bool = False


class FinalAnswer(BaseModel):
    text: str
    order_id: str | None = None
    used_tools: bool = False


class StageEvent(BaseModel):
    stage: str
    label: str
