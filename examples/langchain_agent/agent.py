"""Build a LangChain 1.x ``create_agent`` with an offline scripted model."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import ConfigDict, Field

from .models import AgentReply
from .services import lookup_order, refund_policy

_ORDER_ID = re.compile(r"\bORD-\d+\b", re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are a support agent. Use lookup_order for order questions and "
    "refund_policy for refund policy questions. Summarize the tool results."
)


class ScriptedSupportModel(BaseChatModel):
    """Offline tool-calling chat model for deterministic tests and demos.

    Swap it for a real LangChain chat model (ChatOpenAI, ChatAnthropic, ...)
    without changing the graph, tools, replay wrappers or tracing.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    calls: int = 0
    tool_calls_issued: int = Field(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted-support-agent"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        **kwargs: Any,
    ) -> ScriptedSupportModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls += 1
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        if tool_messages:
            parts: list[str] = []
            for message in tool_messages:
                content = str(message.content)
                try:
                    parsed = json.loads(content)
                except ValueError:
                    parts.append(content)
                    continue
                if isinstance(parsed, dict) and "error" in parsed:
                    parts.append(
                        f"order {parsed.get('order_id', '?')}: order not found"
                    )
                elif isinstance(parsed, dict) and "status" in parsed:
                    parts.append(
                        f"order {parsed.get('order_id')}: {parsed.get('status')}, "
                        f"delivered {parsed.get('days_since_delivery')} days ago, "
                        f"refund {parsed.get('refund_amount')}"
                    )
                else:
                    parts.append(content)
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content="Summary: " + "; ".join(parts))
                    )
                ]
            )

        human = next(
            (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
        )
        text = str(human.content) if human is not None else ""
        match = _ORDER_ID.search(text)
        if match is None:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Please provide an order id like ORD-1042."
                        )
                    )
                ]
            )
        self.tool_calls_issued += 1
        call_id = f"call_{self.tool_calls_issued}"
        tool_calls = [
            {
                "name": "lookup_order",
                "args": {"order_id": match.group(0).upper()},
                "id": f"{call_id}_order",
                "type": "tool_call",
            },
            {
                "name": "refund_policy",
                "args": {},
                "id": f"{call_id}_policy",
                "type": "tool_call",
            },
        ]
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content="", tool_calls=tool_calls))
            ]
        )


def build_support_agent(
    model: BaseChatModel | None = None,
    *,
    tools: Sequence[BaseTool] | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> Any:
    """Create a standard LangChain agent graph (``CompiledStateGraph``)."""
    selected_tools = list(tools if tools is not None else [lookup_order, refund_policy])
    actual_model: BaseChatModel = model or ScriptedSupportModel()
    return create_agent(
        model=actual_model,
        tools=selected_tools,
        system_prompt=system_prompt,
        name="support_agent",
    )


class AgentGateway:
    """Typed-node adapter between our state schema and AgentState messages."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.calls = 0

    def ask(
        self,
        question: str,
        *,
        config: RunnableConfig | None = None,
    ) -> AgentReply:
        self.calls += 1
        match = _ORDER_ID.search(question)
        order_id = match.group(0).upper() if match is not None else None
        agent_config: dict[str, Any] = {}
        if config is not None and config.get("callbacks") is not None:
            agent_config["callbacks"] = config["callbacks"]
        result = self.agent.invoke(
            {"messages": [HumanMessage(content=question)]},
            config=agent_config or None,
        )
        messages = list(result.get("messages", []))
        final = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        content = final.content if final is not None else ""
        text = content if isinstance(content, str) else str(content)
        used_tools = any(isinstance(m, ToolMessage) for m in messages)
        return AgentReply(text=text, order_id=order_id, used_tools=used_tools)


__all__ = [
    "AgentGateway",
    "ScriptedSupportModel",
    "SYSTEM_PROMPT",
    "build_support_agent",
]
