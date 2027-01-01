"""RAG assistant: LangChain create_agent + KnowledgeBase tool + ChatAssistant.

The default model is a deterministic offline tool-calling model so the example
and tests run without API keys; pass any LangChain chat model to
``build_rag_assistant`` / ``create_rag_app`` for production use.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from typing import Annotated, Any, TypedDict

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START
from pydantic import BaseModel, ConfigDict, Field

from langtyped import ChatAssistant, TypedGraph
from langtyped.knowledge import (
    Document,
    HashEmbedder,
    KnowledgeBase,
    MemoryIndex,
    SectionsChunker,
)
from langtyped.state import bounded_provenance_reducer
from langtyped.streaming import emit

from .corpus import DEMO_DOCUMENTS

SYSTEM_PROMPT = (
    "You are a documentation assistant. Always call the search_handbook tool "
    "with the user's question, then answer using only the returned passages "
    "and include their source URIs as citations."
)
_CITATION = re.compile(r"^\[\d+\].*—\s*(\S+)\s*$", re.MULTILINE)


class RagQuestion(BaseModel):
    text: str


class RagReply(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)
    used_tools: bool = False


class RagState(TypedDict, total=False):
    question: RagQuestion
    reply: RagReply
    __langtyped_provenance__: Annotated[
        list[dict[str, Any]], bounded_provenance_reducer(20)
    ]


class StageEvent(BaseModel):
    stage: str
    label: str


def _stage(stage: str, label: str) -> None:
    emit(StageEvent(stage=stage, label=label))


class ScriptedRagModel(BaseChatModel):
    """Offline tool-calling chat model: always queries the RAG tool once."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tool_name: str = "search_handbook"
    calls: int = 0
    tool_calls_issued: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-rag-agent"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        **kwargs: Any,
    ) -> ScriptedRagModel:
        for tool in tools:
            name = getattr(tool, "name", None)
            if isinstance(name, str) and name:
                self.tool_name = name
                break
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
            content = "\n\n".join(str(message.content) for message in tool_messages)
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content="From the handbook:\n\n" + content)
                    )
                ]
            )
        human = next(
            (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
        )
        query = str(human.content).strip() if human is not None else ""
        if not query:
            return ChatResult(
                generations=[
                    ChatGeneration(message=AIMessage(content="Please ask a question."))
                ]
            )
        self.tool_calls_issued += 1
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": self.tool_name,
                                "args": {"query": query},
                                "id": f"call_{self.tool_calls_issued}",
                                "type": "tool_call",
                            }
                        ],
                    )
                )
            ]
        )


def build_rag_agent(
    *,
    model: BaseChatModel | None = None,
    tools: Sequence[BaseTool],
    system_prompt: str = SYSTEM_PROMPT,
) -> Any:
    """Create a standard LangChain agent graph with the knowledge tool."""
    return create_agent(
        model=model or ScriptedRagModel(),
        tools=list(tools),
        system_prompt=system_prompt,
        name="rag_agent",
    )


class RagGateway:
    """Typed-node adapter between RagState and LangChain AgentState messages."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.calls = 0

    def ask(self, question: str, *, config: RunnableConfig | None = None) -> RagReply:
        self.calls += 1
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
        if isinstance(content, list):
            text = "".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            )
        else:
            text = str(content)
        citations: list[str] = []
        for message in messages:
            if not isinstance(message, ToolMessage):
                continue
            for match in _CITATION.findall(str(message.content)):
                if match not in citations:
                    citations.append(match)
        return RagReply(
            text=text.strip(),
            citations=citations,
            used_tools=any(isinstance(m, ToolMessage) for m in messages),
        )


def run_agent(
    question: RagQuestion, gateway: RagGateway, config: RunnableConfig
) -> RagReply:
    _stage("retrieve", "Searching the handbook with kb.as_tool()...")
    reply = gateway.ask(question.text, config=config)
    _stage("answer", "Answering with cited passages...")
    return reply


def build_rag_typed_graph(
    *,
    model: BaseChatModel | None = None,
    tools: Sequence[BaseTool],
) -> tuple[TypedGraph, Any, RagGateway]:
    agent = build_rag_agent(model=model, tools=tools)
    gateway = RagGateway(agent)
    graph = TypedGraph(RagState, resources={RagGateway: gateway})
    graph.typed_node(run_agent)
    graph.add_edge(START, "run_agent").add_edge("run_agent", END)
    return graph, graph.compile(checkpointer=InMemorySaver()), gateway


def build_rag_assistant(
    kb: KnowledgeBase,
    *,
    model: BaseChatModel | None = None,
    trace_store: str = ":memory:",
    top_k: int = 3,
) -> ChatAssistant:
    tool = kb.as_tool(
        name="search_handbook",
        description="Search the handbook and return passages with sources.",
        top_k=top_k,
        hybrid=True,
    )
    typed_graph, _compiled, _gateway = build_rag_typed_graph(model=model, tools=[tool])
    return ChatAssistant.from_typed_graph(
        typed_graph,
        input_builder=lambda turn: {"question": RagQuestion(text=turn.message)},
        trace_store=trace_store,
        trace_name="rag",
    )


def build_demo_kb(*, embedder: Any | None = None) -> KnowledgeBase:
    kb = KnowledgeBase(
        index=MemoryIndex(),
        embedder=embedder or HashEmbedder(dimensions=128),
        chunker=SectionsChunker(max_tokens=80, overlap=10),
        source="handbook",
    )
    kb.ingest(
        [
            Document.from_markdown(
                uri=uri, text=text, metadata={"product": "northstar"}
            )
            for uri, text in DEMO_DOCUMENTS.items()
        ],
        source_id="handbook",
        replace=True,
    )
    return kb


def run_assistant_demo(
    question: str = "How long do I have to request a refund for a delivered order?",
) -> dict[str, Any]:
    kb = build_demo_kb()
    assistant = build_rag_assistant(kb, trace_store=":memory:")
    try:
        event = asyncio.run(assistant.invoke(question, session_id="rag-demo"))
        trace_id = str(event.data.get("trace_id") or "")
        trace = assistant.store.get_trace(trace_id) if trace_id else None
        spans = list(trace["spans"]) if trace is not None else []
        return {
            "reply": dict(event.data.get("reply") or {}),
            "trace_id": trace_id,
            "span_kinds": sorted({str(span["kind"]) for span in spans}),
            "span_names": sorted({str(span["name"]) for span in spans}),
        }
    finally:
        assistant.close()
        kb.close()


def main() -> None:
    result = run_assistant_demo()
    print(json.dumps(result, ensure_ascii=False, indent=2))


__all__ = [
    "RagGateway",
    "RagQuestion",
    "RagReply",
    "RagState",
    "ScriptedRagModel",
    "StageEvent",
    "build_demo_kb",
    "build_rag_agent",
    "build_rag_assistant",
    "build_rag_typed_graph",
    "run_agent",
    "run_assistant_demo",
]
