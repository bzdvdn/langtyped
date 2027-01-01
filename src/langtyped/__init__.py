"""langtyped: thin typed production layer over LangGraph.

Only the core authoring/DI/chat/tracing surface lives at the package root.
Optional and domain APIs are imported from their own subpackages, for example
``langtyped.knowledge``, ``langtyped.mcp``, ``langtyped.metrics``,
``langtyped.web``, ``langtyped.evals`` and ``langtyped.tools.middleware``.
"""

from __future__ import annotations

from .annotations import (
    Channel,
    Depends,
    Inject,
    Relate,
    ResourceKey,
)
from .budgets import RunBudget
from .chat import (
    ChatAssistant,
    ChatEvent,
    ChatTurn,
)
from .graph import (
    TypedGraph,
    typed_node,
    typed_router,
)
from .injection import (
    ResourceRegistry,
    resource_scope,
    use_resources,
)
from .interaction import ask
from .state import (
    StateExtension,
    StateFieldSpec,
    agent_state,
    assistant_state,
    compose_state,
)
from .testing import ScenarioLab
from .tools import (
    DeferredToolGroup,
    ToolCatalog,
    tool,
    typed_tool,
)
from .tracing import (
    TraceColumn,
    TraceLimits,
    Tracer,
    TraceStore,
    span,
)

__version__ = "0.1.0"

__all__ = [
    "Channel",
    "ChatAssistant",
    "ChatEvent",
    "ChatTurn",
    "DeferredToolGroup",
    "Depends",
    "Inject",
    "Relate",
    "ResourceKey",
    "ResourceRegistry",
    "RunBudget",
    "ScenarioLab",
    "StateExtension",
    "StateFieldSpec",
    "ToolCatalog",
    "TraceColumn",
    "TraceLimits",
    "TraceStore",
    "Tracer",
    "TypedGraph",
    "__version__",
    "agent_state",
    "ask",
    "assistant_state",
    "compose_state",
    "resource_scope",
    "span",
    "tool",
    "typed_node",
    "typed_router",
    "typed_tool",
    "use_resources",
]
