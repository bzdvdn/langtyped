"""Unified ``langtyped`` CLI: dev server and contracts inspection."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.util
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_DEV_TARGET_ENV = "LANGTYPED_DEV_TARGET"
_DEV_TRACES_ENV = "LANGTYPED_DEV_TRACES_DB"


def _load_target(spec: str) -> Any:
    """Import ``module:attribute`` (or ``module`` -> ``app``)."""
    if not spec.strip():
        raise ValueError("target must be 'module:attribute'")
    module_name, sep, attribute = spec.partition(":")
    if not sep:
        module_name, attribute = spec, "app"
    if not module_name or not attribute:
        raise ValueError(f"invalid target {spec!r}; use 'module:attribute'")
    module = importlib.import_module(module_name)
    target: Any = module
    for part in attribute.split("."):
        target = getattr(target, part)
    return target


def _contracts_data(provider: Any) -> dict[str, Any]:
    method = getattr(provider, "contracts", None)
    if callable(method):
        data = method()
    elif callable(provider):
        data = provider()
    elif isinstance(provider, Mapping):
        data = dict(provider)
    else:
        raise TypeError(
            "contracts target must expose contracts() or be callable/mapping"
        )
    if not isinstance(data, Mapping):
        raise TypeError("contracts() must return a mapping")
    return {"available": True, **dict(data)}


def _is_typed_graph(target: Any) -> bool:
    return (
        callable(getattr(target, "compile", None))
        and hasattr(target, "state_schema")
        and callable(getattr(target, "contracts", None))
    )


def _is_chat_assistant(target: Any) -> bool:
    return callable(getattr(target, "pending_questions", None)) and hasattr(
        target, "typed_graph"
    )


def _build_dev_app(target: Any, *, trace_store: Any = ":memory:") -> Any:
    """Turn a TypedGraph/ChatAssistant/ASGI app into a dev FastAPI app."""
    if _is_typed_graph(target):
        from .web import create_dashboard_app

        return create_dashboard_app(
            trace_store,
            contracts=target,
            root_page="/contracts/",
        )
    if _is_chat_assistant(target):
        from .web import create_chat_app

        return create_chat_app(
            target,
            contracts=getattr(target, "typed_graph", None),
        )
    if callable(target) or hasattr(target, "routes"):
        return target
    raise TypeError(
        "dev target must be a TypedGraph, ChatAssistant or ASGI/FastAPI app"
    )


def _dev_app_factory() -> Any:
    spec = os.environ.get(_DEV_TARGET_ENV, "")
    if not spec:
        raise RuntimeError(f"{_DEV_TARGET_ENV} is not set")
    trace_store = os.environ.get(_DEV_TRACES_ENV, ":memory:")
    return _build_dev_app(_load_target(spec), trace_store=trace_store)


def _cmd_dev(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            "error: `langtyped dev` requires the optional web extra; install "
            "with: pip install 'langtyped[web]'",
            file=sys.stderr,
        )
        return 2
    try:
        target = _load_target(args.target)
        if not args.reload:
            app = _build_dev_app(target, trace_store=args.traces_db)
    except Exception as exc:  # noqa: BLE001 - CLI target errors
        print(f"error: cannot load dev target {args.target!r}: {exc}", file=sys.stderr)
        return 2
    if args.reload:
        os.environ[_DEV_TARGET_ENV] = args.target
        os.environ[_DEV_TRACES_ENV] = args.traces_db
        uvicorn.run(
            "langtyped.cli:_dev_app_factory",
            factory=True,
            host=args.host,
            port=args.port,
            reload=True,
            timeout_graceful_shutdown=3,
        )
        return 0
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=3,
    )
    return 0


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", Path(name).name.strip().lower())
    return slug.strip("-._") or "langtyped-agent"


_AGENT_TEMPLATE_FILES: dict[str, str] = {
    "pyproject.toml": """[project]
name = "__PROJECT_SLUG__"
version = "0.1.0"
description = "A langtyped agent"
requires-python = ">=3.11"
dependencies = ["langtyped[langchain,web]>=0.1.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
""",
    "tools.py": '''# Tools available to the agent.
from langtyped import tool


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id."""
    return f"{order_id}: delivered"
''',
    "main.py": """# Agent entry point: run with `langtyped dev main:assistant`.
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from langtyped import ChatAssistant
from tools import lookup_order

graph = create_agent(
    "openai:gpt-4.1-mini",
    tools=[lookup_order],
    system_prompt=(
        "You are a helpful support agent. Use lookup_order for order questions."
    ),
    checkpointer=InMemorySaver(),
)

assistant = ChatAssistant.from_agent(
    graph,
    trace_store="langtyped_traces.db",
)
""",
    "tests/test_tools.py": """from tools import lookup_order


def test_lookup_order() -> None:
    assert "ORD-42" in lookup_order.invoke({"order_id": "ORD-42"})
""",
    ".env.example": "OPENAI_API_KEY=\n",
    ".gitignore": ".env\n.venv/\n__pycache__/\n*.db\n*.db-*\n.pytest_cache/\n",
    "Dockerfile": """FROM python:3.12-slim
WORKDIR /app
RUN pip install uv
COPY . .
RUN uv sync
EXPOSE 8000
CMD ["uv", "run", "langtyped", "dev", "main:assistant", "--host", "0.0.0.0", "--port", "8000"]
""",
    "README.md": """# __PROJECT_NAME__

A minimal langtyped agent project built on LangChain `create_agent`.

```bash
uv sync
cp .env.example .env   # set OPENAI_API_KEY
uv run langtyped dev main:assistant --port 8000
```

- Chat UI/API: `/`, `/api/chat`, `/api/answer`, `/api/history`
- Traces: `/traces`
- Contracts: `/contracts/`
- Agent guide for coding assistants: `AGENTS.md`

Try the offline built-in demo without a key:

```bash
uv run langtyped demo --web
```
""",
    "AGENTS.md": """# AGENTS.md

Instructions for coding agents working on this langtyped project.

## Project shape

- `main.py` builds a standard LangChain `create_agent` graph with a
  checkpointer and connects it to `ChatAssistant.from_agent(...)`.
- `tools.py` contains LangChain `@tool` functions (normal `StructuredTool`s).
- `tests/` has deterministic tests; use `scripted_agent_model([...])` from
  `langtyped.testing` for agent/tool-calling tests without API keys.
- Keep LangGraph/LangChain native: do not add a replacement runtime or an
  `Agent`/`App` facade. Use `create_agent` + `ChatAssistant.from_agent`;
  for existing graphs use `typed_node`/`TypedGraph`; for existing FastAPI apps
  use `LangtypedIntegration`.

## Commands

```bash
uv sync
cp .env.example .env   # set OPENAI_API_KEY
uv run langtyped dev main:assistant --port 8000
uv run pytest
uv run langtyped check main:assistant --evals evals/qa.json --overall 0.8
```

## Add a typed_node (for deterministic/existing graph steps)

Keep the state `TypedDict` and compile a normal LangGraph graph:

```python
from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from langtyped import typed_node


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class State(TypedDict, total=False):
    question: Question
    answer: Answer


def answer(question: Question) -> Answer:
    return Answer(text="A:" + question.text)


builder = StateGraph(State)
builder.add_node("answer", typed_node(answer, state_schema=State))
builder.add_edge(START, "answer").add_edge("answer", END)
graph = builder.compile()
```

Use `@assistant_state(provenance_limit=20, outbox=True)` on `State` for
provenance/outbox; use `typed_router` for typed conditional edges.

## State schemas (compose_state / agent_state)

Keep native LangGraph `TypedDict` state. Compose langtyped channels or plugin
state schemas instead of hand-editing state classes:

```python
from langtyped import (
    StateExtension,
    StateFieldSpec,
    agent_state,
    append_reducer,
    compose_state,
    outbox,
    provenance,
)

State = compose_state(MyState, provenance(limit=20), outbox(), PluginSchema)
AgentState = agent_state(provenance(limit=20), outbox(), response_format=Reply)
graph = create_agent(model, tools=[...], state_schema=AgentState, response_format=Reply)
```

Plugin `TypedDict` schemas can be passed directly or via
`TypedDictExtension(schema, namespace=...)`; different definitions of the same
field raise `ContractError`. `@assistant_state` remains available as a
convenience wrapper over `provenance()`/`outbox()`.

## HITL approvals

Gate sensitive tools with LangChain's middleware:

```python
from langchain.agents.middleware import HumanInTheLoopMiddleware

graph = create_agent(
    model,
    tools=[lookup_order, issue_refund],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})],
    checkpointer=InMemorySaver(),
)
```

`assistant.invoke("Refund ORD-7", "s1")` returns an `approval` event with
`data["thread_id"]`; resume with
`assistant.answer(thread_id, approved=True, note=...)` (HTTP: `/api/chat` +
`/api/answer`; pending items are listed at `/api/hitl`). In typed graph nodes use
`ask(request, response_model=..., kind="approval"|"clarify")` instead of raw
`interrupt()`.

## Scenarios, evals and `langtyped check`

```python
from langtyped.testing import Scenario

scenarios = [
    Scenario(
        "basic",
        input={"question": {"text": "hi"}},
        expect={"answer": Answer(text="A:hi")},
    ),
]
```

```bash
uv run langtyped check main:tg \\
  --scenarios main:scenarios \\
  --evals evals/qa.json \\
  --overall 0.8
```

`langtyped check` gates contracts + scenarios + eval configs. Eval config format
matches `examples/eval_config.json` in the langtyped repository; convert saved
traces with `trace_to_case(trace)` / `langtyped-eval case-from-trace`.

## ToolCatalog (many or deferred tools)

```python
from langtyped import DeferredToolGroup, ToolCatalog, tool

catalog = ToolCatalog(
    tools=[lookup_order],
    groups=[DeferredToolGroup(
        group_id="billing",
        description="Refunds and billing changes",
        tool_names=["issue_refund"],
        loader=lambda: [issue_refund],
        tags=("mutating",),
    )],
)
graph = create_agent(
    model,
    tools=list(catalog.visible_tools().values()),
    middleware=[catalog.middleware()],
    system_prompt="Use tools carefully.\\n\\n" + catalog.render_prompt(),
    checkpointer=InMemorySaver(),
)
```

Use tool metadata (`tags`, `keywords`, `when_to_use`, `mutating`,
`requires_approval`) for compact `search_tools` results; keep mutating tools in
deferred groups and approval-gated.

## Embed in an existing FastAPI app

Do not replace the host app; mount langtyped routers and keep auth/lifespan:

```python
from langtyped.web import LangtypedIntegration, compose_lifespan

integration = LangtypedIntegration(
    assistant,
    contracts=tg,  # optional TypedGraph
    chat_prefix="/api/support",
    admin_prefix="/ops/langtyped",
)
app = FastAPI(lifespan=compose_lifespan(host_lifespan, integration))
app.include_router(integration.router)
```

## Optional MCP server

Install `langtyped[mcp]`; `assistant.mcp()` exposes `chat` and `answer` tools
(and `langtyped://contracts` when backed by `TypedGraph`). `tg.mcp(input_model=
Question, output_field="answer")` does the same for a typed graph. Run with
`server.run(transport="stdio")` or `"streamable-http"`.
""",
}


def _cmd_new(args: argparse.Namespace) -> int:
    parts = list(args.arguments)
    if len(parts) == 1:
        template, directory = "agent", parts[0]
    elif len(parts) == 2:
        template, directory = parts
    else:
        print("error: usage: langtyped new agent <directory>", file=sys.stderr)
        return 2
    if template != "agent":
        print(
            f"error: unknown template {template!r}; available: agent",
            file=sys.stderr,
        )
        return 2
    destination = Path(directory).expanduser().resolve()
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        print(f"error: destination is not empty: {destination}", file=sys.stderr)
        return 2
    destination.mkdir(parents=True, exist_ok=True)
    slug = _slug(destination.name)
    for rel, content in _AGENT_TEMPLATE_FILES.items():
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            content.replace("__PROJECT_SLUG__", slug).replace(
                "__PROJECT_NAME__", destination.name
            ),
            encoding="utf-8",
        )
    print(f"Created {destination}")
    print()
    print("Next:")
    print(f"  cd {destination}")
    print("  uv sync")
    print("  cp .env.example .env  # set OPENAI_API_KEY")
    print("  uv run langtyped dev main:assistant --port 8000")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    if getattr(args, "web", False):
        try:
            import uvicorn
        except ImportError:
            print(
                "error: `langtyped demo --web` requires the optional web extra; "
                "install with: pip install 'langtyped[web]'",
                file=sys.stderr,
            )
            return 2
        from .demo import build_demo_app

        app = build_demo_app()
        host = str(getattr(args, "host", "127.0.0.1"))
        port = int(getattr(args, "port", 8000))
        print(f"langtyped demo: http://{host}:{port}  (chat + /traces + /contracts/)")
        uvicorn.run(
            app,
            host=host,
            port=port,
            timeout_graceful_shutdown=3,
        )
        return 0
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from .chat import ChatAssistant
    from .testing import scripted_agent_model
    from .tools import tool

    @tool
    def lookup_order(order_id: str) -> str:
        """Look up an order by id."""
        return f"{order_id}: delivered"

    model = scripted_agent_model(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_order",
                        "args": {"order_id": "ORD-1042"},
                        "id": "call_demo_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Order ORD-1042 is delivered."),
        ]
    )
    graph = create_agent(
        model,
        tools=[lookup_order],
        system_prompt="Use lookup_order for order questions.",
        checkpointer=InMemorySaver(),
        name="demo-agent",
    )
    assistant = ChatAssistant.from_agent(
        graph,
        trace_store=":memory:",
        trace_name="demo-agent",
    )
    try:
        event = asyncio.run(assistant.invoke("Where is ORD-1042?"))
        print(f"answer: {event.message}")
        print(f"tools: {lookup_order.name}")
        print(f"thread: {event.data.get('thread_id')}")
        trace_id = event.data.get("trace_id")
        if trace_id:
            print(f"trace: {trace_id}")
    finally:
        assistant.close()
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    import platform

    findings: list[tuple[str, str]] = []
    findings.append(("OK", f"Python {platform.python_version()}"))

    for module, label, extra in (
        ("langgraph", "LangGraph", "core"),
        ("pydantic", "Pydantic", "core"),
        ("fastapi", "FastAPI web routers", "web"),
        ("uvicorn", "uvicorn server", "web"),
        ("langchain", "LangChain create_agent", "langchain"),
        ("langchain_openai", "LangChain OpenAI", "langchain"),
        ("psycopg", "PostgreSQL", "postgres"),
        ("mcp", "MCP server", "mcp"),
        ("pypdf", "PDF extraction", "knowledge-pdf"),
        ("docx", "DOCX extraction", "knowledge-office"),
        ("openpyxl", "XLSX extraction", "knowledge-office"),
        ("pptx", "PPTX extraction", "knowledge-office"),
    ):
        available = importlib.util.find_spec(module) is not None
        if available:
            findings.append(("OK", f"{label} installed"))
        else:
            level = "ERROR" if extra == "core" else "WARN"
            findings.append(
                (level, f"{label} missing (pip install 'langtyped[{extra}]')")
            )

    for env_name in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
    ):
        if os.environ.get(env_name):
            findings.append(("OK", f"{env_name} is set"))
        else:
            findings.append(("WARN", f"{env_name} is not set"))
    dsn = os.environ.get("LANGTYPED_POSTGRES_DSN")
    if dsn:
        if dsn.startswith(("postgresql://", "postgres://")):
            findings.append(("OK", "LANGTYPED_POSTGRES_DSN looks valid"))
        else:
            findings.append(
                ("WARN", "LANGTYPED_POSTGRES_DSN is not a postgresql:// DSN")
            )

    for level, message in findings:
        print(f"{level:<5} {message}")
    return 1 if any(level == "ERROR" for level, _ in findings) else 0


def _cmd_contracts(args: argparse.Namespace) -> int:
    try:
        target = _load_target(args.target)
        payload = _contracts_data(target)
    except Exception as exc:  # noqa: BLE001 - CLI target errors
        print(
            f"error: cannot load contracts from {args.target!r}: {exc}", file=sys.stderr
        )
        return 2
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"{payload.get('name', 'graph')}: "
            f"{len(payload.get('fields', []))} fields, "
            f"{len(payload.get('nodes', []))} nodes, "
            f"{len(payload.get('edges', []))} edges, "
            f"provenance={payload.get('provenance', 'off')}, "
            f"outbox={payload.get('outbox', 'off')}"
        )
        for node in payload.get("nodes", []):
            routes = node.get("routes") or []
            suffix = f" routes={routes}" if routes else ""
            print(f"  - {node.get('name')} [{node.get('kind')}]{suffix}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from .check import format_check, resolve_scenarios, run_check

    try:
        target = _load_target(args.target)
        scenarios = None
        if args.scenarios:
            scenarios = resolve_scenarios(_load_target(args.scenarios))
        result = run_check(
            target,
            scenarios=scenarios,
            evals=list(args.evals or ()),
            overall=args.overall,
        )
    except Exception as exc:  # noqa: BLE001 - CLI target/config errors
        print(f"error: check failed to start: {exc}", file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_check(result))
    return 0 if result["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langtyped",
        description="Typed production layer for LangGraph: dev server and contracts",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dev = sub.add_parser("dev", help="Serve chat, contracts and traces")
    dev.add_argument("target", help="Import target 'module:attribute'")
    dev.add_argument("--host", default="127.0.0.1")
    dev.add_argument("--port", type=int, default=8000)
    dev.add_argument(
        "--traces-db",
        default=":memory:",
        help="Trace store path or PostgreSQL DSN (default: :memory:)",
    )
    dev.add_argument("--reload", action="store_true", help="Auto-reload on changes")
    dev.set_defaults(handler=_cmd_dev)

    contracts = sub.add_parser(
        "contracts", help="Print graph contracts summary or JSON"
    )
    contracts.add_argument("target", help="Import target 'module:attribute'")
    contracts.add_argument("--json", action="store_true", dest="as_json")
    contracts.set_defaults(handler=_cmd_contracts)

    new = sub.add_parser("new", help="Create a minimal agent project from a template")
    new.add_argument(
        "arguments",
        nargs="+",
        metavar="[agent] DIRECTORY",
        help="`langtyped new agent my-agent` or `langtyped new my-agent`",
    )
    new.set_defaults(handler=_cmd_new)

    demo = sub.add_parser(
        "demo", help="Run an offline demo (no API key needed); --web opens chat/traces"
    )
    demo.add_argument(
        "--web", action="store_true", help="Serve the offline chat + traces + contracts"
    )
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=8000)
    demo.set_defaults(handler=_cmd_demo)

    check = sub.add_parser(
        "check", help="Run contracts + scenarios + eval gates in one CI command"
    )
    check.add_argument("target", help="Import target 'module:attribute'")
    check.add_argument(
        "--scenarios",
        metavar="MODULE:ATTR",
        help="Scenarios list/factory reference ('module:scenarios')",
    )
    check.add_argument(
        "--evals",
        action="append",
        default=[],
        metavar="CONFIG",
        help="Eval config JSON/TOML path (repeatable)",
    )
    check.add_argument(
        "--overall",
        type=float,
        default=None,
        help="Minimum overall pass rate across scenarios/evals (0..1)",
    )
    check.add_argument("--json", action="store_true", dest="as_json")
    check.set_defaults(handler=_cmd_check)

    doctor = sub.add_parser(
        "doctor", help="Check Python, optional extras and provider env vars"
    )
    doctor.set_defaults(handler=_cmd_doctor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "_build_dev_app",
    "_contracts_data",
    "_dev_app_factory",
    "_load_target",
    "build_parser",
    "main",
]
