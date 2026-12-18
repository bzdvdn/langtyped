# LangChain `create_agent` integration

Shows how a standard LangChain 1.x `create_agent` graph fits inside
`typed_node` / `TypedGraph` without losing typing, provenance, tracing or
record/replay.

```bash
uv sync --all-extras                       # installs the optional langchain extra
uv run python -m examples.langchain_agent  # offline live + record/replay demo
uv run pytest tests/test_langchain_agent_example.py -q
```

## Architecture

```text
TypedGraph(AgentWorkflowState)
  classify (typed_node)  → TicketIntent
  run_agent (typed_node) → AgentGateway.ask(...) → LangChain create_agent
  finalize (typed_node)  → FinalAnswer
                              │
                              ├─ AgentState (`messages`) stays inside create_agent
                              └─ typed tools: lookup_order, refund_policy
```

- **`create_agent` owns its own `AgentState` contract** (`messages`); the
  `AgentGateway` adapter is the single typed boundary between that message
  state and our typed `Question`/`TicketIntent`/`AgentReply`/`FinalAnswer`
  state fields.
- **DI**: the `AgentGateway` is registered as a resource in `TypedGraph`; the
  scripted offline `ScriptedSupportModel` can be swapped for any LangChain chat
  model (`ChatOpenAI`, `ChatAnthropic`, ...) without changing the graph.
- **Tracing**: the outer graph is wrapped with `trace_graph`; `run_agent` passes
  the outer `RunnableConfig` callbacks into `agent.invoke`, so LangChain LLM and
  tool spans are recorded as children of the typed-node span.
- **Provenance**: typed nodes record the question → intent → agent reply →
  final answer chain; `provenance_report` and `verify_provenance` work on it.
- **Tool decorator**: `lookup_order` and `refund_policy` use fast_assistant's
  `@typed_tool` instead of LangChain's `@tool`. It returns a LangChain
  `TypedTool` (`StructuredTool` subclass) with signature-inferred Pydantic
  schema, docstring description, sync/async support and read/write `.recording(path)`
  / `.replaying(path)` helpers, so `create_agent` accepts it unchanged.
- **Record/replay**: `RecordingChatModel` wraps the chat model and
  `tool.recording(path)` / `tool.replaying(path)` wrap each `TypedTool` before
  `create_agent`; a second `create_agent` built with `ReplayChatModel` +
  `tool.replaying(...)` produces the same typed answer and the same
  `state_hash` without live model calls. Replay supports LangGraph `ToolCall`
  dict inputs and restores `ToolMessage` outputs.

## Files

- `models.py` — typed state artifacts
- `services.py` — deterministic order data and `@typed_tool` functions
- `agent.py` — `ScriptedSupportModel`, `build_support_agent`, `AgentGateway`
- `pipeline.py` — `TypedGraph` integration (`classify` → `run_agent` → `finalize`)
- `demo.py` — live traced run + record/replay cycle
