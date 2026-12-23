# Guide

This guide covers the authoring and runtime contracts of `langtyped`:
`typed_node`, `TypedGraph`, dependency injection, typed channels, provenance,
state hashing, record/replay and the durable outbox.

## 1. `typed_node`

`typed_node` wraps one Python handler into a normal LangGraph node. It does not
replace the graph runtime or state schema.

```python
builder = StateGraph(State)
builder.add_node("answer", typed_node(answer, state_schema=State, registry=registry))
```

Signature rules:

- Every parameter and the return value must be annotated.
- Inputs are bound in this order: explicit `Annotated[T, Channel("field")]`,
  parameter name matching a state field, then a unique compatible model type.
- If several state fields share one type, pass `Channel("field")`. Ambiguity
  raises `ContractError` when the node is created.
- Scalar state values require an explicit channel on both input and output.
- A handler returns a Pydantic model, a `list[Model]`, `None`, or a LangGraph
  `Command`/`Send` (annotated as `Command[Literal[...]]` etc.).
- Returning a list for a single-value state field raises `ContractError`.
- JSON-shaped dictionaries in state are coerced to the declared Pydantic model
  at the node boundary. Missing required values raise `MissingInputError`.

Optional parameters (`T | None`) allow a missing input to become `None`; a
`list[T]` parameter receives `[]` when its state field is empty (unless the
parameter itself is optional). The decorator form `@typed_node(...)` is also
supported, including `name="..."`.

### `Command` and `Send`

A handler annotated as returning `Command[Literal["next"]]` may return
`Command(goto=..., update=..., resume=...)`. Provenance and outbox entries are
merged into `Command.update` automatically when those state channels are
declared. `Send` is passed through unchanged; outbox actions collected in a
node that returns `Send` raise an error because `Send` has no state update.

## 2. `TypedGraph`

`TypedGraph` is an optional thin composition facade for graphs whose nodes
share a schema, resource registry, context schema and dispatchers:

```python
tg = TypedGraph(
    State,
    registry=registry,              # optional; otherwise creates a new registry
    resources={LLM: llm},           # optional convenience registrations
    context_schema=RequestContext,  # optional LangGraph context schema
    dispatchers={"notify": notify}, # optional outbox kind -> dispatcher map
    default_dispatcher=fallback,    # optional outbox fallback
)

tg.register(DB, db).factory(Client, make_client, scope="run")
tg.override(LLM, fake_llm)          # useful in tests

@tg.typed_node
def retrieve(question: Question, llm: LLM) -> Evidence:
    ...

@tg.typed_node(name="answer")
def reply(evidence: list[Evidence]) -> Answer:
    ...

tg.add_edge(START, "retrieve").add_edge("retrieve", "answer").add_edge("answer", END)
compiled = tg.compile(checkpointer=checkpointer)
```

- `@tg.typed_node` (or `@tg.typed_node(name="...")`, or `tg.typed_node(fn)`)
  compiles the function with the graph's schema/registry/context and adds it to
  the native `StateGraph`.
- `tg.builder` is that native `StateGraph`; use it for raw nodes, custom node
  options, advanced conditional edges and anything else LangGraph supports.
- `tg.add_edge` is a thin native delegate returning `self`;
  `tg.add_conditional_edges` delegates to LangGraph and auto-builds/validates
  `path_map` for typed routers (raw path callables stay native).
  `tg.compile(**kwargs)` delegates directly to `StateGraph`.
- Resources must be registered before decorating a node that depends on them,
  because the node contract is validated during decoration.
- `TypedGraph` owns no runtime, checkpointer, streaming loop or custom
  channel model; the compiled result is a normal LangGraph `CompiledStateGraph`.

### Typed conditional routers (`typed_router`)

Native LangGraph conditional-edge path functions receive the whole state. Use
`@tg.typed_router` (or `@typed_router(state_schema=State)`) when you want the
same typed input/DI contract as `typed_node` for routing:

```python
@tg.typed_router
def choose_approval(decision: Decision) -> Literal["approval", "finalize"]:
    return "approval" if decision.requires_approval else "finalize"

tg.add_conditional_edges("decide", choose_approval)
```

- Router parameters resolve like `typed_node` inputs: typed state fields,
  Pydantic coercion, optional/list rules, DI resources and `context_schema`.
  Missing inputs raise `MissingInputError` naming the router.
- Return annotation must be `str`, `Literal[...]` or a str `Enum`. Literal/Enum
  values declare the allowed routes; returning anything else raises
  `ContractError`.
- Routers never write state, provenance or outbox records. `Runtime` and
  `RunnableConfig` are available as builtins; writer/store/outbox injection is
  rejected at decoration time. `async def` routers are supported.
- `TypedGraph.add_conditional_edges` auto-builds an identity `path_map` from a
  `Literal`/Enum router annotation. An explicit `path_map` must contain exactly
  the declared route keys (custom target node names work); raw path callables
  and the native builder still behave exactly like LangGraph.
- The original function is kept on `router.fn` for direct unit tests; the
  wrapper itself accepts a state mapping (and optional runtime/config).
  `typed_router(fn, state_schema=State)` also works with a raw `StateGraph`.
- Without a decorator use
  `tg.add_typed_conditional_edges("decide", choose_approval, path_map=None,
  name=None)`: it compiles the router with the graph's schema/resources/context
  and applies the same `path_map` auto-build/validation. Already-wrapped typed
  routers are accepted as well.

### Outbox dispatchers on `TypedGraph`

`register_dispatcher(kind, fn)` maps an `OutboxAction.kind` to a handler;
`default_dispatcher(fn)` supplies a fallback. `dispatch(action)` runs the
selected handler (sync or async) and raises `MissingDispatcherError` when none
matches.

```python
tg.register_dispatcher("notify", send_email)
tg.default_dispatcher(fallback_handler)

report = tg.drain_outbox_sync(compiled, config)
# async:
report = await tg.drain_outbox(compiled, config)
tg.retry_failed(compiled, config)
```

`drain_outbox` / `drain_outbox_sync` / `retry_failed` delegate to the module
helpers using `self.dispatch`.

## 3. Dependency injection

`ResourceRegistry` is keyed by type, `ResourceKey`, or another validated key:

```python
registry = ResourceRegistry()
registry.register(LLM, real_llm)
registry.override(LLM, fake_llm)
registry.factory(DB, make_db, scope="run")   # "run" or "call"
```

Resolution order for a resource parameter: active `resource_scope` overrides →
static registry value → factory → LangGraph `Runtime.context` → `None` if
optional; otherwise `MissingResourceError`.

- `Injected[T]` / `Depends[T]` is the annotation alias that forces injection.
- `ResourceKey[T]("primary")` distinguishes multiple resources of one type.
- `scope="run"` caches the factory result for the current run scope;
  `scope="call"` creates it per node invocation. A sync node cannot resolve an
  async factory (`TypeError`); use an async node/graph for async factories.
- `context_schema=...` on `typed_node`/`TypedGraph` lets LangGraph
  `Runtime.context` satisfy resources by whole value, field, or `ResourceKey`
  name.
- `with resource_scope({Key: value}):` opens a per-run scope manually.
  `TracedGraph` opens one automatically when no outer scope is active, so
  run-scoped factories are shared across nodes of one traced run and do not
  leak across runs. An explicit outer `resource_scope` is preserved.
- Built-in injected values: `Runtime[Context]`, `RunnableConfig`,
  `StreamWriter`, `BaseStore`, and the per-invocation `Outbox` collector.

## 4. Channels, reducers and state

`Channel("name")` explicitly binds a parameter/return to a state field.
`Relate("relation")` sets the provenance relation for an input parameter
(default `derived_from`).

Built-in reducers live in `langtyped.state`:

- `append_reducer` appends values to a list channel;
- `provenance_reducer` stores provenance records keyed by deterministic id;
- `bounded_provenance_reducer(n)` keeps only the newest `n` provenance records;
- `outbox_reducer` merges outbox actions by deterministic id and enforces
  status transitions.

The library never changes your existing single/list field semantics; list
fields keep your reducers unless you opt into provenance/outbox fields.

### Declarative state with `@assistant_state`

Instead of remembering the reserved provenance/outbox fields, decorate a normal
`TypedDict`:

```python
from typing import TypedDict
from langtyped import assistant_state

@assistant_state(provenance_limit=40, outbox=True)
class SupportState(TypedDict, total=False):
    question: Question
    order: Order
    reply: Reply
```

- Adds optional `__langtyped_provenance__` (bounded reducer, default
  limit 100) and `__langtyped_outbox__` (`outbox_reducer`) channels while
  preserving your fields, `total`, `Required`/`NotRequired` metadata, class name,
  module and docstring.
- `provenance_limit=20`/`500` changes the bound; `provenance_limit=None` uses
  the unbounded deduplicating `provenance_reducer`; pass
  `provenance_reducer=callable(left, right)` for a custom reducer.
- `provenance=False` and/or `outbox=False` omit those channels. The outbox
  reducer itself stays the framework `outbox_reducer` (its dedupe/status rules
  are part of the outbox contract).
- `provenance="sidecar"` with `provenance_store=store` (a `ProvenanceStore`,
  SQLite path or PostgreSQL DSN) stores full content-addressed records in a
  sidecar (`SqliteProvenanceStore` / `PostgresProvenanceStore`); state and
  checkpoints only carry a tiny ledger of committed record heads. Inline
  limits/reducers are not used in sidecar mode.
- Internal provenance/outbox channels are marked with Pydantic
  `SkipJsonSchema`, so generated JSON schemas (LangGraph Studio, OpenAPI,
  `TypeAdapter(State).json_schema()`) expose only your business fields, while
  `invoke()`/checkpoints still contain the internal channels for queries.
- The result is a real `TypedDict` understood by LangGraph, mypy, `TypedGraph`,
  `typed_node`, `state_provenance` and `state_hash`; users never write the
  reserved field names. `@assistant_state` without parentheses works too.

## 5. Provenance and audit

Opt in with `@assistant_state(provenance_limit=40)` on your `TypedDict` (see
§4), or declare the hidden channel manually when integrating an existing schema:

```python
__langtyped_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]
```

Then `typed_node` records content-addressed artifact hashes, inputs, outputs,
`derived_from`/`Relate(...)` edges, and `Command` updates. Record ids are
derived from canonical content (not random task/checkpoint ids), so repeated
runs produce stable records and state fingerprints. When provenance is not
enabled, `typed_node` skips all reference hashing.

### Sidecar provenance for long-running graphs

Inline provenance is bounded and travels with state. For long chats, HITL and
checkpoint history use sidecar mode:

```python
from langtyped import SqliteProvenanceStore, assistant_state

store = SqliteProvenanceStore("provenance.db")

@assistant_state(provenance="sidecar", provenance_store=store, outbox=False)
class SupportState(TypedDict, total=False):
    question: Question
    reply: Reply
```

- `typed_node` writes a deterministic record `(id, node, inputs, outputs,
  parents)` to the store before returning the state update. State carries only
  `{"mode": "sidecar", "heads": [...]}`; parallel branches keep multiple heads
  until a join collapses them, and retries are idempotent.
- `state_provenance`, `provenance_report` and `verify_provenance` transparently
  load records reachable from the committed heads. Orphan records written
  before a failed/interrupted superstep are never referenced by state.
- `PostgresProvenanceStore(dsn, ...)` (in the optional `postgres` extra, also
  re-exported from `langtyped.postgres`) implements the same protocol;
  `open_provenance_store(path_or_dsn)` selects SQLite or PostgreSQL.
- Sidecar stores support `prune(max_age_days=..., keep_last=...)`. Pruning
  records still referenced by active threads breaks their lineage, so apply
  retention only beyond checkpoint/thread lifetimes.

Queries:

```python
from langtyped import (
    provenance_report,
    state_hash,
    state_provenance,
    verify_provenance,
    verify_state_hash,
)

view = state_provenance(state, State, Answer)   # or "answer" / a value
view.edges
view.value(view.target)
view.to_mermaid()

report = provenance_report(state, State, Answer)
report.to_dict()
report.to_json()        # canonical JSON
report.to_markdown()

assert verify_provenance(state, State, Answer)
assert verify_state_hash(state, State, state_hash(state, State))
```

`state_hash(state, State, include_provenance=True, exclude_fields=())`
hashes declared schema fields plus normalized/sorted provenance and outbox
records (for sidecar, the tiny heads ledger) while ignoring volatile runtime
ids and timestamps. `verify_state_hash` uses constant-time comparison.

## 6. Canonical hashing

`langtyped.hashing` defines the one canonical JSON profile used everywhere:

- sorted keys, compact separators, UTF-8, finite numbers only (`NaN`/`Infinity`
  raise `CanonicalizationError`);
- deterministic set ordering; support for Pydantic models (including nested
  models), dataclasses, enums, datetime/date/time and bytes;
- recursive transient exclusion: `transient_fields` class attribute on
  Pydantic models/dataclasses, or `field(metadata={"transient": True})` on
  dataclasses;
- `content_hash(value, domain=...)` returns bare sha256 hex;
  `domain_hash(domain, value)` returns `sha256:...`;
  `verify_domain_hash` uses `hmac.compare_digest`;
- mapping keys colliding after string conversion raise `CanonicalizationError`.

## 7. Record/replay and checkpoints

Model wrappers are normal `BaseChatModel` instances and can be injected through
`ResourceRegistry`:

```python
from langtyped import RecordingChatModel, ReplayChatModel

recorder = RecordingChatModel(real_model, "llm.jsonl", model_label="model-a")
replay = ReplayChatModel("llm.jsonl", model_label="model-a")
```

LLM calls are keyed by model label, messages, stop sequence and bound kwargs
(including normalized `bind_tools` schemas); responses preserve message
content, tool calls and usage metadata. A divergent prompt/key raises
`ReplayMiss` and never calls a live model.

Prefer langtyped's decorator over LangChain's `@tool` when defining tools:

```python
from langtyped import typed_tool

@typed_tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id."""
    return f"order:{order_id}"

# LangChain-compatible (StructuredTool subclass), works with create_agent/ToolNode.
agent_tools = [lookup_order]

# Built-in record/replay wrappers (no manual wrapper construction needed):
recorded_tool = lookup_order.recording("tools.jsonl")
replayed_tool = lookup_order.replaying("tools.jsonl")
```

`@typed_tool` infers a Pydantic args schema from the typed signature, uses the
docstring (or `description=`) as tool description, supports sync and async
functions, optional `args_schema=`, `name=`, `return_direct=`,
`response_format=`, tags/metadata, and returns a `TypedTool` that behaves like
a normal LangChain `StructuredTool`.

Manual wrappers remain available for existing LangChain `@tool` objects:

```python
from langtyped import RecordingTool, ReplayTool

recorded_tool = RecordingTool(my_tool, "tools.jsonl")
replayed_tool = ReplayTool(my_tool, "tools.jsonl")
```

Tool calls are keyed by `(tool name, normalized input)`, replayed FIFO for
repeated identical calls, replayed exceptions raise `RuntimeError` when
replayed, and mismatches raise `ReplayMiss`.

Reproducibility helpers:

```python
report = verify_run(lambda: graph.invoke(...), state_schema=State, repeat=2)
report.ok / report.hashes / report.assert_ok()

views = checkpoint_history(graph, config, state_schema=State, limit=10)
view = state_at_checkpoint(graph, config, checkpoint_id, state_schema=State)
```

`checkpoint_history` and `state_at_checkpoint` are read-only reads of LangGraph
`get_state_history`/`get_state`; they never execute nodes or dispatch outbox
actions. A nonexistent checkpoint returns `None`.

Limits: replay covers LangChain model/tool calls, not arbitrary network or
database side effects inside your own handlers. Deterministic external I/O,
reducer ordering and checkpoint storage remain application responsibilities.

## 8. Durable outbox

Add the outbox channel with `@assistant_state(outbox=True)` (see §4), or declare
the hidden field manually, then inject `Outbox`:

```python
@assistant_state(provenance=False, outbox=True)
class State(TypedDict, total=False):
    question: Question
    answer: Answer

def answer(question: Question, outbox: Outbox) -> Answer:
    outbox.act(
        "notify",
        key=f"notify:{question.text}",       # stable idempotency key
        payload={"to": "user@example.com"},
    )
    return Answer(text=question.text)
```

- `outbox.act(kind, key, payload=...)` and `outbox.enqueue(action)` record
  intents; the node performs no network/IO itself.
- Action ids are derived from canonical `(kind, key)`, so re-runs, retries, or
  parallel producers with the same key collapse to one intent.
- Actions commit atomically with the node state update (including
  `Command.update`). Actions collected before an exception or `interrupt()` are
  discarded.
- `dispatched` is terminal and cannot be reset by a re-emitted `pending`;
  `failed` is reset only by explicit `retry_failed` / `aretry_failed`.
- Dispatchers receive one `OutboxAction`; sync and async dispatchers are both
  supported. A dispatcher exception marks the action `failed` with incremented
  `attempts` and `error`, calls `on_error` if supplied, leaves other actions
  pending and re-raises (fail-loud).
- `drain_outbox_sync` / `await drain_outbox` process pending actions in creation
  order and persist status via `update_state`/`aupdate_state`; the graph must
  have a checkpointer.
- Helper APIs: `outbox_actions(state)`, `pending_outbox(state)`,
  `OutboxDrainReport(dispatched, failed, remaining)`,
  `flush_pending_actions[_sync]` aliases.

Delivery is **at-least-once**: a crash between an external send and writing
`dispatched` can re-send, so the external system must be idempotent on
`action.key`. `langtyped` owns no background scheduler or broker; run drain on
startup/timers and retry/backoff policy in your application.

## 9. ChatAssistant and FastAPI web routers

`langtyped.chat.ChatAssistant` is a full transport-independent assistant for
any compiled graph with a checkpointer. For `TypedGraph` the classmethod
`ChatAssistant.from_typed_graph(...)` removes compilation/state wiring boilerplate:

```python
from langtyped.chat import ChatAssistant

assistant = ChatAssistant.from_typed_graph(
    tg,
    # checkpointer=InMemorySaver(),  # defaults to ephemeral InMemorySaver for local demos
    input_builder=lambda turn: {"question": Question(text=turn.message)},
    # or: input_model=Question, input_field="question",
    # context_builder=lambda turn: RequestContext(user=(turn.request or {}).get("user")),
    trace_store="langtyped_traces.db",
    trace_name="support",
)
```

It compiles `tg`, wires `typed_graph`/`state_schema` automatically (outbox drain
and `state_hash` work out of the box), and returns a normal `ChatAssistant`. For
full control over an already compiled graph:

```python
assistant = ChatAssistant(
    graph.compile(checkpointer=InMemorySaver()),
    input_builder=lambda turn: {"question": Question(text=turn.message)},
    typed_graph=tg,               # optional: drains typed outbox after a turn
    state_schema=State,           # optional: adds state_hash to reply events
    trace_store="langtyped_traces.db",
    trace_name="support",
)
```

It handles session history, turn/thread ids, `ChatEvent` streaming (`stage`,
`question`, `approval`, `reply`, `error`), `ask(...)` interrupts and resume,
provenance counts, outbox draining and LangGraph traces. Public API:

- `async for event in assistant.stream(message, session_id, request={...})`
- `terminal = await assistant.invoke(message, session_id, request={...})`
- `async for event in assistant.answer(thread_id, approved=..., text=..., note=..., request={...})`
- `assistant.history(session_id)`, `assistant.clear(session_id)`,
  `assistant.has_pending(thread_id)`, `assistant.pending_kind(thread_id)`,
  `assistant.close()`

`ChatTurn` passed to `input_builder`/`context_builder` contains `message`,
`session_id`, `turn_id`, `thread_id` and the per-request `request: Mapping`.
Users/auth, extra context and metrics belong to those hooks and the app's
FastAPI routes.

`ChatAssistant` persists messages and pending HITL questions through
`session_store=` (default `InMemorySessionStore`; pass
`PostgresSessionStore(dsn)` or a `postgresql://` DSN via `open_session_store`).
`trace_store=` similarly accepts a SQLite path, a `postgresql://` DSN
(`PostgresTraceStore`) or a store instance; `Tracer` and the dashboard routers
accept the same DSN. For LangGraph checkpointing use
`langtyped.postgres.postgres_checkpointer(dsn)` (sync) or
`apostgres_checkpointer(dsn)` (async) with `from_typed_graph(...,
checkpointer=...)`; `session_store` and `checkpointer` together let a new
process resume pending HITL turns and session history from PostgreSQL.

Install the optional `web` extra for FastAPI integration
(`pip install 'langtyped[web]'` -> `fastapi`, `uvicorn`). FastAPI is imported
lazily; core `langtyped` stays usable without it. For a standard app use
`create_chat_app` (chat + trace routers + optional `/knowledge` + security
headers + lifespan):

```python
from langtyped.web import create_chat_app

app = create_chat_app(
    assistant,
    title="Northstar Support",
    static_dir="web",             # optional app-owned frontend
    trace_columns=[...],          # optional TraceColumn list
    knowledge=kb,                 # optional: adds /knowledge + /api/knowledge/*
    username="admin",             # optional Basic auth for trace/knowledge routers
    password="secret",
)
```

Or compose only the routers you need:

```python
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from langtyped.web import create_chat_router, create_trace_router

app = FastAPI(title="Northstar Support")
app.include_router(create_chat_router(assistant))
app.include_router(create_trace_router(assistant.store))
app.mount("/", StaticFiles(directory="web", html=True), name="web")
```

Default chat endpoints (`prefix="/api"`):
`POST /api/chat` (SSE `ChatEvent` frames), `POST /api/answer` (SSE HITL
resume), `GET /api/history`, `DELETE /api/session`, `GET /api/health`.
Override them via `ChatRoutes` or `prefix`; supply `request_factory` to build
per-request mapping (for `X-User` or verified auth). `create_trace_router`
provides the paginated `/api/traces` API (filters, sorting, aggregate
stats), configurable `TraceColumn` fields (`columns=[...]`), `/api/traces/export`,
review tags, sessions, `/api/prune`, SSE `/api/events` and the `/traces` +
`/sessions` UI, with optional HTTP Basic auth (`username`/`password`) and
mount-prefix/reverse-proxy aware links.

Frontends live in each example (`StaticFiles(...)`); the framework does not
impose a UI. See `examples/support_chat` and `examples/devops` for complete
FastAPI apps.

## 10. Interaction and streaming helpers

- `ask(request, response_model=..., kind=...)` wraps `interrupt()` with a typed
  request payload and validates the resumed value with Pydantic; resume with
  `Command(resume=value)` on the same thread/checkpointer.
- `emit(event)` and `parse_event(Event, chunk)` wrap LangGraph custom streaming
  (`stream_mode="custom"`) with typed Pydantic/dataclass events.
