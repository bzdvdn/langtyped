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

### Graph-level conveniences (`TypedGraph`)

```python
tg = TypedGraph(State, registry=registry)

@tg.node(metadata={"layer": "retrieve"})
def retrieve(question: Question) -> Evidence: ...

@tg.router
def route(evidence: Evidence) -> Literal["answer", "fallback"]: ...

tg.chain(START, "retrieve", END)          # sequential edges helper
contracts = tg.contracts()                # JSON-safe schema/nodes/edges/DI
tg.contracts_json()                       # JSON string for tooling
```

- `@tg.node` is the short alias of `@tg.typed_node`; it forwards native
  LangGraph `add_node` options (`metadata`, `retry_policy`, `timeout`,
  `error_handler`, `cache_policy`, `input_schema`, `destinations`).
- `@tg.router` aliases `@tg.typed_router`; `tg.chain(a, b, c)` adds edges
  between consecutive keys.
- `tg.contracts()` returns a JSON-safe description of the state schema
  (public JSON schema excludes internal provenance/outbox channels), typed
  node inputs/outputs (including `Depends` providers), routers/routes, edges,
  branches, registered resources and a `types` registry with nested structure
  summaries + JSON Schema for Pydantic models, `TypedDict`, dataclasses and
  enums; the dashboard renders it at `/contracts/` with clickable type chips
  (`Fields` / `JSON Schema` / `Used by`).
- `tg.chat(**kwargs)` builds a `ChatAssistant`; `tg.fastapi(...)` composes the
  full FastAPI app (`input_model=...`, `output_field=...`, `static_dir=...`);
  `tg.test_client(...)` returns a `GraphTestClient` (see §9/§12).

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
- `Annotated[T, Depends(provider)]` is FastAPI-style provider injection:
  `provider` may be sync/async, may itself take `Depends(...)`/`Injected`
  parameters (or `runtime`/`config`/`context`), and may be a sync/async
  generator: code before `yield` produces the value, code after `yield` runs as
  cleanup. `scope="run"` (default) caches per active run/resource scope;
  `scope="call"` resolves per node invocation. Nested dependencies are cleaned
  up in reverse order. Override providers with
  `resource_scope({provider: fake})` or `resource_scope({T: fake})`; async
  graphs/scopes use `async with aresource_scope():` so async generator cleanup
  is awaited.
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
from langtyped import assistant_state
from langtyped.state import SqliteProvenanceStore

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
from langtyped.graph import (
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

`state_hash(state, State, include_provenance=False, include_outbox=False,
exclude_fields=())` hashes declared business fields only by default, so replay
verification and chat fingerprints stay stable when provenance is enabled,
trimmed or when outbox actions are drained/compacted. Pass
`include_provenance=True`/`include_outbox=True`, or use
`audit_hash(state, State)`, to include normalized/sorted provenance and outbox
state (sidecar contributes its compact committed-heads ledger).
`verify_state_hash` accepts the same flags and uses constant-time comparison.
`provenance_report(...).audit_hash` records the audit fingerprint separately
from business `state_hash`.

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
from langtyped.replay import RecordingChatModel, ReplayChatModel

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
from langtyped.replay import RecordingTool, ReplayTool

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
  `compact_outbox(graph, config, keep_dispatched=100)` /
  `await acompact_outbox(...)` rewrite committed state with `Overwrite` (bypassing
  the reducer), drop oldest dispatched tombstones and strip dispatched payloads,
  while keeping all pending/failed actions;
  `compact_outbox_actions(actions, ...)` is the pure helper.
- Bound state growth at source with
  `@assistant_state(outbox=True, outbox_limit=100)`: the reducer keeps
  pending/failed actions plus only the newest `N` dispatched tombstones with
  empty payloads. Dropped tombstones expire the replay-dedupe window for very
  old producers; external idempotency on `action.key` remains mandatory.

Delivery is **at-least-once**: a crash between an external send and writing
`dispatched` can re-send, so the external system must be idempotent on
`action.key`. `langtyped` owns no background scheduler or broker; run drain on
startup/timers and retry/backoff policy in your application.

## 9. Testing helpers

`langtyped.testing` provides deterministic fault injection and a small scenario
runner over any compiled graph or callable (no API keys):

```python
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langtyped.testing import (
    Scenario,
    faulty_chat_model,
    faulty_tool,
    run_scenarios,
)

faulty_model = faulty_chat_model(real_model, fail_times=1, error=TimeoutError("model down"))
faulty_tool = faulty_tool(my_tool, fail_times=1, error=ValueError("tool down"))

report = run_scenarios(
    graph,
    [
        Scenario(
            "refund path",
            input={"question": {"text": "refund"}},
            expect={"answer": Answer(text="approved")},
        ),
        Scenario(
            "override DI for one case",
            input={"question": {"text": "refund"}},
            overrides={LLM: faulty_model},     # resource_scope override
            expect=lambda state: state["answer"].text.startswith("fallback:"),
        ),
        Scenario("model outage", input={...}, expect_error=TimeoutError),
    ],
)
report.assert_all_passed()
assert report.results[0].passed and report.to_dict()["ok"] is True
```

- `Scenario(name, input, expect=..., expect_error=..., overrides=..., config=...,
  assertions=..., metadata=...)`: `expect` is a partial top-level mapping,
  predicate callable or value; `assertions` are callables that may return
  `False` or raise; `expect_error` asserts a matching exception.
- `run_scenario` / `run_scenarios` sync; `arun_scenario` / `arun_scenarios`
  support async graphs/assertions. `ScenarioReport.assert_all_passed()` raises
  `ScenarioFailure`; results serialize via `to_dict()`.
- `faulty_chat_model(inner, fail_times=..., always_fail=..., error=...)` wraps
  any chat model; `scripted_chat_model([...])` returns LangChain's
  `GenericFakeChatModel`; `faulty_tool(tool, ...)` wraps any LangChain tool
  with deterministic sync/async failures. Faults count calls and inject errors
  once (`fail_times`) or always.

## 10. Run budgets

`RunBudget` sets optional limits for one logical run/turn:

```python
from langtyped import RunBudget
from langtyped.budgets import BudgetExceeded, BudgetGuard

guard = BudgetGuard(
    RunBudget(
        max_cost_usd=0.05,
        max_tokens=20_000,
        max_seconds=30,
        max_llm_calls=8,
        max_tool_calls=4,
    ),
    pricing=Pricing.default(),       # optional custom Pricing for cost limits
)
config = guard.with_callbacks({"configurable": {"thread_id": "t1"}})
graph.invoke({"question": Quarter(...)}, config)
guard.usage                            # BudgetUsage snapshot
with BudgetGuard(RunBudget(max_seconds=5)) as timed:
    ...                                # check() runs on exit even without callbacks
```

- A guard is a LangChain callback handler (`guard.handler`) attached via
  `guard.with_callbacks(config)` (composes with `Tracer` callbacks).
- LLM start/end callbacks count calls and token usage (cost via `Pricing`),
  tool starts count tool calls; exceeding a limit raises `BudgetExceeded`
  (`limit`, `used`, `maximum`, `usage`, `budget`). `max_seconds` is checked on
  callbacks, `check()` and context exit, so it is enforced at call/step
  boundaries plus end-of-turn.
- `BudgetGuard.reset()` starts a new measurement window; `usage` returns frozen
  `BudgetUsage(llm_calls, tool_calls, tokens, cost_usd, elapsed_seconds)`.
- `ChatAssistant(..., budget=RunBudget(...), pricing=...)` and
  `ChatAssistant.from_typed_graph(..., budget=...)` attach a fresh guard per
  turn; a budget breach becomes a `ChatEvent(kind="error")` and marks the trace
  error.

## 11. ChatAssistant and FastAPI web routers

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
review tags, sessions, `/api/prune`, SSE `/api/events`, `/api/hitl`,
`/api/contracts` and the `/traces` + `/sessions` + `/hitl` + `/contracts/` UI
(pass `contracts=tg` or rely on `create_chat_app`/`tg.fastapi` auto-wiring),
with optional HTTP Basic auth
(`username`/`password`) and mount-prefix/reverse-proxy aware links. Pass
`assistant=assistant` to `create_trace_router` (or use `create_chat_app`, which
wires it automatically) to populate the HITL inbox: `ChatAssistant.pending_questions(
session_id=None)` lists unresolved questions from `ChatSessionStore.list_pending`
with thread/session/kind/request/message/created_at.

Frontends live in each example (`StaticFiles(...)`); the framework does not
impose a UI. See `examples/support` (flagship), `examples/support_chat` and
`examples/devops` for complete FastAPI apps.

### Turning a trace into an eval case

`langtyped.evals.trace_to_case(trace, ...)` builds an `EvalCase` from a saved
trace (input/output payloads by default; optional `input_selector` /
`expected_selector` use `extract_value` rules; trace review tags are carried
over and trace id/name/status/session are stored in metadata).
`load_trace_case(store_or_dsn, trace_id, ...)` loads it directly. The CLI appends
or updates a JSON/JSONL dataset:

```bash
langtyped-eval case-from-trace --db langtyped_traces.db --trace-id "$ID" \
  --out evals/cases.json --case-id refund-golden --tag regression \
  --input-selector question --expected-selector answer
```

Then feed the dataset to `evaluate_graph` / `evaluate_async` and gate it with
`BaselineGate` for regression runs.

### Contracts UI and `langtyped dev`

```bash
langtyped contracts app:tg --json     # print contracts payload
langtyped dev app:tg --port 8000      # serves /contracts/, /traces, /hitl
langtyped dev app:tg --reload         # auto-reload via uvicorn factory
```

`langtyped dev` accepts a `TypedGraph` (serves contracts + trace dashboard),
a `ChatAssistant` (serves chat + traces + HITL + contracts), or any ASGI/FastAPI
app. The contracts page shows state fields, public JSON schema, typed nodes
with inputs/outputs/dependencies/routes, edges, branches, resources and
provenance/outbox modes; clicking any type chip opens the type inspector
(nested fields, JSON Schema, usages, enum values and defaults). `tg.test_client()`
compiles the graph with an
ephemeral `InMemorySaver`, applies DI overrides, optionally records traces and
offers `invoke`, `stream`, `resume`, `history`, `get_state`, `ainvoke`,
`astream` and `assert_state`.

### Embedding in an existing FastAPI app

Use `LangtypedIntegration` when the host app already owns `FastAPI()`, auth,
middleware, static files, `/docs` and lifespan. It only composes prefixed
routers; it never creates an app or mounts static files:

```python
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Request
from langtyped.web import LangtypedIntegration, compose_lifespan

integration = LangtypedIntegration(
    assistant,
    chat_prefix="/api/support",
    admin_prefix="/ops/langtyped",
    chat_dependencies=[Depends(require_user), Depends(attach_request_db)],
    admin_dependencies=[Depends(require_admin)],
    request_factory=lambda request: {"user": request.state.user},
    request_overrides=lambda request: {RequestDB: request.state.db},
)

@asynccontextmanager
async def host_lifespan(app: FastAPI):
    async with existing_resources(app):
        yield

app = FastAPI(lifespan=compose_lifespan(host_lifespan, integration))
app.include_router(integration.router)
```

- `integration.router` contains chat, trace, contracts and optional knowledge
  routes; `integration.routers` exposes them individually (`chat`, `trace`,
  `contracts`, `knowledge`) for selective mounting.
- `admin_prefix` controls trace/contracts/HITL UI+API paths; `chat_prefix`
  controls `/chat`, `/answer`, `/history`, `/session`, `/health`.
- Auth is the host app's: pass its `Depends(...)` via `chat_dependencies` /
  `admin_dependencies` / `knowledge_dependencies` (or use `username`/`password`
  Basic auth for standalone tools).
- `request_factory` builds the JSON-safe `ChatTurn.request` mapping (user
  scope/auth claims); `request_overrides` returns arbitrary per-request objects
  (DB session, tenant client, ...) that enter `aresource_scope(overrides)` for
  that turn, including HITL `answer` turns. They are never persisted in history
  or pending state.
- Direct `ChatAssistant.stream/invoke/answer` calls also accept `overrides=`;
  `create_chat_router(..., request_overrides=...)` wires them from FastAPI
  requests.
- `integration.lifespan()` closes owned resources on shutdown;
  `compose_lifespan(existing_lifespan, integration, ...)` composes it with the
  host lifespan. `close_assistant=` / `close_trace_store=` control ownership.
- `create_contracts_router(contracts, prefix=..., page_path=..., api_path=...,
  include_ui=True)` mounts contracts alone (no trace dashboard) in an existing
  app; trace pages hide the Contracts sidebar link unless contracts are
  actually mounted (`show_contracts_link=True` when they are separate).
- Calling a typed graph from a custom existing endpoint:
  `async with aresource_scope({DB: db}): await graph.ainvoke(...)` or pass
  `context=` for `context_schema`/`Runtime[Context]`; use `astream` + SSE for
  streaming and `ChatAssistant`/checkpointer for HITL.

See `examples/existing_fastapi` for a host app with Bearer auth, admin token,
request-scoped DB override, HITL and its own lifespan.

## 12. Interaction and streaming helpers

- `ask(request, response_model=..., kind=...)` wraps `interrupt()` with a typed
  request payload and validates the resumed value with Pydantic; resume with
  `Command(resume=value)` on the same thread/checkpointer.
- `emit(event)` and `parse_event(Event, chunk)` wrap LangGraph custom streaming
  (`stream_mode="custom"`) with typed Pydantic/dataclass events.

## 13. LangChain `create_agent`

`langtyped` does not add another agent facade. Use LangChain 1.x
`create_agent` for the agent loop and connect the compiled graph to
`ChatAssistant.from_agent(...)` for sessions, SSE events, traces, budgets and
HITL:

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from langtyped import ChatAssistant, tool
from langtyped.web import create_chat_app

@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by id."""
    return f"{order_id}: delivered"

@tool
def issue_refund(order_id: str) -> str:
    """Issue a refund."""
    return f"refunded:{order_id}"

graph = create_agent(
    "openai:gpt-4.1-mini",
    tools=[lookup_order, issue_refund],
    system_prompt="Use lookup_order for orders; ask approval before refunds.",
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True})],
    checkpointer=InMemorySaver(),  # use a durable checkpointer in production
)
assistant = ChatAssistant.from_agent(graph, trace_store="traces.db")
app = create_chat_app(assistant)  # chat SSE + /traces + /hitl
```

- `ChatAssistant.from_agent(graph, ...)` requires a graph compiled with a
  checkpointer; it supplies message-based `input_builder`, extracts
  `structured_response` or the final AI message, and accepts custom
  `input_builder=`/`reply_extractor=` overrides.
- HITL: LangChain `HumanInTheLoopMiddleware` interrupts become typed
  `ChatEvent(kind="approval")`; resume with
  `assistant.answer(thread_id, approved=True)` (or `approved=False, note=...`)
  or pass raw LangChain `value={"decisions": [...]}`. The underlying graph
  keeps native `Command(resume=...)` semantics.
- Structured output: `create_agent(..., response_format=Reply)` exposes
  `structured_response`; the assistant's reply payload contains its JSON dump
  and `message` uses its `text` field when present.
- `@tool` is a friendly drop-in alias for `typed_tool`; tools remain normal
  LangChain `StructuredTool` objects usable in `create_agent`.
- `create_chat_app(assistant)` composes chat + traces + HITL;
  `langtyped dev main:assistant` does the same for a module-level
  `ChatAssistant`.
- `scripted_agent_model([...])` in `langtyped.testing` runs tool-calling agent
  tests and the offline `langtyped demo` without API keys.
- `langtyped new agent my-agent` scaffolds `pyproject.toml`, `main.py`
  (`create_agent` + `ChatAssistant.from_agent`), `tools.py`, `tests/`,
  `.env.example`, `Dockerfile`, README, `AGENTS.md`; `langtyped doctor` checks installed
  extras and provider env vars; `langtyped demo` shows an offline tool call +
  trace.

## 14. ToolCatalog

For agents with many tools, `ToolCatalog` keeps base tools visible while
deferring large or sensitive tool groups until the model asks for them. It works
with normal LangChain `BaseTool` objects (including `@tool` / `typed_tool`):

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langtyped import DeferredToolGroup, ToolCatalog, tool

@tool(metadata={
    "title": "Issue refund",
    "group": "billing-mutating",
    "tags": ["billing", "mutating"],
    "keywords": ["refund", "money"],
    "when_to_use": "when a customer asks for a refund",
    "mutating": True,
    "requires_approval": True,
})
def issue_refund(order_id: str) -> str:
    """Issue a refund (approval-gated)."""
    return f"refunded:{order_id}"

catalog = ToolCatalog(
    tools=[lookup_order],
    groups=[DeferredToolGroup(
        group_id="billing-mutating",
        display_name="Billing mutations",
        description="Refunds and billing changes",
        tool_names=["issue_refund"],
        loader=lambda: [issue_refund],
        tags=("mutating",),
        keywords=("refund",),
    )],
)

graph = create_agent(
    model,
    tools=list(catalog.visible_tools().values()),
    middleware=[catalog.middleware()],
    system_prompt="Use tools carefully.\n\n" + catalog.render_prompt(),
    checkpointer=InMemorySaver(),
)
```

- Base tools are visible immediately; deferred group tools stay hidden until
  loaded. `catalog.visible_tools()` returns base/activated tools plus built-ins:
  - `search_tools(query, group?, tags?, include_schema?, limit?)` — compact
    metadata records, schemas optional;
  - `load_tools(group_id, tool_names?)` — activates a group or selected tools;
  - `invoke_tool(name, arguments)` — resolves base, loaded, lazy or
    resolver-provided tools by name and executes them (also works with a static
    `create_agent(tools=...)` list).
- `catalog.middleware()` returns a LangChain `AgentMiddleware` that refreshes
  model-visible tools each call and resolves newly loaded tools during tool
  execution; an optional `selector(message) -> ToolFilter` hides unrelated
  groups per question.
- Direct Python helpers: `catalog.search/search_result`,
  `await catalog.load(...)`, `catalog.load_sync(...)`,
  `await catalog.ainvoke_tool(...)`, `catalog.invoke_tool_sync(...)`,
  `catalog.resolve/peek`, `catalog.fork()`, `catalog.render_prompt()`.
- Metadata can live in `tool.metadata` (or attributes): `title`, `group`,
  `tags`, `keywords`, `when_to_use`, `mutating`, `requires_approval`,
  `visible_to_llm`. `ToolFilter(groups=..., include_tags=..., exclude_tags=...,
  include=..., exclude=...)` controls visibility; built-ins stay visible.

## 15. MCP adapter (`mcp` extra)

The optional `mcp` extra exposes the same assistant or graph over the Model
Context Protocol without replacing the HTTP routers: `assistant.mcp()` wraps an
existing `ChatAssistant`, and `tg.mcp(...)` builds one from a `TypedGraph`
using the same input/session/trace options as `tg.fastapi()`.

```bash
pip install 'langtyped[mcp]'
```

```python
from langtyped import ChatAssistant

assistant = ChatAssistant.from_agent(graph, trace_store="traces.db")

# Same assistant can back HTTP routers and MCP:
# app = create_chat_app(assistant)
server = assistant.mcp(
    name="support-mcp",
    tool_name="chat",
    answer_tool_name="answer",
    session_id="default",
)
server.run(transport="stdio")          # or "streamable-http"
```

From a `TypedGraph`:

```python
server = tg.mcp(
    input_model=Question,
    output_field="answer",
    trace_name="support",
    port=8765,
)
server.run(transport="streamable-http")
```

The returned FastMCP server registers:

- `chat(message, session_id="default")` — sends one user message through
  `ChatAssistant.invoke(...)` and returns a JSON-safe dict with `status`
  (`"reply"`, `"approval"` or `"question"`), `message`, `session_id`,
  `thread_id`, `trace_id` and the reply payload; failures become MCP tool errors.
- `answer(thread_id, approved=None, text="", note="", value=None)` — resumes a
  pending HITL approval (`approved=True/False`, optional `note`) or
  clarification (`text` or raw `value`) with native LangGraph `Command(resume=...)`.
- `langtyped://contracts` (read-only JSON resource) — when the assistant is
  backed by a `TypedGraph` (or `contracts=provider` is passed), returning
  `provider.contracts()` including schemas, nodes, edges and the type inspector.

Options:

- `name=` defaults to `assistant.trace_name`; `instructions=` defaults to a
  short usage hint.
- `tool_name=` / `answer_tool_name=` rename tools; `session_id=` changes the
  default session.
- `contracts=` overrides the contracts provider; extra keyword arguments (`host`,
  `port`, `streamable_http_path`, `stateless_http`, ...) are forwarded to
  FastMCP.
- `tg.mcp(...)` accepts the same conversation options as `tg.fastapi()`
  (`input_builder`/`input_model`/`input_field`, `output_field`, `checkpointer`,
  `trace_store`, `trace_name`, `session_store`, `budget`, `pricing`) plus
  server arguments.

HITL over MCP is a two-call flow: `chat` returns `status="approval"` (or
`"question"`) with `thread_id` and `request`; pass that `thread_id` to `answer`
to resume and receive the final `reply`. The graph keeps its checkpointer and
native interrupt semantics. When embedding in an existing ASGI host, mount
`server.streamable_http_app()` together with its lifespan; core imports stay
free of `mcp` until one of these methods is called.

## 16. Composable state schemas (`compose_state`, `agent_state`)

LangGraph state stays a native `TypedDict` with `Annotated` reducers.
`compose_state(...)` and `agent_state(...)` are composition helpers: they merge
your base schema with reusable `StateExtension` objects (including plugin state
schemas) and return a normal `TypedDict` usable with `TypedGraph`, `typed_node`,
checkpointers, Studio and LangChain middleware.

```python
from typing import TypedDict

from langtyped import compose_state, StateExtension, StateFieldSpec
from langtyped.state import append_reducer, outbox
from langtyped.state.extensions import provenance


class ChatState(TypedDict, total=False):
    question: Question
    answer: Answer


class TodoExtension(StateExtension):
    namespace = "todo"

    def fields(self):
        return {
            "items": StateFieldSpec(list[str], metadata=(append_reducer,)),
            "active": StateFieldSpec(bool),
        }


State = compose_state(
    ChatState,
    provenance(limit=20),
    outbox(),
    TodoExtension(),
)
tg = TypedGraph(State)
```

- `StateExtension.fields()` returns `{field_name: StateFieldSpec}` (a plain
  annotation value is also accepted). `StateFieldSpec(annotation, required=...,
  metadata=(...))`; `required` defaults to `False` (optional extension field),
  `True` makes it required, `None` follows the base TypedDict `total=`.
- `namespace = "todo"` prefixes fields as `todo__items` / `todo__active`.
- Base fields, `total`, `Required`/`NotRequired`, module/name/docstring and
  reducer metadata are preserved. Duplicate field names with identical
  definitions are idempotent; differing definitions raise `ContractError`.
  Invalid names/namespaces raise `ContractError`; non-TypedDict bases raise
  `TypeError`.
- A plugin TypedDict state schema can be passed directly
  (`compose_state(ChatState, PluginState)`) or as
  `TypedDictExtension(PluginState, namespace="plugin")`; its required/optional
  metadata and reducers are preserved.
- Built-in extension factories:
  - `provenance(mode=True | "inline" | "sidecar", *, limit=100, reducer=None, store=None)`
    — same semantics as `@assistant_state` provenance; sidecar mode opens the
    store at composition time;
  - `outbox(enabled=True, *, limit=None)` — hidden outbox channel, optional
    bounded dispatched tombstones via `limit=N`.
- `@assistant_state(...)` remains a convenience wrapper over
  `ProvenanceExtension`/`OutboxExtension`; it still replaces/drops reserved
  internal channels and preserves existing behavior. `compose_state` keeps
  conflicts strict instead of silently replacing fields.
- Hidden built-in channels carry `SkipJsonSchema` and stay out of generated
  JSON input/output schemas while remaining in state/checkpoints for
  provenance/outbox queries.

### LangChain `create_agent` integration

`agent_state(...)` starts from LangChain's `AgentState` (preserving `messages`,
`jump_to`, `structured_response` and their reducers), optionally merges an
explicit `base=` user TypedDict (base fields win conflicts against
`AgentState`), applies extensions, and optionally specializes
`structured_response` with `response_format=`:

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langtyped import agent_state
from langtyped.state import outbox
from langtyped.state.extensions import provenance

State = agent_state(
    provenance(limit=20),
    outbox(),
    TodoExtension(),
    response_format=Reply,
    name="SupportAgentState",
)
graph = create_agent(
    model,
    tools=[...],
    state_schema=State,
    response_format=Reply,
    checkpointer=InMemorySaver(),
    middleware=[...],
)
```

- Extensions can be positional or passed as `extensions=[...]` (not both).
- `create_agent` still merges middleware `state_schema` fields (for example
  `TodoListMiddleware` adds `todos`); LangGraph checkpointing, native
  `Command`/`interrupt` and structured output remain unchanged.
- Hidden langtyped channels stay hidden from the compiled graph's input/output
  JSON schema; plugin extension fields and reducers work in middleware hooks.
- `agent_state` imports LangChain lazily and requires the `langchain` extra.

## 17. Production parity: sessions, observability, tools, MCP and knowledge

These additive capabilities close production gaps while keeping langtyped a thin
layer over LangGraph/LangChain; all old defaults stay compatible. The package
root exports only the core graph/DI/chat/tracing surface; optional/domain APIs
are imported from their own packages (for example `langtyped.knowledge`,
`langtyped.mcp`, `langtyped.metrics`, `langtyped.web`, `langtyped.evals`,
`langtyped.tools.middleware`).

### Stable sessions, transport hooks and hard turns

- `ChatAssistant(..., thread_mode="session")` gives a session a deterministic
  thread id (`[scope:]session_id`), serializes turns per session with an async
  lock, passes `turn.history`/`turn.state` (prior graph state) into custom
  builders, and guards against a new turn while a HITL question is pending
  (`ValueError`). The default remains `thread_mode="turn"` for compatibility;
  `clear(session_id)` / `aclear(session_id)` clear history and best-effort
  delete checkpoint threads.
- Trace/pending request payloads can be filtered with
  `request_filter=`/`exclude_request_keys=` and `persist_context=False`;
  secret keys are redacted from pending records and traces.
- `reply_metadata_builder(values, payload)` adds metadata (for example a
  structured contract) to the reply event and stored assistant history item.
- Custom `emit({"kind": "status", "message": ..., "data": {...}})` events keep
  their `kind`/`message`/`data` and extra fields; legacy stage dicts still emit
  `kind="stage"`.
- `ChatRoutes(chat="/chat", message_field="message",
  chat_message_field="query", stream_message_field="message", ...)` lets JSON
  and SSE endpoints use different wire fields; `sse_encoder`, `json_builder`
  and `history_projector` hooks customize SSE frames (one or many named
  `SseFrame`s), terminal JSON shape and history shape. `create_chat_app` / the
  router also mount optional readiness (`/api/ready`) and metrics (`/metrics`
  via `metrics=`) routes.
- `ChatAssistant(..., session_history_limit=N)` bounds stored history per
  session for the default/PostgreSQL session stores; `pending_ttl_seconds=`
  expires stale HITL questions and `assistant.prune_pending()` removes them
  explicitly (`InMemorySessionStore`/`PostgresSessionStore` also accept both
  options and expose `prune_pending()`). For real semantic compaction pass a
  sync or async `history_compactor=callable(items) -> items` (optionally with
  `history_compact_threshold=N`, `history_token_budget=N` and
  `history_token_counter=...`), use `compact_history(session_id)` for sync
  compactors or `await assistant.acompact_history(session_id)` for both.
  Built-ins in `langtyped.chat`: `SummaryHistoryCompactor` (deterministic
  offline summary), `TokenBudgetHistoryCompactor` (token heuristic + iterative
  shrinking) and `ModelSummaryCompactor` (async LangChain model summary with
  deterministic fallback). Stores implementing `replace_history` (in-memory
  and PostgreSQL) persist the compacted list atomically, compactor failures
  are logged and isolated.
- `ChatAssistant(..., turn_timeout=seconds)` (or `RunBudget.max_seconds`)
  enforces a hard deadline; `asyncio.timeout` cancels the in-flight graph
  stream and yields an error event with
  `data={"timeout": true, "cancelled": false, ...}`. Cancellation through
  `cancel_run(...)` yields the same terminal error contract with
  `data={"cancelled": true, "cancel_reason": ...}` and stores trace status
  `cancelled`; timeouts store trace status `timeout` with
  `metadata.timeout=True`. Cancellation is cooperative: async graph/tool waits
  stop at the next await, while a blocking synchronous node cannot be
  interrupted until it returns. `assistant.active_runs()`,
  `assistant.cancel_run(run_id|session_id|thread_id)` and
  `await assistant.shutdown(timeout)` expose the process-local registry for
  readiness/cancel/graceful shutdown. `drain_in_flight_turns(assistant,
  timeout=...)` is the standalone helper.
- Async outbox dispatchers are awaited by `ChatAssistant` turns; a custom
  `outbox_drainer=` hook can replace the default drain.

### Metrics and structured logging

```python
from langtyped import TraceLimits, Tracer
from langtyped.logging import configure_app_logging, get_logger
from langtyped.metrics import create_metrics_router, Metrics, MetricsTracer
from langtyped.tracing import CompositeTracer

metrics = Metrics()
tracer = CompositeTracer(
    [Tracer(store, limits=TraceLimits(max_spans=500, max_data_chars=2000)),
     MetricsTracer(metrics)],
    limits=TraceLimits(max_spans=500, max_data_chars=2000),
)
app.include_router(create_metrics_router(metrics))
configure_app_logging(json=True, service="support", environment="prod")
get_logger("worker").info("ready")
```

- `Metrics` supports typed `counter`/`gauge`/`histogram` and dynamic
  `increment`/`observe`/`render`/`reset`; `render_prometheus()` emits
  Prometheus text (0.0.4) and `snapshot()` returns JSON-safe values.
  `MetricsTracer` records trace/span/tool/LLM counters and durations, LLM token
  usage (`prompt`/`completion`/`total`) and `cost_usd`, LLM/tool errors, and
  implements `record_trace`/`on_trace` for `CompositeTracer`.
  `ChatAssistant(..., metrics=metrics)` also records `chat_turns_total`,
  `active_runs`, `budget_exceeded_total`, `chat_timeouts_total`,
  `chat_cancellations_total`, `outbox_drains_total` and `outbox_actions_total`.
  `create_metrics_router` serves `/metrics` without auth; expose it on your own
  router/auth policy.
- `langtyped.logging` provides `configure_logging(...)`,
  `configure_app_logging(settings_or_kwargs, stream=...)`,
  `get_logger(name)`, `JSONFormatter`/`SerilogJSONFormatter` (Serilog level
  names like `Information`), `ContextFilter`, `bind_request_fields(...)` and
  `bind(...)`. `web.RequestContextMiddleware` reuses `X-Request-Id` (or
  generates one, echoed in the response), derives `trace_id` from W3C
  `traceparent`/`X-Trace-Id` (fallback to request id), and binds request fields
  for every log line.

### Tracing production parity

- `TraceLimits(max_spans=..., max_refs_per_span=..., max_llm_calls_per_span=...,
  max_operations_per_span=..., max_data_chars=..., max_decisions=...)` caps a
  trace; dropped spans/data mark `metadata.trace_truncated=True` and payloads
  are clipped to `max_data_chars`. Span `reads`/`writes` lists are capped by
  `max_refs_per_span`, `operations` by `max_operations_per_span`, and
  `decisions` lists by `max_decisions` (on spans and trace metadata).
- `Tracer(store, limits=..., background=True, scope="stage:inner")`; background
  writes use a daemon worker (`flush()`, `await aclose()`). `CompositeTracer`
  fans out lifecycle hooks (`on_generation_start`, `on_llm_delta`,
  `on_agent_start`, `on_agent_retry`, `on_tool_start`, `on_tool_end`,
  `on_commit`) to every sink, isolates failing sinks, and delivers completed
  trace details to observers such as `MetricsTracer`. Write/tracing failures
  and bad sinks are logged, never allowed to fail the business call.
- `Tracer.trace(..., scope=...)` stores `metadata.scope` and
  `TraceStore`/`PostgresTraceStore` accept `max_runs=`, `column_scan_limit=`,
  `max_session_runs=` plus `scope=` filters on `query_traces`/`list_traces`;
  trace web routes accept `?scope=`.
- `TraceColumn` accepts reactifact aliases `agent=`, `type=Model`,
  `direction="read"|"write"` and `scope="run"` in addition to `span=/kind=`
  and `input/output/metadata/any`; typed artifact columns read spans'
  `reads`/`writes` JSON refs (`data_type`/`type` + `data`), so MCP columns such
  as `TraceColumn(label="MCP tool", field="tool", agent="mcp",
  type=McpToolCall, direction="write")` work.

### Tool DI and ToolLoop middleware

- `@tool`/`typed_tool` hides injected parameters (`Annotated[T, Inject()]`,
  `Depends(...)`, `ResourceKey`, optional plain classes with
  `inject_plain_classes=True` or values present in an active/bound
  `ResourceRegistry`) from the model JSON schema; resolves sync/async with
  generator cleanup. Tool metadata (`title`, `group`, `tags`, `keywords`,
  `when_to_use`, `mutating`, `requires_approval`, `schema_version`,
  `max_observation_chars`, `keep_recent_observations`) is exposed on
  `TypedTool` properties and catalog records.
- Use `with use_resources(registry):` or `@tool(resources=registry)` to bind
  collaborators; `ToolCatalog(..., resources=registry)` and
  `ChatAssistant(..., resources=registry)` do this per call/turn, including
  `CatalogMiddleware` tool execution.
- `ToolLoopMiddleware(max_observation_chars=16_000,
  keep_recent_observations=2, max_rounds=None)` is a LangChain middleware for
  `create_agent`: truncates model-facing `ToolMessage` results (per-tool
  metadata override wins), folds older observations into compact summaries
  before each model call, and after `max_rounds` tool rounds forces a final
  no-tools answer. Both `CatalogMiddleware` and `ToolLoopMiddleware` live in
  `langtyped.tools.middleware` (an optional LangChain extra import), not in the
  slim package root.

### Generic MCP tools, auth and tracing

```python
from langtyped import TraceLimits, Tracer
from langtyped.mcp import (
    build_mcp_trace_config,
    create_mcp_server,
    mcp_columns,
    McpAuthMiddleware,
    MCPTraceConfig,
)

server = create_mcp_server(
    [search_tool, get_plugin_tool],
    name="support-mcp",
    tracing=build_mcp_trace_config(
        tracer, context=MCPTraceContext(scope="mcp:prod:inner", session_id="mcp:u1")
    ),
)
# auth stays app-owned: no JWT dependency in langtyped core
app = build_mcp_http_app(server, auth=verifier)  # or wrap with McpAuthMiddleware
```

- `create_mcp_server` accepts a `ChatAssistant`, a sequence of LangChain/typed
  tools, or both; tool schemas are preserved, DI/resource resolution works,
  exceptions become clean `ToolError`s, and `build_mcp_http_app(..., auth=...)`
  builds the streamable HTTP ASGI app (without mutating the server's settings).
  FastMCP `Context` metadata is propagated to tool bodies through
  `current_mcp_context()`/`current_mcp_request_info()` (and
  `bind_mcp_context(...)` for tests), and request id/transport/protocol/client/
  session metadata is written into MCP traces, including `chat`/`answer` when
  `tracing=` is configured. The real streamable HTTP endpoint works end-to-end
  with `McpAuthMiddleware`/`auth=` and `MCPTraceConfig`; note that MCP stateless
  HTTP does not resend initialization client info, so `client_name`/
  `client_version` are populated only for stateful sessions (request id,
  transport and protocol version are always available); stateful streamable
  HTTP coverage verifies client name/version and session id in trace metadata.
- `McpAuthMiddleware(app, verifier=..., required=True, allow_anonymous=False)`
  extracts `Authorization: Bearer`, accepts sync/async verifiers returning a
  `McpPrincipal`/claims mapping/truthy value, returns 401/403 JSON, and binds
  `current_mcp_principal()`, `current_mcp_token()`, `current_mcp_claims()` (or
  `bind_mcp_principal(...)` in tests).
- MCP tracing (`MCPTraceConfig`/`build_mcp_trace_config`) records one trace per
  tool call with `scope`/`session_id` context, redacts sensitive argument keys
  (`token`, `secret`, `password`, `api_key`, ...), bounds output/artifact size,
  writes an `McpToolCall` JSON artifact into span metadata (`writes`), classifies
  JSON `{"error": ...}` results and exceptions as error traces, and works with
  `mcp_columns()`.

### Knowledge archive, Qdrant, EmbeddingSpec and refresher

- `SqliteDocumentArchive`, `PostgresDocumentArchive`, `InMemoryDocumentArchive`
  and `DocumentArchiveStore` store full `Document`s (sections + metadata) by
  `(source_id, uri)` for exact reads. `KnowledgeBase(..., archive=archive)`
  writes ingested documents and reconciles stale URIs; `Document.id`/`.content`
  are aliases for `uri`/`to_text()`.
- `EmbeddingSpec` builds OpenAI-compatible or optional LangChain provider
  embedders (retries/backoff/pacing/anonymous local endpoints, `from_mapping`,
  `from_env`, `build`, `build_required`, `describe`); `ProviderEmbedder` adds
  concurrent batch embedding (`max_concurrency`, thread pool for sync
  providers and a semaphore for async ones) and dimension validation;
  `FileEmbeddingCache` is a persistent shelf cache.
- `KnowledgeBase.aingest(...)`/`aingest_connector(...)` are async-native:
  connector fetch/listing, async embedders, index `a*` methods and archive
  writes are awaited without blocking the event loop or falling back to sync
  `ingest`.
- `QdrantIndex(url, collection, dimensions=..., api_token=..., state_path=...)`
  implements the sync `Indexer` contract over Qdrant REST (collection
  auto-create, dense search, server-side text-index candidate keyword search
  with bounded fallback, reconcile, delete, `document_hashes`, `count`,
  `source_ids`/`source_counts`). A memory/SQLite sidecar (`state_path=` /
  `state_index=`) persists metadata/signatures, listing fingerprints and the
  sync-job journal; pass `state_path="postgresql://..."` or
  `state_index=PostgresKnowledgeState(dsn)` for a shared multi-worker ledger,
  otherwise keep one writer per sidecar file; PostgreSQL sidecar mutations are
  transactional. Chunk metadata `acl` is filtered by `principals=` on
  `search`/`keyword_search`. `KnowledgeBase` adds an ACL policy
  (`acl_principals=`, `acl_required=`, `acl_allow_public=`, `acl_overfetch=`)
  so searches apply caller principals by default, fail closed when identities
  are missing, and overfetch candidates for legacy indexes without native
  `principals` support. `KnowledgeBase(..., metrics=metrics)` exports ingest/
  search counters, retrieval duration, and connector run/duration metrics.
  `KnowledgeBase(index=QdrantIndex(...))` works directly.
- `KnowledgeRefresher(refresh_fn, interval_seconds=..., run_on_start=...)`
  serializes refreshes with one asyncio lock, exposes `running`/`scheduled`/
  `last_result`/`last_error`, and handles cancellation on `aclose()`.
  `KnowledgeResources`/`SharedKnowledgeState` hold process-shared collaborators.

### ScenarioLab, dataset evals and gates

```python
from langtyped import ScenarioLab
from langtyped.evals import aevaluate, Dataset, Example, Feedback, summary_pass_rate

lab = ScenarioLab(tg, mode="record", recording_path="calls.jsonl")
lab.fail_resource(Service, TimeoutError("down"), method="lookup", times=1)
result = await lab.run({"question": {"text": "hi"}})
session = lab.scenario()
await session.turn({"question": {"text": "next"}})

report = await aevaluate(
    Dataset.from_list([Example(id="e1", inputs={"q": "hi"},
                               reference_outputs={"answer": "ok"})]),
    target=lambda inputs: {"answer": "ok"},
    evaluators={"correctness": lambda inp: Feedback("correctness", 1.0)},
    summary=[summary_pass_rate(1.0)],
)
report.assert_passed({"correctness": 1.0})
```

- `ScenarioLab` runs a `TypedGraph`, compiled graph, `ChatAssistant` or callable
  with isolated errors, trace capture/tool calls, `mode="record"|"replay"` chat
  model wrapping, `fail`/`fail_tool`/`stub_tool`, `fail_resource`/
  `stub_resource` (per-method/times/when/delay), `run`/`run_sync` and
  checkpoint-sharing multi-turn `scenario().turn(...)`. Tool stubs/faults wrap
  real tool objects in `ToolNode`s of compiled `create_agent` graphs (stub text
  is actually returned), and record/replay wraps chat models captured in graph
  closures even without a `ResourceRegistry`, restoring originals after each
  run; concurrent runs sharing the same target/graph are serialized so these
  in-place patches cannot race. `@scenario(name=...)`/`collect(modules)` register
  scenario functions; `mode_from_env()` reads
  `LANGTYPED_SCENARIO_MODE`/`SCENARIO_MODE`.
- `langtyped.evals` dataset compatibility adds `Example`, `Dataset`
  (`from_list`/`from_file`), `EvalInput`, `Feedback`, `Evaluator`,
  `aevaluate`/`evaluate_dataset`, `summary_pass_rate`/`summary_mean`,
  `assert_eval` and `from_metric` returning a `DatasetEvalReport` with
  `.scores`, `.results`, `.summaries`, `.passed({metric: threshold})`,
  `.assert_passed(...)`, `.render()` and `.to_dict()`. The existing case-based
  `evaluate`/`Gate`/`BaselineGate`/`langtyped-eval` flow is unchanged.
