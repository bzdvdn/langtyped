# Migrating from LangGraph

## 0. Progressive adoption levels

You never have to adopt a new runtime or hide your state dict. Pick the level
that solves today's problem; each next level is optional and keeps the previous
code working:

| Level | Change | What you get |
| --- | --- | --- |
| 0 | Keep `StateGraph`, wrap one handler with `typed_node` | typed inputs/outputs, Pydantic boundary validation, DI by annotation |
| 1 | Use `TypedGraph` + `@tg.node`/`@tg.router`/`tg.chain` | shared schema/resources/context, typed routes with auto `path_map`, contracts |
| 2 | Add tracing: `trace_graph`/`TracedGraph` or `langtyped dev` | local trace dashboard with typed I/O chips and HITL inbox |
| 3 | Add `@assistant_state` (`provenance_limit=...`, `outbox=True`) | provenance, replay hashes, durable outbox |
| 4 | Use `create_agent` + `ChatAssistant.from_agent` for new agents or `ChatAssistant`/`LangtypedIntegration` for web | LangChain agent bridge, SSE/HITL, budgets, evals, sidecar provenance/RAG |

Same handler, minimal diff:

```python
# before: raw StateGraph node
def answer(state: State) -> dict:
    return {"answer": Answer(text="A:" + state["question"].text)}

# after: one-line typed wrapper, same State/edges/checkpointer
from langtyped import typed_node
builder.add_node("answer", typed_node(answer_typed, state_schema=State))
```

For brand-new agents, start at level 4 with LangChain `create_agent` +
`ChatAssistant.from_agent` and `langtyped dev`; for existing graphs, start at
level 0 and stop whenever the remaining features are not needed. The native
state dict, `Command`/`Send`, `interrupt`, streaming and checkpointer remain
available at every level.


`langtyped` is incremental: you do not need to rewrite your `StateGraph`,
state schema, edges, checkpointer or existing raw nodes. The main entry point
is wrapping individual handlers with `typed_node`.

## 1. Before

```python
from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class State(TypedDict, total=False):
    question: Question
    answer: Answer


def answer(state: State) -> dict:
    return {"answer": Answer(text="A:" + state["question"].text)}


builder = StateGraph(State)
builder.add_node("answer", answer)
builder.add_edge(START, "answer")
builder.add_edge("answer", END)
```

## 2. After

```python
from langtyped import ResourceRegistry, typed_node


class LLM:
    def complete(self, prompt: str) -> str:
        return "A:" + prompt


registry = ResourceRegistry()
registry.register(LLM, LLM())


def answer(question: Question, llm: LLM) -> Answer:
    return Answer(text=llm.complete(question.text))


builder = StateGraph(State)  # same State, same edges
builder.add_node(
    "answer", typed_node(answer, state_schema=State, registry=registry)
)
builder.add_edge(START, "answer")
builder.add_edge("answer", END)
```

State schema and topology are unchanged. The node now receives only declared
typed artifacts/resources and returns a typed model.

## 3. Optional: consolidate shared config with `TypedGraph`

If several nodes share the schema, resources, context schema and outbox
dispatchers, `TypedGraph` removes repetition while still building a normal
`StateGraph`:

```python
from langtyped import TypedGraph
from langgraph.graph import END, START

tg = TypedGraph(State, registry=registry)
tg.factory(DB, make_db, scope="run")

@tg.typed_node
def retrieve(question: Question, db: DB) -> Evidence:
    ...

@tg.typed_node(name="answer")
def answer(evidence: list[Evidence], llm: LLM) -> Answer:
    ...

tg.add_edge(START, "retrieve").add_edge("retrieve", "answer").add_edge("answer", END)
graph = tg.compile(checkpointer=checkpointer)
```

Use `tg.builder` whenever you need raw nodes or LangGraph features not proxied
by the facade.

## 4. Preserve existing semantics

- **Fields stay the same type/collection.** A single field stays single; a list
  field keeps your reducer. If a return model maps to a list field, return a
  list (or use an explicit `Channel`).
- **Same-type fields need explicit channels.** Use
  `Annotated[Model, Channel("field")]` on parameters/returns when two state
  fields share a model type; ambiguity raises `ContractError` at node creation.
- **Optional inputs:** annotate `T | None` to receive `None` when the field is
  absent instead of `MissingInputError`.
- **Raw nodes remain allowed.** Mix `builder.add_node(...)` raw functions with
  `typed_node` wrappers in one graph.
- **Escape hatches stay native:** `Command`, `Send`, conditional edges/path
  maps, `interrupt()`, streaming and `InMemorySaver`/other checkpointers work as
  before. Typed `Command` returns can merge provenance/outbox updates
  automatically.

## 5. Add DI instead of globals/module state

```python
from typing import Annotated
from langtyped import Inject, ResourceKey
from langtyped.annotations import Injected

PRIMARY = ResourceKey[LLM]("primary")


def answer(
    question: Question,
    primary: Annotated[LLM, PRIMARY],
    fallback: LLM | None,          # optional resource -> None if absent
):
    ...
```

Use `ResourceRegistry.register/override/factory`, `context_schema` resources
for per-run LangGraph context, and `with resource_scope({...}):` for per-run
overrides and `scope="run"` factory caches. `TracedGraph` opens a run scope
automatically if none exists.

## 6. Optional: provenance in the existing schema

Add one state field (or decorate a new `TypedDict` with
`@assistant_state(provenance_limit=40)`) to enable deterministic provenance
records:

```python
from typing import Annotated, Any
from langtyped.state import provenance_reducer

class SupportState(TypedDict, total=False):
    ...
    __langtyped_provenance__: Annotated[
        list[dict[str, Any]], provenance_reducer
    ]
```

Query/audit results without changing graph execution:

```python
from langtyped.graph import provenance_report, state_provenance, verify_provenance

view = state_provenance(state, SupportState, Answer)
print(view.to_mermaid())

report = provenance_report(state, SupportState, Answer)
assert verify_provenance(state, SupportState, Answer)
```

For long-running graphs use `bounded_provenance_reducer(n)` to cap the journal.

### Optional: outbox instead of in-node I/O

If a node sends email/webhooks/payments, declare an intent instead of doing the
I/O in the handler. Add the channel manually or use
`@assistant_state(provenance=False, outbox=True)`:

```python
class SupportState(TypedDict, total=False):
    ...
    __langtyped_outbox__: Annotated[list[OutboxAction], outbox_reducer]
```

Inject `outbox: Outbox` and call `outbox.act(kind, key=..., payload=...)`.
After the graph run, drain committed actions with a dispatcher:
`drain_outbox_sync(graph, config, dispatcher)` or
`await drain_outbox(graph, config, dispatcher)`; retry failures with
`retry_failed(graph, config)`. Delivery is at-least-once: key the action
deterministically and make the external receiver idempotent.

## 7. Observability and evals

```python
from langtyped import Tracer
from langtyped.tracing import trace_graph

graph = trace_graph(graph, tracer=Tracer("traces.db"), name="support")
```

Add `Gate`/`BaselineGate` checks over `evaluate_graph(...)` reports in CI; see
[Operations](operations.md) for tracing, dashboard, OTLP and eval config
details.

## Migration checklist

- [ ] State schema and edges unchanged (except optional provenance/outbox fields).
- [ ] Each migrated node takes typed parameters and returns a typed model.
- [ ] Dependencies moved into `ResourceRegistry` / `context_schema`.
- [ ] Ambiguous types use explicit `Channel("field")`.
- [ ] `trace_graph`/`Tracer` connected; FastAPI trace dashboard/router verified if used.
- [ ] `evaluate_graph` + `Gate` + CLI gate wired into CI.
- [ ] Raw LangGraph nodes can remain alongside typed nodes.
- [ ] `pytest`, `mypy --strict`, `ruff` and example demos pass.
