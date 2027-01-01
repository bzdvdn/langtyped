# Northstar Support — FastAPI web chat with HITL approval

> This is the minimal stepping-stone example. For the full flagship version
> with parallel policy retrieval, bound/TTL approvals, idempotent outbox
> ledger, audit receipts, guarded LLM polish and scenario gates, see
> [`examples/support`](../support/README.md).

A small refund-support application built with `typed_node`, `TypedGraph`,
`ChatAssistant` and the pluggable FastAPI routers from `langtyped.web`.

```text
Question
   ├─ fetch_order ─────→ Order ──┐
   └─ retrieve_policy ─→ Policy ─┴─→ decide ─┬─(auto)────────→ finalize → Reply
                                             └─(over limit)→ approval (ask) ┘
```

The amount and policy decision are computed in ordinary Python; the reply
composer is a typed resource that can be swapped for an LLM. If the refund is
above the manager threshold, the graph pauses with `ask(...)` and the FastAPI
chat router resumes it through `POST /api/answer` (SSE).

## Run

```bash
uv sync --all-extras                    # installs the optional web extra
uv run python -m examples.support_chat  # http://127.0.0.1:8000
uv run pytest tests/test_support_chat_example.py -q
```

Quick scenarios:

- `Where is my refund for ORD-1042?` — auto-approved ($89)
- `Can I refund ORD-2087?` — asks for manager approval ($349)
- `Refund ORD-3301 please` — denied (45 days, outside 30-day window)
- `Status of ORD-4410?` — order is in transit
- `Refund ORD-9999` — order not found

## Structure

```text
support_chat/
├── models.py       # Question, Order, Policy, Decision, Approval*, Reply
├── services.py     # OrderRepository, PolicyBook, deterministic ReplyWriter
├── graph.py        # TypedGraph: typed nodes + conditional approval edge
├── web.py          # FastAPI app: create_chat_router + create_trace_router + StaticFiles
├── web/index.html  # app-specific chat frontend (vanilla JS, no build step)
└── data/           # local demo orders + refund policy
```

## What it demonstrates

- `TypedGraph` shares the state schema, `ResourceRegistry` and typed node
  decorator across all nodes; `@assistant_state` adds provenance without
  manual hidden fields and `@typed_router` types the approval route with an
  automatic `path_map` from `Literal["approval", "finalize"]`.
- `ChatAssistant` is transport-independent: sessions, streaming
  `ChatEvent`s, HITL interrupts, trace creation, provenance/audit metadata.
- `create_chat_router(assistant)` exposes SSE `/api/chat`, HITL `/api/answer`,
  `/api/history`, `/api/session`, `/api/health`.
- `create_trace_router(store, columns=[...])` mounts the FastAPI trace
  dashboard at `/traces` (plus `/sessions`) and its JSON API at `/api/traces`;
  `TraceColumn`s add Question / Order / Reply columns and a detail `Fields`
  card; each reply links to its trace detail page.
- The frontend is local to this example and mounted with `StaticFiles`; the
  framework does not impose a UI.

## Production notes

- Replace `OrderRepository`, `PolicyBook` and `ReplyWriter` with your real
  clients/model; keep the typed graph contracts unchanged.
- The example stores sessions in memory; plug in a persistent session/checkpoint
  store for production.
- `create_trace_router(..., username=..., password=...)` enables HTTP Basic
  auth if the dashboard is exposed beyond localhost.
