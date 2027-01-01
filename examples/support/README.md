# Northstar Support — flagship typed refund agent

The flagship, production-shaped support example for `langtyped`. It answers
refund questions over a local order book and refund policy, computes money in
plain Python, runs order and policy retrieval in parallel, pauses for a manager
when the amount is over the limit, reserves an idempotent refund intent through
the durable outbox, and emits a verifiable audit receipt for every reply.

```text
Question
   ├── fetch_order ─────> Order ──┐
   └── retrieve_policy ─> Policy ─┴─> decide ──(auto / denied)─────────────┐
                                             │                             ▼
                                             └─(over limit)> prepare_approval
                                                               └> approval (ask)
                                                                     └> finalize ─> Reply
```

LangGraph remains the runtime: two native branches fan out from `START` and
join at `decide`; HITL uses native `interrupt` via `ask(...)`; state is a
normal `TypedDict` composed with `compose_state(..., provenance(), outbox())`;
the graph compiles and checkpoints as usual.

## Run

```bash
uv sync --all-extras
uv run python -m examples.support            # web console http://127.0.0.1:8000
uv run python -m examples.support.demo       # CLI walkthrough + seeds support_traces.db
uv run pytest tests/test_support_example.py -q

# contracts + scenario gate
uv run python -m langtyped.cli check \
  examples.support.scenarios:graph \
  --scenarios examples.support.scenarios:SCENARIOS
```

The web console opens on `/`, with `/traces` (custom columns: Question, Order,
Refund key, Outcome, Reply), `/contracts/` and app-specific APIs:

| Endpoint | Purpose |
| --- | --- |
| `GET /api/support/config` | policy version/rules and safe LLM status |
| `GET /api/support/receipt/{session_id or trace_id}` | audit receipt JSON for the latest/specific turn |
| `GET /api/support/receipts` | all receipts recorded in this process |
| `GET /api/support/ledger` | reserved refund intents + count |
| `GET /api/support/ledger/{order_id}` | one intent by `ORD-…` or `refund:ORD-…` |
| `POST /api/chat`, `POST /api/answer` | SSE chat + HITL approval/dialogue |
| `GET /api/traces`, `/traces`, `/contracts/` | langtyped trace dashboard and graph contracts |

### Quick scenarios

| Order | Situation | Result |
| --- | --- | --- |
| `ORD-1042` | AeroPress, delivered 6 days ago, $89.00 | auto-approved; ledger reserves `refund:ORD-1042` |
| `ORD-2087` | Espresso Machine, delivered 3 days ago, $349.00 | manager approval; approve/decline; approved reserves `refund:ORD-2087` |
| `ORD-3301` | Pour-over Kit, delivered 45 days ago | denied by the 30-day policy |
| `ORD-4410` | Milk Frother, in transit | not refundable until delivered |
| `ORD-9999` | unknown order | honest "couldn't find order" reply |

Try a duplicate approval for `ORD-2087` in another session: the reply still
carries `refund:ORD-2087`, but the ledger keeps the original intent (one row).
If the policy changes after the approval request or the manager waits past the
15-minute TTL, `finalize` records `stale`/`expired`, refuses the refund, and
does not touch the ledger.

## Optional LLM polish (guarded)

Without keys the example is fully deterministic and offline. An optional
OpenAI-compatible provider (DeepSeek/OpenRouter via LangChain `ChatOpenAI`) may
only **phrase** the verified draft reply; the model never computes eligibility,
amounts, approval or the ledger key.

```bash
cp examples/support/.env.example .env
# fill DEEPSEEK_API_KEY or OPENROUTER_API_KEY, then:
uv run python -m examples.support --env-file .env
# check with the CLI demo too:
uv run python -m examples.support.demo --db :memory:
```

Environment variables (shell wins over `.env`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `SUPPORT_LLM_PROVIDER` | `auto` | `auto`, `deepseek`, `openrouter` or `none` |
| `DEEPSEEK_API_KEY` / `OPENROUTER_API_KEY` | — | provider key |
| `SUPPORT_LLM_API_KEY` | — | shared key override (set provider explicitly) |
| `SUPPORT_LLM_MODEL` | provider default | model ID |
| `SUPPORT_LLM_BASE_URL` | provider default | OpenAI-compatible base URL |
| `SUPPORT_LLM_TIMEOUT` | `30` | request timeout (seconds) |

`polish.py` compares the candidate against the deterministic draft: the
multiset of `ORD-…` ids and exact money tokens (`$89.00`, `€89.00`, …) must be
identical. Wrong amount, dropped order id, repeated amount, extra currency or
any provider error falls back to the deterministic text (`polish="fallback"`),
and the receipt records the mode/provider/model. Guard tests live in
`tests/test_support_example.py`.

## What it demonstrates

- **Composable state**: `SupportState = compose_state(SupportBaseState,
  provenance(limit=60), outbox(), name="SupportState")` — no custom runtime or
  manual hidden fields; typed artifacts stay native state.
- **Native parallel graph**: `fetch_order` and `retrieve_policy` fan out from
  `START` and join at `decide`; `typed_router` selects
  `prepare_approval`/`finalize`; `typed_node` injects `OrderRepository`,
  `PolicyBook`, `Clock`, `Outbox` and `ReplyWriter` by type.
- **Automatic tracing + boundary proxy**: `OrderRepository` is a clean CRM
  adapter without manual spans; `typed_node` records `fetch_order`/
  `retrieve_policy`/`decide`/`finalize` node spans and artifact flow
  automatically. `instrumentation.py::TracedOrderRepository` wraps the
  repository resource at graph wiring with `@traced(kind="tool",
  input_selector=..., output_selector=...)`, producing the optional
  `orders.lookup` tool span without touching service internals. `PolicyBook`
  ingests `policy.md` into a langtyped `KnowledgeBase(MemoryIndex,
  HashEmbedder, SectionsChunker)` lazily, so traces also show `knowledge.query`
  with nested embedding/index spans under `retrieve_policy`.
- **Deterministic money**: `compute_decision` owns eligibility, amount, currency
  and `refund_key = refund:{order_id}`, and hashes the exact decision as
  `decision_hash`. `ReplyWriter` only phrases the result.
- **Bound HITL approval**: `prepare_approval` stores an `ApprovalRequest` with
  `decision_hash`, `policy_version`, `refund_key`, TTL and `expires_at`; the
  `approval` node uses `ask(...)`; `finalize` rejects mismatched policy/decision
  (`stale`), expired requests (`expired`) and declined requests (`rejected`)
  before any refund intent is queued.
- **Idempotent outbox ledger**: approved turns enqueue
  `outbox.act("refund.reserve", key=refund_key, ...)`; the graph dispatcher
  writes to `RefundLedger` (SQLite keyed by `refund_key`) after the state
  commit. Replaying another session/retry returns the existing intent instead
  of creating a second credit.
- **Audit receipt**: `SupportAssistant` captures each terminal reply and builds
  `SupportReceipt` with `state_hash`, provenance count, policy version,
  decision hash, approval state/note, ledger record, citations, polish mode and
  code/model/prompt metadata; served at `/api/support/receipt/{session|trace}`.
- **Custom trace columns + UI**: Question, Order, Refund key, Outcome and Reply
  columns in `/traces`; the local console shows stages, manager approval cards
  with policy context, decision/receipt panel, ledger panel and trace links.
- **Scenarios + gate**: `examples.support.scenarios:SCENARIOS` runs four
  deterministic `langtyped.testing.Scenario` checks through
  `langtyped check` alongside contracts validation; tests also cover approval,
  stale/expired binding, ledger idempotency, guarded LLM fallback and FastAPI
  endpoints.

## Structure

```text
support/
├── models.py       # Question, Order, Policy, Decision, Approval*, RefundIntent, Reply, Receipt
├── services.py     # OrderRepository, PolicyBook (KnowledgeBase RAG), RefundLedger, Clock
├── polish.py       # guarded LLM polishing + fact-token validation
├── llm.py          # optional DeepSeek/OpenRouter LangChain ChatOpenAI wrapper
├── replies.py      # deterministic ReplyWriter + guarded polish
├── instrumentation.py  # TracedOrderRepository proxy (tool span via @traced)
├── state.py        # SupportBaseState + compose_state(provenance, outbox)
├── nodes.py        # typed nodes, compute_decision, approval binding, outbox intent
├── graph.py        # TypedGraph wiring only: resources, nodes, edges
├── receipts.py     # ReceiptStore + build_receipt
├── assistant.py    # SupportAssistant receipt tap + build_components
├── columns.py      # TraceColumn configuration
├── scenarios.py    # Scenario suite + import target for `langtyped check`
├── demo.py         # offline CLI walkthrough
├── web.py          # FastAPI app: chat/traces/contracts + receipt/ledger/config APIs
├── web/index.html  # local support console
├── data/           # orders.json, policy.json, policy.md
├── .env.example    # optional provider template
└── README.md
```

The smaller stepping-stone in [`../support_chat`](../support_chat/README.md)
keeps the original minimal refund graph; this flagship adds parallel knowledge
retrieval, bound approvals, the idempotent ledger/outbox, receipts and guarded
LLM polishing.

## Production notes

- Replace `OrderRepository` with your CRM/order API and `PolicyBook` with your
  real knowledge store; keep the typed node contracts and deterministic
  `compute_decision`.
- Swap `RefundLedger` for your payment/provider outbox dispatcher (keep the
  business key `refund:<order_id>` and external idempotency).
- Use a durable LangGraph checkpointer + `PostgresSessionStore`/`PostgresTraceStore`
  and protect `/traces`, `/contracts/` and `/api/support/*` with your auth.
- Keep the model optional and guarded: it may phrase replies, never determine
  refunds, approvals or money. Add auth and rate limits around the web app.
