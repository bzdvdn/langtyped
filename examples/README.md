# langtyped examples — start here

Clone the repo and run everything offline. No API key is required for the tour
or the offline demos; LLM-backed examples can optionally use a key from `.env`.

```bash
git clone https://github.com/bzdvdn/langtyped.git
cd langtyped
uv sync --all-extras

uv run python -m examples.tour            # guided tour, stages 01–08
uv run python -m examples.tour --web      # offline chat + /traces + /contracts/
```

## Guided tour

[`examples/tour`](tour/README.md) is the recommended path from a simple
`create_agent` app to a typed graph, tool catalog, DI/budgets, traces/evals and
an existing FastAPI app.

```bash
uv run python -m examples.tour              # all stages
uv run python -m examples.tour 01 03 04     # selected stages
uv run python -m examples.tour --list
uv run python -m examples.tour --web        # built-in browser demo on :8000
```

## Flagship examples

- [`support`](support/README.md) — **Northstar Support** (recommended flagship
  reference): parallel order + traced knowledge policy retrieval, deterministic
  refund decision, bound/TTL manager approvals (`stale`/`expired`), idempotent
  outbox refund ledger, audit receipts, guarded optional LLM polish, custom
  trace columns/UI, scenarios gate and API routes.

```bash
uv run python -m examples.support          # web console http://127.0.0.1:8000
uv run python -m examples.support.demo     # CLI walkthrough + seeds traces
```

## Examples map

| Example | Run | Key | Shows |
| --- | --- | --- | --- |
| [tour](tour/README.md) | `uv run python -m examples.tour` | no | 8 runnable stages from `create_agent` to FastAPI + MCP |
| [agent_quickstart](agent_quickstart/README.md) | `uv run python -m examples.agent_quickstart.demo` | no | offline `create_agent` + `@tool` + `HumanInTheLoopMiddleware` + `ChatAssistant.from_agent` |
| [support](support/README.md) | `uv run python -m examples.support` | optional | **flagship** Northstar Support: parallel knowledge retrieval, bound approval/TTL, outbox ledger, audit receipts, guarded LLM polish, scenarios gate, full web API/UI |
| [support_chat](support_chat/README.md) | `uv run python -m examples.support_chat` | no | minimal typed refund graph, HITL, provenance, trace dashboard |
| [devops](devops/README.md) | `uv run python -m examples.devops` | optional | multi-branch ops assistant, RBAC, guardrails, outbox memory, branch-specific responses |
| [existing_fastapi](existing_fastapi/README.md) | `uv run python -m examples.existing_fastapi.app` | no | embedding chat/contracts/traces/HITL into an existing FastAPI app |
| [knowledge_rag](knowledge_rag/README.md) | `uv run python -m examples.knowledge_rag --web` | optional | RAG ingestion/search/citations, evals and `/knowledge` UI |
| [langchain_agent](langchain_agent/README.md) | `uv run python -m examples.langchain_agent` | no | LangChain `create_agent` inside `typed_node`/`TypedGraph` + replay |
| [migration_demo](migration_demo/README.md) | `uv run python -m examples.migration_demo.run_demo` | no | incremental migration from raw StateGraph nodes |
| [refund.py](refund.py) | `uv run python examples/refund.py` | no | fan-in typed nodes, DI and provenance report |
| [typed_node_traced.py](typed_node_traced.py) | `uv run python examples/typed_node_traced.py` | no | minimal `typed_node` + trace dashboard |

Most web examples run at `http://127.0.0.1:8000`; see each example README for
auth, endpoints and `.env` options.
