# Migration demo: LangGraph support agent → `typed_node`

Same `SupportState` TypedDict, same `StateGraph` edges, same deterministic
refund logic. The only difference is how nodes declare their work:

- **`before_langgraph.py`** — canonical state-dict LangGraph: each node takes
  the whole state, reads `state["..."]`, returns partial dicts, uses module
  globals for `OrderStore`/`PolicyStore`/`FakeLLM`; no local tracing/evals.
- **`after_typed.py`** — the same graph built with `typed_node`: typed handler
  parameters/returns, collaborators injected from one `ResourceRegistry`, and
  `trace_graph(...)` gives node spans + the FastAPI trace dashboard (`web` extra).
- **`run_demo.py`** — asserts before/after parity, runs the traced graph, runs
  the same 4-case JSON dataset through both graphs via `evaluate_graph`, saves
  an `EvalReport`, and enforces a `Gate` (optionally serves the dashboard).

```bash
# Parity + local trace + eval report + gate
.venv/bin/python -m examples.migration_demo.run_demo

# Same, then keep the trace dashboard running
.venv/bin/python -m examples.migration_demo.run_demo --dashboard
# open http://127.0.0.1:8765

# Gate the saved report in CI (exit code 0/1)
.venv/bin/python -m fast_assistant.evals gate migration_report.json \
  --min-pass-rate 1 --min-score exact_match=1 --max-errors 0
```

Full guide: [English](../../docs/en/migration.md) · [Русский](../../docs/ru/migration.md).
