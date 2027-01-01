# Runnable tour

Eight small runnable stages. Each works offline with a scripted model or pure
Python, prints what it demonstrates and returns a result dict.

```bash
uv sync --all-extras
uv run python -m examples.tour              # run all stages
uv run python -m examples.tour 03 04        # run selected stages
uv run python -m examples.tour --list
uv run python -m examples.tour --web        # offline chat/traces/contracts app
```

| Stage | File | Shows |
| --- | --- | --- |
| 01 | `stage_01_agent.py` | `create_agent` + `@tool` + `ChatAssistant.from_agent` |
| 02 | `stage_02_hitl.py` | `HumanInTheLoopMiddleware` approval + structured output |
| 03 | `stage_03_typed_graph.py` | `TypedGraph`/`typed_node`, contracts, artifact flow |
| 04 | `stage_04_tool_catalog.py` | `ToolCatalog`, deferred group, `search_tools`/`load_tools`/`invoke_tool`, middleware |
| 05 | `stage_05_di_budgets.py` | `Depends(provider)`, `RunBudget`, provenance/state hash |
| 06 | `stage_06_traces_evals.py` | trace store, artifact flow, `Scenario`, trace→eval case |
| 07 | `stage_07_existing_fastapi.py` | `LangtypedIntegration` + `compose_lifespan` in a host FastAPI app |
| 08 | `stage_08_mcp.py` | `tg.mcp()` FastMCP server: `chat` tool + `langtyped://contracts` resource |

Each stage can also be run directly as a module:

```bash
uv run python -m examples.tour.stage_04_tool_catalog
```

The narrative explanation with longer snippets is in
[`docs/en/tour.md`](../../docs/en/tour.md) / [`docs/ru/tour.md`](../../docs/ru/tour.md).
