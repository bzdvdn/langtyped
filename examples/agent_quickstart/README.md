# Agent quickstart

Minimal offline tool-using agent built with LangChain `create_agent` and
`ChatAssistant.from_agent` using a scripted LangChain model (no API key). For a
real model pass `"openai:gpt-4.1-mini"` or a LangChain chat model instance;
HITL approvals are wired with `HumanInTheLoopMiddleware`.

```bash
uv run python -m examples.agent_quickstart.demo
```

Generate a full project with the same structure:

```bash
uvx langtyped new agent my-agent
cd my-agent && uv sync
uv run langtyped dev main:assistant --port 8000
```
