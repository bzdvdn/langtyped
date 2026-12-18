# Knowledge / RAG example

Code-first RAG on `fast_assistant.knowledge`: markdown ingestion → heading-aware
chunking → embeddings → SQLite/in-memory vector + BM25 index → hybrid retrieval
→ prompt context → tracing in `/traces` → retrieval evaluation.

```bash
uv sync --all-extras
uv run python -m examples.knowledge_rag            # offline ingest/retrieve/eval demo
uv run python -m examples.knowledge_rag --web      # RAG chat console at :8000
uv run python -m examples.knowledge_rag.assistant  # assistant demo JSON
uv run pytest tests/test_knowledge_rag_example.py tests/test_knowledge_rag_assistant.py -q
```

The offline demo uses `HashEmbedder` and `MemoryIndex`; production code swaps in
a LangChain provider and `SqliteIndex`:

```python
from fast_assistant import KnowledgeBase, SqliteIndex, init_embedder

# fast_assistant[langchain] installs langchain + langchain-openai
embedder = init_embedder("openai:text-embedding-3-small")  # uses OPENAI_API_KEY
# or pass any LangChain Embeddings object directly:
# from langchain_openai import OpenAIEmbeddings
# embedder = OpenAIEmbeddings(model="text-embedding-3-small", base_url=..., api_key=...)

kb = KnowledgeBase(SqliteIndex("knowledge.db"), embedder)
kb.add_markdown("# Refund Policy\n\nRefunds within 30 days.", uri="docs/refund.md")
hits = kb.search("How long do refunds take?", top_k=4, hybrid=True)
```

- Provider packages are LangChain integrations (`langchain-openai`,
  `langchain-huggingface`, `langchain-ollama`, ...). `fast_assistant` does not
  reimplement provider HTTP clients.
- `hybrid=True` fuses dense + BM25 ranks with reciprocal rank fusion; optional
  `filters=`, `source_id=`, `min_score=`, `max_per_document=`, `mmr=MMR(...)`
  and sync `rerank=` callables are supported.
- Every ingest/query runs as nested `index` / `embedding` / `retriever` spans
  visible in the fast_assistant `/traces` dashboard (nested under typed nodes
  when called from a graph).
- `kb.as_tool()` returns a `@typed_tool` LangChain tool for `create_agent`.
- `assistant.py`/`web.py` wire that tool into LangChain `create_agent` →
  `TypedGraph` → `ChatAssistant` + FastAPI SSE chat with citations,
  `/knowledge` dashboard page and `/traces` (`ScriptedRagModel` runs offline;
  pass any LangChain chat model to `build_rag_assistant`/`create_rag_app`).
- Reliability extras: index embedder/chunker signature guard (`reset=True` to
  reindex), `SqliteEmbeddingCache`, connector `RetryPolicy`, PDF/Office
  extraction (`knowledge-pdf`/`knowledge-office`), `LangChainVectorStoreIndex`
  for Qdrant/Chroma/PGVector, `LangChainReranker`, and `evaluate_rag` with
  LLM-judge faithfulness/answer relevance.
- Connectors sync repositories, buckets and wikis incrementally through the same
  index (`kb.ingest_connector(...)` / `await kb.aingest_connector(...)`):

```python
import os
from fast_assistant import ConfluenceConnector, GitLabConnector, S3Connector

gitlab = GitLabConnector(
    group="platform",
    api_base="https://gitlab.example/api/v4",
    token=os.environ["GITLAB_TOKEN"],
    extensions=(".md", ".txt"),
)
kb.ingest_connector(gitlab, replace=True, incremental=True)  # fetch changed only

confluence = ConfluenceConnector(
    "https://wiki.example",
    token=os.environ["CONFLUENCE_TOKEN"],
    spaces=["ENG"],
    include_children="auto",
)
kb.ingest_connector(confluence, metadata={"product": "northstar"})

s3 = S3Connector("docs-bucket", prefix="handbook/", extensions=(".md", ".txt"))
kb.ingest_connector(s3, source_id="handbook-s3")
```

  Extras: `fast_assistant[knowledge]` (`httpx`) for GitLab/Confluence/HTTP,
  `fast_assistant[knowledge-s3]` for boto3, `knowledge-gcs` / `knowledge-azure`
  for GCS/Azure. Listing fingerprints live in `MemoryIndex`/`SqliteIndex`, so a
  second sync skips unchanged documents and reconciles deletions.
