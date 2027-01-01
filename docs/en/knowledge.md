# Knowledge / RAG block

`langtyped.knowledge` is a code-first knowledge ingestion and retrieval
layer for building RAG assistants without turning the app into a framework
inside a framework. It is linear, typed and explicit:

```text
Document(sections) → Chunker → Chunk → LangChain Embeddings → Index/SearchHit
```

The block is importable with only core dependencies (`HashEmbedder` works
offline), while real embedding providers are **LangChain providers** —
`langtyped` does not reimplement provider HTTP clients. Source connectors
for files, HTTP, GitLab, Confluence, S3, GCS and Azure Blob are included with
optional extras (see [Connectors](#connectors-and-incremental-sync)); PDF and
Office extractors, a persistent SQLite embedding cache, a LangChain
`VectorStore` adapter, rerankers and end-to-end RAG evaluation complete the
pipeline.

### Extras

| Extra | Installs | For |
| --- | --- | --- |
| `langchain` | `langchain`, `langchain-openai` | Embedding/chat providers (`init_embedder`, `OpenAIEmbeddings`, ...) |
| `knowledge` | `httpx` | HTTP/GitLab/Confluence connectors |
| `knowledge-pdf` | `pypdf` | PDF extraction |
| `knowledge-office` | `python-docx`, `openpyxl`, `python-pptx` | DOCX/XLSX/PPTX extraction |
| `knowledge-s3` / `knowledge-gcs` / `knowledge-azure` | cloud SDKs | Object-storage connectors |

LangChain vector-store integrations (`langchain-qdrant`, `langchain-chroma`,
`langchain-postgres`, ...) are installed separately and passed to
`LangChainVectorStoreIndex`.

## Quick start

```python
from langtyped.knowledge import (
    format_context,
    init_embedder,
    KnowledgeBase,
    SqliteIndex,
)
from langtyped.knowledge import SectionsChunker

# langtyped[langchain] installs langchain + langchain-openai.
embedder = init_embedder("openai:text-embedding-3-small")  # reads OPENAI_API_KEY

kb = KnowledgeBase(
    index=SqliteIndex("knowledge.db"),
    embedder=embedder,
    chunker=SectionsChunker(max_tokens=200, overlap=40),
    source="handbook",
)
kb.add_markdown(uri="docs/refund.md", text=markdown, title="Refund Policy")

hits = kb.search("How long do I have to request a refund?", top_k=4, hybrid=True)
prompt_block = format_context(hits)   # [1] Refund Policy · ... — docs/refund.md
```

You can construct a provider directly and pass it to `KnowledgeBase` (or wrap
it with `LangChainEmbedder` when you want to pin an explicit `signature`):

```python
from langchain_openai import OpenAIEmbeddings
from langtyped.knowledge import KnowledgeBase, MemoryIndex

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key="...",
    base_url="https://openrouter.ai/api/v1",  # if endpoint supports /embeddings
)
kb = KnowledgeBase(MemoryIndex(), embeddings)
```

DeepSeek/OpenRouter are chat providers; for RAG use an embedding-capable
LangChain provider (OpenAI embeddings, Ollama, HuggingFace, Mistral, ...).
Install the provider package you need (`langtyped[langchain]` includes
`langchain-openai`) or pass any object implementing LangChain's `Embeddings`
(`embed_documents` / `embed_query`). `HashEmbedder(dimensions=...)` is a
deterministic offline stand-in for tests and demos only.

## Documents, chunking and ingestion

- `Document(uri, title, sections, metadata)` with `Document.from_text(...)` and
  `Document.from_markdown(...)` (heading-aware sections). `fingerprint()` is the
  deterministic content/metadata hash used for incremental ingestion.
- `Section(heading, body)`, `Chunk(text, source_uri, metadata)` with stable
  `point_id` / `chunk_point_id` identity (`uuid5`).
- Chunkers (`chunk(document) -> list[Chunk]`, `.signature`):
  `SectionsChunker` (one chunk per heading section, repeats heading on overflow),
  `AutoChunker` (paragraph-aware token budget with overlap) and `SizeChunker`
  (character budget).
- `KnowledgeBase.ingest(documents, source_id=..., replace=True,
  incremental=False) -> IngestReport`:
  - embeds in batches, upserts idempotently (same content → same point id) and
    reconciles stale chunks for changed/deleted documents;
  - `incremental=True` skips unchanged documents using document fingerprints
    stored with the source's points;
  - `replace=True` reconciles the source to the provided snapshot;
    `replace=False` keeps other documents in the source;
  - `IngestReport.deleted` is the number of removed chunks and
    `IngestReport.deleted_documents` is the number of removed document URIs;
  - `KnowledgeBase.sources()` lists per-source document/chunk counts, listing
    fingerprint counts and the last ingest report/timestamp.
- Convenience helpers: `add_text`, `add_markdown`, `add_file` (`.md`,
  `.markdown`, `.txt`), `add_directory(pattern="**/*")`, `add_documents`,
  `delete_source`, `count`. Custom connectors simply build `Document`s.

## Connectors and incremental sync

Connectors are plain objects implementing one of two protocols (no registry or
type strings):

- `Connector` — `source_id` + `async fetch() -> list[RawDocument]`.
- `ListingConnector` — additionally `async list_documents() -> list[DocumentMeta]`
  with cheap listing fingerprints and `async fetch(uris=...)` for selected
  documents. `has_listing(connector)` checks the capability.

Built-in connectors:

| Connector | Notes / install |
| --- | --- |
| `InMemoryConnector` | `{uri: text\|bytes}` mapping for tests/profiles; `put()` / `delete()` |
| `FilesystemConnector(root, ...)` | Local `.md`/`.txt` files with content-hash listing, hidden-file filtering and fail-fast missing-root check (core) |
| `HttpConnector(urls=..., sitemap=...)` | Explicit URLs or sitemap XML; `ETag`/`Last-Modified` listing, HEAD→GET fallback, bounded concurrency (`langtyped[knowledge]`) |
| `GitLabConnector(project=... \| group=..., ...)` | Projects or group traversal via tree API; blob SHA listings, globs/exclusions, raw file fetch, optional last-commit timestamps (`langtyped[knowledge]`) |
| `ConfluenceConnector(base_url, ...)` | Spaces and/or page ids; version fingerprints; `mode="card"` (Markdown summary) or `mode="full"` (storage HTML for `extract_document`); optional child pages (`langtyped[knowledge]`) |
| `S3Connector(bucket, ...)` | Object listing with ETag fingerprints, prefix/extensions, client injection for MinIO/tests (`langtyped[knowledge-s3]`, boto3) |
| `GcsConnector(bucket, ...)` / `AzureBlobConnector(container, ...)` | Generation/ETag listings and client injection (`knowledge-gcs` / `knowledge-azure`) |

All HTTP-based connectors accept `client=`/`transport=` (`httpx`) for tests and
keep their auth tokens in headers from arguments (never in traces or metadata).
`retry=RetryPolicy(attempts=3, base_delay=0.25, max_delay=8.0, ...)` is enabled
by default for transient `408/425/429/5xx`/network failures with exponential
backoff and `Retry-After` support; pass `retry=None` to disable it or tune
`statuses`/`multiplier`/`jitter`. S3/GCS/Azure connectors accept the same
`retry=` policy for provider calls. `ConfluenceConnector(page_ids=...)` accepts
bare ids, `pageId=...` URLs and `/spaces/.../pages/<id>/...` URLs.

`KnowledgeBase.ingest_connector(connector, ...)` (sync wrapper) and
`await kb.aingest_connector(connector, ...)`:

- For listing connectors with `incremental=True` (default), compares
  `DocumentMeta.fingerprint` against per-uri listing fingerprints stored by
  `MemoryIndex`/`SqliteIndex`, fetches only changed URIs and passes unchanged
  documents to reconciliation without re-downloading or re-embedding them.
- `replace=True` (default) reconciles deletions against the full listing;
  `replace=False` keeps other documents in the source.
- `on_error="skip"` isolates per-document extraction failures: failed documents
  keep their previous version and fingerprint so the next run retries them;
  `on_error="raise"` (default) fails fast.
- `extractor=callable(raw) -> Document` overrides the built-in
  `extract_document(raw)`: Markdown → `Document.from_markdown`, text/CSV/XML →
  `Document.from_text`, HTML → heading-aware `html_to_document` (stdlib parser),
  JSON → pretty-printed text, PDF → page sections (`langtyped[knowledge-pdf]`,
  pypdf), DOCX → heading sections + tables, XLSX → one section per worksheet,
  PPTX → one section per slide (`langtyped[knowledge-office]`,
  python-docx/openpyxl/python-pptx). Unsupported types raise `SourceError`.
- `metadata=` adds metadata to extracted documents; `close=True` awaits
  `connector.aclose()` afterwards.
- Emits `knowledge.connector` with nested `knowledge.connector.list` /
  `knowledge.connector.fetch` spans around `knowledge.ingest`.
- Records every connector sync (success or error) in the persistent sync job
  ledger: `kb.sync_jobs(source_id=None, limit=50)` returns `SyncJob` entries
  (`job_id`, `source_id`, `connector`, `status`, timestamps, duration, report
  counts, `error`); custom sync handlers can call `kb.record_sync_job(...)`.

```python
import os

from langtyped.knowledge import GitLabConnector, KnowledgeBase, SqliteIndex
from langtyped.knowledge import init_embedder

embedder = init_embedder("openai:text-embedding-3-small")
kb = KnowledgeBase(SqliteIndex("knowledge.db"), embedder)

gitlab = GitLabConnector(
    group="platform",
    api_base="https://gitlab.example/api/v4",   # default https://gitlab.com/api/v4
    token=os.environ["GITLAB_TOKEN"],
    extensions=(".md", ".txt"),
    exclude_globs=("vendor/*", "archive/*"),
)
report = kb.ingest_connector(gitlab, replace=True, incremental=True)
print(report)  # documents / chunks / changed / skipped / deleted
```

Inside an async app use `await kb.aingest_connector(gitlab)` (and
`await kb.aingest(documents)`): both are async-native, awaiting connector
listing/fetch, async embedders, index `a*` methods and archive writes without
blocking the event loop or falling back to sync `ingest`. The sync method raises
`ConfigError` if called from a running event loop.

```python
from langtyped.knowledge import ConfluenceConnector, S3Connector

confluence = ConfluenceConnector(
    "https://wiki.example",
    token=os.environ["CONFLUENCE_TOKEN"],
    spaces=["ENG"],
    mode="card",                 # or mode="full" for storage HTML
    include_children="auto",     # child pages only when macro is present
)
kb.ingest_connector(confluence, metadata={"product": "northstar"})

s3 = S3Connector(
    "docs-bucket",
    prefix="handbook/",
    extensions=(".md", ".txt"),
    region_name="eu-central-1",
)
kb.ingest_connector(s3, source_id="handbook-s3")
```

Custom sources need only implement `source_id` and `async def fetch()` (or the
listing protocol); existing wrappers can also just build `Document`s and call
`kb.ingest(...)`.

## Indexes

`Indexer` protocol (sync): `upsert`, `upsert_batch`, `reconcile`, `search`,
`keyword_search`, `document_hashes`, `delete_source`, `count`, `close`.
Built-in indexes also expose `metadata`/`set_metadata`, listing fingerprints,
`source_ids`/`source_counts`, `point_ids`/`point_records` and `reset`.

- `MemoryIndex(dimensions=None)` — in-process, for tests/demos.
- `SqliteIndex(path="knowledge.db", dimensions=None)` — persistent,
  zero-infrastructure SQLite: deterministic point ids, per-source
  reconciliation, dimension checks, metadata/listing state and WAL on file paths.
- `LangChainVectorStoreIndex(vectorstore, state_path=...)` — adapter for any
  LangChain `VectorStore` (Qdrant, Chroma, PGVector, InMemory, ... via their
  LangChain provider packages). Vectors/search go to the provider; a sidecar
  SQLite state keeps document hashes, listing fingerprints, source metadata and
  a local BM25 keyword index for hybrid retrieval, so filters work uniformly
  without provider-specific filter translation. Use `score_transform=` when a
  provider returns distances, `candidate_k=` to tune local overfetch, and pass
  `state_path="knowledge.db"` for persistence.

```python
from langchain_qdrant import QdrantVectorStore  # or langchain_chroma / langchain_postgres
from langtyped.knowledge import HashEmbedder, KnowledgeBase, LangChainVectorStoreIndex

store = QdrantVectorStore.from_existing_collection(
    embedding=HashEmbedder(), collection_name="handbook", url="http://localhost:6333"
)
kb = KnowledgeBase(
    LangChainVectorStoreIndex(store, state_path="knowledge-state.db"),
    embedder=HashEmbedder(),
)
```

- Dense scores are cosine similarity; `keyword_search` is BM25 (Latin +
  Cyrillic tokenization). `filters` match chunk metadata keys/values;
  `source_id` scopes to one ingested source. All indexes support `with`/`close()`.
- **Signature guard:** the index stores `embedder` and `chunker` signatures in
  metadata. Constructing a `KnowledgeBase` with a different embedder raises
  `ConfigError`, and ingesting with a different chunker raises too, preventing
  silent mixing of incompatible vectors/chunks. Pass `reset=True` to clear the
  index and metadata before reindexing with a new configuration. Query-only
  construction with a different default chunker is allowed.
- **Persistent embedding cache:** `SqliteEmbeddingCache(path)` implements
  `EmbeddingCache` for `CachingEmbedder`, reusing `(signature, text)` vectors
  across processes (`get`/`set`/`delete`/`clear`/`count`/`close`).

## Retrieval

`KnowledgeBase.search(text, ...)` / `query(text, ...)`:

- `top_k`, `filters`, `source_id` (omit to search all sources);
- `hybrid=True` fuses dense and BM25 rankings with reciprocal rank fusion
  (`score_kind="rrf"`, dense/keyword ranks preserved);
- `min_score` filters dense scores only (cannot combine with `hybrid=True`);
- `max_per_document` caps chunks per document (`metadata.document_id` /
  `documentId`, falling back to `source_uri`);
- `mmr=MMR(lambda_=0.5)` applies maximal marginal relevance over candidates;
- `rerank=callable(query, hits) -> hits` runs last (sync callable; exceptions
  propagate so relevance regressions are visible); `LangChainReranker(obj,
  top_k=...)` adapts any LangChain document compressor/reranker implementing
  `compress_documents(documents, query)` (preserving `relevance_score`);
- returns `SearchHit`s with `text`, `source_uri`, `metadata`, `score`,
  `chunk_id`, `title`, `heading`, `score_kind`, optional ranks.

`format_context(hits, max_chars=4000)` renders numbered passages with
titles/headings/source URIs and truncates cleanly to the budget; it returns
`""` for no hits. Module-level `query(kb_or_index, text, embedder=..., ...)`
supports querying a bare index with an explicit embedder.

## LangChain / agent integration

```python
# LangChain tool for create_agent:
tools = [kb.as_tool(name="search_handbook", top_k=4, hybrid=True)]

# Or inside a typed node:
from langtyped import typed_node

def retrieve(question: Question, kb: KnowledgeBase) -> Retrieved:
    hits = kb.search(question.text, top_k=4, hybrid=True)
    return Retrieved(context=format_context(hits), sources=[h.source_uri for h in hits])
```

`as_tool()` returns a `@typed_tool`/`TypedTool` (`StructuredTool` subclass), so
it works directly with LangChain `create_agent` / `ToolNode` and callbacks.

## Tracing and dashboard

Knowledge operations nest under the active trace and appear in `/traces`:

- `knowledge.ingest` (`kind="index"`) → `embedding` spans from
  `TracedEmbeddings`, `knowledge.index.upsert`, `knowledge.index.reconcile`;
- `knowledge.query` (`kind="retriever"`) → embedding span,
  `knowledge.index.search` / `keyword_search` (`kind="index"`), optional
  `knowledge.rerank`;
- connector syncs emit `knowledge.connector` with `knowledge.connector.list`
  and `knowledge.connector.fetch` children;
- span inputs/outputs carry query/filters, counts, score previews and result
  previews; API keys are owned by LangChain providers and never enter traces.

The dashboard quick filters (`retriever`, `embedding`, `index`) and nested
artifact view/chain make retrieval steps inspectable like any other node.

## Retrieval evaluation

`evaluate_retrieval(cases, retrieve, k=5, key=document_key)` computes per-case
and mean `recall@k`, `precision@k`, `MRR`, `nDCG@k` and `hit_rate`.
`evaluate_kb(kb, cases, k=5, key=..., **search_kwargs)` is the ready adapter
over `KnowledgeBase.search`; `RetrievalReport.render()` prints a compact
summary. `document_key` uses `metadata.document_id`/`documentId` fallback
`source_uri`; `chunk_key` uses the stable chunk id.

`evaluate_rag(kb, cases, answer, k=5, judge=..., search_kwargs=...)` runs
retrieval + answer generation end-to-end and returns a standard `EvalReport`
(gateable/diffable/HTML-renderable):

- `RagCase(query, expected="", relevant=(), name="", metadata={})`;
- `answer(query, hits)` may return a string, mapping or `RagAnswer(answer,
  contexts, sources, hits)`; contexts/sources are filled from hits if omitted;
- deterministic `retrieval_hit_rate`/`recall`/`precision`/`mrr`/`ndcg` metrics
  when `relevant` documents are given (threshold configurable);
- with `judge=<LangChain model or callable>`, adds LLM-judge `faithfulness`
  (answer supported by contexts) and `answer_relevance` metrics via the shared
  `llm_judge` (supports `judge_cache=`/`judge_budget=`);
- `evaluate_rag_async` supports async answer callbacks and async judge models.

```python
from langtyped.knowledge import evaluate_rag, RagCase

report = evaluate_rag(
    kb,
    [RagCase("refund window", relevant=("docs/refund.md",), expected="30 days")],
    answer=lambda q, hits: "Refunds within 30 days.",
    k=4,
    judge=chat_model,          # e.g. ChatOpenAI(...) from LangChain
    search_kwargs={"hybrid": True},
)
assert report.passed == report.total
```

## Web dashboard and RAG assistant

`langtyped.web.create_knowledge_router(kb, connectors=..., sync=...)`
mounts a FastAPI router and a `/knowledge` page in the same reactifact-style
UI as `/traces` and `/sessions` (with optional HTTP Basic auth):

- `GET /api/knowledge/status` — sources, document/chunk/listing counts, last
  ingest report/timestamp, embedder/chunker/index metadata;
- `GET /api/knowledge/search?q=&top_k=&source_id=&hybrid=` — hits, scores,
  metadata and formatted `format_context` output;
- `POST /api/knowledge/sync` with `{"source_id": "..."}` or `{}` to run
  configured `connectors={source: Connector}` / `sync={source: callable}`
  handlers (sync or async, returning `IngestReport`/mapping);
- `GET /api/knowledge/jobs?source_id=&limit=` — recent sync jobs (success and
  error records) for the source/job ledger;
- `DELETE /api/knowledge/sources/{source_id}` — drop a source and its chunks;
- `GET /knowledge` — stats tiles, sources table with sync/delete actions,
  sync job history and a retrieval playground.

`create_dashboard_app(store, knowledge=kb, ...)` includes this router and page
in the standalone trace dashboard; without `knowledge`, `/knowledge` redirects
to `/traces`.

`examples/knowledge_rag` includes a full RAG chat assistant:
`ScriptedRagModel` (offline tool-calling LangChain model) or any LangChain chat
model -> `create_agent` with `kb.as_tool()` -> `TypedGraph` -> `ChatAssistant`
+ FastAPI SSE chat with citations, `/knowledge`, `/traces`:

```bash
uv run python -m examples.knowledge_rag --web     # http://127.0.0.1:8000
uv run python -m examples.knowledge_rag.assistant  # CLI demo output
```

`ChatAssistant` now attaches its tracer's LangChain callbacks to graph runs, so
`llm`/`tool`/retriever spans from models and tools appear nested under chat
traces automatically.

## Mapping from reactifact.knowledge

| reactifact | langtyped.knowledge |
| --- | --- |
| `Document`, `Section`, `Chunk`, `SearchHit` | same concept, sync Pydantic models |
| `Connector` / extractors (`Filesystem`, S3, Confluence, GitLab, HTTP, memory) | `Connector`/`ListingConnector` protocols + `FilesystemConnector`, `GitLabConnector`, `ConfluenceConnector`, `S3Connector`, `HttpConnector`, `InMemoryConnector`, `GcsConnector`, `AzureBlobConnector`; sync `ingest_connector` / async `aingest_connector`; `extract_document`/`html_to_document` (Markdown/text/CSV/XML/HTML/JSON/PDF/DOCX/XLSX/PPTX) and custom `extractor=`; `RetryPolicy` |
| `SectionsChunker` / `AutoChunker` / `SizeChunker` | same names, sync `chunk()` |
| `ProviderEmbedder` / provider packages | LangChain `Embeddings` provider directly / `init_embedder` / `LangChainEmbedder` + `HashEmbedder`, `CachingEmbedder` |
| `SqliteIndex` / `MemoryIndex` / vector stores | same names/contract, sync methods + cosine/BM25/hybrid; `LangChainVectorStoreIndex` for Qdrant/Chroma/PGVector/InMemory; `SqliteEmbeddingCache` |
| `KnowledgePipeline.run` | `KnowledgeBase.ingest` / `ingest_connector` (+ `add_*` helpers); reconciliation, content hashes and listing fingerprints in index state |
| `pipeline.query` / `query` / `query_by_vector` | `KnowledgeBase.search` / `query`, `format_context` |
| rerank / MMR / `reciprocal_rank_fusion` | `MMR`, `mmr_select`, `max_per_document`, `reciprocal_rank_fusion`, `rerank=` |
| `evaluate_pipeline` / retrieval metrics | `evaluate_kb`, `evaluate_retrieval`, `retrieval_metrics`, `evaluate_rag`/`evaluate_rag_async` with LLM-judge faithfulness/relevance |
| job ledger / status web page / async offload | persistent `SyncJob` ledger (`sync_jobs`, `/api/knowledge/jobs`) + `create_knowledge_router`/`/knowledge` page (status/search/sync/delete); no background scheduler or async offload queue yet |

Limitations: the core ingestion/search API is sync-first (async wrappers run
in threads); PDF/Office extraction needs optional extras or a custom
`extractor=`; there is no background sync scheduler yet (sync is
manual/API/CLI-driven, traced and recorded in the sync job ledger). Custom
connectors, LangChain provider packages and LangChain vector stores plug in
without core dependency changes.

## Archive, Qdrant, embedding specs and background refresh

- `DocumentArchive` implementations (`SqliteDocumentArchive`,
  `PostgresDocumentArchive`, `InMemoryDocumentArchive`) persist complete
  `Document`s (sections + metadata) by `(source_id, uri)`. Pass
  `archive=`/`archive_store=` to `KnowledgeBase` to write changed documents
  during ingestion and reconcile stale URIs; `DocumentArchiveStore`/`Document`
  expose async `get_document`/`list_documents` and `.id`/`.content` helpers.
  `build_document_archive(settings_or_kwargs, path=..., dsn=...)` picks
  Postgres when a DSN is configured, SQLite otherwise.
- `EmbeddingSpec` (OpenAI-compatible/custom/local or optional LangChain
  providers) offers `from_mapping`/`from_env`/`build`/`build_required`/
  `describe`, retries/backoff/pacing and `allow_anonymous` for self-hosted
  endpoints. `ProviderEmbedder` wraps any embedder with concurrent batching
  (`max_concurrency`; thread pool for sync providers, semaphore for async) and
  dimension validation; `FileEmbeddingCache` is a persistent shelf cache
  (alongside `SqliteEmbeddingCache`).
- `QdrantIndex(url, collection, dimensions=..., api_token=..., state_path=...)`
  implements the `Indexer` protocol over Qdrant REST: auto-creates the
  collection, upserts points with source/URI/hash payload fields, supports dense
  search, server text-index keyword candidates with bounded payload fallback,
  `reconcile`, `delete_source`, `document_hashes`, `count` and
  `source_ids`/`source_counts`. Chunk metadata `acl` (string or list) is
  enforced by `principals=` on `search`/`keyword_search`. The optional
  memory/SQLite sidecar (`state_path=`/`state_index=`) persists metadata,
  listing fingerprints and sync jobs across restarts; use
  `state_path="postgresql://..."` or `PostgresKnowledgeState(dsn)` as a shared
  sidecar when multiple workers read/write the same remote collection.
  `KnowledgeBase(..., acl_principals=..., acl_required=..., acl_allow_public=...,
  acl_overfetch=...)` applies ACL policy by default, fails closed when required,
  and overfetches candidates for legacy indexes without native `principals`
  support. `KnowledgeBase(..., metrics=metrics)` exports
  `knowledge_ingest_total`/`knowledge_search_total`/`knowledge_chunks_total`/
  `knowledge_search_hits_total`, retrieval duration and connector run/duration
  counters/histograms. Drop it into `KnowledgeBase(index=QdrantIndex(...))`.
- `KnowledgeRefresher(refresh_fn, interval_seconds=..., run_on_start=...)`
  runs startup/periodic refreshes with a single in-flight lock (`running`,
  `scheduled`, `last_result`, `last_error`, `aclose()`), suitable for wiring
  into FastAPI lifespan alongside `/knowledge` sync endpoints.
