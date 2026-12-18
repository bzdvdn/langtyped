# Knowledge / RAG block

`fast_assistant.knowledge` is a code-first knowledge ingestion and retrieval
layer for building RAG assistants without turning the app into a framework
inside a framework. It is linear, typed and explicit:

```text
Document(sections) → Chunker → Chunk → LangChain Embeddings → Index/SearchHit
```

The block is importable with only core dependencies (`HashEmbedder` works
offline), while real embedding providers are **LangChain providers** —
`fast_assistant` does not reimplement provider HTTP clients. Source connectors
for files, HTTP, GitLab, Confluence, S3, GCS and Azure Blob are included with
optional extras (see [Connectors](#connectors-and-incremental-sync)).

## Quick start

```python
from fast_assistant import KnowledgeBase, SqliteIndex, format_context, init_embedder
from fast_assistant.knowledge import SectionsChunker

# fast_assistant[langchain] installs langchain + langchain-openai.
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
from fast_assistant import KnowledgeBase, MemoryIndex

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key="...",
    base_url="https://openrouter.ai/api/v1",  # if endpoint supports /embeddings
)
kb = KnowledgeBase(MemoryIndex(), embeddings)
```

DeepSeek/OpenRouter are chat providers; for RAG use an embedding-capable
LangChain provider (OpenAI embeddings, Ollama, HuggingFace, Mistral, ...).
Install the provider package you need (`fast_assistant[langchain]` includes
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
    `replace=False` keeps other documents in the source.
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
| `HttpConnector(urls=..., sitemap=...)` | Explicit URLs or sitemap XML; `ETag`/`Last-Modified` listing, HEAD→GET fallback, bounded concurrency (`fast_assistant[knowledge]`) |
| `GitLabConnector(project=... \| group=..., ...)` | Projects or group traversal via tree API; blob SHA listings, globs/exclusions, raw file fetch, optional last-commit timestamps (`fast_assistant[knowledge]`) |
| `ConfluenceConnector(base_url, ...)` | Spaces and/or page ids; version fingerprints; `mode="card"` (Markdown summary) or `mode="full"` (storage HTML for `extract_document`); optional child pages (`fast_assistant[knowledge]`) |
| `S3Connector(bucket, ...)` | Object listing with ETag fingerprints, prefix/extensions, client injection for MinIO/tests (`fast_assistant[knowledge-s3]`, boto3) |
| `GcsConnector(bucket, ...)` / `AzureBlobConnector(container, ...)` | Generation/ETag listings and client injection (`knowledge-gcs` / `knowledge-azure`) |

All HTTP-based connectors accept `client=`/`transport=` (`httpx`) for tests and
keep their auth tokens in headers from arguments (never in traces or metadata).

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
  JSON → pretty-printed text. Unsupported types raise `SourceError`.
- `metadata=` adds metadata to extracted documents; `close=True` awaits
  `connector.aclose()` afterwards.
- Emits `knowledge.connector` with nested `knowledge.connector.list` /
  `knowledge.connector.fetch` spans around `knowledge.ingest`.

```python
import os

from fast_assistant import GitLabConnector, KnowledgeBase, SqliteIndex
from fast_assistant.knowledge import init_embedder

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

Inside an async app use `await kb.aingest_connector(gitlab)`; the sync method
raises `ConfigError` if called from a running event loop.

```python
from fast_assistant import ConfluenceConnector, S3Connector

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

- `MemoryIndex(dimensions=None)` — in-process, for tests/demos.
- `SqliteIndex(path="knowledge.db", dimensions=None)` — persistent,
  zero-infrastructure SQLite: deterministic point ids, per-source
  reconciliation, dimension checks and optional WAL on file paths.
- Dense scores are cosine similarity; `keyword_search` is BM25 (Latin +
  Cyrillic tokenization). `filters` match chunk metadata keys/values;
  `source_id` scopes to one ingested source. Both indexes support `with`/`close()`.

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
  propagate so relevance regressions are visible);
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
from fast_assistant import typed_node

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

## Mapping from reactifact.knowledge

| reactifact | fast_assistant.knowledge |
| --- | --- |
| `Document`, `Section`, `Chunk`, `SearchHit` | same concept, sync Pydantic models |
| `Connector` / extractors (`Filesystem`, S3, Confluence, GitLab, HTTP, memory) | `Connector`/`ListingConnector` protocols + `FilesystemConnector`, `GitLabConnector`, `ConfluenceConnector`, `S3Connector`, `HttpConnector`, `InMemoryConnector`, `GcsConnector`, `AzureBlobConnector`; sync `ingest_connector` / async `aingest_connector`; `extract_document`/`html_to_document` and custom `extractor=` |
| `SectionsChunker` / `AutoChunker` / `SizeChunker` | same names, sync `chunk()` |
| `ProviderEmbedder` / provider packages | LangChain `Embeddings` provider directly / `init_embedder` / `LangChainEmbedder` + `HashEmbedder`, `CachingEmbedder` |
| `SqliteIndex` / `MemoryIndex` | same names/contract, sync methods + cosine/BM25/hybrid |
| `KnowledgePipeline.run` | `KnowledgeBase.ingest` / `ingest_connector` (+ `add_*` helpers); reconciliation, content hashes and listing fingerprints in index state |
| `pipeline.query` / `query` / `query_by_vector` | `KnowledgeBase.search` / `query`, `format_context` |
| rerank / MMR / `reciprocal_rank_fusion` | `MMR`, `mmr_select`, `max_per_document`, `reciprocal_rank_fusion`, `rerank=` |
| `evaluate_pipeline` / retrieval metrics | `evaluate_kb`, `evaluate_retrieval`, `retrieval_metrics` |
| job ledger / status web page / async offload | not included yet; operations are traced |

Limitations: this first cut is sync-first (async wrappers run in threads),
supports Markdown/text/HTML/JSON extraction and connector ingestion but not
PDF/DOCX/XLSX/PPTX parsers yet (pass a custom `extractor=` for those), and has
no job ledger or `/knowledge` web status page. Custom connectors and LangChain
provider packages plug in without core dependency changes.
