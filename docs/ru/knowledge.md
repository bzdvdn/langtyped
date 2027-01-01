# Блок Knowledge / RAG

`langtyped.knowledge` — code-first слой ингестии знаний и retrieval для
RAG-ассистентов. Он линейный, типизированный и явный:

```text
Document(sections) → Chunker → Chunk → LangChain Embeddings → Index/SearchHit
```

Блок импортируется с core-зависимостями (`HashEmbedder` работает офлайн), а
реальные embedding-провайдеры — это **провайдеры LangChain**; langtyped
не переписывает HTTP-клиенты провайдеров. Коннекторы источников для файлов,
HTTP, GitLab, Confluence, S3, GCS и Azure Blob включены через опциональные
extras (см. [Коннекторы](#коннекторы-и-инкрементальная-синхронизация));
extractors для PDF/Office, персистентный SQLite-кэш эмбеддингов, адаптер
LangChain `VectorStore`, реранкеры и end-to-end оценка RAG дополняют пайплайн.

### Extras

| Extra | Ставит | Для чего |
| --- | --- | --- |
| `langchain` | `langchain`, `langchain-openai` | Embedding/chat-провайдеры (`init_embedder`, `OpenAIEmbeddings`, ...) |
| `knowledge` | `httpx` | HTTP/GitLab/Confluence-коннекторы |
| `knowledge-pdf` | `pypdf` | Извлечение PDF |
| `knowledge-office` | `python-docx`, `openpyxl`, `python-pptx` | Извлечение DOCX/XLSX/PPTX |
| `knowledge-s3` / `knowledge-gcs` / `knowledge-azure` | cloud SDK | Коннекторы объектных хранилищ |

LangChain vector-store интеграции (`langchain-qdrant`, `langchain-chroma`,
`langchain-postgres`, ...) ставятся отдельно и передаются в
`LangChainVectorStoreIndex`.

## Быстрый старт

```python
from langtyped.knowledge import (
    format_context,
    init_embedder,
    KnowledgeBase,
    SqliteIndex,
)
from langtyped.knowledge import SectionsChunker

# langtyped[langchain] ставит langchain + langchain-openai.
embedder = init_embedder("openai:text-embedding-3-small")  # читает OPENAI_API_KEY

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

Провайдер можно создать явно и передать в `KnowledgeBase` (или обернуть в
`LangChainEmbedder`, чтобы зафиксировать `signature`):

```python
from langchain_openai import OpenAIEmbeddings
from langtyped.knowledge import KnowledgeBase, MemoryIndex

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key="...",
    base_url="https://openrouter.ai/api/v1",  # если endpoint поддерживает /embeddings
)
kb = KnowledgeBase(MemoryIndex(), embeddings)
```

DeepSeek/OpenRouter — chat-провайдеры; для RAG берите провайдера с поддержкой
эмбеддингов (OpenAI embeddings, Ollama, HuggingFace, Mistral, ...). Ставьте
пакет нужного провайдера (`langtyped[langchain]` включает
`langchain-openai`) или передайте объект, реализующий LangChain `Embeddings`
(`embed_documents` / `embed_query`). `HashEmbedder(dimensions=...)` —
детерминированная офлайн-заглушка только для тестов и демо.

## Документы, чанкинг и ингестия

- `Document(uri, title, sections, metadata)`: `Document.from_text(...)` и
  `Document.from_markdown(...)` (секции по заголовкам). `fingerprint()` —
  детерминированный хэш контента/метаданных для инкрементальной ингестии.
- `Section(heading, body)`, `Chunk(text, source_uri, metadata)` со стабильными
  `point_id` / `chunk_point_id` (`uuid5`).
- Чанкеры (`chunk(document) -> list[Chunk]`, `.signature`):
  `SectionsChunker` (один чанк на секцию, заголовок повторяется при разбиении),
  `AutoChunker` (абзацы + token-бюджет и overlap), `SizeChunker` (по символам).
- `KnowledgeBase.ingest(documents, source_id=..., replace=True,
  incremental=False) -> IngestReport`:
  - батчевый эмбеддинг, идемпотентный upsert (тот же контент → тот же id),
    reconcile устаревших/удалённых чанков;
  - `incremental=True` пропускает неизменённые документы по fingerprint из
    состояния source в индексе;
  - `replace=True` синхронизирует source с переданным снимком,
    `replace=False` сохраняет остальные документы source;
  - `IngestReport.deleted` — число удалённых чанков, а
    `IngestReport.deleted_documents` — число удалённых URI документов;
  - `KnowledgeBase.sources()` возвращает по source число документов/чанков,
    listing fingerprints и последний отчёт/время ингестии.
- Хелперы: `add_text`, `add_markdown`, `add_file` (`.md`, `.markdown`,
  `.txt`), `add_directory(pattern="**/*")`, `add_documents`, `delete_source`,
  `count`. Кастомные коннекторы просто создают `Document`.

## Коннекторы и инкрементальная синхронизация

Коннекторы — обычные объекты с одним из двух протоколов (без реестра и
строковых типов):

- `Connector` — `source_id` + `async fetch() -> list[RawDocument]`.
- `ListingConnector` — дополнительно `async list_documents() -> list[DocumentMeta]`
  с дешёвыми fingerprint'ами листинга и `async fetch(uris=...)` для выбранных
  документов. Проверка возможности — `has_listing(connector)`.

Встроенные коннекторы:

| Коннектор | Особенности / установка |
| --- | --- |
| `InMemoryConnector` | Отображение `{uri: text\|bytes}` для тестов/профилей; `put()` / `delete()` |
| `FilesystemConnector(root, ...)` | Локальные `.md`/`.txt` с listing по хэшу содержимого, фильтром скрытых и fail-fast проверкой root (core) |
| `HttpConnector(urls=..., sitemap=...)` | Явные URL или XML sitemap; листинг по `ETag`/`Last-Modified`, fallback HEAD→GET, ограниченная конкурентность (`langtyped[knowledge]`) |
| `GitLabConnector(project=... \| group=..., ...)` | Проект или обход группы через tree API; blob SHA в листинге, globs/исключения, raw-файлы, опционально даты последних коммитов (`langtyped[knowledge]`) |
| `ConfluenceConnector(base_url, ...)` | Пространства и/или page ids; fingerprint — версия страницы; `mode="card"` (Markdown-карточка) или `mode="full"` (storage HTML для `extract_document`); опционально дочерние страницы (`langtyped[knowledge]`) |
| `S3Connector(bucket, ...)` | Листинг объектов с ETag, prefix/extensions, инъекция `client=` для MinIO/тестов (`langtyped[knowledge-s3]`, boto3) |
| `GcsConnector(bucket, ...)` / `AzureBlobConnector(container, ...)` | Листинг по generation/ETag и инъекция клиента (`knowledge-gcs` / `knowledge-azure`) |

Все HTTP-коннекторы принимают `client=`/`transport=` (`httpx`) для тестов;
токены авторизации передаются в заголовках из аргументов и не попадают в
трассы или metadata. `retry=RetryPolicy(attempts=3, base_delay=0.25,
max_delay=8.0, ...)` включён по умолчанию для транзиентных
`408/425/429/5xx`/сетевых ошибок с exponential backoff и поддержкой
`Retry-After`; `retry=None` отключает повторы, параметры `statuses`/
`multiplier`/`jitter` настраиваются. S3/GCS/Azure принимают ту же политику
`retry=` для вызовов провайдера. `ConfluenceConnector(page_ids=...)` принимает
голые id, URL с `pageId=...` и URL `/spaces/.../pages/<id>/...`.

`KnowledgeBase.ingest_connector(connector, ...)` (sync-обёртка) и
`await kb.aingest_connector(connector, ...)`:

- Для listing-коннекторов при `incremental=True` (по умолчанию) сравнивает
  `DocumentMeta.fingerprint` с сохранёнными в `MemoryIndex`/`SqliteIndex`
  fingerprint'ами листинга по uri, скачивает только изменившиеся URI, а
  неизменённые документы передаёт в reconciliation без повторного скачивания
  и эмбеддинга.
- `replace=True` (по умолчанию) reconcile'ит удаления по полному листингу;
  `replace=False` оставляет остальные документы source.
- `on_error="skip"` изолирует ошибки извлечения по документам: упавший документ
  сохраняет прошлую версию и fingerprint, чтобы следующий запуск повторил его;
  `on_error="raise"` (по умолчанию) падает сразу.
- `extractor=callable(raw) -> Document` переопределяет встроенный
  `extract_document(raw)`: Markdown → `Document.from_markdown`, text/CSV/XML →
  `Document.from_text`, HTML → `html_to_document` с секциями по заголовкам
  (stdlib-парсер), JSON → pretty-printed текст, PDF → секции по страницам
  (`langtyped[knowledge-pdf]`, pypdf), DOCX → секции по заголовкам +
  таблицы, XLSX → секция на лист, PPTX → секция на слайд
  (`langtyped[knowledge-office]`, python-docx/openpyxl/python-pptx).
  Неподдерживаемые типы дают `SourceError`.
- `metadata=` добавляет metadata извлечённым документам; `close=True` вызывает
  `await connector.aclose()` после синхронизации.
- Пишет спан `knowledge.connector` с вложенными `knowledge.connector.list` /
  `knowledge.connector.fetch` вокруг `knowledge.ingest`.
- Каждая синхронизация коннектора (успех или ошибка) пишется в персистентный
  журнал: `kb.sync_jobs(source_id=None, limit=50)` возвращает `SyncJob`
  (`job_id`, `source_id`, `connector`, `status`, время, длительность, счётчики
  отчёта, `error`); свои sync-обработчики могут вызывать
  `kb.record_sync_job(...)`.

```python
import os

from langtyped.knowledge import GitLabConnector, KnowledgeBase, SqliteIndex
from langtyped.knowledge import init_embedder

embedder = init_embedder("openai:text-embedding-3-small")
kb = KnowledgeBase(SqliteIndex("knowledge.db"), embedder)

gitlab = GitLabConnector(
    group="platform",
    api_base="https://gitlab.example/api/v4",   # по умолчанию https://gitlab.com/api/v4
    token=os.environ["GITLAB_TOKEN"],
    extensions=(".md", ".txt"),
    exclude_globs=("vendor/*", "archive/*"),
)
report = kb.ingest_connector(gitlab, replace=True, incremental=True)
print(report)  # documents / chunks / changed / skipped / deleted
```

В async-приложении используйте `await kb.aingest_connector(gitlab)` (и
`await kb.aingest(documents)`): оба нативно асинхронные — ожидают listing/fetch
коннектора, async embedder, `a*` методы индекса и запись в архив без блокировки
event loop и без fallback в sync `ingest`. Sync-метод бросает `ConfigError` при
вызове из работающего event loop.

```python
from langtyped.knowledge import ConfluenceConnector, S3Connector

confluence = ConfluenceConnector(
    "https://wiki.example",
    token=os.environ["CONFLUENCE_TOKEN"],
    spaces=["ENG"],
    mode="card",                 # или mode="full" для storage HTML
    include_children="auto",     # дочерние страницы только при наличии макроса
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

Кастомному источнику достаточно реализовать `source_id` и `async def fetch()`
(или протокол listing); существующие обёртки могут просто собирать `Document`
и вызывать `kb.ingest(...)`.

## Индексы

Протокол `Indexer` (sync): `upsert`, `upsert_batch`, `reconcile`, `search`,
`keyword_search`, `document_hashes`, `delete_source`, `count`, `close`.
Встроенные индексы также дают `metadata`/`set_metadata`, listing fingerprints,
`source_ids`/`source_counts`, `point_ids`/`point_records` и `reset`.

- `MemoryIndex(dimensions=None)` — in-process для тестов/демо.
- `SqliteIndex(path="knowledge.db", dimensions=None)` — персистентный
  zero-infrastructure SQLite: стабильные point id, reconcile по source, проверка
  размерности, metadata/listing state и WAL на файловых БД.
- `LangChainVectorStoreIndex(vectorstore, state_path=...)` — адаптер для любого
  LangChain `VectorStore` (Qdrant, Chroma, PGVector, InMemory, ... через их
  LangChain-пакеты). Векторы/поиск уходят провайдеру; sidecar SQLite хранит
  хэши документов, listing fingerprints, metadata источников и локальный
  BM25-индекс для hybrid retrieval, поэтому фильтры работают единообразно без
  трансляции под каждого провайдера. Используйте `score_transform=`, если
  провайдер возвращает distance, `candidate_k=` для overfetch и
  `state_path="knowledge.db"` для персистентности.

```python
from langchain_qdrant import QdrantVectorStore  # или langchain_chroma / langchain_postgres
from langtyped.knowledge import HashEmbedder, KnowledgeBase, LangChainVectorStoreIndex

store = QdrantVectorStore.from_existing_collection(
    embedding=HashEmbedder(), collection_name="handbook", url="http://localhost:6333"
)
kb = KnowledgeBase(
    LangChainVectorStoreIndex(store, state_path="knowledge-state.db"),
    embedder=HashEmbedder(),
)
```

- Dense-score — cosine similarity; `keyword_search` — BM25 (латиница +
  кириллица). `filters` сравнивают metadata чанка; `source_id` ограничивает
  одним source. Все индексы поддерживают `with`/`close()`.
- **Signature guard:** индекс хранит в metadata подписи `embedder` и `chunker`.
  Создание `KnowledgeBase` с другим embedder поднимает `ConfigError`, а
  ингестия с другим chunker — тоже, не давая тихо смешать несовместимые
  векторы/чанки. Передайте `reset=True`, чтобы очистить индекс и metadata перед
  reindex с новой конфигурацией. Query-only создание с другим chunker по
  умолчанию разрешено.
- **Персистентный кэш эмбеддингов:** `SqliteEmbeddingCache(path)` реализует
  `EmbeddingCache` для `CachingEmbedder` и переиспользует векторы
  `(signature, text)` между процессами (`get`/`set`/`delete`/`clear`/`count`/
  `close`).

## Retrieval

`KnowledgeBase.search(text, ...)` / `query(text, ...)`:

- `top_k`, `filters`, `source_id` (без него ищем по всем source);
- `hybrid=True` — reciprocal rank fusion dense + BM25 (`score_kind="rrf"`,
  сохраняются dense/keyword ranks);
- `min_score` только для dense (несовместим с `hybrid=True`);
- `max_per_document` — лимит чанков на документ (`metadata.document_id` /
  `documentId`, иначе `source_uri`);
- `mmr=MMR(lambda_=0.5)` — maximal marginal relevance по кандидатам;
- `rerank=callable(query, hits) -> hits` — последний шаг (sync; исключения
  пробрасываются); `LangChainReranker(obj, top_k=...)` адаптирует любой
  LangChain document compressor/reranker с `compress_documents(documents, query)`
  (сохраняя `relevance_score`);
- результат `SearchHit`: `text`, `source_uri`, `metadata`, `score`, `chunk_id`,
  `title`, `heading`, `score_kind`, ranks.

`format_context(hits, max_chars=4000)` формирует нумерованные пассажи с
title/heading/URI и аккуратно обрезает до бюджета (`""` без hits).
`query(kb_or_index, text, embedder=..., ...)` умеет опрашивать голый `Indexer`.

## LangChain и агенты

```python
# LangChain tool для create_agent:
tools = [kb.as_tool(name="search_handbook", top_k=4, hybrid=True)]

# Или внутри typed_node:
from langtyped import typed_node

def retrieve(question: Question, kb: KnowledgeBase) -> Retrieved:
    hits = kb.search(question.text, top_k=4, hybrid=True)
    return Retrieved(context=format_context(hits), sources=[h.source_uri for h in hits])
```

`as_tool()` возвращает `@typed_tool`/`TypedTool` (`StructuredTool`), поэтому
работает с `create_agent` / `ToolNode` и callbacks.

## Трассировка и dashboard

Операции знаний вложены в активную трассу и видны в `/traces`:

- `knowledge.ingest` (`kind="index"`) → `embedding`-спаны `TracedEmbeddings`,
  `knowledge.index.upsert`, `knowledge.index.reconcile`;
- `knowledge.query` (`kind="retriever"`) → embedding-спан,
  `knowledge.index.search` / `keyword_search` (`kind="index"`), опционально
  `knowledge.rerank`;
- синхронизация коннектора пишет `knowledge.connector` с дочерними
  `knowledge.connector.list` / `knowledge.connector.fetch`;
- input/output спанов содержат запрос/фильтры, счётчики,score-превью и превью
  результатов; ключи принадлежат LangChain-провайдерам и в трассы не попадают.

Quick-фильтры dashboard (`retriever`, `embedding`, `index`), дерево артефактов и
цепочка показывают retrieval-шаги как обычные узлы.

## Оценка retrieval

`evaluate_retrieval(cases, retrieve, k=5, key=document_key)` считает
`recall@k`, `precision@k`, `MRR`, `nDCG@k`, `hit_rate` по кейсам и средние.
`evaluate_kb(kb, cases, k=5, key=..., **search_kwargs)` — адаптер поверх
`KnowledgeBase.search`; `RetrievalReport.render()` печатает сводку.
`document_key` берёт `metadata.document_id`/`documentId` иначе `source_uri`;
`chunk_key` — стабильный id чанка.

`evaluate_rag(kb, cases, answer, k=5, judge=..., search_kwargs=...)` запускает
retrieval + генерацию ответа end-to-end и возвращает стандартный `EvalReport`
(гейтится/диффится/рендерится в HTML как обычный eval):

- `RagCase(query, expected="", relevant=(), name="", metadata={})`;
- `answer(query, hits)` возвращает строку, mapping или `RagAnswer(answer,
  contexts, sources, hits)`; contexts/sources заполняются из hits, если пусты;
- детерминированные метрики `retrieval_hit_rate`/`recall`/`precision`/`mrr`/
  `ndcg`, если заданы `relevant` документы (порог настраивается);
- при `judge=<LangChain model или callable>` добавляются LLM-judge метрики
  `faithfulness` (ответ подтверждается контекстами) и `answer_relevance` через
  общий `llm_judge` (поддерживает `judge_cache=`/`judge_budget=`);
- `evaluate_rag_async` поддерживает async-ответ и async-модель судьи.

```python
from langtyped.knowledge import evaluate_rag, RagCase

report = evaluate_rag(
    kb,
    [RagCase("refund window", relevant=("docs/refund.md",), expected="30 days")],
    answer=lambda q, hits: "Refunds within 30 days.",
    k=4,
    judge=chat_model,          # например ChatOpenAI(...) из LangChain
    search_kwargs={"hybrid": True},
)
assert report.passed == report.total
```

## Web dashboard и RAG-ассистент

`langtyped.web.create_knowledge_router(kb, connectors=..., sync=...)`
подключает FastAPI-роутер и страницу `/knowledge` в том же reactifact-стиле,
что `/traces` и `/sessions` (с опциональным HTTP Basic auth):

- `GET /api/knowledge/status` — источники, счётчики документов/чанков/listing,
  последний отчёт/время ингестии, metadata embedder/chunker/индекса;
- `GET /api/knowledge/search?q=&top_k=&source_id=&hybrid=` — hits, score,
  metadata и отформатированный `format_context`;
- `POST /api/knowledge/sync` с `{"source_id": "..."}` или `{}` запускает
  настроенные `connectors={source: Connector}` / `sync={source: callable}`
  обработчики (sync или async, возвращают `IngestReport`/mapping);
- `GET /api/knowledge/jobs?source_id=&limit=` — последние sync-задачи (успехи и
  ошибки) из журнала;
- `DELETE /api/knowledge/sources/{source_id}` — удалить source и его чанки;
- `GET /knowledge` — плитки статистики, таблица источников с sync/delete,
  история sync-задач и retrieval playground.

`create_dashboard_app(store, knowledge=kb, ...)` включает этот роутер и
страницу в standalone trace dashboard; без `knowledge` `/knowledge`
редиректит на `/traces`.

В `examples/knowledge_rag` есть полноценный RAG-чат: `ScriptedRagModel`
(офлайн tool-calling модель LangChain) или любая LangChain chat model →
`create_agent` с `kb.as_tool()` → `TypedGraph` → `ChatAssistant` + FastAPI SSE
чат с цитатами, `/knowledge` и `/traces`:

```bash
uv run python -m examples.knowledge_rag --web     # http://127.0.0.1:8000
uv run python -m examples.knowledge_rag.assistant  # вывод CLI-демо
```

`ChatAssistant` теперь подключает LangChain callbacks трейсера к запуску
графа, поэтому `llm`/`tool`/retriever спаны моделей и инструментов
автоматически вложены в трассы чата.

## Соответствие reactifact.knowledge

| reactifact | langtyped.knowledge |
| --- | --- |
| `Document`, `Section`, `Chunk`, `SearchHit` | те же сущности, sync Pydantic-модели |
| `Connector` / extractors (`Filesystem`, S3, Confluence, GitLab, HTTP, memory) | протоколы `Connector`/`ListingConnector` + `FilesystemConnector`, `GitLabConnector`, `ConfluenceConnector`, `S3Connector`, `HttpConnector`, `InMemoryConnector`, `GcsConnector`, `AzureBlobConnector`; sync `ingest_connector` / async `aingest_connector`; `extract_document`/`html_to_document` (Markdown/text/CSV/XML/HTML/JSON/PDF/DOCX/XLSX/PPTX) и свой `extractor=`; `RetryPolicy` |
| `SectionsChunker` / `AutoChunker` / `SizeChunker` | те же имена, sync `chunk()` |
| `ProviderEmbedder` / provider-пакеты | LangChain `Embeddings` напрямую / `init_embedder` / `LangChainEmbedder` + `HashEmbedder`, `CachingEmbedder` |
| `SqliteIndex` / `MemoryIndex` / vector stores | те же имена/контракт, sync + cosine/BM25/hybrid; `LangChainVectorStoreIndex` для Qdrant/Chroma/PGVector/InMemory; `SqliteEmbeddingCache` |
| `KnowledgePipeline.run` | `KnowledgeBase.ingest` / `ingest_connector` (+ `add_*`); reconcile, content hashes и listing fingerprints в индексе |
| `pipeline.query` / `query` / `query_by_vector` | `KnowledgeBase.search` / `query`, `format_context` |
| rerank / MMR / `reciprocal_rank_fusion` | `MMR`, `mmr_select`, `max_per_document`, `reciprocal_rank_fusion`, `rerank=` |
| `evaluate_pipeline` / метрики | `evaluate_kb`, `evaluate_retrieval`, `retrieval_metrics`, `evaluate_rag`/`evaluate_rag_async` с LLM-judge faithfulness/relevance |
| job ledger / status web page / async offload | персистентный журнал `SyncJob` (`sync_jobs`, `/api/knowledge/jobs`) + `create_knowledge_router`/страница `/knowledge` (status/search/sync/delete); фонового планировщика/очереди async offload пока нет |

Ограничения: основной API ингестии/поиска sync-first (async-обёртки через
потоки); для PDF/Office-извлечения нужны опциональные extras или свой
`extractor=`; фонового планировщика синхронизации пока нет (sync запускается
вручную/через API/CLI, трассируется и пишется в журнал sync-задач). Кастомные
коннекторы, LangChain-провайдеры и LangChain vector stores подключаются без
изменения core-зависимостей.

## Архив, Qdrant, embedding specs и фоновое обновление

- Реализации `DocumentArchive` (`SqliteDocumentArchive`,
  `PostgresDocumentArchive`, `InMemoryDocumentArchive`) хранят полные
  `Document` (секции + metadata) по `(source_id, uri)`. Передайте
  `archive=`/`archive_store=` в `KnowledgeBase`, чтобы записывать изменённые
  документы при ингестии и удалять устаревшие URI; `DocumentArchiveStore`/
  `Document` дают async `get_document`/`list_documents` и `.id`/`.content`.
  `build_document_archive(settings_or_kwargs, path=..., dsn=...)` выбирает
  Postgres при заданном DSN, иначе SQLite.
- `EmbeddingSpec` (OpenAI-совместимый/custom/local или опциональные
  LangChain-провайдеры) поддерживает `from_mapping`/`from_env`/`build`/
  `build_required`/`describe`, retry/backoff/pacing и `allow_anonymous` для
  локальных endpoint'ов. `ProviderEmbedder` добавляет конкурентный батчинг
  (`max_concurrency`; thread pool для sync-провайдеров, semaphore для async) и
  проверку размерности; `FileEmbeddingCache` — персистентный shelf-кэш (в
  дополнение к `SqliteEmbeddingCache`).
- `QdrantIndex(url, collection, dimensions=..., api_token=..., state_path=...)`
  реализует протокол `Indexer` поверх Qdrant REST: автосоздание коллекции,
  upsert точек с payload source/URI/hash, dense-поиск, keyword-кандидаты через
  серверный text-index с bounded fallback по payload, `reconcile`,
  `delete_source`, `document_hashes`, `count`, `source_ids`/`source_counts`.
  `acl` в metadata чанка (строка или список) проверяется через `principals=` в
  `search`/`keyword_search`. Опциональное memory/SQLite-хранилище
  (`state_path=`/`state_index=`) переживает рестарт и хранит metadata,
  listing fingerprints и sync-задачи; для нескольких воркеров используйте
  `state_path="postgresql://..."` или `PostgresKnowledgeState(dsn)` как общее
  боковое хранилище. Мутации PostgreSQL-sidecar транзакционные.
  `KnowledgeBase(..., acl_principals=..., acl_required=...,
  acl_allow_public=..., acl_overfetch=...)` применяет ACL-политику по
  умолчанию, может fail-closed'иться без идентичности и делает overfetch для
  legacy-индексов без нативной поддержки `principals`.
  `KnowledgeBase(..., metrics=metrics)` экспортирует счётчики
  `knowledge_ingest_total`/`knowledge_search_total`/`knowledge_chunks_total`/
  `knowledge_search_hits_total`, длительность retrieval и метрики
  запуска/длительности коннекторов. Подключается как
  `KnowledgeBase(index=QdrantIndex(...))`.
- `KnowledgeRefresher(refresh_fn, interval_seconds=..., run_on_start=...)`
  запускает стартовое/периодическое обновление с single-flight lock'ом
  (`running`, `scheduled`, `last_result`, `last_error`, `aclose()`); удобно
  подключать в FastAPI lifespan рядом с `/knowledge`.
