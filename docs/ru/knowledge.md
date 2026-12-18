# Блок Knowledge / RAG

`fast_assistant.knowledge` — code-first слой ингестии знаний и retrieval для
RAG-ассистентов. Он линейный, типизированный и явный:

```text
Document(sections) → Chunker → Chunk → LangChain Embeddings → Index/SearchHit
```

Блок импортируется с core-зависимостями (`HashEmbedder` работает офлайн), а
реальные embedding-провайдеры — это **провайдеры LangChain**; fast_assistant
не переписывает HTTP-клиенты провайдеров. Коннекторы источников для файлов,
HTTP, GitLab, Confluence, S3, GCS и Azure Blob включены через опциональные
extras (см. [Коннекторы](#коннекторы-и-инкрементальная-синхронизация)).

## Быстрый старт

```python
from fast_assistant import KnowledgeBase, SqliteIndex, format_context, init_embedder
from fast_assistant.knowledge import SectionsChunker

# fast_assistant[langchain] ставит langchain + langchain-openai.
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
from fast_assistant import KnowledgeBase, MemoryIndex

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key="...",
    base_url="https://openrouter.ai/api/v1",  # если endpoint поддерживает /embeddings
)
kb = KnowledgeBase(MemoryIndex(), embeddings)
```

DeepSeek/OpenRouter — chat-провайдеры; для RAG берите провайдера с поддержкой
эмбеддингов (OpenAI embeddings, Ollama, HuggingFace, Mistral, ...). Ставьте
пакет нужного провайдера (`fast_assistant[langchain]` включает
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
    `replace=False` сохраняет остальные документы source.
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
| `HttpConnector(urls=..., sitemap=...)` | Явные URL или XML sitemap; листинг по `ETag`/`Last-Modified`, fallback HEAD→GET, ограниченная конкурентность (`fast_assistant[knowledge]`) |
| `GitLabConnector(project=... \| group=..., ...)` | Проект или обход группы через tree API; blob SHA в листинге, globs/исключения, raw-файлы, опционально даты последних коммитов (`fast_assistant[knowledge]`) |
| `ConfluenceConnector(base_url, ...)` | Пространства и/или page ids; fingerprint — версия страницы; `mode="card"` (Markdown-карточка) или `mode="full"` (storage HTML для `extract_document`); опционально дочерние страницы (`fast_assistant[knowledge]`) |
| `S3Connector(bucket, ...)` | Листинг объектов с ETag, prefix/extensions, инъекция `client=` для MinIO/тестов (`fast_assistant[knowledge-s3]`, boto3) |
| `GcsConnector(bucket, ...)` / `AzureBlobConnector(container, ...)` | Листинг по generation/ETag и инъекция клиента (`knowledge-gcs` / `knowledge-azure`) |

Все HTTP-коннекторы принимают `client=`/`transport=` (`httpx`) для тестов;
токены авторизации передаются в заголовках из аргументов и не попадают в
трассы или metadata.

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
  (stdlib-парсер), JSON → pretty-printed текст. Неподдерживаемые типы дают
  `SourceError`.
- `metadata=` добавляет metadata извлечённым документам; `close=True` вызывает
  `await connector.aclose()` после синхронизации.
- Пишет спан `knowledge.connector` с вложенными `knowledge.connector.list` /
  `knowledge.connector.fetch` вокруг `knowledge.ingest`.

```python
import os

from fast_assistant import GitLabConnector, KnowledgeBase, SqliteIndex
from fast_assistant.knowledge import init_embedder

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

В async-приложении используйте `await kb.aingest_connector(gitlab)`; sync-метод
бросает `ConfigError` при вызове из работающего event loop.

```python
from fast_assistant import ConfluenceConnector, S3Connector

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

- `MemoryIndex(dimensions=None)` — in-process для тестов/демо.
- `SqliteIndex(path="knowledge.db", dimensions=None)` — персистентный
  zero-infrastructure SQLite: стабильные point id, reconcile по source, проверка
  размерности и WAL на файловых БД.
- Dense-score — cosine similarity; `keyword_search` — BM25 (латиница +
  кириллица). `filters` сравнивают metadata чанка; `source_id` ограничивает
  одним source. Оба индекса поддерживают `with`/`close()`.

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
  пробрасываются);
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
from fast_assistant import typed_node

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

## Соответствие reactifact.knowledge

| reactifact | fast_assistant.knowledge |
| --- | --- |
| `Document`, `Section`, `Chunk`, `SearchHit` | те же сущности, sync Pydantic-модели |
| `Connector` / extractors (`Filesystem`, S3, Confluence, GitLab, HTTP, memory) | протоколы `Connector`/`ListingConnector` + `FilesystemConnector`, `GitLabConnector`, `ConfluenceConnector`, `S3Connector`, `HttpConnector`, `InMemoryConnector`, `GcsConnector`, `AzureBlobConnector`; sync `ingest_connector` / async `aingest_connector`; `extract_document`/`html_to_document` и свой `extractor=` |
| `SectionsChunker` / `AutoChunker` / `SizeChunker` | те же имена, sync `chunk()` |
| `ProviderEmbedder` / provider-пакеты | LangChain `Embeddings` напрямую / `init_embedder` / `LangChainEmbedder` + `HashEmbedder`, `CachingEmbedder` |
| `SqliteIndex` / `MemoryIndex` | те же имена/контракт, sync + cosine/BM25/hybrid |
| `KnowledgePipeline.run` | `KnowledgeBase.ingest` / `ingest_connector` (+ `add_*`); reconcile, content hashes и listing fingerprints в индексе |
| `pipeline.query` / `query` / `query_by_vector` | `KnowledgeBase.search` / `query`, `format_context` |
| rerank / MMR / `reciprocal_rank_fusion` | `MMR`, `mmr_select`, `max_per_document`, `reciprocal_rank_fusion`, `rerank=` |
| `evaluate_pipeline` / метрики | `evaluate_kb`, `evaluate_retrieval`, `retrieval_metrics` |
| job ledger / status web page / async offload | пока не включены; операции видны в traces |

Ограничения первого среза: sync-first (async-обёртки через потоки), есть
извлечение Markdown/text/HTML/JSON и ингестия через коннекторы, но пока нет
PDF/DOCX/XLSX/PPTX-парсеров (передайте свой `extractor=`), нет job ledger и
`/knowledge` web-страницы. Кастомные коннекторы и LangChain-провайдеры
подключаются без изменения core-зависимостей.
