"""Code-first knowledge and RAG block for fast_assistant.

Typical use::

    from fast_assistant import KnowledgeBase, SqliteIndex, HashEmbedder, format_context
    from fast_assistant.knowledge import SectionsChunker

    kb = KnowledgeBase(
        index=SqliteIndex("knowledge.db"),
        embedder=HashEmbedder(),
        chunker=SectionsChunker(max_tokens=200, overlap=40),
    )
    kb.add_markdown(uri="docs/refund.md", text=markdown)
    hits = kb.search("refund window", top_k=3, hybrid=True)
    context = format_context(hits)
"""

from __future__ import annotations

from .base import KnowledgeBase, RerankFn, format_context, query
from .chunk import (
    AutoChunker,
    Chunker,
    SectionsChunker,
    SizeChunker,
    document_text,
    section_text,
)
from .connectors import (
    AzureBlobConnector,
    ConfluenceConnector,
    Connector,
    FilesystemConnector,
    GcsConnector,
    GitLabConnector,
    HttpConnector,
    InMemoryConnector,
    ListingConnector,
    S3Connector,
    has_listing,
)
from .embed import (
    CachingEmbedder,
    Embedder,
    EmbeddingCache,
    HashEmbedder,
    InMemoryEmbeddingCache,
    LangChainEmbedder,
    cache_key,
    embedder_signature,
    ensure_embedder,
    init_embedder,
)
from .errors import (
    ConfigError,
    EmbeddingError,
    KnowledgeError,
    KnowledgeIndexError,
    SourceError,
)
from .eval import (
    RetrievalCase,
    RetrievalCaseResult,
    RetrievalReport,
    chunk_key,
    document_key,
    evaluate_kb,
    evaluate_retrieval,
    retrieval_metrics,
)
from .extract import extract_document, html_to_document
from .index import Indexer, MemoryIndex, SqliteIndex, bm25_scores
from .models import (
    Chunk,
    Document,
    DocumentMeta,
    IngestReport,
    RawDocument,
    SearchHit,
    Section,
    chunk_point_id,
    parse_markdown_sections,
    point_id,
)
from .retrieval import (
    MMR,
    cosine_similarity,
    max_per_document,
    mmr_select,
    reciprocal_rank_fusion,
)

__all__ = [
    "AzureBlobConnector",
    "AutoChunker",
    "CachingEmbedder",
    "Chunk",
    "Chunker",
    "ConfigError",
    "ConfluenceConnector",
    "Connector",
    "Document",
    "DocumentMeta",
    "Embedder",
    "EmbeddingCache",
    "EmbeddingError",
    "FilesystemConnector",
    "GcsConnector",
    "GitLabConnector",
    "HashEmbedder",
    "HttpConnector",
    "InMemoryConnector",
    "InMemoryEmbeddingCache",
    "Indexer",
    "IngestReport",
    "KnowledgeBase",
    "KnowledgeError",
    "KnowledgeIndexError",
    "LangChainEmbedder",
    "ListingConnector",
    "MMR",
    "MemoryIndex",
    "RerankFn",
    "RawDocument",
    "RetrievalCase",
    "RetrievalCaseResult",
    "RetrievalReport",
    "S3Connector",
    "SearchHit",
    "Section",
    "SectionsChunker",
    "SizeChunker",
    "SourceError",
    "SqliteIndex",
    "bm25_scores",
    "cache_key",
    "chunk_key",
    "chunk_point_id",
    "cosine_similarity",
    "document_key",
    "document_text",
    "embedder_signature",
    "ensure_embedder",
    "init_embedder",
    "evaluate_kb",
    "extract_document",
    "evaluate_retrieval",
    "format_context",
    "has_listing",
    "html_to_document",
    "max_per_document",
    "mmr_select",
    "parse_markdown_sections",
    "point_id",
    "query",
    "reciprocal_rank_fusion",
    "retrieval_metrics",
    "section_text",
]
