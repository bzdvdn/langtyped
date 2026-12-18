"""Embeddings for the knowledge/RAG layer.

Any LangChain ``Embeddings`` provider object works directly
(``OpenAIEmbeddings(model=...)``, ``init_embeddings("openai:...")``,
HuggingFace, Ollama, ...). :class:`HashEmbedder` is a deterministic offline
embedder for tests/demos; :class:`CachingEmbedder` adds a signature-aware
cache. fast_assistant does not reimplement provider HTTP clients: provider
packages come from LangChain.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast

from langchain_core.embeddings import Embeddings

from ._util import sha256_text, tokenize
from .errors import ConfigError, KnowledgeIndexError


class Embedder(Protocol):
    """Structural protocol matching LangChain's ``Embeddings`` interface."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, preserving order."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text."""
        ...


def embedder_signature(embedder: Any) -> str:
    """Best-effort non-secret signature for cache keys and trace metadata."""
    explicit = getattr(embedder, "signature", None)
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    model = (
        getattr(embedder, "model", None)
        or getattr(embedder, "model_name", None)
        or getattr(embedder, "deployment", None)
    )
    base = type(embedder).__name__
    return f"{base}:{model}" if isinstance(model, str) and model else base


def ensure_embedder(embedder: Any) -> Embedder:
    """Validate an embedder object (fast_assistant or LangChain ``Embeddings``)."""
    if not (
        callable(getattr(embedder, "embed_documents", None))
        and callable(getattr(embedder, "embed_query", None))
    ):
        raise ConfigError(
            "embedder must implement embed_documents(texts) and "
            "embed_query(text) (e.g. a LangChain Embeddings provider)"
        )
    return cast(Embedder, embedder)


class HashEmbedder:
    """Deterministic offline embedder based on hashed token buckets.

    Useful for tests, demos and running RAG end-to-end without an embedding
    API key. Not a semantic model — use a real LangChain provider in production.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 1:
            raise ConfigError("dimensions must be >= 1")
        self.dimensions = dimensions
        self.signature = f"hash:{dimensions}"
        self.model = self.signature

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in tokenize(text):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimensions
                sign = 1.0 if digest[0] % 2 == 0 else -1.0
                vector[index] += sign
            norm = math.sqrt(sum(value * value for value in vector))
            if norm > 0.0:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class LangChainEmbedder:
    """Thin adapter for a LangChain ``Embeddings`` provider with signature.

    Passing a LangChain provider directly to :class:`KnowledgeBase` is also
    supported; this adapter only adds an explicit ``signature`` used in cache
    keys and trace metadata.
    """

    def __init__(self, embeddings: Embeddings, *, signature: str | None = None) -> None:
        self.embeddings = embeddings
        self.signature = signature or embedder_signature(embeddings)
        model = getattr(embeddings, "model", None) or getattr(
            embeddings, "model_name", None
        )
        if isinstance(model, str) and model:
            self.model = model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embeddings.embed_documents(list(texts))

    def embed_query(self, text: str) -> list[float]:
        return self.embeddings.embed_query(text)


def init_embedder(
    model: str,
    *,
    provider: str | None = None,
    **kwargs: Any,
) -> Embedder:
    """Create an embedder through LangChain's ``init_embeddings``.

    Provider packages are LangChain integrations (for example
    ``langchain-openai`` provides ``openai:...``); install the package for
    the provider you use. Optional ``fast_assistant[langchain]`` installs
    ``langchain`` + ``langchain-openai``.
    """
    if not model.strip():
        raise ConfigError("model must not be empty")
    try:
        from langchain.embeddings import init_embeddings
    except ImportError as exc:
        raise ConfigError(
            "init_embedder requires the 'langchain' extra; install "
            "fast_assistant[langchain] or the LangChain provider package"
        ) from exc
    try:
        embeddings = init_embeddings(model, provider=provider, **kwargs)
    except ImportError as exc:
        raise ConfigError(
            f"LangChain embedding provider for {model!r} is not installed; "
            "install the provider package (e.g. fast_assistant[langchain] "
            "installs langchain-openai)"
        ) from exc
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return ensure_embedder(embeddings)


class EmbeddingCache(Protocol):
    """Persists vectors by opaque string key."""

    def get(self, key: str) -> list[float] | None: ...

    def set(self, key: str, vector: list[float]) -> None: ...


class InMemoryEmbeddingCache:
    """Thread-safe per-process embedding cache."""

    def __init__(self) -> None:
        self._data: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> list[float] | None:
        with self._lock:
            value = self._data.get(key)
            return None if value is None else list(value)

    def set(self, key: str, vector: list[float]) -> None:
        with self._lock:
            self._data[key] = list(vector)


_EMBEDDING_SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    key TEXT PRIMARY KEY,
    dimensions INTEGER NOT NULL,
    vector_json TEXT NOT NULL
);
"""


class SqliteEmbeddingCache:
    """Persistent SQLite embedding cache keyed by ``(signature, text)``."""

    def __init__(self, path: str | Path = "embeddings.db") -> None:
        self.path = str(path)
        if self.path != ":memory:" and not self.path.startswith("file:"):
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._closed = False

    def _conn(self) -> sqlite3.Connection:
        if self._closed:
            raise KnowledgeIndexError("embedding cache is closed")
        if self._connection is None:
            connection = sqlite3.connect(
                self.path, check_same_thread=False, timeout=30.0
            )
            connection.row_factory = sqlite3.Row
            connection.executescript(_EMBEDDING_SCHEMA)
            if self.path != ":memory:":
                try:
                    connection.execute("PRAGMA journal_mode=WAL")
                    connection.execute("PRAGMA busy_timeout=30000")
                except sqlite3.Error:
                    pass
            connection.commit()
            self._connection = connection
        return self._connection

    def get(self, key: str) -> list[float] | None:
        with self._lock:
            row = (
                self._conn()
                .execute("SELECT vector_json FROM embeddings WHERE key = ?", (key,))
                .fetchone()
            )
        if row is None:
            return None
        try:
            values = json.loads(str(row["vector_json"]))
            return [float(value) for value in values]
        except (TypeError, ValueError):
            return None

    def set(self, key: str, vector: list[float]) -> None:
        values = [float(value) for value in vector]
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    "INSERT INTO embeddings (key, dimensions, vector_json) "
                    "VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
                    "dimensions = excluded.dimensions, vector_json = excluded.vector_json",
                    (key, len(values), json.dumps(values)),
                )
                conn.commit()
            except sqlite3.Error:
                conn.rollback()
                raise

    def delete(self, key: str) -> bool:
        with self._lock:
            conn = self._conn()
            cursor = conn.execute("DELETE FROM embeddings WHERE key = ?", (key,))
            conn.commit()
            return bool(cursor.rowcount)

    def clear(self) -> None:
        with self._lock:
            conn = self._conn()
            conn.execute("DELETE FROM embeddings")
            conn.commit()

    def count(self) -> int:
        with self._lock:
            row = self._conn().execute("SELECT COUNT(*) FROM embeddings").fetchone()
        return int(row[0]) if row is not None else 0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self) -> SqliteEmbeddingCache:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def cache_key(signature: str, text: str) -> str:
    """Deterministic cache key scoped by embedder signature."""
    return sha256_text(f"{signature}\0{text}")


class CachingEmbedder:
    """Caches embeddings by ``(signature, text)``; preserves batch order."""

    def __init__(
        self,
        delegate: Embedder | Embeddings,
        *,
        cache: EmbeddingCache | None = None,
        signature: str | None = None,
    ) -> None:
        self.delegate = ensure_embedder(delegate)
        self.cache = cache or InMemoryEmbeddingCache()
        self.signature = signature or embedder_signature(self.delegate)
        self.cache_hits = 0
        self.cache_misses = 0
        self._lock = threading.RLock()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        text_list = list(texts)
        results: list[list[float] | None] = [None] * len(text_list)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for index, text in enumerate(text_list):
            cached = self.cache.get(cache_key(self.signature, text))
            if cached is not None:
                results[index] = cached
                with self._lock:
                    self.cache_hits += 1
            else:
                missing_indices.append(index)
                missing_texts.append(text)
        if missing_texts:
            vectors = self.delegate.embed_documents(missing_texts)
            if len(vectors) != len(missing_texts):
                raise ConfigError(
                    "embedder returned a wrong number of vectors for the batch"
                )
            for index, text, vector in zip(
                missing_indices, missing_texts, vectors, strict=True
            ):
                self.cache.set(cache_key(self.signature, text), list(vector))
                results[index] = list(vector)
                with self._lock:
                    self.cache_misses += 1
        return [list(vector) for vector in results if vector is not None]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


__all__ = [
    "CachingEmbedder",
    "Embedder",
    "EmbeddingCache",
    "HashEmbedder",
    "InMemoryEmbeddingCache",
    "LangChainEmbedder",
    "SqliteEmbeddingCache",
    "cache_key",
    "embedder_signature",
    "ensure_embedder",
    "init_embedder",
]
