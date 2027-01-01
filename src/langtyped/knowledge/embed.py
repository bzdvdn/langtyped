"""Embeddings for the knowledge/RAG layer.

Any LangChain ``Embeddings`` provider object works directly
(``OpenAIEmbeddings(model=...)``, ``init_embeddings("openai:...")``,
HuggingFace, Ollama, ...). :class:`HashEmbedder` is a deterministic offline
embedder for tests/demos; :class:`CachingEmbedder` adds a signature-aware
cache. langtyped does not reimplement provider HTTP clients: provider
packages come from LangChain.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import shelve
import sqlite3
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, cast

from langchain_core.embeddings import Embeddings

from ._util import sha256_text, tokenize
from .errors import (
    ConfigError,
    EmbeddingError,
    KnowledgeIndexError,
    ProviderConfigError,
)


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
    """Validate an embedder object (langtyped or LangChain ``Embeddings``)."""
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
    the provider you use. Optional ``langtyped[langchain]`` installs
    ``langchain`` + ``langchain-openai``.
    """
    if not model.strip():
        raise ConfigError("model must not be empty")
    try:
        from langchain.embeddings import init_embeddings
    except ImportError as exc:
        raise ConfigError(
            "init_embedder requires the 'langchain' extra; install "
            "langtyped[langchain] or the LangChain provider package"
        ) from exc
    try:
        embeddings = init_embeddings(model, provider=provider, **kwargs)
    except ImportError as exc:
        raise ConfigError(
            f"LangChain embedding provider for {model!r} is not installed; "
            "install the provider package (e.g. langtyped[langchain] "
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


_CACHE_GUARD = threading.Lock()


class FileEmbeddingCache:
    """Persistent embedding cache backed by the stdlib ``shelve`` module."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._shelf: shelve.Shelf[Any] | None = None

    def _open(self) -> shelve.Shelf[Any]:
        if self._shelf is None:
            self._shelf = shelve.open(  # noqa: SIM115
                self.path, flag="c", writeback=False
            )
        return self._shelf

    def get(self, key: str) -> list[float] | None:
        with _CACHE_GUARD:
            value = self._open().get(key)
            return None if value is None else [float(item) for item in value]

    def set(self, key: str, vector: list[float]) -> None:
        with _CACHE_GUARD:
            shelf = self._open()
            shelf[key] = [float(item) for item in vector]
            shelf.sync()

    def close(self) -> None:
        with _CACHE_GUARD:
            if self._shelf is not None:
                self._shelf.close()
                self._shelf = None

    def __enter__(self) -> FileEmbeddingCache:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class ProviderEmbedder:
    """Batching + dimension validation wrapper around any embedding provider."""

    def __init__(
        self,
        provider: Any,
        *,
        dimensions: int | None = None,
        batch_size: int = 64,
        max_concurrency: int = 4,
        signature: str | None = None,
    ) -> None:
        if dimensions is not None and dimensions < 1:
            raise ConfigError("dimensions must be >= 1")
        if batch_size < 1:
            raise ConfigError("batch_size must be >= 1")
        if max_concurrency < 1:
            raise ConfigError("max_concurrency must be >= 1")
        self.provider = ensure_embedder(provider)
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_concurrency = max_concurrency
        self.signature = signature or embedder_signature(self.provider)
        model = getattr(self.provider, "model", None) or getattr(
            self.provider, "model_name", None
        )
        if isinstance(model, str) and model:
            self.model = model

    def _check(self, vectors: Any, expected: int) -> list[list[float]]:
        result: list[list[float]] = []
        items = list(vectors)
        if len(items) != expected:
            raise ConfigError(
                f"embedder returned {len(items)} vectors for {expected} texts"
            )
        for vector in items:
            values = [float(item) for item in vector]
            if not values:
                raise ConfigError("embedder returned an empty vector")
            if self.dimensions is not None and len(values) != self.dimensions:
                raise ConfigError(
                    f"embedding provider is {self.dimensions}-dimensional, but "
                    f"a {len(values)}-dimensional vector arrived"
                )
            result.append(values)
        return result

    def _batches(self, texts: Sequence[str]) -> list[list[str]]:
        text_list = list(texts)
        return [
            text_list[start : start + self.batch_size]
            for start in range(0, len(text_list), self.batch_size)
        ]

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        return self._check(self.provider.embed_documents(batch), len(batch))

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        batches = self._batches(texts)
        if not batches:
            return []
        if len(batches) == 1 or self.max_concurrency <= 1:
            results = [self._embed_batch(batch) for batch in batches]
        else:
            workers = min(self.max_concurrency, len(batches))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(self._embed_batch, batches))
        return [vector for vectors in results for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self._check([self.provider.embed_query(text)], 1)[0]

    async def aembed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        batches = self._batches(texts)
        if not batches:
            return []
        semaphore = asyncio.Semaphore(self.max_concurrency)
        async_method = getattr(self.provider, "aembed_documents", None)

        async def run_batch(batch: list[str]) -> list[list[float]]:
            async with semaphore:
                if callable(async_method):
                    vectors = async_method(batch)
                    if inspect.isawaitable(vectors):
                        vectors = await vectors
                else:
                    vectors = await asyncio.to_thread(
                        self.provider.embed_documents, batch
                    )
                return self._check(vectors, len(batch))

        results = await asyncio.gather(*(run_batch(batch) for batch in batches))
        return [vector for vectors in results for vector in vectors]

    async def aembed_query(self, text: str) -> list[float]:
        async_method = getattr(self.provider, "aembed_query", None)
        if callable(async_method):
            vector = async_method(text)
            if inspect.isawaitable(vector):
                vector = await vector
        else:
            vector = await asyncio.to_thread(self.embed_query, text)
        return self._check([vector], 1)[0]

    def close(self) -> None:
        closer = getattr(self.provider, "close", None)
        if callable(closer):
            closer()

    async def aclose(self) -> None:
        closer = getattr(self.provider, "aclose", None) or getattr(
            self.provider, "close", None
        )
        if callable(closer):
            result = closer()
            if hasattr(result, "__await__"):
                await result


class _OpenAICompatibleEmbedder:
    """Minimal sync OpenAI-compatible ``/embeddings`` client."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None,
        proxy: str | None,
        timeout: float,
        retry_attempts: int,
        retry_backoff: float,
        min_interval: float,
        auth_header: str | None,
        auth_scheme: str | None,
        raw_key: bool,
        verify: bool | str,
        transport: Any | None = None,
    ) -> None:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ConfigError(
                "EmbeddingSpec requires optional dependency 'httpx'; install "
                "with: pip install 'langtyped[knowledge]'"
            ) from exc
        self._httpx = httpx
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.proxy = proxy
        self.timeout = timeout
        self.retry_attempts = retry_attempts
        self.retry_backoff = retry_backoff
        self.min_interval = min_interval
        self.auth_header = auth_header or "Authorization"
        self.auth_scheme = None if raw_key else (auth_scheme or "Bearer")
        self._last_call = 0.0
        self._pace_lock = threading.Lock()
        kwargs: dict[str, Any] = {
            "timeout": timeout,
            "verify": verify,
            "follow_redirects": True,
        }
        if proxy:
            kwargs["proxy"] = proxy
        if transport is not None:
            kwargs["transport"] = transport
        self._client = httpx.Client(**kwargs)
        self.signature = f"openai-compatible:{model}:{self.base_url}"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            value = (
                f"{self.auth_scheme} {self.api_key}"
                if self.auth_scheme
                else self.api_key
            )
            headers[self.auth_header] = value
        return headers

    def _pace(self) -> None:
        if self.min_interval <= 0:
            return
        with self._pace_lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def _post(self, texts: Sequence[str]) -> list[list[float]]:
        url = f"{self.base_url}/embeddings"
        payload = {"model": self.model, "input": list(texts)}
        last_error: BaseException | None = None
        for attempt in range(1, self.retry_attempts + 1):
            self._pace()
            try:
                response = self._client.post(url, json=payload, headers=self._headers())
                if response.status_code >= 400:
                    if (
                        response.status_code in (408, 429)
                        or response.status_code >= 500
                    ):
                        raise EmbeddingError(
                            f"embedding endpoint returned HTTP {response.status_code}"
                        )
                    raise ConfigError(
                        f"embedding endpoint returned HTTP {response.status_code}: "
                        f"{response.text[:300]}"
                    )
                raw = response.json()
            except ConfigError:
                raise
            except (EmbeddingError, self._httpx.HTTPError, ValueError) as exc:
                last_error = exc
                if attempt < self.retry_attempts:
                    time.sleep(self.retry_backoff * (2 ** (attempt - 1)))
                    continue
                if isinstance(exc, EmbeddingError):
                    raise
                raise EmbeddingError(f"embedding request failed: {exc}") from exc
            data = raw.get("data") if isinstance(raw, Mapping) else None
            if not isinstance(data, list):
                raise EmbeddingError("embedding response missing 'data' list")
            ordered: list[list[float] | None] = [None] * len(texts)
            for position, item in enumerate(data):
                if not isinstance(item, Mapping):
                    continue
                index = item.get("index", position)
                try:
                    slot = int(index)
                except (TypeError, ValueError):
                    slot = position
                if 0 <= slot < len(ordered):
                    vector = item.get("embedding")
                    if isinstance(vector, Sequence):
                        ordered[slot] = [float(value) for value in vector]
            if any(item is None for item in ordered):
                raise EmbeddingError("embedding response returned incomplete vectors")
            return [cast(list[float], item) for item in ordered]
        raise EmbeddingError(f"embedding request failed: {last_error}")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._post(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._post([text])[0]

    def close(self) -> None:
        self._client.close()

    async def aclose(self) -> None:
        self.close()


_EMBEDDER_FACTORIES: dict[str, tuple[str, str]] = {
    "openai": ("langchain_openai", "OpenAIEmbeddings"),
    "mistral": ("langchain_mistralai", "MistralAIEmbeddings"),
    "openrouter": ("langchain_openai", "OpenAIEmbeddings"),
    "together": ("langchain_together", "TogetherEmbeddings"),
    "fireworks": ("langchain_fireworks", "FireworksEmbeddings"),
    "qwen": ("langchain_qwen", "QwenEmbeddings"),
    "nvidia": ("langchain_nvidia_ai_endpoints", "NVIDIAEmbeddings"),
}
_PROVIDER_ALIASES = {
    "compatible": "openai-compatible",
    "custom": "openai-compatible",
    "local": "openai-compatible",
    "vllm": "openai-compatible",
    "lmstudio": "openai-compatible",
    "openai_compatible": "openai-compatible",
}


@dataclass(frozen=True, slots=True)
class EmbeddingSpec:
    """Declarative embedding provider configuration (reactifact-compatible).

    Supported providers are OpenAI-compatible endpoints (including custom/local
    endpoints via ``provider="openai-compatible"``/``"custom"``) and optional
    LangChain provider packages for known provider names.
    """

    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    api_key_env: str | None = None
    proxy: str | None = None
    timeout: float = 60.0
    retry_attempts: int = 3
    retry_backoff: float = 0.5
    min_interval: float = 0.0
    auth_header: str | None = None
    auth_scheme: str | None = None
    raw_key: bool = False
    allow_anonymous: bool = False
    verify: bool | str = True
    transport: Any | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.provider is not None and not self.provider.strip():
            raise ValueError(
                "EmbeddingSpec.provider must be a non-empty string or None"
            )
        if self.timeout <= 0:
            raise ValueError("EmbeddingSpec.timeout must be > 0")
        if self.retry_attempts < 1:
            raise ValueError("EmbeddingSpec.retry_attempts must be >= 1")
        if self.retry_backoff < 0:
            raise ValueError("EmbeddingSpec.retry_backoff must be >= 0")
        if self.min_interval < 0:
            raise ValueError("EmbeddingSpec.min_interval must be >= 0")
        if self.api_key_env is not None and not self.api_key_env.strip():
            raise ValueError("EmbeddingSpec.api_key_env must be a non-empty string")

    @classmethod
    def from_mapping(
        cls, values: Mapping[str, Any], *, prefix: str = ""
    ) -> EmbeddingSpec | None:
        normalized = {str(key).lower(): value for key, value in dict(values).items()}

        def get(name: str) -> Any:
            key = f"{prefix}{name}".lower() if prefix else name.lower()
            return normalized.get(key)

        def string(name: str) -> str | None:
            value = get(name)
            secret = getattr(value, "get_secret_value", None)
            if callable(secret):
                value = secret()
            if value is None:
                return None
            text = str(value).strip()
            return text or None

        provider = string("provider")
        model = string("model") or string("model_name")
        base_url = string("base_url")
        api_key = string("api_key") or string("api_token")
        api_key_env = string("api_key_env") or string("api_token_env")
        if not any((provider, model, base_url)):
            return None
        kwargs: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "base_url": base_url,
            "api_key": api_key,
            "api_key_env": api_key_env,
            "proxy": string("proxy"),
            "auth_header": string("auth_header"),
            "auth_scheme": string("auth_scheme"),
        }
        for name in (
            "timeout",
            "retry_attempts",
            "retry_backoff",
            "min_interval",
            "raw_key",
            "allow_anonymous",
            "verify",
        ):
            value = get(name)
            if value is not None:
                kwargs[name] = value
        timeout_seconds = get("timeout_seconds")
        if timeout_seconds is not None and "timeout" not in kwargs:
            kwargs["timeout"] = timeout_seconds
        return cls(**kwargs)

    @classmethod
    def from_env(cls, *, prefix: str = "LANGTYPED_EMBEDDING_") -> EmbeddingSpec | None:
        return cls.from_mapping(os.environ, prefix=prefix)

    def _provider_name(self) -> str:
        name = (self.provider or "").strip().lower().replace("_", "-")
        if name:
            return _PROVIDER_ALIASES.get(name, name)
        host = (self.base_url or "").lower()
        if "openrouter.ai" in host:
            return "openrouter"
        return "openai"

    @property
    def is_configured(self) -> bool:
        return bool(self.provider or self.model or self.base_url)

    def _key(self) -> str | None:
        if self.api_key is not None:
            return self.api_key or None
        secret = getattr(self.api_key, "get_secret_value", None)
        if callable(secret):
            return secret() or None
        if self.api_key_env:
            return os.getenv(self.api_key_env) or None
        return None

    @property
    def _has_explicit_key(self) -> bool:
        return self.api_key is not None or bool(self.api_key_env)

    def build(
        self, *, on_error: Callable[[str, BaseException | None], None] | None = None
    ) -> Embedder | None:
        try:
            provider = self._build_unpaced(on_error=on_error)
        except Exception as exc:  # noqa: BLE001 - availability is an outcome
            self._report(on_error, "build_error", exc)
            return None
        if provider is None:
            return None
        if self.min_interval > 0:
            # Pacing is implemented inside the HTTP client; wrapper providers
            # keep the configured spacing via a tiny paced wrapper below.
            return _PacedEmbedder(provider, min_interval=self.min_interval)
        return provider

    def build_required(
        self, *, on_error: Callable[[str, BaseException | None], None] | None = None
    ) -> Embedder:
        errors: list[tuple[str, BaseException | None]] = []

        def report(reason: str, exc: BaseException | None) -> None:
            errors.append((reason, exc))
            if on_error is not None:
                on_error(reason, exc)

        provider = self.build(on_error=report)
        if provider is not None:
            return provider
        reason, exc = errors[0] if errors else ("unknown_provider", None)
        raise ProviderConfigError(reason, self, exc)

    def _build_unpaced(
        self, *, on_error: Callable[[str, BaseException | None], None] | None = None
    ) -> Embedder | None:
        name = self._provider_name()
        if name == "openai-compatible":
            return self._build_compatible(on_error)
        if (
            name == "openai"
            and not self._has_explicit_key
            and not self.allow_anonymous
            and self.base_url is None
            and self.api_key_env is None
        ):
            self._report(on_error, "missing_key", None)
            return None
        if name in {"openai", "openrouter"} and self.base_url:
            return self._build_compatible(on_error)
        if name in _EMBEDDER_FACTORIES:
            return self._build_factory(_EMBEDDER_FACTORIES[name], on_error)
        self._report(on_error, "unknown_provider", None)
        return None

    def _build_factory(
        self,
        provider: tuple[str, str],
        on_error: Callable[[str, BaseException | None], None] | None,
    ) -> Embedder | None:
        if self._has_explicit_key and self._key() is None:
            self._report(on_error, "missing_key", None)
            return None
        module_name, class_name = provider
        try:
            module = import_module(module_name)
        except ImportError:
            self._report(on_error, "missing_dependency", None)
            return None
        factory = getattr(module, class_name)
        kwargs: dict[str, Any] = {}
        if self.model:
            kwargs["model"] = self.model
        if self.base_url:
            kwargs["base_url"] = self.base_url
        key = self._key()
        if key:
            kwargs["api_key"] = key
        if self.proxy:
            kwargs["proxy"] = self.proxy
        try:
            built = factory(**kwargs)
        except Exception as exc:  # noqa: BLE001
            self._report(on_error, "build_error", exc)
            return None
        return ensure_embedder(built)

    def _build_compatible(
        self, on_error: Callable[[str, BaseException | None], None] | None
    ) -> Embedder | None:
        if not self.base_url:
            self._report(on_error, "missing_base_url", None)
            return None
        if not self.model:
            self._report(on_error, "missing_model", None)
            return None
        if self._has_explicit_key and self._key() is None:
            self._report(on_error, "missing_key", None)
            return None
        key = self._key()
        if key is None and not self.allow_anonymous:
            self._report(on_error, "missing_key", None)
            return None
        try:
            built = _OpenAICompatibleEmbedder(
                model=self.model,
                base_url=self.base_url,
                api_key=key,
                proxy=self.proxy,
                timeout=self.timeout,
                retry_attempts=self.retry_attempts,
                retry_backoff=self.retry_backoff,
                min_interval=self.min_interval,
                auth_header=self.auth_header,
                auth_scheme=self.auth_scheme,
                raw_key=self.raw_key,
                verify=self.verify,
                transport=self.transport,
            )
        except Exception as exc:  # noqa: BLE001
            self._report(on_error, "build_error", exc)
            return None
        return built

    def describe(self) -> dict[str, Any]:
        return {
            "provider": self._provider_name(),
            "model": self.model,
            "base_url": self.base_url,
            "configured": self.is_configured,
            "has_api_key": self._key() is not None,
            "api_key_env": self.api_key_env,
            "allow_anonymous": self.allow_anonymous,
            "timeout": self.timeout,
            "retry_attempts": self.retry_attempts,
            "retry_backoff": self.retry_backoff,
            "min_interval": self.min_interval,
        }

    @staticmethod
    def _report(
        on_error: Callable[[str, BaseException | None], None] | None,
        reason: str,
        exc: BaseException | None,
    ) -> None:
        if on_error is not None:
            on_error(reason, exc)


class _PacedEmbedder:
    def __init__(self, delegate: Embedder, *, min_interval: float) -> None:
        self.delegate = delegate
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last = 0.0

    def _wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self._wait()
        return self.delegate.embed_documents(list(texts))

    def embed_query(self, text: str) -> list[float]:
        self._wait()
        return self.delegate.embed_query(text)

    def close(self) -> None:
        closer = getattr(self.delegate, "close", None)
        if callable(closer):
            closer()

    async def aclose(self) -> None:
        closer = getattr(self.delegate, "aclose", None) or getattr(
            self.delegate, "close", None
        )
        if callable(closer):
            result = closer()
            if hasattr(result, "__await__"):
                await result


__all__ = [
    "CachingEmbedder",
    "Embedder",
    "EmbeddingCache",
    "EmbeddingSpec",
    "FileEmbeddingCache",
    "HashEmbedder",
    "InMemoryEmbeddingCache",
    "LangChainEmbedder",
    "ProviderEmbedder",
    "SqliteEmbeddingCache",
    "cache_key",
    "embedder_signature",
    "ensure_embedder",
    "init_embedder",
]
