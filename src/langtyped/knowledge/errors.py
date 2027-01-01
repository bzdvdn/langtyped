"""Errors raised by the knowledge/RAG layer."""

from __future__ import annotations

from typing import Any


class KnowledgeError(RuntimeError):
    """Base error for knowledge ingestion and retrieval."""


class ConfigError(KnowledgeError, ValueError):
    """Invalid knowledge configuration or request argument."""


class SourceError(KnowledgeError):
    """Connector/source ingestion error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class EmbeddingError(KnowledgeError):
    """Embedding provider or response failure."""


class KnowledgeIndexError(KnowledgeError):
    """Vector index failure (dimension mismatch, storage error, ...)."""


__all__ = [
    "ProviderConfigError",
    "ConfigError",
    "EmbeddingError",
    "KnowledgeError",
    "KnowledgeIndexError",
    "SourceError",
]


class ProviderConfigError(ConfigError):
    """A provider spec could not be built (missing key, unknown provider...)."""

    def __init__(
        self,
        reason: str,
        spec: Any = None,
        cause: BaseException | None = None,
    ) -> None:
        self.reason = reason
        self.spec = spec
        self.cause = cause
        super().__init__(f"provider configuration error ({reason})")
