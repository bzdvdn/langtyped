"""Optional DeepSeek / OpenRouter LLM integration for the DevOps example.

Uses the LangChain ``ChatOpenAI`` provider (OpenAI-compatible ``base_url``;
install the ``langchain`` extra) and ``python-dotenv`` for ``.env`` files.
Keys are read from environment variables or a local ``.env`` file and never
exposed in API responses, trace spans or logs.
"""

from __future__ import annotations

from .client import LLMClient, LLMError
from .config import (
    DEFAULT_BASE_URLS,
    DEFAULT_MODELS,
    LLMConfig,
    _read_dotenv_file,
    default_env_files,
    resolve_llm_config,
)

__all__ = [
    "DEFAULT_BASE_URLS",
    "DEFAULT_MODELS",
    "LLMClient",
    "LLMConfig",
    "LLMError",
    "_read_dotenv_file",
    "default_env_files",
    "resolve_llm_config",
]
