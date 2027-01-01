"""Optional OpenAI-compatible LLM backend for reply polishing.

Offline mode is the default: without a configured key ``SupportLLM`` is inert
and ``ReplyWriter`` returns deterministic replies. The model only phrases a
verified draft; ``polish.py`` rejects any change to order ids or money tokens.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Provider = Literal["deepseek", "openrouter"]

DEFAULT_BASE_URLS: dict[Provider, str] = {
    "deepseek": "https://api.deepseek.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
DEFAULT_MODELS: dict[Provider, str] = {
    "deepseek": "deepseek-chat",
    "openrouter": "deepseek/deepseek-chat",
}


class SupportLLMError(RuntimeError):
    """Raised when the optional provider cannot produce a reply."""


@dataclass(frozen=True)
class SupportLLMConfig:
    provider: Provider
    model: str
    base_url: str
    api_key: str = field(repr=False)
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "timeout_s": self.timeout_s,
        }


def _default_env_files() -> list[Path]:
    return [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"]


def _dotenv_values(path: Path) -> dict[str, str]:
    try:
        from dotenv import dotenv_values
    except ImportError:  # pragma: no cover - dev extra includes python-dotenv
        return {}
    parsed = dotenv_values(path)
    return {
        str(key): str(value)
        for key, value in parsed.items()
        if key is not None and value is not None and str(value) != ""
    }


def _merged_env(
    environ: Mapping[str, str] | None, env_file: str | Path | None
) -> dict[str, str]:
    values: dict[str, str] = {}
    if environ is None:
        paths = [Path(env_file)] if env_file is not None else _default_env_files()
        for path in paths:
            if path.is_file():
                for key, value in _dotenv_values(path).items():
                    values.setdefault(key, value)
        values.update(os.environ)
    else:
        if env_file is not None:
            path = Path(env_file)
            if path.is_file():
                values.update(_dotenv_values(path))
        values.update(environ)
    return values


def _text(values: Mapping[str, str], key: str) -> str:
    return str(values.get(key, "")).strip()


def resolve_llm_config(
    environ: Mapping[str, str] | None = None,
    *,
    env_file: str | Path | None = None,
) -> SupportLLMConfig | None:
    """Resolve ``SUPPORT_LLM_*``/provider keys from env/``.env`` (None=offline)."""
    values = _merged_env(environ, env_file)
    provider_raw = _text(values, "SUPPORT_LLM_PROVIDER").lower() or "auto"
    if provider_raw in {"none", "off", "offline", "disabled", "0", "false"}:
        return None
    if provider_raw == "auto":
        if _text(values, "DEEPSEEK_API_KEY"):
            provider: Provider = "deepseek"
        elif _text(values, "OPENROUTER_API_KEY"):
            provider = "openrouter"
        elif _text(values, "SUPPORT_LLM_API_KEY"):
            raise ValueError(
                "SUPPORT_LLM_PROVIDER=auto requires DEEPSEEK_API_KEY or "
                "OPENROUTER_API_KEY; set SUPPORT_LLM_PROVIDER=deepseek or "
                "openrouter when using SUPPORT_LLM_API_KEY"
            )
        else:
            return None
    elif provider_raw == "deepseek":
        provider = "deepseek"
    elif provider_raw == "openrouter":
        provider = "openrouter"
    else:
        raise ValueError(
            "SUPPORT_LLM_PROVIDER must be one of: auto, deepseek, openrouter, none"
        )
    key_name = "DEEPSEEK_API_KEY" if provider == "deepseek" else "OPENROUTER_API_KEY"
    api_key = _text(values, "SUPPORT_LLM_API_KEY") or _text(values, key_name)
    if not api_key:
        raise ValueError(
            f"SUPPORT_LLM_PROVIDER={provider} requires {key_name} "
            "(or SUPPORT_LLM_API_KEY) in the environment or .env"
        )
    model = _text(values, "SUPPORT_LLM_MODEL") or DEFAULT_MODELS[provider]
    base_url = (
        _text(values, "SUPPORT_LLM_BASE_URL") or DEFAULT_BASE_URLS[provider]
    ).rstrip("/")
    timeout_raw = _text(values, "SUPPORT_LLM_TIMEOUT") or "30"
    try:
        timeout_s = float(timeout_raw)
    except ValueError as exc:
        raise ValueError("SUPPORT_LLM_TIMEOUT must be a positive number") from exc
    if timeout_s <= 0:
        raise ValueError("SUPPORT_LLM_TIMEOUT must be a positive number")
    return SupportLLMConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout_s=timeout_s,
    )


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        text = "".join(parts)
    else:
        text = str(content)
    if not text.strip():
        raise SupportLLMError("LLM returned empty content")
    return text.strip()


class SupportLLM:
    """Small LangChain ``ChatOpenAI`` wrapper with an offline status."""

    def __init__(
        self,
        config: SupportLLMConfig | None = None,
        *,
        model: Any | None = None,
    ) -> None:
        self.config = config
        if model is not None:
            self._model: Any | None = model
        elif config is not None:
            self._model = self._build_chat_model(config)
        else:
            self._model = None

    @staticmethod
    def _build_chat_model(config: SupportLLMConfig) -> Any:
        try:
            from langchain_openai import ChatOpenAI
            from pydantic import SecretStr
        except ImportError as exc:
            raise SupportLLMError(
                "SupportLLM requires the 'langchain' extra (langchain-openai); "
                "install langtyped[langchain]"
            ) from exc
        base_url = config.base_url
        if base_url.endswith("/chat/completions"):
            base_url = base_url[: -len("/chat/completions")]
        headers = (
            {"X-Title": "langtyped support"}
            if config.provider == "openrouter"
            else None
        )
        return ChatOpenAI(
            model=config.model,
            api_key=SecretStr(config.api_key),
            base_url=base_url,
            timeout=config.timeout_s,
            default_headers=headers,
            max_retries=0,
        )

    @property
    def enabled(self) -> bool:
        return self._model is not None

    def status(self) -> dict[str, Any]:
        if self._model is None:
            return {
                "enabled": False,
                "provider": "offline",
                "model": "deterministic",
                "base_url": "",
                "timeout_s": 0.0,
            }
        if self.config is None:
            model_name = str(
                getattr(self._model, "model_name", type(self._model).__name__)
            )
            return {
                "enabled": True,
                "provider": "custom",
                "model": model_name,
                "base_url": "",
                "timeout_s": 0.0,
            }
        return self.config.status()

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 300,
        temperature: float = 0.0,
    ) -> str:
        if self._model is None:
            raise SupportLLMError("LLM is not configured")
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        converted = []
        for message in messages:
            role = str(message.get("role") or "user")
            content = str(message.get("content") or "")
            if role == "system":
                converted.append(SystemMessage(content=content))
            elif role == "assistant":
                converted.append(AIMessage(content=content))
            else:
                converted.append(HumanMessage(content=content))
        status = self.status()
        provider = str(status.get("provider") or "custom")
        model_name = str(status.get("model") or "custom")
        metadata = {
            "provider": provider,
            "model": model_name,
            "ls_provider": provider,
            "ls_model_name": model_name,
        }
        try:
            bound = self._model.bind(temperature=temperature, max_tokens=max_tokens)
            result = bound.invoke(
                converted,
                config={"metadata": metadata, "tags": [f"provider:{provider}"]},
            )
        except SupportLLMError:
            raise
        except Exception as exc:  # noqa: BLE001 - provider errors are domain errors
            raise SupportLLMError(f"LLM request failed: {exc}") from exc
        return _message_text(result)


__all__ = [
    "DEFAULT_BASE_URLS",
    "DEFAULT_MODELS",
    "Provider",
    "SupportLLM",
    "SupportLLMConfig",
    "SupportLLMError",
    "resolve_llm_config",
]
