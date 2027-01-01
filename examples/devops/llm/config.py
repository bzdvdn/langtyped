"""Environment and ``.env`` resolution for the optional DevOps LLM."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values

Provider = Literal["deepseek", "openrouter"]

DEFAULT_BASE_URLS: dict[Provider, str] = {
    "deepseek": "https://api.deepseek.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
DEFAULT_MODELS: dict[Provider, str] = {
    "deepseek": "deepseek-chat",
    "openrouter": "deepseek/deepseek-chat",
}


@dataclass(frozen=True)
class LLMConfig:
    """Resolved provider configuration. The API key is excluded from repr."""

    provider: Provider
    model: str
    base_url: str
    api_key: str = field(repr=False)
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))

    def status(self) -> dict[str, Any]:
        """Safe status payload for UI/logging (never includes the API key)."""
        return {
            "enabled": True,
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "timeout_s": self.timeout_s,
        }


def default_env_files() -> list[Path]:
    """``.env`` candidates: current working dir first, then this example dir."""
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"]
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def _read_dotenv_file(path: Path) -> dict[str, str]:
    """Read a ``.env`` file with python-dotenv, skipping empty values."""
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
        paths = [Path(env_file)] if env_file is not None else default_env_files()
        for path in paths:
            if path.is_file():
                for key, value in _read_dotenv_file(path).items():
                    values.setdefault(key, value)
        values.update(os.environ)
        return values
    if env_file is not None:
        path = Path(env_file)
        if path.is_file():
            values.update(_read_dotenv_file(path))
    values.update(environ)
    return values


def _value(values: Mapping[str, str], key: str) -> str:
    return str(values.get(key, "")).strip()


def resolve_llm_config(
    environ: Mapping[str, str] | None = None,
    *,
    env_file: str | Path | None = None,
) -> LLMConfig | None:
    """Resolve provider config from env / ``.env``; ``None`` means offline.

    With ``DEVOPS_LLM_PROVIDER=auto`` (default) DeepSeek is preferred when
    ``DEEPSEEK_API_KEY`` is present, then OpenRouter via
    ``OPENROUTER_API_KEY``. With no keys the assistant stays deterministic.
    """
    values = _merged_env(environ, env_file)
    provider_raw = _value(values, "DEVOPS_LLM_PROVIDER").lower() or "auto"
    if provider_raw in {"none", "off", "offline", "disabled", "0", "false"}:
        return None
    if provider_raw == "auto":
        if _value(values, "DEEPSEEK_API_KEY"):
            provider: Provider = "deepseek"
        elif _value(values, "OPENROUTER_API_KEY"):
            provider = "openrouter"
        elif _value(values, "DEVOPS_LLM_API_KEY"):
            raise ValueError(
                "DEVOPS_LLM_PROVIDER=auto requires DEEPSEEK_API_KEY or "
                "OPENROUTER_API_KEY; set DEVOPS_LLM_PROVIDER=deepseek or "
                "openrouter when using DEVOPS_LLM_API_KEY"
            )
        else:
            return None
    elif provider_raw == "deepseek":
        provider = "deepseek"
    elif provider_raw == "openrouter":
        provider = "openrouter"
    else:
        raise ValueError(
            "DEVOPS_LLM_PROVIDER must be one of: auto, deepseek, openrouter, none"
        )

    key_name = "DEEPSEEK_API_KEY" if provider == "deepseek" else "OPENROUTER_API_KEY"
    api_key = _value(values, "DEVOPS_LLM_API_KEY") or _value(values, key_name)
    if not api_key:
        raise ValueError(
            f"DEVOPS_LLM_PROVIDER={provider} requires {key_name} "
            "(or DEVOPS_LLM_API_KEY) in the environment or .env"
        )
    model = _value(values, "DEVOPS_LLM_MODEL") or DEFAULT_MODELS[provider]
    base_url = (
        _value(values, "DEVOPS_LLM_BASE_URL") or DEFAULT_BASE_URLS[provider]
    ).rstrip("/")
    timeout_raw = _value(values, "DEVOPS_LLM_TIMEOUT") or "30"
    try:
        timeout_s = float(timeout_raw)
    except ValueError as exc:
        raise ValueError(
            "DEVOPS_LLM_TIMEOUT must be a positive number of seconds"
        ) from exc
    if timeout_s <= 0:
        raise ValueError("DEVOPS_LLM_TIMEOUT must be a positive number of seconds")
    return LLMConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout_s=timeout_s,
    )


__all__ = [
    "DEFAULT_BASE_URLS",
    "DEFAULT_MODELS",
    "LLMConfig",
    "Provider",
    "default_env_files",
    "resolve_llm_config",
]
