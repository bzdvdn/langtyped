"""Optional DeepSeek / OpenRouter LLM integration for the DevOps example.

Uses the LangChain ``ChatOpenAI`` provider (OpenAI-compatible ``base_url``;
install the ``langchain`` extra) and ``python-dotenv`` for ``.env`` files.
Keys are read from environment variables or a local ``.env`` file and never
exposed in API responses, trace spans or logs.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import SecretStr, ValidationError

from .models import Intent

Provider = Literal["deepseek", "openrouter"]

DEFAULT_BASE_URLS: dict[Provider, str] = {
    "deepseek": "https://api.deepseek.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
DEFAULT_MODELS: dict[Provider, str] = {
    "deepseek": "deepseek-chat",
    "openrouter": "deepseek/deepseek-chat",
}

_INTENT_PROMPT = """You classify requests for a DevOps assistant.
Return ONLY one JSON object (no markdown, no explanations) with exactly these keys:
- domain: "k8s" | "gitlab" | "ansible" | "general"
- action: "diagnose" | "restart" | "list_mrs" | "run_playbook" | "reply"
- target: deployment name for a Kubernetes restart, otherwise ""
- namespace: Kubernetes namespace or null
- project: GitLab project path (e.g. "platform/api") or null
- playbook: Ansible playbook filename (e.g. "site.yml") or null
- hosts: Ansible hosts expression (e.g. "web hosts") or null
- reason: short explanation or ""

Rules:
- Pods / Kubernetes / namespace health -> domain "k8s", action "diagnose".
- Restart / rollout restart a deployment -> domain "k8s", action "restart".
- Merge requests / GitLab -> domain "gitlab", action "list_mrs".
- Ansible playbook / site.yml / deploy.yml -> domain "ansible", action "run_playbook".
- Anything else -> domain "general", action "reply".
- Never invent credentials, tickets, permissions or extra facts.
"""

_REPLY_PROMPT = """You rewrite verified DevOps tool output into a concise, helpful reply.
Use ONLY the facts in the verified tool output: keep every name, namespace,
count, ID, flag and limit exactly as written. Do not add or invent facts or
actions. Reply in the same language as the user request. Return only the
reply text with no preamble or markdown fences."""

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when the configured LLM provider cannot produce an answer."""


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
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"]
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


def _to_langchain_messages(messages: list[dict[str, str]]) -> list[BaseMessage]:
    converted: list[BaseMessage] = []
    for message in messages:
        role = str(message.get("role") or "user")
        content = str(message.get("content") or "")
        if role == "system":
            converted.append(SystemMessage(content=content))
        elif role == "assistant":
            converted.append(AIMessage(content=content))
        else:
            converted.append(HumanMessage(content=content))
    return converted


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                part_text = part.get("text")
                if isinstance(part_text, str):
                    parts.append(part_text)
            elif isinstance(part, str):
                parts.append(part)
        text = "".join(parts)
    else:
        text = str(content)
    if not text.strip():
        raise LLMError("LLM returned empty content")
    return text


def _provider_error(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if status is not None:
        return f"LLM provider returned HTTP {status}: {exc}"
    return f"LLM request failed: {exc}"


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


_ALLOWED_ACTIONS: dict[str, set[str]] = {
    "k8s": {"diagnose", "restart"},
    "gitlab": {"list_mrs"},
    "ansible": {"run_playbook"},
    "general": {"reply"},
}


def _clean_optional(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_model_intent(data: dict[str, Any]) -> Intent | None:
    cleaned = dict(data)
    if cleaned.get("target") is None:
        cleaned["target"] = ""
    if cleaned.get("reason") is None:
        cleaned["reason"] = ""
    for key in ("namespace", "project", "playbook", "hosts"):
        if key in cleaned:
            cleaned[key] = _clean_optional(cleaned[key])
    try:
        intent = Intent.model_validate(cleaned)
    except ValidationError:
        return None
    allowed = _ALLOWED_ACTIONS.get(intent.domain, set())
    if intent.action not in allowed:
        return None
    if intent.domain == "general" and not intent.reason:
        intent = intent.model_copy(
            update={
                "reason": (
                    "Ask about Kubernetes pods, GitLab merge requests "
                    "or Ansible playbooks."
                )
            }
        )
    return intent


class LLMClient:
    """LangChain ``ChatOpenAI`` wrapper with deterministic-offline status.

    ``config=None`` creates an inert client (``enabled`` is ``False``) used
    when no API key is configured or ``--offline`` is passed. Pass ``model=``
    (any LangChain chat model) to inject a custom provider/test double.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        model: BaseChatModel | None = None,
    ) -> None:
        self.config = config
        self._model: BaseChatModel | None
        if model is not None:
            self._model = model
        elif config is not None:
            self._model = _build_chat_model(config)
        else:
            self._model = None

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
        max_tokens: int = 600,
        temperature: float = 0.0,
    ) -> str:
        if self._model is None:
            raise LLMError("LLM is not configured")
        config = self.config
        model_name = (
            config.model
            if config is not None
            else str(getattr(self._model, "model_name", type(self._model).__name__))
        )
        provider = config.provider if config is not None else "custom"
        langchain_messages = _to_langchain_messages(messages)
        metadata = {
            "provider": provider,
            "model": model_name,
            "ls_provider": provider,
            "ls_model_name": model_name,
        }
        try:
            bound = self._model.bind(temperature=temperature, max_tokens=max_tokens)
            result = bound.invoke(
                langchain_messages,
                config={"metadata": metadata, "tags": [f"provider:{provider}"]},
            )
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001 — provider errors are domain errors
            raise LLMError(_provider_error(exc)) from exc
        return _message_text(result)

    def classify_intent(self, text: str) -> Intent | None:
        """Return a validated LLM intent, or ``None`` so callers fall back."""
        if not self.enabled:
            return None
        messages = [
            {"role": "system", "content": _INTENT_PROMPT},
            {"role": "user", "content": text},
        ]
        try:
            raw = self.complete(messages, max_tokens=300, temperature=0.0)
        except LLMError as exc:
            log.warning("LLM routing failed; using deterministic rules: %s", exc)
            return None
        data = _parse_json_object(raw)
        if data is None:
            log.warning("LLM routing returned non-JSON output; using rules")
            return None
        intent = _normalize_model_intent(data)
        if intent is None:
            log.warning("LLM routing returned an invalid intent; using rules")
        return intent

    def rewrite_reply(
        self, *, user_text: str, intent: Intent, draft: str
    ) -> str | None:
        """Rewrite a verified deterministic report; ``None`` means keep draft."""
        if not self.enabled:
            return None
        messages = [
            {"role": "system", "content": _REPLY_PROMPT},
            {
                "role": "user",
                "content": (
                    f"User request:\n{user_text}\n\n"
                    f"Intent: {intent.domain}/{intent.action}\n\n"
                    f"Verified tool output:\n{draft}"
                ),
            },
        ]
        try:
            raw = self.complete(messages, max_tokens=800, temperature=0.2)
        except LLMError as exc:
            log.warning("LLM reply failed; using deterministic report: %s", exc)
            return None
        text = raw.strip()
        return text or None


def _build_chat_model(config: LLMConfig) -> BaseChatModel:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise LLMError(
            "LLMClient requires the 'langchain' extra (langchain-openai); "
            "install fast_assistant[langchain]"
        ) from exc
    base_url = config.base_url
    if base_url.endswith("/chat/completions"):
        base_url = base_url[: -len("/chat/completions")]
    headers = (
        {"X-Title": "fast_assistant devops"}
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


__all__ = [
    "DEFAULT_BASE_URLS",
    "DEFAULT_MODELS",
    "LLMClient",
    "LLMConfig",
    "LLMError",
    "default_env_files",
    "resolve_llm_config",
]
