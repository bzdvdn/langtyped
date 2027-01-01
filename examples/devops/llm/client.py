"""LangChain ``ChatOpenAI`` provider wrapper for the DevOps example."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import SecretStr, ValidationError

from ..models import Intent
from ..prompts import INTENT_PROMPT, REPLY_PROMPT
from .config import LLMConfig

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when the configured LLM provider cannot produce an answer."""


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
            {"role": "system", "content": INTENT_PROMPT},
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
            {"role": "system", "content": REPLY_PROMPT},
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
            "install langtyped[langchain]"
        ) from exc
    base_url = config.base_url
    if base_url.endswith("/chat/completions"):
        base_url = base_url[: -len("/chat/completions")]
    headers = (
        {"X-Title": "langtyped devops"} if config.provider == "openrouter" else None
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
    "LLMClient",
    "LLMError",
    "_parse_json_object",
    "log",
]
