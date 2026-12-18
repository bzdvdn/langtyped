from __future__ import annotations

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from examples.devops.llm import (
    LLMClient,
    LLMConfig,
    LLMError,
    resolve_llm_config,
)
from examples.devops.web import create_app
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, Field


def _message_dict(message: BaseMessage) -> dict[str, str]:
    if isinstance(message, SystemMessage):
        role = "system"
    elif isinstance(message, AIMessage):
        role = "assistant"
    elif isinstance(message, HumanMessage):
        role = "user"
    else:
        role = "user"
    return {"role": role, "content": str(message.content)}


class ScriptedChatModel(BaseChatModel):
    """LangChain chat model returning scripted responses and recording calls."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    responses: list[Any] = Field(default_factory=list)
    calls: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-devops"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(
            {
                "messages": [_message_dict(message) for message in messages],
                "kwargs": dict(kwargs),
            }
        )
        if not self.responses:
            raise RuntimeError("no scripted response")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, AIMessage):
            message = response
        elif isinstance(response, dict):
            content = response["choices"][0]["message"]["content"]
            usage = response.get("usage")
            usage_metadata = None
            if isinstance(usage, dict):
                usage_metadata = {
                    "input_tokens": int(usage.get("prompt_tokens", 0)),
                    "output_tokens": int(usage.get("completion_tokens", 0)),
                    "total_tokens": int(usage.get("total_tokens", 0)),
                }
            message = AIMessage(content=content, usage_metadata=usage_metadata)
        else:
            message = AIMessage(content=str(response))
        return ChatResult(generations=[ChatGeneration(message=message)])


def _completion(content: str) -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _events(text: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                result.append(json.loads(line[5:].strip()))
    return result


def _kind(events: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    return next(event for event in events if event["kind"] == kind)


def test_dotenv_file_and_provider_resolution(tmp_path: Path) -> None:
    # No keys -> offline deterministic mode.
    assert resolve_llm_config({}) is None
    assert (
        resolve_llm_config({"DEVOPS_LLM_PROVIDER": "none", "DEEPSEEK_API_KEY": "x"})
        is None
    )

    deepseek = resolve_llm_config({"DEEPSEEK_API_KEY": "ds-secret"})
    assert deepseek is not None
    assert deepseek.provider == "deepseek"
    assert deepseek.model == "deepseek-chat"
    assert deepseek.base_url == "https://api.deepseek.com/v1"
    assert deepseek.api_key == "ds-secret"
    assert deepseek.timeout_s == 30.0
    assert "ds-secret" not in repr(deepseek)
    assert "ds-secret" not in json.dumps(deepseek.status())

    openrouter = resolve_llm_config(
        {
            "OPENROUTER_API_KEY": "or-secret",
            "DEVOPS_LLM_MODEL": "openai/gpt-4o-mini",
            "DEVOPS_LLM_TIMEOUT": "12.5",
        }
    )
    assert openrouter is not None
    assert openrouter.provider == "openrouter"
    assert openrouter.model == "openai/gpt-4o-mini"
    assert openrouter.base_url == "https://openrouter.ai/api/v1"
    assert openrouter.timeout_s == 12.5

    # auto prefers DeepSeek, then OpenRouter.
    both = resolve_llm_config({"DEEPSEEK_API_KEY": "ds", "OPENROUTER_API_KEY": "or"})
    assert both is not None and both.provider == "deepseek"
    only_or = resolve_llm_config({"OPENROUTER_API_KEY": "or"})
    assert only_or is not None and only_or.provider == "openrouter"

    # Explicit provider, generic key override and validation errors.
    explicit = resolve_llm_config(
        {
            "DEVOPS_LLM_PROVIDER": "openrouter",
            "DEVOPS_LLM_API_KEY": "shared",
            "DEEPSEEK_API_KEY": "ignored",
        }
    )
    assert explicit is not None
    assert explicit.provider == "openrouter"
    assert explicit.api_key == "shared"
    assert explicit.model == "deepseek/deepseek-chat"

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        resolve_llm_config(
            {"DEVOPS_LLM_PROVIDER": "openrouter", "DEEPSEEK_API_KEY": "ds"}
        )
    with pytest.raises(ValueError, match="DEVOPS_LLM_PROVIDER"):
        resolve_llm_config({"DEVOPS_LLM_PROVIDER": "bogus"})
    with pytest.raises(ValueError, match="DEVOPS_LLM_TIMEOUT"):
        resolve_llm_config({"DEEPSEEK_API_KEY": "ds", "DEVOPS_LLM_TIMEOUT": "-1"})
    with pytest.raises(ValueError, match="DEVOPS_LLM_PROVIDER=auto"):
        resolve_llm_config({"DEVOPS_LLM_API_KEY": "shared"})

    # .env parsing via python-dotenv: export, quotes, comments and overrides.
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# local provider config\n"
        "export DEVOPS_LLM_PROVIDER=openrouter\n"
        "OPENROUTER_API_KEY=from-file\n"
        "DEVOPS_LLM_MODEL=from/file\n"
        "DEVOPS_LLM_TIMEOUT=12.5 # seconds\n"
        'QUOTED="quoted # hash" # trailing comment\n'
        "EMPTY=\n",
        encoding="utf-8",
    )
    from_file = resolve_llm_config({}, env_file=env_file)
    assert from_file is not None
    assert from_file.api_key == "from-file"
    assert from_file.model == "from/file"
    assert from_file.timeout_s == 12.5
    from examples.devops.llm import _read_dotenv_file

    parsed = _read_dotenv_file(env_file)
    assert parsed["QUOTED"] == "quoted # hash"
    assert "EMPTY" not in parsed
    overridden = resolve_llm_config(
        {"OPENROUTER_API_KEY": "from-env"}, env_file=env_file
    )
    assert overridden is not None and overridden.api_key == "from-env"


def test_llm_client_openai_compatible_request_and_errors() -> None:
    config = LLMConfig(
        provider="openrouter",
        model="test/model",
        base_url="https://router.test/api/v1/",
        api_key="secret-key",
        timeout_s=5.0,
    )
    scripted = ScriptedChatModel(responses=[_completion("hello back")])
    client = LLMClient(config, model=scripted)
    assert client.enabled
    assert client.status() == {
        "enabled": True,
        "provider": "openrouter",
        "model": "test/model",
        "base_url": "https://router.test/api/v1",
        "timeout_s": 5.0,
    }
    messages = [{"role": "user", "content": "hi"}]
    assert client.complete(messages, max_tokens=42) == "hello back"
    call = scripted.calls[0]
    assert call["messages"] == messages
    assert call["kwargs"]["max_tokens"] == 42
    assert call["kwargs"]["temperature"] == 0.0
    assert "secret-key" not in json.dumps(client.status())

    # Default provider is LangChain ChatOpenAI configured from LLMConfig.
    from langchain_openai import ChatOpenAI

    openai_client = LLMClient(config)
    assert isinstance(openai_client._model, ChatOpenAI)
    assert openai_client._model.model_name == "test/model"
    assert openai_client._model.openai_api_base == "https://router.test/api/v1"
    assert openai_client._model.request_timeout == 5.0
    assert openai_client._model.default_headers["X-Title"] == "fast_assistant devops"
    assert openai_client._model.openai_api_key.get_secret_value() == "secret-key"
    assert "secret-key" not in repr(openai_client.status())

    # A base URL already pointing at chat/completions is normalized.
    direct = LLMClient(
        replace(config, base_url="https://router.test/api/v1/chat/completions")
    )
    assert isinstance(direct._model, ChatOpenAI)
    assert direct._model.openai_api_base == "https://router.test/api/v1"

    # Bad response shapes and provider failures are LLMError, never crashes.
    for response in [AIMessage(content="   ")]:
        broken = LLMClient(config, model=ScriptedChatModel(responses=[response]))
        with pytest.raises(LLMError, match="empty"):
            broken.complete(messages)

    failing = LLMClient(config, model=ScriptedChatModel(responses=[LLMError("boom")]))
    with pytest.raises(LLMError, match="boom"):
        failing.complete(messages)
    provider_failure = LLMClient(
        config, model=ScriptedChatModel(responses=[RuntimeError("socket closed")])
    )
    with pytest.raises(LLMError, match="socket closed"):
        provider_failure.complete(messages)

    # Offline client is inert and returns None for optional helpers.
    offline = LLMClient(None)
    assert not offline.enabled
    assert offline.status()["provider"] == "offline"
    with pytest.raises(LLMError):
        offline.complete(messages)
    assert offline.classify_intent("anything") is None
    from examples.devops.models import Intent

    assert (
        offline.rewrite_reply(
            user_text="hi", intent=Intent(domain="general"), draft="draft"
        )
        is None
    )


def test_llm_driven_route_reply_and_trace_spans() -> None:
    intent_json = json.dumps(
        {
            "domain": "k8s",
            "action": "diagnose",
            "target": "",
            "namespace": "production",
            "project": None,
            "playbook": None,
            "hosts": None,
            "reason": "user asks what is broken in prod",
        }
    )
    model = ScriptedChatModel(
        responses=[
            _completion("```json\n" + intent_json + "\n```"),
            _completion("LLM reply: 2 pods are crashlooping in production."),
        ]
    )
    config = LLMConfig(
        provider="deepseek",
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key="ds-secret",
        timeout_s=10.0,
    )
    llm = LLMClient(config, model=model)
    with TestClient(create_app(trace_store=":memory:", llm=llm)) as client:
        config_response = client.get("/api/config")
        assert config_response.json()["llm"] == {
            "enabled": True,
            "provider": "deepseek",
            "model": "deepseek-chat",
            "base_url": "https://api.deepseek.com/v1",
            "timeout_s": 10.0,
        }
        assert "ds-secret" not in config_response.text

        response = client.post(
            "/api/chat",
            json={"message": "what is broken in prod?", "session_id": "llm-1"},
            headers={"X-User": "admin1"},
        )
        events = _events(response.text)
        assert not any(event["kind"] in {"question", "approval"} for event in events)
        reply = _kind(events, "reply")["data"]
        assert (
            reply["reply"]["text"]
            == "LLM reply: 2 pods are crashlooping in production."
        )
        trace = client.get("/api/traces/" + reply["trace_id"]).json()
        llm_spans = [span for span in trace["spans"] if span["kind"] == "llm"]
        assert len(llm_spans) == 2
        assert all(span["name"] == "deepseek-chat" for span in llm_spans)
        assert all(span["status"] == "success" for span in llm_spans)
        assert all(span["metadata"]["provider"] == "deepseek" for span in llm_spans)
        assert "ds-secret" not in json.dumps(trace)

    assert len(model.calls) == 2
    # The first call classified the free-form prompt; the second rewrote the draft.
    assert "json" in model.calls[0]["messages"][0]["content"].lower()
    rewrite_prompt = model.calls[1]["messages"][1]["content"]
    assert "2 pods are crashlooping in namespace production" in rewrite_prompt


def test_llm_cannot_bypass_rbac_guardrail_and_falls_back() -> None:
    # Free-form request classified by the LLM as an Ansible run; admin2 is denied.
    deny_model = ScriptedChatModel(
        responses=[
            _completion(
                json.dumps(
                    {
                        "domain": "ansible",
                        "action": "run_playbook",
                        "target": "",
                        "namespace": None,
                        "project": None,
                        "playbook": "deploy.yml",
                        "hosts": "web hosts",
                        "reason": "deployment automation",
                    }
                )
            )
        ]
    )
    deny_llm = LLMClient(
        LLMConfig(
            provider="deepseek",
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key="secret",
        ),
        model=deny_model,
    )
    with TestClient(create_app(trace_store=":memory:", llm=deny_llm)) as client:
        response = client.post(
            "/api/chat",
            json={
                "message": "execute the automation on web servers",
                "session_id": "deny",
            },
            headers={"X-User": "admin2"},
        )
        reply = _kind(_events(response.text), "reply")["data"]["reply"]["text"]
        assert "access denied" in reply.lower()
        assert "admin2" in reply
        assert "analyst" in reply
    assert len(deny_model.calls) == 1

    # Free-form Russian-style restart in prod without CHG ticket: the LLM intent
    # is caught by the post-routing guardrail before any approval is requested.
    guard_model = ScriptedChatModel(
        responses=[
            _completion(
                json.dumps(
                    {
                        "domain": "k8s",
                        "action": "restart",
                        "target": "api",
                        "namespace": "production",
                        "project": None,
                        "playbook": None,
                        "hosts": None,
                        "reason": "bounce api",
                    }
                )
            )
        ]
    )
    guard_llm = LLMClient(
        LLMConfig(
            provider="deepseek",
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key="secret",
        ),
        model=guard_model,
    )
    with TestClient(create_app(trace_store=":memory:", llm=guard_llm)) as client:
        response = client.post(
            "/api/chat",
            json={"message": "bounce api in prod", "session_id": "guard"},
            headers={"X-User": "admin1"},
        )
        events = _events(response.text)
        assert not any(event["kind"] == "approval" for event in events)
        reply = _kind(events, "reply")["data"]["reply"]["text"]
        assert "guardrail" in reply.lower()
        assert "CHG" in reply
    assert len(guard_model.calls) == 1

    # Explicit guardrail block never calls the LLM at all.
    no_call_model = ScriptedChatModel(responses=[])
    no_call_llm = LLMClient(
        LLMConfig(
            provider="deepseek",
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key="secret",
        ),
        model=no_call_model,
    )
    with TestClient(create_app(trace_store=":memory:", llm=no_call_llm)) as client:
        response = client.post(
            "/api/chat",
            json={
                "message": "restart api in production",
                "session_id": "explicit-guard",
            },
        )
        reply = _kind(_events(response.text), "reply")["data"]["reply"]["text"]
        assert "guardrail" in reply.lower()
    assert no_call_model.calls == []

    # Provider failure falls back to deterministic rules and report text.
    failing_model = ScriptedChatModel(
        responses=[LLMError("provider down"), LLMError("provider down")]
    )
    failing_llm = LLMClient(
        LLMConfig(
            provider="deepseek",
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key="secret",
        ),
        model=failing_model,
    )
    with TestClient(create_app(trace_store=":memory:", llm=failing_llm)) as client:
        response = client.post(
            "/api/chat",
            json={
                "message": "show merge requests in platform/api",
                "session_id": "fallback",
            },
            headers={"X-User": "admin1"},
        )
        reply_data = _kind(_events(response.text), "reply")["data"]
        assert "platform/api" in reply_data["reply"]["text"]
        assert "!42" in reply_data["reply"]["text"]
        trace = client.get("/api/traces/" + reply_data["trace_id"]).json()
        error_spans = [
            span
            for span in trace["spans"]
            if span["kind"] == "llm" and span["status"] == "error"
        ]
        assert len(error_spans) == 1


def test_chatopenai_provider_posts_json_and_reports_http_errors() -> None:
    captured: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": body,
                }
            )
            if self.headers.get("Authorization") == "Bearer good":
                status = 200
                payload = _completion("local ok")
            else:
                status = 401
                payload = {"error": {"message": "bad key"}}
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        config = LLMConfig(
            provider="deepseek",
            model="test-model",
            base_url=f"http://127.0.0.1:{port}/v1",
            api_key="good",
        )
        client = LLMClient(config)
        assert client.complete([{"role": "user", "content": "hi"}]) == "local ok"
        assert captured[0]["path"] == "/v1/chat/completions"
        assert captured[0]["auth"] == "Bearer good"
        assert captured[0]["body"]["model"] == "test-model"

        bad = LLMClient(replace(config, api_key="bad"))
        with pytest.raises(LLMError, match="HTTP 401"):
            bad.complete([{"role": "user", "content": "hi"}])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
