"""Test doubles for deterministic local failures and scripted models."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import ConfigDict, Field


def _resolve_error(
    error: BaseException | type[BaseException] | str | None,
    default_message: str,
) -> tuple[type[BaseException], str]:
    if error is None:
        return RuntimeError, default_message
    if isinstance(error, str):
        return RuntimeError, error
    if isinstance(error, type) and issubclass(error, BaseException):
        return error, default_message
    if isinstance(error, BaseException):
        return type(error), str(error) or default_message
    raise TypeError("error must be an exception instance, exception class or string")


class FaultyChatModel(BaseChatModel):
    """Wrap any chat model and fail selected calls with a deterministic error."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: Any
    fail_times: int = 0
    always_fail: bool = False
    error_type: type[BaseException] = RuntimeError
    error_message: str = "injected chat model failure"
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "faulty-chat-model"

    def _check_fault(self) -> None:
        self.calls += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            raise self.error_type(self.error_message)
        if self.always_fail:
            raise self.error_type(self.error_message)

    @staticmethod
    def _as_result(message: Any) -> ChatResult:
        if isinstance(message, ChatResult):
            return message
        if not isinstance(message, BaseMessage):
            message = AIMessage(content=str(message))
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._check_fault()
        return self._as_result(self.inner.invoke(messages))

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._check_fault()
        ainvoke = getattr(self.inner, "ainvoke", None)
        result = (
            await ainvoke(messages)
            if callable(ainvoke)
            else self.inner.invoke(messages)
        )
        return self._as_result(result)

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> FaultyChatModel:
        bound = self.inner.bind_tools(tools, tool_choice=tool_choice, **kwargs)
        return self.model_copy(update={"inner": bound})


def faulty_chat_model(
    inner: Any,
    *,
    fail_times: int = 0,
    always_fail: bool = False,
    error: BaseException | type[BaseException] | str | None = None,
) -> FaultyChatModel:
    """Wrap a chat model so the next calls fail deterministically."""
    if (
        isinstance(fail_times, bool)
        or not isinstance(fail_times, int)
        or fail_times < 0
    ):
        raise ValueError("fail_times must be a non-negative integer")
    error_type, message = _resolve_error(error, "injected chat model failure")
    return FaultyChatModel(
        inner=inner,
        fail_times=fail_times,
        always_fail=always_fail,
        error_type=error_type,
        error_message=message,
    )


def scripted_chat_model(
    responses: Iterable[str | AIMessage],
) -> GenericFakeChatModel:
    """Create LangChain's native fake chat model from a finite script."""
    return GenericFakeChatModel(messages=iter(list(responses)))


class FaultyTool(BaseTool):
    """Wrap any LangChain tool and fail selected calls deterministically."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: Any
    fail_times: int = 0
    always_fail: bool = False
    error_type: type[BaseException] = RuntimeError
    error_message: str = "injected tool failure"
    calls: int = 0

    def _check_fault(self) -> None:
        self.calls += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            raise self.error_type(self.error_message)
        if self.always_fail:
            raise self.error_type(self.error_message)

    @staticmethod
    def _payload(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if kwargs:
            return kwargs
        if len(args) == 1:
            return args[0]
        return list(args)

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        self._check_fault()
        return self.inner.invoke(self._payload(args, kwargs))

    async def _arun(self, *args: Any, **kwargs: Any) -> Any:
        self._check_fault()
        payload = self._payload(args, kwargs)
        ainvoke = getattr(self.inner, "ainvoke", None)
        if callable(ainvoke):
            return await ainvoke(payload)
        return self.inner.invoke(payload)


def faulty_tool(
    inner: Any,
    *,
    fail_times: int = 0,
    always_fail: bool = False,
    error: BaseException | type[BaseException] | str | None = None,
) -> FaultyTool:
    """Wrap a LangChain tool with deterministic scheduled failures."""
    if (
        isinstance(fail_times, bool)
        or not isinstance(fail_times, int)
        or fail_times < 0
    ):
        raise ValueError("fail_times must be a non-negative integer")
    error_type, message = _resolve_error(error, "injected tool failure")
    return FaultyTool(
        name=str(getattr(inner, "name", "tool")),
        description=str(getattr(inner, "description", "")),
        args_schema=getattr(inner, "args_schema", None),
        inner=inner,
        fail_times=fail_times,
        always_fail=always_fail,
        error_type=error_type,
        error_message=message,
    )


__all__ = [
    "FaultyChatModel",
    "FaultyTool",
    "ScriptedAgentModel",
    "faulty_chat_model",
    "faulty_tool",
    "scripted_agent_model",
    "scripted_chat_model",
]


class ScriptedAgentModel(BaseChatModel):
    """Deterministic tool-calling chat model for ``create_agent`` tests/demos.

    Returns queued ``AIMessage`` objects in order and accepts ``bind_tools``
    as a no-op, so LangChain ``create_agent`` loops can run offline with
    prescribed tool calls and final answers.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    script: list[AIMessage] = Field(default_factory=list)
    index: int = 0
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-agent-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedAgentModel:
        return self

    def _next_message(self) -> AIMessage:
        self.calls += 1
        if self.index < len(self.script):
            message = self.script[self.index]
            self.index += 1
            return message
        return AIMessage(content="done")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next_message())])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next_message())])


def scripted_agent_model(
    messages: Iterable[str | AIMessage],
) -> ScriptedAgentModel:
    """Create a tool-calling scripted model for ``create_agent``."""
    script = [
        AIMessage(content=item) if isinstance(item, str) else item for item in messages
    ]
    return ScriptedAgentModel(script=script)
