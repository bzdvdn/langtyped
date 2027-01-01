"""LangChain ``AgentState`` composition for ``create_agent``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, get_args, get_origin, get_type_hints

from .._extras import require_extra
from .channels import is_typeddict_type
from .compose import StateFieldSpec, _compose_typeddict, _strip_required


def agent_state(
    *extension_args: Any,
    extensions: Sequence[Any] = (),
    response_format: type[Any] | None = None,
    base: type[Any] | None = None,
    name: str | None = None,
) -> type[Any]:
    """Compose a LangChain ``AgentState`` with langtyped/plugin extensions.

    Returns a native ``TypedDict`` accepted by
    ``create_agent(..., state_schema=State)``. It starts from LangChain's
    ``AgentState`` (preserving ``messages``/``jump_to``/``structured_response``
    and their reducers), optionally merges fields from ``base`` (an explicit
    user TypedDict that wins field conflicts against ``AgentState``), applies
    extensions, and optionally types ``structured_response`` with
    ``response_format``.

    Example::

        State = agent_state(
            provenance(limit=20),
            outbox(),
            SomePluginState(),
            response_format=Reply,
        )
        graph = create_agent(
            model,
            tools=[...],
            state_schema=State,
            response_format=Reply,
            checkpointer=InMemorySaver(),
        )

    Requires the optional ``langchain`` extra.
    """
    if extension_args and extensions:
        raise TypeError("pass extensions positionally or via extensions=, not both")
    if base is not None and (not isinstance(base, type) or not is_typeddict_type(base)):
        raise TypeError("agent_state() requires base=... to be a TypedDict")
    if response_format is not None and not isinstance(response_format, type):
        raise TypeError("response_format must be a class")

    require_extra("agent_state", "langchain.agents.middleware", "langchain")
    from langchain.agents.middleware import AgentState

    bases: list[type[Any]] = [AgentState]
    if base is not None:
        bases.append(base)

    overrides: dict[str, StateFieldSpec] = {}
    if response_format is not None:
        hints = get_type_hints(AgentState, include_extras=True)
        raw = hints.get("structured_response")
        if raw is not None:
            inner = _strip_required(raw)
            if get_origin(inner) is Annotated:
                args = get_args(inner)
                inner = Annotated[response_format, *args[1:]]
            else:
                inner = response_format
            overrides["structured_response"] = StateFieldSpec(
                annotation=inner,
                required=False,
            )

    all_extensions = [*extension_args, *extensions]
    return _compose_typeddict(
        bases,
        all_extensions,
        name=name,
        overrides=overrides,
        context="agent_state()",
    )


__all__ = ["agent_state"]
