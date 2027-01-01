"""Node signature analysis: params, outputs and handler contracts."""

from __future__ import annotations

import inspect
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import (
    Annotated,
    Any,
    Literal,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Command, Send, StreamWriter
from pydantic import BaseModel

from ..annotations import Channel, Depends, Inject, Relate, ResourceKey
from ..errors import ContractError, MissingInputError
from ..injection import (
    ResourceRegistry,
    context_supports_key,
)
from ..outbox import Outbox
from ..state.channels import (
    DEFAULT_RELATION,
    ChannelRegistry,
    is_list_annotation,
    type_label,
)

_SCALAR_TYPES = {
    str,
    int,
    float,
    complex,
    bool,
    bytes,
    bytearray,
    dict,
    list,
    tuple,
    set,
    frozenset,
    object,
}


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: Literal["channel", "resource", "builtin"]
    annotation: Any
    channel: str | None = None
    element_type: Any = None
    collection: bool = False
    optional: bool = False
    relation: str = DEFAULT_RELATION
    resource_key: Any = None
    builtin: str | None = None
    provider: Callable[..., Any] | None = None
    provider_scope: Literal["run", "call"] = "run"


@dataclass(frozen=True)
class OutputSpec:
    channel: str
    element_type: Any
    collection: bool
    optional: bool = False


@dataclass
class NodeSpec:
    name: str
    fn: Callable[..., Any]
    raw: bool = False
    params: tuple[ParamSpec, ...] = ()
    outputs: tuple[OutputSpec, ...] = ()
    return_mode: Literal["typed", "none", "passthrough", "raw"] = "typed"
    return_optional: bool = False
    is_async: bool = False
    add_kwargs: dict[str, Any] = field(default_factory=dict)
    return_annotation: Any = None


def parse_annotation(annotation: Any) -> tuple[Any, list[Any], bool]:
    """Return ``(base, metadata, optional)`` without dropping Annotated extras."""
    metadata: list[Any] = []
    while get_origin(annotation) is Annotated:
        args = get_args(annotation)
        metadata.extend(args[1:])
        annotation = args[0]
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = get_args(annotation)
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1 and len(non_none) < len(args):
            inner, inner_meta, _ = parse_annotation(non_none[0])
            return inner, [*metadata, *inner_meta], True
    return annotation, metadata, False


def _unwrap_collection(
    base: Any,
    metadata: list[Any],
    *,
    context: str,
) -> tuple[Any, list[Any], bool]:
    """Peel one ``list[T]``/``Sequence[T]`` layer, preserving element metadata."""
    if not is_list_annotation(base):
        return base, metadata, False
    args = get_args(base)
    if len(args) != 1:
        raise ContractError(f"{context}: unsupported collection annotation {base!r}")
    element, inner_meta, inner_optional = parse_annotation(args[0])
    if is_list_annotation(element):
        raise ContractError(f"{context}: nested lists are not supported")
    if inner_optional:
        raise ContractError(
            f"{context}: optional collection elements are not supported; "
            "annotate the artifact type, not the element"
        )
    return element, [*metadata, *inner_meta], True


def _first(metadata: list[Any], cls: type[Any]) -> Any | None:
    for item in metadata:
        if isinstance(item, cls):
            return item
    return None


def _detect_builtin(base: Any) -> str | None:
    origin = get_origin(base)
    runtime_origin = origin if origin is not None else base
    if base is Runtime or runtime_origin is Runtime:
        return "runtime"
    if base is RunnableConfig:
        return "config"
    if base is StreamWriter or base == StreamWriter:
        return "writer"
    if isinstance(base, type) and issubclass(base, BaseStore):
        return "store"
    if base is Outbox:
        return "outbox"
    return None


def _is_pydantic_model(base: Any) -> bool:
    return isinstance(base, type) and issubclass(base, BaseModel)


def analyze_node(
    name: str,
    fn: Callable[..., Any],
    registry: ResourceRegistry,
    channels: ChannelRegistry,
    *,
    raw: bool = False,
    add_kwargs: dict[str, Any] | None = None,
    issues: list[str] | None = None,
    check_resources: bool = True,
    localns: Mapping[str, Any] | None = None,
    context_schema: Any | None = None,
    known_fields: Mapping[str, Any] | None = None,
    router: bool = False,
) -> NodeSpec:
    """Analyze a handler signature into typed inputs/outputs and channel specs."""
    entity = "router" if router else "node"
    if raw:
        return NodeSpec(
            name=name,
            fn=fn,
            raw=True,
            return_mode="raw",
            add_kwargs=dict(add_kwargs or {}),
        )
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"node {name!r}: cannot inspect signature: {exc}") from exc
    try:
        hints = get_type_hints(fn, localns=localns, include_extras=True)
    except Exception as exc:  # noqa: BLE001 — surface unresolved forward refs clearly
        raise ContractError(
            f"node {name!r}: cannot resolve type annotations ({exc}); avoid "
            "unresolved forward references in node signatures"
        ) from exc

    params: list[ParamSpec] = []
    for pname, parameter in signature.parameters.items():
        if parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
            inspect.Parameter.POSITIONAL_ONLY,
        ):
            raise ContractError(
                f"{entity} {name!r}: parameter {pname!r} must be "
                "positional-or-keyword or keyword-only"
            )
        if pname not in hints:
            raise ContractError(
                f"{entity} {name!r}: parameter {pname!r} is missing a type annotation"
            )
        annotation = hints[pname]
        try:
            spec = _analyze_param(
                node=name,
                pname=pname,
                annotation=annotation,
                registry=registry,
                channels=channels,
                context_schema=context_schema,
                known_fields=known_fields,
                entity=entity,
            )
        except ContractError as exc:
            if issues is not None:
                issues.append(str(exc))
                continue
            raise
        params.append(spec)
        if (
            check_resources
            and spec.kind == "resource"
            and spec.provider is None
            and not spec.optional
            and not registry.has(spec.resource_key)
            and not context_supports_key(context_schema, spec.resource_key)
        ):
            message = (
                f"{entity} {name!r} parameter {pname!r} requires resource "
                f"{_resource_display(spec.resource_key)} which is not registered; "
                "register it with registry.register(key, value) / registry.factory(key, fn) "
                "before compile(), provide it via context_schema, or annotate the "
                "parameter as optional (T | None)"
            )
            if issues is not None:
                issues.append(message)
            else:
                raise ContractError(message)

    if "return" not in hints:
        if router:
            raise ContractError(
                f"router {name!r}: missing return annotation; annotate it with "
                "Literal['target', ...], a str Enum or str"
            )
        raise ContractError(
            f"node {name!r}: missing return annotation; annotate it (for example "
            "-> Answer, -> list[Evidence] or -> None) or declare it raw=True"
        )
    return_annotation = hints["return"]
    if router:
        return NodeSpec(
            name=name,
            fn=fn,
            raw=False,
            params=tuple(params),
            outputs=(),
            return_mode="passthrough",
            return_optional=False,
            is_async=inspect.iscoroutinefunction(fn),
            add_kwargs=dict(add_kwargs or {}),
            return_annotation=return_annotation,
        )
    return_mode, outputs, return_optional = _analyze_return(
        name=name,
        annotation=return_annotation,
        channels=channels,
        known_fields=known_fields,
    )
    return NodeSpec(
        name=name,
        fn=fn,
        raw=False,
        params=tuple(params),
        outputs=tuple(outputs),
        return_mode=return_mode,
        return_optional=return_optional,
        is_async=inspect.iscoroutinefunction(fn),
        add_kwargs=dict(add_kwargs or {}),
        return_annotation=return_annotation,
    )


def _resource_display(key: Any) -> str:
    return repr(key)


def _analyze_param(
    *,
    node: str,
    pname: str,
    annotation: Any,
    registry: ResourceRegistry,
    channels: ChannelRegistry,
    context_schema: Any | None = None,
    known_fields: Mapping[str, Any] | None = None,
    entity: str = "node",
) -> ParamSpec:
    context = f"{entity} {node!r} parameter {pname!r}"
    base, metadata, optional = parse_annotation(annotation)
    channel_marker = _first(metadata, Channel)
    relate_marker = _first(metadata, Relate)
    relation = relate_marker.relation if relate_marker is not None else DEFAULT_RELATION
    depends_marker = _first(metadata, Depends)
    inject_marker = depends_marker is not None or any(
        isinstance(item, Inject) for item in metadata
    )
    key_marker = _first(metadata, ResourceKey)
    provider = depends_marker.provider if depends_marker is not None else None
    provider_scope: Literal["run", "call"] = (
        depends_marker.scope if depends_marker is not None else "run"
    )

    if channel_marker is not None:
        element, all_meta, collection = _unwrap_collection(
            base, metadata, context=context
        )
        marker = channel_marker or _first(all_meta, Channel)
        assert marker is not None
        channels.ensure(marker.name, element, context=context)
        return ParamSpec(
            name=pname,
            kind="channel",
            annotation=annotation,
            channel=marker.name,
            element_type=element,
            collection=collection,
            optional=optional,
            relation=relation,
        )

    if key_marker is None and not inject_marker:
        builtin = _detect_builtin(base)
        if builtin is not None:
            return ParamSpec(
                name=pname,
                kind="builtin",
                annotation=annotation,
                element_type=base,
                optional=optional,
                builtin=builtin,
            )

    if inject_marker or key_marker is not None:
        key = key_marker if key_marker is not None else base
        return ParamSpec(
            name=pname,
            kind="resource",
            annotation=annotation,
            element_type=base,
            optional=optional,
            resource_key=key,
            provider=provider,
            provider_scope=provider_scope,
        )

    element, all_meta, collection = _unwrap_collection(base, metadata, context=context)
    # Channel marker may sit inside list[Annotated[T, Channel("x")]].
    inner_channel = _first(all_meta, Channel)
    if inner_channel is not None:
        channels.ensure(inner_channel.name, element, context=context)
        return ParamSpec(
            name=pname,
            kind="channel",
            annotation=annotation,
            channel=inner_channel.name,
            element_type=element,
            collection=collection,
            optional=optional,
            relation=relation,
        )

    if _is_pydantic_model(element):
        if not collection and (
            registry.has(element) or context_supports_key(context_schema, element)
        ):
            return ParamSpec(
                name=pname,
                kind="resource",
                annotation=annotation,
                element_type=element,
                optional=optional,
                resource_key=element,
            )
        channel_name = channels.resolve_by_type(element, context=context)
        return ParamSpec(
            name=pname,
            kind="channel",
            annotation=annotation,
            channel=channel_name,
            element_type=element,
            collection=collection,
            optional=optional,
            relation=relation,
        )

    if (
        known_fields is not None
        and pname in known_fields
        and _types_match(element, known_fields[pname])
    ):
        channels.ensure(pname, element, context=context)
        return ParamSpec(
            name=pname,
            kind="channel",
            annotation=annotation,
            channel=pname,
            element_type=element,
            collection=collection,
            optional=optional,
            relation=relation,
        )

    if collection:
        raise ContractError(
            f"{context}: collection of {type_label(element)} is not a typed channel; "
            "use Pydantic models as elements, or annotate a named channel with "
            "Annotated[list[T], Channel('name')], or inject a resource with "
            "Annotated[list[T], Inject()]"
        )

    if base in _SCALAR_TYPES:
        raise ContractError(
            f"{context}: scalar type {type_label(base)} is neither a typed artifact "
            "nor a registered resource; annotate it with "
            f"Annotated[{type_label(base)}, Channel('name')] for an artifact or "
            "Injected[...] for a resource"
        )

    if registry.has(base):
        return ParamSpec(
            name=pname,
            kind="resource",
            annotation=annotation,
            element_type=base,
            optional=optional,
            resource_key=base,
        )
    return ParamSpec(
        name=pname,
        kind="resource",
        annotation=annotation,
        element_type=base,
        optional=optional,
        resource_key=base,
    )


def _types_match(left: Any, right: Any) -> bool:
    if left == right:
        return True
    try:
        return (
            isinstance(left, type)
            and isinstance(right, type)
            and issubclass(left, right)
        )
    except TypeError:
        return False


def _is_control_type(base: Any) -> bool:
    if base is Command or base is Send:
        return True
    origin = get_origin(base)
    if origin is Command or origin is Send:
        return True
    if origin in (Union, types.UnionType):
        return any(_is_control_type(arg) for arg in get_args(base))
    return False


def _analyze_return(
    *,
    name: str,
    annotation: Any,
    channels: ChannelRegistry,
    known_fields: Mapping[str, Any] | None = None,
) -> tuple[Literal["typed", "none", "passthrough"], list[OutputSpec], bool]:
    context = f"node {name!r} return"
    base, metadata, optional = parse_annotation(annotation)
    if _is_control_type(base):
        return "passthrough", [], optional
    if base is type(None):
        return "none", [], True
    if base is Any:
        raise ContractError(
            f"{context}: return type Any is not a contract; annotate the produced "
            "model or declare the node raw=True to return LangGraph state updates"
        )
    element, all_meta, collection = _unwrap_collection(base, metadata, context=context)
    channel_marker = _first(all_meta, Channel)
    if channel_marker is not None:
        channels.ensure(channel_marker.name, element, context=context)
        channel_name = channel_marker.name
    else:
        if not _is_pydantic_model(element):
            if known_fields is not None:
                matches = [
                    field_name
                    for field_name, field_type in known_fields.items()
                    if _types_match(element, field_type)
                ]
                if len(matches) == 1:
                    channels.ensure(matches[0], element, context=context)
                    return (
                        "typed",
                        [
                            OutputSpec(
                                channel=matches[0],
                                element_type=element,
                                collection=collection,
                                optional=optional,
                            )
                        ],
                        optional,
                    )
                if len(matches) > 1:
                    raise ContractError(
                        f"{context}: return type {type_label(element)} matches "
                        f"several state fields ({', '.join(sorted(matches))}); "
                        "annotate the return with Annotated[..., Channel('field')]"
                    )
            raise ContractError(
                f"{context}: non-model return type {type_label(element)} requires an "
                "explicit channel: Annotated["
                f"{type_label(element)}"
                + (" list" if collection else "")
                + ", Channel('name')]"
            )
        channel_name = channels.resolve_by_type(element, context=context)
    return (
        "typed",
        [
            OutputSpec(
                channel=channel_name,
                element_type=element,
                collection=collection,
                optional=optional,
            )
        ],
        optional,
    )


__all__ = [
    "MissingInputError",
    "NodeSpec",
    "OutputSpec",
    "ParamSpec",
    "analyze_node",
    "parse_annotation",
]
