"""Tool catalog: lazy groups, compact search, selective loading and invocation.

Built for LangChain tools (including :class:`langtyped.tools.TypedTool`) used
with ``create_agent``:

- base tools are immediately visible;
- :class:`DeferredToolGroup` keeps a group's schemas out of the initial prompt
  until the model calls the built-in ``load_tools`` (or application calls
  :meth:`ToolCatalog.load`);
- built-in ``search_tools`` finds tools by name/description/tags/metadata and
  returns compact records without schemas by default;
- built-in ``invoke_tool`` resolves and invokes any base, loaded, lazy or
  resolver-provided tool by name;
- :meth:`ToolCatalog.middleware` returns a LangChain middleware that refreshes
  the visible tool list on each model call so loaded groups actually reach the
  model in subsequent rounds.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from ..injection import ResourceRegistry, use_resources
from ..tracing.serialize import to_jsonable

ToolLoader = Callable[[], Sequence[BaseTool] | Awaitable[Sequence[BaseTool]]]
ToolRanker = Callable[[str, Sequence[BaseTool]], Sequence[BaseTool] | Sequence[str]]
ToolResolver = Callable[[str], BaseTool | Awaitable[BaseTool | None] | None]


class ToolCatalogError(ValueError):
    """Structured catalog failure with a stable short code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    try:
        return tuple(str(item) for item in value if str(item))
    except TypeError:
        return ()


def _casefold(value: Any) -> str:
    return str(value or "").casefold()


@dataclass(frozen=True)
class DeferredToolGroup:
    """A named group of tools whose schemas stay hidden until loaded."""

    group_id: str
    display_name: str
    description: str
    tool_names: Sequence[str]
    loader: ToolLoader
    title: str = ""
    tags: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    when_to_use: str = ""


@dataclass(frozen=True)
class ToolFilter:
    """Visibility filter for catalog-managed tools (built-ins stay visible)."""

    groups: Collection[str] = frozenset()
    include_tags: Collection[str] = frozenset()
    exclude_tags: Collection[str] = frozenset()
    include: Sequence[str] = ()
    exclude: Sequence[str] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "groups",
            frozenset(_as_tuple(self.groups)),
        )
        object.__setattr__(
            self,
            "include_tags",
            frozenset(_as_tuple(self.include_tags)),
        )
        object.__setattr__(
            self,
            "exclude_tags",
            frozenset(_as_tuple(self.exclude_tags)),
        )
        object.__setattr__(self, "include", _as_tuple(self.include))
        object.__setattr__(self, "exclude", _as_tuple(self.exclude))


class _SearchToolsArgs(BaseModel):
    query: str = Field(default="", description="Search query over tool metadata.")
    group: str | None = Field(default=None, description="Optional group filter.")
    tags: list[str] = Field(default_factory=list, description="Required tags.")
    include_schema: bool = Field(
        default=False, description="Include argument JSON Schema per match."
    )
    limit: int = Field(default=10, ge=1, le=100, description="Max matches.")


class _LoadToolsArgs(BaseModel):
    group_id: str = Field(min_length=1, description="Deferred group id.")
    tool_names: list[str] | None = Field(
        default=None,
        description="Activate only these tools (omit to activate the whole group).",
    )


class _InvokeToolArgs(BaseModel):
    name: str = Field(min_length=1, description="Tool name.")
    arguments: dict[str, Any] = Field(
        default_factory=dict, description="Tool arguments object."
    )


def _metadata(tool: BaseTool) -> Mapping[str, Any]:
    metadata = getattr(tool, "metadata", None)
    return metadata if isinstance(metadata, Mapping) else {}


def _tool_value(tool: BaseTool, key: str, default: Any = None) -> Any:
    metadata = _metadata(tool)
    if key in metadata:
        return metadata[key]
    return getattr(tool, key, default)


def _tool_tags(
    tool: BaseTool, group: DeferredToolGroup | None = None
) -> frozenset[str]:
    raw = set(_as_tuple(getattr(tool, "tags", ())))
    raw.update(_as_tuple(_metadata(tool).get("tags")))
    if group is not None:
        raw.update(_as_tuple(group.tags))
    return frozenset(item.casefold() for item in raw if item)


def _tool_keywords(
    tool: BaseTool, group: DeferredToolGroup | None = None
) -> frozenset[str]:
    raw = set(_as_tuple(_metadata(tool).get("keywords")))
    raw.update(_as_tuple(getattr(tool, "keywords", ())))
    if group is not None:
        raw.update(_as_tuple(group.keywords))
    return frozenset(item.casefold() for item in raw if item)


def _visible_to_llm(tool: BaseTool) -> bool:
    return bool(_tool_value(tool, "visible_to_llm", True))


def _tool_schema(tool: BaseTool) -> dict[str, Any]:
    args_schema = getattr(tool, "args_schema", None)
    if isinstance(args_schema, type) and issubclass(args_schema, BaseModel):
        return dict(args_schema.model_json_schema())
    schema = getattr(tool, "args", None)
    if isinstance(schema, dict) and schema:
        if "properties" in schema or schema.get("type") == "object":
            return dict(schema)
        return {"type": "object", "properties": dict(schema)}
    return {"type": "object", "properties": {}}


def _result_payload(value: Any) -> Any:
    return to_jsonable(value)


def _run_awaitable(awaitable: Awaitable[Any]) -> Any:
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)  # type: ignore[arg-type]
    close = getattr(awaitable, "close", None)
    if callable(close):
        close()
    raise ToolCatalogError(
        "ASYNC_ONLY",
        "This catalog operation requires async invocation (use ainvoke or async agent)",
    )


class ToolCatalog:
    """Per-run lazy catalog over LangChain tools and deferred groups."""

    def __init__(
        self,
        tools: Sequence[BaseTool] | Mapping[str, BaseTool] = (),
        groups: Sequence[DeferredToolGroup] = (),
        *,
        ranker: ToolRanker | None = None,
        resolver: ToolResolver | None = None,
        search: bool = True,
        invoke: bool = True,
        formatter: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        resources: ResourceRegistry | None = None,
    ) -> None:
        base = (
            dict(tools)
            if isinstance(tools, Mapping)
            else {str(tool.name): tool for tool in tools}
        )
        for name, tool in base.items():
            if not name:
                raise ValueError("ToolCatalog: tool name must not be empty")
            if str(tool.name) != name:
                raise ValueError(f"ToolCatalog: mapping key {name!r} != tool.name")
        self._base: dict[str, BaseTool] = base
        self._groups: list[DeferredToolGroup] = list(groups)
        self._group_by_id: dict[str, DeferredToolGroup] = {}
        for group in self._groups:
            if not group.group_id:
                raise ValueError("ToolCatalog: group_id must not be empty")
            if group.group_id in self._group_by_id:
                raise ValueError(f"ToolCatalog: duplicate group_id {group.group_id!r}")
            self._group_by_id[group.group_id] = group
        self._ranker = ranker
        self._resolver = resolver
        self._formatter = formatter
        self.resources = resources
        self._search_enabled = bool(search)
        self._invoke_enabled = bool(invoke)
        self._loaded: dict[str, dict[str, BaseTool]] = {}
        self._activated: dict[str, BaseTool] = {}
        self._activated_groups: dict[str, str] = {}
        self._resolved: dict[str, BaseTool] = {}
        self._builtins: dict[str, BaseTool] = {}
        if self._search_enabled:
            self._reserve("search_tools", "search_tools is enabled")
            self._builtins["search_tools"] = _make_builtin(
                name="search_tools",
                title="Search tools",
                description=(
                    "Search tools in the catalog by name, description, tags, "
                    "keywords or metadata. Returns compact records; pass "
                    "include_schema=true to get argument JSON Schemas."
                ),
                args_schema=_SearchToolsArgs,
                func=self._search_tools_sync,
                coroutine=self._search_tools_async,
            )
        if self._invoke_enabled:
            self._reserve("invoke_tool", "invoke_tool is enabled")
            self._builtins["invoke_tool"] = _make_builtin(
                name="invoke_tool",
                title="Invoke tool",
                description=(
                    "Invoke a catalog tool by name with JSON arguments. "
                    "Resolves base, loaded, lazy and resolver-provided tools "
                    "and returns the tool result."
                ),
                args_schema=_InvokeToolArgs,
                func=self._invoke_tool_sync,
                coroutine=self._invoke_tool_async,
            )
        if self._groups:
            self._reserve("load_tools", "deferred groups are present")
            self._builtins["load_tools"] = _make_builtin(
                name="load_tools",
                title="Load tool group",
                description=self._load_tools_description(),
                args_schema=_LoadToolsArgs,
                func=self._load_tools_sync,
                coroutine=self._load_tools_async,
            )

    def _reserve(self, name: str, reason: str) -> None:
        if name in self._base:
            raise ValueError(
                f"tool name {name!r} is reserved when {reason}; rename the tool "
                "or disable that catalog feature"
            )

    def _load_tools_description(self) -> str:
        groups = "; ".join(
            f"{group.group_id} ({group.title or group.display_name}: "
            f"{group.description}; tools: {', '.join(map(str, group.tool_names))})"
            for group in self._groups
        )
        return (
            "Load a deferred tool group by group_id to reveal its tool schemas. "
            f"Available groups: {groups}"
        )

    def fork(
        self, *, extra_tools: Sequence[BaseTool] | Mapping[str, BaseTool] = ()
    ) -> ToolCatalog:
        """Fresh-state copy with the same config plus optional extra tools."""
        extras = (
            dict(extra_tools)
            if isinstance(extra_tools, Mapping)
            else {str(tool.name): tool for tool in extra_tools}
        )
        merged = dict(self._base)
        for name, tool in extras.items():
            if name in merged and merged[name] is not tool:
                raise ValueError(f"ToolCatalog: duplicate tool name {name!r}")
            merged[name] = tool
        return ToolCatalog(
            tools=merged,
            groups=self._groups,
            ranker=self._ranker,
            resolver=self._resolver,
            search=self._search_enabled,
            invoke=self._invoke_enabled,
            formatter=self._formatter,
            resources=self.resources,
        )

    # ------------------------------------------------------------- inspection
    @property
    def groups(self) -> tuple[DeferredToolGroup, ...]:
        return tuple(self._groups)

    @property
    def base_tools(self) -> dict[str, BaseTool]:
        return dict(self._base)

    @property
    def loaded_group_ids(self) -> tuple[str, ...]:
        return tuple(self._loaded)

    @property
    def loaded_tools(self) -> dict[str, BaseTool]:
        out: dict[str, BaseTool] = {}
        for pool in self._loaded.values():
            out.update(pool)
        return out

    @property
    def activated_tools(self) -> dict[str, BaseTool]:
        return dict(self._activated)

    @property
    def builtin_names(self) -> tuple[str, ...]:
        return tuple(self._builtins)

    def is_loaded(self, group_id: str) -> bool:
        return group_id in self._loaded

    def peek(self, name: str) -> BaseTool | None:
        for source in (self._base, self._activated):
            tool = source.get(name)
            if tool is not None and _visible_to_llm(tool):
                return tool
        for pool in self._loaded.values():
            tool = pool.get(name)
            if tool is not None and _visible_to_llm(tool):
                return tool
        tool = self._resolved.get(name)
        if tool is not None and _visible_to_llm(tool):
            return tool
        return None

    def known_names(self) -> tuple[str, ...]:
        names = set(self._base)
        names.update(self._activated)
        for pool in self._loaded.values():
            names.update(pool)
        for group in self._groups:
            names.update(str(item) for item in group.tool_names)
        names.update(self._resolved)
        return tuple(sorted(names))

    def active_tools(self) -> dict[str, BaseTool]:
        """Base + activated content tools (no catalog built-ins)."""
        merged = {
            name: tool for name, tool in self._base.items() if _visible_to_llm(tool)
        }
        for name, tool in self._activated.items():
            if _visible_to_llm(tool):
                merged[name] = tool
        return merged

    def _passes_filter(
        self,
        tool: BaseTool,
        source_group: str,
        tool_filter: ToolFilter | None,
    ) -> bool:
        if tool_filter is None:
            return True
        group_obj = self._group_by_id.get(source_group)
        if tool_filter.groups:
            wanted = {item.casefold() for item in tool_filter.groups if item}
            groups = {
                _casefold(_tool_value(tool, "group", "")),
                _casefold(source_group),
            }
            if group_obj is not None:
                groups.update(
                    {
                        _casefold(group_obj.group_id),
                        _casefold(group_obj.display_name),
                        _casefold(group_obj.title),
                    }
                )
            groups.discard("")
            if not (wanted & groups):
                return False
        tags = _tool_tags(tool, group_obj)
        include_tags = {item.casefold() for item in tool_filter.include_tags if item}
        if include_tags and not (tags & include_tags):
            return False
        exclude_tags = {item.casefold() for item in tool_filter.exclude_tags if item}
        if exclude_tags and (tags & exclude_tags):
            return False
        if tool_filter.include and tool.name not in tool_filter.include:
            return False
        return not (tool_filter.exclude and tool.name in tool_filter.exclude)

    def visible_tools(
        self, tool_filter: ToolFilter | None = None
    ) -> dict[str, BaseTool]:
        """Tools currently visible to the model (built-ins always included)."""
        merged: dict[str, BaseTool] = {}
        for name, tool in self._base.items():
            source = str(_tool_value(tool, "group", "") or "")
            if _visible_to_llm(tool) and self._passes_filter(tool, source, tool_filter):
                merged[name] = tool
        for name, tool in self._activated.items():
            source = self._activated_groups.get(name, "")
            if _visible_to_llm(tool) and self._passes_filter(tool, source, tool_filter):
                merged[name] = tool
        merged.update(self._builtins)
        return merged

    # --------------------------------------------------------------- search
    def _group_for_tool(self, tool: BaseTool) -> DeferredToolGroup | None:
        group = _tool_value(tool, "group", "")
        if isinstance(group, str) and group in self._group_by_id:
            return self._group_by_id[group]
        return None

    def _candidate_entries(self) -> list[tuple[BaseTool, str]]:
        entries: dict[str, tuple[BaseTool, str]] = {}
        for name, tool in self._base.items():
            if _visible_to_llm(tool):
                entries[name] = (
                    tool,
                    str(_tool_value(tool, "group", "") or ""),
                )
        for group_id, pool in self._loaded.items():
            for name, tool in pool.items():
                if _visible_to_llm(tool) and name not in entries:
                    entries[name] = (tool, group_id)
        for name, tool in self._activated.items():
            if _visible_to_llm(tool):
                entries[name] = (tool, self._activated_groups.get(name, ""))
        for name, tool in self._resolved.items():
            if _visible_to_llm(tool) and name not in entries:
                entries[name] = (
                    tool,
                    str(_tool_value(tool, "group", "") or ""),
                )
        return list(entries.values())

    def _search_haystack(self, tool: BaseTool, source_group: str) -> str:
        group_obj = self._group_by_id.get(source_group) or self._group_for_tool(tool)
        metadata = _metadata(tool)
        parts: list[str] = [
            tool.name,
            str(_tool_value(tool, "title", "") or ""),
            tool.description or "",
            str(_tool_value(tool, "when_to_use", "") or ""),
            str(_tool_value(tool, "group", "") or ""),
            source_group,
            *(str(v) for v in metadata.values() if isinstance(v, (str, int, float))),
            *_tool_tags(tool, group_obj),
            *_tool_keywords(tool, group_obj),
        ]
        if group_obj is not None:
            parts.extend(
                [
                    group_obj.group_id,
                    group_obj.display_name,
                    group_obj.title or "",
                    group_obj.description,
                    group_obj.when_to_use or "",
                    *_as_tuple(group_obj.tags),
                    *_as_tuple(group_obj.keywords),
                ]
            )
        return _casefold(" ".join(part for part in parts if part))

    def _ranked_entries(
        self,
        query: str,
        group: str | None,
        tags: Sequence[str],
    ) -> list[tuple[BaseTool, str]]:
        group_key = _casefold(group).strip()
        tag_keys = {str(tag).casefold() for tag in tags if str(tag)}
        filtered: list[tuple[BaseTool, str]] = []
        for tool, source in self._candidate_entries():
            group_obj = self._group_by_id.get(source) or self._group_for_tool(tool)
            if group_key:
                groups = {
                    _casefold(_tool_value(tool, "group", "")),
                    _casefold(source),
                }
                if group_obj is not None:
                    groups.update(
                        {
                            _casefold(group_obj.group_id),
                            _casefold(group_obj.display_name),
                            _casefold(group_obj.title),
                        }
                    )
                groups.discard("")
                if group_key not in groups:
                    continue
            if tag_keys and not tag_keys <= _tool_tags(tool, group_obj):
                continue
            filtered.append((tool, source))
        if self._ranker is not None:
            candidates = [tool for tool, _ in filtered]
            ranked = list(self._ranker(query, candidates))
            by_name = {tool.name: (tool, source) for tool, source in filtered}
            result: list[tuple[BaseTool, str]] = []
            seen: set[str] = set()
            for item in ranked:
                name = item if isinstance(item, str) else str(getattr(item, "name", ""))
                if not name or name in seen or name not in by_name:
                    continue
                seen.add(name)
                result.append(by_name[name])
            return result
        normalized = _casefold(query).strip()
        tokens = [
            token
            for token in re.split(r"[^\w]+", normalized, flags=re.UNICODE)
            if token
        ]
        scored: list[tuple[int, str, BaseTool, str]] = []
        for tool, source in filtered:
            haystack = self._search_haystack(tool, source)
            if normalized:
                if tokens:
                    hits = sum(1 for token in tokens if token in haystack)
                    if hits == 0:
                        continue
                    score = hits * 10
                    if normalized in haystack:
                        score += 5
                else:
                    if normalized not in haystack:
                        continue
                    score = 5
                name_key = _casefold(tool.name)
                if normalized == name_key:
                    score += 100
                elif normalized in name_key:
                    score += 20
            else:
                score = 0
            scored.append((score, tool.name, tool, source))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [(tool, source) for _, _, tool, source in scored]

    def _format_item(
        self,
        tool: BaseTool,
        source_group: str,
        include_schema: bool,
    ) -> dict[str, Any]:
        group_obj = self._group_by_id.get(source_group) or self._group_for_tool(tool)
        item: dict[str, Any] = {
            "name": tool.name,
            "title": str(_tool_value(tool, "title", "") or tool.name),
            "description": tool.description or "",
            "group": str(_tool_value(tool, "group", "") or source_group or ""),
            "tags": sorted(_tool_tags(tool, group_obj)),
            "keywords": sorted(_tool_keywords(tool, group_obj)),
            "when_to_use": str(_tool_value(tool, "when_to_use", "") or ""),
            "mutating": bool(_tool_value(tool, "mutating", False)),
            "requires_approval": bool(_tool_value(tool, "requires_approval", False)),
        }
        if include_schema:
            item["schema"] = _tool_schema(tool)
        if self._formatter is not None:
            item = self._formatter(item)
        return item

    def group_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for group in self._groups:
            counts[group.group_id] = counts.get(group.group_id, 0) + len(
                group.tool_names
            )
        for tool in self._base.values():
            if not _visible_to_llm(tool):
                continue
            group_name = str(_tool_value(tool, "group", "") or "")
            if group_name:
                counts[group_name] = counts.get(group_name, 0) + 1
        return dict(sorted(counts.items()))

    def search_result(
        self,
        query: str = "",
        group: str | None = None,
        tags: Sequence[str] = (),
        include_schema: bool = False,
        limit: int = 10,
    ) -> dict[str, Any]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        ranked = self._ranked_entries(query, group, tags)
        selected = ranked[:limit]
        items = [
            self._format_item(tool, source, include_schema) for tool, source in selected
        ]
        return {"total": len(ranked), "count": len(items), "items": items}

    def search(
        self,
        query: str = "",
        group: str | None = None,
        tags: Sequence[str] = (),
        include_schema: bool = False,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        result = self.search_result(
            query,
            group=group,
            tags=tags,
            include_schema=include_schema,
            limit=limit,
        )
        items = result["items"]
        assert isinstance(items, list)
        return [item for item in items if isinstance(item, dict)]

    # --------------------------------------------------------- load/invoke
    @staticmethod
    def _tool_pool(tools: Sequence[BaseTool]) -> dict[str, BaseTool]:
        pool: dict[str, BaseTool] = {}
        for tool in tools:
            if _visible_to_llm(tool):
                pool[str(tool.name)] = tool
        return pool

    def _activate(
        self,
        group: DeferredToolGroup,
        pool: Mapping[str, BaseTool],
        tool_names: Sequence[str] | None,
    ) -> list[BaseTool]:
        if tool_names is None:
            requested = list(pool)
        else:
            if not isinstance(tool_names, (list, tuple)):
                raise ToolCatalogError("BAD_ARGS", "tool_names must be a list")
            requested = []
            for item in tool_names:
                if not isinstance(item, str) or not item:
                    raise ToolCatalogError(
                        "BAD_ARGS", "tool_names must be a list of non-empty strings"
                    )
                requested.append(item)
            unknown = [name for name in requested if name not in pool]
            if unknown:
                names = ", ".join(sorted(pool)) or "(none)"
                raise ToolCatalogError(
                    "UNKNOWN_TOOL",
                    f"Unknown tool(s) {', '.join(unknown)!r} in group "
                    f"{group.group_id!r}. Available: {names}",
                )
        activated: list[BaseTool] = []
        for name in requested:
            tool = pool[name]
            self._activated[name] = tool
            self._activated_groups[name] = group.group_id
            activated.append(tool)
        return activated

    def load_sync(
        self,
        group_id: str,
        tool_names: Sequence[str] | None = None,
    ) -> list[BaseTool]:
        group = self._group_by_id.get(group_id)
        if group is None:
            available = ", ".join(g.group_id for g in self._groups)
            raise ToolCatalogError(
                "UNKNOWN_GROUP",
                f"Unknown tool group {group_id!r}. Available: {available}",
            )
        if group_id not in self._loaded:
            loaded = group.loader()
            if inspect.isawaitable(loaded):
                return cast(
                    list[BaseTool],
                    _run_awaitable(
                        self._load_async_after_loader(group, loaded, tool_names)
                    ),
                )
            self._loaded[group_id] = self._tool_pool(list(loaded))
        return self._activate(group, self._loaded[group_id], tool_names)

    async def _load_async_after_loader(
        self,
        group: DeferredToolGroup,
        loaded: Awaitable[Sequence[BaseTool]],
        tool_names: Sequence[str] | None,
    ) -> list[BaseTool]:
        self._loaded[group.group_id] = self._tool_pool(await loaded)
        return self._activate(group, self._loaded[group.group_id], tool_names)

    async def load(
        self,
        group_id: str,
        tool_names: Sequence[str] | None = None,
    ) -> list[BaseTool]:
        group = self._group_by_id.get(group_id)
        if group is None:
            available = ", ".join(g.group_id for g in self._groups)
            raise ToolCatalogError(
                "UNKNOWN_GROUP",
                f"Unknown tool group {group_id!r}. Available: {available}",
            )
        if group_id not in self._loaded:
            loaded = group.loader()
            if inspect.isawaitable(loaded):
                loaded = await loaded
            self._loaded[group_id] = self._tool_pool(list(loaded))
        return self._activate(group, self._loaded[group_id], tool_names)

    async def resolve(self, name: str) -> BaseTool | None:
        if not name:
            return None
        direct = self.peek(name)
        if direct is not None:
            return direct
        if self._resolver is not None:
            resolved = self._resolver(name)
            if inspect.isawaitable(resolved):
                resolved = await resolved
            if resolved is not None and _visible_to_llm(resolved):
                self._resolved[name] = resolved
                return resolved
        for group in self._groups:
            if name in group.tool_names:
                if group.group_id not in self._loaded:
                    loaded = group.loader()
                    if inspect.isawaitable(loaded):
                        loaded = await loaded
                    self._loaded[group.group_id] = self._tool_pool(list(loaded))
                tool = self._loaded[group.group_id].get(name)
                if tool is not None and _visible_to_llm(tool):
                    return tool
        return None

    def resolve_sync(self, name: str) -> BaseTool | None:
        if not name:
            return None
        direct = self.peek(name)
        if direct is not None:
            return direct
        if self._resolver is not None:
            resolved = self._resolver(name)
            if inspect.isawaitable(resolved):
                close = getattr(resolved, "close", None)
                if callable(close):
                    close()
                raise ToolCatalogError(
                    "ASYNC_ONLY", "resolver is async; use async invocation"
                )
            if resolved is not None and _visible_to_llm(resolved):
                self._resolved[name] = resolved
                return resolved
        for group in self._groups:
            if name in group.tool_names:
                if group.group_id not in self._loaded:
                    loaded = group.loader()
                    if inspect.isawaitable(loaded):
                        close = getattr(loaded, "close", None)
                        if callable(close):
                            close()
                        raise ToolCatalogError(
                            "ASYNC_ONLY",
                            "deferred group loader is async; use async invocation",
                        )
                    self._loaded[group.group_id] = self._tool_pool(list(loaded))
                tool = self._loaded[group.group_id].get(name)
                if tool is not None and _visible_to_llm(tool):
                    return tool
        return None

    def _unknown_tool_message(self, name: str) -> str:
        known = self.known_names()
        related = [item for item in known if name in item or item in name][:10]
        suffix = f" Similar: {', '.join(related)}." if related else ""
        if not related and known:
            suffix = f" Available: {', '.join(known[:20])}."
        return f"Unknown tool {name!r}.{suffix}"

    async def ainvoke_tool(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> Any:
        tool = await self.resolve(name)
        if tool is None:
            raise ToolCatalogError("UNKNOWN_TOOL", self._unknown_tool_message(name))
        args = dict(arguments or {})
        resource_ctx = (
            use_resources(self.resources)
            if self.resources is not None
            else contextlib.nullcontext()
        )
        with resource_ctx:
            result = tool.ainvoke(args)
            if inspect.isawaitable(result):
                result = await result
        return _result_payload(result)

    def invoke_tool_sync(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> Any:
        tool = self.resolve_sync(name)
        if tool is None:
            raise ToolCatalogError("UNKNOWN_TOOL", self._unknown_tool_message(name))
        resource_ctx = (
            use_resources(self.resources)
            if self.resources is not None
            else contextlib.nullcontext()
        )
        with resource_ctx:
            result = tool.invoke(dict(arguments or {}))
        return _result_payload(result)

    # -------------------------------------------------------- builtin tools
    def _search_tools_sync(
        self,
        query: str = "",
        group: str | None = None,
        tags: list[str] | None = None,
        include_schema: bool = False,
        limit: int = 10,
    ) -> str:
        result = self.search_result(
            query,
            group=group,
            tags=list(tags or []),
            include_schema=include_schema,
            limit=limit,
        )
        result["groups"] = self.group_counts()
        return json.dumps(result, ensure_ascii=False, default=str)

    async def _search_tools_async(
        self,
        query: str = "",
        group: str | None = None,
        tags: list[str] | None = None,
        include_schema: bool = False,
        limit: int = 10,
    ) -> str:
        return self._search_tools_sync(
            query=query,
            group=group,
            tags=tags,
            include_schema=include_schema,
            limit=limit,
        )

    def _load_tools_sync(
        self, group_id: str, tool_names: list[str] | None = None
    ) -> str:
        try:
            activated = self.load_sync(group_id, tool_names)
        except ToolCatalogError as exc:
            return json.dumps(
                {"ok": False, "code": exc.code, "error": exc.message},
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "ok": True,
                "group_id": group_id,
                "activated": [tool.name for tool in activated],
                "tools": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "schema": _tool_schema(tool),
                    }
                    for tool in activated
                ],
            },
            ensure_ascii=False,
            default=str,
        )

    async def _load_tools_async(
        self, group_id: str, tool_names: list[str] | None = None
    ) -> str:
        try:
            activated = await self.load(group_id, tool_names)
        except ToolCatalogError as exc:
            return json.dumps(
                {"ok": False, "code": exc.code, "error": exc.message},
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "ok": True,
                "group_id": group_id,
                "activated": [tool.name for tool in activated],
                "tools": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "schema": _tool_schema(tool),
                    }
                    for tool in activated
                ],
            },
            ensure_ascii=False,
            default=str,
        )

    def _invoke_tool_sync(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> str:
        try:
            result = self.invoke_tool_sync(name, arguments or {})
        except Exception as exc:  # noqa: BLE001 - surface catalog/tool errors
            code = exc.code if isinstance(exc, ToolCatalogError) else type(exc).__name__
            return json.dumps(
                {"ok": False, "tool": name, "code": code, "error": str(exc)},
                ensure_ascii=False,
                default=str,
            )
        return json.dumps(
            {"ok": True, "tool": name, "result": result},
            ensure_ascii=False,
            default=str,
        )

    async def _invoke_tool_async(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> str:
        try:
            result = await self.ainvoke_tool(name, arguments or {})
        except Exception as exc:  # noqa: BLE001 - surface catalog/tool errors
            code = exc.code if isinstance(exc, ToolCatalogError) else type(exc).__name__
            return json.dumps(
                {"ok": False, "tool": name, "code": code, "error": str(exc)},
                ensure_ascii=False,
                default=str,
            )
        return json.dumps(
            {"ok": True, "tool": name, "result": result},
            ensure_ascii=False,
            default=str,
        )

    # ---------------------------------------------------------- prompt/render
    def render_groups(self) -> str:
        if not self._groups:
            return ""
        lines = ["Tool groups available on demand (schemas hidden until loaded):"]
        for group in self._groups:
            label = group.title or group.display_name
            when = f" — {group.when_to_use}" if group.when_to_use else ""
            tags = f" [tags: {', '.join(group.tags)}]" if _as_tuple(group.tags) else ""
            loaded = " [loaded]" if self.is_loaded(group.group_id) else ""
            lines.append(
                f"- {group.group_id} — {label}: {group.description}{when}{tags} "
                f"({len(group.tool_names)} tools: "
                f"{', '.join(str(name) for name in group.tool_names)}){loaded}"
            )
        return "\n".join(lines)

    def render_prompt(self) -> str:
        """Compact catalog block for a system prompt (no schemas)."""
        parts: list[str] = []
        active = self.active_tools()
        if active:
            lines = ["Active tools:"]
            for name in sorted(active):
                tool = active[name]
                title = str(_tool_value(tool, "title", "") or name)
                group = str(_tool_value(tool, "group", "") or "")
                suffix = f" [{group}]" if group else ""
                hint = str(
                    _tool_value(tool, "when_to_use", "") or (tool.description or "")
                )
                lines.append(
                    f"- {name}{suffix}: {title}" + (f" — {hint}" if hint else "")
                )
            parts.append("\n".join(lines))
        groups = self.render_groups()
        if groups:
            parts.append(groups)
        return "\n".join(parts)

    def middleware(
        self, *, selector: Callable[[str], ToolFilter | None] | None = None
    ) -> Any:
        """LangChain ``AgentMiddleware`` refreshing visible tools per model call."""
        from .middleware import CatalogMiddleware

        return CatalogMiddleware(self, selector=selector)


def _make_builtin(
    *,
    name: str,
    title: str,
    description: str,
    args_schema: type[BaseModel],
    func: Callable[..., str],
    coroutine: Callable[..., Awaitable[str]],
) -> BaseTool:
    kwargs: dict[str, Any] = {
        "name": name,
        "description": description,
        "args_schema": args_schema,
    }
    metadata = {
        "title": title,
        "group": "catalog",
        "tags": ["catalog"],
        "visible_to_llm": True,
    }
    tool = StructuredTool.from_function(
        func,
        coroutine,
        **kwargs,
        metadata=metadata,
        tags=["catalog"],
    )
    return cast(BaseTool, tool)


__all__ = [
    "DeferredToolGroup",
    "ToolCatalog",
    "ToolCatalogError",
    "ToolFilter",
]
