"""Public annotation markers: DI, explicit channels and provenance relations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, Generic, Literal, TypeAlias, TypeVar

T = TypeVar("T")


class Inject:
    """Marks an ``Annotated[T, Inject()]`` parameter as an injected resource."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "Inject()"


class Depends(Inject):
    """FastAPI-style dependency marker with an optional provider callable.

    ``Annotated[T, Depends()]`` is the historical marker alias forcing
    injection by ``T``; ``Annotated[T, Depends(provider)]`` resolves the
    dependency by calling ``provider`` (which may itself have dependencies and
    may be a generator with cleanup). ``Depends[T]`` remains supported.
    """

    __slots__ = ("provider", "scope")

    def __init__(
        self,
        provider: Callable[..., Any] | None = None,
        *,
        scope: Literal["run", "call"] = "run",
    ) -> None:
        if provider is not None and not callable(provider):
            raise TypeError("Depends provider must be callable or None")
        if scope not in ("run", "call"):
            raise ValueError("Depends scope must be 'run' or 'call'")
        self.provider = provider
        self.scope = scope

    def __class_getitem__(cls, item: Any) -> Any:
        return Annotated[item, cls()]

    def __repr__(self) -> str:
        if self.provider is None and self.scope == "run":
            return "Depends()"
        name = getattr(self.provider, "__name__", repr(self.provider))
        return f"Depends({name!r}, scope={self.scope!r})"


Injected: TypeAlias = Annotated[T, Inject()]
"""Short generic form: ``settings: Injected[Settings]``."""


class Channel:
    """Binds a parameter or return value to a named typed channel.

    Use it when the type alone is not enough: two artifacts of the same model,
    scalar values, or a readable custom channel name::

        evidence: Annotated[list[Evidence], Channel("retrieved")]
    """

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("Channel name must be a non-empty string")
        self.name = name

    def __repr__(self) -> str:
        return f"Channel({self.name!r})"


class Relate:
    """Sets the provenance relation for an artifact input parameter.

    By default every output of a node is linked to its inputs with
    ``derived_from``. Annotate an input to use a semantic relation instead::

        evidence: Annotated[list[Evidence], Relate("supported_by")]
    """

    __slots__ = ("relation",)

    def __init__(self, relation: str) -> None:
        if not isinstance(relation, str) or not relation:
            raise ValueError("Relate relation must be a non-empty string")
        self.relation = relation

    def __repr__(self) -> str:
        return f"Relate({self.relation!r})"


class ResourceKey(Generic[T]):
    """A typed key for resources that are not unique by type.

    ``PRIMARY = ResourceKey[Store]("primary")`` then inject with
    ``Annotated[Store, PRIMARY]`` and register with
    ``registry.register(PRIMARY, store)``.
    """

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("ResourceKey name must be a non-empty string")
        self.name = name

    def __repr__(self) -> str:
        return f"ResourceKey({self.name!r})"


__all__ = [
    "Channel",
    "Depends",
    "Inject",
    "Injected",
    "Relate",
    "ResourceKey",
]
