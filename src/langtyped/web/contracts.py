"""Standalone contracts page/API router for embedding in existing FastAPI apps."""

from __future__ import annotations

import json
import secrets
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .._extras import require_extra
from ._render import load_styles, load_template, mount_base, render_template

if TYPE_CHECKING:
    from fastapi import APIRouter


def resolve_contracts(provider: Any) -> dict[str, Any]:
    """Resolve a contracts provider (TypedGraph/callable/mapping) to a payload."""
    if provider is None:
        return {"available": False}
    method = getattr(provider, "contracts", None)
    if callable(method):
        data = method()
    elif callable(provider):
        data = provider()
    elif isinstance(provider, Mapping):
        data = dict(provider)
    else:
        raise TypeError(
            "contracts provider must expose contracts() or be callable/mapping"
        )
    if not isinstance(data, Mapping):
        raise TypeError("contracts() must return a mapping")
    return {"available": True, **dict(data)}


def add_contracts_routes(
    router: Any,
    contracts: Any,
    *,
    api_path: str = "/api/contracts",
    page_path: str = "/contracts",
    include_ui: bool = True,
    extra_dependencies: Any | None = None,
) -> None:
    """Attach ``/api/contracts`` and optional UI page to an existing router."""
    from fastapi import Request
    from fastapi.responses import HTMLResponse
    from starlette.concurrency import run_in_threadpool

    globals().setdefault("Request", Request)
    globals().setdefault("HTMLResponse", HTMLResponse)

    api_route = "/" + api_path.strip("/")
    page_route = "/" + page_path.strip("/")
    if page_route == "/":
        page_route = "/contracts"

    @router.get(
        api_route,
        tags=["Contracts"],
        summary="Graph contracts, type structures and JSON schemas",
        dependencies=extra_dependencies or None,
    )  # type: ignore[untyped-decorator]
    async def contracts_api() -> dict[str, Any]:
        try:
            payload: dict[str, Any] = await run_in_threadpool(
                resolve_contracts, contracts
            )
            return payload
        except Exception as exc:  # noqa: BLE001 - surface contract errors in UI
            return {"available": False, "error": str(exc)}

    if include_ui:
        template = load_template("contracts.html")
        styles = load_styles()
        js_api = json.dumps(api_route).replace("</", "<\\/")

        @router.get(  # type: ignore[untyped-decorator]
            page_route,
            response_class=HTMLResponse,
            include_in_schema=False,
            dependencies=extra_dependencies or None,
        )
        @router.get(  # type: ignore[untyped-decorator]
            page_route + "/",
            response_class=HTMLResponse,
            include_in_schema=False,
            dependencies=extra_dependencies or None,
        )
        async def contracts_page(request: Request) -> HTMLResponse:
            base = mount_base(request, page_route)
            return HTMLResponse(
                render_template(
                    template,
                    styles,
                    base,
                    show_contracts=True,
                    extra={"CONTRACTS_API_JSON": js_api},
                )
            )


def create_contracts_router(
    contracts: Any,
    *,
    prefix: str = "",
    username: str | None = None,
    password: str | None = None,
    page_path: str = "/contracts",
    api_path: str = "/api/contracts",
    include_ui: bool = True,
) -> APIRouter:
    """Build a standalone contracts router for existing FastAPI applications.

    Routes (under ``prefix``): ``GET /api/contracts`` JSON and optional
    ``GET /contracts`` + ``/contracts/`` HTML page. Optional HTTP Basic auth
    protects every route; existing apps can instead pass their own
    ``dependencies=[Depends(...)]`` to ``app.include_router(...)``.
    """
    require_extra("web.create_contracts_router", "fastapi", "web")
    from fastapi import APIRouter, Depends, HTTPException
    from fastapi.security import HTTPBasic, HTTPBasicCredentials

    if (username is None) != (password is None):
        raise ValueError("username and password must be provided together")
    dependencies: list[Any] = []
    if username is not None and password is not None:
        security = HTTPBasic(auto_error=False)
        expected_user = username
        expected_pass = password

        def check_auth(
            credentials: HTTPBasicCredentials | None = Depends(security),  # noqa: B008
        ) -> None:
            if credentials is None or not (
                secrets.compare_digest(credentials.username, expected_user)
                and secrets.compare_digest(credentials.password, expected_pass)
            ):
                raise HTTPException(
                    status_code=401,
                    detail="Unauthorized",
                    headers={"WWW-Authenticate": "Basic"},
                )

        dependencies = [Depends(check_auth)]
    router = APIRouter(prefix=prefix, dependencies=dependencies)
    add_contracts_routes(
        router,
        contracts,
        api_path=api_path,
        page_path=page_path,
        include_ui=include_ui,
    )
    return router


__all__ = [
    "add_contracts_routes",
    "create_contracts_router",
    "resolve_contracts",
]
