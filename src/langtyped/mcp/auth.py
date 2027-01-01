"""Generic HTTP principal/auth middleware for MCP ASGI endpoints.

The authentication policy is supplied by the application as a verifier
callable; langtyped only validates/extracts ``Authorization: Bearer`` tokens,
binds the resulting :class:`McpPrincipal` in a contextvar for MCP tools, and
returns clean 401/403 JSON responses. No JWT dependency or provider config is
bundled here.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

_PassthroughApp = Callable[..., Any]


@dataclass(frozen=True)
class McpPrincipal:
    """Caller identity/credentials for one MCP request."""

    token: str = ""
    claims: dict[str, Any] = field(default_factory=dict)
    verified: bool = False
    subject: str = ""

    @property
    def authenticated(self) -> bool:
        return self.verified

    @property
    def uid(self) -> str:
        return str(
            self.subject or self.claims.get("uid") or self.claims.get("sub") or ""
        )


_CURRENT_PRINCIPAL: ContextVar[McpPrincipal | None] = ContextVar(
    "langtyped_mcp_principal", default=None
)


def current_mcp_principal() -> McpPrincipal | None:
    return _CURRENT_PRINCIPAL.get()


def current_mcp_token() -> str:
    """Raw caller bearer, or ``""`` when anonymous."""
    principal = _CURRENT_PRINCIPAL.get()
    return principal.token if principal is not None else ""


def current_mcp_claims() -> dict[str, Any]:
    principal = _CURRENT_PRINCIPAL.get()
    return dict(principal.claims) if principal is not None else {}


@contextmanager
def bind_mcp_principal(
    *,
    token: str = "",
    claims: Mapping[str, Any] | None = None,
    verified: bool = False,
    subject: str = "",
) -> Generator[None, None, None]:
    """Bind a principal for tests or direct tool/service calls."""
    reset = _CURRENT_PRINCIPAL.set(
        McpPrincipal(
            token=token.strip(),
            claims=dict(claims or {}),
            verified=verified,
            subject=subject,
        )
    )
    try:
        yield
    finally:
        _CURRENT_PRINCIPAL.reset(reset)


def bearer_token_from_header(header: str | None) -> str:
    if not header:
        return ""
    value = header.strip()
    if not value:
        return ""
    parts = value.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    if len(parts) == 1:
        if parts[0].lower() == "bearer":
            return ""
        return parts[0].strip()
    return ""


def _authorization_header(scope: Mapping[str, Any]) -> str | None:
    for key, value in scope.get("headers", []) or []:
        lowered = (
            key.lower() if isinstance(key, (bytes, bytearray)) else str(key).lower()
        )
        if lowered in ("authorization", b"authorization"):
            if isinstance(value, (bytes, bytearray)):
                return bytes(value).decode("latin-1")
            return str(value)
    return None


def _json_response(status_code: int, message: str) -> Any:
    from starlette.responses import JSONResponse

    headers = {"WWW-Authenticate": "Bearer"} if status_code == 401 else None
    return JSONResponse({"detail": message}, status_code=status_code, headers=headers)


Verifier = Callable[[str], Any]


def _exception_status(exc: BaseException) -> tuple[int, str]:
    status = getattr(exc, "status_code", None)
    detail = getattr(exc, "detail", None)
    if isinstance(status, int) and 400 <= status <= 599:
        return status, str(detail or exc) or str(exc)
    return 401, str(detail or exc) or "authentication failed"


class McpAuthMiddleware:
    """ASGI wrapper enforcing Bearer authentication on an MCP HTTP app.

    ``verifier`` receives the extracted token (or ``""`` when optional) and may
    return a :class:`McpPrincipal`, a claims mapping (treated as verified), a
    truthy object (treated as verified with no claims), or raise. If
    ``required=True`` (default) missing tokens are rejected unless
    ``allow_anonymous=True``.
    """

    def __init__(
        self,
        app: Any,
        *,
        verifier: Verifier | None = None,
        required: bool = True,
        allow_anonymous: bool = False,
    ) -> None:
        self.app = app
        self.verifier = verifier
        self.required = required
        self.allow_anonymous = allow_anonymous

    def _principal_from_result(self, token: str, result: Any) -> McpPrincipal:
        if isinstance(result, McpPrincipal):
            return result
        if isinstance(result, Mapping):
            return McpPrincipal(
                token=token,
                claims=dict(result),
                verified=True,
                subject=str(result.get("sub") or result.get("uid") or ""),
            )
        if isinstance(result, str):
            return McpPrincipal(token=token, claims={}, verified=True, subject=result)
        if result is None:
            return McpPrincipal(token=token, claims={}, verified=False)
        if isinstance(result, bool):
            return McpPrincipal(token=token, claims={}, verified=result)
        claims = getattr(result, "claims", None)
        subject = getattr(result, "subject", None) or getattr(result, "uid", None)
        verified = bool(getattr(result, "verified", True))
        return McpPrincipal(
            token=token,
            claims=dict(claims) if isinstance(claims, Mapping) else {},
            verified=verified,
            subject=str(subject or ""),
        )

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        token = bearer_token_from_header(_authorization_header(scope))
        if not token and (self.required or not self.allow_anonymous):
            response = _json_response(401, "missing bearer token")
            await response(scope, receive, send)
            return
        if not token and self.allow_anonymous:
            reset = _CURRENT_PRINCIPAL.set(None)
            try:
                await self.app(scope, receive, send)
            finally:
                _CURRENT_PRINCIPAL.reset(reset)
            return
        if self.verifier is None:
            principal = McpPrincipal(token=token, claims={}, verified=False)
        else:
            try:
                result = self.verifier(token)
                if inspect.isawaitable(result):
                    result = await result
            except Exception as exc:  # noqa: BLE001 - convert verifier failures
                status, message = _exception_status(exc)
                response = _json_response(status, message)
                await response(scope, receive, send)
                return
            principal = self._principal_from_result(token, result)
        if self.required and not principal.verified:
            response = _json_response(401, "invalid bearer token")
            await response(scope, receive, send)
            return
        reset = _CURRENT_PRINCIPAL.set(principal)
        try:
            await self.app(scope, receive, send)
        finally:
            _CURRENT_PRINCIPAL.reset(reset)


__all__ = [
    "McpAuthMiddleware",
    "McpPrincipal",
    "Verifier",
    "bearer_token_from_header",
    "bind_mcp_principal",
    "current_mcp_claims",
    "current_mcp_principal",
    "current_mcp_token",
]
