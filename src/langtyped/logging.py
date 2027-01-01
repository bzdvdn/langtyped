"""Correlated, structured logging helpers for langtyped services.

The library is silent by default (a ``NullHandler`` on the ``langtyped``
logger). Applications opt in with :func:`configure_logging` for framework logs
or :func:`configure_app_logging` to route the root logger, uvicorn and
``langtyped.*`` to one handler (JSON or human-readable). Request-scoped fields
can be bound with :func:`bind_request_fields` / :func:`bind` and are merged into
every record by the configured formatters/filters.
"""

from __future__ import annotations

import json as _json
import logging
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import Any

ROOT = "langtyped"

_CORRELATION_KEYS = (
    "request_id",
    "trace_id",
    "uid",
    "run_id",
    "session_id",
    "generation",
    "agent",
    "desktop_client_version",
    "user_agent",
)

_STANDARD: frozenset[str] = frozenset(
    {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "taskName",
        "message",
        "asctime",
    }
)

_LEVEL_NAMES = {
    "DEBUG": "Debug",
    "INFO": "Information",
    "WARNING": "Warning",
    "ERROR": "Error",
    "CRITICAL": "Fatal",
}
_DISABLED_LEVELS = frozenset({"", "off", "none"})

_CONTEXT: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "langtyped_log_context", default=None
)
_REQUEST_FIELDS: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "langtyped_request_fields", default=None
)


# --------------------------------------------------------------------------- #
# Correlation / request context
# --------------------------------------------------------------------------- #
def set_context(**fields: Any) -> Token[Mapping[str, Any] | None]:
    return _CONTEXT.set({**(_CONTEXT.get() or {}), **fields})


def reset_context(token: Token[Mapping[str, Any] | None]) -> None:
    _CONTEXT.reset(token)


def current_context() -> Mapping[str, Any]:
    return _CONTEXT.get() or {}


@contextmanager
def bind(**fields: Any) -> Iterator[None]:
    token = set_context(**fields)
    try:
        yield
    finally:
        reset_context(token)


def set_request_fields(**fields: Any) -> Token[Mapping[str, Any] | None]:
    return _REQUEST_FIELDS.set({**(_REQUEST_FIELDS.get() or {}), **fields})


def reset_request_fields(token: Token[Mapping[str, Any] | None]) -> None:
    _REQUEST_FIELDS.reset(token)


def current_request_fields() -> Mapping[str, Any]:
    return _REQUEST_FIELDS.get() or {}


@contextmanager
def bind_request_fields(**fields: Any) -> Generator[None, None, None]:
    token = set_request_fields(**fields)
    try:
        yield
    finally:
        reset_request_fields(token)


class _ContextAdapter(logging.LoggerAdapter[logging.Logger]):
    def process(self, msg: Any, kwargs: Any) -> tuple[Any, Any]:
        extra = {
            **(_CONTEXT.get() or {}),
            **(_REQUEST_FIELDS.get() or {}),
            **(self.extra or {}),
        }
        extra.update(kwargs.get("extra") or {})
        kwargs["extra"] = extra
        return msg, kwargs


def _logger_name(name: str) -> str:
    if not name:
        return f"{ROOT}.app"
    if name == ROOT or name.startswith(f"{ROOT}."):
        return name
    return f"{ROOT}.app.{name}"


def get_logger(name: str) -> logging.LoggerAdapter[logging.Logger]:
    return _ContextAdapter(logging.getLogger(_logger_name(name)), {})


# --------------------------------------------------------------------------- #
# Formatters / filters
# --------------------------------------------------------------------------- #
def _extras(record: logging.LogRecord) -> dict[str, Any]:
    extras = {
        key: value
        for key, value in record.__dict__.items()
        if key not in _STANDARD and not key.startswith("_")
    }
    return {key: extras[key] for key in sorted(extras)}


class ContextFilter(logging.Filter):
    """Inject turn/request correlation + static fields into a record.

    Explicit ``extra=`` values at a call site always win; each layer only
    fills keys not already present on the record.
    """

    def __init__(
        self,
        *,
        service: str = "",
        environment: str = "",
        version: str = "",
    ) -> None:
        super().__init__()
        self._static = {
            key: value
            for key, value in {
                "service": service,
                "env": environment,
                "version": version,
            }.items()
            if value
        }

    def filter(self, record: logging.LogRecord) -> bool:
        for source in (
            _CONTEXT.get() or {},
            _REQUEST_FIELDS.get() or {},
            self._static,
        ):
            for key, value in source.items():
                if value is not None and not hasattr(record, key):
                    setattr(record, key, value)
        return True


class JSONFormatter(logging.Formatter):
    """One JSON object per record with correlation fields flattened in."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(_extras(record))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return _json.dumps(payload, ensure_ascii=False, default=str)


class SerilogJSONFormatter(JSONFormatter):
    """JSON formatter with .NET/Serilog level names (Information/Warning/...)."""

    def format(self, record: logging.LogRecord) -> str:
        payload = _json.loads(super().format(record))
        payload["level"] = _LEVEL_NAMES.get(record.levelname, record.levelname)
        return _json.dumps(payload, ensure_ascii=False, default=str)


class HumanFormatter(logging.Formatter):
    """Human readable lines with a trailing ``[key=value ...]`` suffix."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras = _extras(record)
        if not extras:
            return base
        ordered = [key for key in _CORRELATION_KEYS if key in extras]
        ordered.extend(key for key in extras if key not in _CORRELATION_KEYS)
        suffix = " ".join(f"{key}={extras[key]}" for key in ordered)
        return f"{base}  [{suffix}]"


# --------------------------------------------------------------------------- #
# One-call configuration
# --------------------------------------------------------------------------- #
def _resolve_level(level: str | int) -> int | str:
    if isinstance(level, int) or level.strip().upper().isdigit():
        return int(level)
    return level


def configure_logging(
    level: str | int = "INFO",
    *,
    json: bool = False,  # noqa: A002 - public flag name mirrors reactifact
    stream: Any = None,
    service: str = "",
    environment: str = "",
    version: str = "",
    logger_name: str = ROOT,
) -> logging.Logger:
    """Attach one handler to the ``langtyped`` logger namespace.

    Idempotent; propagation to the root logger is disabled so it composes with
    an application's own logging setup without double output.
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(_resolve_level(level))
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_langtyped_handler", False):
            logger.removeHandler(handler)
            handler.close()
    handler = logging.StreamHandler(stream)
    handler._langtyped_handler = True  # type: ignore[attr-defined]
    handler.addFilter(
        ContextFilter(service=service, environment=environment, version=version)
    )
    if json:
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(
            HumanFormatter("%(asctime)s %(levelname)-7s %(name)s — %(message)s")
        )
    logger.addHandler(handler)
    return logger


def _setting(settings: Any, names: Sequence[str], default: Any = None) -> Any:
    if settings is None:
        return default
    for name in names:
        if isinstance(settings, Mapping) and name in settings:
            value = settings[name]
            if value is not None:
                return value
        elif hasattr(settings, name):
            value = getattr(settings, name)
            if value is not None:
                return value
    return default


def configure_app_logging(
    settings: Any = None,
    *,
    level: str | int | None = None,
    json: bool | None = None,  # noqa: A002 - public flag name
    log_json: bool | None = None,
    service: str | None = None,
    environment: str | None = None,
    version: str | None = None,
    stream: Any = None,
    managed_loggers: Sequence[str] | None = None,
) -> bool:
    """Configure root + uvicorn + framework loggers to one structured stream.

    Accepts either explicit keyword options or a settings object exposing
    ``log_level``/``log_json``/``log_service``/``environment``/``app_version``.
    Returns ``False`` (leaving logging untouched) for the off switch
    (``level`` in ``off``/``none``/empty). ``stream`` is a test seam; default
    is stdout.
    """
    import sys

    resolved_level = (
        level
        if level is not None
        else _setting(settings, ("log_level", "LOG_LEVEL"), "INFO")
    )
    if (
        isinstance(resolved_level, str)
        and resolved_level.strip().lower() in _DISABLED_LEVELS
    ):
        return False
    if log_json is not None:
        resolved_json = bool(log_json)
    elif json is not None:
        resolved_json = bool(json)
    else:
        resolved_json = bool(_setting(settings, ("log_json", "LOG_JSON"), False))
    resolved_service = (
        service
        if service is not None
        else str(
            _setting(settings, ("log_service", "LOG_SERVICE", "service"), "langtyped")
        )
    )
    resolved_env = (
        environment
        if environment is not None
        else str(_setting(settings, ("environment", "env", "ENVIRONMENT"), "local"))
    )
    resolved_version = (
        version
        if version is not None
        else str(_setting(settings, ("app_version", "version", "VERSION"), "local"))
    )
    handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    handler._langtyped_handler = True  # type: ignore[attr-defined]
    handler.addFilter(
        ContextFilter(
            service=resolved_service,
            environment=resolved_env,
            version=resolved_version or "local",
        )
    )
    if resolved_json:
        handler.setFormatter(SerilogJSONFormatter())
    else:
        handler.setFormatter(
            HumanFormatter("%(asctime)s %(levelname)-7s %(name)s — %(message)s")
        )
    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, "_langtyped_handler", False):
            root.removeHandler(existing)
            existing.close()
    root.addHandler(handler)
    root.setLevel(_resolve_level(resolved_level))
    names = managed_loggers or (
        "langtyped",
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
    )
    for name in names:
        logger = logging.getLogger(name)
        for existing in list(logger.handlers):
            if getattr(existing, "_langtyped_handler", False):
                logger.removeHandler(existing)
                existing.close()
        logger.handlers = []
        logger.setLevel(_resolve_level(resolved_level))
        logger.propagate = True
    # Remove the library's NullHandler so records reach the root handler.
    framework_logger = logging.getLogger(ROOT)
    framework_logger.handlers = [
        item
        for item in framework_logger.handlers
        if not isinstance(item, logging.NullHandler)
    ]
    framework_logger.propagate = True
    return True


logging.getLogger(ROOT).addHandler(logging.NullHandler())


__all__ = [
    "ContextFilter",
    "HumanFormatter",
    "JSONFormatter",
    "ROOT",
    "SerilogJSONFormatter",
    "bind",
    "bind_request_fields",
    "configure_app_logging",
    "configure_logging",
    "current_context",
    "current_request_fields",
    "get_logger",
    "reset_context",
    "reset_request_fields",
    "set_context",
    "set_request_fields",
]
