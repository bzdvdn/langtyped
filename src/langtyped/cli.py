"""Unified ``langtyped`` CLI: dev server and contracts inspection."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any

_DEV_TARGET_ENV = "LANGTYPED_DEV_TARGET"
_DEV_TRACES_ENV = "LANGTYPED_DEV_TRACES_DB"


def _load_target(spec: str) -> Any:
    """Import ``module:attribute`` (or ``module`` -> ``app``)."""
    if not spec.strip():
        raise ValueError("target must be 'module:attribute'")
    module_name, sep, attribute = spec.partition(":")
    if not sep:
        module_name, attribute = spec, "app"
    if not module_name or not attribute:
        raise ValueError(f"invalid target {spec!r}; use 'module:attribute'")
    module = importlib.import_module(module_name)
    target: Any = module
    for part in attribute.split("."):
        target = getattr(target, part)
    return target


def _contracts_data(provider: Any) -> dict[str, Any]:
    method = getattr(provider, "contracts", None)
    if callable(method):
        data = method()
    elif callable(provider):
        data = provider()
    elif isinstance(provider, Mapping):
        data = dict(provider)
    else:
        raise TypeError(
            "contracts target must expose contracts() or be callable/mapping"
        )
    if not isinstance(data, Mapping):
        raise TypeError("contracts() must return a mapping")
    return {"available": True, **dict(data)}


def _is_typed_graph(target: Any) -> bool:
    return (
        callable(getattr(target, "compile", None))
        and hasattr(target, "state_schema")
        and callable(getattr(target, "contracts", None))
    )


def _is_chat_assistant(target: Any) -> bool:
    return callable(getattr(target, "pending_questions", None)) and hasattr(
        target, "typed_graph"
    )


def _build_dev_app(target: Any, *, trace_store: Any = ":memory:") -> Any:
    """Turn a TypedGraph/ChatAssistant/ASGI app into a dev FastAPI app."""
    if _is_typed_graph(target):
        from .web import create_dashboard_app

        return create_dashboard_app(
            trace_store,
            contracts=target,
            root_page="/contracts/",
        )
    if _is_chat_assistant(target):
        from .web import create_chat_app

        return create_chat_app(
            target,
            contracts=getattr(target, "typed_graph", None),
        )
    if callable(target) or hasattr(target, "routes"):
        return target
    raise TypeError(
        "dev target must be a TypedGraph, ChatAssistant or ASGI/FastAPI app"
    )


def _dev_app_factory() -> Any:
    spec = os.environ.get(_DEV_TARGET_ENV, "")
    if not spec:
        raise RuntimeError(f"{_DEV_TARGET_ENV} is not set")
    trace_store = os.environ.get(_DEV_TRACES_ENV, ":memory:")
    return _build_dev_app(_load_target(spec), trace_store=trace_store)


def _cmd_dev(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            "error: `langtyped dev` requires the optional web extra; install "
            "with: pip install 'langtyped[web]'",
            file=sys.stderr,
        )
        return 2
    try:
        target = _load_target(args.target)
        if not args.reload:
            app = _build_dev_app(target, trace_store=args.traces_db)
    except Exception as exc:  # noqa: BLE001 - CLI target errors
        print(f"error: cannot load dev target {args.target!r}: {exc}", file=sys.stderr)
        return 2
    if args.reload:
        os.environ[_DEV_TARGET_ENV] = args.target
        os.environ[_DEV_TRACES_ENV] = args.traces_db
        uvicorn.run(
            "langtyped.cli:_dev_app_factory",
            factory=True,
            host=args.host,
            port=args.port,
            reload=True,
            timeout_graceful_shutdown=3,
        )
        return 0
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=3,
    )
    return 0


def _cmd_contracts(args: argparse.Namespace) -> int:
    try:
        target = _load_target(args.target)
        payload = _contracts_data(target)
    except Exception as exc:  # noqa: BLE001 - CLI target errors
        print(
            f"error: cannot load contracts from {args.target!r}: {exc}", file=sys.stderr
        )
        return 2
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"{payload.get('name', 'graph')}: "
            f"{len(payload.get('fields', []))} fields, "
            f"{len(payload.get('nodes', []))} nodes, "
            f"{len(payload.get('edges', []))} edges, "
            f"provenance={payload.get('provenance', 'off')}, "
            f"outbox={payload.get('outbox', 'off')}"
        )
        for node in payload.get("nodes", []):
            routes = node.get("routes") or []
            suffix = f" routes={routes}" if routes else ""
            print(f"  - {node.get('name')} [{node.get('kind')}]{suffix}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langtyped",
        description="Typed production layer for LangGraph: dev server and contracts",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dev = sub.add_parser("dev", help="Serve contracts, traces, HITL inbox (and chat)")
    dev.add_argument("target", help="Import target 'module:attribute'")
    dev.add_argument("--host", default="127.0.0.1")
    dev.add_argument("--port", type=int, default=8000)
    dev.add_argument(
        "--traces-db",
        default=":memory:",
        help="Trace store path or PostgreSQL DSN (default: :memory:)",
    )
    dev.add_argument("--reload", action="store_true", help="Auto-reload on changes")
    dev.set_defaults(handler=_cmd_dev)

    contracts = sub.add_parser(
        "contracts", help="Print graph contracts summary or JSON"
    )
    contracts.add_argument("target", help="Import target 'module:attribute'")
    contracts.add_argument("--json", action="store_true", dest="as_json")
    contracts.set_defaults(handler=_cmd_contracts)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "_build_dev_app",
    "_contracts_data",
    "_dev_app_factory",
    "_load_target",
    "build_parser",
    "main",
]
