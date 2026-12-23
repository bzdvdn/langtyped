"""CLI entry point for the FastAPI trace dashboard (requires ``web`` extra)."""

from __future__ import annotations

import argparse


def serve_dashboard(
    store: object = "langtyped_traces.db",
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    username: str | None = None,
    password: str | None = None,
    prune_days: float | None = None,
    keep_last: int | None = None,
    timeout_graceful_shutdown: int | None = 3,
) -> None:
    """Run the FastAPI trace dashboard with uvicorn (part of ``web`` extra)."""
    from ..web.trace import serve_dashboard as _serve_dashboard

    _serve_dashboard(
        store,  # type: ignore[arg-type]
        host=host,
        port=port,
        username=username,
        password=password,
        prune_days=prune_days,
        keep_last=keep_last,
        timeout_graceful_shutdown=timeout_graceful_shutdown,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="langtyped-dashboard", description="FastAPI trace dashboard"
    )
    parser.add_argument("--db", default="langtyped_traces.db", help="SQLite trace DB")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--username", default=None)
    parser.add_argument("--password", default=None)
    parser.add_argument("--prune-days", type=float, default=None)
    parser.add_argument("--keep-last", type=int, default=None)
    parser.add_argument(
        "--timeout-graceful-shutdown",
        type=int,
        default=3,
        help="Seconds to wait for open SSE/HTTP connections on shutdown (default: 3)",
    )
    args = parser.parse_args(argv)
    serve_dashboard(
        args.db,
        host=args.host,
        port=args.port,
        username=args.username,
        password=args.password,
        prune_days=args.prune_days,
        keep_last=args.keep_last,
        timeout_graceful_shutdown=args.timeout_graceful_shutdown,
    )


if __name__ == "__main__":
    main()


__all__ = ["main", "serve_dashboard"]
