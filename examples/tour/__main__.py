"""Guided offline/online tour: ``python -m examples.tour``.

Stages run locally without API keys and print what each one demonstrates.
Use ``--web`` for the built-in offline chat/traces/contracts demo.
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Sequence
from typing import Any

STAGES: tuple[tuple[str, str, str], ...] = (
    ("01", "stage_01_agent", "smallest useful create_agent + ChatAssistant"),
    ("02", "stage_02_hitl", "HITL approval + structured output"),
    ("03", "stage_03_typed_graph", "TypedGraph + contracts + artifact flow"),
    ("04", "stage_04_tool_catalog", "ToolCatalog: groups, search, invoke_tool"),
    ("05", "stage_05_di_budgets", "Depends DI + RunBudget + provenance"),
    ("06", "stage_06_traces_evals", "traces, Scenario and trace→eval case"),
    ("07", "stage_07_existing_fastapi", "embedding into an existing FastAPI app"),
    ("08", "stage_08_mcp", "MCP server for the same graph/assistant"),
)


def _resolve(stage: str) -> tuple[str, str, str]:
    key = stage.strip().lower()
    if key.startswith("stage_"):
        key = key.removeprefix("stage_")
    if key.endswith(".py"):
        key = key[:-3]
    for item in STAGES:
        aliases = {
            item[0],
            item[0].lstrip("0"),
            item[1],
            item[1].removeprefix("stage_"),
        }
        if key in aliases:
            return item
    available = ", ".join(item[0] for item in STAGES)
    raise ValueError(f"unknown stage {stage!r}; available: {available}")


def run_stages(selected: Sequence[str] = ()) -> dict[str, Any]:
    """Run selected stages (all by default) and return their results."""
    chosen = [_resolve(stage) for stage in selected] if selected else list(STAGES)
    package = __package__ or "examples.tour"
    results: dict[str, Any] = {}
    for number, module_name, title in chosen:
        print(f"\n== stage {number}: {title} ==")
        module = importlib.import_module(f"{package}.{module_name}")
        results[module_name] = module.run()
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m examples.tour",
        description="Runnable langtyped tour from simple agent to FastAPI embedding",
    )
    parser.add_argument(
        "stages",
        nargs="*",
        metavar="STAGE",
        help="Stage numbers or names (default: all, e.g. 01 03 07)",
    )
    parser.add_argument(
        "--list", action="store_true", dest="list_stages", help="List stages"
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Serve the built-in offline chat + traces + contracts demo",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_stages:
        for number, name, title in STAGES:
            print(f"{number}  {name}  {title}")
        return 0
    if args.web:
        try:
            import uvicorn
        except ImportError:
            parser.error(
                "examples.tour --web requires the web extra; run `uv sync --all-extras`"
            )
        from langtyped.demo import build_demo_app

        app = build_demo_app()
        print(f"langtyped tour demo: http://{args.host}:{args.port}")
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            timeout_graceful_shutdown=3,
        )
        return 0
    try:
        run_stages(args.stages)
    except (ImportError, ValueError, AssertionError) as exc:
        print(f"error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
