"""CLI for eval reports, gates, baseline diffs and config-driven runs."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .baseline import BaselineGate, compare_reports
from .cases import load_cases, save_cases
from .config import EvalRunResult, run_eval_config
from .runner import Gate, check_gate, load_report
from .trace_cases import load_trace_case


def _parse_float_pairs(items: Sequence[str], option: str) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"{option} expects NAME=VALUE, got {item!r}")
        name, raw = item.split("=", 1)
        try:
            parsed[name] = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"{option} value for {name!r} is not a number: {raw!r}"
            ) from exc
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langtyped-eval",
        description="Run evals, compare baselines and enforce CI gates",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gate = sub.add_parser("gate", help="Gate a saved eval report")
    gate.add_argument("report", help="Path to eval report JSON")
    gate.add_argument("--min-pass-rate", type=float)
    gate.add_argument(
        "--min-score",
        action="append",
        default=[],
        metavar="NAME=THRESHOLD",
    )
    gate.add_argument("--max-errors", type=int)
    gate.add_argument("--max-avg-duration-ms", type=float)
    gate.add_argument("--json", action="store_true", dest="as_json")

    show = sub.add_parser("show", help="Print a saved eval report summary")
    show.add_argument("report", help="Path to eval report JSON")
    show.add_argument("--json", action="store_true", dest="as_json")
    show.add_argument("--html", action="store_true", help="Print HTML report")

    diff = sub.add_parser("diff", help="Diff current report against a baseline")
    diff.add_argument("baseline", help="Baseline report JSON")
    diff.add_argument("current", help="Current report JSON")
    diff.add_argument("--max-regressions", type=int, default=0)
    diff.add_argument("--max-pass-rate-drop", type=float, default=0.0)
    diff.add_argument(
        "--max-metric-drop",
        action="append",
        default=[],
        metavar="NAME=DROP",
    )
    diff.add_argument("--fail-on-removed", action="store_true")
    diff.add_argument("--json", action="store_true", dest="as_json")

    run = sub.add_parser("run", help="Run eval config file(s), JSON or TOML")
    run.add_argument("configs", nargs="+", metavar="CONFIG")
    run.add_argument("--report", help="Override report output path (single config)")
    run.add_argument("--jobs", type=int, default=1, help="Parallel configs (1..N)")
    run.add_argument("--json", action="store_true", dest="as_json")

    from_trace = sub.add_parser(
        "case-from-trace", help="Convert a saved trace into an eval case"
    )
    from_trace.add_argument(
        "--db", required=True, help="Trace store path or PostgreSQL DSN"
    )
    from_trace.add_argument("--trace-id", required=True)
    from_trace.add_argument("--out", help="Append/update dataset JSON or JSONL")
    from_trace.add_argument("--case-id")
    from_trace.add_argument("--input-selector")
    from_trace.add_argument("--expected-selector")
    from_trace.add_argument("--tag", action="append", default=[])
    from_trace.add_argument("--json", action="store_true", dest="as_json")
    return parser


def _print_failures(failures: Sequence[str]) -> None:
    for failure in failures:
        print(f"  - {failure}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "case-from-trace":
        try:
            case = load_trace_case(
                args.db,
                args.trace_id,
                case_id=args.case_id,
                input_selector=args.input_selector,
                expected_selector=args.expected_selector,
                tags=args.tag,
            )
        except (KeyError, OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.out:
            out_path = Path(args.out)
            existing = load_cases(out_path) if out_path.exists() else []
            merged = [item for item in existing if item.id != case.id]
            merged.append(case)
            save_cases(merged, out_path)
            if args.as_json:
                print(json.dumps(case.to_dict(), ensure_ascii=False, indent=2))
            else:
                print(f"wrote case {case.id!r} to {out_path} ({len(merged)} total)")
            return 0
        if args.as_json:
            print(json.dumps(case.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"case {case.id}: tags={list(case.tags)}")
            print(json.dumps(case.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command in ("gate", "show"):
        try:
            report = load_report(args.report)
        except (OSError, ValueError) as exc:
            print(f"error: cannot load report {args.report!r}: {exc}", file=sys.stderr)
            return 2
        if args.command == "show":
            if args.html:
                print(report.to_html())
            elif args.as_json:
                print(json.dumps(report.summary(), ensure_ascii=False, indent=2))
            else:
                summary = report.summary()
                print(
                    f"{report.name}: {summary['passed']}/{summary['total']} passed "
                    f"({summary['pass_rate']:.1%}), errors={summary['errors']}, "
                    f"avg={summary['avg_duration_ms']:.1f}ms"
                )
                for metric, score in summary["metrics"].items():
                    print(f"  {metric}: {score:.3f}")
            return 0
        try:
            min_scores = _parse_float_pairs(args.min_score, "--min-score")
            gate = Gate(
                min_pass_rate=args.min_pass_rate,
                min_scores=min_scores,
                max_errors=args.max_errors,
                max_avg_duration_ms=args.max_avg_duration_ms,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        result = check_gate(report, gate)
        if args.as_json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            status = "PASS" if result.passed else "FAIL"
            print(f"gate: {status}")
            _print_failures(result.failures)
            summary = result.summary
            print(
                f"  pass_rate={summary['pass_rate']:.3f} "
                f"({summary['passed']}/{summary['total']}), "
                f"errors={summary['errors']}, avg={summary['avg_duration_ms']:.1f}ms"
            )
        return 0 if result.passed else 1

    if args.command == "diff":
        try:
            max_metric_drops = _parse_float_pairs(
                args.max_metric_drop, "--max-metric-drop"
            )
            diff = compare_reports(args.baseline, args.current)
            baseline_gate = BaselineGate(
                max_regressions=args.max_regressions,
                max_pass_rate_drop=args.max_pass_rate_drop,
                max_metric_drops=max_metric_drops,
                fail_on_removed_cases=args.fail_on_removed,
            )
            diff_gate_result = baseline_gate.check(args.baseline, args.current)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.as_json:
            print(
                json.dumps(
                    {"diff": diff.to_dict(), "gate": diff_gate_result.to_dict()},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(diff.to_text())
            print(f"baseline gate: {'PASS' if diff_gate_result.passed else 'FAIL'}")
            _print_failures(diff_gate_result.failures)
        return 0 if diff_gate_result.passed else 1

    if args.command == "run":
        configs = list(args.configs)
        if args.jobs < 1:
            print("error: --jobs must be >= 1", file=sys.stderr)
            return 2
        if args.report and len(configs) > 1:
            print("error: --report override requires a single config", file=sys.stderr)
            return 2

        def run_one(config_path: str) -> tuple[EvalRunResult | None, str | None]:
            try:
                run_result = run_eval_config(config_path)
                if args.report:
                    run_result.report.save(args.report)
                    run_result.report_path = args.report
                return run_result, None
            except Exception as exc:  # noqa: BLE001 - config/import/user errors
                return None, f"{config_path}: {exc}"

        if args.jobs > 1 and len(configs) > 1:
            with ThreadPoolExecutor(max_workers=min(args.jobs, len(configs))) as pool:
                outcomes = list(pool.map(run_one, configs))
        else:
            outcomes = [run_one(config_path) for config_path in configs]

        errors = [error for result, error in outcomes if error is not None]
        if errors:
            for error in errors:
                print(f"error: {error}", file=sys.stderr)
            return 2
        results = [
            run_result for run_result, _error in outcomes if run_result is not None
        ]

        if args.as_json:
            payload: object = (
                results[0].to_dict()
                if len(results) == 1
                else [result.to_dict() for result in results]
            )
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            for index, run_result in enumerate(results):
                if len(results) > 1:
                    if index:
                        print()
                    print(f"== {configs[index]} ==")
                summary = run_result.report.summary()
                print(
                    f"{run_result.report.name}: {summary['passed']}/{summary['total']} "
                    f"passed ({summary['pass_rate']:.1%}), "
                    f"errors={summary['errors']}, "
                    f"avg={summary['avg_duration_ms']:.1f}ms"
                )
                for metric, score in summary["metrics"].items():
                    print(f"  {metric}: {score:.3f}")
                if run_result.gate_result is not None:
                    print(
                        f"gate: {'PASS' if run_result.gate_result.passed else 'FAIL'}"
                    )
                    _print_failures(run_result.gate_result.failures)
                if run_result.baseline_diff is not None:
                    print(run_result.baseline_diff.to_text())
                    if run_result.baseline_result is not None:
                        print(
                            "baseline gate: "
                            f"{'PASS' if run_result.baseline_result.passed else 'FAIL'}"
                        )
                        _print_failures(run_result.baseline_result.failures)
                print(f"overall: {'PASS' if run_result.passed else 'FAIL'}")
                if run_result.report_path:
                    print(f"report: {run_result.report_path}")
        return 0 if all(item.passed for item in results) else 1

    return 2  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
