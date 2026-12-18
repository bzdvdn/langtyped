"""Self-contained HTML rendering for eval reports."""

from __future__ import annotations

import html as html_module
import json
from typing import TYPE_CHECKING, Any

from ..tracing.serialize import to_jsonable

if TYPE_CHECKING:
    from .report import EvalReport


def render_report_html(report: EvalReport) -> str:
    """Render a self-contained HTML report (summary, metrics, case table)."""

    def esc(value: Any) -> str:
        return html_module.escape(str(value), quote=True)

    summary = report.summary()
    metric_rows = "".join(
        f"<tr><td>{esc(name)}</td><td class='num'>{score:.3f}</td></tr>"
        for name, score in summary["metrics"].items()
    )
    if not metric_rows:
        metric_rows = "<tr><td colspan='2' class='muted'>no metrics</td></tr>"

    case_rows: list[str] = []
    for case in report.cases:
        status = "PASS" if case.passed else "FAIL"
        badge_cls = "pass" if case.passed else "fail"
        metric_text = (
            ", ".join(
                f"{esc(name)}={result.score:.2f}"
                for name, result in case.metrics.items()
            )
            or "—"
        )
        output_text = json.dumps(
            to_jsonable(case.output),
            ensure_ascii=False,
            default=str,
        )
        if len(output_text) > 2000:
            output_text = output_text[:2000] + "…"
        error_html = f"<pre class='error'>{esc(case.error)}</pre>" if case.error else ""
        trace_html = (
            f"<span class='muted'>{esc(case.trace_id)}</span>" if case.trace_id else "—"
        )
        case_rows.append(
            "<tr>"
            f"<td>{esc(case.case_id)}</td>"
            f"<td><span class='badge {badge_cls}'>{status}</span></td>"
            f"<td>{metric_text}</td>"
            f"<td class='num'>{case.duration_ms:.1f} ms</td>"
            f"<td>{trace_html}</td>"
            f"<td><pre class='output'>{esc(output_text)}</pre>"
            f"{error_html}</td>"
            "</tr>"
        )
    cases_html = "\n".join(case_rows) or (
        "<tr><td colspan='6' class='muted'>no cases</td></tr>"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>fast_assistant eval — {esc(report.name)}</title>
<style>
:root {{ color-scheme: light dark; --bg:#0f172a; --panel:#1e293b; --border:#334155;
  --muted:#94a3b8; --ok:#16a34a; --err:#dc2626; --text:#e2e8f0; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 24px; font: 14px/1.45 ui-sans-serif, system-ui, sans-serif;
  background: var(--bg); color: var(--text); }}
h1 {{ font-size: 20px; margin: 0 0 6px; }}
.muted {{ color: var(--muted); }}
.cards {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 16px 0; }}
.card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
  padding: 10px 14px; min-width: 130px; }}
.card .k {{ font-size: 11px; text-transform: uppercase; color: var(--muted); }}
.card .v {{ font-size: 20px; font-weight: 700; margin-top: 2px; }}
table {{ width: 100%; border-collapse: collapse; margin: 10px 0 20px; }}
th, td {{ border-bottom: 1px solid var(--border); padding: 8px; text-align: left;
  vertical-align: top; }}
th {{ color: var(--muted); font-size: 12px; text-transform: uppercase; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.badge {{ display: inline-block; border-radius: 999px; padding: 1px 8px; font-size: 11px;
  font-weight: 700; }}
.badge.pass {{ background: var(--ok); color: white; }}
.badge.fail {{ background: var(--err); color: white; }}
pre {{ margin: 0 0 6px; padding: 8px; background: #0b1220; border: 1px solid var(--border);
  border-radius: 6px; font-size: 12px; overflow: auto; max-height: 220px;
  white-space: pre-wrap; word-break: break-word; }}
pre.error {{ border-color: #7f1d1d; color: #fecaca; }}
pre.output {{ max-height: 120px; }}
.scroll {{ overflow-x: auto; }}
</style>
</head>
<body>
<h1>fast_assistant eval — {esc(report.name)}</h1>
<div class="muted">pass rate {summary["pass_rate"]:.1%} · avg {summary["avg_duration_ms"]:.1f} ms</div>
<div class="cards">
  <div class="card"><div class="k">Total</div><div class="v">{summary["total"]}</div></div>
  <div class="card"><div class="k">Passed</div><div class="v">{summary["passed"]}</div></div>
  <div class="card"><div class="k">Failed</div><div class="v">{summary["failed"]}</div></div>
  <div class="card"><div class="k">Errors</div><div class="v">{summary["errors"]}</div></div>
  <div class="card"><div class="k">Pass rate</div><div class="v">{summary["pass_rate"]:.1%}</div></div>
</div>
<h2>Metrics</h2>
<table><thead><tr><th>Metric</th><th class="num">Score</th></tr></thead>
<tbody>{metric_rows}</tbody></table>
<h2>Cases</h2>
<div class="scroll">
<table>
<thead><tr><th>Case</th><th>Status</th><th>Metrics</th><th class="num">Duration</th>
<th>Trace</th><th>Output / Error</th></tr></thead>
<tbody>
{cases_html}
</tbody>
</table>
</div>
</body>
</html>
"""


__all__ = ["render_report_html"]
