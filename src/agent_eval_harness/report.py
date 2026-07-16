"""Static HTML report export: one self-contained file, no JS dependencies."""

from __future__ import annotations

import html
import json

from agent_eval_harness.artifacts import CaseResult, RunArtifact

_CSS = """
:root { --bg:#0e1116; --panel:#161b24; --panel2:#1c2230; --border:#29303d;
  --text:#dbe2ee; --muted:#8b94a7; --green:#3fca7b; --red:#ef5f72;
  --mono:Consolas,Menlo,monospace; }
* { box-sizing:border-box; }
body { margin:0; padding:32px; background:var(--bg); color:var(--text);
  font:14px/1.5 -apple-system,"Segoe UI",Roboto,Arial,sans-serif; }
.wrap { max-width:1100px; margin:0 auto; }
h1 { font-size:20px; } h1 .mono { font-size:16px; }
h2 { font-size:13px; color:var(--muted); text-transform:uppercase;
  letter-spacing:.8px; margin:28px 0 10px; }
.mono { font-family:var(--mono); font-size:12.5px; }
.muted { color:var(--muted); }
.cards { display:flex; flex-wrap:wrap; gap:12px; margin:16px 0; }
.card { background:var(--panel); border:1px solid var(--border);
  border-radius:10px; padding:12px 18px; min-width:140px; }
.card .label { font-size:11px; color:var(--muted); text-transform:uppercase; }
.card .value { font-size:20px; font-weight:650; margin-top:2px; }
.pass { color:var(--green); } .fail { color:var(--red); }
.badge { display:inline-block; padding:1px 9px; border-radius:999px;
  font-size:11px; font-weight:700; }
.badge.pass { background:rgba(63,202,123,.14); }
.badge.fail { background:rgba(239,95,114,.14); }
table { width:100%; border-collapse:collapse; background:var(--panel);
  border-radius:10px; overflow:hidden; }
th,td { text-align:left; padding:8px 12px; border-bottom:1px solid var(--border); }
th { font-size:11px; color:var(--muted); text-transform:uppercase;
  background:var(--panel2); }
td.num { text-align:right; font-family:var(--mono); font-size:12px; }
details { background:var(--panel); border:1px solid var(--border);
  border-radius:10px; margin:10px 0; }
details summary { cursor:pointer; padding:10px 14px; font-family:var(--mono);
  font-weight:650; }
details .body { padding:0 14px 12px; }
pre { margin:6px 0; padding:8px 12px; background:var(--bg);
  border:1px solid var(--border); border-radius:6px; white-space:pre-wrap;
  word-break:break-word; font-family:var(--mono); font-size:12.5px; }
.tool { border-left:3px solid #5b9dff; }
.verdict { margin:6px 0; padding:8px 12px; background:var(--bg);
  border:1px solid var(--border); border-radius:6px; }
.verdict .name { font-family:var(--mono); font-weight:650; }
.verdict .why { color:var(--muted); font-size:13px; }
"""


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _case_section(result: CaseResult) -> str:
    case, trajectory = result.case, result.trajectory
    status = "pass" if result.passed else "fail"
    parts = [
        f'<details {"" if result.passed else "open"}>',
        f'<summary>{_esc(case.id)} '
        f'<span class="badge {status}">{"PASS" if result.passed else "FAIL"}</span> '
        f'<span class="muted">{trajectory.num_steps} steps · '
        f"{trajectory.total_duration_ms:.1f} ms · "
        f'tags: {_esc(", ".join(case.tags) or "-")}</span></summary>',
        '<div class="body">',
        f"<pre><b>input</b>\n{_esc(case.input)}</pre>",
        f"<pre><b>expected behavior</b>\n{_esc(case.expected_behavior)}</pre>",
    ]
    if trajectory.error:
        parts.append(f'<pre class="fail">run error: {_esc(trajectory.error)}</pre>')
    for step in trajectory.steps:
        lines = [f"#{step.index + 1} {_esc(step.node)} · {step.duration_ms:.1f} ms"]
        for message in step.messages:
            if message.content:
                lines.append(f"[{_esc(message.role)}] {_esc(message.content)}")
        parts.append(f"<pre>{'<br>'.join(lines)}</pre>")
        for call in step.tool_calls:
            result_line = (
                f"\n→ {_esc(call.result)}" if call.result is not None else ""
            )
            error_line = f"\nerror: {_esc(call.error)}" if call.error else ""
            parts.append(
                f'<pre class="tool">{_esc(call.name)}'
                f"({_esc(json.dumps(call.args))}){result_line}{error_line}</pre>"
            )
    parts.append(f"<pre><b>final answer</b>\n{_esc(trajectory.final_answer)}</pre>")
    for score in result.scores:
        verdict_status = "pass" if score.passed else "fail"
        gating = "" if score.gating else ' <span class="muted">(non-gating)</span>'
        parts.append(
            f'<div class="verdict"><span class="name">{_esc(score.scorer)}</span> '
            f'<span class="badge {verdict_status}">'
            f'{"PASS" if score.passed else "FAIL"}</span> '
            f'<span class="mono">{score.score:.2f}</span>{gating}'
            f'<div class="why">{_esc(score.reasoning)}</div></div>'
        )
    parts.append("</div></details>")
    return "\n".join(parts)


def render_report(artifact: RunArtifact) -> str:
    """Render a run artifact as one self-contained HTML page."""
    agg = artifact.aggregates
    status = "pass" if agg.pass_rate == 1.0 else "fail"
    scorer_rows = "\n".join(
        f"<tr><td class='mono'>{_esc(name)}</td>"
        f"<td class='num'>{avg:.3f}</td>"
        f"<td class='num'>{agg.scorer_pass_rates.get(name, 0):.0%}</td></tr>"
        for name, avg in agg.scorer_averages.items()
    )
    cases_html = "\n".join(_case_section(c) for c in artifact.cases)
    tokens = (
        f"<div class='card'><div class='label'>tokens in / out</div>"
        f"<div class='value'>{agg.total_input_tokens} / {agg.total_output_tokens}"
        f"</div></div>"
        if agg.total_input_tokens is not None
        else ""
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>eval report · {_esc(artifact.run_id)}</title>
<style>{_CSS}</style></head>
<body><div class="wrap">
<h1>agent-eval-harness report <span class="mono muted">{_esc(artifact.run_id)}</span></h1>
<p class="muted">created {_esc(artifact.created_at)} ·
target <span class="mono">{_esc(artifact.target)}</span> ·
dataset <span class="mono">{_esc(artifact.dataset_path)}</span> ·
judge {_esc(artifact.judge)} · harness v{_esc(artifact.harness_version)}</p>
<div class="cards">
<div class="card"><div class="label">pass rate</div>
<div class="value {status}">{agg.pass_rate:.0%}</div></div>
<div class="card"><div class="label">cases</div>
<div class="value">{agg.passed_cases}/{agg.total_cases}</div></div>
<div class="card"><div class="label">avg latency</div>
<div class="value">{agg.avg_latency_ms:.1f} ms</div></div>
<div class="card"><div class="label">avg steps</div>
<div class="value">{agg.avg_steps:.1f}</div></div>
{tokens}
</div>
<h2>Scorer averages</h2>
<table><thead><tr><th>scorer</th><th>avg score</th><th>pass rate</th></tr></thead>
<tbody>{scorer_rows}</tbody></table>
<h2>Cases (failures expanded)</h2>
{cases_html}
</div></body></html>
"""
