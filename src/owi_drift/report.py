"""Aggregate records and write results.json, REPORT.md and index.html."""
from __future__ import annotations

import html
import json
from pathlib import Path
from statistics import median

CATEGORIES = ("tool", "diff", "constraint")
HEADERS = ["Provider", "Quant", "Pass", "Tool schema", "Tool exact", "Valid diff", "Constraint",
           "TTFT ms", "Latency s", "Cost $", "True $/pass", "Failure penalty", "API errors"]
START, END = "<!-- owi:start -->", "<!-- owi:end -->"


def _rate(rows: list[dict], key: str = "passed") -> float | None:
    return round(100 * sum(r[key] for r in rows) / len(rows), 1) if rows else None


def _median(values: list[float]) -> float | None:
    return median(values) if values else None


def summarise(records: list[dict], providers: list[dict], model: str) -> list[dict]:
    """One row per provider. API errors are excluded from pass rates."""
    rows = []
    for provider in providers:
        mine = [r for r in records if r["provider"] == provider["label"]]
        graded = [r for r in mine if not r["api_error"]]
        passed = sum(r["passed"] for r in graded)
        costs = [r["cost_usd"] for r in mine if r["cost_usd"] is not None]
        total = sum(costs) if costs else None
        tools = [r for r in graded if r["category"] == "tool"]
        rows.append({
            "model": model,
            "provider": provider["label"],
            "quantization": provider["quantization"],
            "tasks_total": len(mine),
            "tasks_graded": len(graded),
            "tasks_passed": passed,
            "pass_rate": _rate(graded),
            "tool_schema_pass": _rate(tools, "schema_ok"),
            **{f"{c}_pass": _rate([r for r in graded if r["category"] == c]) for c in CATEGORIES},
            "median_ttft_ms": _median([r["ttft_ms"] for r in graded if r["ttft_ms"] is not None]),
            "median_latency_s": _median([r["latency_s"] for r in graded if r["latency_s"] is not None]),
            "raw_cost_usd": total,
            "cost_incomplete": any(r["cost_usd"] is None for r in mine),
            "true_cost_per_pass_usd": total / passed if total is not None and passed else None,
            # true cost per pass versus cost per attempt
            "failure_cost_penalty_pct": round(100 * (len(graded) / passed - 1), 1) if passed else None,
            "api_errors": len(mine) - len(graded),
            "served_by": sorted({r["served_by"] for r in mine if r["served_by"]}),
            "failures": [{"task_id": r["task_id"], "repeat": r["repeat"], "reason": r["reason"],
                          "kind": "api" if r["api_error"] else "model"}
                         for r in mine if not r["passed"]],
        })
    return rows


def _fmt(value: float | None, spec: str, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:{spec}}{suffix}"


def cells(row: dict) -> list[str]:
    flag = "*" if row["cost_incomplete"] else ""
    return [
        row["provider"], row["quantization"],
        _fmt(row["pass_rate"], ".1f", "%"), _fmt(row["tool_schema_pass"], ".1f", "%"),
        _fmt(row["tool_pass"], ".1f", "%"), _fmt(row["diff_pass"], ".1f", "%"),
        _fmt(row["constraint_pass"], ".1f", "%"),
        _fmt(row["median_ttft_ms"], ".0f"), _fmt(row["median_latency_s"], ".2f"),
        _fmt(row["raw_cost_usd"], ".6f") + flag, _fmt(row["true_cost_per_pass_usd"], ".6f") + flag,
        _fmt(row["failure_cost_penalty_pct"], "+.1f", "%"), str(row["api_errors"]),
    ]


def markdown_table(rows: list[dict]) -> str:
    def line(values: list[str]) -> str:
        return "| " + " | ".join(v.replace("|", "\\|") for v in values) + " |"

    return "\n".join([line(HEADERS), line(["---"] * len(HEADERS)), *(line(cells(r)) for r in rows)])


def _notes(meta: dict) -> str:
    notes = [f"Model `{meta['model']}`, {meta['timestamp']}, temperature 0, seed 42, "
             f"max_tokens 4096, {meta['repeat']} run(s) per task."]
    if meta["dry_run"]:
        notes.append("DRY RUN on a free model with fallbacks enabled: this checks the pipeline "
                     "and says nothing about provider drift.")
    notes += meta["warnings"]
    notes.append("\\* cost is incomplete (a request returned no usage). API errors are excluded "
                 "from pass rates.")
    return "\n\n".join(notes)


CSS = """
:root{color-scheme:dark;--bg:#111a2e;--panel:#18233b;--line:#2b3957;--ink:#e8edf7;--dim:#9aa8c4;
--pass:#62c2a8;--fail:#e56b7f;--none:#55627e;--warn:#e8b65a}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:40px 20px}
h1{font-size:clamp(28px,4vw,44px);line-height:1.1;margin:0 0 8px;font-stretch:condensed}
h2{font-size:20px;margin:40px 0 12px}p{color:var(--dim);max-width:75ch}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:9px 12px;text-align:right;white-space:nowrap;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:500}th:first-child,td:first-child{text-align:left}
.matrix td{padding:3px;text-align:center}.matrix th{padding:4px}.matrix td:first-child,.matrix th:first-child{text-align:left}
.cell{display:block;min-width:30px;height:30px;line-height:30px;border-radius:3px;color:#0c1220;
font-weight:700}.p{background:var(--pass)}.f{background:var(--fail)}.x{background:var(--none)}
.m{background:var(--warn)}.warn{border-left:3px solid var(--warn);padding-left:12px;color:var(--ink)}
details{background:var(--panel);padding:10px 14px;margin:8px 0;border-radius:6px}
summary{cursor:pointer}code{overflow-wrap:anywhere}li{margin:6px 0}
"""


def render_html(meta: dict, rows: list[dict], records: list[dict]) -> str:
    esc = html.escape
    table = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in cells(r)) + "</tr>" for r in rows)
    task_ids = list(dict.fromkeys(r["task_id"] for r in records))
    head = "".join(
        f'<th title="{esc(t)}">{esc(t[0].upper() + t.rsplit("_", 1)[1])}</th>' for t in task_ids)
    matrix = ""
    for row in rows:
        matrix += f"<tr><td>{esc(row['provider'])}</td>"
        for task_id in task_ids:
            runs = [r for r in records if r["provider"] == row["provider"] and r["task_id"] == task_id]
            graded = [r for r in runs if not r["api_error"]]
            passed = sum(r["passed"] for r in graded)
            if not graded:
                css, mark = "x", "?"
            elif passed == len(graded):
                css, mark = "p", "✓"
            elif passed == 0:
                css, mark = "f", "✕"
            else:
                css, mark = "m", f"{passed}/{len(graded)}"
            matrix += (f'<td><span class="cell {css}" role="img" aria-label="{esc(task_id)}: '
                       f'{passed} of {len(graded)} passed">{mark}</span></td>')
        matrix += "</tr>"
    failures = ""
    for row in rows:
        items = "".join(f"<li><b>{esc(f['task_id'])}</b> <code>{esc(f['reason'])}</code></li>"
                        for f in row["failures"]) or "<li>No failures.</li>"
        failures += (f"<details><summary>{esc(row['provider'])}: {len(row['failures'])} failed"
                     f"</summary><ul>{items}</ul></details>")
    banner = ""
    if meta["dry_run"]:
        banner = '<p class="warn">Dry run on a free model. These numbers only verify the pipeline.</p>'
    warnings = "".join(f'<p class="warn">{esc(w)}</p>' for w in meta["warnings"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>owi-drift: {esc(meta['model'])}</title><style>{CSS}</style></head><body><main>
<h1>Same weights, different answers?</h1>
<p>{esc(meta['model'])}, run {esc(meta['timestamp'])}. Temperature 0, seed 42, max 4096 tokens,
{meta['repeat']} run(s) per task.</p>{banner}{warnings}
<h2>Task by task</h2>
<p>T is tool calling, D is diff patching, C is constraint retention. Columns where providers differ
are where to look. ? means no answer was graded.</p>
<div class="scroll"><table class="matrix"><tr><th>Provider</th>{head}</tr>{matrix}</table></div>
<h2>Summary</h2>
<div class="scroll"><table><tr>{''.join(f'<th>{esc(h)}</th>' for h in HEADERS)}</tr>{table}</table></div>
<p>Failure penalty is how much more each passing task cost than each attempt. * means some cost data
is missing. One run of 15 tasks is a small sample: one task moves the pass rate by 6.7 points.</p>
<h2>Why tasks failed</h2>{failures}
</main></body></html>
"""


def write_reports(output_dir: Path, meta: dict, rows: list[dict], records: list[dict],
                  readme: Path | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps({"meta": meta, "summary": rows, "records": records}, indent=2), encoding="utf-8")
    table = markdown_table(rows)
    (output_dir / "REPORT.md").write_text(
        f"# owi-drift report\n\n{table}\n\n{_notes(meta)}\n", encoding="utf-8")
    (output_dir / "index.html").write_text(render_html(meta, rows, records), encoding="utf-8")
    if readme and not meta["dry_run"] and readme.exists():
        text = readme.read_text(encoding="utf-8")
        if START in text and END in text:
            before, rest = text.split(START, 1)
            after = rest.split(END, 1)[1]
            readme.write_text(f"{before}{START}\n{table}\n\n{_notes(meta)}\n{END}{after}",
                              encoding="utf-8")
