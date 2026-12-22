"""Command-line entry point."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from owi_drift import report
from owi_drift.client import Endpoint, OpenRouterClient
from owi_drift.graders import grade
from owi_drift.tasks import TASKS, Task

DEFAULT_MODEL = "meta-llama/llama-3.3-70b-instruct"
FREE_PREFERENCE = ["google/gemma-4-31b-it:free", "openrouter/free"]
console = Console()


class CliError(Exception):
    pass


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="owi-drift", description="Provider and quantization drift auditor")
    p.add_argument("--model", help=f"OpenRouter model id (default: {DEFAULT_MODEL})")
    p.add_argument("--providers", nargs="+", default=[], metavar="TAG",
                   help="endpoint tags or provider names, space or comma separated")
    p.add_argument("--list-providers", action="store_true", help="show endpoints and exit (free)")
    p.add_argument("--dry-run", action="store_true", help="run the whole pipeline on a :free model")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--concurrency", type=positive_int, default=4)
    p.add_argument("--repeat", type=positive_int, default=1, help="runs per task")
    p.add_argument("--max-cost", type=float, default=1.0,
                   help="stop starting requests after this many USD (default 1.0)")
    p.add_argument("--update-readme", type=Path, help="write the live table into this README")
    args = p.parse_args(argv)
    args.providers = [x.strip() for item in args.providers for x in item.split(",") if x.strip()]
    return args


def resolve_provider(name: str, endpoints: list[Endpoint]) -> tuple[dict, list[str]]:
    """Turn a user-supplied name into a pinned provider spec, or raise."""
    wanted = name.casefold()
    active = [e for e in endpoints if e.active]
    matches = [e for e in active if e.tag.casefold() == wanted] or [
        e for e in active
        if wanted in (e.provider_name.casefold(), e.tag.split("/")[0].casefold())]
    tags = ", ".join(sorted(e.tag for e in active)) or "none"
    if not matches:
        raise CliError(f"'{name}' has no active endpoint for this model. Active tags: {tags}")
    if len(matches) > 1:
        raise CliError(f"'{name}' matches several endpoints. Use one exact tag from: {tags}")
    chosen = matches[0]
    route: dict = {"order": [chosen.tag], "allow_fallbacks": False}
    warnings = []
    # A base slug such as "deepinfra" also matches "deepinfra/turbo".
    siblings = [e for e in active if e != chosen and "/" not in chosen.tag
                and e.tag.split("/")[0] == chosen.tag]
    if siblings:
        if chosen.quantization != "unknown" and all(
                e.quantization != chosen.quantization for e in siblings):
            route["quantizations"] = [chosen.quantization]
        else:
            warnings.append(f"{chosen.tag}: the slug also matches other endpoints, so the exact "
                            "variant served is not guaranteed.")
    params = chosen.supported_parameters
    if params and "seed" not in params:
        warnings.append(f"{chosen.tag}: does not advertise 'seed' support.")
    spec = {"label": chosen.tag, "provider_name": chosen.provider_name,
            "quantization": chosen.quantization, "route": route}
    return spec, warnings


async def pick_free_model(client: OpenRouterClient, requested: str | None) -> str:
    if requested:
        if not (requested.endswith(":free") or requested == "openrouter/free"):
            raise CliError("--dry-run only accepts a ':free' model or openrouter/free")
        return requested
    available = {m["id"] for m in await client.list_models()}
    for model in [*FREE_PREFERENCE, *sorted(m for m in available if m.endswith(":free"))]:
        if model in available:
            return model
    raise CliError("no free model is currently listed; pass one with --model")


def show_endpoints(model: str, endpoints: list[Endpoint]) -> None:
    table = Table(title=f"Endpoints for {model}")
    for column in ("Tag (use with --providers)", "Provider", "Quantization", "Status"):
        table.add_column(column)
    for e in endpoints:
        table.add_row(escape(e.tag), escape(e.provider_name), e.quantization,
                      "active" if e.active else f"degraded ({e.status})")
    console.print(table)


async def run_benchmark(client: OpenRouterClient, model: str, providers: list[dict],
                        tasks: list[Task], repeat: int, concurrency: int,
                        max_cost: float) -> list[dict]:
    spent = 0.0
    gate = asyncio.Semaphore(concurrency)

    async def one(task: Task, provider: dict, rep: int) -> dict:
        nonlocal spent
        record = {"task_id": task.id, "category": task.category, "provider": provider["label"],
                  "repeat": rep, "passed": False, "schema_ok": False, "api_error": True,
                  "reason": "skipped: --max-cost reached", "ttft_ms": None, "latency_s": None,
                  "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": None,
                  "finish_reason": None, "served_by": None, "attempts": 0, "response": ""}
        async with gate:
            if spent >= max_cost:
                record["cost_usd"] = 0.0
                return record
            result = await client.complete(model, task.messages, provider["route"])
            spent += result.cost_usd or 0.0
        record.update(
            ttft_ms=result.ttft_ms, latency_s=result.latency_s, cost_usd=result.cost_usd,
            prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
            finish_reason=result.finish_reason, served_by=result.served_by,
            attempts=result.attempts, response=result.text)
        if result.error or result.finish_reason == "error":
            record["reason"] = result.error or "provider_error"
            return record
        verdict = await asyncio.to_thread(grade, task, result.text)
        truncated = "truncated (max_tokens): " if result.finish_reason == "length" else ""
        record.update(
            api_error=False, passed=verdict.passed,
            reason="" if verdict.passed else truncated + verdict.reason,
            schema_ok=task.category == "tool"
            and not verdict.reason.startswith(("invalid_json", "schema", "empty")))
        return record

    # Interleave providers so each sees similar conditions.
    jobs = [one(t, p, r) for r in range(1, repeat + 1) for t in tasks for p in providers]
    records = []
    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(),
                  TimeElapsedColumn(), console=console) as progress:
        bar = progress.add_task("Benchmarking", total=len(jobs))
        for finished in asyncio.as_completed(jobs):
            records.append(await finished)
            progress.advance(bar)
    order = {t.id: i for i, t in enumerate(tasks)}
    records.sort(key=lambda r: (r["provider"], order[r["task_id"]], r["repeat"]))
    return records


def print_summary(rows: list[dict]) -> None:
    # Two narrow tables stay readable in an 80-column terminal.
    for title, columns in (("Quality", [0, 2, 3, 4, 5, 6, 12]), ("Speed and cost", [0, 7, 8, 9, 10, 11])):
        table = Table(title=title)
        for i in columns:
            table.add_column(report.HEADERS[i])
        for row in rows:
            values = report.cells(row)
            table.add_row(*(escape(values[i]) for i in columns))
        console.print(table)


async def run(args: argparse.Namespace, api_key: str,
              transport: httpx.AsyncBaseTransport | None = None) -> int:
    concurrency = 1 if args.dry_run else args.concurrency
    interval = 3.2 if args.dry_run and transport is None else 0.0
    async with OpenRouterClient(api_key, concurrency, transport, min_interval=interval) as client:
        warnings: list[str] = []
        if args.dry_run and not args.list_providers:
            model = await pick_free_model(client, args.model)
            providers = [{"label": "free-router", "provider_name": "", "quantization": "mixed",
                          "route": {"allow_fallbacks": True}}]
        else:
            model = args.model or DEFAULT_MODEL
            endpoints = await client.list_endpoints(model)
            show_endpoints(model, endpoints)
            if args.list_providers:
                return 0
            if not args.providers:
                raise CliError("choose endpoints with --providers TAG [TAG ...]")
            providers = []
            for name in args.providers:
                spec, notes = resolve_provider(name, endpoints)
                if spec["label"] not in [p["label"] for p in providers]:
                    providers.append(spec)
                    warnings += notes

        console.print(f"{len(TASKS) * len(providers) * args.repeat} requests to "
                      f"[bold]{escape(model)}[/bold]{' (dry run)' if args.dry_run else ''}")
        records = await run_benchmark(client, model, providers, TASKS, args.repeat,
                                      concurrency, args.max_cost)

    if not args.dry_run:
        for p in providers:
            others = {r["served_by"] for r in records
                      if r["provider"] == p["label"] and r["served_by"]
                      and r["served_by"].casefold() != p["provider_name"].casefold()}
            if others:
                warnings.append(f"{p['label']}: responses reported provider {sorted(others)}. "
                                "Check routing before trusting this row.")
    meta = {"model": model, "dry_run": args.dry_run, "repeat": args.repeat, "warnings": warnings,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "providers": [{k: v for k, v in p.items()} for p in providers]}
    rows = report.summarise(records, providers, model)
    output = args.output_dir or Path("results-dry-run" if args.dry_run else "results")
    report.write_reports(output, meta, rows, records, args.update_readme)
    print_summary(rows)
    for warning in warnings:
        console.print(f"[yellow]{escape(warning)}[/yellow]")
    console.print(f"Wrote results.json, REPORT.md and index.html to {escape(str(output.resolve()))}")
    if all(r["api_error"] for r in records):
        console.print(f"[red]No request succeeded. First error: {escape(records[0]['reason'])}[/red]")
        return 1
    return 0


def main() -> None:
    args = parse_args()
    load_dotenv(find_dotenv(usecwd=True))
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        console.print("[red]OPENROUTER_API_KEY is not set. Copy .env.example to .env and add it.[/red]")
        sys.exit(2)
    try:
        sys.exit(asyncio.run(run(args, api_key)))
    except CliError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        sys.exit(2)
    except httpx.HTTPError as exc:
        console.print(f"[red]OpenRouter request failed: {escape(str(exc))}[/red]")
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
