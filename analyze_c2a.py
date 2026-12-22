"""Analyse the published C2A Bench runs (observeai/c2a-bench-runs).

Usage (from the owi-drift folder, venv on):
    python analyze_c2a.py                 # downloads redwood-inference (~50 MB) and analyses it
    python analyze_c2a.py --domain skyway-air
    python analyze_c2a.py --local PATH    # analyse an already-downloaded copy

Writes everything to c2a-analysis/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd

REPO = "observeai/c2a-bench-runs"
OUT = Path("c2a-analysis")
WANTED = ("run.json", "stage.json", "results.json")


def download(domain: str) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=False)  # public dataset; ignores any stale saved login
    names = [s.rfilename for s in api.dataset_info(REPO).siblings]
    files = [n for n in names if n == f"data/{domain}.jsonl" or (
        n.startswith(f"{domain}/") and n.rsplit("/", 1)[-1] in WANTED)]
    if not files:
        sys.exit(f"No files found for domain '{domain}'.")
    print(f"Downloading {len(files)} files...")
    paths = {}

    def get(name: str) -> None:
        paths[name] = hf_hub_download(REPO, name, repo_type="dataset", token=False)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(get, files))
    root = Path(next(iter(paths.values())))
    for _ in Path(files[0]).parts:
        root = root.parent
    return root


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows_of(data) -> list[dict]:
    """results.json is documented as one row per ticket; tolerate wrappers."""
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        for key in ("results", "tickets", "rows", "items"):
            if isinstance(data.get(key), list):
                return rows_of(data[key])
        return [v for v in data.values() if isinstance(v, dict)]
    return []


def pick(d: dict, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    return default


def text_of(value, limit: int = 220) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return re.sub(r"\s+", " ", text)[:limit]


def load_runs(root: Path, domain: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    leaderboard = {}
    jsonl = root / "data" / f"{domain}.jsonl"
    if jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                leaderboard[row["id"]] = row

    runs, tickets = [], []
    for run_dir in sorted((root / domain).glob("*")):
        if not (run_dir / "run.json").exists():
            continue
        run = load_json(run_dir / "run.json")
        board = leaderboard.get(run_dir.name) or leaderboard.get(run.get("id")) or {}
        meta = {**run, **board}
        builder = meta.get("builder") or {}
        label = (builder.get("model") if isinstance(builder, dict) else str(builder)) or run_dir.name
        if meta.get("architecture"):
            label = f"{label} | {meta['architecture']}"
        runs.append({"run": run_dir.name, "builder": label,
                     "harness": builder.get("agent") if isinstance(builder, dict) else None,
                     "cost_usd": meta.get("cost"), "score": meta.get("score")})
        for stage_dir in sorted((run_dir / "stages").glob("*"), key=lambda p: int(p.name)):
            path = stage_dir / "results.json"
            if not path.exists():
                continue
            for row in rows_of(load_json(path)):
                tickets.append({
                    "run": run_dir.name, "builder": label, "stage": int(stage_dir.name),
                    "ticket": str(pick(row, "id", "ticket_id", "ticket")),
                    "passed": bool(row.get("passed")),
                    "why": text_of(pick(row, "failures", "grading")),
                    "blame": text_of(pick(row, "blames", "sides"), 120),
                })
    return pd.DataFrame(runs), pd.DataFrame(tickets)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="redwood-inference")
    parser.add_argument("--local", type=Path, help="folder laid out like the dataset")
    args = parser.parse_args()
    root = args.local or download(args.domain)
    OUT.mkdir(exist_ok=True)
    runs, t = load_runs(root, args.domain)
    if t.empty:
        sys.exit("No graded tickets found. Send me the 'SCHEMA' lines below.")
    t = t.drop_duplicates(["run", "stage", "ticket"], keep="last")

    # 1. Leaderboard with cost per passed ticket
    board = t.groupby(["run", "builder"]).agg(passed=("passed", "sum"), graded=("passed", "size")).reset_index()
    board = board.merge(runs[["run", "harness", "cost_usd", "score"]], on="run", how="left")
    board["pass_rate_pct"] = (100 * board.passed / board.graded).round(1)
    board["usd_per_passed_ticket"] = (board.cost_usd / board.passed).round(3)
    board = board.sort_values("pass_rate_pct", ascending=False)
    board.to_csv(OUT / "leaderboard.csv", index=False)
    print("\n== 1. Builder cost vs passed tickets (builder cost only) ==")
    print(board[["builder", "harness", "pass_rate_pct", "cost_usd", "usd_per_passed_ticket"]].to_string(index=False))

    # 2. Pass rate per stage (where do builders break after a policy change?)
    stage = t.pivot_table(index="builder", columns="stage", values="passed", aggfunc="mean") * 100
    stage.round(1).to_csv(OUT / "pass_rate_by_stage.csv")
    print("\n== 2. Pass rate % by policy stage ==")
    print(stage.round(0).to_string())
    drops = stage.diff(axis=1).stack().sort_values().head(5)
    print("\nBiggest single-stage drops (builder, stage, change in points):")
    for (b, s), v in drops.items():
        print(f"  {b}  stage {s}: {v:+.0f}")

    # 3. Tickets that (nearly) every builder fails
    n_builders = t.groupby("stage").run.nunique()
    per = t.groupby(["stage", "ticket"]).agg(
        runs=("run", "nunique"), fails=("passed", lambda s: int((~s).sum()))).reset_index()
    per["fail_share"] = per.fails / per.runs
    first_why = (t[~t.passed].groupby(["stage", "ticket"]).why
                 .agg(lambda s: Counter(s).most_common(1)[0][0]).rename("most_common_failure"))
    per = per.merge(first_why, on=["stage", "ticket"], how="left")
    hard = per[per.fail_share >= 0.85].sort_values(["stage", "ticket"])
    hard.to_csv(OUT / "tickets_almost_everyone_fails.csv", index=False)
    print(f"\n== 3. Tickets failed by >=85% of runs: {len(hard)} of {len(per)} ==")
    print(hard.groupby("stage").size().to_string())
    for _, r in hard.head(8).iterrows():
        print(f"  stage {r.stage} ticket {r.ticket}: {int(r.fails)}/{int(r.runs)} fail | {r.most_common_failure}")

    # 4. Do ticket ids repeat across stages? (decides whether regressions can be tracked)
    ids = t.groupby("ticket").stage.nunique()
    print(f"\n== 4. Ticket ids appearing in more than one stage: {(ids > 1).sum()} of {len(ids)} ==")
    reg = []
    if (ids > 1).any():
        wide = t.pivot_table(index=["builder", "ticket"], columns="stage", values="passed", aggfunc="last")
        for a, b in zip(wide.columns[:-1], wide.columns[1:]):
            both = wide[[a, b]].dropna()
            lost = both[(both[a] == True) & (both[b] == False)]
            reg.append({"from_stage": a, "to_stage": b, "tickets_tracked": len(both), "pass_then_fail": len(lost)})
        pd.DataFrame(reg).to_csv(OUT / "regressions.csv", index=False)
        print(pd.DataFrame(reg).to_string(index=False))

    # 5. Chart
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 0.6 * len(stage) + 2))
        im = ax.imshow(stage.values, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(stage.shape[1]), [f"stage {c}" for c in stage.columns])
        ax.set_yticks(range(stage.shape[0]), stage.index)
        for i in range(stage.shape[0]):
            for j in range(stage.shape[1]):
                ax.text(j, i, f"{stage.values[i, j]:.0f}", ha="center", va="center", fontsize=9)
        fig.colorbar(im, label="% tickets passed")
        ax.set_title(f"C2A {args.domain}: pass rate by builder and policy stage")
        fig.tight_layout()
        fig.savefig(OUT / "stage_heatmap.png", dpi=160)
    except ImportError:
        print("\n(matplotlib not installed, skipped chart)")

    # 6. Schema, so any field I guessed wrong is visible
    sample = next((p for p in (root / args.domain).glob("*/stages/0/results.json")), None)
    if sample:
        rows = rows_of(load_json(sample))
        print("\nSCHEMA results.json row keys:", sorted(rows[0].keys()) if rows else "none")
        print("SCHEMA first failure text:", text_of(next((pick(r, 'failures', 'grading') for r in rows if not r.get('passed')), None), 400))
    print(f"\nFiles written to {OUT.resolve()}")


if __name__ == "__main__":
    main()