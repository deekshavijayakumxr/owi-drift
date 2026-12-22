"""Part 3: handoff tickets + true regressions. Reuses the cached download."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import analyze_c2a as base
import analyze_c2a_2 as p2

DOMAIN = "redwood-inference"
OUT = base.OUT


def calls_view(r: dict) -> str:
    """Best-effort compact view of what the agent did (field layout not documented)."""
    runs = r.get("runs")
    if not isinstance(runs, list) or not runs or not isinstance(runs[0], dict):
        return "(no runs field)"
    first = runs[0]
    keys = sorted(first.keys())
    found = []
    for k, v in first.items():
        if "call" in k.lower() or "write" in k.lower() or "lookup" in k.lower():
            found.append(f"{k}={base.text_of(v, 500)}")
    return f"run keys {keys}\n   " + "\n   ".join(found[:3])


def main() -> None:
    root = base.download(DOMAIN) if len(sys.argv) < 2 else Path(sys.argv[1])
    data = p2.load_rows(root)
    short = lambda s: s.split("/")[-1]

    print("\n== F. Handoff tickets: who passes? ==")
    hand = [(short(lb), st, r) for lb, st, r, _, _ in data if r.get("category") == "handoff"]
    tab = pd.DataFrame([{"builder": b, "stage": s, "ticket": r["id"], "passed": bool(r.get("passed"))}
                        for b, s, r in hand])
    print(tab.pivot_table(index="ticket", columns="builder", values="passed", aggfunc="last").to_string())

    print("\n== G. What the agent actually did on handoff-01 ==")
    shown = 0
    for b, s, r in hand:
        if r.get("id") == "handoff-01" and shown < 2:
            print(f"-- {b} stage {s} passed={r.get('passed')}")
            for i in p2.failure_items(r)[:2]:
                print("   failure:", base.text_of(i.get("line"), 260), "| kind:", i.get("kind"), "| note:", base.text_of(i.get("note"), 160))
            print("  ", calls_view(r))
            shown += 1

    print("\n== H. Pass rate by ticket type, stages 1-5 ==")
    rows = [{"builder": short(lb), "stage": st, "ticket": str(r.get("id")),
             "category": r.get("category"), "passed": bool(r.get("passed"))}
            for lb, st, r, _, _ in data]
    d = pd.DataFrame(rows)
    sub = d[(d.stage >= 1) & d.category.isin(["new-rule", "changed-rule", "unchanged"])]
    t = sub.pivot_table(index="builder", columns="category", values="passed", aggfunc="mean") * 100
    t["all"] = sub.groupby("builder").passed.mean() * 100
    print(t.round(1).to_string())
    print("pooled:", (sub.groupby("category").passed.mean() * 100).round(1).to_dict())

    print("\n== I. Regressions on tickets whose rule did NOT change ==")
    wide = d.pivot_table(index=["builder", "ticket"], columns="stage", values="passed", aggfunc="last")
    cat = d.pivot_table(index=["builder", "ticket"], columns="stage", values="category", aggfunc="last")
    out = []
    for b in sorted(d.builder.unique()):
        elig = broke = failed_before = recovered = 0
        for (bb, tk) in wide.index[wide.index.get_level_values(0) == b]:
            for s in range(0, 5):
                if pd.isna(wide.loc[(bb, tk)].get(s)) or pd.isna(wide.loc[(bb, tk)].get(s + 1)):
                    continue
                if cat.loc[(bb, tk)].get(s + 1) != "unchanged":
                    continue
                before, after = bool(wide.loc[(bb, tk)][s]), bool(wide.loc[(bb, tk)][s + 1])
                if before:
                    elig += 1
                    broke += (not after)
                else:
                    failed_before += 1
                    recovered += after
        out.append({"builder": b, "passed_before": elig, "then_failed": broke,
                    "break_rate_pct": round(100 * broke / elig, 1) if elig else None,
                    "failed_before": failed_before, "then_passed": recovered,
                    "recover_rate_pct": round(100 * recovered / failed_before, 1) if failed_before else None})
    res = pd.DataFrame(out)
    print(res.to_string(index=False))
    tot_e, tot_b = res.passed_before.sum(), res.then_failed.sum()
    tot_f, tot_r = res.failed_before.sum(), res.then_passed.sum()
    print(f"\nPooled: {tot_b}/{tot_e} previously-passing unchanged tickets failed after an update "
          f"({100*tot_b/max(tot_e,1):.1f}%); {tot_r}/{tot_f} previously-failing ones passed "
          f"({100*tot_r/max(tot_f,1):.1f}%).")
    res.to_csv(OUT / "regressions_unchanged_rules.csv", index=False)
    print(f"\nFiles written to {OUT.resolve()}")


if __name__ == "__main__":
    main()