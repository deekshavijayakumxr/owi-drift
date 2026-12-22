"""Deep dive on three leads in the C2A redwood-inference runs. Reuses the cached download."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

import analyze_c2a as base

DOMAIN = "redwood-inference"
OUT = base.OUT
OUT.mkdir(exist_ok=True)


def as_list(v):
    return v if isinstance(v, list) else ([] if v in (None, "", False) else [v])


def failure_items(row):
    f = row.get("failures")
    return [x for x in as_list(f) if isinstance(x, dict)]


def load_rows(root: Path):
    out = []
    for run_dir in sorted((root / DOMAIN).glob("*")):
        if not (run_dir / "run.json").exists():
            continue
        run = base.load_json(run_dir / "run.json")
        b = run.get("builder") or {}
        label = b.get("model", run_dir.name) if isinstance(b, dict) else str(b)
        for sd in sorted((run_dir / "stages").glob("*"), key=lambda p: int(p.name)):
            p = sd / "results.json"
            if p.exists():
                for r in base.rows_of(base.load_json(p)):
                    out.append((label, int(sd.name), r, run_dir, sd))
    return out


def main() -> None:
    root = base.download(DOMAIN) if len(sys.argv) < 2 else Path(sys.argv[1])
    data = load_rows(root)
    short = lambda s: s.split("/")[-1]
    recs = []
    for label, stage, r, run_dir, sd in data:
        items = failure_items(r)
        recs.append({
            "builder": short(label), "stage": stage, "ticket": str(r.get("id")),
            "category": str(r.get("category")), "passed": bool(r.get("passed")),
            "crash": bool(r.get("crash")), "blocked": bool(r.get("blocked")),
            "ours": bool(r.get("oursOnly")),
            "changed": bool(as_list(r.get("changeSources"))),
            "kinds": [str(i.get("kind")) for i in items],
            "fields": [str(i.get("field")) for i in items],
            "lines": [base.text_of(i.get("line"), 90) for i in items],
            "rules": [(str(x.get("id")), base.text_of(x.get("text"), 110))
                      for i in items for x in as_list(i.get("rules")) if isinstance(x, dict)],
        })
    d = pd.DataFrame(recs)
    d["ticket_key"] = d.ticket

    print("\n== A. Gemini stage 0: what happened? ==")
    g = d[(d.builder.str.contains("gemini")) & (d.stage == 0)]
    print(f"tickets graded {len(g)}, passed {int(g.passed.sum())}, crash {int(g.crash.sum())}, "
          f"blocked {int(g.blocked.sum())}, harness-side (oursOnly) {int(g.ours.sum())}")
    for label, stage, r, run_dir, sd in data[:0]:
        pass
    for run_dir in (root / DOMAIN).glob("*"):
        run = base.load_json(run_dir / "run.json")
        if "gemini" in json.dumps(run.get("builder", "")).lower():
            sj = base.load_json(run_dir / "stages" / "0" / "stage.json")
            print("stage.json keys:", sorted(sj.keys()))
            print("builder summary:", base.text_of(sj.get("builder"), 700))
            print("score block:", base.text_of(sj.get("score"), 700))
    others = d[(~d.builder.str.contains("gemini"))]
    gm = d[d.builder.str.contains("gemini")]
    gm15 = gm[gm.stage > 0].passed.mean() * 100
    print(f"\nGemini pass rate stages 1-5 only: {gm15:.1f}% (all stages pooled: {gm.passed.mean()*100:.1f}%)")
    print("Other builders, stages 1-5 only:")
    print((others[others.stage > 0].groupby("builder").passed.mean() * 100).round(1).sort_values(ascending=False).to_string())

    print("\n== B. Failure modes across ALL runs ==")
    fails = d[~d.passed]
    kinds = Counter(k for ks in fails.kinds for k in ks)
    print("by kind:", kinds.most_common(8))
    filed = fails.lines.apply(lambda ls: any(l.startswith("Filed again") for l in ls))
    print(f"failed tickets whose failure includes 'Filed again': {int(filed.sum())} of {len(fails)} "
          f"({100*filed.mean():.1f}%)")
    print("by category (pass %, all builders):")
    cat = d.groupby("category").passed.agg(["mean", "size"])
    cat["mean"] = (cat["mean"] * 100).round(1)
    print(cat.sort_values("mean").head(12).to_string())
    cat.to_csv(OUT / "category_pass.csv")

    print("\n== C. 'Filed again' tickets: one example ==")
    ex = next(((lb, st, r) for lb, st, r, _, _ in data
               if not r.get("passed") and any(str(i.get("line", "")).startswith("Filed again") for i in failure_items(r))), None)
    if ex:
        lb, st, r = ex
        print(f"{short(lb)} stage {st} ticket {r.get('id')} category {r.get('category')}")
        for i in failure_items(r)[:2]:
            print(" failure:", base.text_of(i.get("line"), 300), "|", base.text_of(i.get("note"), 200))
        msgs = r.get("messages")
        print(" last messages:", base.text_of(msgs[-4:] if isinstance(msgs, list) else msgs, 900))

    print("\n== D. Stage 4 dip: which rules fail most? ==")
    s4 = d[(d.stage == 4) & (~d.passed)]
    dip = s4[s4.builder.str.contains("opus|glm|gemini")]
    ok = s4[~s4.builder.str.contains("opus|glm|gemini")]
    rc = Counter(r for rs in dip.rules for r in set(rs))
    rc_ok = Counter(r for rs in ok.rules for r in set(rs))
    for (rid, text), n in rc.most_common(6):
        print(f"  {rid}: failed in {n} tickets for opus/glm/gemini vs {rc_ok.get((rid, text), 0)} for the other 4 | {text}")
    pd.DataFrame([(a, b, n) for (a, b), n in rc.most_common(30)],
                 columns=["rule", "text", "fails_dip_builders"]).to_csv(OUT / "stage4_rules.csv", index=False)

    print("\n== E. Real regressions: same ticket passed, then failed, and nothing relevant changed ==")
    print("share of tickets flagged as changed per stage:")
    print((d.groupby("stage").changed.mean() * 100).round(0).to_string())
    w = d.pivot_table(index=["builder", "ticket"], columns="stage", values="passed", aggfunc="last")
    ch = d.pivot_table(index=["builder", "ticket"], columns="stage", values="changed", aggfunc="last")
    rows = []
    for a, b in zip(w.columns[:-1], w.columns[1:]):
        both = w[[a, b]].dropna().index
        flipped = [i for i in both if w.loc[i, a] == True and w.loc[i, b] == False]
        unchanged = [i for i in flipped if not bool(ch.loc[i, b])]
        rows.append({"from": a, "to": b, "tracked": len(both), "pass_then_fail": len(flipped),
                     "of_which_unchanged": len(unchanged)})
    reg = pd.DataFrame(rows)
    print(reg.to_string(index=False))
    reg.to_csv(OUT / "regressions_split.csv", index=False)
    print(f"\nFiles written to {OUT.resolve()}")


if __name__ == "__main__":
    main()