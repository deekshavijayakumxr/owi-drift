"""Part 4: what do handoff tickets expect, and what did agents actually do?"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import analyze_c2a as base
import analyze_c2a_2 as p2

DOMAIN = "redwood-inference"
BENCH = "observeai/c2a-bench"


def find_cases() -> Path | None:
    from huggingface_hub import HfApi, hf_hub_download

    names = [s.rfilename for s in HfApi(token=False).dataset_info(BENCH).siblings]
    hits = [n for n in names if "redwood" in n.lower() and "stages/0/" in n and "case" in n.lower()]
    if not hits:
        print("Could not find stage 0 cases. Files mentioning redwood (first 25):")
        print([n for n in names if "redwood" in n.lower()][:25])
        return None
    print("Using", hits[0])
    return Path(hf_hub_download(BENCH, hits[0], repo_type="dataset", token=False))


def walk(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)


def main() -> None:
    root = base.download(DOMAIN) if len(sys.argv) < 2 else Path(sys.argv[1])
    data = p2.load_rows(root)
    short = lambda s: s.split("/")[-1]

    print("\n== J. What each ticket is supposed to end with (from the benchmark itself) ==")
    path = find_cases()
    if path:
        for obj in walk(json.loads(path.read_text(encoding="utf-8"))):
            if str(obj.get("id", "")).startswith("handoff-0"):
                print(f"\n{obj['id']}:")
                for k, v in obj.items():
                    if k != "id":
                        print(f"  {k}: {base.text_of(v, 450)}")

    print("\n== K. What agents did on handoff tickets (stage 0, working builders only) ==")
    paths = Counter()
    per = {}
    for lb, st, r, _, _ in data:
        if st != 0 or r.get("category") != "handoff" or "gemini" in lb:
            continue
        runs = r.get("runs") if isinstance(r.get("runs"), list) else []
        seen = set()
        for run in runs:
            for w in (run.get("writes") or []) if isinstance(run, dict) else []:
                if isinstance(w, dict):
                    seen.add(f"{w.get('method')} " + "/".join("{id}" if re.search(r"\d|^cust_", seg) else seg for seg in str(w.get('path')).split("/")))
        for s in seen:
            paths[s] += 1
        per[(short(lb), r.get("id"))] = (bool(r.get("passed")), sorted(seen))
    print("write types across 24 attempts:", dict(paths))
    for (b, t), (ok, seen) in sorted(per.items(), key=lambda x: (x[0][1], x[0][0])):
        print(f"  {t} {b:26s} passed={ok}  {seen}")

    print("\n== L. How often does 'Filed again' appear on non-handoff tickets? ==")
    other = [(r.get("category"), any(str(i.get("line", "")).startswith("Filed again") for i in p2.failure_items(r)))
             for lb, st, r, _, _ in data if not r.get("passed") and r.get("category") != "handoff"]
    print("non-handoff failures with 'Filed again':", sum(1 for _, f in other if f), "of", len(other))
    print(Counter(c for c, f in other if f).most_common(6))


if __name__ == "__main__":
    main()