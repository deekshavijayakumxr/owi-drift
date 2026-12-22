"""Part 5: do the docs or rules tell the agent not to triage a ticket it hands off?"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

BENCH = "observeai/c2a-bench"
BASE = "redwood-inference/stages/0/"
PAT = re.compile(r"hand[\s_-]?off", re.I)


def fetch(name: str) -> Path:
    if len(sys.argv) > 1:  # local folder for testing
        return Path(sys.argv[1]) / name
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(BENCH, BASE + name, repo_type="dataset", token=False))


def walk(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)


def short(v, n=500) -> str:
    t = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return re.sub(r"\s+", " ", t)[:n]


def main() -> None:
    print("\n== M. The handoff tickets as the benchmark defines them (test.json) ==")
    test = json.loads(fetch("test.json").read_text(encoding="utf-8"))
    n = 0
    for o in walk(test):
        if str(o.get("id", "")).startswith("handoff-0") and n < 4:
            print(f"\n{o['id']}:")
            for k, v in o.items():
                if k != "id":
                    print(f"  {k}: {short(v, 380)}")
            n += 1

    print("\n== N. Rules that mention a handoff (rules.json) ==")
    rules = json.loads(fetch("rules.json").read_text(encoding="utf-8"))
    hits = [o for o in walk(rules) if PAT.search(json.dumps(o, ensure_ascii=False)) and ("text" in o or "statement" in o)]
    for o in hits[:8]:
        print(f"  {o.get('id')}: {short(o.get('text') or o.get('statement'), 450)}")
    print(f"({len(hits)} rule records mention handoff)")

    print("\n== O. Company docs that mention a handoff (docs.json) ==")
    docs = json.loads(fetch("docs.json").read_text(encoding="utf-8"))
    shown = 0
    for o in walk(docs):
        body = o.get("content") or o.get("text") or o.get("body")
        if isinstance(body, str) and PAT.search(body) and shown < 4:
            m = PAT.search(body)
            print(f"  [{o.get('title') or o.get('name') or o.get('id')}] ...{short(body[max(0, m.start()-200): m.end()+400], 600)}")
            shown += 1
    if not shown:
        print("  no document text mentions a handoff")


if __name__ == "__main__":
    main()