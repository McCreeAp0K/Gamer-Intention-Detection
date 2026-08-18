#!/usr/bin/env python3
"""
Score a predictions file against eval.jsonl gold. Offline (no API) — used to score
the Claude/Opus zero-shot baseline whose predictions were produced by hand.

Predictions file: JSONL of {"idx": int, "tool": str, "args": {...}} where tool is
one of the 4 labels ("none" means no tool). idx joins back to eval.jsonl order.

    python3 baseline/score.py baseline/preds_opus.jsonl
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
LABELS = ["search_games", "lookup_my_orders", "web_search", "none"]


def gold(row):
    a = row["messages"][-1]
    if "tool_calls" in a:
        fn = a["tool_calls"][0]["function"]
        return fn["name"], json.loads(fn["arguments"])
    return "none", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds")
    args = ap.parse_args()

    golds = [json.loads(l) for l in (ROOT / "eval.jsonl").open()]
    preds = {}
    for l in Path(args.preds).open():
        p = json.loads(l)
        preds[p["idx"]] = (p["tool"], p.get("args") or {})

    n = len(golds)
    missing = [i for i in range(n) if i not in preds]
    if missing:
        print(f"WARNING: {len(missing)} predictions missing (idx {missing[:10]}...)")

    confusion = defaultdict(Counter)
    tool_ok = exact_ok = 0
    for i, row in enumerate(golds):
        g_tool, g_args = gold(row)
        p_tool, p_args = preds.get(i, ("__missing__", {}))
        confusion[g_tool][p_tool] += 1
        if p_tool == g_tool:
            tool_ok += 1
            if (g_args or {}) == (p_args or {}):
                exact_ok += 1

    print(f"n={n}")
    print(f"tool accuracy: {tool_ok / n * 100:.1f}%  ({tool_ok}/{n})")
    print(f"exact match:   {exact_ok / n * 100:.1f}%  ({exact_ok}/{n})")
    print("\nconfusion (rows = gold, cols = predicted)")
    width = max(len(x) for x in LABELS) + 2
    print(" " * width + "".join(f"{c[:12]:>16}" for c in LABELS))
    for g in LABELS:
        cells = "".join(f"{confusion[g][p]:>16}" for p in LABELS)
        print(f"{g:<{width}}{cells}")


if __name__ == "__main__":
    main()
