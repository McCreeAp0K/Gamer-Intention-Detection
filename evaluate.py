#!/usr/bin/env python3
"""
Score a router endpoint on eval.jsonl and print accuracy + a confusion matrix.

Works against anything OpenAI-compatible, so the same command measures both the
zero-shot baseline and the fine-tuned model — which is the comparison that makes
the result meaningful:

    # zero-shot baseline (the number the fine-tune has to beat)
    python3 evaluate.py --base-url https://api.openai.com/v1 \
        --model gpt-4o-mini --api-key "$LLM_API_KEY"

    # fine-tuned router served locally
    python3 evaluate.py --base-url http://localhost:11434/v1 \
        --model steamlite-router

Two accuracies are reported:
  tool accuracy — did it pick the right tool (the routing decision)
  exact match   — right tool AND right arguments

Requires: pip install openai
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
LABELS = ["search_games", "lookup_my_orders", "web_search", "none"]


def gold(row):
    a = row["messages"][-1]
    if "tool_calls" in a:
        fn = a["tool_calls"][0]["function"]
        return fn["name"], json.loads(fn["arguments"])
    return "none", None


def parse_reply(msg):
    """Extract (tool, args) from a chat completion message."""
    calls = getattr(msg, "tool_calls", None)
    if calls:
        c = calls[0]
        try:
            args = json.loads(c.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {"__malformed__": c.function.arguments}
        return c.function.name, args
    text = (msg.content or "").strip()
    # A model without native tool-calling may emit the JSON itself.
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if "name" in obj:
                return obj["name"], obj.get("arguments", {})
        except json.JSONDecodeError:
            pass
    return "none", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="not-needed")
    ap.add_argument("--dataset", default="eval.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="0 = all rows")
    ap.add_argument("--no-tools", action="store_true",
                    help="don't send tool schemas (for models trained to emit JSON)")
    args = ap.parse_args()

    from openai import OpenAI
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    tools = None if args.no_tools else [
        {"type": "function", "function": t}
        for t in json.loads((HERE / "tools.json").read_text())
    ]

    rows = [json.loads(l) for l in (HERE / args.dataset).open()]
    if args.limit:
        rows = rows[:args.limit]

    confusion = defaultdict(Counter)
    tool_ok = exact_ok = 0
    malformed = 0
    prompt_tokens = 0
    failures = []

    for row in rows:
        g_tool, g_args = gold(row)
        messages = row["messages"][:2]  # system + user only
        kwargs = dict(model=args.model, messages=messages, temperature=0)
        if tools:
            kwargs["tools"] = tools
        resp = client.chat.completions.create(**kwargs)
        if resp.usage:
            prompt_tokens += resp.usage.prompt_tokens

        p_tool, p_args = parse_reply(resp.choices[0].message)
        if p_args and "__malformed__" in p_args:
            malformed += 1

        confusion[g_tool][p_tool] += 1
        if p_tool == g_tool:
            tool_ok += 1
            if (g_args or {}) == (p_args or {}):
                exact_ok += 1
            else:
                failures.append((messages[1]["content"], g_tool, g_args, p_args))
        else:
            failures.append((messages[1]["content"], g_tool, p_tool, p_args))

    n = len(rows)
    print(f"model: {args.model}   n={n}")
    print(f"tool accuracy: {tool_ok / n * 100:.1f}%  ({tool_ok}/{n})")
    print(f"exact match:   {exact_ok / n * 100:.1f}%  ({exact_ok}/{n})")
    if malformed:
        print(f"malformed JSON args: {malformed}")
    if prompt_tokens:
        print(f"mean prompt tokens: {prompt_tokens / n:.0f}")

    print("\nconfusion (rows = gold, cols = predicted)")
    width = max(len(x) for x in LABELS) + 2
    print(" " * width + "".join(f"{c[:10]:>12}" for c in LABELS))
    for g in LABELS:
        cells = "".join(f"{confusion[g][p]:>12}" for p in LABELS)
        print(f"{g:<{width}}{cells}")

    if failures:
        print(f"\nfirst {min(10, len(failures))} misses:")
        for utt, a, b, c in failures[:10]:
            print(f"  {utt!r}\n    gold={a} got={b} args={c}")


if __name__ == "__main__":
    main()
