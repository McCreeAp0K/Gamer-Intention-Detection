#!/usr/bin/env python3
"""
Self-contained router accuracy eval — runs anywhere transformers + peft are
installed (Colab, a GPU box, even CPU-slow locally). No inference server needed.

Loads the base model (optionally + a LoRA adapter), generates a routing decision
for each eval utterance, and scores tool accuracy + exact match + confusion matrix
against gold. The SAME script measures the base-model zero-shot baseline and the
fine-tuned model — that before/after comparison is the whole point.

    # 1) base-model zero-shot baseline (the number fine-tuning has to beat)
    python colab/eval_hf.py --model meta-llama/Llama-3.2-1B-Instruct

    # 2) after LoRA fine-tuning
    python colab/eval_hf.py --model meta-llama/Llama-3.2-1B-Instruct \
        --adapter out/steamlite-router-lora

Requires: transformers, peft, torch  (all pulled in by the LLaMA-Factory install)
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABELS = ["search_games", "lookup_my_orders", "web_search", "none"]


def gold(row):
    a = row["messages"][-1]
    if "tool_calls" in a:
        fn = a["tool_calls"][0]["function"]
        return fn["name"], json.loads(fn["arguments"])
    return "none", None


def parse_output(text):
    """Extract (tool, args) from free-form generation. Robust to both a clean JSON
    tool call and a base model that ignores the format and just mentions a tool."""
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)          # 1) a JSON object anywhere
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "name" in obj:
                return obj["name"], obj.get("arguments") or {}
        except json.JSONDecodeError:
            pass
    low = text.lower()                            # 2) lenient: first label mentioned
    hits = [(low.find(l), l) for l in LABELS if l in low]
    if hits:
        return min(hits)[1], {}
    return "none", {}                             # 3) nothing recognisable -> none


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--adapter", default=None, help="path to a trained LoRA adapter")
    ap.add_argument("--data", default=str(ROOT / "eval.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="0 = all rows")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = [json.loads(l) for l in open(args.data)]
    if args.limit:
        rows = rows[:args.limit]

    confusion = defaultdict(Counter)
    tool_ok = exact_ok = 0
    misses = []
    for row in rows:
        messages = row["messages"][:2]            # system + user only
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=64, do_sample=False,
                                  pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inputs["input_ids"].shape[1]:],
                         skip_special_tokens=True)

        g_tool, g_args = gold(row)
        p_tool, p_args = parse_output(gen)
        confusion[g_tool][p_tool] += 1
        if p_tool == g_tool:
            tool_ok += 1
            if (g_args or {}) == (p_args or {}):
                exact_ok += 1
            else:
                misses.append((messages[1]["content"], f"{g_tool} args", g_args, gen[:80]))
        else:
            misses.append((messages[1]["content"], g_tool, p_tool, gen[:80]))

    n = len(rows)
    tag = args.model + (f"  +  {args.adapter}" if args.adapter else "  (zero-shot)")
    print(f"\n=== {tag} ===")
    print(f"n={n}")
    print(f"tool accuracy: {tool_ok / n * 100:.1f}%  ({tool_ok}/{n})")
    print(f"exact match:   {exact_ok / n * 100:.1f}%  ({exact_ok}/{n})")
    print("\nconfusion (rows = gold, cols = predicted)")
    w = max(len(x) for x in LABELS) + 2
    print(" " * w + "".join(f"{c[:12]:>16}" for c in LABELS))
    for g in LABELS:
        print(f"{g:<{w}}" + "".join(f"{confusion[g][p]:>16}" for p in LABELS))
    if misses:
        print(f"\nfirst {min(8, len(misses))} misses:")
        for utt, a, b, raw in misses[:8]:
            print(f"  {utt!r}\n    gold={a} got={b}  raw={raw!r}")


if __name__ == "__main__":
    main()
