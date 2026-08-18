#!/usr/bin/env python3
"""
Convert the canonical OpenAI-format dataset (train.jsonl / eval.jsonl) into the
shapes each trainer actually expects. The canonical files stay OpenAI-shaped
because that's what the serving side (Ollama / vLLM / your OpenAiChatModelClient)
speaks — the training formats are derived, not authored.

  --to llama-factory   conversations/function_call + `tools` string (sharegpt)
  --to mlx             {"messages": [...]} chat format for mlx_lm.lora
  --to all             both

Usage:
    python3 convert.py --to all
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent

# Tool list advertised during training. Must match SkillRegistry.specs() so the
# model sees the same schemas at train time and at inference time.
TOOLS = [
    {"name": "search_games",
     "description": "Search the SteamLite catalog for published games by title or "
                    "tag. Use this to answer questions about available games, "
                    "prices, and stock.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string",
                   "description": "Keywords to match against title/tags"},
         "limit": {"type": "integer", "description": "Max results (1-10)"}},
         "required": ["query"]}},
    {"name": "lookup_my_orders",
     "description": "Look up the current user's recent orders and their status. Use "
                    "for customer-service questions like 'where is my order' or "
                    "'did my payment go through'. Optionally filter by a specific "
                    "orderNo.",
     "parameters": {"type": "object", "properties": {
         "orderNo": {"type": "string",
                     "description": "Optional exact order number to look up"}},
         "required": []}},
    {"name": "web_search",
     "description": "Search the web for the latest gaming news and information. Use "
                    "for questions about recent releases, patches, or events not in "
                    "the catalog.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "The search query"}},
         "required": ["query"]}},
]


def read(name):
    return [json.loads(l) for l in (HERE / name).open()]


def parts(row):
    """(system, user, tool_name|None, args_dict|None) from a canonical row."""
    m = row["messages"]
    system = m[0]["content"]
    user = m[1]["content"]
    a = m[-1]
    if "tool_calls" in a:
        fn = a["tool_calls"][0]["function"]
        return system, user, fn["name"], json.loads(fn["arguments"])
    return system, user, None, None


def to_llama_factory(rows):
    """LLaMA-Factory sharegpt: function_call turns carry a JSON string value."""
    out = []
    for r in rows:
        system, user, tool, args = parts(r)
        conv = [{"from": "human", "value": user}]
        if tool is None:
            conv.append({"from": "gpt", "value": "none"})
        else:
            conv.append({"from": "function_call",
                         "value": json.dumps({"name": tool, "arguments": args},
                                             ensure_ascii=False)})
        out.append({"conversations": conv,
                    "system": system,
                    "tools": json.dumps(TOOLS, ensure_ascii=False)})
    return out


def to_llama_factory_json(rows):
    """LLaMA-Factory sharegpt, but the assistant turn is a PLAIN TEXT gpt turn whose
    value is the JSON tool call (or "none") — not a native function_call turn. This
    trains the model to emit parseable JSON as ordinary text, which is far more
    robust to serve (no tool-call parser needed) and trivial to score offline."""
    out = []
    for r in rows:
        system, user, tool, args = parts(r)
        value = "none" if tool is None else json.dumps(
            {"name": tool, "arguments": args}, ensure_ascii=False)
        out.append({"conversations": [{"from": "human", "value": user},
                                       {"from": "gpt", "value": value}],
                    "system": system})
    return out


def to_mlx(rows):
    """mlx_lm.lora chat format — tool call rendered as the assistant's content."""
    out = []
    for r in rows:
        system, user, tool, args = parts(r)
        content = "none" if tool is None else json.dumps(
            {"name": tool, "arguments": args}, ensure_ascii=False)
        out.append({"messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": content},
        ]})
    return out


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  {path.relative_to(HERE)}: {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", choices=["llama-factory", "mlx", "all"], default="all")
    args = ap.parse_args()

    train, evl = read("train.jsonl"), read("eval.jsonl")

    if args.to in ("llama-factory", "all"):
        print("llama-factory/  (native tool_calls — Java integration variant)")
        write(to_llama_factory(train), HERE / "llama-factory" / "train.jsonl")
        write(to_llama_factory(evl), HERE / "llama-factory" / "eval.jsonl")
        print("llama-factory-json/  (plain-JSON output — training + eval variant)")
        write(to_llama_factory_json(train), HERE / "llama-factory-json" / "train.jsonl")
        write(to_llama_factory_json(evl), HERE / "llama-factory-json" / "eval.jsonl")

    if args.to in ("mlx", "all"):
        # mlx_lm.lora expects train.jsonl / valid.jsonl in one directory.
        print("mlx/")
        write(to_mlx(train), HERE / "mlx" / "train.jsonl")
        write(to_mlx(evl), HERE / "mlx" / "valid.jsonl")

    # Single source of truth for the tool schemas, consumed by evaluate.py.
    (HERE / "tools.json").write_text(
        json.dumps(TOOLS, ensure_ascii=False, indent=2) + "\n")
    print("  tools.json: 3 schemas")


if __name__ == "__main__":
    main()
