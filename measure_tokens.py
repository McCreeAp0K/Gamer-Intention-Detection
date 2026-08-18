#!/usr/bin/env python3
"""
Measure the router prompt's input size against the baseline full-context prompt.

The baseline is what AgentService currently sends on its FIRST model call: role
prompt + long-term memory + user profile + the RAG CONTEXT block (top-k chunks)
+ three tool schemas — all to produce a single tool-selection decision.
The router prompt drops everything except the tool list and the user's utterance.

Token counts use tiktoken when available, else a CJK-aware estimate. The point is
the *ratio*, which is stable across tokenizers.

Usage:
    python3 measure_tokens.py
"""

import json
from pathlib import Path

HERE = Path(__file__).parent

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")

    def ntok(s):
        return len(_ENC.encode(s))

    BACKEND = "tiktoken/cl100k_base"
except Exception:                                    # pragma: no cover
    def ntok(s):
        # CJK ≈ 1 token/char; latin ≈ 1 token per 4 chars.
        cjk = sum(1 for c in s if "一" <= c <= "鿿")
        return cjk + max(0, (len(s) - cjk)) // 4

    BACKEND = "heuristic (install tiktoken for exact counts)"

# --- Baseline: reconstructed from AgentService.buildSystemPrompt/buildContextBlock
ROLE = ("You are the SteamLite assistant for a digital game store. Help users "
        "discover games, answer questions with the provided CONTEXT, give "
        "recommendations, and handle customer-service questions about their orders. "
        "Prefer grounded facts from CONTEXT and tool results; cite them. "
        "If you don't know, say so.\n")

MEMORY = ("\nKnown facts about this user (long-term memory):\n"
          "- Prefers single-player games over multiplayer\n"
          "- Plays mostly on Windows\n"
          "- Dislikes horror themes\n")

PROFILE = ("\nUser's preferred genres/tags: RPG,Strategy,Fantasy,Turn-Based "
           "(use these to personalize recommendations).\n"
           "Profile summary: Returning customer, 3 orders, mid-range spender who "
           "favours story-driven fantasy titles.\n")

# Five retrieved chunks — rag.top-k=5, ~200 tokens/chunk per estimateContextSavings.
CHUNK = ("[#{i}] {title}: {body}\n")
CHUNK_BODIES = [
    ("Elden Realms",
     "An open-world action RPG set in a decaying fantasy kingdom. Features "
     "souls-like combat, dozens of bosses, and a nonlinear world. Developed and "
     "published by FromForge. Priced at 59.99 USD with 100 units in stock. Tags: "
     "Open World, RPG, Fantasy, Souls-like. Players explore interconnected regions, "
     "upgrade weapons at bonfires, and face optional superbosses."),
    ("Refund policy",
     "Purchases are refundable within 14 days of purchase provided the activation "
     "key has not been revealed. Once a key is revealed the sale is final because "
     "the license cannot be reclaimed. Refunds are issued to the original payment "
     "method and take 3-5 business days to appear. Seckill (flash sale) purchases "
     "follow the same window but are limited to one unit per user."),
    ("How keys are delivered",
     "Activation keys are issued automatically the moment the payment provider "
     "confirms your transaction. The order moves CREATED -> PAID -> FULFILLED and "
     "the key appears in your Library. If payment succeeded but no key arrived, the "
     "order may still be settling; keys are never sent by email."),
    ("Dragon Tactics",
     "Command a band of heroes in grid-based tactical battles against dragons and "
     "dark armies. Turn-based combat with permadeath, class promotion, and terrain "
     "bonuses. From FromForge, 34.99 USD, 40 in stock. Tags: Strategy, Tactics, "
     "Fantasy, Turn-Based."),
    ("Galaxy Command",
     "A 4X space strategy game about colonising a procedurally generated galaxy. "
     "Research trees, diplomacy, and large-scale fleet battles. NovaByte, 44.99 USD. "
     "Tags: Strategy, 4X, Space, Sci-Fi."),
]

# The three tool schemas, as serialized for the model (from Schemas.java).
TOOL_SCHEMAS = json.dumps([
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
], ensure_ascii=False)

ROUTER_SYSTEM = (HERE / "system_prompt.txt").read_text().strip()


def main():
    context = "CONTEXT (retrieved evidence, cite by [#id]):\n" + "".join(
        CHUNK.format(i=i + 1, title=t, body=b)
        for i, (t, b) in enumerate(CHUNK_BODIES))

    baseline_fixed = ntok(ROLE) + ntok(MEMORY) + ntok(PROFILE) + \
        ntok(context) + ntok(TOOL_SCHEMAS)
    router_fixed = ntok(ROUTER_SYSTEM)

    rows = [json.loads(l) for l in (HERE / "train.jsonl").open()]
    utterances = [r["messages"][1]["content"] for r in rows]
    avg_user = sum(map(ntok, utterances)) / len(utterances)

    baseline = baseline_fixed + avg_user
    router = router_fixed + avg_user
    cut = (1 - router / baseline) * 100

    print(f"tokenizer: {BACKEND}")
    print(f"samples:   {len(rows)}\n")
    print("baseline first-call input (AgentService today)")
    print(f"  role prompt        {ntok(ROLE):>6}")
    print(f"  long-term memory   {ntok(MEMORY):>6}")
    print(f"  user profile       {ntok(PROFILE):>6}")
    print(f"  RAG CONTEXT (k=5)  {ntok(context):>6}")
    print(f"  3 tool schemas     {ntok(TOOL_SCHEMAS):>6}")
    print(f"  user utterance     {avg_user:>6.0f}  (mean)")
    print(f"  {'total':<18} {baseline:>6.0f}\n")
    print("router input (fine-tuned Llama-3.2-1B)")
    print(f"  router system      {router_fixed:>6}")
    print(f"  user utterance     {avg_user:>6.0f}  (mean)")
    print(f"  {'total':<18} {router:>6.0f}\n")
    print(f"routing-hop input reduction: {cut:.1f}%  "
          f"({baseline:.0f} -> {router:.0f} tokens)")
    print("\nNote: this is the routing hop only. End-to-end conversation cost "
          "depends on\nwhat fraction of turns call a tool — measure that against a "
          "real provider\nbefore quoting an end-to-end number.")


if __name__ == "__main__":
    main()
