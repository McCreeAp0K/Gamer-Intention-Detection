# Tool-routing fine-tune (mock dataset)

Training data for a small model (Llama-3.2-1B) that takes over the **first** model
call in `AgentService.chat()` — the tool-selection decision.

## Why

`AgentService` sends this on every first call, just to decide which tool to invoke:

| part | tokens |
|---|---|
| role prompt | 57 |
| long-term memory | 32 |
| user profile | 43 |
| RAG CONTEXT (top-k=5) | 365 |
| 3 tool schemas | 268 |
| user utterance | 12 |
| **total** | **777** |

The routing decision only needs the user's utterance and the tool list — not the
retrieved context. Router input is **87 tokens (-88.9%)**, measured by
`measure_tokens.py` with `tiktoken/cl100k_base`.

## ⚠️ This data is synthetic

Generated from templates seeded with the dev catalog — **not** real user traffic.
It is enough to train and smoke-test the routing path, but every quality number
you quote should come from real traces. To collect those, add an
`agent_tool_trace` table and log `(utterance, tool, args)` at
`AgentService.java:91` where `invocations.add(...)` already runs.

## Files

| file | purpose |
|---|---|
| `generate.py` | builds `train.jsonl` / `eval.jsonl` (canonical OpenAI format) |
| `convert.py` | derives LLaMA-Factory + MLX formats, emits `tools.json` |
| `measure_tokens.py` | baseline vs. router token accounting |
| `evaluate.py` | accuracy + confusion matrix against any OpenAI-compatible endpoint |
| `system_prompt.txt` | the router's system prompt (75 tokens) |
| `llama_factory_lora.yaml`, `dataset_info.json` | LoRA training config |

Canonical files stay OpenAI-shaped because that's what the serving side speaks
(Ollama / vLLM / `OpenAiChatModelClient`); trainer formats are derived.

## Dataset

869 train / 150 eval, stratified, no overlap. ~25% per class, 54% Chinese.

| class | when |
|---|---|
| `search_games` | catalog: titles, prices, stock, tags |
| `lookup_my_orders` | this user's orders, payment, keys, refund status |
| `web_search` | news, patches, DLC, reviews outside the catalog |
| `none` | RAG CONTEXT already answers it, or chit-chat — skip the hop |

Includes deliberate near-miss pairs, the boundary a zero-shot model tends to
collapse:

```
退款政策是什么          → none               (policy, in the knowledge base)
我的退款到哪了          → lookup_my_orders   (this user's case)
Elden Realms 多少钱     → search_games       (catalog)
Elden Realms 有 DLC 吗  → web_search         (outside the catalog)
有 RPG 游戏吗           → search_games       (catalog)
我买过 RPG 游戏吗       → lookup_my_orders   (own library)
```

## Run

```bash
python3 generate.py --per-class 250 --stats
python3 convert.py --to all
python3 -m venv .venv && .venv/bin/pip install tiktoken
.venv/bin/python measure_tokens.py
```

Train (Colab T4 or any 16GB GPU):

```bash
pip install "llamafactory[torch,metrics]"
llamafactory-cli train llama_factory_lora.yaml
```

Train on Apple silicon instead (no CUDA needed):

```bash
pip install mlx-lm
mlx_lm.lora --model meta-llama/Llama-3.2-1B-Instruct \
  --train --data mlx/ --iters 400 --batch-size 8
```

## Measure before/after

Get the zero-shot baseline **first** — the fine-tune is only justified if it beats it:

```bash
pip install openai
python3 evaluate.py --base-url https://api.openai.com/v1 \
    --model gpt-4o-mini --api-key "$LLM_API_KEY"      # baseline
python3 evaluate.py --base-url http://localhost:11434/v1 \
    --model steamlite-router                          # fine-tuned
```

Reports tool accuracy, exact match (tool + args), mean prompt tokens, and a
confusion matrix.

## Serving

Point the app at the router without touching Java:

```bash
LLM_PROVIDER=openai LLM_BASE_URL=http://localhost:11434/v1 LLM_CHAT_MODEL=steamlite-router
```

`OpenAiChatModelClient` already serializes `ToolSpec`s and parses `tool_calls`, so
a compatible endpoint drops straight in.

**Serving gotcha:** the inference server needs the right tool-call parser or
`tool_calls` comes back empty and the app silently falls back to the main model —
looks like "the fine-tune did nothing". For vLLM:
`--enable-auto-tool-choice --tool-call-parser llama3_json`. For Ollama, ensure the
Modelfile template renders tool calls.

For production, wrap both models in a `RoutedChatModelClient implements
ChatModelClient` that sends the slim prompt to the router on the first hop and
falls back to the main model when the tool name isn't in `SkillRegistry` or the
arguments don't parse.
