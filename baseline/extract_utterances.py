#!/usr/bin/env python3
"""
Extract the eval-set utterances WITHOUT their gold labels, so a human/Claude can
produce zero-shot predictions blind. Preserves eval.jsonl order; `idx` is the
join key back to the gold labels at scoring time.

    python3 baseline/extract_utterances.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent

rows = [json.loads(l) for l in (ROOT / "eval.jsonl").open()]
out = HERE / "utterances.jsonl"
with out.open("w") as f:
    for i, r in enumerate(rows):
        user = r["messages"][1]["content"]      # system=[0], user=[1]; label=[-1] is NOT read
        f.write(json.dumps({"idx": i, "user": user}, ensure_ascii=False) + "\n")
print(f"{out.relative_to(ROOT)}: {len(rows)} utterances (no gold labels)")
