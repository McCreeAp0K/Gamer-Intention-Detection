#!/usr/bin/env python3
"""
Transparent SFT + LoRA — the hand-written equivalent of llama_factory_lora_t4.yaml.

Uses transformers + peft directly (no LLaMA-Factory), so every step is visible:
building the prompt, masking the loss to the ASSISTANT tokens only, injecting LoRA
adapters, and running the training loop. Same model / data / hyper-params as the
yaml, so the result is comparable.

    pip install "transformers>=4.45" peft datasets accelerate
    python colab/train_sft_lora.py

Output: the LoRA adapter at out/steamlite-router-lora-trl/  (eval it with eval_hf.py).
"""
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LEN = 512
IGNORE = -100          # the label value PyTorch's cross-entropy skips

tok = AutoTokenizer.from_pretrained(MODEL)


# ── 1) one {messages:[system,user,assistant]} row -> (input_ids, labels) ──────
def tokenize(row):
    msgs = row["messages"]
    # The chat template renders Qwen's special tokens (<|im_start|> ...) for us.
    prompt_ids = tok.apply_chat_template(msgs[:2], add_generation_prompt=True)
    full_ids = tok.apply_chat_template(msgs, add_generation_prompt=False)[:MAX_LEN]

    labels = list(full_ids)
    # Mask the prompt tokens: loss is computed ONLY on the assistant answer, so the
    # model learns "given this input, produce this tool call" — not to echo the prompt.
    for i in range(min(len(prompt_ids), len(labels))):
        labels[i] = IGNORE
    return {"input_ids": full_ids, "labels": labels}


data = load_dataset("json", data_files={
    "train": str(ROOT / "mlx" / "train.jsonl"),
    "eval": str(ROOT / "mlx" / "valid.jsonl")})
data = data.map(tokenize, remove_columns=data["train"].column_names)

# ── 2) frozen base model, then inject the LoRA adapters ───────────────────────
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, device_map="auto")
lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,        # == lora_rank/alpha/dropout in yaml
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],   # == lora_target
    task_type="CAUSAL_LM")
model = get_peft_model(model, lora)                # freezes base, adds trainable A/B
model.print_trainable_parameters()                 # e.g. "trainable: 9.2M || all: 1.5B || 0.6%"

# ── 3) hyper-params (mirror the yaml one-for-one) ─────────────────────────────
args = TrainingArguments(
    output_dir=str(ROOT / "out" / "steamlite-router-lora-trl"),
    num_train_epochs=3,                     # num_train_epochs
    per_device_train_batch_size=8,          # per_device_train_batch_size
    gradient_accumulation_steps=2,          # gradient_accumulation_steps  (effective batch 16)
    learning_rate=2e-4,                     # learning_rate
    lr_scheduler_type="cosine",             # lr_scheduler_type
    warmup_ratio=0.05,                      # warmup_ratio
    logging_steps=10,
    eval_strategy="steps", eval_steps=50,   # eval every 50 steps on the held-out set
    save_steps=100, fp16=True, report_to="none")

# Pads input_ids AND labels in each batch; label padding uses -100 so pads add no loss.
collator = DataCollatorForSeq2Seq(tok, label_pad_token_id=IGNORE)

# ── 4) the training loop (Trainer does forward -> loss -> backward -> step) ────
trainer = Trainer(model=model, args=args,
                  train_dataset=data["train"], eval_dataset=data["eval"],
                  data_collator=collator)
trainer.train()
trainer.save_model()                        # writes ONLY the LoRA adapter (~tens of MB)
print("saved adapter to", args.output_dir)
