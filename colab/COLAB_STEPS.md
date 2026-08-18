# Colab: fine-tune the router with LoRA (step by step)

Goal of this notebook: take the **base** Qwen2.5-1.5B-Instruct, measure how well it
routes **before** training (the baseline), LoRA-fine-tune it on our 869 examples,
then measure **after** — on the same 150-example eval set, with the same script.
The before→after jump is the headline result.

We use **Qwen2.5-1.5B-Instruct**: fully open (Apache-2.0, **not gated — no license
to accept, no token needed**) and strong at Chinese, which suits a dataset that's
~54% Chinese.

Everything runs on Colab's **free T4 GPU**. Total time ≈ 20–30 min.

---

## Set the runtime to GPU

Colab menu → **Runtime → Change runtime type → T4 GPU → Save**. Verify with:

```python
# Cell 0 — confirm you have a GPU
!nvidia-smi -L
```
Expected: one line naming a `Tesla T4`. If it says "command not found", the
runtime is still CPU — fix the runtime type and rerun.

---

## Cell 1 — install LLaMA-Factory

```python
!git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
!pip install -q -e "./LLaMA-Factory[torch,metrics]"
```
This also installs `transformers`, `peft`, and `torch` that our eval script uses.
(~3–4 min. A dependency-resolver warning at the end is normal.)

## Cell 2 — get our project (data + configs + eval script)

```python
!git clone https://github.com/McCreeAp0K/Gamer-Intention-Detection.git
%cd Gamer-Intention-Detection
!ls
```
If the repo is **private**, this 404s — either make it public on GitHub, or clone
with a token: `!git clone https://<GH_USER>:<GH_TOKEN>@github.com/McCreeAp0K/Gamer-Intention-Detection.git`

## Cell 3 — (skipped) no Hugging Face login needed

Qwen2.5 is open, so there's no gated download and no token step. Move on.

## Cell 4 — BASELINE: base model, zero-shot (before any training)

```python
!python colab/eval_hf.py --model Qwen/Qwen2.5-1.5B-Instruct
```
This downloads Qwen2.5-1.5B (~3 GB) and routes all 150 eval utterances with the
**untrained** model. **Write this number down** — it's the "before". A small base
model typically lands well below the fine-tuned score (and often ignores the JSON
format, which the lenient parser still tries to credit). This is the number the
fine-tune has to beat, and the gap you'll show on your résumé.

## Cell 5 — TRAIN the LoRA adapter

```python
!llamafactory-cli train llama_factory_lora_t4.yaml
```
~8–12 min on a T4. Watch `loss` fall in the logs. It writes the adapter to
`out/steamlite-router-lora/` and a `training_loss.png` there (from `plot_loss`).
The adapter is tiny (~10–20 MB) — only the LoRA weights, not the whole model.

```python
# show the loss curve
from IPython.display import Image
Image("out/steamlite-router-lora/training_loss.png")
```

## Cell 6 — AFTER: evaluate the fine-tuned model

```python
!python colab/eval_hf.py --model Qwen/Qwen2.5-1.5B-Instruct \
    --adapter out/steamlite-router-lora
```
Same 150 examples, same script — now with the LoRA adapter loaded. Compare tool
accuracy and the confusion matrix against Cell 4. This before→after pair is your
result.

**Reference target:** Claude Opus 4.8 zero-shot scores **98.7%** tool accuracy on
this exact eval set (`baseline/preds_opus.jsonl`). If the fine-tuned 1.5B approaches
that, the story is "a 1.5B model matches a frontier model on routing, at ~1/10th
the tokens and a fraction of the cost/latency."

## Cell 7 — download the adapter (to serve locally later)

```python
!cd out && zip -r steamlite-router-lora.zip steamlite-router-lora
from google.colab import files
files.download("out/steamlite-router-lora.zip")
```
Keep this zip — step ④ (local serving via Ollama) uses it. Optionally push it to
your HF account instead:
```python
# model = model.push_to_hub("<your-hf-user>/steamlite-router-lora")
```

---

## What to record for the write-up (step ⑤)

| metric | before (Cell 4) | after (Cell 6) | reference (Opus) |
|---|---|---|---|
| tool accuracy | ___ % | ___ % | 98.7 % |
| exact match | ___ % | ___ % | 76.0 % |

Also screenshot the two confusion matrices and the loss curve — those three
images make the README look like real work, because it is.

## If something breaks

Copy the full error back to Claude. Common ones:
- **OOM** during training → lower `per_device_train_batch_size` to 4 in
  `llama_factory_lora_t4.yaml`.
- **`llamafactory-cli: not found`** → Cell 1 didn't finish; rerun it.
- **`KeyError: 'qwen'` / template not found** → the LLaMA-Factory install is stale;
  rerun Cell 1 (needs a version that ships the `qwen` template — any recent one does).
