# vLLM OpenAI-compatible server + our fine-tuned LoRA adapter baked in.
#
# vLLM loads the BASE model and serves the LoRA adapter alongside it — no merge
# needed. The base model (Qwen2.5-1.5B) is downloaded from HF on first start and
# cached on a mounted volume; the adapter is baked into the image here.
#
# Build ON an x86_64 GPU host (the EC2), not on an ARM Mac:
#   1. copy the adapter next to this Dockerfile:  cp -r ~/steamlite-router-lora .
#   2. docker build -t steamlite-router:latest .
FROM vllm/vllm-openai:latest

# Bake the LoRA adapter (place ./steamlite-router-lora next to this Dockerfile first)
COPY steamlite-router-lora /adapters/steamlite-router-lora

# vLLM serves an OpenAI-compatible API on :8000.
#  - the base is advertised as model "Qwen/Qwen2.5-1.5B-Instruct"
#  - the fine-tuned adapter is advertised as model "steamlite-router"
# so a client picks base vs fine-tuned just by the `model` field — handy for A/B.
ENTRYPOINT ["vllm", "serve"]
CMD ["Qwen/Qwen2.5-1.5B-Instruct", \
     "--enable-lora", \
     "--lora-modules", "steamlite-router=/adapters/steamlite-router-lora", \
     "--max-lora-rank", "16", \
     "--max-model-len", "2048", \
     "--gpu-memory-utilization", "0.5", \
     "--host", "0.0.0.0", "--port", "8000"]
