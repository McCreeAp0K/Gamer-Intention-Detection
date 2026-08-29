# Deploy the router on Kubernetes (vLLM + LoRA, GPU)

Serves the fine-tuned router as an **OpenAI-compatible** endpoint using **vLLM**,
which loads the base **Qwen2.5-1.5B** and the **LoRA adapter side by side — no merge
needed**. Targets a k8s cluster with an NVIDIA GPU (e.g. a GPU EC2 node).

```
Java app ──► Service (steamlite-router:8000) ──► Deployment (vLLM pod, 1 GPU)
                                                   ├ base "Qwen/Qwen2.5-1.5B-Instruct"
                                                   └ adapter "steamlite-router"
```

## Prerequisites (once per cluster)

The cluster must expose GPUs to pods via the **NVIDIA device plugin**. Check:

```bash
kubectl get nodes -o jsonpath='{.items[*].status.allocatable}' | tr ',' '\n' | grep nvidia.com/gpu
# expect: "nvidia.com/gpu":"1"  (or more). If nothing prints, install the plugin:
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/master/deployments/static/nvidia-device-plugin.yml
```

(The node also needs the NVIDIA driver + container toolkit — standard on AWS GPU AMIs / Deep Learning AMIs.)

## 1. Get the adapter onto the GPU node & build the image

Build **on the x86_64 GPU EC2** (not on an ARM Mac — arch mismatch). Two ways to get the adapter there:

```bash
# from your Mac: copy the adapter to the EC2
scp -r ~/Downloads/steamlite-router-lora  <ec2-host>:~/

# on the EC2: put the adapter next to the Dockerfile and build
git clone https://github.com/McCreeAp0K/Gamer-Intention-Detection.git
cd Gamer-Intention-Detection/deploy/k8s
cp -r ~/steamlite-router-lora .          # adapter must sit next to the Dockerfile
docker build -t steamlite-router:latest .
```

## 2. Make the image visible to the cluster

Pick the line that matches your cluster flavor:

```bash
# kind:
kind load docker-image steamlite-router:latest
# k3s (containerd):
docker save steamlite-router:latest | sudo k3s ctr images import -
# plain single-node (docker/containerd) — rely on the local image:
#   set imagePullPolicy: Never in deployment.yaml
# EKS / multi-node — push to ECR:
#   aws ecr create-repository --repository-name steamlite-router
#   docker tag steamlite-router:latest <acct>.dkr.ecr.<region>.amazonaws.com/steamlite-router:latest
#   docker push <acct>.dkr.ecr.<region>.amazonaws.com/steamlite-router:latest
#   then set that URI as `image:` in deployment.yaml
```

## 3. Deploy

```bash
kubectl apply -f deployment.yaml
kubectl apply -f service.yaml

kubectl get pods -w                       # wait for Running + READY 1/1
kubectl logs -f deploy/steamlite-router   # watch base download + "Application startup complete"
```
First boot downloads the base model (~3 GB) into the pod, so the `startupProbe`
allows up to ~10 min. (Swap the `hf-cache` emptyDir for a PVC to keep it across restarts.)

## 4. Test the endpoint

```bash
kubectl port-forward svc/steamlite-router 8000:8000 &

curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "steamlite-router",
  "temperature": 0,
  "messages": [
    {"role":"system","content":"Route the request to one tool. Tools: search_games(query, limit?) = catalog: games, prices, stock, tags. lookup_my_orders(orderNo?) = THIS user'\''s own orders, payment status, activation keys, refund status. web_search(query) = news, patches, DLC, reviews, sales outside the catalog. If no tool is needed, answer: none"},
    {"role":"user","content":"Elden Realms 多少钱"}
  ]
}'
# expect content: {"name": "search_games", "arguments": {"query": "Elden Realms"}}
```
`"model": "steamlite-router"` hits the fine-tuned adapter; `"model":
"Qwen/Qwen2.5-1.5B-Instruct"` hits the untuned base — handy for A/B in one server.

## 5. Point the Steamlite Java app at it

```bash
LLM_PROVIDER=openai
LLM_BASE_URL=http://steamlite-router.default.svc.cluster.local:8000/v1
LLM_CHAT_MODEL=steamlite-router
```
⚠️ We trained the **plain-JSON** variant: the tool call comes back in the message
**`content`** as a JSON string, not in OpenAI `tool_calls`. Add a small shim in the
Java side to `JSON.parse(content)` into `{name, arguments}` before dispatching.

---

## Alternative: no image build (pull the adapter from HF)

Push the adapter to your HF account once, then use the **stock** vLLM image with args
— no Dockerfile, no image registry:

```python
# in Colab, once:
from huggingface_hub import login; login()
from peft import PeftModel; from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
PeftModel.from_pretrained(m, "out/steamlite-router-lora").push_to_hub("<hf-user>/steamlite-router-lora")
```
Then in `deployment.yaml` use `image: vllm/vllm-openai:latest` and set the container
`args:` to `["Qwen/Qwen2.5-1.5B-Instruct","--enable-lora","--lora-modules","steamlite-router=<hf-user>/steamlite-router-lora","--max-lora-rank","16","--host","0.0.0.0","--port","8000"]`.

## Notes / tuning

- `--gpu-memory-utilization 0.5`: a 1.5B barely needs the GPU; lower it to share the card.
- Scaling replicas needs one GPU **each** — a single GPU EC2 = `replicas: 1`. For real
  autoscaling you'd add GPU nodes + an HPA on request latency/QPS.
- `--max-model-len 2048` is generous; routing prompts are ~90 tokens.
