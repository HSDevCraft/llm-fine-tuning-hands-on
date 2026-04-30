# Module 10 — Deployment Considerations

## Learning Objectives

- Design a production model serving architecture for LLMs
- Apply quantization and speculative decoding for latency optimization
- Implement monitoring, drift detection, and alerting pipelines
- Build continuous improvement loops from production feedback

---

## 10.1 Serving Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                  PRODUCTION LLM SERVING STACK                       │
├─────────────────────────────────────────────────────────────────────┤
│  Client Layer:  Web / Mobile / API consumers                        │
│                          │                                          │
│  Gateway Layer:  Load Balancer + Auth + Rate Limiting               │
│                          │                                          │
│  Serving Layer:  Inference servers (vLLM / TRT-LLM / TGI)         │
│                 ┌────────┴────────┐                                 │
│             Replica 1         Replica N                             │
│                  │                                                  │
│  Runtime Layer:  GPU Workers + KV Cache + Batching                 │
│                          │                                          │
│  Storage Layer:  Model Weights (NFS/S3) + Vector DB + Cache        │
│                          │                                          │
│  Observability:  Metrics + Logs + Traces + Alerts                  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 10.2 Inference Engines

### 10.2.1 vLLM

vLLM's key innovation is **PagedAttention**: manages KV cache as paged virtual memory, enabling near-zero KV cache waste and efficient continuous batching.

```python
from vllm import LLM, SamplingParams

# Start vLLM engine
llm = LLM(
    model="./merged_model",
    tensor_parallel_size=1,       # Number of GPUs for tensor parallelism
    gpu_memory_utilization=0.90,  # Fraction of GPU memory for KV cache
    dtype="bfloat16",
    max_model_len=4096,
    enforce_eager=False,           # Use CUDA graphs for speedup
)

sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=512,
    repetition_penalty=1.1,
    stop=["</s>", "<|eot_id|>"],   # Model-specific stop tokens
)

# Batch inference (much faster than sequential)
prompts = [
    "Explain quantum computing in simple terms.",
    "Write a Python function to reverse a linked list.",
]
outputs = llm.generate(prompts, sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

**vLLM OpenAI-compatible server:**

```bash
python -m vllm.entrypoints.openai.api_server \
    --model ./merged_model \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --enable-prefix-caching \
    --disable-log-requests
```

### 10.2.2 Text Generation Inference (TGI)

HuggingFace's production inference server with continuous batching and Flash Attention:

```bash
docker run --gpus all \
  -v ./merged_model:/model \
  -p 8080:80 \
  ghcr.io/huggingface/text-generation-inference:2.0 \
  --model-id /model \
  --num-shard 1 \
  --dtype bfloat16 \
  --max-input-length 2048 \
  --max-total-tokens 4096 \
  --max-batch-prefill-tokens 4096
```

### 10.2.3 Serving Engine Comparison

| Engine      | Throughput | Latency | Ecosystem    | Multi-GPU    | Best For                  |
|-------------|------------|---------|--------------|--------------|---------------------------|
| vLLM        | Highest    | Low     | Python-native| Tensor+PP    | High-throughput production|
| TGI         | High       | Low     | HF ecosystem | Tensor       | HF model serving          |
| TRT-LLM     | Highest    | Lowest  | NVIDIA only  | All types    | NVIDIA, max performance   |
| Ollama      | Moderate   | Medium  | Very easy    | Limited      | Local/dev deployments     |
| llamacpp    | Low-Med    | Medium  | CPU-friendly | No           | Edge/CPU inference        |

---

## 10.3 Latency Optimization

### 10.3.1 Quantization for Inference

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# INT8 inference (2× speedup, ~1% quality loss)
bnb_int8 = BitsAndBytesConfig(load_in_8bit=True)
model_int8 = AutoModelForCausalLM.from_pretrained(
    "./merged_model",
    quantization_config=bnb_int8,
    device_map="auto",
)

# INT4 inference with GPTQ (3-4× speedup, ~2-5% quality loss)
# Install: pip install auto-gptq
from auto_gptq import AutoGPTQForCausalLM

model_gptq = AutoGPTQForCausalLM.from_quantized(
    "./gptq_model",
    use_safetensors=True,
    device_map="auto",
    inject_fused_attention=True,
    inject_fused_mlp=True,
)
```

**GPTQ Quantization Pipeline:**

```python
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
from transformers import AutoTokenizer
from datasets import load_dataset

def quantize_with_gptq(
    model_path: str,
    output_path: str,
    bits: int = 4,
    n_calibration_samples: int = 512,
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    
    quantize_config = BaseQuantizeConfig(
        bits=bits,
        group_size=128,
        desc_act=False,
    )
    model = AutoGPTQForCausalLM.from_pretrained(model_path, quantize_config)
    
    # Calibration data
    dataset = load_dataset("c4", "en", split="train", streaming=True)
    samples = []
    for item in dataset:
        text = item["text"][:512]
        tokens = tokenizer(text, return_tensors="pt").input_ids
        if tokens.shape[1] >= 128:
            samples.append({"input_ids": tokens})
        if len(samples) >= n_calibration_samples:
            break
    
    model.quantize(samples, use_triton=False)
    model.save_quantized(output_path, use_safetensors=True)
    tokenizer.save_pretrained(output_path)
```

### 10.3.2 Speculative Decoding

Speculative decoding uses a small draft model to propose token sequences, which the large model verifies in parallel:

```
Standard decoding:    [Large Model] → token 1 → token 2 → token 3 → ... (serial)
Speculative decoding: [Draft] proposes 4 tokens → [Large] verifies all 4 in parallel
                      If draft was right: 4 tokens in ~1 large model forward pass
                      Speedup: 2-4× for text generation tasks
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

draft_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B-Instruct",  # Small draft model
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

target_model = AutoModelForCausalLM.from_pretrained(
    "./merged_model",  # Large target model
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

tokenizer = AutoTokenizer.from_pretrained("./merged_model")

# In vLLM (recommended for production)
from vllm import LLM
llm = LLM(
    model="./merged_model",
    speculative_model="meta-llama/Llama-3.2-1B-Instruct",
    num_speculative_tokens=5,
    speculative_draft_tensor_parallel_size=1,
)
```

### 10.3.3 KV Cache Optimization

```python
# Enable prefix caching (reuse KV cache for repeated system prompts)
# vLLM:
llm = LLM(model="./merged_model", enable_prefix_caching=True)

# Quantize KV cache to reduce memory (vLLM 0.4+)
llm = LLM(
    model="./merged_model",
    kv_cache_dtype="fp8",  # FP8 KV cache: 2× memory reduction
)
```

### 10.3.4 Continuous Batching vs. Static Batching

```
Static Batching:
  - Wait for batch to fill (high latency for first request)
  - All sequences padded to max length in batch
  - GPU underutilized when sequences finish early

Continuous Batching (used by vLLM, TGI):
  - New requests inserted as slots free up
  - No padding within active sequences
  - Near-optimal GPU utilization (typically 80-90%)
  - 10-30× higher throughput than static batching
```

---

## 10.4 FastAPI Inference Service

```python
from contextlib import asynccontextmanager
from typing import AsyncIterator

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread

class GenerationRequest(BaseModel):
    prompt: str
    system_prompt: str = "You are a helpful assistant."
    max_new_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = False

class GenerationResponse(BaseModel):
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

model: AutoModelForCausalLM | None = None
tokenizer: AutoTokenizer | None = None

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global model, tokenizer
    model_path = "./merged_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    yield
    del model
    del tokenizer
    torch.cuda.empty_cache()

app = FastAPI(title="LLM Inference API", lifespan=lifespan)

@app.post("/v1/generate", response_model=GenerationResponse)
async def generate(request: GenerationRequest) -> GenerationResponse:
    import time
    messages = [
        {"role": "system", "content": request.system_prompt},
        {"role": "user", "content": request.prompt},
    ]
    input_ids = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)

    start = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            do_sample=request.temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency_ms = (time.perf_counter() - start) * 1000

    new_tokens = output_ids[0][input_ids.shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return GenerationResponse(
        text=text,
        prompt_tokens=input_ids.shape[1],
        completion_tokens=len(new_tokens),
        latency_ms=latency_ms,
    )

@app.get("/health")
async def health() -> dict:
    return {
        "status": "healthy",
        "gpu_memory_used_gb": torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0,
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)
```

---

## 10.5 Monitoring and Observability

### 10.5.1 Key Metrics to Track

```
LATENCY METRICS:
  - TTFT (Time to First Token): < 500ms target for interactive use
  - TBT (Time Between Tokens): < 50ms per token for streaming
  - P50, P95, P99 latency by request type

THROUGHPUT METRICS:
  - Tokens per second (TPS) total and per model
  - Requests per second (RPS)
  - Queue depth (length of pending requests)

QUALITY METRICS:
  - Hallucination rate (sampled + human review)
  - User feedback score (thumbs up/down)
  - Task completion rate

COST METRICS:
  - Cost per 1K tokens (compute cost)
  - GPU utilization % (should be > 80%)
  - Cache hit rate (for prefix caching)

SAFETY METRICS:
  - Refusal rate (policy violations)
  - Output toxicity rate (automated classification)
  - Prompt injection attempts detected
```

### 10.5.2 Prometheus + Grafana Metrics

```python
from prometheus_client import Counter, Histogram, Gauge, start_http_server
import time

# Define metrics
REQUEST_COUNT = Counter(
    "llm_requests_total", "Total inference requests",
    ["model", "status"]
)
LATENCY = Histogram(
    "llm_request_latency_seconds",
    "Request latency in seconds",
    ["model"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
)
TOKENS_GENERATED = Counter(
    "llm_tokens_generated_total", "Total tokens generated",
    ["model"]
)
GPU_MEMORY_USED = Gauge(
    "gpu_memory_used_bytes", "GPU memory used in bytes",
    ["gpu_id"]
)
QUEUE_DEPTH = Gauge("llm_queue_depth", "Current request queue depth")

class MetricsMiddleware:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def record_request(
        self,
        latency_s: float,
        tokens: int,
        success: bool,
    ) -> None:
        status = "success" if success else "error"
        REQUEST_COUNT.labels(model=self.model_name, status=status).inc()
        LATENCY.labels(model=self.model_name).observe(latency_s)
        if success:
            TOKENS_GENERATED.labels(model=self.model_name).inc(tokens)

    def update_gpu_metrics(self) -> None:
        import torch
        for i in range(torch.cuda.device_count()):
            GPU_MEMORY_USED.labels(gpu_id=str(i)).set(
                torch.cuda.memory_allocated(i)
            )
```

### 10.5.3 Structured Request Logging

```python
import json
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

@dataclass
class RequestLog:
    request_id: str
    timestamp: str
    model: str
    prompt_hash: str       # Hash for PII protection
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    temperature: float
    status: str
    user_id: str | None
    feedback: str | None   # Set asynchronously from user feedback

class RequestLogger:
    def __init__(self, log_dir: str = "./logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)

    def log(self, log: RequestLog) -> None:
        log_file = self.log_dir / f"{time.strftime('%Y-%m-%d')}.jsonl"
        with log_file.open("a") as f:
            f.write(json.dumps(asdict(log)) + "\n")

    def create_log(
        self,
        model: str,
        prompt: str,
        response: str,
        latency_ms: float,
        temperature: float,
        user_id: str | None = None,
    ) -> RequestLog:
        import hashlib
        return RequestLog(
            request_id=str(uuid.uuid4()),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            model=model,
            prompt_hash=hashlib.sha256(prompt.encode()).hexdigest()[:16],
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(response.split()),
            latency_ms=latency_ms,
            temperature=temperature,
            status="success",
            user_id=user_id,
            feedback=None,
        )
```

---

## 10.6 Drift Detection

Model drift occurs when the production data distribution diverges from the training distribution, degrading quality silently.

### 10.6.1 Input Distribution Monitoring

```python
from dataclasses import dataclass
import numpy as np
from scipy import stats

@dataclass
class DriftAlert:
    metric: str
    current_value: float
    baseline_value: float
    p_value: float
    severity: str

class InputDriftDetector:
    def __init__(self, baseline_logs: list[dict], window_size: int = 1000):
        self.baseline = baseline_logs
        self.window_size = window_size
        self.baseline_lengths = [l["prompt_tokens"] for l in baseline_logs]

    def detect(self, recent_logs: list[dict]) -> list[DriftAlert]:
        alerts = []
        recent_logs = recent_logs[-self.window_size:]
        
        # Check prompt length distribution drift
        recent_lengths = [l["prompt_tokens"] for l in recent_logs]
        stat, p_value = stats.ks_2samp(self.baseline_lengths, recent_lengths)
        
        if p_value < 0.01:  # Significant distribution shift
            alerts.append(DriftAlert(
                metric="prompt_length",
                current_value=float(np.mean(recent_lengths)),
                baseline_value=float(np.mean(self.baseline_lengths)),
                p_value=p_value,
                severity="high" if p_value < 0.001 else "medium",
            ))
        
        return alerts
```

### 10.6.2 Output Quality Monitoring

```python
class QualityMonitor:
    def __init__(
        self,
        baseline_quality_score: float,
        sample_rate: float = 0.05,
        alert_threshold: float = 0.1,
    ):
        self.baseline = baseline_quality_score
        self.sample_rate = sample_rate
        self.threshold = alert_threshold
        self.recent_scores: list[float] = []

    def should_sample(self) -> bool:
        import random
        return random.random() < self.sample_rate

    def add_score(self, score: float) -> None:
        self.recent_scores.append(score)
        if len(self.recent_scores) > 500:
            self.recent_scores.pop(0)

    def check_drift(self) -> dict:
        if len(self.recent_scores) < 50:
            return {"drift_detected": False, "reason": "Insufficient samples"}

        current_mean = np.mean(self.recent_scores)
        relative_drop = (self.baseline - current_mean) / self.baseline

        return {
            "drift_detected": relative_drop > self.threshold,
            "baseline_score": self.baseline,
            "current_score": current_mean,
            "relative_drop": relative_drop,
            "samples": len(self.recent_scores),
            "alert": relative_drop > self.threshold,
        }
```

---

## 10.7 Continuous Improvement Pipeline

```
┌────────────────────────────────────────────────────────────────────┐
│              CONTINUOUS IMPROVEMENT LOOP                           │
│                                                                    │
│  [Production Traffic]                                              │
│        │                                                           │
│        ▼                                                           │
│  [Request Logging] → Anonymized logs with feedback                │
│        │                                                           │
│        ▼                                                           │
│  [Sampling & Labeling] → 5-10% sampled for human review          │
│        │                                                           │
│        ▼                                                           │
│  [Error Analysis] → Categorize failures                           │
│        │                                                           │
│        ▼                                                           │
│  [Data Augmentation] → Generate new SFT/DPO examples for failures│
│        │                                                           │
│        ▼                                                           │
│  [Re-training] → Fine-tune on augmented dataset                  │
│        │                                                           │
│        ▼                                                           │
│  [A/B Evaluation] → Shadow test new model vs. current            │
│        │                                                           │
│        ▼                                                           │
│  [Staged Rollout] → 5% → 25% → 100% traffic                     │
│        │                                                           │
│        └─────────────── [Monitoring] ──────────────────────────→  │
└────────────────────────────────────────────────────────────────────┘
```

### Implementing A/B Traffic Splitting

```python
import hashlib
from enum import Enum

class ModelVariant(str, Enum):
    CONTROL = "control"     # Current production model
    TREATMENT = "treatment" # New candidate model

def assign_variant(
    user_id: str,
    treatment_fraction: float = 0.1,
) -> ModelVariant:
    """Deterministic assignment based on user_id hash."""
    hash_val = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
    bucket = hash_val % 100
    if bucket < int(treatment_fraction * 100):
        return ModelVariant.TREATMENT
    return ModelVariant.CONTROL

class ABRouter:
    def __init__(
        self,
        control_llm,
        treatment_llm,
        treatment_fraction: float = 0.1,
    ):
        self.models = {
            ModelVariant.CONTROL: control_llm,
            ModelVariant.TREATMENT: treatment_llm,
        }
        self.fraction = treatment_fraction

    def route(self, user_id: str, prompt: str) -> tuple[str, ModelVariant]:
        variant = assign_variant(user_id, self.fraction)
        response = self.models[variant].generate(prompt)
        return response, variant
```

---

## 10.8 Production Deployment Checklist

```
PRE-DEPLOYMENT:
  □ Load test: sustained 10× expected peak RPS for 30 minutes
  □ Latency SLOs defined: P50 < 500ms, P99 < 2s for typical requests
  □ Memory headroom: < 90% GPU memory at peak load
  □ Graceful shutdown: in-flight requests complete on SIGTERM
  □ Health check endpoints functional (/health, /ready)
  □ Rate limiting configured: per-user and global
  □ Authentication and authorization verified
  □ Output guardrails tested with adversarial inputs
  □ Hallucination rate measured on test set (< 10% target)
  □ Rollback procedure documented and tested

POST-DEPLOYMENT:
  □ Alerts configured: error rate, latency, GPU utilization
  □ Dashboard live: Grafana or equivalent
  □ Log sampling active: 5-10% for quality review
  □ User feedback collection enabled (thumbs up/down)
  □ Drift detection baseline established
  □ On-call runbook documented
  □ Model version pinned in all serving configs
```

---

## 10.9 Cost Optimization Strategies

| Strategy                   | Cost Reduction | Quality Impact | Complexity |
|----------------------------|----------------|----------------|------------|
| INT4 quantization (GPTQ)   | 40–60%         | 2–5%           | Medium     |
| Speculative decoding        | 30–50%         | None           | High       |
| Request batching            | 50–80%         | None           | Low        |
| KV cache quantization (FP8) | 30–40%         | < 1%           | Medium     |
| Smaller model (7B vs 70B)  | 70–90%         | 10–30%         | Low        |
| Spot/preemptible instances  | 60–80%         | None (with retry)| Medium   |
| Prefix caching              | 20–40%         | None           | Low        |
| Cascade routing             | 40–60%         | Minimal        | High       |

**Cascade routing:** Route simple queries to smaller/cheaper models; escalate to larger models only when needed:

```python
class CascadeRouter:
    SIMPLE_INDICATORS = [
        "what is", "define", "when was", "who is",
        "translate", "summarize in one sentence",
    ]

    def __init__(self, small_model, large_model, confidence_threshold: float = 0.8):
        self.small = small_model
        self.large = large_model
        self.threshold = confidence_threshold

    def route_and_generate(self, prompt: str) -> tuple[str, str]:
        is_simple = any(ind in prompt.lower() for ind in self.SIMPLE_INDICATORS)
        
        if is_simple:
            response = self.small.generate(prompt)
            model_used = "small"
        else:
            response = self.large.generate(prompt)
            model_used = "large"
        
        return response, model_used
```

---

## Module Interview Q&A — Deployment

**Q: What is PagedAttention and why does it dramatically improve serving throughput?**

A: Standard KV cache pre-allocates contiguous GPU memory equal to `max_seq_length × num_heads × d_head × 2 × dtype_bytes` per request — regardless of actual output length. For a 2048-token max with average 200-token outputs, 90% of allocated memory is wasted (internal fragmentation). PagedAttention (Kwon et al., 2023) divides KV cache into fixed-size "blocks" (pages) of 16 tokens each. A block table maps logical positions to physical pages — like OS virtual memory. Results: (1) near-zero fragmentation — only actually-generated tokens consume memory, (2) copy-on-write for parallel sampling (multiple beams share prefix pages), (3) 2–4× more concurrent requests per GPU at the same memory budget.

---

**Q: Explain continuous batching and how it differs from static batching.**

A: Static batching: wait until N requests arrive, pad all to the same length, process as a batch. Problems: (1) long requests block short ones from completing, (2) padding wastes compute, (3) GPU is idle waiting for batch to fill.

Continuous batching (Orca, 2022): the server maintains a running batch. When any request finishes (generates EOS), a new request immediately takes its slot — no waiting. This keeps the GPU continuously at high utilization. Results: 5–10× throughput improvement on heterogeneous workloads. vLLM and TGI both implement continuous batching by default.

---

**Q: What is speculative decoding and when does it not provide speedup?**

A: Speculative decoding uses a small draft model to generate K tokens, then the large verifier model accepts/rejects them in one parallel forward pass. Speedup comes from: (1) draft model is much faster than verifier, (2) verifier's parallel pass costs the same as one autoregressive step.

**When it does NOT provide speedup:**
- **Low acceptance rate:** If draft model is poor quality, most tokens are rejected. The overhead of running draft + verifier exceeds the gain. Acceptance rate needs to be >0.7 for positive speedup.
- **Short generations:** For responses < 20 tokens, setup overhead dominates.
- **Compute-bound serving:** If the verifier is already at peak GPU utilization with continuous batching, adding draft model overhead reduces overall throughput.
- **Mismatched tokenizers:** Draft and verifier MUST use the same tokenizer.

---

**Q: How do you implement zero-downtime deployment when updating a fine-tuned model?**

A: Blue-green deployment pattern:
```
Current state: 100% traffic → Blue (current model)

Step 1: Deploy Green (new model) alongside Blue
  - Same vLLM cluster config
  - Separate endpoint, not receiving traffic
  - Run smoke tests: 50 synthetic requests, verify quality

Step 2: Canary (5% traffic → Green)
  - Feature flag or load balancer weight: 5% to Green, 95% to Blue
  - Monitor for 1–24 hours: latency, error rate, CSAT
  - Automated rollback if: error_rate > 1% OR p99_latency > SLA

Step 3: Progressive rollout (5% → 25% → 50% → 100%)
  - Each step: 30 min observation window
  - Full rollout: Blue still running as immediate rollback target

Step 4: Decommission Blue (after 24h of full Green traffic)
  - Keep Blue checkpoint in S3 for 30 days (rollback option)
```

For LoRA adapters (much simpler): just swap the adapter file pointer — base model stays running, adapter swap is near-instantaneous (<100ms).

---

**Q: What is GPTQ quantization and how does it differ from bitsandbytes NF4?**

A: Both are post-training quantization (PTQ) techniques but work differently:
- **GPTQ (Frantar et al., 2022):** Layer-by-layer weight quantization using second-order information (Hessian). For each layer, minimizes `||WX - Q(W)X||²` where Q is the quantization function. Uses optimal rounding that minimizes task-specific reconstruction error. Typically 4-bit INT4. Supports efficient GPU kernels (ExLlama, ExLlama2). Used for inference only — no QLoRA-style training support.
- **bitsandbytes NF4:** Uses quantile-based levels optimal for Gaussian distributions (not task-optimized). Less accurate than GPTQ per bit, but supports gradient computation — enables QLoRA training. Used for training efficiency; often replaced by GPTQ for inference serving.

**Decision:** Training → QLoRA (NF4). Inference serving → GPTQ INT4 (better quality at same bit-width).

---

**Q: How do you detect and respond to model drift in production?**

A: Model drift: degradation in output quality due to changes in input distribution (concept drift) or shifts in what users find acceptable (preference drift). Detection:
1. **Input distribution monitoring:** Track embedding drift — compute cosine distance between recent input embeddings and training distribution embeddings. KS test on embedding clusters weekly.
2. **Output quality monitoring:** Track implicit signals (session length, re-queries, escalations), explicit signals (CSAT, thumbs down rate), automatic scores (LLM-judge on sampled 1% of outputs).
3. **Benchmark monitoring:** Re-run task-specific eval weekly on fixed holdout set. Regression > 5% triggers investigation.
4. **Response pattern monitoring:** Track response length distribution, refusal rate, topic distribution — sudden changes indicate drift.

Response: minor drift → queue for retraining. Major drift → immediate human review + potential rollback + emergency retraining.

---

**Q: What is the difference between tensor parallelism and pipeline parallelism for inference?**

A: 
- **Tensor Parallelism (TP):** Splits each weight matrix across GPUs within a layer. All GPUs participate in every token generation step. Requires NVLink (fast intra-node). Latency benefit: each forward pass is faster (distributed compute). Throughput: same. Best for: latency-sensitive applications, single-node deployments.
- **Pipeline Parallelism (PP):** Assigns consecutive layers to different GPUs. Token passes through each GPU's layers sequentially. Cross-GPU communication only between stage boundaries. Works with slower inter-node networking. Throughput benefit: can serve multiple requests in pipeline stages simultaneously. Latency overhead: pipeline stage handoffs add latency. Best for: throughput-maximization, multi-node deployments.

For inference serving: TP is preferred for latency-critical applications. PP is used when the model is too large for TP alone.

---

## System Design: High-Scale Production LLM Serving

**Problem:** "Design a serving system for a consumer LLM assistant with 5 million daily active users, SLA: p99 < 3 seconds, 99.9% uptime."

```
CAPACITY PLANNING:
  5M DAU × 5 queries/day = 25M queries/day
  Peak factor: 10× average → 250M/24h/3600 × 10 = ~2,900 QPS peak
  Average response: 300 tokens → 2,900 × 300 = 870,000 tok/s peak
  
  Per A100 80GB: ~2,000 tok/s (7B, GPTQ INT4, continuous batching)
  GPUs needed: 870,000 / 2,000 = 435 GPUs → round up to 512 GPUs (20% headroom)
  Estimated cost: 512 × $2/hr (spot) = $1,024/hr = ~$9M/year

ARCHITECTURE:

Global Load Balancing (AWS Route53 latency-based routing):
  - 3 regions: us-east-1, eu-west-1, ap-southeast-1
  - Route users to nearest region (< 50ms network latency)

Per-Region Architecture:
  ├── CDN + Semantic Cache (CloudFront + Redis)
  │     Cache hit rate target: 30% (repeated/similar queries)
  │     Cache: exact match (hash) + semantic (embedding similarity > 0.95)
  │     Hit: < 50ms response
  │
  ├── API Gateway (Kong/AWS API GW)
  │     - Rate limiting: 100 req/min per user, 10,000 req/min per tenant
  │     - Authentication (JWT) + authorization
  │     - Request validation + PII detection
  │
  ├── Inference Cluster (vLLM on A100)
  │     - Kubernetes with custom GPU autoscaler
  │     - Scale-up trigger: queue depth > 50 requests per pod
  │     - Scale-down: queue depth < 5 for 5 minutes
  │     - Min replicas: 20 (handles baseline 300 QPS, ensures fast scale-up)
  │     - Max replicas: 200
  │
  ├── Model Storage (EFS + S3)
  │     - Base model: EFS (NFS), shared across all pods (avoid repeated S3 downloads)
  │     - Adapter store: S3 (accessed per-request for multi-tenant)
  │
  └── Observability (Prometheus + Grafana + Datadog)
        - Metrics: RPS, p50/p95/p99 latency, error rate, GPU utilization, queue depth
        - Alerts: p99 > 2s (warn), p99 > 3s (page), error_rate > 0.1% (page)
        - Tracing: OpenTelemetry on 1% of requests (full distributed trace)

FAULT TOLERANCE:
  - Pod health checks: /health endpoint checked every 10s
  - GPU failure: Kubernetes automatically reschedules to healthy node
  - Region failure: Route53 health checks, automatic failover (< 60s)
  - Multi-AZ within each region: pods spread across 3 AZs
  - Circuit breaker: if downstream service fails, return cached fallback
  - Graceful degradation: cache-only mode if inference cluster overloaded

COST OPTIMIZATION:
  - Spot instances: 70% of fleet (3× cheaper, handle interruptions via fast restart)
  - On-demand: 30% (baseline guaranteed capacity)
  - Semantic cache: 30% cache hit rate saves 30% inference cost = ~$2.7M/year
  - Cascade routing: 40% of simple queries → small 1B model (10× cheaper)
    Total effective cost: ~$4M/year (vs $9M without optimization)

SLO TRACKING:
  - Error budget: 99.9% uptime = 8.7 hours downtime/year
  - Latency budget: p99 < 3s on 99.9% of requests
  - Burn rate alerts: if error budget consumed >5%/day → immediate incident
```

---

*Next: [11 — Case Studies](./11_case_studies.md)*
