# Module 12 — System Design & Interview Mastery

## Learning Objectives
- Design production-grade LLM fine-tuning systems end-to-end
- Explain every architectural decision with trade-off reasoning
- Solve 100+ interview questions at junior, senior, and staff engineer level
- Implement core algorithms from scratch with full derivations
- Debug and optimize real-world LLM fine-tuning failures

---

## Table of Contents
1. [Core Concepts Deep Dive](#1-core-concepts-deep-dive)
2. [System Design Walkthroughs](#2-system-design-walkthroughs)
3. [Implementation Deep Dives](#3-implementation-deep-dives)
4. [Interview Questions — All Levels](#4-interview-questions)
5. [Debugging & Failure Analysis](#5-debugging--failure-analysis)
6. [Coding Challenges](#6-coding-challenges)

---

## 1. Core Concepts Deep Dive

### 1.1 Scaled Dot-Product Attention

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

**Why `sqrt(d_k)`?** If Q, K entries ~ N(0,1), then `q·k` has variance `d_k`. Without scaling, softmax saturates → vanishing gradients. Dividing by `sqrt(d_k)` restores unit variance.

```python
import torch, torch.nn.functional as F, math

def scaled_dot_product_attention(Q, K, V, mask=None):
    """Q,K,V: (batch, heads, seq, d_k)"""
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = F.softmax(scores, dim=-1)
    weights = torch.nan_to_num(weights, nan=0.0)
    return torch.matmul(weights, V), weights

class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_q = torch.nn.Linear(d_model, d_model, bias=False)
        self.W_k = torch.nn.Linear(d_model, d_model, bias=False)
        self.W_v = torch.nn.Linear(d_model, d_model, bias=False)
        self.W_o = torch.nn.Linear(d_model, d_model, bias=False)
        self.drop = torch.nn.Dropout(dropout)

    def split(self, x):
        b, s, d = x.shape
        return x.view(b, s, self.n_heads, self.d_k).transpose(1, 2)

    def merge(self, x):
        b, h, s, d = x.shape
        return x.transpose(1, 2).contiguous().view(b, s, h * d)

    def forward(self, Q, K, V, mask=None):
        Q, K, V = self.split(self.W_q(Q)), self.split(self.W_k(K)), self.split(self.W_v(V))
        out, _ = scaled_dot_product_attention(Q, K, V, mask)
        return self.drop(self.W_o(self.merge(out)))
```

**Grouped Query Attention (GQA)** — Llama 2/3, Mistral:
- MHA: each head has own Q,K,V → highest quality, highest memory
- MQA: all heads share one K,V → lowest memory, lower quality
- GQA: groups share K,V → optimal balance; reduces KV cache by `n_heads/n_kv_heads`

```python
class GroupedQueryAttention(torch.nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        self.n_rep = n_heads // n_kv_heads
        self.d_k = d_model // n_heads
        self.W_q = torch.nn.Linear(d_model, n_heads * self.d_k, bias=False)
        self.W_k = torch.nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        self.W_v = torch.nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        self.W_o = torch.nn.Linear(d_model, d_model, bias=False)
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads

    def repeat_kv(self, x):
        b, h, s, d = x.shape
        return x.unsqueeze(2).expand(b, h, self.n_rep, s, d).reshape(b, h * self.n_rep, s, d)

    def forward(self, x, mask=None):
        b, s, _ = x.shape
        Q = self.W_q(x).view(b, s, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(b, s, self.n_kv_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(b, s, self.n_kv_heads, self.d_k).transpose(1, 2)
        K, V = self.repeat_kv(K), self.repeat_kv(V)
        out, _ = scaled_dot_product_attention(Q, K, V, mask)
        return self.W_o(out.transpose(1, 2).contiguous().view(b, s, -1))
```

---

### 1.2 LoRA — Full Mathematical Derivation

#### Why Full Fine-Tuning Is Expensive

For a weight matrix `W ∈ R^{d × k}`:
- Gradients: `4 × d × k bytes` (float32)
- Adam optimizer state: `8 × d × k bytes` (m + v, float32)
- For 7B model: gradients = 28 GB, optimizer states = 56 GB → **~112 GB total just for gradient/optimizer**

#### LoRA Core Insight

Hypothesis (Aghajanyan et al. 2020): weight updates `ΔW` during fine-tuning lie in a low-dimensional subspace.

```
W' = W₀ + ΔW = W₀ + B·A

B ∈ R^{d × r}  (down projection)
A ∈ R^{r × k}  (up projection)
r << min(d, k)  — intrinsic rank

Forward pass: h = W₀x + (α/r)·BAx
  α: scaling hyperparameter (α=r → scale=1, α=2r → scale=2)
  rsLoRA variant: scale = α/sqrt(r)  — better stability at high ranks

Initialization:
  A ~ N(0, σ²)   — Gaussian
  B = 0           — ensures ΔW=0 at step 0 (start identical to pretrained model)
```

**Parameter count comparison:**

| Method | Params for W ∈ R^{768×768} | Compression |
|--------|-----------------------------|-------------|
| Full FT | 589,824 | 1× |
| LoRA r=4 | 4 × (768+768) = 6,144 | 96× |
| LoRA r=16 | 16 × 1,536 = 24,576 | 24× |
| LoRA r=64 | 64 × 1,536 = 98,304 | 6× |

#### Which Layers to Target?

| Matrix | Function | Fine-Tune Priority | Reason |
|--------|----------|--------------------|--------|
| `q_proj`, `v_proj` | Query, Value | HIGH | Direct attention pattern modification |
| `k_proj` | Key | MEDIUM | Often less critical than Q/V |
| `o_proj` | Output projection | MEDIUM | Aggregates multi-head outputs |
| `gate_proj`, `up_proj`, `down_proj` | FFN/MLP | HIGH | Stores factual knowledge |
| Embedding, LM head | Token reps | LOW | Rarely needed |

**Rule of thumb:** Start with `q_proj + v_proj`. Add more modules if quality is insufficient.

```python
from peft import LoraConfig, get_peft_model, TaskType

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,              # effective scale = alpha/r = 2.0
    lora_dropout=0.05,
    target_modules="all-linear",  # apply to ALL Linear layers (recommended)
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    use_rslora=True,            # alpha/sqrt(r) — more stable at high ranks
    use_dora=False,             # DoRA: magnitude+direction decomposition
)
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
# trainable params: 41,943,040 || all params: 8,072,622,080 || trainable%: 0.52%
```

#### DoRA vs LoRA

DoRA decomposes each weight into **magnitude** scalar × **direction** matrix, then applies LoRA only to the direction. This matches full fine-tuning's update geometry more closely — consistently +1–2% quality at the same rank with ~1% more parameters. Use when quality is the priority.

---

### 1.3 QLoRA — Quantization Math and Memory Analysis

#### NF4 Quantization — Why It Beats Uniform Quantization

Neural network weights follow approximately Gaussian distributions. Standard uniform quantization over `[-max, max]` wastes levels on the sparsely populated extremes.

**NF4 (Normal Float 4):** uses 16 quantile levels with equal probability mass each:
```
Levels (scaled to [-1, 1]):
[-1.000, -0.696, -0.525, -0.395, -0.284, -0.185, -0.091, 0.000,
  0.080,  0.161,  0.246,  0.338,  0.441,  0.563,  0.723,  1.000]

These are Φ⁻¹((i+0.5)/16) for i in 0..15 — inverse CDF of N(0,1).
Each bucket captures exactly 6.25% of the Gaussian probability mass.
```

#### Double Quantization — Memory Math

```
Component                        Bits/param
─────────────────────────────────────────────
Base weights (NF4)               4.000
Block scaling constants          8 bits / 64 weights = 0.125
Level-2 constants (DQ)           8 bits / 256 constants = 0.031
─────────────────────────────────────────────
Total (NF4 + Double Quant)      ≈ 4.156 bits/param

7B model:  NF4+DQ = 3.6 GB   (vs BF16 = 14 GB  →  3.9× smaller)
13B model: NF4+DQ = 6.7 GB   (vs BF16 = 26 GB)
70B model: NF4+DQ = 35.8 GB  (vs BF16 = 140 GB → fits on 2×A100 80GB)
```

#### Full QLoRA Memory Budget for 7B Training (Single GPU)

| Component | Memory |
|-----------|--------|
| Base model (NF4+DQ) | ~3.6 GB |
| LoRA adapters (BF16, r=16) | ~0.3 GB |
| Gradients for adapters | ~0.3 GB |
| Optimizer states (paged AdamW) | ~1.2 GB |
| Activations (seq=2048, bs=2) | ~2.0 GB |
| **Total** | **~7.4 GB** |

Fits on a single RTX 4090 (24 GB) with 16 GB headroom for longer sequences.

```python
from transformers import BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,  # dequantize to BF16 for compute
    bnb_4bit_use_double_quant=True,          # quantize the scaling constants
)
```

**Critical implementation detail:** `bnb_4bit_compute_dtype=bfloat16` means weights are stored in NF4 but dequantized to BF16 for actual matrix multiplications — no quality loss from quantized compute, just memory savings from storage.

---

### 1.4 DPO — Loss Derivation from First Principles

#### Step 1: RLHF Optimal Policy (Closed Form)

The KL-constrained RL objective `max_π E[r(x,y)] - β·KL(π || π_ref)` has a closed-form solution:

```
π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp(r(x,y) / β)

where Z(x) = Σ_y π_ref(y|x)·exp(r(x,y)/β)  — normalizing partition function

Rearranging:  r(x,y) = β·log(π*(y|x)/π_ref(y|x)) + β·log Z(x)
```

#### Step 2: Substitute into Bradley-Terry Preference Model

```
P(y_w ≻ y_l | x) = σ(r(x,y_w) - r(x,y_l))
                  = σ(β[log(π(y_w|x)/π_ref(y_w|x)) - log(π(y_l|x)/π_ref(y_l|x))])

Key: Z(x) cancels! No need to compute the intractable partition function.
```

#### Step 3: DPO Training Objective

```
L_DPO = -E_{(x,y_w,y_l)~D}[
    log σ(β · [log(π_θ(y_w|x)/π_ref(y_w|x)) - log(π_θ(y_l|x)/π_ref(y_l|x))])
]
```

```python
import torch, torch.nn.functional as F

def compute_log_probs(model, input_ids, attention_mask, labels):
    """Average log-prob per completion token. Prompt tokens have labels=-100."""
    with torch.set_grad_enabled(model.training):
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, :-1].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    mask = (shift_labels != -100).float()
    lp = F.log_softmax(shift_logits, dim=-1).gather(
        2, shift_labels.clamp(min=0).unsqueeze(2)
    ).squeeze(2)
    return (lp * mask).sum(1) / mask.sum(1).clamp(min=1)

def dpo_loss(policy, ref_model, batch, beta=0.1, label_smoothing=0.0):
    pi_w  = compute_log_probs(policy,    batch['chosen_input_ids'],   batch['chosen_attention_mask'],   batch['chosen_labels'])
    pi_l  = compute_log_probs(policy,    batch['rejected_input_ids'], batch['rejected_attention_mask'], batch['rejected_labels'])
    with torch.no_grad():
        ref_w = compute_log_probs(ref_model, batch['chosen_input_ids'],   batch['chosen_attention_mask'],   batch['chosen_labels'])
        ref_l = compute_log_probs(ref_model, batch['rejected_input_ids'], batch['rejected_attention_mask'], batch['rejected_labels'])

    logits = (pi_w - pi_l) - (ref_w - ref_l)
    loss = (
        -F.logsigmoid(beta * logits) * (1 - label_smoothing)
        - F.logsigmoid(-beta * logits) * label_smoothing
    ).mean()

    return loss, {
        "reward/chosen":   (beta * (pi_w  - ref_w)).mean().item(),
        "reward/rejected": (beta * (pi_l  - ref_l)).mean().item(),
        "reward/margin":   (beta * logits).mean().item(),
        "reward/accuracy": (logits > 0).float().mean().item(),
    }
```

**DPO monitoring guide:**
- `reward/accuracy` → should increase toward 0.9+ monotonically
- `reward/margin` → should grow (larger = more confident)
- Accuracy stuck < 0.6 → increase `beta` (stronger KL constraint)
- Accuracy hits 1.0 early, then eval loss rises → decrease `beta` (overfitting)
- `reward/chosen` drops → model is forgetting how to produce chosen responses

#### RLHF vs DPO vs ORPO Comparison

| Dimension | RLHF (PPO) | DPO | ORPO |
|-----------|-----------|-----|------|
| Reward model needed | Yes | No | No |
| Reference model in memory | Yes | Yes | No |
| Training stages | 3 (SFT → RM → PPO) | 2 (SFT → DPO) | 1 (SFT+alignment) |
| Stability | Low (RL instability) | High | High |
| Quality ceiling | Highest | High | High |
| Compute cost | 3–4× | 1.5× | 1× |
| Best use case | SOTA alignment | Most production cases | Resource-constrained |

---

## 2. System Design Walkthroughs

### 2.1 Design: Production LLM Fine-Tuning Pipeline

**Problem:** "Design a system that continuously fine-tunes a 7B LLM on customer support conversations. Handle 10,000 new examples per day, A/B testing, and prevent regression on core capabilities."

#### Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                  DATA COLLECTION LAYER                        │
│  Conversations → Kafka → Human Review Queue → Label Store    │
│  (10k/day)        (topics)   (HITL pipeline)    (S3 + DDB)  │
└─────────────────────┬────────────────────────────────────────┘
                      ▼
┌──────────────────────────────────────────────────────────────┐
│                  DATA PROCESSING LAYER                        │
│  MinHash LSH Dedup → LLM Quality Filter (>7/10)             │
│  → ChatML Format → DVC Dataset Versioning                    │
└─────────────────────┬────────────────────────────────────────┘
                      ▼
┌──────────────────────────────────────────────────────────────┐
│                  TRAINING LAYER                               │
│  MLflow Registry → QLoRA Training (A100)                     │
│  → Checkpoint Store (S3) → Eval Harness (lm-eval + custom)  │
└─────────────────────┬────────────────────────────────────────┘
                      ▼
┌──────────────────────────────────────────────────────────────┐
│                  DEPLOYMENT LAYER                             │
│  Auto-eval Gate → Canary Deploy (1%) → A/B Router → vLLM    │
│  Rollback trigger: >5% CSAT drop OR >2% hallucination rate  │
└──────────────────────────────────────────────────────────────┘
```

#### Key Design Decisions

**Full FT vs LoRA vs QLoRA:**

| Approach | GPU Memory (7B) | Quality | Forgetting Risk | Update Frequency |
|----------|----------------|---------|----------------|-----------------|
| Full FT | ~80 GB (4×A100) | Highest | HIGH (needs replay) | Quarterly |
| LoRA r=64 | ~30 GB (2×A100) | High | LOW | Monthly |
| QLoRA r=16 | ~10 GB (1×A100) | Good | VERY LOW | Weekly |

**Chosen:** QLoRA for weekly cycles, full FT for quarterly major updates.

**Continual Learning — EWC Regularization:**

```python
class EWCTrainer:
    """
    Elastic Weight Consolidation prevents catastrophic forgetting.
    Adds: L_total = L_task + (λ/2) Σ F_i (θ_i - θ*_i)²
    F_i = diagonal Fisher information (how important each param is to old task).
    θ*_i = optimal params from previous training run.
    """
    def __init__(self, model, prev_task_dataloader, lambda_ewc=1000):
        self.lambda_ewc = lambda_ewc
        self.theta_star = {n: p.clone() for n, p in model.named_parameters()}
        self.fisher = self._compute_fisher(model, prev_task_dataloader)

    def _compute_fisher(self, model, dataloader):
        fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        model.eval()
        for batch in dataloader:
            model.zero_grad()
            model(**batch).loss.backward()
            for n, p in model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.pow(2) / len(dataloader)
        return fisher

    def ewc_penalty(self, model):
        return self.lambda_ewc / 2 * sum(
            (self.fisher[n] * (p - self.theta_star[n]).pow(2)).sum()
            for n, p in model.named_parameters()
        )

    def total_loss(self, model, batch):
        return model(**batch).loss + self.ewc_penalty(model)
```

**Evaluation Gates (all must pass before rollout):**
1. MMLU ≥ 95% of baseline — general knowledge preserved
2. Task-specific metric ≥ baseline + 5% — actual improvement
3. Hallucination rate ≤ baseline + 1% — measured with NLI classifier
4. p99 latency ≤ 2 seconds — serving SLA maintained
5. Safety red-team: 0 violations — curated adversarial test suite

---

### 2.2 Design: Scalable RAG System (Legal Research)

**Problem:** "Design a RAG system for a legal firm. 1M+ document corpus, accurate citations required, <3s response time."

#### Full Architecture

```
OFFLINE PIPELINE (nightly batch):
  Legal Docs (S3) → Semantic Chunking (512 tok, 64 overlap)
                  → BGE-M3 Embeddings (batch=256, GPU)
                  → Qdrant (HNSW index, m=16, ef=200)
                  → Elasticsearch (BM25 for keyword fallback)

ONLINE PIPELINE (<3s budget):
  Query
    ↓ HyDE: generate hypothetical ideal document (100ms)
    ↓ Hybrid Retrieval: Dense (orig + HyDE) + BM25, RRF fusion, top-100 (200ms)
    ↓ ColBERT Reranker: top-10 (300ms)
    ↓ LLM Generation: cite-then-generate format (1500ms)
    ↓ NLI Faithfulness Check (200ms)
      → score ≥ 0.85: return response
      → score < 0.85: return "insufficient evidence found"
```

#### Hybrid Retrieval with RRF Fusion

```python
class HybridRetriever:
    """Dense + BM25 retrieval fused with Reciprocal Rank Fusion (RRF)."""

    def __init__(self, vector_store, bm25_index, embedder, top_k=100):
        self.vector_store = vector_store
        self.bm25 = bm25_index
        self.embedder = embedder
        self.top_k = top_k

    def retrieve(self, query: str, k: int = 10) -> list:
        hyde_doc = self._generate_hypothetical_doc(query)

        dense_orig = self.vector_store.search(self.embedder.encode(query), k=self.top_k)
        dense_hyde = self.vector_store.search(self.embedder.encode(hyde_doc), k=self.top_k)
        sparse     = self.bm25.get_top_n(query.split(), self.top_k)

        fused = self._rrf([dense_orig, dense_hyde, sparse], k=60)
        return fused[:k]

    def _rrf(self, result_sets, k=60):
        """
        RRF score = Σ_{list} 1/(k + rank_in_list)
        k=60 is the standard constant (Cormack et al. 2009).
        Higher k → smoother combination; lower k → rank 1 dominates more.
        """
        scores, docs = {}, {}
        for result_list in result_sets:
            for rank, doc in enumerate(result_list, 1):
                did = doc['chunk_id']
                scores[did] = scores.get(did, 0) + 1.0 / (k + rank)
                docs[did] = doc
        return [
            {**docs[d], 'rrf_score': scores[d]}
            for d in sorted(scores, key=scores.__getitem__, reverse=True)
        ]

    def _generate_hypothetical_doc(self, query: str) -> str:
        """HyDE: hypothetical document embeddings — embed an ideal answer, not the question."""
        from openai import OpenAI
        r = OpenAI().chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user",
                       "content": f"Write a legal excerpt that directly answers: {query}"}],
            max_tokens=200, temperature=0.7,
        )
        return r.choices[0].message.content
```

**Chunking strategy for legal documents:**
- Use recursive semantic chunking: split at `\n\n`, then sentences, then words
- Maintain section/article headers as chunk metadata for citation
- Chunk size: 512 tokens with 64-token overlap (preserves cross-boundary context)
- Min chunk size: 128 tokens (discard too-short fragments)

---

### 2.3 Design: Multi-Tenant LLM Serving (LoRA Multiplexing)

**Problem:** "50 enterprise clients, each with a custom LoRA adapter on Llama 3-8B. 10,000 RPS, <500ms p99. Minimize GPU cost."

**Memory savings:**
```
Naive (50 full copies):   50 × 16 GB  = 800 GB GPU memory
LoRA multiplexing:         1 × 16 GB (base) + 50 × 0.05 GB (adapters) ≈ 18.5 GB
Savings:                   97.7%
```

#### GPU-Resident LRU Adapter Cache

```python
from collections import OrderedDict
import asyncio, torch

class LoRAAdapterCache:
    """
    Keeps N most-used adapters in GPU VRAM (LRU eviction).
    All adapters cached in CPU RAM as fallback.
    GPU miss latency: ~10ms (CPU→GPU copy). S3 miss: ~200ms.
    """
    def __init__(self, max_gpu=10):
        self.max_gpu = max_gpu
        self.gpu: OrderedDict = OrderedDict()   # LRU GPU cache
        self.cpu: dict = {}                      # all adapters in CPU RAM
        self._lock = asyncio.Lock()

    async def get(self, tenant_id: str) -> dict:
        async with self._lock:
            if tenant_id in self.gpu:
                self.gpu.move_to_end(tenant_id)
                return self.gpu[tenant_id]

            if tenant_id in self.cpu:
                weights = {k: v.cuda() for k, v in self.cpu[tenant_id].items()}
            else:
                weights = await self._load_s3(tenant_id)
                self.cpu[tenant_id] = {k: v.cpu() for k, v in weights.items()}

            if len(self.gpu) >= self.max_gpu:
                self.gpu.popitem(last=False)  # evict LRU
                torch.cuda.empty_cache()

            self.gpu[tenant_id] = weights
            return weights

    async def _load_s3(self, tenant_id):
        import boto3
        from safetensors.torch import load
        obj = boto3.client('s3').get_object(
            Bucket='lora-adapters', Key=f'{tenant_id}/adapter_model.safetensors'
        )
        return load(obj['Body'].read())
```

**Production: Use vLLM's built-in LoRA multiplexing:**
```bash
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-8B \
    --enable-lora \
    --max-loras 10 \           # GPU-resident adapters
    --max-cpu-loras 50 \       # CPU-cached adapters
    --max-lora-rank 64 \
    --tensor-parallel-size 2
```

**Routing architecture:**
```
Client Request (with tenant_id)
    → L7 Load Balancer (route by tenant_id hash → GPU group)
    → GPU Node (adapter cache lookup → apply adapter → generate)
    → Response
```

---

### 2.4 Design: Continuous Fine-Tuning Data Flywheel

**Problem:** "Self-improving system using production traffic. Prevent quality degradation, handle distribution shift, minimal human annotation."

```
Production LLM (vLLM)
        │ logs: prompt, response, signals
        ▼
SIGNAL COLLECTION
  Implicit: session continuation, copy-paste, follow-up
  Explicit: thumbs up/down, CSAT score, escalation
        │
        ▼
AUTOMATED LABELING PIPELINE
  Step 1: Rule filter — length, toxicity, language detect
  Step 2: LLM Judge (GPT-4o) — score 1–10, discard <7
  Step 3: Preference pairs — sample 3 responses, rank with reward model → (y_w, y_l)
  Step 4: Active learning — prioritize uncertain examples (low reward margin)
        │
        ▼  [trigger: 5,000 high-quality new examples]
TRAINING
  Method: QLoRA SFT + DPO
  Mix:    70% new data + 30% replay buffer (prevents forgetting)
  Time:   ~2h on 1×A100
        │
        ▼
EVALUATION GATES (automated, all must pass)
  ✓ Core benchmarks ≥ 98% of baseline
  ✓ Task metrics ≥ baseline + 2%
  ✓ Hallucination rate ≤ baseline + 0.5%
  ✓ Safety: 0 violations
        │ PASS            │ FAIL
        ▼                 ▼
  Canary 5% (24h)    Alert + human review
        │ stable
        ▼
  Full rollout → becomes new baseline
```

**Failure modes and mitigations:**
1. **Distribution shift amplification:** Model trained on its own outputs becomes increasingly biased. Fix: always include 30% human-curated seed data.
2. **Reward hacking in auto-labeling:** LLM judge scores fluent-but-wrong responses highly. Fix: validate judge on adversarial examples; spot-check 1% manually.
3. **Feedback loop collapse:** Homogeneous training data → monoculture outputs. Fix: measure semantic diversity; inject exploration via temperature sampling.
4. **Silent regression:** Topics not in recent traffic degrade undetected. Fix: continuous benchmark on fixed holdout covering all topics.

---

### 2.5 Design: High-Throughput LLM Inference (100K RPS)

**Problem:** "Design serving infrastructure for 100,000 RPS with <100ms p99 latency."

#### Cascade Routing Architecture

```
Incoming Request
        │
        ▼
Semantic Cache (Redis + embedding similarity)
  Hit (≈60% of traffic) → <5ms response
  Miss → continue
        │
        ▼
Complexity Classifier (tiny BERT, 2ms)
  Simple query → Small Model (1B) → ~20ms
  Complex query → Large Model (7B) → ~80ms
  Very complex → 70B model → ~500ms (premium tier only)
        │
        ▼
vLLM Cluster (A100 80GB)
  PagedAttention → near-zero KV cache fragmentation
  Continuous batching → no idle GPU time
  GPTQ INT4 → 2× throughput vs BF16
  Speculative decoding → 2–3× for long generations
```

**Capacity math:**
```
7B GPTQ INT4 + speculative decoding:
  ~2,000 tokens/sec/GPU (with batching)
  Average response: 200 tokens → 10 responses/sec/GPU

100,000 RPS with cascade routing (40% hit large model):
  40,000 RPS → large model: 40,000 / 10 = 4,000 GPUs
  Optimization: GPTQ + speculative + batching → effective 4,000 tokens/sec/GPU
  Revised: 40,000 / 20 = 2,000 A100s → $8M/month (negotiate reserved pricing)

Practical approach: Start with cascade routing + aggressive caching first.
Cache hit rate of 60–70% reduces large model load by 60–70%.
```

---

## 3. Implementation Deep Dives

### 3.1 Production SFT Training Script

```python
"""
production_sft.py — Complete QLoRA SFT with all best practices.

Key features:
  - NF4 + double quantization (QLoRA)
  - Flash Attention 2
  - Completion-only loss (prompt tokens masked)
  - Sequence packing (2–5× throughput improvement)
  - Cosine LR with warmup
  - Wandb logging + checkpoint resume
"""
from pathlib import Path
from typing import Optional
import torch, wandb
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    BitsAndBytesConfig, TrainingArguments,
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM


def load_qlora_model(model_id: str):
    """Load model in QLoRA configuration."""
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        device_map="auto",
        attn_implementation="flash_attention_2",   # requires flash-attn package
        use_cache=False,                            # required for gradient checkpointing
    )
    model = prepare_model_for_kbit_training(
        model,
        gradient_checkpointing_kwargs={"use_reentrant": False},  # better memory efficiency
    )
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules="all-linear",               # apply to all Linear layers
        bias="none", task_type="CAUSAL_LM",
        use_rslora=True,                           # alpha/sqrt(r) scaling
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    return model, tokenizer, lora_cfg


def prepare_dataset(train_file: str, tokenizer, max_seq_length: int = 2048):
    """Load, format, and filter dataset."""
    raw = load_dataset("json", data_files={"train": train_file}, split="train")

    def apply_chat_template(ex):
        return {"text": tokenizer.apply_chat_template(
            ex["messages"], tokenize=False, add_generation_prompt=False
        )}

    dataset = raw.map(apply_chat_template, remove_columns=raw.column_names, num_proc=4)
    # Filter: discard too-short (noise) and too-long (truncation waste) examples
    dataset = dataset.filter(
        lambda x: 128 <= len(tokenizer.encode(x["text"])) <= max_seq_length,
        num_proc=4
    )
    return dataset


def train(model_id: str, train_file: str, output_dir: str,
          epochs: int = 3, resume_from: Optional[str] = None):
    wandb.init(project="llm-finetuning", config={"model": model_id})

    model, tokenizer, peft_config = load_qlora_model(model_id)
    dataset = prepare_dataset(train_file, tokenizer)

    # DataCollatorForCompletionOnlyLM: sets labels=-100 for prompt tokens.
    # Only the assistant response contributes to the loss — critical for instruction tuning!
    # Without this, the model also learns to reproduce the prompt, wasting capacity.
    response_template = "<|start_header_id|>assistant<|end_header_id|>"  # Llama 3 format
    collator = DataCollatorForCompletionOnlyLM(response_template, tokenizer=tokenizer)

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,           # effective batch = 4×4 = 16
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,                        # 3% of steps for warmup
        bf16=True,
        optim="paged_adamw_32bit",               # optimizer states in paged CPU memory
        gradient_checkpointing=True,             # recompute activations on backward
        logging_steps=10,
        eval_strategy="no",
        save_steps=200,
        save_total_limit=3,
        report_to="wandb",
        dataloader_num_workers=4,
    )

    trainer = SFTTrainer(
        model=model, args=args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
        data_collator=collator,
        dataset_text_field="text",
        max_seq_length=2048,
        packing=True,                            # pack multiple examples per sequence
    )
    trainer.train(resume_from_checkpoint=resume_from)

    # Save LoRA adapter weights
    out = Path(output_dir)
    trainer.save_model(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))

    # Merge adapter into base weights for deployment (eliminates PEFT dependency)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(out / "merged"), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(out / "merged"))
    wandb.finish()
    print(f"Training complete. Adapter: {out}/adapter, Merged: {out}/merged")
```

### 3.2 Custom DPO Training Loop

```python
"""
dpo_trainer.py — DPO fine-tuning implementation with monitoring and early stopping.
"""
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import PeftModel
import wandb

class DPOTrainer:
    def __init__(
        self,
        policy_model,
        ref_model,
        tokenizer,
        train_dataloader: DataLoader,
        eval_dataloader: DataLoader,
        beta: float = 0.1,
        learning_rate: float = 5e-5,
        num_epochs: int = 1,
        max_grad_norm: float = 1.0,
    ):
        self.policy = policy_model
        self.ref    = ref_model
        self.tok    = tokenizer
        self.train_dl = train_dataloader
        self.eval_dl  = eval_dataloader
        self.beta = beta
        self.max_grad_norm = max_grad_norm

        # Freeze reference model completely
        for p in self.ref.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=learning_rate, betas=(0.9, 0.999), weight_decay=0.01
        )
        total_steps = len(train_dataloader) * num_epochs
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(0.03 * total_steps),
            num_training_steps=total_steps
        )

    def _compute_log_probs(self, model, batch, key_prefix: str) -> torch.Tensor:
        out = model(
            input_ids=batch[f'{key_prefix}_input_ids'],
            attention_mask=batch[f'{key_prefix}_attention_mask'],
        )
        shift_logits = out.logits[:, :-1].contiguous()
        shift_labels = batch[f'{key_prefix}_labels'][:, 1:].contiguous()
        mask = (shift_labels != -100).float()
        import torch.nn.functional as F
        lp = F.log_softmax(shift_logits, dim=-1).gather(
            2, shift_labels.clamp(min=0).unsqueeze(2)
        ).squeeze(2)
        return (lp * mask).sum(1) / mask.sum(1).clamp(min=1)

    def _dpo_step(self, batch):
        pi_w = self._compute_log_probs(self.policy, batch, 'chosen')
        pi_l = self._compute_log_probs(self.policy, batch, 'rejected')
        with torch.no_grad():
            ref_w = self._compute_log_probs(self.ref, batch, 'chosen')
            ref_l = self._compute_log_probs(self.ref, batch, 'rejected')

        logits = (pi_w - pi_l) - (ref_w - ref_l)
        import torch.nn.functional as F
        loss = -F.logsigmoid(self.beta * logits).mean()
        accuracy = (logits > 0).float().mean()
        margin = (self.beta * logits).mean()
        return loss, accuracy.item(), margin.item()

    def train_epoch(self, epoch: int):
        self.policy.train()
        total_loss = 0
        for step, batch in enumerate(self.train_dl):
            batch = {k: v.to('cuda') for k, v in batch.items()}
            loss, acc, margin = self._dpo_step(batch)

            (loss / self.max_grad_norm).backward() if False else loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

            total_loss += loss.item()
            if step % 10 == 0:
                wandb.log({
                    "train/loss": loss.item(),
                    "train/reward_accuracy": acc,
                    "train/reward_margin": margin,
                    "train/lr": self.scheduler.get_last_lr()[0],
                    "epoch": epoch, "step": step,
                })
        return total_loss / len(self.train_dl)

    @torch.no_grad()
    def evaluate(self):
        self.policy.eval()
        losses, accs = [], []
        for batch in self.eval_dl:
            batch = {k: v.to('cuda') for k, v in batch.items()}
            loss, acc, _ = self._dpo_step(batch)
            losses.append(loss.item())
            accs.append(acc)
        return {"eval/loss": sum(losses)/len(losses), "eval/accuracy": sum(accs)/len(accs)}

    def train(self):
        best_eval_acc = 0
        for epoch in range(1, 10):
            train_loss = self.train_epoch(epoch)
            eval_metrics = self.evaluate()
            wandb.log({"epoch": epoch, **eval_metrics})

            if eval_metrics["eval/accuracy"] > best_eval_acc:
                best_eval_acc = eval_metrics["eval/accuracy"]
                self.policy.save_pretrained("./dpo_best")
            print(f"Epoch {epoch}: loss={train_loss:.4f}, eval_acc={eval_metrics['eval/accuracy']:.4f}")
```

### 3.3 Evaluation Harness

```python
"""
evaluate.py — Comprehensive evaluation: benchmarks, latency, hallucination rate.
"""
import time, subprocess, json
from typing import List, Dict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


class ModelEvaluator:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

    def run_benchmarks(self, tasks=("mmlu", "hellaswag", "arc_challenge")) -> Dict:
        """Standard benchmarks via lm-evaluation-harness."""
        results = {}
        for task in tasks:
            subprocess.run([
                "lm_eval", "--model", "hf",
                "--model_args", f"pretrained={self.model_path},dtype=bfloat16",
                "--tasks", task, "--device", "cuda",
                "--batch_size", "auto", "--output_path", f"/tmp/{task}.json",
            ], check=True)
            results[task] = json.load(open(f"/tmp/{task}.json"))["results"][task]
        return results

    def benchmark_latency(self, prompts: List[str], max_new_tokens: int = 256) -> Dict:
        """Measure generation latency percentiles."""
        pipe = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)
        latencies = []
        for p in prompts:
            t0 = time.perf_counter()
            pipe(p, max_new_tokens=max_new_tokens, do_sample=False, return_full_text=False)
            latencies.append(time.perf_counter() - t0)
        s, n = sorted(latencies), len(latencies)
        return {"p50": s[n//2], "p95": s[int(n*0.95)], "p99": s[int(n*0.99)],
                "mean": sum(latencies)/n}

    def hallucination_rate(self, qa_pairs: List[Dict],
                            nli_model="cross-encoder/nli-deberta-v3-base") -> Dict:
        """
        Measure hallucination rate via NLI faithfulness scoring.
        A response is hallucinated if NLI(context, response) == CONTRADICTION.
        """
        from transformers import pipeline as hf_pipe
        nli = hf_pipe("zero-shot-classification", model=nli_model, device=0)
        gen = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)
        n_hallucinated = 0
        for item in qa_pairs:
            prompt = f"Context: {item['context']}\nQuestion: {item['question']}\nAnswer:"
            response = gen(prompt, max_new_tokens=200, do_sample=False,
                           return_full_text=False)[0]["generated_text"]
            result = nli(item['context'],
                         candidate_labels=["entailment", "contradiction", "neutral"],
                         hypothesis_template="{}")
            scores = dict(zip(result["labels"], result["scores"]))
            if scores.get("contradiction", 0) > 0.5:
                n_hallucinated += 1
        return {
            "hallucination_rate": n_hallucinated / len(qa_pairs),
            "faithful_rate": 1 - n_hallucinated / len(qa_pairs),
            "n_evaluated": len(qa_pairs),
        }

    def gate_check(self, baseline_results: Dict, thresholds: Dict) -> Dict:
        """
        Auto-eval gate: returns pass/fail per criterion.
        thresholds = {
            "mmlu": {"min_relative": 0.95},   # at least 95% of baseline
            "task_metric": {"min_absolute": 0.80},
            "hallucination_rate": {"max_absolute": 0.05},
        }
        """
        results = {}
        current_results = self.run_benchmarks(list(thresholds.keys()))
        for metric, cfg in thresholds.items():
            if "min_relative" in cfg:
                ratio = current_results.get(metric, 0) / baseline_results.get(metric, 1)
                results[metric] = {"pass": ratio >= cfg["min_relative"], "ratio": ratio}
            elif "max_absolute" in cfg:
                val = current_results.get(metric, 1.0)
                results[metric] = {"pass": val <= cfg["max_absolute"], "value": val}
        all_pass = all(r["pass"] for r in results.values())
        return {"all_pass": all_pass, "details": results}
```

### 3.4 LoRA Weight Merging (Deployment Without PEFT)

```python
def merge_lora_into_base(base_state_dict: dict, lora_state_dict: dict,
                          lora_alpha: int, lora_r: int) -> dict:
    """
    Merge LoRA adapter weights into base model weights.
    W_merged = W_base + (alpha/r) * B @ A

    This eliminates the PEFT dependency at inference time,
    making the merged model a standard HuggingFace model.
    """
    import copy
    merged = copy.deepcopy(base_state_dict)
    scale = lora_alpha / lora_r
    n_merged = 0

    for key in lora_state_dict:
        if "lora_A" not in key:
            continue
        # Derive base weight key from lora_A key
        base_key = (key
            .replace("lora_A.default.weight", "weight")
            .replace("base_model.model.", ""))
        B_key = key.replace("lora_A", "lora_B")

        if base_key not in merged or B_key not in lora_state_dict:
            continue

        A = lora_state_dict[key]        # (r, k)
        B = lora_state_dict[B_key]      # (d, r)
        delta_W = scale * (B.float() @ A.float())  # (d, k)

        orig_dtype = merged[base_key].dtype
        merged[base_key] = (merged[base_key].float() + delta_W).to(orig_dtype)
        n_merged += 1

    print(f"Merged {n_merged} LoRA weight matrices into base model.")
    return merged
```

---

## 4. Interview Questions

### 4.1 Foundations — Junior / Mid Level

**Q1: What is the difference between pretraining and fine-tuning?**

**A:** Pretraining learns general representations from massive corpora via self-supervised objectives (next-token prediction). The model learns language, facts, and reasoning patterns. Fine-tuning adapts those representations to a specific task using smaller curated data with supervision or preferences. Key point: fine-tuning without a good base model gives poor results — you cannot fine-tune your way out of a weak pretrained model. The quality ceiling of fine-tuning is bounded by the base model's capabilities.

---

**Q2: Why does catastrophic forgetting happen and how do you mitigate it?**

**A:** Gradient descent updates all weights toward the new task objective without constraint, overwriting weights critical for previous tasks. Mitigations:
- **LoRA/PEFT:** Base weights frozen → old knowledge preserved by construction
- **Replay buffers:** Mix 10–30% old-task examples into every training batch
- **EWC:** Regularize against changes to high-Fisher-information parameters: `L = L_task + λ Σ F_i(θ_i - θ*_i)²`
- **Low learning rate:** Smaller steps → slower overwriting

---

**Q3: What is gradient accumulation and why is it used?**

**A:** Runs N forward/backward passes, accumulates gradients, then performs one optimizer step — simulating `N × per_device_batch_size` effective batch without the memory overhead. A 7B model that only fits 2 samples per GPU with `gradient_accumulation_steps=8` achieves an effective batch of 16. This stabilizes training (smaller batches → noisier gradients → harder convergence).

---

**Q4: Explain SFT vs RLHF vs DPO. When would you use each?**

**A:**
- **SFT:** Cross-entropy on (prompt, response) pairs. Fast, simple, but only shows positive examples; doesn't explicitly teach what to avoid. Use for: initial instruction following, domain adaptation.
- **RLHF:** Train reward model from human preferences, optimize policy via PPO. Maximally flexible but complex — reward hacking, instability, high compute. Use for: state-of-the-art alignment with large budget.
- **DPO:** Reformulates RLHF as supervised learning on preference pairs. No reward model, no RL loop. Nearly same quality as RLHF, much simpler. Use for: most practical alignment scenarios.

---

**Q5: What is the KL divergence penalty in RLHF and why is it needed?**

**A:** `β·KL(π_θ || π_ref)` penalizes the policy for deviating from the SFT reference model. Without it, the model "reward hacks" — produces nonsensical outputs that score high on the reward model but are meaningless to humans. `β` controls the trade-off: low β = more optimization toward reward (risk of hacking), high β = stay close to SFT model (less alignment gain).

---

**Q6: How does sequence packing work and why does it improve throughput?**

**A:** Standard batching pads shorter sequences to the batch's max length — wasting compute on pad tokens. Packing concatenates multiple short examples (separated by EOS) into one fixed-length context window. A 2048-token window with 200-token average examples holds ~10 examples vs 1 in naive batching. TRL's `SFTTrainer(packing=True)` handles this automatically, giving 2–5× throughput improvement on short-sequence datasets.

---

**Q7: What is the difference between LoRA and full fine-tuning from a gradient flow perspective?**

**A:** In full fine-tuning, every parameter is in the computation graph and receives gradients. In LoRA, base weights `W₀` have `requires_grad=False` — gradients flow through `W₀x + BAx` but only `∂L/∂A` and `∂L/∂B` are computed and stored. This reduces gradient memory from O(d×k) to O(r(d+k)) per layer — a 24–96× reduction depending on rank.

---

**Q8: What is perplexity and what does it tell you?**

**A:** Perplexity = `exp(-1/N Σ log P(wᵢ|w<ᵢ))`. It measures how "surprised" a model is by a test corpus — lower = better language model fit. Perplexity X means the model is as uncertain as uniformly choosing among X words at each step.

Useful for: comparing models on the same tokenizer, tracking training convergence.
Not useful for: instruction following quality, hallucination detection, or comparing models with different tokenizers (tokenization directly affects perplexity values).

---

**Q9: Explain Flash Attention and why it matters.**

**A:** Standard attention materializes the full `(seq × seq)` attention matrix in GPU HBM — O(N²) memory. Flash Attention uses tiling: processes attention in blocks that fit in SRAM (fast on-chip cache), never materializing the full matrix. Benefits:
- Memory: O(N) instead of O(N²) → enables much longer sequences
- Speed: 2–4× faster (SRAM ~19TB/s vs HBM ~2TB/s bandwidth)
- Enables gradient checkpointing synergy: backward pass recomputes attention cheaply

---

**Q10: What is the purpose of the warmup phase in LR scheduling?**

**A:** At initialization, LoRA adapter weights are freshly initialized — taking large gradient steps immediately causes noisy, destabilizing updates. Warmup linearly increases LR from ~0 to target over `warmup_ratio × total_steps` (typically 3–5%). This allows the optimizer's moment estimates to stabilize before taking large steps. Without warmup, early training loss spikes are common, sometimes causing permanent divergence.

---

**Q11: What happens if you include prompt tokens in the training loss?**

**A:** The model wastes capacity learning to reproduce the input prompt (which is fixed and deterministic from the tokenizer's perspective). This dilutes the gradient signal for the actual task (the response). The model may also overfit to prompt phrasing. Fix: use `DataCollatorForCompletionOnlyLM` to set labels=-100 for all prompt tokens, so cross-entropy is computed only over response tokens.

---

**Q12: What is the difference between BF16 and FP16 for training?**

**A:**
- **FP16:** 1 sign + 5 exponent + 10 mantissa bits. Dynamic range ≈ 65,504. Requires loss scaling to prevent underflow/overflow. Common cause of NaN losses.
- **BF16:** 1 sign + 8 exponent + 7 mantissa bits. Same dynamic range as FP32 (≈ 3.4×10³⁸). No loss scaling needed. Lower precision (7 vs 10 mantissa bits) but this rarely matters for training.

**Practical rule:** Always use BF16 if your hardware supports it (A100, H100, RTX 3090/4090). Use FP16 only on older GPUs (V100) that lack BF16 support, and enable gradient scaling.

---

**Q13: How do you handle very long training sequences that exceed GPU memory?**

**A:** In order of preference:
1. **Gradient checkpointing:** Recompute activations during backward instead of storing them. Saves ~60–70% activation memory at ~33% compute overhead.
2. **Flash Attention 2:** Reduces attention memory from O(N²) to O(N).
3. **Sequence chunking / SPDP:** Split long sequences across multiple GPUs along the sequence dimension.
4. **Reduce batch size + increase gradient accumulation:** Keeps effective batch size constant.
5. **Truncation:** Last resort — truncate sequences with right-side truncation (keeps beginning of context).
6. **Sliding window attention (Longformer/Mistral):** Attend only within a local window, reducing complexity.

---

**Q14: What does `use_cache=False` do and when must you set it?**

**A:** `use_cache=True` enables the KV cache for autoregressive generation (avoids recomputing attention for past tokens). But during training with gradient checkpointing, the KV cache conflicts with the checkpointing mechanism — the model cannot recompute activations correctly because cached states are stale. You must set `use_cache=False` whenever `gradient_checkpointing=True`. Forgetting this causes a warning and then incorrect gradients.

---

**Q15: What is the purpose of `bnb_4bit_use_double_quant=True`?**

**A:** QLoRA uses block-wise quantization: each block of 64 weights has a scaling constant `c` stored in FP32 (adding `32/64 = 0.5 bits/param` overhead). Double quantization quantizes these scaling constants themselves into 8-bit, reducing overhead from 0.5 to ~0.125 bits/param. For a 7B model this saves ~7B × 0.375 bits / 8 ≈ 0.3 GB — a small but free improvement.

---

### 4.2 Advanced / Senior Level

**Q16: How would you diagnose a sudden training loss spike mid-training?**

**A:** Systematic diagnosis:
1. **Check gradient norms** in wandb: `trainer/grad_norm`. A spike matches a large-gradient batch.
2. **Identify the offending batch:** Log `trainer/global_step` and match to the dataset example. Common culprits: very long sequences, unusual formatting, corrupted examples.
3. **Check for NaN/Inf:** Add `torch.autograd.set_detect_anomaly(True)` temporarily.
4. **Verify gradient clipping:** If `max_grad_norm` is not set, add `max_grad_norm=1.0`.
5. **Check LR schedule:** Was there a scheduler step that jumped the LR? Plot the LR curve.
6. **Root cause:** Most common — a few corrupted or extreme-distribution training examples. Filter them and restart.

---

**Q17: Explain the trade-off between LoRA rank and quality.**

**A:**

| Rank | Use Case | Quality | Memory | Overfitting Risk |
|------|----------|---------|--------|-----------------|
| r=4 | Simple classification, extreme memory constraint | Lower | Minimal | Low |
| r=16 | General instruction tuning (default) | Good | Low | Low |
| r=32–64 | Complex domain adaptation | High | Medium | Medium |
| r=128+ | Full fine-tuning approximation | Very High | High | High |

Higher rank → more trainable params → more capacity → better quality, but: more GPU memory, slower training, higher overfitting risk on small datasets. Rule: start at r=16, evaluate; if quality insufficient, double rank and re-evaluate.

---

**Q18: Why use `paged_adamw_32bit` for QLoRA training?**

**A:** Standard AdamW stores two 32-bit tensors per parameter (momentum m, variance v). For 41M LoRA params, that's ~330 MB — manageable. However, during the optimizer step, all optimizer states must be in GPU VRAM simultaneously. For larger ranks or multiple adapters, this can trigger OOM at the optimizer step specifically. `paged_adamw_32bit` keeps optimizer states in CPU RAM as "paged" memory (like OS virtual memory) and loads them into GPU only for the update step — preventing OOM at the cost of ~10ms latency per step.

---

**Q19: What is rank-stabilized LoRA (rsLoRA) and when would you use it?**

**A:** Standard LoRA scales the adapter output by `α/r`. As r increases, this scale changes — meaning different ranks need different learning rates to compensate. rsLoRA replaces this with `α/sqrt(r)`, keeping the adapter's contribution constant regardless of rank. Without rsLoRA, high-rank LoRA (r=64, 128) requires careful LR tuning. With rsLoRA, you can sweep ranks without retuning LR. Use it whenever experimenting with rank, or when using r≥32.

---

**Q20: How do you handle class imbalance in instruction fine-tuning datasets?**

**A:** Instruction datasets often have skewed task distributions (80% QA, 5% coding). Strategies:
1. **Per-task sampling weights:** `datasets.interleave_datasets(datasets, probabilities=[0.2, 0.2, ...])`
2. **Over-sampling rare tasks:** Repeat rare examples N times in the dataset
3. **Loss weighting:** Increase cross-entropy loss weight for rare-task examples
4. **Monitor per-task perplexity:** Log loss separately per task category — catch silent regression
5. **Stratified sampling:** Ensure eval set covers all tasks proportionally

---

**Q21: Explain the difference between DoRA and LoRA.**

**A:** DoRA (Weight-Decomposed LoRA) decomposes each weight as `W = ||W|| × (W/||W||)` — magnitude scalar × direction matrix — then applies LoRA only to the direction component while magnitude is a learnable scalar. This better matches the update pattern of full fine-tuning (which updates both magnitude and direction) compared to standard LoRA (which updates in an unconstrained low-rank subspace). DoRA consistently outperforms LoRA at the same rank by 1–2% with ~1% extra parameters. Use when quality is the top priority.

---

**Q22: How does vLLM's PagedAttention reduce KV cache waste?**

**A:** Standard KV cache pre-allocates contiguous GPU memory for each sequence's maximum length. When sequences complete early or vary in length, much of this allocation is wasted (often >50% internal fragmentation). PagedAttention adapts OS virtual memory paging: divides KV cache into fixed-size blocks (pages), each holding KV vectors for a fixed number of tokens. A block table maps each sequence's logical token positions to physical pages — which need not be contiguous. Benefits:
- Near-zero fragmentation → more sequences fit in memory → higher throughput
- Copy-on-write for parallel sampling (shared prefix pages)
- Dynamic allocation → no need to reserve maximum-length memory upfront

---

**Q23: What is speculative decoding and how does it improve throughput?**

**A:** Autoregressive LLM inference generates one token per forward pass — the compute bottleneck. Speculative decoding uses a small fast "draft" model to generate K tokens, then runs the large "verifier" model once to accept/reject them in parallel:

1. Draft model generates tokens t₁, ..., tₖ (fast)
2. Verifier runs one forward pass, computes P_verifier(tᵢ|t<ᵢ) for all K tokens simultaneously
3. Accept tᵢ if `U[0,1] < P_verifier(tᵢ)/P_draft(tᵢ)`, reject on first failure
4. Regenerate from rejection point

Speedup: 2–3× for long outputs when draft acceptance rate is high. Key requirement: draft and verifier must share the same tokenizer. Example: Llama 3-8B as draft for Llama 3-70B verifier.

---

**Q24: What is ORPO and how does it differ from DPO?**

**A:** ORPO (Odds-Ratio Preference Optimization) combines SFT and alignment into a single stage:
```
L_ORPO = L_SFT + λ · L_OR
L_OR = -log σ(log(odds_ratio(y_w|x)) - log(odds_ratio(y_l|x)))
```

Key differences from DPO:
- **No reference model** needed (DPO requires a frozen reference model in memory — 2× GPU memory)
- **Single training stage** (DPO requires SFT first, then DPO)
- **Lower memory** — only one model in memory
- Trade-off: ORPO may underperform DPO on complex preference distributions

---

**Q25: How do you choose between full FT and PEFT for production?**

**A:** Decision framework:

| Factor | Full Fine-Tuning | PEFT (LoRA/QLoRA) |
|--------|-----------------|-------------------|
| Dataset size | >100K examples | <100K examples |
| GPU budget | 4–8× A100 | 1–2 GPUs |
| Update frequency | Rare (quarterly) | Frequent (weekly) |
| Quality requirement | Maximum (baseline-setting) | Good to great |
| Serving infrastructure | Maintain full model copies | Shared base + small adapters |
| Catastrophic forgetting risk | High | Very low |

General rule: Start with QLoRA. Only upgrade to full FT if quality is provably insufficient after sweeping LoRA rank and hyperparameters.

---

**Q26: What is Flash Attention 3 and how does it differ from FA2?**

**A:** FA2 optimized for A100 GPUs using CUDA async copy + pipeline between compute and I/O. FA3 targets H100 GPUs specifically:
- Exploits H100's new FP8 hardware (FA2 only supports FP16/BF16)
- Uses H100's Tensor Memory Accelerator (TMA) for asynchronous tiling
- Asynchronous softmax computation overlapped with GEMM
- ~1.5–2× faster than FA2 on H100 for the same problem

---

**Q27: Explain Mixture-of-Experts (MoE) and its fine-tuning challenges.**

**A:** MoE replaces each dense FFN layer with N expert FFNs + a router that selects K experts per token (top-K routing). Only K/N fraction of parameters are active per forward pass — enabling much larger models at constant compute. Examples: Mixtral 8×7B (8 experts, 2 active, effective compute = 12B but 45B params).

Fine-tuning challenges:
1. **Load balancing:** If routing collapses (one expert handles all tokens), training diverges. Use auxiliary load-balancing loss.
2. **Expert specialization:** Pre-trained experts have specializations; LoRA must target each expert separately.
3. **Memory:** All experts must fit in GPU memory even if only K are active.
4. **Distributed training:** Different experts may be on different devices, requiring expert parallelism.

---

**Q28: How do you implement length normalization in beam search?**

**A:** Without normalization, beam search strongly prefers shorter sequences because log-probability is additive — longer sequences accumulate more (negative) log-prob terms. Length normalization divides the score by `length^α`:
```
score(hypothesis) = (1/length^α) × Σ log P(tᵢ|t<ᵢ)
```
- `α=0`: no normalization (biases toward short)
- `α=0.6–0.7`: typical for machine translation (balances precision/completeness)
- `α=1.0`: full normalization (equivalent to average log-prob)

---

**Q29: What is the alignment tax and how do you minimize it?**

**A:** The "alignment tax" refers to the quality degradation on general benchmarks (MMLU, HumanEval) that occurs when SFT/RLHF is applied. The model trades some general capability for instruction following and safety. Minimizations:
1. **High-quality SFT data:** Curate <10K excellent examples rather than 100K mediocre ones
2. **Conservative RLHF:** Use small β in KL penalty (not too far from SFT)
3. **DPO with label smoothing:** Prevents overconfident preference learning
4. **Constitutional AI / RLAIF:** Reduces human annotation noise
5. **Monitor benchmark regression:** Track MMLU etc. throughout alignment training; stop if degradation exceeds threshold

---

**Q30: What is the difference between intrinsic and extrinsic hallucinations?**

**A:**
- **Intrinsic hallucination:** The generated output directly contradicts the provided source context. Example: context says "Company X reported $5M revenue" but model says "Company X reported $50M revenue."
- **Extrinsic hallucination:** The generated output cannot be verified or contradicted by the source — it's extra information not in the context. Example: context describes a drug's mechanism but model adds specific dosage numbers not mentioned anywhere.

Intrinsic hallucinations are easier to detect (NLI can find contradictions). Extrinsic hallucinations require external knowledge base verification (FactScore, web search).

---

### 4.3 Staff / Architect Level

**Q31: Design a data flywheel for a production LLM. What are the failure modes?**

**A:**
```
Users → Interactions → Signal Collection → Auto-labeling → Training → Better Model → More Users
```

Failure modes:
1. **Distribution shift amplification:** Model trained on its own outputs becomes increasingly biased. Fix: always include 30% human-curated seed data.
2. **Reward hacking in auto-labeling:** LLM judge scores fluent-but-wrong responses highly. Fix: validate judge on adversarial examples; spot-check 1% manually.
3. **Feedback loop collapse:** Similar training data → monoculture outputs. Fix: measure semantic diversity; inject exploration via high-temperature sampling.
4. **Delayed feedback:** Implicit signals take 24–48h to accumulate. Fix: maintain real-time error detection (fast NLI checker) separate from the training loop.
5. **Silent regression:** Topics not in recent traffic degrade undetected. Fix: continuous benchmark on a fixed holdout covering all topic categories.

---

**Q32: How would you handle distributional shift in a continuously fine-tuned model?**

**A:** Multi-level monitoring:
1. **Input distribution monitoring:** Track embedding drift using Maximum Mean Discrepancy (MMD) between recent input embeddings and training set embeddings. Alert if MMD exceeds threshold.
2. **Output distribution monitoring:** Track token entropy, response length distribution, refusal rate. Sudden changes indicate a shift.
3. **Evaluation on temporal slices:** Split your evaluation set by time period. If the model performs well on old data but poorly on new data → concept drift.
4. **Scheduled retraining:** Don't wait for drift detection — proactively retrain every N days with fresh data + replay buffer.
5. **A/B testing on new domain data:** Before full rollout, test new model on samples from shifted distribution only.

---

**Q33: Compare FSDP vs DeepSpeed ZeRO for 70B+ model fine-tuning.**

**A:**

| Dimension | FSDP | DeepSpeed ZeRO |
|-----------|------|----------------|
| Native framework | PyTorch | External library |
| ZeRO-3 equivalent | Yes (wrapping) | Yes (ZeRO-3, ZeRO-Infinity) |
| CPU/NVMe offload | Stage 3 (CPU) | ZeRO-3 (CPU + NVMe) |
| Pipeline parallelism | No | Yes (PP + ZeRO) |
| Communication efficiency | Good (NCCL) | Better (RDMA optimizations) |
| QLoRA compatibility | Good | Very good |
| Ease of debugging | Easier (standard PyTorch) | Harder (config-heavy) |

For 70B fine-tuning on 8×A100 80GB: FSDP with ZeRO-3-equivalent wrapping works. For 100B+ or NVMe offload: DeepSpeed ZeRO-Infinity is required.

---

**Q34: How do you design a multi-model serving system that minimizes cost while meeting SLAs?**

**A:** Cascade routing with economic optimization:

```
Request → [Complexity Classifier, 2ms] → Route to:
  Tier 1: Small model (1B, <10ms)   — handles ~40% of requests
  Tier 2: Medium model (7B, <100ms) — handles ~50% of requests  
  Tier 3: Large model (70B, <1s)    — handles ~10% of requests

Cost comparison (A100 spot pricing):
  Small:  $0.0001/request
  Medium: $0.001/request
  Large:  $0.01/request

With cascade routing vs serving only large model:
  Cost: 0.4×0.0001 + 0.5×0.001 + 0.1×0.01 = $0.00154/request
  vs large-only: $0.01/request  →  6.5× cost reduction

SLA enforcement: Each tier has a timeout; overflow → next tier.
Quality enforcement: Monitor user CSAT per tier; adjust routing thresholds weekly.
```

---

**Q35: How do you evaluate whether a fine-tuned model is genuinely better?**

**A:** Full evaluation framework:

1. **Capability preservation (must not regress):** MMLU, HellaSwag, ARC — threshold ≥ 98% of baseline
2. **Task-specific improvement (primary goal):** 100–500 held-out test cases, human eval rubric (accuracy, helpfulness, format), LLM-judge for scale, target ≥10% relative improvement
3. **Alignment quality:** Hallucination rate (↓), instruction following rate (↑), safety violations (0)
4. **Operational quality:** Latency p50/p95/p99, throughput, memory footprint
5. **Statistical significance:** Paired t-test or Wilcoxon signed-rank on human eval scores, N≥100 test cases, p<0.05 threshold

Common mistake: declaring victory based on a single metric. Always use a multi-axis evaluation — a model can improve on task accuracy while regressing on hallucination, safety, or latency.

---

**Q36: Explain the FLARE (Forward-Looking Active REtrieval) approach.**

**A:** FLARE is an iterative retrieval strategy that monitors the model's token-level confidence during generation. When the model generates a token with low probability (high uncertainty), FLARE treats that as a signal that the model is "about to hallucinate" and triggers a retrieval step:

1. Generate tokens until probability of next token falls below threshold `θ` (typically 0.5)
2. Use the partially generated text as a query to retrieve fresh evidence
3. Prepend retrieved evidence to context and regenerate from the low-confidence point

Benefits over standard RAG: Retrieval is targeted to exactly the part of generation where the model is uncertain, rather than retrieving at the start based only on the original question. Useful for long-form generation where the information need evolves through the response.

---

**Q37: How do you implement semantic deduplication at scale (100M documents)?**

**A:** MinHash LSH pipeline:
```python
from datasketch import MinHash, MinHashLSH

def build_dedup_index(documents, threshold=0.85, num_perm=128):
    """
    MinHash LSH deduplication at scale.
    threshold: Jaccard similarity threshold for "duplicate"
    num_perm: hash permutations (more = more accurate, more memory)
    """
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    duplicates = set()

    for doc_id, text in enumerate(documents):
        minhash = MinHash(num_perm=num_perm)
        # Shingling: 5-gram character shingles
        shingles = {text[i:i+5] for i in range(len(text)-4)}
        for shingle in shingles:
            minhash.update(shingle.encode('utf-8'))

        # Check for near-duplicates
        result = lsh.query(minhash)
        if result:
            duplicates.add(doc_id)  # mark as duplicate
        else:
            lsh.insert(f"doc_{doc_id}", minhash)

    return duplicates

# For 100M documents: use Spark/Ray for distributed processing
# Partition documents by first-2-char prefix, deduplicate within partitions
# Cross-partition duplicates handled by a second pass with sampled representatives
```

For production at 100M scale: use distributed MinHash with Apache Spark, process in 1000+ partitions, store LSH index in Redis for fast lookup.

---

**Q38: What is the difference between process reward models (PRM) and outcome reward models (ORM)?**

**A:**
- **ORM:** Scores the final output of a reasoning chain. Simple to train (just final correctness labels), but provides no signal about which reasoning steps were wrong. The model may reach the correct answer via flawed logic.
- **PRM:** Scores each intermediate reasoning step. Requires step-level human labels (expensive). Provides much richer training signal — can identify exactly which step failed. Enables process-level search: generate multiple paths, score each step, and select the best path via beam search over reasoning steps.

PRMs are critical for mathematical reasoning tasks where the chain-of-thought must be correct, not just the final answer. Exemplified by OpenAI's Math-Shepherd and DeepSeek-R1's verification approach.

---

**Q39: How do you prevent prompt injection attacks in a production LLM system?**

**A:** Defense in depth:
1. **Strict system prompt placement:** System prompt in a separate, user-inaccessible context window position (models like Claude use attention masks)
2. **Input sanitization:** Detect and escape injection patterns (`"Ignore previous instructions"`, `"SYSTEM:"` etc.)
3. **Dual-encoder guardrail:** Run a classifier on the user input: "Does this input attempt to override system instructions?"
4. **Output validation:** Check if the output follows the expected format/task; reject if it discusses the system prompt
5. **Least-privilege prompting:** Only include tools/capabilities the user needs for their current task
6. **Logging and monitoring:** Log all unusual patterns; flag inputs that cause unexpected output format changes
7. **Fine-tuning for robustness:** Include adversarial examples in DPO training where the model should follow system instructions despite user injection attempts

---

**Q40: How would you design an LLM evaluation system that is robust to gaming/Goodhart's Law?**

**A:** Goodhart's Law: "When a measure becomes a target, it ceases to be a good measure." LLM teams optimize for benchmarks, rendering them useless.

Robust evaluation design:
1. **Holdout contamination check:** Before using a benchmark, verify training data doesn't contain exact test examples (use n-gram overlap detection)
2. **Held-out evaluation sets:** Maintain private evaluation sets not publicly disclosed — only used internally at release time
3. **Dynamic benchmarks:** Regularly regenerate test questions from the same distribution but with new surface forms
4. **Multi-metric evaluation:** Never report a single number; require improvement across 5+ diverse metrics simultaneously
5. **Human evaluation:** 100-person human eval on real-world tasks — hardest to game
6. **Adversarial evaluation:** Red team the model specifically for weaknesses in your benchmark metrics
7. **Longitudinal tracking:** Monitor performance on tasks from real user queries (production metrics) in addition to benchmarks

---

### 4.4 Quick-Fire Round (10-second answers)

| Question | Answer |
|----------|--------|
| What is perplexity for a 10-word vocabulary uniform model? | 10 |
| LoRA rank-4 params for W ∈ R^{4096×4096}? | 4×(4096+4096) = 32,768 |
| Why does BF16 not need loss scaling? | Same dynamic range as FP32 (8 exponent bits) |
| What does `use_cache=False` prevent? | KV cache conflict with gradient checkpointing |
| How many bits per param in NF4+DQ? | ~4.156 bits |
| What is the KL penalty in DPO called? | `beta` (β) |
| FSDP equivalent of ZeRO-3? | `ShardingStrategy.FULL_SHARD` |
| What is the standard RRF constant k? | 60 (Cormack et al. 2009) |
| HyDE stands for? | Hypothetical Document Embeddings |
| What metric measures step-level reasoning? | Process Reward Model (PRM) score |
| Number of A parameters in LoRA B@A? | `r × k` (k = output dim) |
| DPO reward accuracy interpretation? | % of time model prefers chosen over rejected |
| What does `merge_and_unload()` do? | Merges LoRA into base weights, removes adapter |
| GQA memory saving factor for Llama-3-8B? | 4× (32 query heads / 8 KV heads) |
| What is catastrophic forgetting? | Overwriting old task knowledge when training on new task |
| Speculative decoding draft model requirement? | Same tokenizer, 10–50× smaller than verifier |
| What is extrinsic hallucination? | Generation not contradicting but also not grounded in source |
| ROUGE-L measures? | Longest Common Subsequence recall/precision/F1 |
| What is sequence packing? | Concatenating multiple examples into one context window |
| What does `padding_side="right"` affect? | Training (right-pad); generation should use left-pad |

---

### 4.5 System Design Questions (Full Answers)

**SD1: Design a hallucination detection system for a medical QA chatbot.**

**A:** Multi-layer architecture:

**Layer 1 — Pre-generation (retrieval):**
- RAG with medical knowledge bases (PubMed, clinical guidelines, FDA labels)
- Only answer if retrieved context relevance score ≥ 0.7 (otherwise abstain)
- Cite-then-generate prompting: model must cite source before each claim

**Layer 2 — Post-generation (automated):**
- NLI faithfulness: `NLI(retrieved_context, response)` must show entailment ≥ 0.85
- Medical NER + knowledge graph lookup: extract entities, verify against UMLS/SNOMED
- Factual claim decomposition: split response into atomic claims, check each against sources

**Layer 3 — Uncertainty quantification:**
- Token probability entropy: flag responses where mean token entropy > threshold
- Multi-sample consistency: sample 5 responses at T=0.7, measure inter-response agreement
- Low agreement → response is uncertain → add explicit uncertainty disclaimer

**Layer 4 — Human review triggers:**
- Any response with NLI score < 0.85: route to pharmacist/clinician review queue
- Any response mentioning dosage, drug interactions, contraindications: mandatory review
- Audit trail: log every query, retrieval, response, and all validation scores with timestamps

**Performance targets:**
- False negative rate (missed hallucination): <1%
- False positive rate (correct responses flagged): <10%
- Total pipeline latency addition: <500ms

---

**SD2: Design a system to fine-tune 50 domain-specific LLMs (one per enterprise client) with shared infrastructure.**

**A:**

**Architecture:**
```
Shared Base Model (Llama 3-8B, stored once in S3)
        │
Training Farm (shared, time-multiplexed)
  - 8×A100 80GB nodes
  - Each client job runs for ~2h (QLoRA r=16)
  - Job queue with priority scheduling (SLA tiers)
  - 50 clients × 2h/job = 100h/week (3 concurrent nodes sufficient)
        │
Adapter Store (S3)
  - 50 adapters × ~50MB = ~2.5GB total storage
  - Versioned (keep last 3 versions per client)
        │
Serving Layer (vLLM with LoRA multiplexing)
  - Base model loaded once per node
  - Adapter LRU cache (10 GPU-resident, 50 CPU-resident)
  - Per-request adapter routing by client JWT token
```

**Data isolation:**
- Client data stored in separate S3 buckets with IAM boundaries
- Training runs in isolated containers with no network access during training
- Model outputs not cross-contaminated (each adapter trained only on its client's data)

**Quality gates:**
- Each client has their own eval dataset (provided at onboarding)
- Every new adapter must pass client's custom eval gate before becoming active
- Clients can approve or reject new adapters via dashboard

**Cost model:**
- Training: shared A100 cluster (spot instances, 3× cheaper)
- Serving: shared vLLM cluster, per-token billing
- Storage: negligible (2.5GB total)
- Total savings vs 50 separate deployments: ~20× on serving, 10× on training infrastructure

---

## 5. Debugging & Failure Analysis

### 5.1 Training Failure Pattern Table

```
SYMPTOM                         MOST LIKELY CAUSE              FIX
────────────────────────────────────────────────────────────────────────────────
Loss = NaN from step 1          LR too high                    Start with 1e-5, scale up
Loss = NaN after N steps        Corrupted batch / no clip      Add max_grad_norm=1.0
Loss plateaus immediately       Prompt tokens in loss          Use DataCollatorForCompletionOnlyLM
Loss decreases, eval spikes     Train=eval data leak / overfit Verify data split; add dropout
Loss oscillates wildly          LR too high                    Reduce LR 5×; add warmup
Very slow convergence           Rank too low OR noisy data     Try r=32; filter low-quality examples
GPU OOM on forward pass         Sequence too long              Reduce max_seq_length; add packing
GPU OOM on optimizer step       Optimizer states in VRAM       Use paged_adamw_32bit
reward/accuracy stuck < 0.6     DPO beta too low               Increase beta (0.1 → 0.3)
reward/accuracy = 1.0 too fast  DPO beta too high / overfit    Decrease beta; check dataset balance
reward/chosen drops during DPO  Chosen responses being harmed  Lower LR; add SFT regularization
Generation repetitive loops     Temperature too low            Increase temp; add repetition penalty
Generation too short            Wrong EOS token config         Check tokenizer.eos_token_id
Model ignores instructions      System prompt not in training  Verify ChatML format with system role
```

### 5.2 Systematic OOM Debugging

```python
import torch

def diagnose_memory(model, tokenizer, sample_text: str, max_length: int = 512):
    """Step-by-step GPU memory diagnosis before a full training run."""
    device = next(model.parameters()).device

    def mem():
        return torch.cuda.memory_allocated() / 1e9

    print(f"[0] Initial VRAM:        {mem():.3f} GB")
    print(f"    Model params:        {sum(p.numel() for p in model.parameters())/1e9:.2f}B total")
    print(f"    Trainable params:    {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")

    # Forward pass
    inputs = tokenizer(sample_text, return_tensors="pt", max_length=max_length,
                       truncation=True).to(device)
    out = model(**inputs)
    print(f"[1] After forward:       {mem():.3f} GB")

    # Loss
    loss = out.loss if hasattr(out, "loss") else out.logits.mean()
    print(f"[2] After loss:          {mem():.3f} GB")

    # Backward
    loss.backward()
    print(f"[3] After backward:      {mem():.3f} GB")
    print(f"    Peak VRAM:           {torch.cuda.max_memory_allocated()/1e9:.3f} GB")
    print(f"    Available:           {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    model.zero_grad()
    torch.cuda.reset_peak_memory_stats()

# OOM remediation priority order:
# 1. Reduce per_device_train_batch_size → 1
# 2. Enable gradient_checkpointing=True  (saves ~60% activation memory)
# 3. Reduce max_seq_length
# 4. Use QLoRA (reduces base model from 14GB → 3.6GB for 7B)
# 5. Enable Flash Attention 2 (O(N²) → O(N) attention memory)
# 6. Use paged_adamw_32bit (optimizer states to CPU RAM)
# 7. Use FSDP/DeepSpeed with ZeRO-3 (shard across GPUs)
```

### 5.3 Quality Issue Debugging

```python
def debug_model_quality(model, tokenizer, test_prompts: list) -> dict:
    """
    Systematic quality checks after fine-tuning.
    Run this before declaring a training run successful.
    """
    from transformers import pipeline
    import statistics

    gen = pipeline("text-generation", model=model, tokenizer=tokenizer,
                   torch_dtype=torch.bfloat16)

    issues = {}

    # Check 1: Does the model follow instruction format?
    format_failures = 0
    for prompt in test_prompts[:20]:
        out = gen(prompt, max_new_tokens=200, do_sample=False, return_full_text=False)[0]["generated_text"]
        # Check for expected response start patterns
        if not out.strip():
            format_failures += 1
    issues["empty_response_rate"] = format_failures / 20

    # Check 2: Response length distribution
    lengths = []
    for prompt in test_prompts[:50]:
        out = gen(prompt, max_new_tokens=512, do_sample=False, return_full_text=False)[0]["generated_text"]
        lengths.append(len(tokenizer.encode(out)))

    issues["mean_response_length"] = statistics.mean(lengths)
    issues["min_response_length"]  = min(lengths)
    issues["max_response_length"]  = max(lengths)

    # Check 3: Repetition detection
    repetitive = 0
    for prompt in test_prompts[:20]:
        out = gen(prompt, max_new_tokens=200, do_sample=False, return_full_text=False)[0]["generated_text"]
        tokens = tokenizer.encode(out)
        # Simple repetition: same 10-gram appears twice
        ngrams = [tuple(tokens[i:i+10]) for i in range(len(tokens)-9)]
        if len(ngrams) > len(set(ngrams)):
            repetitive += 1
    issues["repetition_rate"] = repetitive / 20

    # Check 4: Does model refuse when it should answer?
    # Use known answerable test questions
    refusal_keywords = ["i cannot", "i'm unable", "i don't know", "as an ai"]
    false_refusals = 0
    for prompt in test_prompts[:20]:
        out = gen(prompt, max_new_tokens=200, do_sample=False, return_full_text=False)[0]["generated_text"].lower()
        if any(kw in out for kw in refusal_keywords):
            false_refusals += 1
    issues["false_refusal_rate"] = false_refusals / 20

    return issues

# Interpretation:
# empty_response_rate > 0.1: chat template mismatch — check EOS token and response template
# mean_response_length < 50: model undertrained or LR too low
# repetition_rate > 0.2: temperature too low, or missing repetition_penalty
# false_refusal_rate > 0.3: over-alignment, DPO beta too high, safety training too aggressive
```

### 5.4 DPO-Specific Debugging

```python
def monitor_dpo_health(metrics_history: list) -> dict:
    """
    Analyze DPO training metrics to detect common failure modes.
    metrics_history: list of dicts with keys: reward/accuracy, reward/margin, reward/chosen, reward/rejected
    """
    if len(metrics_history) < 10:
        return {"status": "not enough data"}

    first_10 = metrics_history[:10]
    last_10  = metrics_history[-10:]

    def avg(key, batch):
        return sum(m[key] for m in batch) / len(batch)

    issues = []

    # Failure mode 1: Accuracy not improving
    early_acc = avg("reward/accuracy", first_10)
    late_acc  = avg("reward/accuracy", last_10)
    if late_acc - early_acc < 0.05:
        issues.append({
            "issue": "DPO accuracy not improving",
            "diagnosis": "Beta too high (over-regularized) OR preference pairs too similar",
            "fix": "Decrease beta or check data quality — are chosen/rejected clearly different?"
        })

    # Failure mode 2: Accuracy improves too fast then collapses
    mid_acc = avg("reward/accuracy", metrics_history[len(metrics_history)//2-5:len(metrics_history)//2+5])
    if mid_acc > 0.95 and late_acc < mid_acc - 0.1:
        issues.append({
            "issue": "DPO reward accuracy collapsed after initially high",
            "diagnosis": "Overfitting — learning rate too high or dataset too small",
            "fix": "Reduce LR by 5×; add more preference pairs; reduce epochs"
        })

    # Failure mode 3: Chosen reward dropping (forgetting)
    early_chosen = avg("reward/chosen", first_10)
    late_chosen  = avg("reward/chosen", last_10)
    if late_chosen < early_chosen - 0.1:
        issues.append({
            "issue": "Chosen reward decreasing — model is forgetting to produce good responses",
            "diagnosis": "Policy diverging from reference; DPO loss terms imbalanced",
            "fix": "Add SFT loss regularization (SimPO or IPO variants); reduce beta"
        })

    return {
        "status": "healthy" if not issues else "issues_detected",
        "early_accuracy": early_acc,
        "late_accuracy": late_acc,
        "issues": issues,
    }
```

---

## 6. Coding Challenges

### Challenge 1: Implement Beam Search from Scratch

```python
from dataclasses import dataclass, field
from typing import List
import torch

@dataclass
class Beam:
    token_ids: List[int]
    log_score: float = 0.0

def beam_search(model, tokenizer, prompt: str, num_beams: int = 4,
                max_new_tokens: int = 100, length_penalty: float = 0.6) -> str:
    """
    Beam search decoding with length normalization.
    score = cumulative_log_prob / (length ^ length_penalty)
    """
    import torch.nn.functional as F
    device = next(model.parameters()).device
    eos_id = tokenizer.eos_token_id
    prompt_ids = tokenizer.encode(prompt)
    prompt_len = len(prompt_ids)

    beams: List[Beam] = [Beam(token_ids=prompt_ids)]
    completed: List[Beam] = []

    for _ in range(max_new_tokens):
        if not beams:
            break
        candidates: List[Beam] = []

        for beam in beams:
            input_ids = torch.tensor([beam.token_ids], device=device)
            with torch.no_grad():
                logits = model(input_ids=input_ids).logits[:, -1, :]  # (1, vocab)
            log_probs = F.log_softmax(logits, dim=-1)[0]               # (vocab,)

            # Expand each beam into num_beams candidates
            top_lp, top_ids = log_probs.topk(num_beams)
            for lp, tid in zip(top_lp.tolist(), top_ids.tolist()):
                new_beam = Beam(
                    token_ids=beam.token_ids + [tid],
                    log_score=beam.log_score + lp,
                )
                if tid == eos_id:
                    n_gen = len(new_beam.token_ids) - prompt_len
                    new_beam.log_score /= max(n_gen, 1) ** length_penalty
                    completed.append(new_beam)
                else:
                    candidates.append(new_beam)

        # Keep top num_beams candidates
        candidates.sort(key=lambda b: b.log_score, reverse=True)
        beams = candidates[:num_beams]

    all_beams = completed + beams
    all_beams.sort(key=lambda b: b.log_score / max(len(b.token_ids) - prompt_len, 1) ** length_penalty,
                   reverse=True)
    best = all_beams[0]
    return tokenizer.decode(best.token_ids[prompt_len:], skip_special_tokens=True)
```

### Challenge 2: Compute ROUGE-L

```python
from typing import List

def lcs_length(a: List[str], b: List[str]) -> int:
    """Longest Common Subsequence via dynamic programming. O(m*n) time and space."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if a[i-1] == b[j-1] else max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]

def rouge_l(hypothesis: str, reference: str, beta: float = 1.2) -> dict:
    """
    ROUGE-L: LCS-based precision, recall, and F-measure.
    beta > 1 weights recall more than precision (standard in summarization).
    """
    hyp = hypothesis.lower().split()
    ref = reference.lower().split()
    if not hyp or not ref:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "lcs": 0}

    lcs = lcs_length(hyp, ref)
    p = lcs / len(hyp)
    r = lcs / len(ref)
    f1 = (1 + beta**2) * p * r / (beta**2 * p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "lcs": lcs}

# Test
assert rouge_l("the cat sat on the mat", "the cat is sitting on the mat")["lcs"] == 5
print(rouge_l("the cat sat on the mat", "the cat is sitting on the mat"))
# {'precision': 0.7143, 'recall': 0.625, 'f1': 0.6536, 'lcs': 5}
```

### Challenge 3: LoRA Weight Merging

```python
import torch
import copy

def merge_lora(base_sd: dict, lora_sd: dict, alpha: float, r: int) -> dict:
    """
    Merge LoRA weights into base model: W_new = W_base + (alpha/r) * B @ A
    Eliminates PEFT dependency at inference time.
    """
    merged = copy.deepcopy(base_sd)
    scale = alpha / r
    n = 0

    for key in lora_sd:
        if "lora_A" not in key:
            continue
        base_key = (key
            .replace("lora_A.default.weight", "weight")
            .replace("base_model.model.", ""))
        b_key = key.replace("lora_A", "lora_B")

        if base_key not in merged or b_key not in lora_sd:
            continue

        A = lora_sd[key]       # (r, k)
        B = lora_sd[b_key]     # (d, r)
        delta = scale * (B.float() @ A.float())  # (d, k)
        dtype = merged[base_key].dtype
        merged[base_key] = (merged[base_key].float() + delta).to(dtype)
        n += 1

    print(f"Merged {n} LoRA matrices.")
    return merged
```

### Challenge 4: Perplexity Computation (Sliding Window)

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def compute_perplexity(model, tokenizer, text: str,
                        max_length: int = 1024, stride: int = 512) -> float:
    """
    Sliding window perplexity for long texts.
    Uses stride to avoid edge effects from context truncation.

    Formula: PPL = exp(-1/N * Σ log P(token_i | context))
    N = number of tokens scored (excluding the first stride tokens as "warm-up")
    """
    encodings = tokenizer(text, return_tensors="pt")
    seq_len = encodings.input_ids.size(1)
    device = next(model.parameters()).device

    nlls = []
    prev_end_loc = 0

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # tokens scored in this window

        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        # Labels: -100 for context (warm-up) tokens, actual IDs for target tokens
        labels = input_ids.clone()
        labels[:, :-trg_len] = -100  # mask warm-up context

        with torch.no_grad():
            outputs = model(input_ids, labels=labels)
        # Loss is mean NLL over non-masked tokens
        nlls.append(outputs.loss * trg_len)

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    total_tokens = prev_end_loc
    mean_nll = torch.stack(nlls).sum() / total_tokens
    perplexity = torch.exp(mean_nll)
    return perplexity.item()

# Usage:
# model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B", torch_dtype=torch.bfloat16).cuda()
# tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")
# ppl = compute_perplexity(model, tokenizer, "The quick brown fox...", stride=512)
```

### Challenge 5: Self-Consistency Voting

```python
from typing import Callable, List
import re
from collections import Counter
import torch

def self_consistency_decode(
    model,
    tokenizer,
    prompt: str,
    extract_answer_fn: Callable[[str], str],
    n_samples: int = 16,
    temperature: float = 0.7,
    max_new_tokens: int = 512,
) -> dict:
    """
    Self-consistency: generate N solutions, extract answers, majority vote.
    Best for tasks with extractable answers (math, multiple-choice, classification).

    Args:
        extract_answer_fn: Function that extracts the final answer from a generation.
                          Example: re.search(r'#### (\d+)', text).group(1)
    Returns:
        dict with: answer, confidence, all_answers, all_generations
    """
    from transformers import pipeline

    gen = pipeline("text-generation", model=model, tokenizer=tokenizer)

    generations = gen(
        [prompt] * n_samples,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        return_full_text=False,
    )

    all_generations = [g[0]["generated_text"] for g in generations]
    all_answers = []

    for gen_text in all_generations:
        try:
            answer = extract_answer_fn(gen_text)
            all_answers.append(answer)
        except Exception:
            all_answers.append(None)

    # Filter out None answers
    valid_answers = [a for a in all_answers if a is not None]

    if not valid_answers:
        return {"answer": None, "confidence": 0.0,
                "all_answers": all_answers, "n_valid": 0}

    # Majority vote
    vote_counts = Counter(valid_answers)
    best_answer, best_count = vote_counts.most_common(1)[0]
    confidence = best_count / len(valid_answers)

    return {
        "answer": best_answer,
        "confidence": confidence,
        "vote_distribution": dict(vote_counts),
        "n_valid": len(valid_answers),
        "n_samples": n_samples,
        "all_generations": all_generations,
    }

# Example usage for math:
def extract_gsm8k_answer(text: str) -> str:
    match = re.search(r'####\s*(-?\d+(?:,\d+)*)', text)
    if match:
        return match.group(1).replace(',', '')
    # Fallback: last number in text
    numbers = re.findall(r'-?\d+(?:\.\d+)?', text)
    return numbers[-1] if numbers else None

# result = self_consistency_decode(
#     model, tokenizer,
#     prompt="Q: Alice has 5 apples. She gives 2 to Bob. How many does Alice have? A:",
#     extract_answer_fn=extract_gsm8k_answer,
#     n_samples=16, temperature=0.7,
# )
# print(result["answer"], result["confidence"])  # '3', 0.875
```

---

## Summary: Interview Readiness Checklist

### Concepts You Must Whiteboard

- [ ] Scaled dot-product attention formula + why `sqrt(d_k)` scaling
- [ ] LoRA parameter count formula and memory savings derivation
- [ ] QLoRA memory breakdown for 7B, 13B, 70B models
- [ ] DPO loss derivation (why Z(x) cancels — the key insight)
- [ ] GQA KV cache reduction formula (n_heads / n_kv_heads)
- [ ] RLHF vs DPO vs ORPO trade-off table from memory

### System Designs You Must Walk Through in 20 Minutes

- [ ] End-to-end fine-tuning pipeline (data → train → eval → deploy)
- [ ] RAG system with hallucination mitigation (full offline + online)
- [ ] Multi-tenant LoRA serving with adapter cache
- [ ] Continuous learning data flywheel with failure modes

### Code You Must Write on a Whiteboard

- [ ] `compute_log_probs()` — the core of DPO loss
- [ ] `scaled_dot_product_attention()` — with masking
- [ ] `_rrf()` — Reciprocal Rank Fusion
- [ ] `merge_lora()` — LoRA weight merging
- [ ] `compute_perplexity()` — sliding window

### Numbers You Must Know by Heart

| Fact | Value |
|------|-------|
| 7B NF4+DQ model size | ~3.6 GB |
| 7B BF16 model size | ~14 GB |
| 70B NF4+DQ model size | ~35.8 GB |
| A100 80GB HBM bandwidth | ~2 TB/s |
| SRAM bandwidth (Flash Attn) | ~19 TB/s |
| RRF constant k | 60 |
| NF4 quantile levels | 16 |
| LoRA default scale (α=32, r=16) | 2.0 |
| rsLoRA scale (α=32, r=16) | 32/sqrt(16) = 8 |
| Speculative decoding speedup | 2–3× |
| Flash Attention speed improvement | 2–4× |
| GQA KV reduction (Llama-3-8B) | 4× |
| DPO beta typical range | 0.01–0.5 |
| Warmup ratio (typical) | 3–5% of steps |
