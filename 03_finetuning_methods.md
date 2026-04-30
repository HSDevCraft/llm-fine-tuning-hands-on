# Module 03 — Fine-Tuning Methods

## Learning Objectives

- Understand the memory and compute breakdown of full fine-tuning
- Apply LoRA and QLoRA with correct rank selection and target module choices
- Compare adapters, prefix tuning, IA³, and DoRA trade-offs
- Select the right PEFT method for a given hardware budget and task

---

## 3.1 Full Fine-Tuning

Full fine-tuning updates all model parameters. For a 7B model with FP32 gradients and Adam optimizer:

```
Memory breakdown (7B model):
  Model weights (FP32):    7B × 4 bytes = 28 GB
  Gradients (FP32):        7B × 4 bytes = 28 GB
  Adam optimizer states:   7B × 8 bytes = 56 GB  (m + v, both FP32)
  ─────────────────────────────────────────────────
  Total:                                  112 GB

With BF16 weights + FP32 optimizer:
  Weights (BF16):          7B × 2 bytes = 14 GB
  Master weights (FP32):   7B × 4 bytes = 28 GB
  Gradients (BF16):        7B × 2 bytes = 14 GB
  Optimizer states (FP32): 7B × 8 bytes = 56 GB
  ─────────────────────────────────────────────────
  Total:                                  112 GB  (same!)
```

**Requires**: 4× A100 80GB minimum for a 7B model with batch size > 1.

### When to Use Full Fine-Tuning

- Significant domain shift (e.g., specialized scientific domain, new language)
- Maximum task performance is required
- You have the hardware budget (multiple 80GB GPUs)
- Continued pretraining scenarios

### Full Fine-Tuning Code Skeleton

```python
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from datasets import load_dataset
import torch

model_id = "meta-llama/Meta-Llama-3-8B"

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    use_cache=False,          # Disable KV cache during training
    attn_implementation="flash_attention_2",
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

training_args = TrainingArguments(
    output_dir="./full_ft_output",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,   # Effective batch = 16
    learning_rate=2e-5,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    bf16=True,
    tf32=True,
    optim="adamw_torch_fused",
    gradient_checkpointing=True,      # Trade compute for memory
    save_strategy="epoch",
    evaluation_strategy="epoch",
    logging_steps=10,
    dataloader_num_workers=4,
    report_to="wandb",
)
```

---

## 3.2 Parameter-Efficient Fine-Tuning (PEFT) Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                PEFT METHODS LANDSCAPE                            │
├──────────────────┬────────────────────────────────────────────── ┤
│  Additive        │  Adapters, Prefix Tuning, Prompt Tuning,      │
│  (add params)    │  (IA)³                                        │
├──────────────────┼────────────────────────────────────────────── ┤
│  Selective       │  BitFit (train only biases), Sparse FT        │
│  (subset of W)   │  LayerNorm tuning                             │
├──────────────────┼────────────────────────────────────────────── ┤
│  Reparametrize   │  LoRA, QLoRA, DoRA, VeRA, FLoRA              │
│  (low-rank Δ)    │                                               │
└──────────────────┴────────────────────────────────────────────── ┘
```

**Memory reduction for a 7B model with LoRA (r=64):**

```
Trainable parameters:    ~20M (0.3% of 7B)
Memory for gradients:    20M × 4 bytes = 80 MB  (vs 28 GB for full FT)
Optimizer states:        20M × 8 bytes = 160 MB (vs 56 GB for full FT)
─────────────────────────────────────────────────────────────────
Total training memory: ~16 GB  (vs 112 GB for full FT)
```

---

## 3.3 LoRA — Low-Rank Adaptation

### Core Idea

Instead of updating weight matrix W ∈ ℝ^(d×k) directly, LoRA decomposes the update into two low-rank matrices:

```
W' = W + ΔW = W + B·A

Where:
  W ∈ ℝ^(d×k)   — frozen original weights
  A ∈ ℝ^(r×k)   — trainable, init: random Gaussian, r << min(d,k)
  B ∈ ℝ^(d×r)   — trainable, init: zero (so ΔW = 0 at start)
  r              — rank hyperparameter (typically 4–128)
```

The forward pass:

```
h = W·x + (B·A)·x · (α/r)

Where α is the LoRA scaling factor (often set to r or 2r)
```

**Parameter count comparison:**

```
Full weight matrix W:     d × k parameters
LoRA matrices (A + B):    r×k + d×r = r(d+k) parameters
Compression ratio:         dk / r(d+k) ≈ min(d,k)/r
```

For d=k=4096, r=16: compression = 4096/16 = **256×** fewer parameters.

### LoRA Implementation with PEFT

```python
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "meta-llama/Meta-Llama-3-8B"

base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                           # Rank: 8-64 for most tasks
    lora_alpha=32,                  # Scaling: usually 2×r
    lora_dropout=0.05,
    target_modules=[                # Which linear layers to adapt
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",                    # Don't train bias terms
    use_rslora=True,               # Rank-stabilized LoRA (recommended)
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
# trainable params: 20,185,088 || all params: 8,050,610,176 || trainable%: 0.2509
```

### Target Module Selection

Which modules to target is a critical hyperparameter:

| Target Modules          | Description                         | Recommendation              |
|-------------------------|-------------------------------------|-----------------------------|
| `q_proj, v_proj`        | Attention query + value only        | Minimal; use for very low r |
| `q_proj, k_proj, v_proj, o_proj` | All attention projections | Standard starting point   |
| + MLP layers            | + gate/up/down projections          | Best performance, more params|
| All linear layers       | Attention + MLP + embedding         | Maximum; use for complex tasks|

**Rule of thumb:** Start with all attention projections + MLP layers. Ablate if memory is constrained.

### LoRA Rank Selection Guide

| Task                        | Recommended r | Parameters (7B) |
|-----------------------------|---------------|-----------------|
| Style / format adaptation   | 4–8           | ~5M             |
| Simple instruction following| 8–16          | ~10–20M         |
| Domain adaptation (SFT)     | 16–64         | ~20–80M         |
| Complex reasoning tasks     | 64–128        | ~80–160M        |
| Near full fine-tuning quality| 256+         | ~300M+          |

### Rank-Stabilized LoRA (rsLoRA)

Standard LoRA scales by α/r. As r increases, the effective learning rate decreases, making high-rank LoRA difficult. rsLoRA fixes this by scaling by α/√r:

```python
# Enable with use_rslora=True in LoraConfig
# This allows using larger ranks without learning rate instability
```

### Merging LoRA Back into the Base Model

After training, LoRA adapters can be merged for zero-overhead inference:

```python
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base_model, "./lora_adapter")

# Merge weights: W' = W + B·A
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./merged_model")
tokenizer.save_pretrained("./merged_model")
```

---

## 3.4 QLoRA — Quantized LoRA

QLoRA (Dettmers et al., 2023) combines 4-bit quantization of the frozen base model with LoRA adapters in BF16. This enables fine-tuning a 65B model on a single 48GB GPU.

### Key Components

```
┌────────────────────────────────────────────────────────────────┐
│                   QLoRA Architecture                           │
│                                                                │
│  Frozen Base Model (NF4 quantized, 4-bit)                     │
│   ├── Memory: 7B × 0.5 bytes = 3.5 GB                        │
│   └── dequantize to BF16 for forward pass                     │
│                                                                │
│  LoRA Adapters (BF16, trainable)                              │
│   ├── A matrix (BF16)                                         │
│   └── B matrix (BF16)                                         │
│                                                                │
│  Double Quantization: quantize the quantization constants     │
│   └── Saves additional ~0.5 GB per 65B model                 │
│                                                                │
│  Paged Optimizers: offload optimizer states to CPU RAM        │
│   └── Handles occasional GPU OOM during long sequences        │
└────────────────────────────────────────────────────────────────┘
```

### NF4 Data Type

NF4 (Normal Float 4) is information-theoretically optimal for normally distributed weights:

```
4-bit NF4 values (quantile positions of N(0,1)):
[-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911,  0.0,
  0.0796,  0.1609,  0.2461,  0.3379,  0.4407,  0.5626,  0.7230, 1.0]
```

### QLoRA Implementation

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",          # NF4 quantization
    bnb_4bit_compute_dtype=torch.bfloat16,  # Compute in BF16
    bnb_4bit_use_double_quant=True,      # Double quantization
)

base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
)

# Critical: prepare for k-bit training (sets gradient checkpointing, etc.)
model = prepare_model_for_kbit_training(
    base_model,
    use_gradient_checkpointing=True,
)

lora_config = LoraConfig(
    r=64,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    use_rslora=True,
)

model = get_peft_model(model, lora_config)
```

### QLoRA Memory Estimates

| Model Size | Full FT (BF16) | LoRA (BF16) | QLoRA (NF4) |
|------------|----------------|-------------|-------------|
| 7B         | ~112 GB        | ~16 GB      | ~6 GB       |
| 13B        | ~200 GB        | ~28 GB      | ~10 GB      |
| 34B        | ~520 GB        | ~72 GB      | ~20 GB      |
| 70B        | ~1120 GB       | ~145 GB     | ~40 GB      |

---

## 3.5 Adapter Methods

Adapters (Houlsby et al., 2019) insert small bottleneck modules inside each Transformer layer:

```
Original Transformer Block:
  x → Self-Attention → LayerNorm → FFN → LayerNorm → output

With Adapters:
  x → Self-Attention → LayerNorm → [Adapter₁] → FFN → LayerNorm → [Adapter₂] → output

Adapter architecture:
  down-projection: ℝ^d → ℝ^r  (d >> r, e.g. d=768, r=64)
  nonlinearity: GELU
  up-projection: ℝ^r → ℝ^d
  residual: output = x + up(GELU(down(x)))
```

```python
from peft import AdaptionPromptConfig, get_peft_model

# Llama-Adapter style
adapter_config = AdaptionPromptConfig(
    adapter_layers=30,
    adapter_len=10,
    task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, adapter_config)
```

**Adapters vs LoRA:**

| Aspect               | Adapters              | LoRA                    |
|----------------------|-----------------------|-------------------------|
| Parameter location   | Added inside layers   | Parallel to existing W  |
| Inference overhead   | +~5-10ms per layer    | Zero (mergeable)        |
| Composability        | Multiple adapters sum | Hard to compose         |
| Memory during train  | Similar to LoRA       | Slightly less           |
| Current popularity   | Declining             | Dominant                |

---

## 3.6 Prefix Tuning and Prompt Tuning

### Prefix Tuning

Prepends trainable "prefix" tokens to the keys and values in every attention layer:

```
Standard attention:
  Attention(Q, K, V) where K, V come from the input

Prefix tuning:
  Attention(Q, [P_k; K], [P_v; V])
  
  Where P_k, P_v are trainable prefix matrices prepended to K and V
  Shape: P ∈ ℝ^(prefix_len × num_layers × d_model)
```

```python
from peft import PrefixTuningConfig, get_peft_model

prefix_config = PrefixTuningConfig(
    task_type="CAUSAL_LM",
    num_virtual_tokens=20,      # Prefix length (tune: 10-100)
    prefix_projection=True,     # Use MLP reparametrization (stable)
)
model = get_peft_model(base_model, prefix_config)
model.print_trainable_parameters()
# trainable params: ~1M (0.01%)
```

### Prompt Tuning

Simpler than prefix tuning — only prepends soft tokens to the **input** (not all attention layers):

```
Input: [soft token 1, ..., soft token k, actual token 1, ..., actual token n]
                                         ↑ frozen, from vocabulary
         ↑ trainable continuous embeddings
```

**Practical trade-offs:**

| Method         | Trainable Params | Performance at scale | Inference overhead |
|----------------|------------------|----------------------|--------------------|
| Prompt Tuning  | ~10K             | Weak for small models| Minimal            |
| Prefix Tuning  | ~1M              | Good for generation  | Small (~5%)        |
| LoRA (r=16)    | ~10–20M          | Excellent            | None (merged)      |
| Adapters       | ~5–30M           | Good                 | Moderate           |

**Recommendation:** Use prompt/prefix tuning only when you have severe parameter constraints. LoRA/QLoRA outperforms both in most benchmarks.

---

## 3.7 IA³ — Infused Adapter by Inhibiting and Amplifying Inner Activations

IA³ (Liu et al., 2022) introduces **element-wise scaling vectors** that rescale activations in attention and feed-forward layers. It uses ≈ 0.01% of parameters:

```
Keys:   K' = (l_k ⊙ K)
Values: V' = (l_v ⊙ V)
FFN:    FFN'(x) = (l_ff ⊙ γ(W₁x)) W₂

Where l_k, l_v, l_ff are learned vectors (not matrices).
```

```python
from peft import IA3Config, get_peft_model

ia3_config = IA3Config(
    task_type="CAUSAL_LM",
    target_modules=["k_proj", "v_proj", "down_proj"],
    feedforward_modules=["down_proj"],
)
model = get_peft_model(base_model, ia3_config)
model.print_trainable_parameters()
# trainable params: ~260K (0.004%)
```

**When to use IA³:** Few-shot task adaptation when you have < 100 training examples. Not competitive with LoRA for larger datasets.

---

## 3.8 DoRA — Weight-Decomposed Low-Rank Adaptation

DoRA (Liu et al., 2024) decomposes the weight matrix into magnitude and direction components, then applies LoRA only to the directional component:

```
W = m × (W / ||W||_c)
    ↑         ↑
 magnitude  direction (unit norm column-wise)

DoRA trains:
  m' = m + Δm                    (trainable magnitude)
  W' = (m' / ||W + BA||_c) × (W + BA)   (directional LoRA)
```

**DoRA consistently outperforms LoRA** at the same rank by ~1–3% on downstream benchmarks because it can fine-tune the direction and magnitude of weight updates independently.

```python
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    use_dora=True,          # Enable DoRA
    target_modules=["q_proj", "v_proj"],
)
```

---

## 3.9 Comparison Matrix

| Method          | Params %  | Memory      | Performance  | Inference Overhead | Best For                    |
|-----------------|-----------|-------------|--------------|--------------------|-----------------------------|
| Full Fine-Tuning| 100%      | Very high   | Highest      | None               | Max performance, budget OK  |
| LoRA (r=16)     | 0.25%     | Low         | High         | None (merge)       | Standard choice             |
| LoRA (r=128)    | ~2%       | Moderate    | Very High    | None (merge)       | Complex tasks               |
| QLoRA (r=64)    | 0.5%      | Very low    | High         | None (merge)       | Single GPU, large models    |
| DoRA            | ~0.25%    | Low         | +1–3% vs LoRA| None (merge)       | LoRA drop-in improvement    |
| Adapters        | 0.5–3%    | Low         | Moderate     | +5–10ms/layer      | Legacy; avoid               |
| Prefix Tuning   | 0.01–0.1% | Very low    | Moderate     | Minimal            | Severe param budget         |
| Prompt Tuning   | <0.01%    | Minimal     | Low (small M)| Minimal            | Very constrained scenarios  |
| IA³             | 0.004%    | Minimal     | Low-Moderate | None (merge)       | Few-shot, < 100 samples     |

---

## 3.10 Selecting a PEFT Method: Decision Framework

```
Does your task require maximum performance and you have 4+ A100s?
  YES → Full Fine-Tuning
  NO  ↓

Do you have more than 1K training examples?
  YES → LoRA or QLoRA
  NO  → IA³ or Prefix Tuning

Do you have GPU memory constraints (< 24GB for 7B)?
  YES → QLoRA
  NO  → LoRA (or DoRA for best quality)

Is this a continued pretraining scenario (> 1B tokens)?
  YES → Full Fine-Tuning with FSDP/DeepSpeed ZeRO-3
  NO  → LoRA/QLoRA is fine

Do you need to serve many task-specific variants simultaneously?
  YES → Keep adapters separate (don't merge), use adapter routing
  NO  → Merge and unload for zero-overhead inference
```

---

## 3.11 Common Pitfalls

| Pitfall                          | Consequence                      | Fix                                     |
|----------------------------------|----------------------------------|-----------------------------------------|
| r too low for complex task       | Underfitting, poor performance   | Increase r; try 64 or 128              |
| α/r ratio wrong                  | Training instability             | Set α = 2r as starting point           |
| Missing MLP target modules       | Only attention adapted           | Add gate/up/down projections           |
| Not using prepare_model_for_kbit | NaN gradients with QLoRA         | Always call prepare_model_for_kbit_training|
| Forgetting use_cache=False       | OOM during training              | Set model.config.use_cache = False     |
| Not merging before deployment    | 5–10ms inference overhead        | Call merge_and_unload() before serving |
| Using standard LoRA for high r   | Unstable with large ranks        | Use rsLoRA (use_rslora=True)           |

---

## Key Takeaways

- LoRA is the default choice for 95% of fine-tuning use cases
- QLoRA enables 7B fine-tuning on a single 24GB GPU, 70B on a single 80GB GPU
- DoRA is a drop-in LoRA improvement with consistent +1–3% gains
- Always merge LoRA adapters before production deployment
- Target all attention + MLP linear projections for best performance
- Use rsLoRA when rank > 64

---

## Module Interview Q&A — Fine-Tuning Methods

**Q: What is the intrinsic dimensionality hypothesis underlying LoRA?**

A: Aghajanyan et al. (2020) showed that fine-tuning weight updates `ΔW` lie in a low-dimensional subspace — the "intrinsic dimension" of the task. Even though `W ∈ R^{d×k}` has millions of parameters, the actual degrees of freedom needed to adapt to a new task is much smaller (often rank 1–8). LoRA exploits this by constraining `ΔW = BA` where `rank(BA) = r`. The initialization `B=0, A~N(0,σ²)` ensures the adapter starts as a zero perturbation, then gradually learns the task-relevant subspace through gradient descent.

---

**Q: Walk me through the memory comparison of full FT vs LoRA vs QLoRA for a 7B model during training.**

A:

| Component | Full FT | LoRA (r=16) | QLoRA (r=16, NF4) |
|-----------|---------|-------------|-------------------|
| Model weights | 14 GB (BF16) | 14 GB (BF16, frozen) | 3.6 GB (NF4+DQ) |
| Trainable param gradients | 14 GB | ~0.3 GB | ~0.3 GB |
| Adam optimizer states (2× FP32) | 56 GB | ~1.2 GB | ~1.2 GB (paged) |
| Activations (seq=2048, bs=2) | ~4 GB | ~4 GB | ~2 GB (with GC) |
| **Total** | **~88 GB** | **~20 GB** | **~7.1 GB** |

QLoRA enables 7B training on a single 24GB GPU. Full FT requires 4–5×A100 80GB.

---

**Q: What is the difference between LoRA and adapter layers?**

A: Both add small trainable modules to a frozen base model, but architecturally:
- **Adapters (Houlsby et al.):** Insert sequential bottleneck layers `(down → nonlinearity → up)` *inside* each transformer layer. This adds inference latency because the adapter is in the forward path and cannot be merged into base weights.
- **LoRA:** Adds *parallel* low-rank branches `BAx` to existing linear layers. At inference, `ΔW = BA` can be merged: `W' = W + BA`. **No inference overhead** after merging — this is LoRA's key practical advantage. Adapters have ~0.1–1% inference latency increase; merged LoRA has 0%.

---

**Q: How does prefix tuning differ from prompt tuning, and what are the limitations of both?**

A:
- **Prompt tuning:** Prepends K learnable "soft tokens" only to the input embedding layer. Only tunes `K × d_model` parameters. Very parameter-efficient but weak capacity — struggles on complex tasks.
- **Prefix tuning:** Prepends K learnable vectors to the Keys and Values of *every* attention layer. Much more expressive (K × L × 2 × d_model params, where L = layers). But the prefix occupies context window space and creates a mismatch between training (prefix in KV cache) and inference (prefix must be recomputed).

Both suffer from: (1) optimization instability (train via reparameterization), (2) limited task adaptation for complex domains, (3) non-mergeability into base weights. LoRA dominates both in practice.

---

**Q: When would you choose full fine-tuning over LoRA, even if memory allows both?**

A: Scenarios where full FT is worth the cost:
1. **Very large dataset (>500K examples):** LoRA's capacity may be the limiting factor; full FT can extract more value from large data.
2. **Catastrophic task shift:** When the task requires deep restructuring of knowledge representations (e.g., teaching a general LLM to follow strict medical coding taxonomy from scratch).
3. **Production model that will never be updated:** If you merge LoRA anyway and the model is frozen post-deploy, full FT may give marginally better quality worth the one-time cost.
4. **Continual pretraining:** Training on domain-specific text (not instruction pairs) — requires updating factual knowledge in FFN layers; PEFT capacity is often too limited.

---

**Q: What is IA³ and how does it compare to LoRA in terms of parameter efficiency?**

A: IA³ (Liu et al., 2022) multiplies key, value, and FFN activations by learned scalar vectors:
```
K' = (l_k ⊙ K),  V' = (l_v ⊙ V),  FFN' = (l_ff ⊙ FFN_hidden)
```
where `l_k, l_v, l_ff ∈ R^d` — just `3d` parameters per layer total. For a 7B model: ~300K parameters (vs ~40M for LoRA r=16). IA³ is 100× more parameter-efficient than LoRA but correspondingly weaker in adaptation capacity. Best for: few-shot domain prompting scenarios where you want to "steer" the model's activations with minimal parameters.

---

**Q: What is the rank stabilization problem in LoRA and how does rsLoRA solve it?**

A: Standard LoRA scales the output by `α/r`. When sweeping ranks (e.g., r=4, 16, 64), the effective learning rate contribution of the adapter changes as `α/r`:
- r=4, α=16 → scale = 4.0
- r=16, α=16 → scale = 1.0  
- r=64, α=16 → scale = 0.25

Each rank requires a different `α` (and thus different LR) to be trained optimally. rsLoRA replaces this with `α/sqrt(r)`:
- r=4 → scale = 8.0; r=16 → scale = 4.0; r=64 → scale = 2.0

The scaling is gentler and doesn't collapse to near-zero at high ranks, maintaining stable gradient flow regardless of the rank chosen.

---

## System Design: Multi-Client PEFT Serving Infrastructure

**Problem:** "Design a system where 100 enterprise clients each have a LoRA adapter fine-tuned on Llama 3-8B. The system must serve 5,000 RPS with <200ms p99 per client."

```
ARCHITECTURE: LoRA Multiplexing with Tiered Caching

CLIENT REQUEST
  ↓ (JWT contains tenant_id)
LOAD BALANCER (tenant-aware routing)
  → route to GPU group by consistent hash(tenant_id)
  ↓
GPU INFERENCE NODE (per node):
  ├── Base Model: Llama 3-8B (BF16, 16 GB, loaded once)
  ├── GPU Adapter Cache (LRU, 8 adapters × 50MB = 400MB)
  │     Hit  → apply adapter, generate (~80ms)
  │     Miss → load from CPU RAM (~5ms), then generate
  └── CPU Adapter Cache (all 100 adapters × 50MB = 5GB)
        Miss → load from S3 (~150ms), cache in CPU

CAPACITY PLANNING:
  Per node: 8 GPU-cached adapters, ~800 tok/s throughput
  5,000 RPS × 150 tokens avg = 750,000 tok/s needed
  Nodes needed: 750,000 / 800 ≈ 940 nodes
  
  With 8× adapter concurrency per node (vLLM continuous batching):
  Effective tok/s per node: ~6,400 tok/s
  Nodes needed: 750,000 / 6,400 ≈ 120 nodes (A100 80GB)
  Cost: 120 × $2/hr = $240/hr on-demand

CACHE STRATEGY:
  Hot adapters (top 20% = 20 adapters, handle 80% of requests)
    → Always pinned in GPU cache
  Warm adapters (next 30 = 30 adapters)
    → CPU RAM, promote to GPU on request
  Cold adapters (remaining 50)
    → S3, load time ~150ms (acceptable for rare clients)

ADMISSION CONTROL:
  Per-tenant rate limiting: 50 RPS max per tenant
  Global circuit breaker: if GPU memory > 90%, reject new cold adapter loads
  Queue depth limit: 100 pending requests per GPU group

vLLM config:
  --enable-lora
  --max-loras 8          # GPU-cached
  --max-cpu-loras 100    # CPU-cached  
  --max-lora-rank 64
  --gpu-memory-utilization 0.90
```

---

*Next: [04 — Implementation](./04_implementation.md)*
