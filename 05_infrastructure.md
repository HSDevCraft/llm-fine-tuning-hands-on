# Module 05 — Infrastructure for LLM Fine-Tuning

## Learning Objectives

- Size GPU memory requirements accurately before starting training
- Configure Flash Attention 2, gradient checkpointing, and mixed precision
- Set up multi-GPU training with FSDP and DeepSpeed ZeRO
- Evaluate cloud vs. on-premise trade-offs for different model sizes

---

## 5.1 Memory Anatomy of LLM Training

Understanding exactly what occupies GPU memory prevents OOM surprises:

```
┌─────────────────────────────────────────────────────────────────┐
│              GPU MEMORY BREAKDOWN (Training)                    │
├─────────────────────────────────────────────────────────────────┤
│ Model Parameters                                                │
│   BF16: N × 2 bytes                                            │
│   FP32: N × 4 bytes                                            │
├─────────────────────────────────────────────────────────────────┤
│ Gradients                                                       │
│   Same dtype as parameters: N × 2 or 4 bytes                  │
├─────────────────────────────────────────────────────────────────┤
│ Optimizer States (Adam)                                         │
│   First moment (m):  N × 4 bytes (always FP32)                │
│   Second moment (v): N × 4 bytes (always FP32)                │
│   = N × 8 bytes total                                          │
├─────────────────────────────────────────────────────────────────┤
│ Activations (most variable!)                                    │
│   Without grad_checkpoint: O(L × B × S × d)                   │
│   With grad_checkpoint:    O(L × d) — recomputed per layer     │
│   Typical: 1-20 GB depending on batch size and seq length      │
├─────────────────────────────────────────────────────────────────┤
│ CUDA Kernels + Fragmentation overhead: ~1-2 GB                 │
└─────────────────────────────────────────────────────────────────┘
```

### Quick Memory Calculator

```python
def estimate_training_memory_gb(
    param_billions: float,
    batch_size: int,
    seq_length: int,
    hidden_dim: int,
    num_layers: int,
    method: str = "qlora",
) -> dict[str, float]:
    B = 1e9
    
    if method == "full_fp32":
        params_mem = param_billions * B * 4          # FP32 params
        grad_mem = param_billions * B * 4            # FP32 grads
        optim_mem = param_billions * B * 8           # Adam (m+v)
    elif method == "full_bf16":
        params_mem = param_billions * B * 2          # BF16 params
        grad_mem = param_billions * B * 2            # BF16 grads
        optim_mem = param_billions * B * 8           # FP32 Adam (m+v)
    elif method == "lora":
        trainable_ratio = 0.003                      # ~0.3% trainable
        params_mem = param_billions * B * 2          # BF16 base (frozen)
        grad_mem = param_billions * B * trainable_ratio * 4
        optim_mem = param_billions * B * trainable_ratio * 8
    elif method == "qlora":
        params_mem = param_billions * B * 0.5        # 4-bit base
        trainable_ratio = 0.003
        grad_mem = param_billions * B * trainable_ratio * 4
        optim_mem = param_billions * B * trainable_ratio * 8
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Activation memory (with gradient checkpointing)
    activation_mem = (
        num_layers * batch_size * seq_length * hidden_dim * 2 / 1e9
    )  # BF16
    
    overhead = 2 * 1e9  # CUDA + fragmentation
    
    total = params_mem + grad_mem + optim_mem + activation_mem + overhead
    return {
        "params_gb": params_mem / 1e9,
        "gradients_gb": grad_mem / 1e9,
        "optimizer_gb": optim_mem / 1e9,
        "activations_gb": activation_mem,
        "overhead_gb": overhead / 1e9,
        "total_gb": total / 1e9,
    }

# Examples
for model, size in [("7B", 7), ("13B", 13), ("70B", 70)]:
    est = estimate_training_memory_gb(size, batch_size=1, seq_length=2048,
                                       hidden_dim=4096, num_layers=32, method="qlora")
    print(f"{model} QLoRA: {est['total_gb']:.1f} GB")
# 7B QLoRA:  ~6.2 GB
# 13B QLoRA: ~11.5 GB
# 70B QLoRA: ~45.0 GB
```

---

## 5.2 GPU Selection Guide

### Consumer / Prosumer GPUs

| GPU          | VRAM  | BF16 TFLOPS | Max Model (QLoRA) | Cost/hr (cloud) |
|--------------|-------|-------------|-------------------|-----------------|
| RTX 4090     | 24 GB | 165 TFLOPS  | 34B               | ~$0.80          |
| RTX 3090     | 24 GB | 71 TFLOPS   | 34B               | ~$0.50          |
| RTX 4080     | 16 GB | 97 TFLOPS   | 13B               | ~$0.50          |
| A10G         | 24 GB | 125 TFLOPS  | 34B               | ~$1.00          |

### Data Center GPUs

| GPU          | VRAM   | BF16 TFLOPS | NVLink | Max Model (QLoRA) | Cost/hr |
|--------------|--------|-------------|--------|-------------------|---------|
| A100 40GB    | 40 GB  | 312 TFLOPS  | Yes    | 65B               | ~$2.00  |
| A100 80GB    | 80 GB  | 312 TFLOPS  | Yes    | 180B              | ~$3.50  |
| H100 SXM     | 80 GB  | 989 TFLOPS  | Yes    | 180B              | ~$8.00  |
| H100 PCIe    | 80 GB  | 756 TFLOPS  | No     | 180B              | ~$6.00  |
| H200         | 141 GB | 989 TFLOPS  | Yes    | 400B+             | ~$12.00 |
| A6000        | 48 GB  | 155 TFLOPS  | No     | 70B               | ~$2.50  |

### Minimum Requirements by Task

| Task                           | Minimum GPU          | Recommended             |
|--------------------------------|----------------------|-------------------------|
| QLoRA 7B SFT                   | RTX 3090 (24GB)      | A100 40GB               |
| QLoRA 13B SFT                  | A100 40GB            | A100 80GB               |
| QLoRA 70B SFT                  | 2× A100 80GB         | 4× A100 80GB            |
| LoRA 7B SFT (BF16)             | 2× RTX 4090          | A100 80GB               |
| Full FT 7B                     | 4× A100 80GB         | 8× A100 80GB            |
| Full FT 70B                    | 16× A100 80GB        | 32× H100                |

---

## 5.3 Memory Optimization Techniques

### 5.3.1 Flash Attention 2

Flash Attention 2 (Dao, 2023) rewrites the attention computation to be IO-aware, tiling it to fit in SRAM:

```
Standard attention memory: O(N²) — stores full N×N attention matrix
Flash Attention memory:     O(N)  — never materializes full matrix

Speedup: 2–4× faster training; 10–20× memory reduction for attention
```

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    attn_implementation="flash_attention_2",  # Requires flash-attn package
    torch_dtype=torch.bfloat16,
)

# Install: pip install flash-attn --no-build-isolation
```

### 5.3.2 Gradient Checkpointing

Trades compute for memory by recomputing activations during backward pass:

```
Without grad checkpointing:
  Store activations for ALL layers: O(L × B × S × d)
  Memory cost: ~30 GB for Llama 7B, BS=4, S=2048

With grad checkpointing:
  Store only checkpoint activations (every k layers): O(√L × B × S × d)
  Memory savings: ~60–70% reduction
  Compute cost: ~33% more FLOPs (recomputation)
```

```python
# Enable in TrainingArguments
training_args = TrainingArguments(
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},  # Safer mode
)

# Or directly on model
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
```

### 5.3.3 Mixed Precision Training

```
FP32 → BF16 mixed precision workflow:
  Forward pass:  BF16 (fast, low memory)
  Loss scaling:  Not needed (BF16 range > FP16)
  Backward pass: BF16 gradients
  Optimizer:     FP32 master weights (precision for weight updates)
  Weight update: Cast BF16 ← FP32
```

```python
# BF16 is preferred over FP16 for LLM training (wider range, no loss scaling)
training_args = TrainingArguments(
    bf16=True,
    tf32=True,   # Enable TensorFloat-32 on Ampere GPUs (fastest matmul)
)
```

### 5.3.4 CPU Offloading

For extremely memory-constrained scenarios, offload optimizer states or parameters to CPU RAM:

```python
# With DeepSpeed ZeRO-3 (see §5.5)
# Or with PEFT paged optimizer:
training_args = TrainingArguments(
    optim="paged_adamw_32bit",  # Page optimizer states to CPU when needed
)
```

### 5.3.5 Sequence Packing

Instead of padding short sequences to `max_seq_length`, pack multiple sequences into one context:

```
Without packing (wasteful):
  [seq1 (100 tok)] [PAD PAD ... PAD (1924 tok)] → 2048 tokens, 95% wasted

With packing (efficient):
  [seq1 (100)] [sep] [seq2 (850)] [sep] [seq3 (200)] [sep] ... → 2048 tokens, 0% wasted
```

```python
# Enable packing in SFTTrainer
trainer = SFTTrainer(
    ...
    packing=True,
    max_seq_length=2048,
)
# Throughput improvement: typically 2-4× for short-answer datasets
```

---

## 5.4 Multi-GPU Setup with Accelerate

### 5.4.1 Data Parallelism (DDP)

Each GPU holds a full copy of the model. Only gradients are communicated:

```bash
# Launch with torchrun
torchrun --nproc_per_node=4 train.py

# Or with accelerate
accelerate config  # Interactive config wizard
accelerate launch train.py
```

```python
# accelerate config file: accelerate_config.yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
num_processes: 4
mixed_precision: bf16
```

### 5.4.2 FSDP — Fully Sharded Data Parallelism

FSDP shards parameters, gradients, and optimizer states across GPUs:

```
DDP (4 GPUs, 7B model):
  Each GPU: 14 GB (params) + 14 GB (grads) + 56 GB (optim) = 84 GB  ❌
  
FSDP ZeRO-3 (4 GPUs, 7B model):
  Each GPU: (84 GB) / 4 = 21 GB  ✓
```

```python
# fsdp_config.yaml for HuggingFace Accelerate
fsdp_config:
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_backward_prefetch: BACKWARD_PRE
  fsdp_forward_prefetch: true
  fsdp_cpu_ram_efficient_loading: true
  fsdp_offload_params: false
  fsdp_sharding_strategy: FULL_SHARD    # ZeRO-3 equivalent
  fsdp_state_dict_type: FULL_STATE_DICT
  fsdp_sync_module_states: true
  fsdp_transformer_layer_cls_to_wrap: LlamaDecoderLayer
```

```bash
accelerate launch --config_file fsdp_config.yaml train.py
```

---

## 5.5 DeepSpeed ZeRO

DeepSpeed ZeRO (Zero Redundancy Optimizer) eliminates memory redundancy across GPUs:

```
ZeRO Stage 1: Shard optimizer states only
  Memory per GPU = P*2 + G*2 + O*8/N  (N = num GPUs)

ZeRO Stage 2: Shard optimizer states + gradients
  Memory per GPU = P*2 + G*2/N + O*8/N

ZeRO Stage 3: Shard optimizer states + gradients + parameters
  Memory per GPU = P*2/N + G*2/N + O*8/N
  → Linear scaling with number of GPUs!
```

### DeepSpeed Config

```json
{
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto",
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": 1.0,
  "bf16": {"enabled": true},
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1e9,
    "reduce_bucket_size": "auto",
    "stage3_prefetch_bucket_size": "auto",
    "stage3_param_persistence_threshold": "auto",
    "stage3_max_live_parameters": 1e9,
    "stage3_max_reuse_distance": 1e9,
    "stage3_gather_16bit_weights_on_model_save": true,
    "offload_optimizer": {
      "device": "none"
    },
    "offload_param": {
      "device": "none"
    }
  },
  "optimizer": {
    "type": "AdamW",
    "params": {
      "lr": "auto",
      "betas": [0.9, 0.95],
      "eps": 1e-8,
      "weight_decay": "auto"
    }
  },
  "scheduler": {
    "type": "WarmupDecayLR",
    "params": {
      "warmup_min_lr": 0,
      "warmup_max_lr": "auto",
      "warmup_num_steps": "auto",
      "total_num_steps": "auto"
    }
  }
}
```

```python
# Use DeepSpeed with HuggingFace Trainer
training_args = TrainingArguments(
    deepspeed="./ds_config_zero3.json",
    ...
)
```

---

## 5.6 Cloud Provider Comparison

| Provider         | Best GPU Options       | Strengths                              | Weaknesses                    |
|------------------|------------------------|----------------------------------------|-------------------------------|
| **AWS**          | A100 (p4d), H100 (p5) | Best ecosystem, SageMaker integration | Expensive; complex pricing    |
| **GCP**          | A100 (a2), H100 (a3)  | TPU access, Vertex AI                  | Limited spot availability     |
| **Azure**        | A100, H100            | Enterprise support, OpenAI partnership| Complex networking            |
| **Lambda Labs**  | A100, H100            | Cheapest H100 rates (~$2/hr)          | Less managed; DIY setup       |
| **RunPod**       | A40, A100, H100       | Very cheap spot (~$0.8/hr A100)       | Less reliable; limited storage|
| **CoreWeave**    | A100, H100            | Fast H100 availability                | Smaller ecosystem             |
| **Together AI**  | Managed fine-tuning API| Zero setup; pay per token             | Less control; API rate limits |
| **Modal**        | Serverless GPU         | Instant scale, good DX               | Cost unpredictable at scale   |

### Cost Estimates for Common Fine-Tuning Jobs

| Task                          | Hardware           | Time    | Estimated Cost |
|-------------------------------|--------------------|---------|----------------|
| QLoRA 7B, 10K examples        | 1× A100 40GB       | 2–4 hr  | $4–$8          |
| QLoRA 7B, 100K examples       | 1× A100 80GB       | 12–20 hr| $42–$70        |
| QLoRA 13B, 50K examples       | 1× A100 80GB       | 15–25 hr| $52–$87        |
| LoRA 7B (full precision)      | 2× A100 80GB       | 8–12 hr | $56–$84        |
| Full FT 7B, 50K examples      | 4× A100 80GB       | 12–20 hr| $168–$280      |
| DPO 7B (on SFT)               | 1× A100 80GB       | 3–6 hr  | $10–$21        |

---

## 5.7 TPU Considerations

TPUs are Google's custom AI accelerators with different tradeoffs than GPUs:

```
TPU v4 Pod (512 chips): ~110,000 TPU-FLOPS vs. ~4,000 GPU-FLOPS (A100)
BF16 performance:        TPUs natively prefer BF16 (not FP16)
Memory per chip:         32 GB (v4), 96 GB (v5p)
Communication:           High-bandwidth custom mesh > NVLink for large scales
Ecosystem:               JAX (XLA) preferred; PyTorch via torch_xla
```

```python
# PyTorch XLA for TPU training
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl

device = xm.xla_device()
model = model.to(device)

# Use FSDP-like sharding with SPMD
from torch_xla.distributed.fsdp import XlaFullyShardedDataParallel as XFSDP
model = XFSDP(model)
```

**When to choose TPUs over GPUs:**
- Training at scale > 100B tokens
- Already using JAX/Flax framework
- GCP-centric infrastructure
- Pretraining (not fine-tuning) scenarios

---

## 5.8 Throughput Optimization

### Key Metrics

```
MFU (Model FLOP Utilization) = actual TFLOPS / peak TFLOPS
  Target: > 40% MFU (GPT-3 achieved ~45%)
  Good:   > 30%
  Poor:   < 20% (bottlenecked by data/communication)

Tokens/second = batch_size × seq_length × steps/second
  A100 80GB, 7B model, BS=8, S=2048:  ~2,000 tok/s (QLoRA)
```

### Throughput Checklist

```
□ Flash Attention 2 enabled
□ BF16 + TF32 enabled  
□ Gradient checkpointing enabled
□ packing=True (for short-context datasets)
□ group_by_length=True
□ dataloader_num_workers >= 4
□ dataloader_pin_memory=True
□ optim="adamw_torch_fused" or "paged_adamw_32bit"
□ compile with torch.compile() for additional 10–30% speedup
```

```python
# torch.compile for training speedup
model = torch.compile(model, mode="reduce-overhead")
# Note: incompatible with gradient_checkpointing in some setups
# Use mode="default" if issues arise
```

---

## 5.9 Common Infrastructure Pitfalls

| Pitfall                         | Consequence                       | Fix                                      |
|---------------------------------|-----------------------------------|------------------------------------------|
| Not pre-verifying GPU memory    | OOM mid-training (wasted time)    | Run memory estimate before full training |
| Not using Flash Attention 2     | 3–4× slower attention             | Install flash-attn; set attn_impl=FA2    |
| Missing tf32=True on A100       | 30% slower matmul                 | Always set tf32=True on Ampere           |
| Small dataloader workers        | GPU starved, < 50% utilization    | Set num_workers=4–8                      |
| Saving full model with DeepSpeed| ~30 min merge step on large models| Use stage3_gather_16bit_weights=true     |
| No checkpoint resume            | Lost training on preemption       | save_steps=100; resume_from_checkpoint   |
| Single GPU for 70B QLoRA        | Doesn't fit even with QLoRA       | Use 2× A100 80GB minimum for 70B         |

---

## Module Interview Q&A — Infrastructure

**Q: What is the roofline model and how do you use it to diagnose GPU bottlenecks?**

A: The roofline model plots achievable performance (FLOP/s) against arithmetic intensity (FLOPs/byte). Every kernel sits either on the **memory bandwidth roof** (memory-bound: most time spent loading data) or the **compute roof** (compute-bound: most time on arithmetic). For LLM training:
- **Small batch sizes (1–4):** Memory-bound — each matrix multiply loads weights but performs few FLOPs. Increasing batch size moves you toward compute-bound.
- **Large batch sizes (32+):** Compute-bound — arithmetic intensity is high, GPU utilization improves.
- **Diagnosis:** Use `torch.profiler` or `nsys`. If memory bandwidth utilization > 80% and compute utilization < 40% → memory-bound. Fix: increase batch size, reduce sequence length, use Flash Attention.

---

**Q: Explain the four types of parallelism used for large model training and when to use each.**

A:
- **Data Parallelism (DDP):** Each GPU holds a full model copy, processes different batches, gradients averaged. Simple, high efficiency. Use when model fits in one GPU.
- **Pipeline Parallelism (PP):** Split layers across GPUs (GPU 0 gets layers 0-8, GPU 1 gets 9-16, etc.). Reduces model memory per GPU but introduces pipeline "bubbles" (idle time). Use for 100B+ models that don't fit in memory even with other techniques.
- **Tensor Parallelism (TP):** Split individual weight matrices across GPUs (each GPU holds half the columns/rows). Requires high-bandwidth NVLink between GPUs. Use within a node for 70B+ models.
- **Sequence Parallelism (SP):** Split the sequence dimension across GPUs. Used in conjunction with TP for very long contexts.

**Practical recipe for 70B on 8×A100:** ZeRO-3 (FSDP) for data+optimizer sharding + TP within node + no PP (avoids bubble overhead for fine-tuning).

---

**Q: What is ZeRO and what does each stage shard?**

A: ZeRO (Zero Redundancy Optimizer) progressively eliminates redundant copies of training state across data-parallel GPUs:
- **ZeRO-1:** Shards optimizer states only (m, v for Adam). 4× memory reduction vs baseline.
- **ZeRO-2:** Shards optimizer states + gradients. 8× reduction. Weights still replicated.
- **ZeRO-3 / FSDP:** Shards optimizer states + gradients + model weights. ~N× reduction where N = number of GPUs. All data, including weights, is gathered from all GPUs on demand for each layer's forward/backward pass.

Each shard is gathered via `all_gather` before use and freed after — this adds communication overhead (~15% latency on NVLink, ~30% on InfiniBand). ZeRO-3 is the right choice when: model doesn't fit in a single GPU's memory even with quantization.

---

**Q: How does Flash Attention avoid materializing the full attention matrix?**

A: Standard attention materializes `S = QK^T / sqrt(d_k)` — an `(N×N)` matrix in HBM — then softmax, then `O = SV`. For N=4096, this is 4096×4096×4 bytes = 64MB per head per forward pass.

Flash Attention uses **tiling**: processes attention in blocks of size `B_r × B_c` that fit in SRAM (~20MB). For each tile:
1. Loads Q, K, V tiles from HBM to SRAM (fast)
2. Computes partial attention scores
3. Applies online softmax normalization (running max/sum tracking)
4. Accumulates output O without materializing the full matrix
5. Writes only O back to HBM

Memory: O(N) instead of O(N²). Speed: 2–4× faster because SRAM bandwidth (~19 TB/s) >> HBM bandwidth (~2 TB/s).

---

**Q: What is gradient checkpointing and what is the compute-memory trade-off?**

A: During standard backprop, all forward activations are stored in memory for use in the backward pass — consuming O(L × batch × seq × d) memory where L = layers. Gradient checkpointing discards activations after the forward pass and recomputes them during backpropagation when needed:

```
Standard:    Store all activations → O(L) memory, O(1) extra compute
Checkpointing: Store only selected "checkpoints" → O(sqrt(L)) memory, O(1) extra forward pass
```

**Trade-off:** Saves 60–70% of activation memory at the cost of ~33% more compute (one extra forward pass per layer during backward). For fine-tuning where compute is cheaper than memory, this is almost always worth it. Enable with `gradient_checkpointing=True` in `TrainingArguments`.

---

**Q: How do you select between A100 vs H100 for fine-tuning? What about consumer GPUs?**

A:

| GPU | Memory | BF16 TFLOPS | Use Case | Cost |
|-----|--------|-------------|----------|------|
| RTX 4090 | 24 GB | 82.6 | QLoRA 7B fine-tuning | $1,600 |
| A100 40GB | 40 GB | 312 | LoRA 13B, QLoRA 70B | $12,000 |
| A100 80GB | 80 GB | 312 | Full FT 7B, LoRA 70B | $20,000 |
| H100 80GB | 80 GB | 989 (FP8) | Any model, fastest | $35,000 |

**Decision rules:**
- Personal project / budget: RTX 4090 (QLoRA only)
- Production 7B weekly retraining: A100 40GB spot ($1.30/hr)
- Production 70B fine-tuning: 2–4× A100 80GB
- Maximum throughput / training speed: H100 (3× faster than A100 for same job)
- H100 breakeven vs A100: If training runs >8 hours/week, H100's 3× speed pays back cost difference in ~6 months.

---

**Q: What causes GPU utilization to be low (<70%) during training and how do you fix it?**

A: Common causes ranked by frequency:
1. **CPU data loading bottleneck:** `dataloader_num_workers=0` or too small. Fix: set to 4–8. Profile with `nvidia-smi` — if GPU utilization oscillates (spikes to 100%, drops to 0%), this is the cause.
2. **Small batch size:** Not enough work per kernel launch. Fix: increase batch size (with gradient accumulation to maintain effective batch size).
3. **Sequence length too short:** Each matrix multiply is too small to saturate compute. Fix: use packing to fill context windows.
4. **Memory fragmentation:** After many alloc/free cycles, GPU memory becomes fragmented. Fix: `torch.cuda.empty_cache()` or restart training.
5. **Python GIL bottleneck:** Heavy preprocessing in the main thread. Fix: preprocess and cache the dataset before training.

---

## System Design: Multi-Node GPU Training Cluster

**Problem:** "Design the infrastructure to fine-tune a 70B model on 128 A100 80GB GPUs with fault tolerance."

```
HARDWARE TOPOLOGY:
  16 nodes × 8×A100 80GB each = 128 GPUs total
  Intra-node: NVLink (600 GB/s bidirectional) — for tensor parallelism
  Inter-node: InfiniBand HDR 200Gbps — for data parallelism all-reduce
  Storage: Shared NFS (100 GB/s) for checkpoints + dataset

PARALLELISM STRATEGY:
  Tensor Parallelism (TP): 8 (within each node via NVLink)
  Data Parallelism (DP):   16 (across nodes via InfiniBand)
  Pipeline Parallelism:    1 (disable for fine-tuning — bubbles too costly)
  Total GPUs: TP × DP = 8 × 16 = 128 ✓
  
  Memory per GPU: 70B × 2 bytes / 128 = ~1.1 GB model weights
  After ZeRO-3: each GPU holds 1.1 GB model shard → fits in 80 GB easily
  Activation memory: ~10 GB per GPU with gradient checkpointing

FAULT TOLERANCE:
  Checkpoint strategy:
    - Save full model state every 30 minutes to shared NFS
    - On node failure: coordinator detects via heartbeat timeout (30s)
    - Relaunch failed ranks with latest checkpoint
    - Elastic training: reduce DP degree from 16 to 15 if one node lost
    
  Spot instance handling (AWS):
    - Use AWS P4d spot instances (8×A100)
    - 2-minute warning before preemption → trigger checkpoint
    - Auto-relaunch with SageMaker Training or Ray Train
    - Expected preemption rate: ~5% per hour → checkpoint every 20 min

TRAINING CONFIGURATION (DeepSpeed ZeRO-3):
  {
    "zero_optimization": {
      "stage": 3,
      "offload_optimizer": {"device": "cpu"},  // for 70B
      "overlap_comm": true,
      "contiguous_gradients": true
    },
    "gradient_accumulation_steps": 4,
    "gradient_clipping": 1.0,
    "bf16": {"enabled": true},
    "train_micro_batch_size_per_gpu": 1
  }

MONITORING:
  - DCGM (Data Center GPU Manager): GPU health, ECC errors, temperature
  - Prometheus + Grafana: training loss, throughput (tokens/sec), GPU utilization
  - Alert on: loss spike, GPU memory >95%, any GPU error, inter-node bandwidth drop
  
EXPECTED THROUGHPUT:
  70B forward pass FLOPs: ~6 × 70B × seq_len ≈ 6.72×10¹² FLOPs/step (seq=1024)
  A100 theoretical: 312 TFLOPS BF16
  128 GPUs: 40,000 TFLOPS total
  MFU (Model FLOP Utilization) target: 35–45% for 70B with ZeRO-3
  Effective: 14,000–18,000 TFLOPS → ~2,000–2,600 tokens/sec training throughput
```

---

*Next: [06 — Evaluation and Benchmarking](./06_evaluation_benchmarking.md)*
