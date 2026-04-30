# Quick Reference — LLM Fine-Tuning & Hallucination Mitigation

---

## Memory Formulas

```
Full FT Memory (BF16 + Adam):
  Total = N × (2 + 2 + 8) bytes = N × 12 bytes
  7B model: 7 × 10⁹ × 12 = 84 GB

LoRA Memory:
  Base model (BF16): N × 2 bytes
  Adapters (r% of N): N × r × 12 bytes   (r ≈ 0.3% for rank 16)
  7B model (r=16): ~14 GB base + ~0.3 GB adapters = ~16 GB total

QLoRA Memory:
  Base model (NF4): N × 0.5 bytes
  Adapters (BF16):  N × 0.003 × 12 bytes
  7B model (r=64): ~3.5 GB base + ~1.3 GB adapters = ~6 GB total

Activation Memory (with grad checkpointing):
  = L × B × S × d × 2 bytes
  L=layers, B=batch_size, S=seq_len, d=hidden_dim
```

---

## LoRA Formula

```
W' = W + ΔW = W + B·A · (α/r)

Parameters saved = dk - r(d+k) ≈ dk (1 - 2r/min(d,k))
Compression ratio = min(d,k) / r

r=16, d=k=4096: compression = 256×
r=64, d=k=4096: compression = 64×
```

---

## DPO Loss

```
L_DPO = -E[(x,y_w,y_l)] [log σ(
    β · log π_θ(y_w|x)/π_ref(y_w|x)
  - β · log π_θ(y_l|x)/π_ref(y_l|x)
)]

β = KL penalty (0.1 recommended)
π_ref = frozen SFT checkpoint
```

---

## BLEU / ROUGE Quick Interpretation

```
BLEU Score:
  < 10:  Useless
  10-20: Understandable with effort
  20-30: Understandable
  30-40: Good quality
  > 40:  High quality / near human

ROUGE-1 F1 (Summarization):
  < 30:  Poor
  30-40: Moderate
  40-50: Good
  > 50:  Excellent
```

---

## Perplexity Reference Points (WikiText-2)

```
GPT-2 Large:  18.3
Llama-2 7B:    5.47
Llama-2 13B:   4.88
Llama-3 8B:    4.81
Claude 3 Sonnet: ~3.5 (estimated)
```

---

## GPU Memory Quick Reference

| Model  | Full FT   | LoRA (r=16) | QLoRA (r=64) |
|--------|-----------|-------------|--------------|
| 7B     | ~84 GB    | ~16 GB      | ~6 GB        |
| 13B    | ~156 GB   | ~28 GB      | ~10 GB       |
| 34B    | ~408 GB   | ~72 GB      | ~20 GB       |
| 70B    | ~840 GB   | ~145 GB     | ~40 GB       |

---

## Hyperparameter Cheat Sheet

| Parameter             | SFT (LoRA)     | SFT (QLoRA)    | DPO           |
|-----------------------|----------------|----------------|---------------|
| learning_rate         | 1e-4 – 3e-4    | 1e-4 – 2e-4    | 5e-6 – 5e-5   |
| lora_r                | 16–64          | 32–128         | 16–32         |
| lora_alpha            | 2×r            | 2×r            | 2×r           |
| lora_dropout          | 0.05           | 0.05           | 0.05          |
| num_epochs            | 2–5            | 2–5            | 1–2           |
| warmup_ratio          | 0.05           | 0.05           | 0.1           |
| scheduler             | cosine         | cosine         | linear        |
| weight_decay          | 0.0            | 0.0            | 0.01          |
| max_grad_norm         | 1.0            | 1.0            | 1.0           |
| beta (DPO)            | N/A            | N/A            | 0.1           |
| optim                 | adamw_fused    | paged_adamw_32bit | paged_adamw_32bit |

---

## PEFT Method Comparison

| Method      | Params %  | Memory  | Perf   | Overhead | Recommended |
|-------------|-----------|---------|--------|----------|-------------|
| Full FT     | 100%      | 84 GB+  | Best   | None     | Max perf only |
| LoRA r=16   | 0.25%     | ~16 GB  | High   | None     | ✅ Default   |
| LoRA r=64   | ~1%       | ~20 GB  | Higher | None     | Complex tasks |
| QLoRA r=64  | 0.5%      | ~6 GB   | High   | None     | ✅ GPU-limited|
| DoRA        | ~0.25%    | ~16 GB  | Higher | None     | LoRA+ option  |
| IA³         | 0.004%    | Minimal | Low-Med| None     | Few-shot only |
| Prefix      | 0.01%     | Minimal | Medium | Minimal  | Not recommended|

---

## Alignment Methods Quick Comparison

| Method | Models Needed | Stable | Cost vs SFT | Best When |
|--------|---------------|--------|-------------|-----------|
| RLHF   | SFT + RM + Policy | Sometimes | 5×  | Large scale, has RM budget |
| DPO    | SFT + Policy  | Yes    | 1.5×        | ✅ Default alignment choice |
| ORPO   | Policy only   | Yes    | 1×          | Memory-constrained         |
| KTO    | Policy only   | Yes    | 1.2×        | Only win/loss labels (no pairs) |

---

## Hallucination Rate Targets

```
Medical / Legal:       < 1% (use human review)
Financial data:        < 1% (use validation pipeline)
Customer support:      < 5%
General QA:            < 10%
Creative writing:      Not applicable (factuality not primary)
```

---

## Mitigation Technique Decision Tree

```
Is the task grounded in a specific document / database?
  YES → RAG + faithfulness NLI check
  NO  ↓

Does the task require mathematical reasoning?
  YES → Self-consistency (n=10) + calculator tool
  NO  ↓

Is factuality critical (medical/legal/financial)?
  YES → FactScore pipeline + human review
  NO  ↓

Is the task open-domain factual QA?
  YES → Uncertainty prompting + low temperature (0.1-0.3)
  NO  ↓

Is the task long-form generation?
  YES → FLARE (active retrieval) + semantic entropy
  NO  ↓

General response → Uncertainty instructions + post-hoc NLI validation
```

---

## Inference Speed Reference (tokens/second, single A100 80GB)

| Model      | Method          | Batch=1  | Batch=8  |
|------------|-----------------|----------|----------|
| Llama-3 8B | BF16 (vLLM)     | ~80 t/s  | ~500 t/s |
| Llama-3 8B | INT4 GPTQ       | ~150 t/s | ~900 t/s |
| Llama-3 70B| BF16 (2× A100)  | ~20 t/s  | ~120 t/s |
| Llama-3 70B| INT4 GPTQ (1×)  | ~35 t/s  | ~200 t/s |

---

## Benchmarks Quick Reference

| Benchmark   | Llama-3 8B | Llama-3 70B | GPT-4     |
|-------------|------------|-------------|-----------|
| MMLU (5-shot)| 66.6%     | 82.0%       | 86.4%     |
| GSM8K        | 79.6%      | 93.0%       | 94.2%     |
| HumanEval    | 62.2%      | 81.7%       | 87.1%     |
| MATH         | 30.0%      | 50.4%       | 67.0%     |
| MT-Bench     | 8.1/10     | 8.9/10      | 9.0/10    |

---

## 30 Most-Tested Interview Questions

**Foundations**
1. What is the difference between pretraining and fine-tuning?
2. What is catastrophic forgetting and how do you mitigate it?
3. Why does LIMA show 1K examples can match 52K examples?
4. What is the alignment tax?

**PEFT Methods**
5. Explain LoRA. What are A and B matrices? What does rank r control?
6. How does QLoRA differ from LoRA? What is NF4?
7. What is rsLoRA and why does it matter for high rank?
8. What is DoRA and how does it improve on LoRA?
9. When would you choose IA³ over LoRA?
10. What are the target_modules in LoRA and how do you select them?

**Training**
11. What is the DPO loss function? What does β control?
12. How does ORPO eliminate the reference model?
13. What is gradient checkpointing and what is the compute vs memory tradeoff?
14. What is Flash Attention 2 and how does it reduce memory from O(N²) to O(N)?
15. How does FSDP differ from DDP? When do you use ZeRO Stage 3?

**Data**
16. How do you format a chat dataset for LLM training? What is loss masking?
17. What is the Self-Instruct pipeline?
18. How do you evaluate data quality programmatically?
19. What is MinHash LSH and why is it used for deduplication?

**Hallucination**
20. What are intrinsic vs. extrinsic hallucinations?
21. Why do LLMs hallucinate — explain the 3 root causes.
22. What is FactScore? How does it differ from ROUGE?
23. How does self-consistency decoding reduce hallucinations?
24. What is semantic entropy and how does it measure uncertainty?

**RAG**
25. Explain dense vs. sparse retrieval. What is hybrid search?
26. What is a CrossEncoder reranker and when is it worth the cost?
27. What is FLARE? How does it differ from standard RAG?
28. How do you measure faithfulness in a RAG system?

**Deployment**
29. What is PagedAttention (vLLM) and why does it improve throughput?
30. What is speculative decoding? What speedup can you expect?

---

## Common Pitfalls

| Pitfall                          | Module | Fix                                    |
|----------------------------------|--------|----------------------------------------|
| Wrong chat template              | 02     | Always use tokenizer.apply_chat_template|
| LoRA missing MLP modules         | 03     | Add gate/up/down_proj to target_modules|
| Forgetting use_cache=False       | 04     | model.config.use_cache = False         |
| Not using paged optimizer with QLoRA| 04  | optim="paged_adamw_32bit"              |
| High learning rate with LoRA     | 04     | Use 1e-4 to 2e-4 (not 1e-5)           |
| Evaluating on training data      | 06     | Always hold out test set before cleaning|
| Single metric evaluation         | 06     | Use perplexity + task metric + human   |
| Reporting hallucination on benchmarks, not production | 07 | Measure on real queries |
| RAG without reranking            | 08     | Add CrossEncoder reranker for k > 5   |
| Not merging LoRA before serving  | 10     | merge_and_unload() before production  |

---

## Acronym Table

| Acronym | Full Form                                          |
|---------|----------------------------------------------------|
| SFT     | Supervised Fine-Tuning                             |
| PEFT    | Parameter-Efficient Fine-Tuning                    |
| LoRA    | Low-Rank Adaptation                                |
| QLoRA   | Quantized LoRA                                     |
| DoRA    | Weight-Decomposed Low-Rank Adaptation              |
| rsLoRA  | Rank-Stabilized LoRA                               |
| IA³     | Infused Adapter by Inhibiting and Amplifying Activations|
| RLHF    | Reinforcement Learning from Human Feedback         |
| DPO     | Direct Preference Optimization                     |
| ORPO    | Odds Ratio Preference Optimization                 |
| KTO     | Kahneman-Tversky Optimization                      |
| CPT     | Continued Pretraining                              |
| CLM     | Causal Language Modeling                           |
| FSDP    | Fully Sharded Data Parallel                        |
| PPO     | Proximal Policy Optimization                       |
| KV      | Key-Value (attention cache)                        |
| MFU     | Model FLOP Utilization                             |
| NLI     | Natural Language Inference                         |
| TTFT    | Time to First Token                                |
| TBT     | Time Between Tokens                                |
| ECE     | Expected Calibration Error                         |
| IAA     | Inter-Annotator Agreement                          |
| RAG     | Retrieval-Augmented Generation                     |
| FLARE   | Forward-Looking Active REtrieval                   |
| PRM     | Process Reward Model                               |
| CoT     | Chain of Thought                                   |
| PPL     | Perplexity                                         |
| NF4     | Normal Float 4 (quantization data type)            |
| GPTQ    | Generative Pre-Trained Transformer Quantization    |
| AWQ     | Activation-Aware Weight Quantization               |
