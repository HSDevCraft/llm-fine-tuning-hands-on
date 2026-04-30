# Module 01 — Foundations of LLM Fine-Tuning

## Learning Objectives

- Understand the distinction between pretraining, fine-tuning, and alignment
- Explain transfer learning and why it works for LLMs
- Describe instruction tuning, domain adaptation, and their use cases
- Compare RLHF, DPO, ORPO, and other alignment techniques with trade-offs

---

## 1.1 The LLM Development Stack

```
┌─────────────────────────────────────────────────────────────┐
│                    ALIGNMENT LAYER                          │
│         RLHF / DPO / ORPO / Constitutional AI              │
├─────────────────────────────────────────────────────────────┤
│                 FINE-TUNING LAYER                           │
│    Instruction Tuning / Domain Adaptation / Task SFT       │
├─────────────────────────────────────────────────────────────┤
│                  PRETRAINING LAYER                          │
│       Next-token prediction on trillions of tokens         │
│        (Language modeling, world knowledge compression)     │
└─────────────────────────────────────────────────────────────┘
```

Each layer builds on the previous. You cannot alignment-tune a model that was not pretrained, and a model that skips instruction tuning will produce incoherent outputs regardless of RLHF.

---

## 1.2 Pretraining vs. Fine-Tuning

### Pretraining

Pretraining is the computationally expensive phase where a model learns general language representations from massive corpora (C4, The Pile, RedPajama, FineWeb). The training objective is **causal language modeling (CLM)**:

```
Loss = -1/T * Σ log P(x_t | x_<t; θ)
```

Key facts:
- GPT-4 class: ~10^25 FLOP, hundreds of billions of tokens
- Llama-3 70B: trained on 15T tokens
- Cost: $1M–$100M+ depending on scale
- Result: a model with world knowledge but no instruction-following ability

### Fine-Tuning

Fine-tuning adapts a pretrained model to a specific task or style. It is orders of magnitude cheaper:

| Dimension        | Pretraining           | Fine-Tuning              |
|------------------|-----------------------|--------------------------|
| Data size        | Trillions of tokens   | Thousands–millions       |
| Compute          | 10^23–10^26 FLOP      | 10^17–10^21 FLOP         |
| Cost             | $1M–$100M+            | $10–$10,000              |
| Duration         | Weeks–months          | Hours–days               |
| Objective        | Next-token prediction | Task loss / preference   |
| Starting point   | Random init           | Pretrained checkpoint    |
| Output           | Base LM               | Task/instruction model   |

**Why fine-tuning works:** Neural networks trained on large corpora develop hierarchical representations. Early layers capture syntax and morphology; middle layers encode semantics and entities; late layers encode task-level abstractions. Fine-tuning modifies primarily the later layers while preserving the lower-level representations — this is the empirical basis of transfer learning for NLP.

### Catastrophic Forgetting

A key challenge: fine-tuning on a narrow dataset causes the model to "forget" general capabilities. Mitigations:
- **Low learning rate** (1e-5 to 5e-5) — gentle weight updates
- **PEFT methods** — freeze most weights, train only adaptors
- **Replay/data mixing** — include general data in fine-tuning corpus
- **Elastic Weight Consolidation (EWC)** — penalize changes to weights important for previous tasks

---

## 1.3 Transfer Learning in LLMs

Transfer learning in NLP has evolved through three paradigms:

```
Feature Extraction (Word2Vec era)
    → Pretrain embeddings, freeze them, train classifier on top

Fine-Tuning (BERT era)
    → Pretrain encoder, add task head, fine-tune all weights

Prompting / In-Context Learning (GPT-3 era)
    → No weight update; task specified via prompt at inference
    
Instruction Fine-Tuning + PEFT (Current era)
    → Efficient adaptation: train ~1% of parameters
```

### Why Larger Models Transfer Better

Empirically, larger pretrained models achieve better results on downstream tasks with less fine-tuning data. This is the **foundation model hypothesis**: scale creates general-purpose feature extractors that transfer across tasks with minimal adaptation.

Scaling laws (Chinchilla, 2022):

```
L(N, D) = E + A/N^α + B/D^β

Where:
  L = cross-entropy loss
  N = model parameters
  D = training tokens
  E = irreducible (Bayes) error
  α ≈ 0.34, β ≈ 0.28 (empirically derived)
```

**Practical implication:** A smaller model trained on more tokens often outperforms a larger model trained on fewer tokens. Llama-3 8B (15T tokens) outperforms earlier 65B models trained on 1.4T tokens.

---

## 1.4 Instruction Tuning

Instruction tuning (also called **Supervised Fine-Tuning / SFT**) trains a base model to follow natural language instructions. It was the key innovation that made GPT-3 → InstructGPT.

### Training Format

```
System: You are a helpful assistant.
User: What is the capital of France?
Assistant: The capital of France is Paris.
```

The model is trained only on the **assistant** tokens (loss mask on user/system tokens).

### Loss Masking

```python
# Only compute loss on assistant response tokens
labels = input_ids.clone()
labels[labels == tokenizer.pad_token_id] = -100  # ignore padding
labels[:, :response_start_idx] = -100             # ignore prompt
```

### Dataset Scale for Instruction Tuning

Counterintuitively, **quality > quantity** for instruction tuning:

| Dataset     | Size       | Result                          |
|-------------|------------|---------------------------------|
| FLAN        | 1.8M items | Strong multi-task generalization|
| Alpaca      | 52K items  | Reasonable instruction following|
| LIMA        | 1K items   | Competitive with 52K if curated |
| WizardLM    | 70K items  | Strong complex reasoning        |

**LIMA paper finding (Zhou et al., 2023):** 1,000 carefully curated examples matched 52,000 Alpaca examples on quality metrics. Data quality dominates quantity for SFT.

### Instruction Tuning Variants

- **Single-task SFT**: Only one task type (e.g., summarization)
- **Multi-task SFT**: Many task types in one training run (FLAN-style)
- **Chat SFT**: Multi-turn conversations with system prompt
- **Tool-use SFT**: Training function-calling / tool invocation format

---

## 1.5 Domain Adaptation

Domain adaptation makes a general model specialized for a specific domain (medical, legal, code, finance). Two approaches:

### Continued Pretraining (CPT)

Train the base model further on domain-specific text using the same CLM objective:

```
[STAGE 1] Pretrained Base Model (general)
     ↓
[STAGE 2] Continued Pretraining on domain corpus
           (e.g., PubMed papers, legal briefs, GitHub code)
     ↓
[STAGE 3] SFT on domain-specific instruction pairs
     ↓
[STAGE 4] (Optional) RLHF / DPO alignment
```

Examples:
- **BioMedLM** — GPT-2 continued on PubMed
- **CodeLlama** — Llama-2 continued on code (500B tokens)
- **Legalease-LM** — Llama-2 continued on legal documents

### Direct Domain SFT

Skip CPT and directly SFT on domain-specific instruction pairs. Faster and cheaper, but the model lacks deep domain vocabulary/knowledge from pretraining.

**When to use CPT vs. direct SFT:**

| Scenario                                | Recommendation        |
|-----------------------------------------|-----------------------|
| Highly technical vocabulary             | CPT → SFT             |
| Many domain documents available         | CPT → SFT             |
| Limited domain data (< 100M tokens)     | Direct SFT            |
| Time/budget constrained                 | Direct SFT            |
| Need deep factual accuracy              | CPT → SFT             |

---

## 1.6 Alignment Techniques

Alignment ensures models produce helpful, harmless, and honest outputs. It addresses the gap between "next-token prediction" (what models optimize) and "user satisfaction" (what we actually want).

### 1.6.1 RLHF — Reinforcement Learning from Human Feedback

The pipeline that powered InstructGPT, ChatGPT, and Claude 1/2:

```
┌──────────────────────────────────────────────────────────┐
│                    RLHF Pipeline                         │
│                                                          │
│  Step 1: Supervised Fine-Tuning (SFT)                   │
│    Human demonstrations → SFT model                     │
│                    ↓                                     │
│  Step 2: Reward Model Training                          │
│    Human preference labels (A > B) → Reward Model (RM)  │
│                    ↓                                     │
│  Step 3: PPO Optimization                               │
│    RL agent (SFT model) maximizes RM score              │
│    Subject to KL penalty: KL(π_θ || π_ref) < δ         │
└──────────────────────────────────────────────────────────┘
```

**Reward Model Training:**

Given pairs of completions (y_w preferred over y_l for prompt x):

```
L_RM = -E[log σ(r(x, y_w) - r(x, y_l))]
```

**PPO Objective:**

```
L_PPO = E[min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]

With KL penalty:
objective = r_θ(x,y) - β * KL[π_θ(y|x) || π_ref(y|x)]
```

**RLHF Pitfalls:**
- **Reward hacking**: Model finds adversarial outputs that score high on RM but are low quality
- **RM overfitting**: Reward model memorizes annotator preferences
- **KL collapse**: Too high KL penalty → model doesn't move from SFT init
- **Annotator disagreement**: Different humans give conflicting preferences
- **Cost**: Requires 3 separate models (SFT, RM, policy), expensive to train

### 1.6.2 DPO — Direct Preference Optimization

DPO (Rafailov et al., 2023) eliminates the reward model and PPO loop. It directly optimizes the SFT model using preference pairs.

**Key insight:** There is a closed-form mapping between reward functions and optimal policies. DPO optimizes this mapping directly.

**DPO Loss:**

```
L_DPO(π_θ; π_ref) = -E[(x,y_w,y_l)] [
    log σ(
        β * log π_θ(y_w|x)/π_ref(y_w|x)
        - β * log π_θ(y_l|x)/π_ref(y_l|x)
    )
]
```

Where:
- `π_θ` = policy being trained
- `π_ref` = frozen reference model (SFT checkpoint)
- `β` = KL regularization coefficient (typically 0.1–0.5)
- `y_w` = preferred completion, `y_l` = rejected completion

**Comparison — RLHF vs DPO:**

| Aspect                  | RLHF                        | DPO                          |
|-------------------------|-----------------------------|------------------------------|
| Models required         | SFT + RM + Policy (3 total) | SFT + Policy (2 total)       |
| Reward model            | Explicit, separate          | Implicit in policy           |
| Training stability      | Can be unstable (PPO)       | Stable (supervised loss)     |
| Compute cost            | 3–5× more than SFT          | ~1.5× SFT                   |
| Online vs offline       | Online (requires sampling)  | Offline (static dataset)     |
| Hyperparameter tuning   | Complex (PPO params)        | Simpler (β only)             |
| Performance             | Slightly better at scale    | Competitive, often preferred |
| Sample efficiency       | Lower                       | Higher                       |

### 1.6.3 ORPO — Odds Ratio Preference Optimization

ORPO (Hong et al., 2024) eliminates the need for a reference model entirely, combining SFT and alignment into a single stage.

**ORPO Loss:**

```
L_ORPO = L_SFT + λ * L_OR

L_SFT = -log P_θ(y_w | x)   (standard cross-entropy on winner)

L_OR = -log σ(
    log [P_θ(y_w|x) / (1 - P_θ(y_w|x))]
    - log [P_θ(y_l|x) / (1 - P_θ(y_l|x))]
)
```

**Advantages over DPO:**
- No reference model needed (saves memory)
- Single training stage
- More memory efficient

### 1.6.4 Other Alignment Methods

| Method          | Key Idea                                          | Paper      |
|-----------------|---------------------------------------------------|------------|
| **PPO**         | RL with clipped surrogate objective               | OpenAI '17 |
| **RLHF**        | PPO + human preference reward model              | Stiennon '20|
| **DPO**         | Closed-form reward-to-policy mapping              | Rafailov '23|
| **IPO**         | Improved DPO; avoids over-fitting to preferences  | Azar '23   |
| **KTO**         | Kahneman-Tversky Optimization; works on non-pairs | Ethayarajh '23|
| **ORPO**        | Single-stage SFT + alignment, no ref model        | Hong '24   |
| **SimPO**       | Simple preference optimization; reference-free    | Meng '24   |
| **Constitutional AI** | Model critiques its own outputs via principles | Bai '22 |
| **RLAIF**       | AI-generated preference labels instead of human  | Lee '23    |

### 1.6.5 Alignment Tax

Alignment often comes at a cost to capability, known as the **alignment tax**. RLHF-tuned models frequently score lower on academic benchmarks (MMLU, HumanEval) than their base counterparts while scoring higher on human preference. The tradeoff is intentional: sacrifice some raw capability for helpfulness and safety.

**Mitigating alignment tax:**
- Use a higher KL penalty β to stay close to the base model
- Use ORPO's combined loss to preserve SFT quality
- Mix preference data with task-specific SFT data

---

## 1.7 Summary and Key Takeaways

| Concept               | One-Line Summary                                              |
|-----------------------|---------------------------------------------------------------|
| Pretraining           | Learns world knowledge from raw text via CLM                 |
| Fine-tuning           | Adapts pretrained weights to task/domain/style               |
| Catastrophic forgetting| Fine-tuning erases general capabilities; mitigate with PEFT  |
| Instruction tuning    | SFT on (instruction, response) pairs; quality > quantity     |
| Domain adaptation     | CPT + SFT for technical domains; direct SFT for simple cases |
| RLHF                  | 3-stage pipeline; powerful but expensive and unstable        |
| DPO                   | Offline, stable alternative to RLHF; preferred in practice   |
| ORPO                  | Single-stage, no reference model; most memory efficient      |
| Alignment tax         | Alignment improves helpfulness at some capability cost       |

---

## Key Papers

- **InstructGPT** (Ouyang et al., 2022) — Original RLHF paper
- **LIMA** (Zhou et al., 2023) — 1,000 examples ≈ 52,000 for SFT
- **DPO** (Rafailov et al., 2023) — Direct preference optimization
- **ORPO** (Hong et al., 2024) — Single-stage preference alignment
- **Chinchilla** (Hoffmann et al., 2022) — Compute-optimal scaling laws
- **Llama 3** (Meta AI, 2024) — 15T token training, multi-stage alignment

---

*Next: [02 — Data Strategy](./02_data_strategy.md)*
