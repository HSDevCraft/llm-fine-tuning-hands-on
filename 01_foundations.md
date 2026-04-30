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

## Module Interview Q&A — Foundations

**Q: What is the difference between pretraining and fine-tuning, and why can't you fine-tune your way out of a bad base model?**

A: Pretraining learns general world knowledge and language structure from trillions of tokens via next-token prediction. Fine-tuning shapes *behavior* — how the model communicates that knowledge. A base model with gaps in factual coverage, poor reasoning, or weak language understanding will still exhibit those same gaps after fine-tuning, because fine-tuning cannot inject knowledge that doesn't exist in the weights. Fine-tuning primarily modifies the model's output *style* and *task alignment*, not its underlying knowledge capacity.

---

**Q: Explain the three stages of ChatGPT-style training (SFT → RM → PPO). What is the purpose of each?**

A:
- **SFT (Supervised Fine-Tuning):** Teaches the base model to follow instructions by training on (prompt, ideal_response) pairs. Establishes a baseline helpful policy `π_SFT`.
- **Reward Model (RM) training:** Learns a scalar `r(x, y)` from human preference rankings (y_w ≻ y_l). Captures what "good" means according to human annotators — helpfulness, accuracy, harmlessness.
- **PPO fine-tuning:** Maximizes `E[r(x,y)] - β·KL(π || π_SFT)`. The KL term prevents the policy from diverging too far from SFT (reward hacking prevention). Produces the final aligned model.

---

**Q: Why does DPO not require a reward model, and what is the key mathematical insight?**

A: DPO exploits the fact that the closed-form optimal policy of the KL-constrained RL objective is `π*(y|x) ∝ π_ref(y|x)·exp(r(x,y)/β)`. Rearranging gives `r(x,y) = β·log(π*(y|x)/π_ref(y|x)) + β·log Z(x)`. Substituting into the Bradley-Terry preference model, the partition function `Z(x)` cancels — leaving a loss that only depends on log-probability ratios between policy and reference. No separate reward model needed.

---

**Q: What is the "alignment tax" and what causes it?**

A: The alignment tax is the degradation in general benchmark performance (MMLU, HumanEval) that occurs after RLHF/DPO alignment. Causes:
- SFT on narrow instruction data reduces performance on tasks not in the SFT set
- PPO's KL constraint is imperfect — some capability is traded for instruction following
- Over-optimization of reward model leads to reward hacking, which manifests as capability degradation
Mitigation: high-quality curated SFT data (LIMA showed 1K beats 52K noisy examples), conservative KL penalty, monitoring benchmark scores throughout alignment training.

---

**Q: What is the Chinchilla scaling law and how does it affect fine-tuning decisions?**

A: Chinchilla (Hoffmann et al. 2022) showed that optimal compute allocation requires **equal scaling of parameters and tokens**: `N_optimal ∝ sqrt(C)` and `D_optimal ∝ sqrt(C)`. For a given compute budget C, you should train a ~2× smaller model on ~2× more tokens than the "Kaplan" rule suggested. Implication for fine-tuning: if the base model is Chinchilla-undertrained (e.g., LLaMA-1 was), it may benefit more from additional pretraining than from fine-tuning. Llama 3 was trained on 15T tokens (the original Llama on 1T) — this is why Llama 3-8B can outperform Llama 1-65B on many tasks.

---

**Q: How does instruction tuning differ from RLHF in terms of what behaviors they teach?**

A: Instruction tuning (SFT on instruction-following data) teaches the model to understand and execute explicit commands — it shapes the *format* and *basic task execution*. RLHF teaches the model to maximize implicit human preferences — things that are hard to specify in instructions like: appropriate level of hedging, not being sycophantic, handling ambiguity gracefully, stylistic polish. RLHF captures the difference between "technically correct" and "what a human actually wants."

---

**Q: What is the difference between task-specific fine-tuning and domain adaptation fine-tuning?**

A: 
- **Task-specific:** Teach the model a new capability it couldn't do before (e.g., classify sentiment in a specific taxonomy, extract specific entity types). The training data is pairs of (input, structured_output).
- **Domain adaptation:** Update the model's knowledge and language register for a specialized domain (e.g., medical, legal, code). Uses continued pretraining on domain text, followed by instruction tuning on domain Q&A. Domain adaptation does not teach new capabilities — it updates the model's vocabulary, factual priors, and stylistic register.

---

**Q: Why is ORPO more memory-efficient than DPO, and what does it sacrifice?**

A: DPO requires keeping a frozen reference model `π_ref` in GPU memory alongside the policy `π_θ` — effectively doubling the GPU memory requirement (two 7B models = 28GB at minimum). ORPO eliminates the reference model entirely by using a per-example odds ratio: the model is simultaneously penalized for generating rejected responses and rewarded for chosen ones using only the model's own log-probs. The sacrifice: ORPO's alignment signal is weaker for complex preference distributions where the reference model's log-probs provide crucial grounding context.

---

## System Design: RLHF Training Infrastructure

**Problem:** "Design the infrastructure to run a full RLHF pipeline on a 7B LLM with a team of 20 human annotators."

```
PHASE 1: SFT (1–2 weeks)
  Data: 10K–50K high-quality (prompt, response) pairs
  Infra: 2×A100 80GB, QLoRA r=64, 3 epochs
  Output: π_SFT checkpoint

PHASE 2: Preference Data Collection (2–4 weeks)
  Annotators: 20 human raters
  Tool: Label Studio or Argilla (open-source annotation UI)
  Process:
    1. Sample prompts from target distribution
    2. Generate 2–4 responses per prompt from π_SFT (T=0.8)
    3. Annotators rank responses: best → worst
    4. Convert rankings to (y_w, y_l) pairs
    5. Quality check: inter-annotator agreement (Cohen's κ ≥ 0.6)
  Volume: 20 annotators × 50 pairs/day × 20 days = 20,000 preference pairs

PHASE 3: Reward Model Training (3–5 days)
  Architecture: Base LM + linear head → scalar reward
  Data: 20K preference pairs, 80/20 split
  Training: Full fine-tune (small RM — 1B or 3B), Adam, 2e-5 LR
  Eval: Held-out preference prediction accuracy (target: ≥ 70%)
  Monitor: Reward distribution on held-out prompts

PHASE 4: PPO Training (1–2 weeks)
  Components (all need GPU memory simultaneously):
    - Actor (π_θ):    7B policy being trained
    - Critic (V_φ):   Value function (same arch, separate weights)
    - Reward model:   Frozen, scores actor outputs
    - Reference (π_ref): Frozen π_SFT for KL penalty
  GPU requirement: 4×A100 80GB (DeepSpeed ZeRO-3)
  Key hyperparameters:
    - β (KL penalty): 0.01–0.1
    - PPO clip ε: 0.2
    - Rollout batch: 64 prompts per step
    - Mini-batch size: 8
  Monitor: reward_mean, kl_divergence, response_length, diversity

ALTERNATIVE: Use TRL's PPOTrainer or switch to DPO (2× simpler, 2× less GPU)
```

**DPO shortcut (recommended for most teams):**
```
Skip reward model + PPO → 
  Use 20K preference pairs directly in DPO training
  GPU: 2×A100 (policy + frozen reference)
  Time: 1–3 days instead of 1–2 weeks
  Quality: 90–95% of full RLHF quality on most tasks
```

---

*Next: [02 — Data Strategy](./02_data_strategy.md)*
