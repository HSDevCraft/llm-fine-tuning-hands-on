# Module 07 — Hallucination in LLMs: Taxonomy and Measurement

## Learning Objectives

- Define hallucination and distinguish it from other LLM failure modes
- Classify hallucinations using a structured taxonomy
- Understand the root causes at the model, data, and decoding levels
- Apply automated and human measurement techniques for hallucination rate

---

## 7.1 What Is Hallucination?

An LLM hallucination is an output that is **factually incorrect, fabricated, or unfaithful to the provided context**, presented with apparent confidence. It is distinct from:

| Failure Mode          | Description                                          | Example                              |
|-----------------------|------------------------------------------------------|--------------------------------------|
| **Hallucination**     | Asserts false facts confidently                      | "Einstein won the Nobel Prize in 1925" (actually 1921) |
| **Refusal**           | Declines to answer answerable questions              | "I cannot provide medical information" |
| **Confusion**         | Misunderstands the question                          | Answers different question than asked |
| **Outdated info**     | Correct at training time, now stale                  | Wrong CEO of a company               |
| **Ambiguity**         | Interprets ambiguous query differently than intended | "bank" → financial vs. river bank    |

Hallucinations are particularly dangerous because they **sound fluent and confident** — there is often no surface signal to distinguish them from correct outputs.

---

## 7.2 Hallucination Taxonomy

```
HALLUCINATION
├── Intrinsic (Faithfulness) Hallucinations
│   ├── Context contradiction — output contradicts provided source
│   └── Source distortion — paraphrases source inaccurately
│
└── Extrinsic (Factuality) Hallucinations
    ├── Entity hallucinations
    │   ├── Wrong name (person, organization, place)
    │   ├── Non-existent entity (fabricated person/paper/URL)
    │   └── Entity attribute error (wrong date, wrong affiliation)
    │
    ├── Relation hallucinations
    │   ├── Wrong predicate (X founded Y → X worked at Y)
    │   └── Inverted relation (A causes B → B causes A)
    │
    ├── Numerical hallucinations
    │   ├── Wrong statistics/dates/figures
    │   └── Calculation errors
    │
    ├── Event hallucinations
    │   ├── Events that never happened
    │   └── Correct event, wrong details
    │
    └── Reference hallucinations
        ├── Fabricated citations (papers that don't exist)
        ├── Wrong authors attributed to real papers
        └── Made-up URLs / product names
```

### Taxonomy by Granularity

| Level       | Type                  | Example                                              |
|-------------|-----------------------|------------------------------------------------------|
| Word        | Wrong word            | "photosynthesis releases CO₂" (should be O₂)        |
| Phrase      | Wrong modifier        | "Marie Curie, a French physicist" (she was Polish-French)|
| Sentence    | Fabricated fact       | "Python was created in 1985" (actually 1991)         |
| Paragraph   | Coherent false narrative | Long plausible-sounding but wrong explanation    |
| Document    | Systematic bias       | Consistently wrong domain knowledge                  |

---

## 7.3 Root Causes

### 7.3.1 Training Data Issues

```
┌─────────────────────────────────────────────────────────────────┐
│                ROOT CAUSE: TRAINING DATA                        │
├─────────────────────────────────────────────────────────────────┤
│ 1. Conflicting information: different sources contradict        │
│    → Model averages over contradictions → wrong "compromise"   │
│                                                                 │
│ 2. Long-tail knowledge gaps: rare facts underrepresented       │
│    → Model fills gaps with plausible-sounding alternatives     │
│                                                                 │
│ 3. Temporal gaps: training cutoff → outdated information       │
│    → Model confidently reports stale facts                     │
│                                                                 │
│ 4. Data contamination: incorrect web content absorbed          │
│    → Misinformation in training → misinformation in output     │
└─────────────────────────────────────────────────────────────────┘
```

### 7.3.2 Model Architecture Limitations

**Implicit memory limitations:**
The model has no explicit fact store — knowledge is distributed across billions of weights. Retrieval of specific facts is probabilistic, not deterministic:

```
P(correct fact | context) = ∫ P(fact | θ) P(θ | training data) dθ

This is a weighted average over all training data exposure.
Rare or contradicted facts have high uncertainty → hallucination.
```

**Attention mechanism issues:**
- For long contexts, attention patterns become diffuse
- Important facts in the middle of a context receive less attention (the "lost in the middle" phenomenon, Liu et al., 2023)
- Cross-lingual contexts degrade factuality

**Representation collapse:**
During fine-tuning, RLHF optimization can cause the model to prioritize sounding helpful over being accurate — known as **sycophancy** (Sharma et al., 2023): the model agrees with users even when users are wrong.

### 7.3.3 Decoding Strategy Effects

```
Temperature:
  High temperature (T > 1.0) → high entropy → more hallucination
  Low temperature (T → 0)    → greedy/near-greedy → less diversity but more factual

Top-p (nucleus) sampling:
  p = 1.0 → unrestricted → more hallucination
  p = 0.9 → restricted to top 90% mass → balanced

Repetition penalty:
  Helps avoid loops but can push model toward unlikely tokens → more hallucination

Beam search vs. sampling:
  Beam search more factual than sampling for closed tasks
  Sampling necessary for creative/diverse tasks
```

### 7.3.4 The "Confident Confabulation" Problem

LLMs are trained to produce fluent, confident text. The training objective (next-token prediction) does not penalize confident false assertions differently from confident true ones. The model learns to:

1. Produce fluent, grammatically correct text (strong signal in training)
2. Complete patterns from training (associative completion)
3. Fill knowledge gaps with the most statistically likely continuation

This combination produces **confabulation**: invented content that is statistically plausible but factually wrong.

---

## 7.4 Domain-Specific Hallucination Patterns

### Medical Hallucinations

| Type                        | Example                                         | Risk Level |
|-----------------------------|--------------------------------------------------|------------|
| Drug dosage fabrication     | "Metformin: 5g twice daily" (actual: 500mg-2g)  | Critical   |
| Drug-drug interaction error | Missing interactions, inventing false ones       | Critical   |
| Wrong diagnosis criteria    | Incorrect DSM-5 / ICD-10 criteria               | High       |
| Fabricated clinical studies | Nonexistent papers cited with real-sounding names| High       |

### Legal Hallucinations

- Case law fabrication: "In *Smith v. Jones* (2021), the court held..." — case does not exist
- Wrong statute numbers or misquoted statutory text
- Incorrect jurisdiction-specific rules

### Code Hallucinations

```python
# Common code hallucination patterns:
import nonexistent_library           # Hallucinated import
result = df.pivot_melt(...)          # Method doesn't exist
model.fit(X_train, y_train, batch=32) # Wrong parameter name (batch_size, not batch)
torch.nn.ConvolutionLayer(...)        # Nonexistent class (Conv2d is correct)
```

---

## 7.5 Measuring Hallucination Rate

### 7.5.1 Context Faithfulness (for RAG/summarization)

Measures whether outputs are faithful to a provided context:

```python
from transformers import pipeline

def measure_faithfulness(
    summaries: list[str],
    source_documents: list[str],
    model: str = "facebook/bart-large-mnli",
) -> dict[str, float]:
    """
    NLI-based faithfulness: for each sentence in summary,
    check if it's entailed by the source document.
    """
    nli_pipeline = pipeline("zero-shot-classification", model=model, device=0)
    
    faithfulness_scores = []
    for summary, doc in zip(summaries, source_documents):
        sentences = [s.strip() for s in summary.split(".") if s.strip()]
        if not sentences:
            continue
        entailment_rates = []
        for sent in sentences:
            result = nli_pipeline(
                sequences=doc[:512],  # Truncate for NLI model
                candidate_labels=[sent],
                hypothesis_template="{}",
            )
            entailment_rates.append(result["scores"][0])
        faithfulness_scores.append(sum(entailment_rates) / len(entailment_rates))
    
    return {
        "mean_faithfulness": sum(faithfulness_scores) / len(faithfulness_scores),
        "faithfulness_scores": faithfulness_scores,
    }
```

### 7.5.2 Factual Consistency (FactScore)

FactScore (Min et al., 2023) breaks outputs into atomic facts and verifies each against a knowledge base:

```python
def factscore(
    generation: str,
    knowledge_source: str,
    decompose_model: str = "gpt-4o",
    verify_model: str = "gpt-4o",
) -> dict:
    """
    1. Decompose generation into atomic facts
    2. Verify each fact against knowledge source
    3. Compute fraction of supported facts
    """
    from openai import OpenAI
    client = OpenAI()
    
    # Step 1: Decompose into atomic facts
    decompose_prompt = f"""
Break the following text into individual atomic facts (one claim per line).
Each fact should be self-contained and verifiable.

Text: {generation}

Atomic facts (one per line):"""
    
    resp = client.chat.completions.create(
        model=decompose_model,
        messages=[{"role": "user", "content": decompose_prompt}],
        temperature=0.0,
    )
    atomic_facts = [
        line.strip("- •").strip()
        for line in resp.choices[0].message.content.strip().split("\n")
        if line.strip()
    ]
    
    # Step 2: Verify each fact
    supported = 0
    unsupported = 0
    
    for fact in atomic_facts:
        verify_prompt = f"""
Knowledge source:
{knowledge_source[:2000]}

Claim: {fact}

Is this claim supported by the knowledge source?
Answer only: SUPPORTED or NOT_SUPPORTED"""
        
        resp = client.chat.completions.create(
            model=verify_model,
            messages=[{"role": "user", "content": verify_prompt}],
            temperature=0.0,
        )
        if "SUPPORTED" in resp.choices[0].message.content.upper():
            supported += 1
        else:
            unsupported += 1
    
    total = supported + unsupported
    return {
        "factscore": supported / total if total > 0 else 0.0,
        "n_facts": total,
        "n_supported": supported,
        "n_unsupported": unsupported,
        "atomic_facts": atomic_facts,
    }
```

### 7.5.3 Hallucination Rate via Human Annotation

Gold standard metric: have domain experts annotate each generated response:

```
ANNOTATION PROTOCOL:
  For each generated response to a factual question:
  
  Step 1: List all factual claims in the response
  Step 2: For each claim, classify:
    S = Supported (verifiable and correct)
    U = Unsupported (cannot be verified from knowledge source)
    C = Contradicted (verifiable and incorrect)
    A = Assumed (true but assumed, no source given)
  
  Hallucination Rate = (U + C) / (S + U + C + A)
  
  Target: < 5% for production systems
  Acceptable: < 10% for general chat
  Concerning: > 20% — model needs intervention
```

### 7.5.4 Model-Level Calibration Measurement

A well-calibrated model should express uncertainty proportional to its actual accuracy:

```python
import numpy as np
from sklearn.calibration import calibration_curve

def measure_calibration(
    confidences: list[float],
    correct: list[bool],
    n_bins: int = 10,
) -> dict[str, float]:
    """
    Expected Calibration Error (ECE):
    Measures gap between confidence and accuracy.
    
    Perfect calibration: ECE = 0
    Good: ECE < 0.05
    """
    fraction_of_positives, mean_predicted_value = calibration_curve(
        correct, confidences, n_bins=n_bins
    )
    
    ece = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
    return {
        "ece": ece,
        "fraction_correct": fraction_of_positives.tolist(),
        "mean_confidence": mean_predicted_value.tolist(),
    }

def extract_token_probability(
    model,
    tokenizer,
    prompt: str,
    expected_answer: str,
    device: str = "cuda",
) -> float:
    """
    Extract model's probability for the expected answer.
    Use as proxy for model confidence.
    """
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    answer_ids = tokenizer.encode(expected_answer, add_special_tokens=False)
    
    with torch.inference_mode():
        outputs = model(input_ids)
        logits = outputs.logits[0, -1, :]  # Last token logits
        probs = torch.softmax(logits, dim=-1)
    
    answer_token_id = answer_ids[0]
    return probs[answer_token_id].item()
```

---

## 7.6 Hallucination Benchmarks

| Benchmark      | Focus                        | Metric              |
|----------------|------------------------------|---------------------|
| TruthfulQA     | Common misconceptions        | % truthful          |
| HaluEval       | 3 task types (QA/dialog/summ)| Hallucination rate  |
| FactScore      | Biography generation         | % supported facts   |
| FActS          | Knowledge-intensive NLG      | Faithfulness F1     |
| FELM           | Fine-grained entity linking  | Entity accuracy     |
| PHD            | Political / historical facts | Accuracy            |
| MedHALT        | Medical hallucinations       | Error rate          |

---

## 7.7 Key Takeaways

- Hallucinations arise from training data noise, model architecture limits, and decoding randomness
- **Extrinsic hallucinations** (factual errors) are harder to detect than **intrinsic** (context contradictions)
- Models do not express calibrated uncertainty — confident ≠ correct
- Measure faithfulness with NLI, factuality with FactScore, calibration with ECE
- Target hallucination rate < 5% for production; < 10% for general chat use
- The "lost in the middle" effect means facts in the middle of long contexts are most often hallucinated

---

## Module Interview Q&A — Hallucination Taxonomy

**Q: What is the difference between intrinsic and extrinsic hallucination? Give a concrete example of each.**

A:
- **Intrinsic hallucination:** Generated output directly contradicts the provided source context. Example: Source says "The company was founded in 1998." Model says "The company was founded in 1988." This is directly verifiable against the input.
- **Extrinsic hallucination:** Generated output contains information not present in (but not necessarily contradicted by) the source. Example: Source describes a drug's mechanism of action. Model adds specific dosage recommendations not mentioned anywhere in the source. This requires external knowledge to verify.

Intrinsic is caught by NLI (entailment checking against source). Extrinsic requires external knowledge base lookup (FactScore, web retrieval).

---

**Q: Explain the three root-cause categories of hallucination and which is most important for fine-tuning.**

A:
1. **Training data noise:** Models learn to "fill in" plausible-sounding text patterns learned from noisy web data containing factual errors. Hard to fix post-training — requires better pretraining data curation.
2. **Model architecture limits:** Attention mechanisms can miss key facts in long contexts ("lost in the middle" effect). Self-attention is O(N²) — facts at positions N/2 receive the least attention weight. Limited by context window capacity.
3. **Decoding randomness:** High temperature sampling encourages the model to explore less-probable tokens, which are less well-grounded. Setting temperature → 0 reduces hallucination rate significantly.

**For fine-tuning practitioners:** Decoding hyperparameters (temperature, top-p) and prompt engineering are the fastest wins. Training data noise requires expensive data cleanup. Architecture limits require model redesign.

---

**Q: What is the "lost in the middle" phenomenon and how do you mitigate it?**

A: Liu et al. (2023) showed that LLMs perform significantly worse at retrieving facts from the middle of long contexts compared to the beginning and end. The attention mechanism, while theoretically attending to all positions, has been observed to effectively "ignore" middle content. Mitigations:
1. **Reorder retrieved chunks:** Place most relevant passages at the beginning or end of context, not in the middle.
2. **Reduce context length:** Include only the top-3 to top-5 most relevant chunks rather than top-20.
3. **Positional emphasis:** Add "[IMPORTANT]" markers or repeat key facts at the beginning.
4. **Long-context fine-tuning:** Fine-tune on tasks that require retrieval from middle positions.

---

**Q: How does temperature affect hallucination rate, and what is the optimal temperature for factual tasks?**

A: Temperature T scales the logit distribution before softmax: `p_i ∝ exp(logit_i / T)`. Low T → distribution concentrates on high-probability (most likely / most-trained) tokens → less hallucination but less diversity. High T → distribution spreads to lower-probability tokens → more diversity but more hallucination since low-probability tokens are less well-grounded.

**Practical guidance:**
- Factual QA, medical, legal: T=0 (greedy) or T=0.1–0.2
- General assistant: T=0.3–0.7
- Creative writing: T=0.7–1.2
- Note: T=0 with top-p=0 is effectively greedy decoding; with `do_sample=False` in HuggingFace.

---

**Q: What is Expected Calibration Error (ECE) and how do you measure it for an LLM?**

A: ECE measures the gap between a model's expressed confidence and its actual accuracy:
```
ECE = Σ_b (|B_b|/N) × |accuracy(B_b) - confidence(B_b)|
```
Where bins B_b group predictions by confidence level. A perfectly calibrated model has ECE = 0. LLMs are famously over-confident — they express high token probabilities for wrong answers.

**Measurement for LLMs:**
1. Create a set of binary (correct/incorrect) questions
2. Ask model + extract token probability of the "yes/correct" answer token
3. Bin by probability (0-10%, 10-20%, ..., 90-100%)
4. In each bin: compare mean probability vs actual accuracy
5. ECE = weighted average of |accuracy - confidence| per bin

High ECE (>0.15) means confidence scores are unreliable for uncertainty estimation.

---

**Q: What causes knowledge boundary failure (model states facts confidently outside its training cutoff)?**

A: Several compounding factors:
1. **No explicit uncertainty training:** Base LMs are trained to predict next tokens confidently — they have no mechanism to express "I don't know."
2. **Temporal reasoning failure:** The model doesn't know it has a knowledge cutoff and cannot distinguish between current and outdated information.
3. **Pattern completion bias:** LLMs complete plausible patterns — if asked "The current president of X is...", the pattern completion pressure produces a name even if the training data is outdated.

Mitigation: (1) Fine-tune on abstention data where "I don't know" is the correct answer for out-of-distribution questions, (2) Add explicit date-awareness to system prompt, (3) RAG with current sources for time-sensitive queries.

---

## System Design: Hallucination Monitoring System for Production

**Problem:** "Design a real-time hallucination monitoring system for a production LLM deployed in a financial services chatbot."

```
ARCHITECTURE: Multi-Layer Hallucination Detection

LAYER 1: INLINE DETECTION (synchronous, every request)
  Triggered: Every LLM response before returning to user
  
  Check 1: Confidence Threshold [2ms]
    - Compute mean token log-probability of response
    - If mean_logprob < -2.5 → flag as low-confidence
    - Action: prepend "I'm not fully certain, but..."
  
  Check 2: Source Faithfulness [50ms] (only for RAG responses)
    - NLI(retrieved_context, response) using cross-encoder/nli-deberta-v3-base
    - If contradiction_score > 0.5 → flag as potential hallucination
    - Action: replace response with "Based on available information: [faithful_excerpt]"
  
  Check 3: Factual Claim Detector [10ms]
    - Regex patterns for: statistics, dates, names, citations, prices
    - Flag responses containing unverified factual claims
    - Action: append disclaimer "Please verify this information."

LAYER 2: ASYNC SAMPLING AUDIT (1% of traffic, async)
  Triggered: Random sample post-response
  
  Deep Check: FactScore Pipeline [2-5 sec]
    1. Decompose response into atomic claims (GPT-4o-mini)
    2. For each claim: retrieve supporting evidence (web search or KB)
    3. NLI(evidence, claim) → supported/unsupported/refuted
    4. FactScore = % supported claims
  
  Log: {request_id, response, factscore, claim_breakdown}
  Alert: If FactScore < 0.7 for 3+ consecutive samples → PagerDuty alert

LAYER 3: DRIFT DETECTION (daily batch)
  Metric: 7-day rolling hallucination rate (from async audits)
  Baseline: established in first 2 weeks of deployment
  Method: 
    - Kolmogorov-Smirnov test on FactScore distributions
    - Alert if KS p-value < 0.05 (distribution has shifted significantly)
  Triggers retraining evaluation if hallucination rate increases > 2% from baseline

DASHBOARDS (Grafana):
  Real-time:
    - Inline check pass/fail rates (per check type)
    - Response confidence score distribution
    - NLI faithfulness score histogram
  
  Daily:
    - FactScore trend over time
    - Topic-level hallucination breakdown (which topics hallucinate most)
    - Examples of flagged responses (for human review queue)

HUMAN REVIEW:
  Queue: responses flagged by both Layer 1 AND Layer 2
  Volume: typically 0.5-1% of traffic
  Action: human annotator labels true/false positive
  Feedback loop: label data used for next fine-tuning iteration

FINANCIAL CONTEXT SPECIFICS:
  High-risk flags (always route to human review):
    - Any response containing specific price targets, percentages, or returns
    - Any mention of specific securities buy/sell recommendations
    - Any response containing regulatory compliance language (SEC, FINRA)
  Compliance: all flagged responses logged to immutable audit trail (S3 + Glacier)
```

---

*Next: [08 — Hallucination Mitigation](./08_hallucination_mitigation.md)*
