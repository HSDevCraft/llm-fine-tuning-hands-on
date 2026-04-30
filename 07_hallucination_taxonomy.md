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

*Next: [08 — Hallucination Mitigation](./08_hallucination_mitigation.md)*
