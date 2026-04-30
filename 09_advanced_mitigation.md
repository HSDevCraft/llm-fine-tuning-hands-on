# Module 09 — Advanced Hallucination Mitigation

## Learning Objectives

- Implement self-consistency decoding to improve factual reliability
- Build chain-of-thought verification pipelines
- Design multi-step fact-checking systems with external knowledge
- Apply uncertainty estimation and confidence calibration

---

## 9.1 Self-Consistency Decoding

Self-consistency (Wang et al., 2022) generates multiple independent reasoning paths and takes the majority answer. It significantly improves factual accuracy for reasoning tasks without any model changes.

```
┌────────────────────────────────────────────────────────────────┐
│               SELF-CONSISTENCY PIPELINE                        │
│                                                                │
│  Query: "What is 15% of 240?"                                 │
│                                                                │
│  Sample N diverse reasoning paths:                            │
│    Path 1: "15% = 15/100 = 0.15. 0.15 × 240 = 36"  → 36    │
│    Path 2: "10% of 240 is 24. 5% is 12. Total = 36" → 36    │
│    Path 3: "15 × 240 / 100 = 3600/100 = 36"         → 36    │
│    Path 4: "0.15 × 240 ≈ 36"                         → 36    │
│    Path 5: "15 × 2.4 = 36"                           → 36    │
│                                                                │
│  Majority vote: 36 (5/5 paths)  → High confidence answer     │
└────────────────────────────────────────────────────────────────┘
```

### Implementation

```python
from collections import Counter
from typing import Any
import torch

def self_consistency_generate(
    model,
    tokenizer,
    prompt: str,
    n_samples: int = 10,
    temperature: float = 0.7,
    max_new_tokens: int = 256,
    extract_answer_fn: callable = None,
) -> dict[str, Any]:
    """
    Generate n_samples diverse responses and aggregate by majority vote.
    
    Args:
        extract_answer_fn: Function to extract final answer from full reasoning chain.
                          If None, uses full response as the "answer".
    """
    responses = []
    for _ in range(n_samples):
        response = generate_response(
            model, tokenizer, prompt,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        responses.append(response)

    # Extract answers from reasoning chains
    if extract_answer_fn is not None:
        answers = [extract_answer_fn(r) for r in responses]
    else:
        answers = responses

    # Count votes
    answer_counts = Counter(a.strip().lower() for a in answers if a)
    majority_answer, majority_count = answer_counts.most_common(1)[0]
    confidence = majority_count / n_samples

    return {
        "answer": majority_answer,
        "confidence": confidence,
        "all_answers": answers,
        "answer_distribution": dict(answer_counts),
        "high_confidence": confidence > 0.6,
    }


def extract_numerical_answer(text: str) -> str | None:
    """Extract final numerical answer from chain-of-thought reasoning."""
    import re
    # Look for "= X" or "answer is X" patterns at end of text
    patterns = [
        r"(?:=|equals?|is|answer:?\s*)\s*(-?\d+(?:\.\d+)?)\s*$",
        r"(-?\d+(?:\.\d+)?)\s*(?:\.|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text.strip(), re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1)
    return None


# Example usage
result = self_consistency_generate(
    model, tokenizer,
    prompt="What is 15% of 240? Show your reasoning step by step.",
    n_samples=10,
    extract_answer_fn=extract_numerical_answer,
)
print(f"Answer: {result['answer']}, Confidence: {result['confidence']:.0%}")
```

### When Self-Consistency Helps Most

| Task Type            | Expected Gain     | Samples Needed |
|----------------------|-------------------|----------------|
| Math word problems   | +10–20% accuracy  | 10–40          |
| Logical reasoning    | +5–15% accuracy   | 5–20           |
| Code generation      | +5–10% pass@1     | 5–10           |
| Factual Q&A          | +3–8% accuracy    | 5–15           |
| Creative writing     | Minimal           | N/A            |

**Cost**: N× inference cost. Use only when accuracy is critical.

---

## 9.2 Chain-of-Thought Verification

CoT verification adds a second verification pass to check the model's own reasoning:

### 9.2.1 Two-Pass Verification

```python
REASONING_PROMPT = """Solve this step by step, showing all your work.
Then state your final answer clearly.

Problem: {problem}

Solution:"""

VERIFICATION_PROMPT = """You are a fact-checker reviewing a solution.

Problem: {problem}
Proposed Solution: {solution}

Verify this solution by:
1. Checking each step for logical errors
2. Verifying any calculations
3. Confirming the conclusion follows from the premises

Is the solution correct? If not, identify the specific error and provide the correction.

Verification:"""

def cot_verify(
    problem: str,
    model,
    tokenizer,
    verifier_model=None,
    verifier_tokenizer=None,
) -> dict[str, Any]:
    verifier = verifier_model or model
    ver_tok = verifier_tokenizer or tokenizer

    # Step 1: Generate solution with CoT
    solution = generate_response(
        model, tokenizer,
        REASONING_PROMPT.format(problem=problem),
        temperature=0.3,
    )

    # Step 2: Verify the solution
    verification = generate_response(
        verifier, ver_tok,
        VERIFICATION_PROMPT.format(problem=problem, solution=solution),
        temperature=0.1,
    )

    is_correct = any(
        phrase in verification.lower()
        for phrase in ["is correct", "solution is correct", "verified", "correct solution"]
    )
    has_correction = any(
        phrase in verification.lower()
        for phrase in ["error", "mistake", "incorrect", "wrong", "should be"]
    )

    return {
        "problem": problem,
        "solution": solution,
        "verification": verification,
        "verified": is_correct and not has_correction,
        "has_correction": has_correction,
    }
```

### 9.2.2 Process Reward Models (PRM)

PRMs score individual reasoning steps rather than just the final answer:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

class ProcessRewardModel:
    """
    Load a PRM trained to score reasoning step quality.
    Reference: Math-Shepherd (Wang et al., 2024)
    """
    def __init__(self, model_path: str = "peiyi9979/math-shepherd-mistral-7b-prm"):
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.good_token_id = self.tokenizer.convert_tokens_to_ids("+")
        self.bad_token_id = self.tokenizer.convert_tokens_to_ids("-")

    def score_steps(self, question: str, steps: list[str]) -> list[float]:
        """Score each reasoning step. Returns probability of each step being correct."""
        scores = []
        for i, step in enumerate(steps):
            prefix = question + "\n" + "\n".join(steps[:i+1]) + " ки"
            inputs = self.tokenizer(prefix, return_tensors="pt").to(self.model.device)
            with torch.inference_mode():
                logits = self.model(**inputs).logits[0, -1]
                probs = torch.softmax(logits[[self.good_token_id, self.bad_token_id]], dim=0)
                scores.append(probs[0].item())  # P(good step)
        return scores

    def find_first_error_step(self, question: str, steps: list[str], threshold: float = 0.4) -> int | None:
        """Find the first step below quality threshold."""
        scores = self.score_steps(question, steps)
        for i, score in enumerate(scores):
            if score < threshold:
                return i
        return None
```

### 9.2.3 Best-of-N with Process Reward

```python
def best_of_n_with_prm(
    question: str,
    model,
    tokenizer,
    prm: ProcessRewardModel,
    n: int = 8,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Generate N solutions, select the one with best average step score."""
    candidates = []
    for _ in range(n):
        response = generate_response(
            model, tokenizer,
            f"Solve step by step:\n{question}",
            temperature=temperature,
        )
        steps = [s.strip() for s in response.split("\n") if s.strip()]
        step_scores = prm.score_steps(question, steps)
        avg_score = sum(step_scores) / len(step_scores) if step_scores else 0.0
        candidates.append({
            "response": response,
            "steps": steps,
            "step_scores": step_scores,
            "avg_score": avg_score,
        })

    best = max(candidates, key=lambda x: x["avg_score"])
    return {
        "best_solution": best["response"],
        "best_score": best["avg_score"],
        "n_candidates": n,
        "all_scores": [c["avg_score"] for c in candidates],
    }
```

---

## 9.3 Fact-Checking Pipelines

### 9.3.1 Multi-Stage Fact-Checking

```
┌───────────────────────────────────────────────────────────────────┐
│              FACT-CHECKING PIPELINE                               │
│                                                                   │
│  [LLM Response]                                                   │
│       │                                                           │
│       ▼                                                           │
│  [Claim Extraction]  → List of atomic factual claims             │
│       │                                                           │
│       ▼                                                           │
│  [Evidence Retrieval] → Web/KB search for each claim             │
│       │                                                           │
│       ▼                                                           │
│  [NLI Verification]   → SUPPORTED / REFUTED / NOT ENOUGH INFO   │
│       │                                                           │
│       ▼                                                           │
│  [Aggregation]        → Overall factuality score                 │
│       │                                                           │
│       ▼                                                           │
│  [Response Revision]  → Correct or flag unsupported claims      │
└───────────────────────────────────────────────────────────────────┘
```

```python
from dataclasses import dataclass
from enum import Enum
from openai import OpenAI

client = OpenAI()

class VerificationLabel(str, Enum):
    SUPPORTED = "SUPPORTED"
    REFUTED = "REFUTED"
    NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"

@dataclass
class ClaimVerification:
    claim: str
    evidence: str | None
    label: VerificationLabel
    confidence: float
    correction: str | None = None

def extract_claims(text: str, model: str = "gpt-4o") -> list[str]:
    prompt = f"""Extract all verifiable factual claims from this text.
Return one claim per line. Only include specific, checkable facts.
Do not include opinions or vague statements.

Text: {text}

Factual claims (one per line):"""
    
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return [
        line.strip("- •1234567890. ")
        for line in resp.choices[0].message.content.strip().split("\n")
        if line.strip()
    ]

def retrieve_evidence(claim: str, n_results: int = 3) -> str:
    """
    Retrieve evidence for a claim.
    In production: integrate with SerpAPI, Bing Search, or internal KB.
    """
    # Placeholder — replace with actual search implementation
    return f"[Evidence retrieved for: {claim}]"

def verify_claim(
    claim: str,
    evidence: str,
    model: str = "gpt-4o",
) -> ClaimVerification:
    prompt = f"""Verify this claim against the provided evidence.

Claim: {claim}
Evidence: {evidence}

Respond with JSON:
{{
  "label": "SUPPORTED|REFUTED|NOT_ENOUGH_INFO",
  "confidence": 0.0-1.0,
  "correction": "Corrected version if REFUTED, else null"
}}"""
    
    import json
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    data = json.loads(resp.choices[0].message.content)
    return ClaimVerification(
        claim=claim,
        evidence=evidence,
        label=VerificationLabel(data["label"]),
        confidence=data["confidence"],
        correction=data.get("correction"),
    )

def fact_check_response(
    response: str,
    claim_model: str = "gpt-4o",
    verify_model: str = "gpt-4o",
) -> dict[str, Any]:
    claims = extract_claims(response, model=claim_model)
    verifications = []
    
    for claim in claims:
        evidence = retrieve_evidence(claim)
        verification = verify_claim(claim, evidence, model=verify_model)
        verifications.append(verification)
    
    supported = sum(1 for v in verifications if v.label == VerificationLabel.SUPPORTED)
    refuted = sum(1 for v in verifications if v.label == VerificationLabel.REFUTED)
    unknown = sum(1 for v in verifications if v.label == VerificationLabel.NOT_ENOUGH_INFO)
    
    factuality_score = supported / len(verifications) if verifications else 1.0
    
    return {
        "original_response": response,
        "n_claims": len(claims),
        "n_supported": supported,
        "n_refuted": refuted,
        "n_unknown": unknown,
        "factuality_score": factuality_score,
        "verifications": verifications,
        "corrections": [v.correction for v in verifications if v.correction],
    }
```

### 9.3.2 Response Revision After Fact-Checking

```python
def revise_with_corrections(
    original_response: str,
    corrections: list[str],
    model: str = "gpt-4o",
) -> str:
    if not corrections:
        return original_response
    
    correction_text = "\n".join(f"- {c}" for c in corrections)
    prompt = f"""Revise the following response to fix the identified factual errors.
Keep the same structure and style. Only change what is factually incorrect.

Original response:
{original_response}

Corrections to apply:
{correction_text}

Revised response:"""
    
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return resp.choices[0].message.content
```

---

## 9.4 External Knowledge Integration

### 9.4.1 Knowledge Graph Grounding

```python
from SPARQLWrapper import SPARQLWrapper, JSON

class WikidataGrounder:
    """Ground entity mentions against Wikidata KG."""
    
    SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
    
    def __init__(self):
        self.sparql = SPARQLWrapper(self.SPARQL_ENDPOINT)
        self.sparql.setReturnFormat(JSON)

    def lookup_entity(self, entity_name: str) -> dict | None:
        query = f"""
SELECT ?item ?itemLabel ?description ?birthDate WHERE {{
  ?item wikibase:label {{ bd:serviceParam wikibase:language "en". }}
  ?item rdfs:label "{entity_name}"@en.
  OPTIONAL {{ ?item schema:description ?description. FILTER(LANG(?description) = "en") }}
  OPTIONAL {{ ?item wdt:P569 ?birthDate. }}
}} LIMIT 1"""
        self.sparql.setQuery(query)
        try:
            results = self.sparql.query().convert()
            bindings = results["results"]["bindings"]
            if bindings:
                b = bindings[0]
                return {
                    "name": entity_name,
                    "wikidata_id": b.get("item", {}).get("value", ""),
                    "description": b.get("description", {}).get("value", ""),
                    "birth_date": b.get("birthDate", {}).get("value", ""),
                }
        except Exception:
            pass
        return None

    def verify_entity_claim(self, entity: str, claim: str) -> bool:
        """Verify a claim about an entity using KG lookup."""
        entity_data = self.lookup_entity(entity)
        if not entity_data:
            return False
        entity_info = str(entity_data)
        return any(
            word.lower() in entity_info.lower()
            for word in claim.split()
            if len(word) > 4
        )
```

### 9.4.2 Retrieval-Augmented Fact Correction

After generating a response, retrieve contradicting evidence:

```python
def augmented_correction_pass(
    question: str,
    response: str,
    vector_store: VectorStore,
    model,
    tokenizer,
) -> str:
    """
    Retrieve relevant context and check if response contradicts it.
    If contradictions found, revise the response.
    """
    # Retrieve relevant facts for the question
    evidence = vector_store.search(question, top_k=5)
    evidence_text = "\n\n".join(c.text for c, _ in evidence)
    
    CORRECTION_PROMPT = f"""
Given the following verified reference information and an AI response, 
identify and correct any factual errors in the response.

Reference Information:
{evidence_text}

Question: {question}
AI Response: {response}

If the response contradicts the reference information, provide a corrected version.
If the response is consistent with the references, output "CONSISTENT".

Output:"""
    
    correction = generate_response(model, tokenizer, CORRECTION_PROMPT, temperature=0.1)
    
    if "CONSISTENT" in correction.upper():
        return response
    return correction
```

---

## 9.5 Uncertainty Estimation

### 9.5.1 Token-Level Probability as Uncertainty Proxy

```python
import torch
import numpy as np

def compute_generation_confidence(
    model,
    tokenizer,
    prompt: str,
    response: str,
    device: str = "cuda",
) -> dict[str, float]:
    """
    Compute token-level log probabilities for a given response.
    Returns mean and min probability as uncertainty proxies.
    """
    full_text = prompt + response
    input_ids = tokenizer.encode(full_text, return_tensors="pt").to(device)
    prompt_len = len(tokenizer.encode(prompt))

    with torch.inference_mode():
        outputs = model(input_ids)
        logits = outputs.logits[0]  # (seq_len, vocab_size)
        log_probs = torch.log_softmax(logits, dim=-1)
    
    response_log_probs = []
    for pos in range(prompt_len - 1, input_ids.shape[1] - 1):
        next_token_id = input_ids[0, pos + 1].item()
        lp = log_probs[pos, next_token_id].item()
        response_log_probs.append(lp)

    probs = np.exp(response_log_probs)
    return {
        "mean_token_prob": float(np.mean(probs)),
        "min_token_prob": float(np.min(probs)),
        "perplexity": float(np.exp(-np.mean(response_log_probs))),
        "high_uncertainty_tokens": int(np.sum(probs < 0.1)),
        "confident": float(np.mean(probs)) > 0.5,
    }
```

### 9.5.2 Semantic Uncertainty (Kuhn et al., 2023)

Group semantically equivalent responses and measure entropy over equivalence classes:

```python
from sentence_transformers import SentenceTransformer, util

def semantic_uncertainty(
    question: str,
    model,
    tokenizer,
    n_samples: int = 10,
    temperature: float = 0.8,
    sim_threshold: float = 0.85,
) -> dict[str, float]:
    """
    Semantic entropy:
    1. Generate N diverse responses
    2. Cluster into semantic equivalence classes
    3. Compute entropy over cluster sizes
    """
    responses = [
        generate_response(model, tokenizer, question, temperature=temperature)
        for _ in range(n_samples)
    ]
    
    # Cluster by semantic similarity
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(responses, convert_to_tensor=True)
    
    clusters = []
    assigned = [False] * n_samples
    
    for i in range(n_samples):
        if assigned[i]:
            continue
        cluster = [i]
        assigned[i] = True
        for j in range(i + 1, n_samples):
            if not assigned[j]:
                sim = util.cos_sim(embeddings[i], embeddings[j]).item()
                if sim > sim_threshold:
                    cluster.append(j)
                    assigned[j] = True
        clusters.append(cluster)
    
    # Compute entropy over cluster sizes
    cluster_probs = np.array([len(c) / n_samples for c in clusters])
    entropy = -np.sum(cluster_probs * np.log(cluster_probs + 1e-10))
    
    return {
        "semantic_entropy": float(entropy),
        "n_clusters": len(clusters),
        "cluster_sizes": [len(c) for c in clusters],
        "dominant_cluster_prob": float(cluster_probs.max()),
        "high_uncertainty": float(entropy) > 1.5,
    }
```

### 9.5.3 Verbalized Uncertainty (Prompting)

Train or prompt models to verbalize their own uncertainty:

```python
VERBALIZED_UNCERTAINTY_PROMPT = """Answer the following question.
After your answer, rate your confidence: [Very confident | Confident | Uncertain | Very uncertain]
Then explain why you are at that confidence level.

Question: {question}

Answer: [your answer]
Confidence: [rating]
Reasoning: [why you have this confidence level]"""

def parse_verbalized_uncertainty(response: str) -> dict:
    import re
    confidence_pattern = r"Confidence:\s*(Very confident|Confident|Uncertain|Very uncertain)"
    match = re.search(confidence_pattern, response, re.IGNORECASE)
    
    confidence_map = {
        "very confident": 0.9,
        "confident": 0.7,
        "uncertain": 0.4,
        "very uncertain": 0.2,
    }
    
    if match:
        level = match.group(1).lower()
        score = confidence_map.get(level, 0.5)
    else:
        score = 0.5
    
    return {
        "response": response,
        "confidence_score": score,
        "confidence_level": match.group(1) if match else "Unknown",
    }
```

---

## 9.6 Retrieval-Integrated Decoding (FLARE)

FLARE (Active Retrieval Augmented Generation) retrieves new context mid-generation when the model's confidence drops:

```python
def flare_generate(
    query: str,
    vector_store: VectorStore,
    model,
    tokenizer,
    low_prob_threshold: float = 0.5,
    max_sentence_length: int = 100,
    max_total_tokens: int = 512,
) -> str:
    """
    FLARE: Retrieve when generating low-confidence tokens.
    Simple implementation based on sentence-level confidence.
    """
    generated_text = ""
    context = ""
    
    for _ in range(10):  # Max 10 retrieval rounds
        # Generate next sentence with current context
        prompt = f"{context}\n\n{query}\n\n{generated_text}" if context else f"{query}\n\n{generated_text}"
        response = generate_response(
            model, tokenizer, prompt,
            temperature=0.1, max_new_tokens=max_sentence_length,
        )
        
        # Compute confidence for the generated sentence
        confidence = compute_generation_confidence(model, tokenizer, prompt, response)
        
        if confidence["mean_token_prob"] < low_prob_threshold:
            # Low confidence — retrieve more context
            search_query = generated_text[-200:] + " " + response[:100]
            new_docs = vector_store.search(search_query, top_k=2)
            new_context = "\n".join(c.text for c, _ in new_docs)
            context = new_context
        else:
            generated_text += " " + response
        
        if len(tokenizer.encode(generated_text)) >= max_total_tokens:
            break
        if response.endswith((".", "!", "?")):
            if len(tokenizer.encode(generated_text)) > max_total_tokens // 2:
                break
    
    return generated_text.strip()
```

---

## 9.7 Summary: Advanced Mitigation Selection Guide

```
Task requires high factual accuracy in reasoning?
  YES → Self-consistency + PRM scoring
  
Task involves step-by-step problem solving?
  YES → CoT Verification + Process Reward Model
  
Response contains many factual claims about entities?
  YES → Fact-checking pipeline + KG grounding
  
Need to quantify uncertainty for downstream use?
  YES → Semantic entropy + token probability
  
Long-form generation with unknown required knowledge?
  YES → FLARE (active retrieval during generation)
  
All of the above (production critical system)?
  YES → Layer all: RAG + self-consistency + fact-check + uncertainty score
```

---

## Key Takeaways

- Self-consistency (+10–20% on math) is the highest ROI single technique
- Process Reward Models enable step-level error localization
- Semantic entropy is a better uncertainty measure than token probability alone
- FLARE enables dynamic retrieval during generation — useful for long-form tasks
- Combine uncertainty estimation with downstream routing: uncertain → human review

---

## Module Interview Q&A — Advanced Mitigation

**Q: What is self-consistency decoding and why does it outperform greedy decoding on reasoning tasks?**

A: Self-consistency (Wang et al., 2022) generates N diverse reasoning paths at temperature T=0.7–1.0, extracts the final answer from each, and takes a majority vote. It outperforms greedy because: (1) reasoning tasks have multiple valid solution paths — any single path may contain errors; (2) diverse sampling explores different subspaces of the model's reasoning capabilities; (3) errors are unlikely to be systematic across all N paths; (4) answers that appear consistently across many paths are more likely to be correct (the model's "consensus" knowledge). Typical improvement: +10–20% on GSM8K, MATH with N=16 samples vs greedy.

---

**Q: Explain the difference between Process Reward Models (PRM) and Outcome Reward Models (ORM).**

A:
- **ORM:** Trained on final answer correctness only. Loss: `BCE(r_φ(x, full_solution), correct)`. Simple to train but provides no signal about *which step* in the reasoning chain was wrong. A model can reach the correct answer via flawed logic and be rewarded.
- **PRM:** Trained on step-level correctness labels. Scores each reasoning step: `r_φ(x, step_1), r_φ(x, step_2), ...`. Requires expensive step-level human annotations (or MC estimation). Enables: (1) identifying exactly which reasoning step failed, (2) beam search over reasoning steps (not just final answers), (3) process-supervised RL training.

PRM is critical when: the reasoning chain must be correct (not just the answer), e.g., medical diagnosis, mathematical proof verification, code debugging.

---

**Q: What is semantic entropy and how does it measure uncertainty better than token probability?**

A: Token probability uncertainty (e.g., mean log-prob of response) is unreliable because: a confidently-stated wrong answer has high token probability. Semantic entropy (Kuhn et al., 2023) clusters multiple sampled responses by semantic equivalence (using entailment), then computes entropy over the semantic clusters:

```
H_semantic = -Σ_c P(cluster_c) × log P(cluster_c)
```

High semantic entropy = the model is generating diverse, inconsistent answers = uncertain. Low semantic entropy = the model consistently generates semantically equivalent answers = confident. This is a much better calibrated uncertainty measure than token probabilities because it captures meaning-level agreement, not surface-level token agreement.

---

**Q: How does FLARE differ from standard RAG and when should you use it?**

A: Standard RAG retrieves documents once at the start of generation based on the original query. FLARE (Forward-Looking Active REtrieval) triggers retrieval dynamically during generation whenever token probability falls below a threshold:

```
Generate token t_i:
  If P(t_i | t_<i, context) < θ (e.g., 0.5):
    Use partially generated text as retrieval query
    Retrieve new evidence
    Regenerate from the low-confidence position with new context
```

**When to use FLARE:** Long-form generation tasks where information needs evolve through the document (research reports, multi-section documents, long-horizon QA). Standard RAG retrieves for the initial question but cannot handle mid-generation information needs. FLARE adds ~20-40% latency overhead — only use when output length justifies it.

---

**Q: What is the Best-of-N (BoN) sampling strategy and how does it combine with a reward model?**

A: BoN generates N candidate responses and selects the one with the highest reward model score:
1. Sample N responses at T=0.7–1.0 from the policy
2. Score each with reward model r_φ(x, y_i)
3. Return argmax_i r_φ(x, y_i)

Equivalently with a PRM: score each response's final step and select the highest-scoring reasoning chain. BoN is a powerful inference-time compute scaling strategy — it shifts compute from training to inference. Key finding: BoN with N=256 achieves similar quality to a PPO-trained model, but at 256× inference cost. Practical use: when training budget is fixed but inference budget is flexible, or for high-stakes single queries where quality >> latency.

---

**Q: How do you implement a multi-stage fact-checking pipeline for a legal document generation system?**

A:
```
Stage 1: Claim Extraction [LLM]
  Prompt: "Extract all factual claims from the following legal text as a JSON list."
  Output: ["Company X was founded in 1998", "Revenue was $50M in Q3 2023", ...]

Stage 2: Per-Claim Verification [NLI + Retrieval]
  For each claim:
    a. Retrieve top-3 relevant documents from legal KB (case law, contracts, filings)
    b. NLI(retrieved_doc, claim) → {entailment, neutral, contradiction}
    c. Classification: entailment → supported; contradiction → hallucinated; neutral → unverified

Stage 3: Revision [LLM]
  For each hallucinated/unverified claim:
    - If supported evidence found elsewhere → replace with supported version
    - If no evidence found → add caveat or remove claim
    - If contradicted → flag for human review (high risk)

Stage 4: Final NLI Check
  Full response NLI against all sources → ensure no contradictions remain
```

---

## System Design: Fact-Checking Pipeline for Financial Report Generation

**Problem:** "Design a system that generates quarterly earnings reports for 500 companies with < 0.1% factual error rate."

```
INPUT: Raw financial data (JSON), company metadata, prior reports

STAGE 1: Structured Data Extraction [deterministic, no LLM]
  Parse: balance sheet, income statement, cash flow from structured JSON
  Compute: derived metrics (growth rates, margins, ratios)
  Store: validated_facts = {
    revenue: {value: 50.2, unit: "M USD", period: "Q3 2023", source: "income_stmt_L12"},
    yoy_growth: {value: 0.12, computed_from: ["Q3 2023 revenue", "Q3 2022 revenue"]},
    ...
  }
  Validation: assert all cross-references consistent (balance sheet equation holds, etc.)

STAGE 2: Report Generation [LLM with strict constraints]
  Context: validated_facts (as structured context, not free text)
  Prompt:
    "Generate a quarterly earnings report section for {company}.
     Use ONLY the figures provided in [VALIDATED_FACTS].
     Every numerical claim MUST be formatted as:
     {{value}} [FACT_REF: {fact_key}]
     Do not include any figures not present in VALIDATED_FACTS."
  
  Temperature: 0 (deterministic)
  Format: structured output enforced via Pydantic schema

STAGE 3: Automated Fact Verification [post-generation]
  For each [FACT_REF: X] in generated text:
    - Look up X in validated_facts
    - Verify: generated_value == validated_facts[X].value (within 0.1% tolerance)
    - Verify: generated_unit matches expected unit
    - Verify: generated_period matches stated period
  
  Unlinked numerical claims (no FACT_REF tag): flag as potential hallucinations
  Contradiction detection: NLI scan across all sections

STAGE 4: Cross-Section Consistency Check
  Extract all financial figures across all sections
  Build figure dependency graph: if Section A says revenue = $50M,
    Section B comparing to prior quarter must use same $50M baseline
  Flag: any figure appearing in multiple sections with different values

STAGE 5: Compliance Check
  Required disclosures: verify all legally-required statements present
  Forward-looking language: flag any projections without proper disclaimers
  Material misstatement detection: compare vs prior 8-K filings for consistency

OUTPUT QUALITY GATES:
  - 0 unresolved fact references
  - 0 numerical contradictions across sections  
  - All required disclosures present
  - Compliance review passed
  
PASS → human CFO review (spot check 10%) → file
FAIL → return to generation with specific error context

ACCURACY METRICS (monthly audit):
  Target: < 0.1% numerical error rate (FINRA compliance requirement)
  Measure: human audit of 50 random reports per month
  Escalation: any systematic error pattern → retrain fact-grounding model
```

---

*Next: [10 — Deployment](./10_deployment.md)*
