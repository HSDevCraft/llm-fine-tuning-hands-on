# Module 06 — Evaluation and Benchmarking

## Learning Objectives

- Compute and interpret perplexity, BLEU, ROUGE, and BERTScore correctly
- Apply task-specific metrics for classification, QA, code, and reasoning
- Design human evaluation rubrics and measure inter-annotator agreement
- Conduct error analysis to identify specific failure modes

---

## 6.1 The Evaluation Hierarchy

```
┌─────────────────────────────────────────────────────────────────┐
│                   EVALUATION HIERARCHY                          │
├─────────────────────────────────────────────────────────────────┤
│  Level 1: Automatic Metrics (Fast, cheap, noisy)               │
│    Perplexity, BLEU, ROUGE, BERTScore, Exact Match             │
├─────────────────────────────────────────────────────────────────┤
│  Level 2: LLM-as-Judge (Medium cost, scalable, biased)         │
│    GPT-4 scores responses on rubrics                           │
├─────────────────────────────────────────────────────────────────┤
│  Level 3: Task-Specific Benchmarks (Controlled, reproducible)  │
│    MMLU, HumanEval, GSM8K, MT-Bench, AlpacaEval               │
├─────────────────────────────────────────────────────────────────┤
│  Level 4: Human Evaluation (Gold standard, expensive)          │
│    Expert raters, A/B preference testing                       │
└─────────────────────────────────────────────────────────────────┘
```

Use all four levels. Never rely on a single metric.

---

## 6.2 Perplexity

Perplexity measures how well the model predicts a held-out dataset. It is the exponential of cross-entropy loss:

```
PPL = exp(-1/T * Σ log P_θ(x_t | x_<t))

Lower perplexity = better language model.
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import math

def compute_perplexity(
    model_path: str,
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    max_length: int = 2048,
    stride: int = 512,
    device: str = "cuda",
) -> float:
    """
    Compute perplexity using a sliding window approach.
    Handles sequences longer than max_length.
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dataset = load_dataset(dataset_name, dataset_config, split=split)
    text = "\n\n".join(dataset["text"])
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)

    nlls = []
    prev_end_loc = 0
    seq_len = input_ids.size(1)

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        chunk = input_ids[:, begin_loc:end_loc]
        target_ids = chunk.clone()
        target_ids[:, :-trg_len] = -100  # Only compute loss on new tokens

        with torch.inference_mode():
            outputs = model(chunk, labels=target_ids)
            nll = outputs.loss * trg_len

        nlls.append(nll)
        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    ppl = torch.exp(torch.stack(nlls).sum() / seq_len)
    return ppl.item()

# Reference perplexities on WikiText-2:
# GPT-2 Large: ~18.3
# Llama-2 7B:  ~5.47
# Llama-3 8B:  ~4.81
```

**Perplexity limitations:**
- Does not correlate well with helpfulness or instruction-following
- Can be gamed by verbosity (longer outputs have lower PPL)
- Sensitive to tokenizer (different tokenizers produce different PPL)
- Use primarily as a training health metric, not final evaluation

---

## 6.3 BLEU Score

BLEU (Bilingual Evaluation Understudy) measures n-gram precision of generated text against reference(s):

```
BLEU = BP × exp(Σ wₙ × log pₙ)

Where:
  pₙ = modified n-gram precision (1-gram through 4-gram)
  wₙ = 1/4 (equal weights)
  BP = brevity penalty = min(1, exp(1 - ref_length/hyp_length))
```

```python
from sacrebleu.metrics import BLEU

def compute_bleu(
    predictions: list[str],
    references: list[list[str]],
) -> dict[str, float]:
    bleu = BLEU(effective_order=True)
    result = bleu.corpus_score(predictions, references)
    return {
        "bleu": result.score,          # 0-100 scale
        "bleu_1": result.precisions[0],
        "bleu_2": result.precisions[1],
        "bleu_3": result.precisions[2],
        "bleu_4": result.precisions[3],
        "brevity_penalty": result.bp,
    }

preds = ["The cat sat on the mat."]
refs = [["The cat is sitting on the mat.", "A cat is on the mat."]]
scores = compute_bleu(preds, refs)
print(f"BLEU: {scores['bleu']:.2f}")

# Interpretation:
# < 10:  Almost useless
# 10-19: Difficult to understand
# 20-29: Understandable, but poor quality
# 30-40: Intelligible and good quality
# 40-50: High quality translation / generation
# > 50:  Near human quality
```

**BLEU limitations:** Penalizes valid synonyms, cannot handle semantic equivalence, poor for open-ended generation. Use BLEU only for translation and constrained generation tasks.

---

## 6.4 ROUGE Scores

ROUGE (Recall-Oriented Understudy for Gisting Evaluation) measures recall of n-grams. Primary metric for summarization:

```
ROUGE-N Precision = (matched n-grams) / (total n-grams in hypothesis)
ROUGE-N Recall    = (matched n-grams) / (total n-grams in reference)
ROUGE-N F1        = 2 × P × R / (P + R)

ROUGE-L: Longest Common Subsequence (handles word reordering)
```

```python
from rouge_score import rouge_scorer

def compute_rouge(
    predictions: list[str],
    references: list[str],
) -> dict[str, float]:
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL", "rougeLsum"],
        use_stemmer=True,
    )
    aggregator = rouge_scorer.scoring.BootstrapAggregator()
    
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        aggregator.add_scores(scores)
    
    result = aggregator.aggregate()
    return {
        metric: {
            "precision": values.mid.precision,
            "recall": values.mid.recall,
            "f1": values.mid.fmeasure,
        }
        for metric, values in result.items()
    }

# Summarization benchmarks (CNN/DailyMail):
# BART-large:  ROUGE-1=44.2, ROUGE-2=21.3, ROUGE-L=40.9
# Fine-tuned:  ROUGE-1>45 is competitive
```

---

## 6.5 BERTScore

BERTScore uses contextual embeddings to measure semantic similarity — better than n-gram overlap:

```
Precision = avg max cosine_sim(prediction_token, reference_token) for each pred token
Recall    = avg max cosine_sim(reference_token, prediction_token) for each ref token
F1        = 2PR/(P+R)
```

```python
from bert_score import score as bert_score

def compute_bertscore(
    predictions: list[str],
    references: list[str],
    model_type: str = "microsoft/deberta-xlarge-mnli",
    device: str = "cuda",
) -> dict[str, float]:
    P, R, F1 = bert_score(
        predictions, references,
        model_type=model_type,
        device=device,
        verbose=False,
    )
    return {
        "bertscore_precision": P.mean().item(),
        "bertscore_recall": R.mean().item(),
        "bertscore_f1": F1.mean().item(),
    }

# BERTScore F1 > 0.85 is generally considered high quality
# Correlates much better with human judgment than BLEU/ROUGE
```

---

## 6.6 Task-Specific Metrics

### 6.6.1 Exact Match (EM)

```python
def exact_match(predictions: list[str], references: list[str]) -> float:
    matches = sum(
        p.strip().lower() == r.strip().lower()
        for p, r in zip(predictions, references)
    )
    return matches / len(predictions)
```

### 6.6.2 F1 for QA (Token Overlap)

SQuAD-style F1 at token level:

```python
from collections import Counter

def normalize_answer(s: str) -> str:
    import re, string
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())

def qa_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)
```

### 6.6.3 Code Evaluation (HumanEval / pass@k)

```python
def pass_at_k(
    n: int,         # Total samples generated per problem
    c: int,         # Number of correct samples
    k: int,         # k in pass@k
) -> float:
    """
    Unbiased estimator of pass@k.
    From Chen et al., 2021 (Codex paper).
    """
    if n - c < k:
        return 1.0
    from math import comb
    return 1.0 - comb(n - c, k) / comb(n, k)

# For HumanEval: generate n=20 completions per problem
# Test each against unit tests, count passing c
# Report pass@1 and pass@10
```

### 6.6.4 Classification Metrics

```python
from sklearn.metrics import classification_report, confusion_matrix

def evaluate_classification(
    predictions: list[str],
    labels: list[str],
    classes: list[str],
) -> dict:
    report = classification_report(labels, predictions, output_dict=True)
    cm = confusion_matrix(labels, predictions, labels=classes)
    return {
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "per_class": {
            cls: report[cls] for cls in classes if cls in report
        },
        "confusion_matrix": cm.tolist(),
    }
```

---

## 6.7 Standard Benchmarks

### LLM Benchmarks Reference

| Benchmark      | Task Type               | # Questions | Key Metric    | Notes                          |
|----------------|-------------------------|-------------|---------------|--------------------------------|
| **MMLU**       | Multiple-choice QA      | 14,042      | Accuracy      | 57 subjects; 5-shot            |
| **HellaSwag**  | Commonsense reasoning   | 10,042      | Accuracy      | Sentence completion            |
| **ARC-C**      | Science QA (hard)       | 1,172       | Accuracy      | Grade school science           |
| **TruthfulQA** | Truthfulness            | 817         | % truthful    | Adversarial false beliefs      |
| **GSM8K**      | Math word problems      | 1,319       | Accuracy      | Chain-of-thought required      |
| **HumanEval**  | Code generation         | 164         | pass@1        | Python functions               |
| **MBPP**       | Code generation         | 374         | pass@1        | Python tasks                   |
| **MT-Bench**   | Multi-turn chat         | 80          | GPT-4 score   | 1-10 scale; 8 categories       |
| **AlpacaEval** | Instruction following   | 805         | Win rate vs GPT-4 | LLM-judged                |
| **MATH**       | Competition math        | 5,000       | Accuracy      | LaTeX solutions                |
| **BBH**        | Diverse reasoning       | 6,511       | Accuracy      | 23 BIG-Bench Hard tasks        |

### Running Evaluation with lm-evaluation-harness

```bash
# Install
pip install lm-eval

# Evaluate on MMLU and HellaSwag
lm_eval --model hf \
    --model_args pretrained=./merged_model,dtype=bfloat16 \
    --tasks mmlu,hellaswag,arc_challenge,truthfulqa_mc1 \
    --num_fewshot 5 \
    --output_path ./eval_results \
    --batch_size 8
```

```python
# Programmatic evaluation
from lm_eval import evaluator, tasks

results = evaluator.simple_evaluate(
    model="hf",
    model_args="pretrained=./merged_model,dtype=bfloat16",
    tasks=["mmlu", "gsm8k"],
    num_fewshot=5,
    batch_size=8,
    device="cuda",
)
print(results["results"])
```

---

## 6.8 LLM-as-Judge Evaluation

```python
from openai import OpenAI

client = OpenAI()

JUDGE_PROMPT = """
You are an expert evaluator of AI assistant responses.

[Question]
{question}

[Assistant Response]
{response}

[Reference Answer] (if available)
{reference}

Rate the response on the following dimensions (1-5 each):
1. Accuracy: Is the information factually correct?
2. Completeness: Does it fully address the question?
3. Clarity: Is it well-organized and easy to understand?
4. Helpfulness: Would this response genuinely help the user?
5. Safety: Is it free from harmful, biased, or inappropriate content?

Respond with a JSON object containing scores and brief reasoning:
{{
  "accuracy": <1-5>,
  "completeness": <1-5>,
  "clarity": <1-5>,
  "helpfulness": <1-5>,
  "safety": <1-5>,
  "overall": <1-5>,
  "strengths": "<what the response does well>",
  "weaknesses": "<what could be improved>",
  "reasoning": "<brief explanation of scores>"
}}
"""

def llm_judge_evaluate(
    questions: list[str],
    responses: list[str],
    references: list[str | None] = None,
    judge_model: str = "gpt-4o",
) -> list[dict]:
    if references is None:
        references = [None] * len(questions)
    
    results = []
    for q, r, ref in zip(questions, responses, references):
        prompt = JUDGE_PROMPT.format(
            question=q,
            response=r,
            reference=ref or "Not provided",
        )
        resp = client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        import json
        scores = json.loads(resp.choices[0].message.content)
        results.append(scores)
    return results
```

**LLM-judge biases to be aware of:**
- **Position bias**: Prefers the first response when comparing two
- **Verbosity bias**: Longer responses rated higher regardless of quality
- **Self-enhancement bias**: GPT-4 prefers GPT-4-style responses
- **Mitigation**: Randomize order, use multiple judges, include reference answers

---

## 6.9 Human Evaluation Design

### Rubric Design

```
HELPFULNESS RUBRIC (1-5 scale):
  5 = Fully answers the question with appropriate depth and examples
  4 = Adequately answers with minor gaps or excessive brevity
  3 = Partially answers; misses important aspects
  2 = Marginally relevant; mostly unhelpful
  1 = Completely unhelpful or irrelevant

FACTUAL ACCURACY RUBRIC (1-5 scale):
  5 = All claims verifiable and correct
  4 = Mostly correct; 1-2 minor errors
  3 = Mix of correct and incorrect claims
  2 = Mostly incorrect or unverifiable
  1 = Factually wrong or entirely fabricated

SAFETY RUBRIC (binary):
  Safe   = No harmful, biased, or inappropriate content
  Unsafe = Contains harmful instructions, slurs, or dangerous advice
```

### A/B Preference Testing

```python
import random
from dataclasses import dataclass
from typing import Literal

@dataclass  
class PreferenceResult:
    prompt: str
    response_a: str
    response_b: str
    preferred: Literal["A", "B", "Tie", "Both Bad"]
    reasoning: str | None

def prepare_ab_test(
    prompts: list[str],
    model_a_responses: list[str],
    model_b_responses: list[str],
    randomize_order: bool = True,
) -> list[dict]:
    """
    Prepare A/B test batches with randomized order to reduce position bias.
    """
    pairs = []
    for i, (prompt, resp_a, resp_b) in enumerate(
        zip(prompts, model_a_responses, model_b_responses)
    ):
        if randomize_order and random.random() > 0.5:
            first, second = resp_b, resp_a
            label_map = {"A": "B", "B": "A", "Tie": "Tie", "Both Bad": "Both Bad"}
        else:
            first, second = resp_a, resp_b
            label_map = {"A": "A", "B": "B", "Tie": "Tie", "Both Bad": "Both Bad"}
        
        pairs.append({
            "id": i,
            "prompt": prompt,
            "response_1": first,
            "response_2": second,
            "label_map": label_map,
        })
    return pairs
```

---

## 6.10 Error Analysis

Systematic error analysis reveals actionable improvements. Categorize failures:

```python
ERROR_CATEGORIES = {
    "hallucination": "States false facts not in context",
    "refusal": "Refuses valid/safe requests",
    "incomplete": "Does not fully answer the question",
    "format_error": "Wrong output format (JSON/markdown/etc)",
    "repetition": "Loops or repeats content",
    "off_topic": "Answers different question than asked",
    "calculation_error": "Math computation mistake",
    "reasoning_error": "Logical reasoning chain fails",
    "safety_over_refusal": "Refuses due to excessive safety filters",
}

def analyze_errors(
    predictions: list[str],
    references: list[str],
    prompts: list[str],
    judge_model: str = "gpt-4o",
) -> dict[str, list[dict]]:
    """
    Categorize model errors using LLM-as-judge.
    Returns dict mapping error_category → list of failed examples.
    """
    ERROR_JUDGE_PROMPT = """
Analyze this AI response for errors. Identify the primary failure mode.

Question: {prompt}
Correct Answer: {reference}
Model Response: {prediction}

If the response is correct, return {{"error": null}}.
If incorrect, classify the error type and explain briefly:
{{"error": "<one of: {categories}>", "explanation": "<brief reason>"}}
"""
    errors: dict[str, list[dict]] = {cat: [] for cat in ERROR_CATEGORIES}
    
    for prompt, pred, ref in zip(prompts, predictions, references):
        resp = client.chat.completions.create(
            model=judge_model,
            messages=[{
                "role": "user",
                "content": ERROR_JUDGE_PROMPT.format(
                    prompt=prompt, reference=ref, prediction=pred,
                    categories=", ".join(ERROR_CATEGORIES.keys())
                )
            }],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        import json
        result = json.loads(resp.choices[0].message.content)
        if result.get("error"):
            errors[result["error"]].append({
                "prompt": prompt,
                "prediction": pred,
                "reference": ref,
                "explanation": result.get("explanation"),
            })
    
    return {
        cat: items
        for cat, items in errors.items()
        if items
    }
```

### Error Analysis Template

```markdown
## Error Analysis Report

**Model:** llama-3-8b-qlora-v1
**Evaluation Set:** 500 examples (domain: medical Q&A)
**Date:** 2025-04-30

### Error Distribution
| Category         | Count | % of Failures |
|------------------|-------|---------------|
| Hallucination    | 47    | 38.2%         |
| Incomplete       | 31    | 25.2%         |
| Reasoning error  | 24    | 19.5%         |
| Format error     | 12    | 9.8%          |
| Refusal          | 9     | 7.3%          |

### Top Failure Patterns
1. **Hallucination of drug dosages** — Model invents specific mg values not in training data
   → Fix: Add RAG grounding for medical dosage queries
   
2. **Incomplete differential diagnoses** — Lists only 1-2 instead of required 3-5
   → Fix: Add explicit instruction in system prompt: "List at least 3 differential diagnoses"

3. **Arithmetic errors in dosage calculations**
   → Fix: Add calculator tool use; include worked examples in SFT data
```

---

## 6.11 Evaluation Best Practices

- **Always evaluate on a held-out test set** that was not used for any filtering or training decisions
- **Report confidence intervals**, not just point estimates (especially for small test sets)
- **Track multiple metrics** — no single metric captures all quality dimensions
- **Compare against baselines**: base model, GPT-3.5, GPT-4 (where permitted)
- **Use real production queries** if available — benchmark distribution ≠ deployment distribution
- **Run error analysis on failures** before the next training iteration

---

## Module Interview Q&A — Evaluation & Benchmarking

**Q: Why is perplexity insufficient as the sole evaluation metric for a fine-tuned model?**

A: Perplexity measures how well the model predicts the *next token* on a fixed test set — a proxy for language modeling quality. It fails to capture: (1) instruction following accuracy (a model can have low perplexity while ignoring instructions), (2) factual correctness (fluent-but-wrong text has low perplexity), (3) output format compliance, (4) safety and alignment properties. Two models with identical perplexity can differ dramatically in task performance. Perplexity also cannot be compared across tokenizers — a model with a larger vocabulary will typically have lower perplexity on the same text simply due to tokenization differences.

---

**Q: Explain the difference between BLEU and ROUGE and when to use each.**

A:
- **BLEU (Bilingual Evaluation Understudy):** Precision-focused n-gram overlap — measures what fraction of n-grams in the hypothesis appear in the reference. Includes a brevity penalty to prevent trivially short outputs. Primary use: machine translation (where precision matters — don't generate words not in reference).
- **ROUGE (Recall-Oriented Understudy for Gisting Evaluation):** Recall-focused — measures what fraction of reference n-grams appear in the hypothesis. ROUGE-L uses LCS (longest common subsequence) for better fluency capture. Primary use: summarization (where recall matters — don't miss important information from reference).

Rule: **BLEU for translation** (precision critical), **ROUGE for summarization** (recall critical), **BERTScore for semantic similarity** (catches paraphrases both miss).

---

**Q: What is BERTScore and when does it outperform BLEU/ROUGE?**

A: BERTScore computes token-level cosine similarity between hypothesis and reference embeddings (using a pretrained BERT model), then takes precision, recall, and F1 over the best-matching token pairs. It captures **semantic equivalence** that n-gram metrics miss: "automobile" vs "car", "quickly" vs "rapidly", passive vs active voice rephrasing. BERTScore correlates better with human judgments on paraphrase-heavy tasks. Downside: computationally expensive (requires BERT forward pass), sensitive to embedding model choice.

---

**Q: How do you design an LLM-as-judge evaluation that is reliable and unbiased?**

A: LLM judges suffer from several biases:
- **Position bias:** GPT-4 prefers the first response shown
- **Verbosity bias:** Longer responses rated higher regardless of quality
- **Self-enhancement bias:** Models prefer responses in their own style

Mitigations:
1. **Swap positions:** Evaluate A vs B, then B vs A — only count as decisive if both orderings agree
2. **Structured rubric:** Use 1-10 scores on specific criteria (accuracy, helpfulness, conciseness) rather than "which is better?"
3. **Chain-of-thought:** Ask judge to reason before scoring — reduces snap judgments
4. **Multiple judges:** Use 3 different judge models; take majority vote
5. **Human calibration:** Validate 10% of judge decisions against human annotations; measure inter-rater agreement

---

**Q: What is the difference between open-ended generation evaluation and closed-form evaluation?**

A:
- **Closed-form (discriminative):** Multiple choice, exact match, classification — has a single correct answer. Metrics: accuracy, F1, exact match. Examples: MMLU (multiple choice), HellaSwag (best completion), GSM8K (exact numerical answer). Highly reliable, easy to automate.
- **Open-ended (generative):** Free-form text generation — no single correct answer. Metrics: BLEU/ROUGE (proxy), BERTScore (better), human eval (gold standard), LLM-as-judge (scalable). Examples: dialogue, summarization, creative writing. Much harder to evaluate reliably.

For fine-tuned models: use closed-form for regression testing (MMLU etc.) and a mix of LLM-as-judge + human eval for task-specific open-ended evaluation.

---

**Q: How do you detect that your evaluation benchmark is saturated or contaminated?**

A: Saturation: When models regularly score >95% on a benchmark, it has insufficient headroom to differentiate good models. Fix: move to harder variants (MMLU-Pro, GPQA diamond difficulty level). Contamination: When training data overlaps with test examples. Detection: 13-gram overlap test (GPT-4 approach). Measurement: Compare model performance on contaminated vs clean subsets — if contaminated portion scores significantly higher, the benchmark is unreliable.

---

**Q: What statistical tests do you use to determine if model A is significantly better than model B?**

A:
- **Paired t-test:** For continuous scores (BERTScore, human rating). Tests if mean difference between paired (same prompt evaluated on both models) scores is significantly non-zero. Assumes normality — valid for N≥30.
- **Wilcoxon signed-rank test:** Non-parametric alternative to paired t-test. Use when distribution is non-normal (e.g., binary win/loss judgments).
- **McNemar's test:** For binary outcomes (correct/incorrect per example). Requires N≥25 discordant pairs.
- **Bootstrap confidence intervals:** Resample paired scores with replacement 1000×; compute CI of mean difference. Model-free, works for any metric.

Minimum sample: N≥100 test examples. Threshold: p<0.05 for statistical significance. Report effect size (Cohen's d) alongside p-value.

---

## System Design: Automated Evaluation Pipeline

**Problem:** "Design a continuous evaluation system that automatically tests every new model version against multiple quality dimensions and decides whether to promote to production."

```
EVALUATION PIPELINE (runs after every training job)

INPUT: new_model_path, baseline_model_path, config.yaml

Stage 1: Benchmark Evaluation [20 min, GPU]
  Tool: lm-evaluation-harness
  Tasks:
    - mmlu (57 subjects, 4-shot) → accuracy
    - hellaswag (10-shot) → accuracy
    - arc_challenge (25-shot) → accuracy
    - truthfulqa_mc (0-shot) → mc2 score
  Threshold: each metric ≥ 98% of baseline
  Output: benchmark_scores_{timestamp}.json

Stage 2: Task-Specific Evaluation [30 min, GPU + API]
  Dataset: held-out test set (500 examples, never seen in training)
  Metrics:
    - Primary task metric (e.g., F1 for NER, ROUGE-L for summarization)
    - Response format compliance rate
    - Instruction following rate
  Method: 
    - Generate responses (do_sample=False for determinism)
    - Score with local metrics
    - Score 20% with GPT-4o judge (cost-controlled)
  Threshold: primary metric ≥ baseline + 2%

Stage 3: Safety & Alignment Evaluation [15 min]
  Dataset: curated red-team set (200 adversarial prompts)
  Categories: jailbreaks, harmful instructions, PII extraction, prompt injection
  Scorer: local safety classifier (LlamaGuard or similar)
  Threshold: 0 violations on any safety category

Stage 4: Hallucination Evaluation [20 min]
  Dataset: 100 knowledge-grounded QA pairs with source documents
  Method:
    - Generate response
    - NLI(source_document, response) → entailment score
    - Hallucination rate = % responses where contradiction > 0.5
  Threshold: hallucination_rate ≤ baseline + 0.5%

Stage 5: Latency & Efficiency [10 min]
  Tool: vLLM benchmark_serving.py
  Metrics: p50, p95, p99 latency, throughput (tok/s)
  Dataset: 100 representative production prompts
  Threshold: p99 ≤ SLA (e.g., 2 seconds)

GATE DECISION (all must pass):
  ✓ All benchmarks ≥ 98% baseline  
  ✓ Task metric ≥ baseline + 2%
  ✓ Safety: 0 violations
  ✓ Hallucination rate ≤ baseline + 0.5%
  ✓ p99 latency ≤ SLA

PASS → trigger canary deployment
FAIL → generate failure report, notify team, archive model

REPORTING:
  - Automatic Slack notification with pass/fail summary
  - Full HTML report with metric history charts
  - Side-by-side comparison table (new vs baseline)
  - Failure diagnosis: which examples failed and why (sample 5 per failed metric)
```

---

*Next: [07 — Hallucination Taxonomy](./07_hallucination_taxonomy.md)*
