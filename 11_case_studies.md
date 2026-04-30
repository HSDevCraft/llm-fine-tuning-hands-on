# Module 11 — Real-World Case Studies

## Learning Objectives

- Understand how production teams approach fine-tuning end-to-end
- Analyze domain-specific challenges and the solutions that worked
- Learn from documented failures and course corrections
- Apply case study lessons to your own fine-tuning projects

---

## Case Study 1: Customer Support Assistant (E-Commerce)

### Business Context

A mid-size e-commerce company wanted to replace its rule-based chatbot with an LLM that could handle returns, order tracking, product questions, and complaints — 80% of support volume.

**Requirements:**
- < 2s first-token latency
- < 5% hallucination rate (wrong order status, wrong policy)
- Must stay on-topic (no off-topic conversations)
- English only initially; Spanish within 3 months

### Approach

**Model Selection:** Llama-3 8B (QLoRA) — cost-effective, fits on 1× A100 40GB

**Data Pipeline:**
```
Source Data:
  - 6 months of anonymized real chat logs (120K conversations)
  - Filtered to successful resolutions (CSAT score ≥ 4/5)
  - After dedup + quality filter: 18,700 examples

Format: ShareGPT multi-turn chat (average 4.2 turns per conversation)
Synthetic augmentation: Generated 8,000 additional examples using GPT-4
  covering rare edge cases (partial refunds, damaged items, gift orders)

Final dataset: 26,700 examples
```

**Training Configuration:**
```python
lora_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    use_rslora=True,
)
training_args = TrainingArguments(
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    bf16=True,
)
# Total training time: 8 hours on 1× A100 40GB
# Total cost: ~$28
```

**Hallucination Mitigation:**
- RAG over a live order database (customer-specific context injected per query)
- System prompt with strict policy: "Only answer from the provided order information."
- NLI faithfulness check on all responses containing order details
- Hard regex validation: order numbers, dates, dollar amounts must match source data

**Results After 3 Months Production:**
```
Metric                    Baseline (Rule-based)    Fine-tuned LLM
───────────────────────────────────────────────────────────────────
Resolution rate           62%                      84%
CSAT score                3.2/5                    4.4/5
Avg handle time           4.2 min                  1.8 min
Hallucination rate        N/A (rule-based)         3.1%
Escalation to human       38%                      16%
Cost per conversation     $0.12                    $0.04
```

### Key Lessons

1. **System prompt policing works**: Strict "only use provided context" instructions reduced hallucinations from 12% → 3.1%
2. **RAG is essential for factual domain data**: Without real-time order injection, the model hallucinated order statuses constantly
3. **Edge cases need synthetic data**: The 8,000 GPT-4 generated examples for rare cases were the most impactful data

---

## Case Study 2: Medical Documentation Assistant

### Business Context

A healthcare SaaS company built a tool to help physicians generate clinical notes, discharge summaries, and referral letters from structured patient data and voice transcripts.

**Requirements:**
- Medical terminology accuracy must be near-perfect
- Must never add diagnoses not mentioned by the physician
- HIPAA compliance (on-premise deployment mandatory)
- Specialty-specific formatting (cardiology, oncology, etc.)

### Approach

**Model Selection:** Llama-3 70B (QLoRA, 2× A100 80GB)
- 70B chosen over 8B because clinical note quality directly impacts patient care
- Not GPT-4 API because of on-premise HIPAA requirement

**Continued Pretraining First:**
```
CPT on medical text (before SFT):
  - PubMed abstracts (2010-2024): 4.2B tokens
  - Clinical Bert training corpus: 0.8B tokens
  - Medical textbooks (licensed): 0.3B tokens
  Total: 5.3B tokens of medical text

CPT hyperparameters:
  learning_rate = 5e-5
  num_epochs = 1
  Estimated cost: $180 on 2× A100 80GB
```

**SFT Dataset:**
```
Human-authored examples by licensed physicians:
  - 2,400 cardiology notes (attendings + residents reviewed)
  - 1,800 oncology summaries
  - 1,200 general medicine notes
  - 600 referral letters

Quality standard:
  - All examples reviewed by a second physician
  - Inter-annotator agreement (Cohen's κ = 0.81 — "almost perfect")
  - Any factual error → entire example discarded
  Total: 6,000 high-quality physician-verified examples
```

**Hallucination Prevention (Multi-Layer):**

```
Layer 1: Structured Input
  - Patient data provided in structured JSON, not free text
  - Model only "sees" verified EMR data
  
Layer 2: Constrained Generation Prompt
  "Generate a clinical note using ONLY the information below.
   Do not infer diagnoses. Do not add medications not listed.
   If information is missing, use [INFORMATION NOT PROVIDED]."

Layer 3: Faithfulness Check (NLI)
  - Every generated note checked against source patient data
  - Entity extraction: medications, diagnoses, dates, dosages
  - All extracted entities cross-referenced against input data
  - Mismatch rate threshold: 0% for diagnoses, < 1% for other entities

Layer 4: Physician Review Workflow
  - Generated notes presented as drafts, not final documents
  - UI shows original source data alongside note for easy verification
  - Physician must click "Approve" — never auto-filed
```

**Results:**
```
Metric                        Baseline (Manual)    AI-Assisted
──────────────────────────────────────────────────────────────
Time per note (cardiology)    18 min               5 min
Physician satisfaction        N/A                  4.6/5
Hallucinated diagnoses        N/A                  0.12% (6 in 5,000)
Wrong medication dosage       N/A                  0.34%
Physician edit rate           N/A                  23% (minor edits)
```

### Key Lessons

1. **CPT → SFT is essential for specialized domains**: The 5.3B token medical CPT phase improved BLEU on clinical note generation by 18% over direct SFT
2. **Human-in-the-loop is non-negotiable for medical**: AI as assistant (not replacement) reduced hallucination risk enormously
3. **Structured input + constrained output = lowest hallucination rate**: Never ask the model to "know" patient-specific facts from memory

---

## Case Study 3: Code Review Assistant

### Business Context

A software company deployed an LLM to assist engineers with code reviews — identifying bugs, security issues, style violations, and suggesting improvements.

**Scale:** 200 engineers, ~500 code reviews/day

### Approach

**Model:** CodeLlama 34B → QLoRA fine-tuned on internal codebase reviews

**Data Collection:**
```
Internal GitHub data (2 years):
  - All accepted code reviews with comments: 12,000 PR review threads
  - Filtered to reviews that caught real bugs (not style-only): 4,800
  - Filtered to high-engagement threads (≥ 3 upvotes on comment): 3,200

Format:
  Input:  Code diff (before/after)
  Output: Review comments with line references and severity labels

Additional synthetic data:
  - GPT-4 generated reviews of open-source PRs: 5,000 examples
  - Intentionally buggy code with expert-written reviews: 1,500 examples
```

**Training:**
```python
# Custom tokenization for code diffs
DIFF_FORMAT = """
[CONTEXT]
{file_path} | {language}

[CODE DIFF]
{diff}

[REVIEW]
"""

# Key: train only on the [REVIEW] section (loss mask on context)
# Used longer sequences: max_seq_length=4096 for code

lora_config = LoraConfig(
    r=64,   # Higher rank for code (more complex patterns)
    lora_alpha=128,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)
```

**Hallucination-Specific Challenges for Code:**

Code hallucinations are particularly dangerous — the model suggests calling nonexistent methods:

```
Problem: Model generates: "Use `df.pivot_melt()` to reshape the DataFrame"
         pandas has no `pivot_melt` method — calling it crashes at runtime

Mitigation applied:
1. Static analysis validation: Run AST parser on all suggested code snippets
2. Method existence check: Validate method names against language SDK signatures
3. Confidence filtering: Low-confidence code suggestions flagged for human review
```

```python
import ast

def validate_python_snippet(code: str) -> dict:
    """Detect obvious code hallucinations via static analysis."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {"valid": False, "error": f"SyntaxError: {e}"}
    
    # Check for obviously fabricated patterns
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    ]
    
    suspicious_patterns = []
    for call in calls:
        if isinstance(call.func, ast.Attribute):
            method_name = call.func.attr
            # Flag suspiciously named methods
            if any(p in method_name for p in ["_melt_", "pivot_melt", "_super_"]):
                suspicious_patterns.append(method_name)
    
    return {
        "valid": True,
        "syntax_ok": True,
        "suspicious_patterns": suspicious_patterns,
        "should_review": len(suspicious_patterns) > 0,
    }
```

**Results:**
```
Metric                        Before LLM    With LLM Assistant
───────────────────────────────────────────────────────────────
Bugs caught per PR             1.2           2.8  (+133%)
Security issues caught         0.3           0.9  (+200%)
Time per review (engineer)     45 min        28 min (-38%)
False positive rate            N/A           8.3%
Hallucinated method names      N/A           2.1% (caught by validator)
Engineer satisfaction          N/A           4.1/5
```

### Key Lessons

1. **Static analysis as post-processing guardrail is essential for code**: Syntax/AST validation catches 80% of code hallucinations before they reach engineers
2. **Domain-specific tokenization matters**: Treating code diffs as structured data improved review quality vs. treating as plain text
3. **Higher LoRA rank for complex domains**: r=64 outperformed r=16 by ~12% on code review quality

---

## Case Study 4: Financial Report Summarization

### Business Context

An investment research firm wanted to automatically summarize 10-K filings, earnings calls, and analyst reports — reducing analyst research time while maintaining accuracy.

**Critical constraint:** No hallucinated financial figures — one wrong number = liability

### Approach

**Model:** Llama-3 8B with RAG (financial reports too large for context window)

**Data Strategy:**
```
Training data:
  - 3,000 pairs of (financial document, human-written summary)
  - All summaries created by licensed financial analysts (CFA)
  - Documents: 10-K filings, earnings calls, analyst reports

Preference data for DPO (500 pairs):
  - Chosen: factually accurate summaries with hedging language
  - Rejected: summaries containing hallucinated numbers or overconfident claims
```

**Multi-Stage Pipeline:**
```
Stage 1: Document Chunking
  Financial documents are long (10-K = 40,000+ words)
  Chunk by section: Business Overview, Risk Factors, MD&A, Financials

Stage 2: Section-Level Summarization
  Each section summarized independently (fits in context)
  
Stage 3: Financial Entity Extraction
  Extract all numbers, dates, companies using NER
  
Stage 4: Faithfulness Validation
  Every number in summary cross-referenced against source document
  Zero tolerance for numerical hallucination
  
Stage 5: Executive Summary Composition
  Combine section summaries into coherent executive brief
```

**Numerical Faithfulness Validator:**
```python
import re
from typing import NamedTuple

class FinancialFigure(NamedTuple):
    value: str
    unit: str   # %, $, billion, million, etc.
    context: str

def extract_financial_figures(text: str) -> list[FinancialFigure]:
    patterns = [
        r'\$(\d+(?:\.\d+)?)\s*(billion|million|thousand|B|M|K)',
        r'(\d+(?:\.\d+)?)\s*(%|percent)',
        r'(\d+(?:\.\d+)?)\s*(basis points|bps)',
        r'revenue of\s+\$(\d+(?:\.\d+)?)\s*(billion|million)?',
    ]
    figures = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            figures.append(FinancialFigure(
                value=match.group(1),
                unit=match.group(2) if len(match.groups()) > 1 else "",
                context=text[max(0, match.start()-50):match.end()+50],
            ))
    return figures

def validate_financial_summary(summary: str, source_doc: str) -> dict:
    summary_figures = extract_financial_figures(summary)
    unsupported = []
    
    for fig in summary_figures:
        search_str = f"{fig.value}"
        if search_str not in source_doc:
            unsupported.append(fig)
    
    return {
        "total_figures": len(summary_figures),
        "unsupported_figures": len(unsupported),
        "hallucination_rate": len(unsupported) / len(summary_figures) if summary_figures else 0.0,
        "pass": len(unsupported) == 0,
        "unsupported": [f._asdict() for f in unsupported],
    }
```

**Results:**
```
Metric                      Baseline (Analyst Manual)    AI System
────────────────────────────────────────────────────────────────────
Time per 10-K summary        3.5 hours                   12 minutes
Factual accuracy (figures)   98.2% (human baseline)      97.8%
Hallucinated figures caught  N/A                          0.4%*
Analyst coverage capacity    15 companies/week            45 companies/week
*After validation pipeline catches and blocks 100% of hallucinated figures
```

### Key Lessons

1. **Zero tolerance = validation pipeline, not model perfection**: The model's raw hallucination rate was 4.2%; validation reduced it to 0.4% released
2. **Section-level summarization beats full-document**: Shorter context windows = better faithfulness
3. **DPO on hedging language significantly reduced overconfident claims**: Including "according to the filing" and "as reported" increased from 31% to 78% of responses

---

## Case Study 5: Multi-Language Customer FAQ Bot

### Business Context

A global SaaS company deployed a FAQ bot for 12 languages (EN, ES, FR, DE, PT, JA, KO, ZH, AR, HI, IT, NL).

**Challenge:** Fine-tuned English model performed poorly on non-English queries.

### Approach

**Two-Stage Strategy:**

```
Option A (chosen): Translate → Answer → Translate back
  EN FAQ KB ──→ Answer in English ──→ Translate to target language
  Pro: Only one model to maintain
  Con: Translation quality degrades for complex technical content
  Final accuracy: 78% (acceptable for FAQ, not for complex support)

Option B: Multilingual model fine-tuning
  Used: mistralai/Mistral-7B-v0.1 (strong multilingual)
  Fine-tuned directly on multilingual FAQ pairs
  Pro: Better quality, no double translation
  Con: 12× more training data needed
  Final accuracy: 89% (significantly better)

Team chose Option B for production despite higher data cost.
```

**Data Collection for 12 Languages:**
```
English: 8,000 QA pairs from existing knowledge base
Other 11 languages:
  Step 1: Professional human translation of 3,000 highest-value English pairs
  Step 2: Native speaker review and correction: ~15% correction rate
  Step 3: GPT-4 translation of remaining 5,000 pairs (lower stakes)
  Step 4: Spot-check 10% of machine-translated pairs with native reviewers

Total multilingual dataset: 33,000 QA pairs across 12 languages
```

**Language-Specific Hallucination Patterns:**
```
Japanese: Model sometimes hallucinated formal/informal register mismatch
  Fix: Added keigo (formal Japanese) markers in system prompt

Arabic: Model struggled with right-to-left mixed with English product names
  Fix: Added explicit instruction: "Product names in English; all other text in Arabic"

Hindi: Low-resource language had higher hallucination rate (8.1% vs 2.3% EN)
  Fix: Language-specific retrieval from Hindi knowledge base, not translated English
```

**Results:**
```
Language     Accuracy (EN model + translate)    Accuracy (Multilingual FT)
─────────────────────────────────────────────────────────────────────────
English         88%                               91%
Spanish         79%                               88%
French          77%                               87%
Japanese        61%                               82%
Arabic          58%                               79%
Hindi           54%                               76%
```

### Key Lessons

1. **Multilingual fine-tuning clearly beats translate-then-generate** for quality-sensitive applications
2. **Low-resource languages need language-specific RAG**, not translated English KB
3. **Language-specific validation is essential**: Hallucination patterns differ by language

---

## Cross-Case Lessons Summary

| Lesson                                       | Supporting Cases      |
|----------------------------------------------|-----------------------|
| RAG is the most effective hallucination mitigation | CS1, CS2, CS4    |
| Validation pipelines are essential for high-stakes domains | CS2, CS4   |
| Quality > Quantity for SFT data              | CS1, CS2              |
| Continued pretraining adds significant value for specialized domains | CS2 |
| Higher LoRA rank needed for complex tasks    | CS3                   |
| Human-in-the-loop remains critical for medical/legal | CS2           |
| Domain-specific post-processing beats model changes | CS3, CS4        |
| Multilingual requires multilingual fine-tuning | CS5                 |
| DPO is effective for tone/style alignment    | CS4                   |
| Cost of fine-tuning is always recovered rapidly in production | All cases |

---

*Next: [QUICK_REFERENCE.md](./QUICK_REFERENCE.md)*
