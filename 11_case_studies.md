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

## Module Interview Q&A — Case Studies & Production Lessons

**Q: What were the most impactful findings from the real-world case studies presented in this module?**

A: Key cross-cutting lessons:
1. **Quality > Quantity for SFT data** (CS1, CS2): Both e-commerce and medical cases confirmed that 5K–20K carefully curated examples outperformed 100K+ noisy examples. The LIMA finding generalizes to production.
2. **Continued pretraining adds disproportionate value for specialized domains** (CS2): The medical case study showed +15% accuracy from CPT before SFT — fine-tuning alone on a general model left significant quality on the table.
3. **Higher LoRA rank for complex tasks** (CS3): Code review required r=64–128 to handle complex multi-file reasoning, while customer support worked well at r=16.
4. **Post-processing beats model changes for precision tasks** (CS3, CS4): Adding syntax validators (code) and numerical fact-checkers (finance) was more reliable than trying to train away errors.
5. **Multilingual: fine-tune on target language, don't translate at inference** (CS5): Translation-then-inference introduced latency and compounded errors; multilingual fine-tuning was both faster and more accurate.

---

**Q: How do you decide between continued pretraining + SFT vs SFT-only for a domain adaptation task?**

A: Decision factors:

| Factor | CPT + SFT | SFT Only |
|--------|-----------|----------|
| Domain vocabulary | Highly specialized (medical, legal codes) | General vocabulary with domain context |
| Base model domain exposure | Minimal domain text in pretraining | Moderate exposure |
| Quality target | Maximum (safety-critical) | Good to great |
| Data availability | Large domain corpus available (>1B tokens) | Only instruction pairs available |
| Time/budget | Can afford weeks of training | Days at most |

Rule: If the base model struggles on basic domain-specific terminology and reasoning (test: prompt it with domain jargon and check responses), CPT is worth the investment. If it understands the domain but needs behavioral alignment, SFT is sufficient.

---

**Q: A fine-tuned customer support LLM starts hallucinating after 3 months in production. How do you diagnose and fix this?**

A: Systematic diagnosis:
1. **Check for distribution shift:** Compare recent user query embeddings vs. training data embeddings (KS test). If p < 0.05 → queries have shifted outside the training distribution.
2. **Check data freshness:** Was new product/policy information added after the training cutoff? Hallucinations about specific products/policies = knowledge gap.
3. **Check for prompt injection:** Review logs for unusual system prompt patterns — users may have discovered a way to trigger off-distribution generation.
4. **Measure hallucination rate by topic:** Use NLI scoring on logged queries — which topics have highest contradiction rates?

Fixes (in order of cost):
- Immediate: Add NLI faithfulness gate to catch hallucinations before serving
- Medium-term: Rebuild RAG with updated knowledge base
- Long-term: Retrain with new examples covering the drifted distribution + DPO on hallucination-corrected pairs

---

**Q: How do you build a business case for LLM fine-tuning investment?**

A: Frame around measurable ROI:
```
Cost of fine-tuning (one-time + ongoing):
  - GPU compute: ~$50–500/week (QLoRA)
  - Engineering time: 2–4 weeks initial setup
  - Data labeling: $5K–$50K depending on volume/quality

Cost savings (measurable):
  - Reduced human review: if hallucination rate drops from 10% to 3%:
    10M queries/month × 7% reduction × $0.05/review = $35K/month saved
  - Reduced escalations: if support CSAT improves 15%, fewer escalations to humans
  - Reduced API costs: fine-tuned 7B replacing GPT-4 calls = $0.002 vs $0.06/query:
    1M queries/month × $0.058 savings = $58K/month

ROI calculation:
  Monthly savings: $93K
  Monthly cost: ~$3K (compute + ops)
  Net monthly benefit: $90K
  Payback period: initial investment / monthly benefit ≈ 1–2 months
```

---

**Q: How do you handle conflicting annotations in DPO preference data?**

A: Conflicting annotations occur when different annotators choose different responses as "better" for the same prompt. Solutions:
1. **Agreement threshold:** Only use pairs with inter-annotator agreement ≥ 2/3 annotators (majority vote). Discard ambiguous pairs.
2. **Confidence-weighted DPO:** Weight the DPO loss by agreement strength — unanimous pairs (3/3) get weight 1.0, majority pairs (2/3) get weight 0.5.
3. **Label smoothing:** Use `label_smoothing=0.1` in DPO loss — prevents the model from becoming overconfident on ambiguous pairs.
4. **Adjudication:** For high-value or high-conflict cases, have a senior annotator or domain expert adjudicate.
5. **Separate into tiers:** Train on high-confidence pairs first, evaluate, then decide whether to include low-confidence pairs.

---

**Q: What is the "data flywheel" and how do successful products implement it?**

A: The data flywheel is a compounding improvement cycle: better model → better product → more users → more usage data → better training data → better model. Implementation in practice:

1. **Signal collection:** Log every interaction with implicit feedback signals (session length, follow-up queries, copy-paste actions, re-queries indicating unsatisfied responses).
2. **Preference pair mining:** Identify "correction pairs" — when a user asks the same question twice with different phrasing after an unsatisfying first response, both responses can be labeled (y_l = first, y_w = corrected/rephrased response that satisfied user).
3. **Quality gating:** Automated filtering → LLM judge → human spot-check (1%).
4. **Trigger-based retraining:** When high-quality new examples exceed a threshold (e.g., 5,000), automatically trigger a new training run.
5. **Measurement:** Track model quality metrics over time vs. user growth — a functioning flywheel shows both curves improving together.

---

**Q: How do you evaluate a multilingual fine-tuned model across 12 languages fairly?**

A: Fairness challenges: test set size, evaluation metric translation, cultural nuance.

Strategy:
1. **Stratified test sets:** Equal test set size per language (at least 200 examples), not proportional to training data size.
2. **Native evaluation:** Use human evaluators fluent in each target language for a subset (50 examples/language). Never use MT-translated rubrics.
3. **Language-agnostic metrics where possible:** BERTScore with multilingual BERT, semantic similarity.
4. **Per-language reporting:** Never report aggregate multilingual metrics only — high-resource languages (English, Chinese) can mask poor performance on low-resource languages (Swahili, Bengali).
5. **Cultural calibration:** Test on culturally-specific scenarios per language (e.g., date formats, units of measurement, politeness registers).

---

## System Design: End-to-End Domain-Specific LLM for a Hospital System

**Problem:** "Design a complete LLM system for a hospital that assists physicians with clinical note generation from patient consultations. Must be HIPAA-compliant, accurate, and usable by non-technical staff."

```
SYSTEM OVERVIEW:
  Input:  Recorded physician-patient consultation (audio) + patient EHR data
  Output: Draft SOAP note (Subjective, Objective, Assessment, Plan)
  Users:  500 physicians across 10 hospitals

COMPONENT 1: SPEECH-TO-TEXT
  Model: Whisper Large v3 (medical ASR fine-tuned)
  Fine-tuning data: 1,000 hours annotated medical consultations (with consent)
  Accuracy target: WER < 5% on medical terminology
  HIPAA: audio files encrypted AES-256 at rest, processed in VPC, never leave hospital network

COMPONENT 2: DATA INTEGRATION
  Sources pulled for context:
    - Patient demographics, allergies, medications (FHIR R4 API)
    - Recent lab results (last 30 days)
    - Problem list, active diagnoses
    - Prior notes (last 3 visits)
  Format: structured JSON injected into LLM context
  PHI handling: all patient data tokenized with patient ID (never stored in LLM inputs as plaintext)

COMPONENT 3: LLM PIPELINE
  Base model: Llama 3-70B (capability headroom for complex clinical reasoning)
  
  Training pipeline:
    Phase 1 - CPT (Continued Pretraining) [1 week, 8×A100]:
      Data: PubMed, clinical guidelines, medical textbooks (1B tokens)
      Goal: update medical vocabulary and knowledge representations
    
    Phase 2 - SFT [2 days]:
      Data: 20,000 (consultation_transcript, ideal_SOAP_note) pairs
      Source: de-identified notes from hospital EHR, cleaned by clinical informaticists
      Format: "[TRANSCRIPT]\n{transcript}\n\n[PATIENT_DATA]\n{patient_json}\n\n[SOAP NOTE]"
    
    Phase 3 - DPO [1 day]:
      Data: 5,000 preference pairs: (good SOAP note vs physician-corrected note)
      Goal: align output format with physician workflow preferences
    
    Phase 4 - Honesty fine-tuning:
      Add "I cannot determine X from this consultation" abstention examples
      Train to flag: missing info, contradictions with EHR, uncertainty

COMPONENT 4: HALLUCINATION MITIGATION (critical for medical)
  Pre-generation:
    - Extract all numerical values from patient data into structured fact store
    - Only allow numerical claims referencing fact store values
  
  Post-generation validation:
    - Medication check: all medications in generated note must exist in patient's EHR medication list
    - Lab value check: any mentioned lab result must match retrieved lab data (within 5%)
    - Diagnosis code check: ICD-10 codes generated must be consistent with problem list
    - NLI faithfulness: NLI(consultation_transcript, generated_note) ≥ 0.85
  
  If any check fails:
    - Replace failing claim with "[PHYSICIAN REVIEW REQUIRED: reason]"
    - Flag for mandatory physician review before signing

COMPONENT 5: PHYSICIAN WORKFLOW INTEGRATION
  UI: EHR-embedded web component (Epic/Cerner integration)
  Workflow:
    1. Physician ends consultation → note generated in background (< 30s)
    2. Draft note appears in EHR for physician review
    3. Physician can: accept, edit, or reject each section independently
    4. Physician digitally signs → note locked
    5. Edits logged for training feedback (with consent)
  
  Latency requirements:
    - Note generation: < 30 seconds (acceptable for post-consultation workflow)
    - No real-time requirements (batch generation OK)

COMPONENT 6: COMPLIANCE & AUDIT
  HIPAA compliance:
    - All PHI encrypted (AES-256 at rest, TLS 1.3 in transit)
    - De-identified for training (Safe Harbor method)
    - BAA (Business Associate Agreement) with all vendors
    - Audit log: every generation, edit, signature logged immutably
    - Retention: 7 years per HIPAA requirements
  
  FDA guidance:
    - System classified as "decision support" not "diagnostic AI" (physician always reviews)
    - Clinical validation study required: compare note accuracy vs. manual notes
    - Post-market surveillance: monthly accuracy metrics reported to compliance team
  
  Privacy:
    - On-premise deployment (no cloud for PHI) or HIPAA-compliant private cloud
    - Data never used for training without explicit physician + patient consent

ROLLOUT PLAN:
  Phase 1 (Month 1-2): Pilot with 20 physicians, 1 hospital
    - Shadow mode: generate notes but don't show to physicians
    - Measure accuracy vs. manual notes without physician awareness
  
  Phase 2 (Month 3-4): Limited deployment, 20 physicians
    - Show generated notes, track acceptance rate, time saved, edit patterns
    - Target: > 60% of notes accepted with < 2 edits
  
  Phase 3 (Month 5-6): Expand to 500 physicians
    - Continuous improvement: physician edits → retraining data
    - Monthly accuracy review by clinical team

EXPECTED OUTCOMES (based on similar deployments):
  Time saved per physician: 1-2 hours/day (documentation is 37% of physician time)
  Note completeness: +25% vs. manual notes
  Physician satisfaction: target NPS > 40
  Hallucination rate: < 0.5% (validated by clinical audit)
```

---

*Next: [QUICK_REFERENCE.md](./QUICK_REFERENCE.md)*
