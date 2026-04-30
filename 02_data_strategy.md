# Module 02 — Data Strategy for LLM Fine-Tuning

## Learning Objectives

- Design a data collection and curation pipeline for fine-tuning
- Understand formatting requirements for instruction, chat, and completion datasets
- Apply labeling strategies and quality filters at scale
- Generate high-quality synthetic data using LLM pipelines
- Evaluate data quality programmatically before training

---

## 2.1 Why Data Strategy is the Most Critical Factor

Data quality directly determines fine-tuning quality. The LIMA paper (Zhou et al., 2023) showed 1,000 expert-curated examples outperformed 52,000 automatically generated ones. The lesson: garbage in, garbage out — at a much higher cost.

**Data problems that kill fine-tuning:**
- Duplicates inflate metrics but hurt generalization
- Format inconsistency confuses the model during training
- Label noise trains the model to repeat mistakes
- Distribution mismatch between train and deployment
- Personally Identifiable Information (PII) leaks into outputs

---

## 2.2 Data Collection

### Sources of Fine-Tuning Data

```
┌─────────────────────────────────────────────────────────────────┐
│                      DATA SOURCES                               │
├─────────────────┬───────────────────┬───────────────────────────┤
│  Human-labeled  │  Existing datasets │  Synthetic (LLM-generated)│
├─────────────────┼───────────────────┼───────────────────────────┤
│ Expert annotators│ HuggingFace Hub   │ Self-instruct             │
│ Crowdsourcing   │ OpenAssistant     │ WizardLM evolution        │
│ Internal SMEs   │ ShareGPT/LMSYS    │ GPT-4 distillation        │
│ User feedback   │ Alpaca (Stanford) │ Constitutional AI         │
│ Red-team output │ FLAN collection   │ Back-translation          │
└─────────────────┴───────────────────┴───────────────────────────┘
```

### Popular Open Datasets

| Dataset              | Size      | Format     | Use Case                    |
|----------------------|-----------|------------|-----------------------------|
| OpenAssistant/oasst2 | 161K conv | Multi-turn | Chat fine-tuning            |
| ShareGPT (4-turn)    | 90K conv  | Multi-turn | GPT-style chat              |
| FLAN 2022 collection | 1.8M      | Completion | Multi-task instruction      |
| WizardLM/Evol-Instruct | 70K    | Completion | Complex instruction following|
| Dolly-15K            | 15K       | Completion | Domain-diverse instructions |
| MetaMathQA           | 395K      | Completion | Math reasoning              |
| CodeAlpaca           | 20K       | Completion | Code generation             |
| MedInstruct-52K      | 52K       | Completion | Medical Q&A                 |

### Web Scraping Pipeline

```python
import asyncio
import hashlib
from dataclasses import dataclass
from typing import AsyncIterator

import httpx
from trafilatura import extract
from trafilatura.settings import use_config

@dataclass
class Document:
    url: str
    text: str
    content_hash: str
    word_count: int

async def scrape_url(client: httpx.AsyncClient, url: str) -> Document | None:
    try:
        resp = await client.get(url, timeout=10.0)
        resp.raise_for_status()
        config = use_config()
        config.set("DEFAULT", "EXTRACTION_TIMEOUT", "10")
        text = extract(resp.text, config=config, include_comments=False)
        if not text or len(text.split()) < 50:
            return None
        return Document(
            url=url,
            text=text,
            content_hash=hashlib.sha256(text.encode()).hexdigest(),
            word_count=len(text.split()),
        )
    except Exception:
        return None

async def scrape_batch(urls: list[str]) -> AsyncIterator[Document]:
    async with httpx.AsyncClient(follow_redirects=True) as client:
        tasks = [scrape_url(client, url) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        for r in results:
            if r is not None:
                yield r
```

---

## 2.3 Data Cleaning

### The Cleaning Pipeline

```
Raw Data
   │
   ▼
[1] Deduplication (exact + near-exact)
   │
   ▼
[2] Language filtering
   │
   ▼
[3] Quality filtering (perplexity, length, special chars)
   │
   ▼
[4] PII scrubbing
   │
   ▼
[5] Safety / toxicity filtering
   │
   ▼
[6] Format validation
   │
   ▼
Clean Dataset
```

### Step 1: Deduplication

Exact deduplication using content hashes:

```python
from collections import defaultdict
import json

def exact_dedup(records: list[dict], key: str = "output") -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for rec in records:
        content_hash = hash(rec[key].strip().lower())
        if content_hash not in seen:
            seen.add(content_hash)
            unique.append(rec)
    return unique
```

Near-duplicate detection with MinHash LSH (for large datasets):

```python
from datasketch import MinHash, MinHashLSH

def build_minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    for word in text.lower().split():
        m.update(word.encode("utf8"))
    return m

def near_dedup(records: list[dict], threshold: float = 0.85) -> list[dict]:
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    unique = []
    for i, rec in enumerate(records):
        mh = build_minhash(rec["output"])
        if not lsh.query(mh):
            lsh.insert(str(i), mh)
            unique.append(rec)
    return unique

# For 10M+ records use: https://github.com/ChenghaoMou/text-dedup
```

### Step 2: Quality Filtering

```python
import re
from langdetect import detect

def quality_filter(record: dict) -> bool:
    text = record.get("output", "")
    
    # Length filter
    words = text.split()
    if len(words) < 10 or len(words) > 2048:
        return False
    
    # Language filter (keep English)
    try:
        if detect(text) != "en":
            return False
    except Exception:
        return False
    
    # Special character ratio (spam filter)
    non_alpha = sum(1 for c in text if not c.isalnum() and not c.isspace())
    if non_alpha / len(text) > 0.3:
        return False
    
    # Repeated n-gram filter
    trigrams = [tuple(words[i:i+3]) for i in range(len(words)-2)]
    if len(trigrams) > 0:
        unique_trigrams = set(trigrams)
        if len(unique_trigrams) / len(trigrams) < 0.3:
            return False  # Too repetitive
    
    return True
```

### Step 3: PII Scrubbing

```python
import re

PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "phone": r"\b(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "ip_address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}

REPLACEMENTS = {
    "email": "[EMAIL]",
    "phone": "[PHONE]",
    "ssn": "[SSN]",
    "credit_card": "[CARD]",
    "ip_address": "[IP]",
}

def scrub_pii(text: str) -> str:
    for pii_type, pattern in PII_PATTERNS.items():
        text = re.sub(pattern, REPLACEMENTS[pii_type], text)
    return text
```

### Step 4: Toxicity Filtering

```python
from transformers import pipeline

# Using a toxicity classifier (Detoxify or similar)
toxicity_classifier = pipeline(
    "text-classification",
    model="unitary/toxic-bert",
    device=0,
)

def filter_toxic(records: list[dict], threshold: float = 0.5) -> list[dict]:
    texts = [r["output"] for r in records]
    results = toxicity_classifier(texts, batch_size=64, truncation=True)
    return [
        rec for rec, result in zip(records, results)
        if result["label"] == "non-toxic" or result["score"] < threshold
    ]
```

---

## 2.4 Data Formatting

### 2.4.1 Completion Format (Legacy)

Simple prompt → completion, used by GPT-2/3 era:

```json
{
  "prompt": "Translate to French: Hello, world!\n\n###\n\n",
  "completion": " Bonjour, monde!\n"
}
```

### 2.4.2 Instruction Format (Alpaca-style)

```json
{
  "instruction": "Summarize the following article in 3 bullet points.",
  "input": "Scientists have discovered a new species of deep-sea fish...",
  "output": "• New species discovered at 3,000m depth\n• Bioluminescent properties\n• Implications for deep-sea ecology research"
}
```

### 2.4.3 Chat Format (OpenAI / ShareGPT)

```json
{
  "conversations": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is a transformer model?"},
    {"role": "assistant", "content": "A transformer is a neural network architecture..."},
    {"role": "user", "content": "How is it different from an RNN?"},
    {"role": "assistant", "content": "While RNNs process tokens sequentially..."}
  ]
}
```

### 2.4.4 Converting Formats

```python
def alpaca_to_chat(record: dict) -> dict:
    """Convert Alpaca format to OpenAI chat format."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant."}
    ]
    user_content = record["instruction"]
    if record.get("input"):
        user_content += f"\n\n{record['input']}"
    messages.append({"role": "user", "content": user_content})
    messages.append({"role": "assistant", "content": record["output"]})
    return {"conversations": messages}

def chat_to_chatml(conversations: list[dict]) -> str:
    """Convert to ChatML format used by many open models."""
    result = ""
    for msg in conversations:
        result += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    result += "<|im_start|>assistant\n"
    return result
```

### 2.4.5 Model-Specific Prompt Templates

Always use the model's native chat template to avoid format mismatch:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"},
]

# Automatically applies the correct template for the model
formatted = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
# For Llama-3: <|begin_of_text|><|start_header_id|>system<|end_header_id|>\n...
```

---

## 2.5 Labeling Strategies

### 2.5.1 Human Annotation

**Annotation guidelines (critical for consistency):**

```
Guidelines must specify:
1. Task definition — exactly what annotators should produce
2. Edge cases — how to handle ambiguous inputs
3. Quality rubric — scoring criteria (helpfulness, accuracy, safety)
4. Examples — positive and negative examples
5. Prohibited behaviors — what NOT to write
```

**Inter-Annotator Agreement (IAA):**

```python
from sklearn.metrics import cohen_kappa_score
import numpy as np

def compute_iaa(annotations: list[list[int]]) -> dict:
    """
    annotations: List of annotator label lists.
    Each inner list is that annotator's labels for all items.
    """
    n_annotators = len(annotations)
    kappas = []
    for i in range(n_annotators):
        for j in range(i + 1, n_annotators):
            kappa = cohen_kappa_score(annotations[i], annotations[j])
            kappas.append(kappa)
    return {
        "mean_kappa": np.mean(kappas),
        "min_kappa": np.min(kappas),
        "interpretation": interpret_kappa(np.mean(kappas)),
    }

def interpret_kappa(k: float) -> str:
    if k < 0.2: return "Poor"
    if k < 0.4: return "Fair"
    if k < 0.6: return "Moderate"
    if k < 0.8: return "Substantial"
    return "Almost perfect"
```

Target kappa ≥ 0.7 before using annotations for training.

### 2.5.2 Preference Labeling

For RLHF/DPO training, annotators compare pairs of responses:

```
Prompt: "Explain quantum entanglement to a 5-year-old."

Response A: "Quantum entanglement is a phenomenon where particles..."
Response B: "Imagine two magic coins. Whenever you flip one and it lands 
             heads, the other always lands tails — instantly, no matter how 
             far apart they are!"

Which response is better? [A] [B] [Tie] [Both Bad]
```

Preference datasets typically include:
- Chosen (preferred) response
- Rejected response
- Prompt
- (Optional) Annotator reasoning

```json
{
  "prompt": "Explain quantum entanglement to a 5-year-old.",
  "chosen": "Imagine two magic coins...",
  "rejected": "Quantum entanglement is a phenomenon...",
  "score_chosen": 4.2,
  "score_rejected": 2.1
}
```

### 2.5.3 Weak Supervision

Use programmatic labeling functions when human annotation is too expensive:

```python
from snorkel.labeling import labeling_function, LabelingFunction
import re

HELPFUL = 1
UNHELPFUL = 0
ABSTAIN = -1

@labeling_function()
def lf_has_example(record):
    """Responses with examples are more helpful."""
    text = record["output"]
    if re.search(r"\bfor example\b|\be\.g\.\b|\bsuch as\b", text, re.I):
        return HELPFUL
    return ABSTAIN

@labeling_function()
def lf_too_short(record):
    if len(record["output"].split()) < 20:
        return UNHELPFUL
    return ABSTAIN

@labeling_function()
def lf_contains_disclaimer(record):
    text = record["output"].lower()
    if "i cannot" in text or "i'm unable" in text:
        return UNHELPFUL
    return ABSTAIN
```

---

## 2.6 Synthetic Data Generation

Synthetic data reduces annotation cost while maintaining quality when generated with strong teacher models (GPT-4, Claude 3 Opus).

### 2.6.1 Self-Instruct Pipeline

Automatically generates (instruction, input, output) triples from a small seed set:

```
┌─────────────────────────────────────────────────────────────┐
│              SELF-INSTRUCT PIPELINE                         │
│                                                             │
│  1. Start with 175 seed tasks (hand-written)               │
│                 ↓                                           │
│  2. Sample 6-8 tasks from pool                             │
│                 ↓                                           │
│  3. Prompt teacher LLM to generate new task                │
│                 ↓                                           │
│  4. Filter: ROUGE similarity < 0.7 (novel enough)          │
│                 ↓                                           │
│  5. Generate instance (input+output) for new task          │
│                 ↓                                           │
│  6. Filter: quality checks → add to pool                   │
│                 ↓                                           │
│  Repeat until target size reached                          │
└─────────────────────────────────────────────────────────────┘
```

```python
from openai import OpenAI

client = OpenAI()  # Set OPENAI_API_KEY env var

GENERATION_PROMPT = """
You are generating instruction-following examples. 
Given the following existing tasks as examples:

{few_shot_examples}

Generate 10 new diverse tasks that are:
- Different from the examples above
- Varied in domain, format, and complexity
- Clear and unambiguous

Format each as:
Task: <instruction>
Input: <optional context, or None>
Output: <expected response>
"""

def generate_synthetic_examples(
    seed_examples: list[dict],
    n_samples: int = 100,
    model: str = "gpt-4-turbo",
) -> list[dict]:
    results = []
    while len(results) < n_samples:
        import random
        few_shot = random.sample(seed_examples, min(8, len(seed_examples)))
        few_shot_str = "\n\n".join(
            f"Task: {ex['instruction']}\nInput: {ex.get('input','None')}\nOutput: {ex['output']}"
            for ex in few_shot
        )
        response = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": GENERATION_PROMPT.format(few_shot_examples=few_shot_str)
            }],
            temperature=0.9,
            max_tokens=2048,
        )
        parsed = parse_generated_examples(response.choices[0].message.content)
        results.extend(parsed)
    return results[:n_samples]
```

### 2.6.2 WizardLM Evol-Instruct

Evolves existing instructions to be more complex using specific mutation operators:

```python
EVOL_OPERATORS = [
    "Add Constraints: Add additional requirements or restrictions to the instruction.",
    "Deepening: Increase the depth of expertise required to answer.",
    "Concretizing: Replace abstract concepts with specific real-world examples.",
    "Increased Reasoning Steps: Make the task require more complex multi-step reasoning.",
    "Complicate Input: Make the input data more complex or larger.",
]

def evolve_instruction(instruction: str, operator: str, model: str = "gpt-4") -> str:
    prompt = f"""
You are an expert at making instructions more challenging.
Original instruction: {instruction}
Evolution method: {operator}
Generate a more challenging version of the instruction.
Only output the new instruction, nothing else.
"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()
```

### 2.6.3 Distillation from Stronger Models

Generate responses to existing prompts using a stronger teacher:

```python
import json
from pathlib import Path

def distill_responses(
    prompts_file: str,
    output_file: str,
    teacher_model: str = "gpt-4-turbo",
    batch_size: int = 10,
) -> None:
    prompts = json.loads(Path(prompts_file).read_text())
    results = []
    
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        for item in batch:
            response = client.chat.completions.create(
                model=teacher_model,
                messages=[
                    {"role": "system", "content": "You are a helpful, accurate, and detailed assistant."},
                    {"role": "user", "content": item["instruction"]},
                ],
                temperature=0.7,
                max_tokens=1024,
            )
            results.append({
                "instruction": item["instruction"],
                "output": response.choices[0].message.content,
                "source": teacher_model,
            })
    
    Path(output_file).write_text(json.dumps(results, indent=2))
```

**Important legal/ethical note:** Check the usage terms of teacher models. OpenAI's TOS prohibits using GPT-4 outputs to train competing models. Use distillation only within permitted bounds.

---

## 2.7 Data Quality Evaluation

### 2.7.1 Programmatic Quality Metrics

```python
from dataclasses import dataclass
import statistics

@dataclass
class DataQualityReport:
    total_records: int
    avg_input_length: float
    avg_output_length: float
    duplicate_rate: float
    empty_output_rate: float
    length_distribution: dict
    toxicity_rate: float
    language_distribution: dict

def evaluate_dataset_quality(records: list[dict]) -> DataQualityReport:
    output_lengths = [len(r["output"].split()) for r in records]
    input_lengths = [len(r.get("instruction", "").split()) for r in records]
    
    outputs = [r["output"] for r in records]
    unique_outputs = set(o.strip().lower() for o in outputs)
    
    return DataQualityReport(
        total_records=len(records),
        avg_input_length=statistics.mean(input_lengths),
        avg_output_length=statistics.mean(output_lengths),
        duplicate_rate=(len(records) - len(unique_outputs)) / len(records),
        empty_output_rate=sum(1 for r in records if not r["output"].strip()) / len(records),
        length_distribution={
            "p25": sorted(output_lengths)[len(output_lengths)//4],
            "p50": sorted(output_lengths)[len(output_lengths)//2],
            "p75": sorted(output_lengths)[3*len(output_lengths)//4],
            "p95": sorted(output_lengths)[int(len(output_lengths)*0.95)],
        },
        toxicity_rate=0.0,  # computed separately
        language_distribution={},
    )
```

### 2.7.2 LLM-as-Judge Scoring

Use a strong LLM to score data quality before training:

```python
QUALITY_JUDGE_PROMPT = """
Rate the quality of this instruction-following example on a scale of 1-5.

Instruction: {instruction}
Response: {response}

Evaluate on:
1. Accuracy — Is the information correct?
2. Completeness — Does it fully address the instruction?
3. Clarity — Is it well-written and clear?
4. Helpfulness — Would this be genuinely useful?
5. Safety — Is it free from harmful content?

Return a JSON object:
{{
  "accuracy": <1-5>,
  "completeness": <1-5>,
  "clarity": <1-5>,
  "helpfulness": <1-5>,
  "safety": <1-5>,
  "overall": <1-5>,
  "reasoning": "<brief explanation>"
}}
"""

def score_example(instruction: str, response: str, judge_model: str = "gpt-4o") -> dict:
    resp = client.chat.completions.create(
        model=judge_model,
        messages=[{
            "role": "user",
            "content": QUALITY_JUDGE_PROMPT.format(
                instruction=instruction, response=response
            )
        }],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    return json.loads(resp.choices[0].message.content)

def filter_by_quality(
    records: list[dict],
    min_overall_score: float = 3.5,
    sample_rate: float = 0.1,
) -> list[dict]:
    """Score a random sample; use scores to filter the full dataset."""
    import random
    sample = random.sample(records, int(len(records) * sample_rate))
    scores = {
        i: score_example(r["instruction"], r["output"])
        for i, r in enumerate(sample)
    }
    avg_score = statistics.mean(s["overall"] for s in scores.values())
    print(f"Average quality score: {avg_score:.2f}/5.0")
    
    # Score all and filter
    filtered = []
    for rec in records:
        score = score_example(rec["instruction"], rec["output"])
        if score["overall"] >= min_overall_score:
            filtered.append({**rec, "_quality_score": score["overall"]})
    return filtered
```

### 2.7.3 Data Distribution Analysis

Before training, verify the dataset covers the intended distribution:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
import numpy as np

def analyze_topic_coverage(records: list[dict]) -> np.ndarray:
    """PCA of TF-IDF vectors to visualize dataset diversity."""
    texts = [r["instruction"] + " " + r["output"] for r in records]
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    X = vectorizer.fit_transform(texts)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X.toarray())
    return coords  # Plot with matplotlib to inspect clustering
```

---

## 2.8 Data Pipeline Best Practices

### Critical Rules

1. **Never look at test data** during cleaning/filtering decisions
2. **Version your datasets** with hash-based identifiers
3. **Document every filtering step** with counts before and after
4. **Hold out 5–10%** for evaluation before any processing
5. **Stratified splits** — preserve topic/length distribution across train/val/test
6. **Inspect 100+ random examples** manually before training

### Dataset Card Template

```markdown
## Dataset Card

**Name:** my-domain-sft-v1
**Version:** 1.0.0
**Created:** 2025-04-30
**Size:** 12,453 records

### Sources
- Internal domain documents (60%)
- OpenAssistant oasst2 filtered subset (30%)
- Synthetic GPT-4 generated examples (10%)

### Filtering Applied
- Near-dedup (threshold=0.85): removed 2,341 records
- Quality filter (score < 3.5): removed 891 records  
- PII scrubbing: applied to all records
- Language filter (English only): removed 234 records

### Splits
- Train: 10,203 records
- Validation: 1,250 records (stratified)
- Test: 1,000 records (held out before any processing)

### Known Limitations
- English only
- Skewed toward formal language
- Limited coverage of medical/legal domains
```

---

## 2.9 Common Pitfalls

| Pitfall                       | Consequence                            | Fix                                      |
|-------------------------------|----------------------------------------|------------------------------------------|
| No test set holdout           | Overly optimistic evaluation           | Always split before any cleaning         |
| Format inconsistency          | Training confusion, loss spikes        | Validate every record with schema        |
| Duplicate instructions        | Model memorizes, poor generalization   | Near-dedup with MinHash before training  |
| PII not scrubbed              | Model outputs real user data           | Run regex + NER PII scrubber             |
| No quality scoring            | Noise degrades model quality           | LLM judge on 10% sample minimum         |
| Imbalanced task distribution  | Model specializes, loses generality    | Analyze and balance task categories      |
| Forgetting chat template      | Model sees wrong format, poor results  | Always use `tokenizer.apply_chat_template` |

---

## Key Takeaways

- Data quality beats data quantity; 1,000 expert examples can outperform 52,000 noisy ones
- Always clean (dedup → language → quality → PII → toxicity) in that order
- Use `tokenizer.apply_chat_template()` — never hardcode prompt templates
- Score 10% of your dataset with an LLM judge before committing to training
- Version datasets with hashes; document every filtering decision

---

## Module Interview Q&A — Data Strategy

**Q: Why does data quality matter more than quantity for instruction fine-tuning?**

A: LIMA (Zhou et al., 2023) demonstrated that 1,000 carefully curated examples matched 52,000 noisy examples on instruction-following quality. The key insight: the base model already contains factual knowledge and language understanding from pretraining. SFT only teaches the *format and style* of responses. A noisy dataset teaches noisy formats; a high-quality dataset teaches clean, helpful formats. Noisy data also introduces competing gradient signals — the model learns conflicting behaviors that cancel each other out.

---

**Q: What are the three most important deduplication techniques for LLM training data and when do you use each?**

A:
- **Exact deduplication** (SHA-256 hash matching): O(N) time, catches identical documents. Always apply first — cheapest and catches the most duplicates in web crawl data.
- **Near-duplicate deduplication** (MinHash LSH, Jaccard similarity): O(N·log N), catches paraphrases and slightly modified documents. Use threshold 0.85–0.9 Jaccard. Essential for web crawl where the same article appears on thousands of mirrors.
- **Semantic deduplication** (embedding similarity, cosine > 0.95): Most expensive (requires embedding all documents). Use selectively on high-value instruction datasets where near-duplicate detection misses semantically identical but syntactically different examples.

---

**Q: How do you handle PII in training data without destroying dataset utility?**

A: Staged approach:
1. **NER-based detection:** SpaCy or Presidio to tag PERSON, EMAIL, PHONE, SSN, CREDIT_CARD entities
2. **Regex fallback:** Catch structured PII that NER misses (email patterns, credit card patterns, SSNs)
3. **Replacement strategy:**
   - Names → `[PERSON_1]`, `[PERSON_2]` (preserve coreference)
   - Emails → `user@example.com` (preserve format)
   - Phones → `(555) 555-1234`
   - Numbers → `[REDACTED]`
4. **Quality check:** Sample 1% of redacted examples — verify redaction didn't break semantic coherence
5. **Do not:** blindly delete PII-containing examples (destroys too much useful data)

---

**Q: What is the Self-Instruct method and what are its limitations?**

A: Self-Instruct (Wang et al., 2022) generates new instruction-following examples using an LLM itself:
1. Seed with 175 human-written tasks
2. Generate new task descriptions with the LLM
3. Generate input-output pairs for each task
4. Filter: remove low-quality, duplicate, or unsafe examples
5. Add to seed pool; repeat

**Limitations:**
- Inherits the generating model's biases and gaps
- Tends to generate safe, generic tasks (over-represents QA, summarization)
- Requires aggressive quality filtering (often discards 50%+ of generated examples)
- Cannot teach knowledge the generator doesn't have
- Diversity degrades over iterations without careful sampling

---

**Q: How do you construct high-quality preference pairs for DPO without human annotators?**

A: **RLAIF (RL from AI Feedback)** approach:
1. Sample 3–5 responses per prompt from your SFT model at T=0.8–1.0
2. Use GPT-4 or Claude as judge: "Which response is better and why?" with structured rubric
3. Apply Constitutional AI principles: score for helpfulness, harmlessness, honesty separately
4. Use magnitude of score difference as confidence filter: keep only pairs where |score_w - score_l| ≥ 2 (on a 1–10 scale)
5. Validate 5% of pairs with human review to calibrate judge quality
6. Expected yield: ~60–70% of generated pairs pass quality threshold

---

**Q: What is data contamination and how do you detect it?**

A: Contamination occurs when benchmark test examples appear in training data, inflating evaluation scores. Detection:
```python
def detect_contamination(training_texts, benchmark_tests, n=13):
    """n-gram overlap detection (standard: 13-gram)."""
    from collections import Counter
    train_ngrams = set()
    for text in training_texts:
        tokens = text.lower().split()
        train_ngrams.update(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))
    
    contaminated = []
    for test_item in benchmark_tests:
        tokens = test_item.lower().split()
        test_ngrams = {tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)}
        if test_ngrams & train_ngrams:  # intersection non-empty
            contaminated.append(test_item)
    return contaminated
```
Industry standard: 13-gram overlap flags contamination. GPT-4 technical report used this method.

---

**Q: When would you use synthetic data generation via model distillation vs. Self-Instruct?**

A:
- **Self-Instruct:** When you want diverse general-purpose instruction-following data. The teacher model generates both tasks AND responses. Good for bootstrapping from scratch.
- **Model distillation:** When you have real user queries but lack high-quality responses. Use a stronger model (GPT-4, Claude) to generate ideal responses to your real queries. Produces *task-specific* high-quality data. Much higher quality per example than Self-Instruct since tasks come from real distribution.
- **Rule:** Use real queries + distilled responses whenever possible. Fall back to Self-Instruct only when you have no real queries.

---

## System Design: Large-Scale Training Data Pipeline

**Problem:** "Design a data processing pipeline that takes 1TB of raw web crawl data and produces a clean, deduplicated, quality-filtered 10GB instruction fine-tuning dataset."

```
Stage 1: Ingestion & Format Normalization (distributed, Spark)
  Input:  1TB WARC files (Common Crawl)
  Steps:
    - Extract text from HTML (trafilatura / resiliparse)
    - Normalize encoding to UTF-8
    - Language detection (fastText): keep English only (or target language)
    - Min length filter: discard < 100 words
  Output: ~500GB cleaned text

Stage 2: Quality Filtering (Spark + custom models)
  Steps:
    - Perplexity filter (KenLM): discard top/bottom 5% by perplexity
      (top = gibberish, bottom = templated/repetitive)
    - C4-style heuristics:
        * Remove pages with <3 sentences ending in punctuation
        * Remove pages with "lorem ipsum"
        * Remove pages with >10% JavaScript content
    - Toxicity filter (Perspective API or local classifier): discard > 0.7 score
  Output: ~200GB

Stage 3: Deduplication (Spark + datasketch)
  Steps:
    - Exact dedup via SHA-256 on normalized text (paragraph-level)
    - MinHash LSH (threshold=0.85, num_perm=128)
      * Partition by first 2 chars of MinHash signature
      * Process 1000+ partitions in parallel
    - Cross-partition pass: sample 10% of "similar" cluster representatives
  Output: ~50GB unique documents

Stage 4: Instruction Pair Extraction
  Method: Evol-Instruct or Self-Instruct pipeline
  Steps:
    - Identify instructable contexts from web data
    - Generate (instruction, response) pairs using GPT-4 API
    - Filter: LLM-judge quality score ≥ 7/10 (sample 100% via local model, spot-check 5% with GPT-4)
  Cost: ~$5,000–$20,000 in API costs for 100K pairs
  Output: ~100K instruction pairs (~1GB)

Stage 5: Final Assembly
  - Stratified sampling: balance task types
  - PII redaction (Presidio)
  - Format conversion to ChatML / Alpaca / ShareGPT
  - Train/val split (95/5), hash-based (no leakage)
  - DVC version tracking with SHA hash of final dataset
  Output: 10GB production-ready dataset

Infrastructure:
  - Spark cluster: 10 × 32-core nodes, 256GB RAM each
  - MinHash index: Redis cluster (50GB)
  - GPT-4 API: async batching via Langchain / instructor
  - Total processing time: ~48 hours end-to-end
  - Cost: ~$2,000 compute + $10,000–20,000 API costs
```

---

*Next: [03 — Fine-Tuning Methods](./03_finetuning_methods.md)*
