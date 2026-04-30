# LLM Fine-Tuning Guide

> **A comprehensive, production-grade technical guide on fine-tuning large language models and mitigating hallucinations.** Built for practitioners — every section includes working code, trade-off analysis, and real-world context.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Modules](https://img.shields.io/badge/Modules-12-blue)]()
[![Code Examples](https://img.shields.io/badge/Code%20Examples-120%2B-green)]()
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)]()

---

## What This Guide Covers

| # | Module | Key Topics |
|---|--------|-----------|
| 01 | [Foundations](./01_foundations.md) | Pretraining vs fine-tuning, transfer learning, instruction tuning, RLHF, DPO, ORPO |
| 02 | [Data Strategy](./02_data_strategy.md) | Collection, cleaning, formatting, synthetic data, LLM-as-judge quality eval |
| 03 | [Fine-Tuning Methods](./03_finetuning_methods.md) | Full FT, LoRA, QLoRA, DoRA, adapters, prefix tuning, IA³ |
| 04 | [Implementation](./04_implementation.md) | HuggingFace + PEFT + TRL end-to-end code, debugging, hyperparameters |
| 05 | [Infrastructure](./05_infrastructure.md) | GPU selection, memory optimization, Flash Attention 2, FSDP, DeepSpeed |
| 06 | [Evaluation](./06_evaluation_benchmarking.md) | Perplexity, BLEU/ROUGE, BERTScore, LM-Eval harness, human evaluation, error analysis |
| 07 | [Hallucination Taxonomy](./07_hallucination_taxonomy.md) | Root causes, intrinsic vs extrinsic, domain-specific patterns, FactScore, calibration |
| 08 | [Hallucination Mitigation](./08_hallucination_mitigation.md) | Prompt engineering, RAG, NLI validation, fine-tuning for honesty, guardrails |
| 09 | [Advanced Mitigation](./09_advanced_mitigation.md) | Self-consistency, PRM, CoT verification, fact-checking pipelines, semantic entropy |
| 10 | [Deployment](./10_deployment.md) | vLLM, TGI, speculative decoding, monitoring, drift detection, continuous improvement |
| 11 | [Case Studies](./11_case_studies.md) | E-commerce support, medical notes, code review, financial reports, multilingual FAQ |
| 12 | [System Design & Interview Mastery](./12_system_design_and_interview_prep.md) | 5 system design walkthroughs, 40+ interview Q&A, algorithm implementations, debugging guide |

**Reference:**
- [QUICK_REFERENCE.md](./QUICK_REFERENCE.md) — All formulas, comparison tables, 30 interview Q&A, acronym table

---

## Learning Paths

### Path 1: ML Engineer (New to LLM Fine-Tuning)
**Duration: 1–2 weeks**
```
01 → 02 → 03 → 04 → 06 → QUICK_REFERENCE
```
Focus: Understand the theory, run your first QLoRA fine-tune, evaluate properly.

### Path 2: Production Engineer
**Duration: 1 week (assumes ML background)**
```
03 → 04 → 05 → 10 → 11 → QUICK_REFERENCE
```
Focus: PEFT methods, infrastructure setup, serving, monitoring in production.

### Path 3: Hallucination & Safety Engineer
**Duration: 1 week**
```
07 → 08 → 09 → 01 (alignment section) → 11 → QUICK_REFERENCE
```
Focus: Deep hallucination understanding, mitigation strategies, production validation.

### Path 4: Interview Preparation
**Duration: 3–5 days**
```
12 → QUICK_REFERENCE → 01 → 03 → 07 → 08 → 09
```
Focus: System design walkthroughs, 40+ Q&A at all levels, coding challenges, debugging patterns.

### Path 6: System Design Focus
**Duration: 2–3 days**
```
12 → 05 → 10 → 11
```
Focus: Production architecture, multi-tenant serving, data flywheel, hallucination systems.

### Path 5: Full Course (Sequential)
**Duration: 3–4 weeks**
```
01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 → 12
```

---

## Quick Start

### Prerequisites

```bash
# GPU: NVIDIA with CUDA 12.1+ recommended
# RAM: 32 GB minimum (64 GB for 13B+ models)
# Storage: 50 GB+ for model weights

# Setup environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# Verify GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
```

### 5-Minute QLoRA Fine-Tune

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer
from datasets import load_dataset
import torch

MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

# 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto")
model = prepare_model_for_kbit_training(model)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

# LoRA config
lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none", task_type="CAUSAL_LM", use_rslora=True,
)
model = get_peft_model(model, lora_config)

# Load dataset (replace with your data)
dataset = load_dataset("json", data_files="./data/train.jsonl", split="train")

# Train
trainer = SFTTrainer(
    model=model,
    args=TrainingArguments(output_dir="./output", num_train_epochs=3, per_device_train_batch_size=2,
                           gradient_accumulation_steps=4, learning_rate=2e-4, bf16=True,
                           optim="paged_adamw_32bit", gradient_checkpointing=True),
    train_dataset=dataset,
    tokenizer=tokenizer,
    peft_config=lora_config,
    dataset_text_field="text",
    max_seq_length=2048,
    packing=True,
)
trainer.train()
trainer.save_model("./adapter")
```

---

## Key Concepts at a Glance

### Fine-Tuning Method Selection

```
Budget < 16 GB GPU RAM?
  YES → QLoRA (NF4 quantized base + BF16 adapters)
  NO  ↓

Is task complex (reasoning, code, domain expertise)?
  YES → LoRA r=64 or DoRA
  NO  → LoRA r=16

Need maximum performance regardless of cost?
  YES → Full Fine-Tuning with FSDP/ZeRO-3
```

### Hallucination Mitigation Selection

```
Response grounded in documents?     → RAG + NLI faithfulness check
Mathematical reasoning required?    → Self-consistency (n=10)
Medical / legal / financial domain? → Validation pipeline + human review
General factual chat?               → Uncertainty prompting + temperature ≤ 0.3
Long-form generation?               → FLARE (active retrieval)
```

---

## Hardware Reference

| Task                     | Minimum              | Recommended           |
|--------------------------|----------------------|-----------------------|
| QLoRA 7B SFT             | 1× RTX 3090 (24GB)  | 1× A100 40GB          |
| QLoRA 13B SFT            | 1× A100 40GB         | 1× A100 80GB          |
| QLoRA 70B SFT            | 2× A100 80GB         | 4× A100 80GB          |
| Full FT 7B               | 4× A100 80GB         | 8× A100 80GB          |
| Inference 7B (BF16)      | 1× RTX 4090 (24GB)  | 1× A100 40GB          |
| Inference 70B (INT4)     | 1× A100 80GB         | 2× A100 80GB          |

---

## Repository Structure

```
LLM_Finetuning_Guide/
├── README.md                    ← You are here
├── QUICK_REFERENCE.md           ← All formulas, tables, Q&A cheat sheet
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE                      ← MIT
├── requirements.txt             ← All Python dependencies with versions
├── .gitignore
│
├── 01_foundations.md            ← Pretraining, transfer learning, RLHF, DPO
├── 02_data_strategy.md          ← Collection, cleaning, formatting, synthetic data
├── 03_finetuning_methods.md     ← Full FT, LoRA, QLoRA, DoRA, adapters
├── 04_implementation.md         ← End-to-end training code (SFT + DPO)
├── 05_infrastructure.md         ← GPU memory, Flash Attention, FSDP, DeepSpeed
├── 06_evaluation_benchmarking.md← Perplexity, BLEU, ROUGE, LM-Eval, human eval
├── 07_hallucination_taxonomy.md ← Root causes, taxonomy, measurement
├── 08_hallucination_mitigation.md ← Prompt eng, RAG, guardrails, fine-tuning
├── 09_advanced_mitigation.md    ← Self-consistency, CoT verify, FactScore, PRM
├── 10_deployment.md             ← vLLM, serving, monitoring, drift detection
├── 11_case_studies.md           ← 5 production case studies with results
│
└── .github/
    ├── PULL_REQUEST_TEMPLATE.md
    ├── ISSUE_TEMPLATE/
    │   ├── bug_report.yml
    │   └── feature_request.yml
    └── workflows/
        └── ci.yml
```

---

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](./CONTRIBUTING.md) for guidelines.

**High-priority contributions:**
- Case studies from production deployments
- New PEFT methods (VeRA, FLoRA, LoftQ)
- Non-English fine-tuning guides
- Domain-specific hallucination patterns

---

## Key Papers Referenced

| Paper | Authors | Year | Module |
|-------|---------|------|--------|
| InstructGPT | Ouyang et al. | 2022 | 01 |
| LIMA | Zhou et al. | 2023 | 01, 02 |
| LoRA | Hu et al. | 2022 | 03 |
| QLoRA | Dettmers et al. | 2023 | 03 |
| DoRA | Liu et al. | 2024 | 03 |
| DPO | Rafailov et al. | 2023 | 01, 04 |
| ORPO | Hong et al. | 2024 | 01 |
| Flash Attention 2 | Dao | 2023 | 05 |
| Self-Consistency | Wang et al. | 2022 | 09 |
| FactScore | Min et al. | 2023 | 07, 09 |
| Semantic Uncertainty | Kuhn et al. | 2023 | 09 |
| FLARE | Jiang et al. | 2023 | 09 |
| Lost in the Middle | Liu et al. | 2023 | 07 |
| Chinchilla | Hoffmann et al. | 2022 | 01 |
| Math-Shepherd | Wang et al. | 2024 | 09 |

---

## License

MIT License. See [LICENSE](./LICENSE) for details.

---

*Built with ❤️ for the ML engineering community.*
