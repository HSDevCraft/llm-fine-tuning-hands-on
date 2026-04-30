# Module 04 — Step-by-Step Implementation

## Learning Objectives

- Build a complete fine-tuning pipeline from data prep to model checkpoint
- Configure training hyperparameters correctly for SFT and DPO
- Use the TRL library's SFTTrainer and DPOTrainer
- Debug common training issues (NaN loss, OOM, slow convergence)

---

## 4.1 Environment Setup

```bash
# Create environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install core dependencies
pip install torch==2.2.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.40.0 datasets==2.18.0 tokenizers==0.19.0
pip install peft==0.10.0 trl==0.8.6 accelerate==0.29.0
pip install bitsandbytes==0.43.0
pip install wandb evaluate rouge-score

# Verify GPU setup
python -c "import torch; print(torch.cuda.get_device_properties(0))"
```

---

## 4.2 Dataset Preparation

### Loading and Preprocessing

```python
import json
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer

def load_jsonl(path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def prepare_sft_dataset(
    data_path: str,
    model_id: str,
    max_seq_length: int = 2048,
    val_split: float = 0.05,
) -> tuple[Dataset, Dataset, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # Important for causal LM training

    records = load_jsonl(data_path)
    dataset = Dataset.from_list(records)

    def format_prompt(example: dict) -> dict:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["output"]},
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    dataset = dataset.map(format_prompt, remove_columns=dataset.column_names)

    split = dataset.train_test_split(test_size=val_split, seed=42)
    return split["train"], split["test"], tokenizer
```

### Tokenization with Loss Masking

```python
def tokenize_with_loss_mask(
    example: dict,
    tokenizer: AutoTokenizer,
    max_seq_length: int,
) -> dict:
    """
    Tokenize full conversation and mask out the non-assistant portions.
    Only the assistant response contributes to the loss.
    """
    full_text = example["text"]
    tokenized = tokenizer(
        full_text,
        truncation=True,
        max_length=max_seq_length,
        padding=False,
        return_tensors=None,
    )

    input_ids = tokenized["input_ids"]
    labels = input_ids.copy()

    # Find where the assistant response starts
    # For Llama-3, assistant starts after <|start_header_id|>assistant<|end_header_id|>
    assistant_token_ids = tokenizer.encode(
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
        add_special_tokens=False,
    )

    # Mask all tokens before the last occurrence of assistant header
    last_assistant_start = -1
    for i in range(len(input_ids) - len(assistant_token_ids)):
        if input_ids[i : i + len(assistant_token_ids)] == assistant_token_ids:
            last_assistant_start = i + len(assistant_token_ids)

    if last_assistant_start > 0:
        labels[:last_assistant_start] = [-100] * last_assistant_start

    return {
        "input_ids": input_ids,
        "attention_mask": tokenized["attention_mask"],
        "labels": labels,
    }
```

---

## 4.3 QLoRA SFT Training with TRL

### Complete Training Script

```python
import os
import torch
from dataclasses import dataclass, field
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
from datasets import load_dataset
import wandb

@dataclass
class FinetuneConfig:
    model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    dataset_path: str = "./data/train.jsonl"
    output_dir: str = "./outputs/qlora-llama3-8b"
    
    # QLoRA
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    
    # LoRA
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    use_rslora: bool = True
    use_dora: bool = False
    
    # Training
    num_epochs: int = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    max_seq_length: int = 2048
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    
    # Logging
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 200
    report_to: str = "wandb"


def build_model_and_tokenizer(cfg: FinetuneConfig):
    compute_dtype = getattr(torch, cfg.bnb_4bit_compute_dtype)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="flash_attention_2",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return model, tokenizer


def build_lora_config(cfg: FinetuneConfig) -> LoraConfig:
    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=cfg.use_rslora,
        use_dora=cfg.use_dora,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )


def format_chat(example: dict, tokenizer: AutoTokenizer) -> dict:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["output"]},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return {"text": text}


def run_training(cfg: FinetuneConfig) -> None:
    wandb.init(project="llm-finetuning", name=os.path.basename(cfg.output_dir))

    model, tokenizer = build_model_and_tokenizer(cfg)
    lora_config = build_lora_config(cfg)

    raw_dataset = load_dataset("json", data_files=cfg.dataset_path, split="train")
    dataset = raw_dataset.map(
        lambda ex: format_chat(ex, tokenizer),
        remove_columns=raw_dataset.column_names,
    )
    dataset = dataset.train_test_split(test_size=0.05, seed=42)

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_ratio=cfg.warmup_ratio,
        bf16=True,
        tf32=True,
        optim="paged_adamw_32bit",         # QLoRA paged optimizer
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=cfg.logging_steps,
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=cfg.report_to,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        group_by_length=True,              # Group similar lengths → less padding
        length_column_name="length",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        tokenizer=tokenizer,
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=cfg.max_seq_length,
        packing=True,                      # Pack multiple samples per context window
    )

    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    wandb.finish()


if __name__ == "__main__":
    cfg = FinetuneConfig()
    run_training(cfg)
```

---

## 4.4 DPO Training

```python
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset
from peft import PeftModel

def run_dpo_training(
    sft_model_path: str,
    base_model_id: str,
    preference_dataset_path: str,
    output_dir: str,
    beta: float = 0.1,
) -> None:
    """
    Run DPO training on top of an SFT checkpoint.
    Dataset format: {"prompt": str, "chosen": str, "rejected": str}
    """
    compute_dtype = torch.bfloat16

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=compute_dtype, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
    tokenizer.pad_token = tokenizer.eos_token

    # Load SFT-tuned model as the policy
    model = PeftModel.from_pretrained(base_model, sft_model_path)
    model = model.merge_and_unload()  # Merge LoRA for DPO

    # Load reference model (frozen copy of SFT)
    ref_model = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=compute_dtype, device_map="auto"
    )
    ref_model = PeftModel.from_pretrained(ref_model, sft_model_path)
    ref_model = ref_model.merge_and_unload()

    # Optionally add LoRA on top for DPO
    from peft import get_peft_model
    lora_config = LoraConfig(
        r=16, lora_alpha=32, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora_config)

    dataset = load_dataset("json", data_files=preference_dataset_path, split="train")
    split = dataset.train_test_split(test_size=0.05, seed=42)

    dpo_config = DPOConfig(
        output_dir=output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        beta=beta,                      # KL penalty coefficient
        loss_type="sigmoid",            # "sigmoid" = standard DPO; "ipo" for IPO
        max_length=1024,
        max_prompt_length=512,
        bf16=True,
        optim="paged_adamw_32bit",
        warmup_ratio=0.1,
        report_to="wandb",
    )

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=dpo_config,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        tokenizer=tokenizer,
    )

    dpo_trainer.train()
    dpo_trainer.save_model(output_dir)
```

---

## 4.5 Hyperparameter Guide

### Learning Rate

```
Task                          Recommended LR
──────────────────────────────────────────────
Full fine-tuning              1e-5 to 5e-5
LoRA SFT                      1e-4 to 3e-4
QLoRA SFT                     1e-4 to 2e-4
DPO                           5e-6 to 5e-5
Continued pretraining         1e-5 to 1e-4
```

### Scheduler Selection

```python
# cosine decay (most common for SFT)
lr_scheduler_type = "cosine"
warmup_ratio = 0.05  # 5% of steps for linear warmup

# For DPO: linear or constant with warmup
lr_scheduler_type = "linear"
warmup_ratio = 0.1
```

### Batch Size and Gradient Accumulation

```
Effective batch size = per_device_batch × num_gpus × grad_accum

Rule of thumb: Effective batch 16-128 for SFT, 32-64 for DPO

Example (single A100 80GB):
  per_device_train_batch_size = 4
  gradient_accumulation_steps = 8
  Effective batch = 32  ✓
```

### Key Hyperparameter Ablation Table

| Hyperparameter         | Default    | Effect of Increasing              |
|------------------------|------------|-----------------------------------|
| `lora_r`              | 16         | More capacity; more memory/params |
| `lora_alpha`          | 32         | Stronger LoRA gradient signal     |
| `learning_rate`        | 2e-4       | Faster learning; risk of instability|
| `warmup_ratio`         | 0.05       | More stable early training        |
| `max_seq_length`       | 2048       | Captures longer context; more RAM |
| `beta` (DPO)          | 0.1        | Stronger KL constraint, safer     |
| `num_epochs`          | 3          | More fitting; risk of overfitting |

---

## 4.6 Monitoring and Debugging Training

### Metrics to Track

```python
# WandB auto-logs: train/loss, eval/loss, learning_rate, epoch
# Add custom metrics in compute_metrics callback:

import numpy as np
from transformers import EvalPrediction

def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    # Perplexity from eval loss
    # Note: SFTTrainer computes eval_loss directly
    return {}

# Track during training:
# - train/loss: should decrease smoothly
# - eval/loss: watch for divergence (overfitting)
# - train/grad_norm: spikes indicate instability
# - GPU memory: nvidia-smi or wandb system metrics
```

### Common Training Issues and Fixes

```
ISSUE: Loss is NaN from step 1
CAUSE: Numerical overflow in attention or FFN
FIX:
  1. Reduce learning rate by 10×
  2. Check for NaN in input data: assert not any(torch.isnan(batch["input_ids"]))
  3. Enable gradient clipping: max_grad_norm=1.0
  4. Use bf16 instead of fp16 (bf16 has larger range)

ISSUE: OOM (Out of Memory) error
CAUSE: Batch too large, sequence too long, activations stored
FIX:
  1. Reduce per_device_train_batch_size
  2. Increase gradient_accumulation_steps to compensate
  3. Enable gradient checkpointing (reduces activation memory)
  4. Reduce max_seq_length
  5. Use packing=True to reduce wasted padding

ISSUE: Eval loss diverges after epoch 1
CAUSE: Overfitting on small dataset
FIX:
  1. Add lora_dropout=0.05 to 0.1
  2. Reduce num_epochs
  3. Add more data or use data augmentation
  4. Increase weight_decay=0.01

ISSUE: Loss plateaus immediately
CAUSE: Learning rate too low, or wrong LoRA modules
FIX:
  1. Increase learning rate 5-10×
  2. Verify target_modules are correct for the model architecture
  3. Print trainable parameters: model.print_trainable_parameters()
  4. Check that labels are not all -100 (loss mask issue)
```

### Gradient Flow Debugging

```python
def check_gradient_flow(model) -> None:
    """Print gradient statistics for all trainable parameters."""
    print("\n=== Gradient Flow ===")
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grad = param.grad
            print(
                f"{name}: "
                f"mean={grad.abs().mean():.2e}, "
                f"max={grad.abs().max():.2e}, "
                f"has_nan={grad.isnan().any()}"
            )
        elif param.requires_grad:
            print(f"{name}: NO GRADIENT (check loss mask!)")

# Hook into training loop:
# trainer.add_callback(GradientFlowCallback())
```

---

## 4.7 Saving and Loading

### Save the Adapter

```python
# During training (SFTTrainer does this automatically)
trainer.save_model("./adapter_output")

# Manually
model.save_pretrained("./adapter_output")
tokenizer.save_pretrained("./adapter_output")
```

### Merge and Export

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def merge_and_export(
    base_model_id: str,
    adapter_path: str,
    output_path: str,
    push_to_hub: bool = False,
    hub_repo_id: str = "",
) -> None:
    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",  # CPU merge is safer and uses less VRAM
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)

    print("Loading adapter and merging...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    merged = model.merge_and_unload()

    print(f"Saving merged model to {output_path}...")
    merged.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)

    if push_to_hub and hub_repo_id:
        merged.push_to_hub(hub_repo_id, use_auth_token=True)
        tokenizer.push_to_hub(hub_repo_id, use_auth_token=True)
        print(f"Pushed to HuggingFace Hub: {hub_repo_id}")
```

---

## 4.8 Inference After Fine-Tuning

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

def load_finetuned_model(model_path: str) -> tuple:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    return model, tokenizer

def generate_response(
    model,
    tokenizer,
    instruction: str,
    system_prompt: str = "You are a helpful assistant.",
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction},
    ]
    input_ids = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )

    new_tokens = outputs[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


# Usage
model, tokenizer = load_finetuned_model("./merged_model")
response = generate_response(
    model, tokenizer,
    instruction="Explain the difference between LoRA and QLoRA.",
)
print(response)
```

---

## 4.9 Practical Tips

- **Always run a 100-step smoke test** before committing to a full training run — verify loss decreases, no NaNs
- **Use `group_by_length=True`** to reduce padding waste by ~20–30% throughput improvement
- **Use `packing=True`** to pack multiple short samples in one context window — major speedup for short-answer datasets
- **Set `optim="paged_adamw_32bit"`** for QLoRA to enable paged optimizer (prevents OOM on long sequences)
- **Log GPU utilization** — if < 80%, you are bottlenecked by CPU data loading; increase `dataloader_num_workers`
- **Save checkpoints every epoch** at minimum; best model checkpoint by eval_loss

---

*Next: [05 — Infrastructure](./05_infrastructure.md)*
