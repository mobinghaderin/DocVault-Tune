"""LoRA and QLoRA supervised fine-tuning on CPU.

* LoRA freezes the base weights and learns a low-rank update per linear layer:
  W' = W + (alpha/r) * B @ A, with A (r x d_in) and B (d_out x r), B initialised to zero
  so training starts from the base model exactly.
* QLoRA does the same over a base model stored in 4-bit NF4. The frozen weights take about
  a quarter of the memory; gradients flow through the dequantized weights into the adapters.

The loss is computed on the answer tokens only. The prompt (system rules + ~600 tokens of
sources) is masked with -100, otherwise most of the gradient would go into predicting the
sources, which the model is given, not asked to produce.
"""

from __future__ import annotations

import json
import random
import resource
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from docvault_tune.models import cpu_model, dtype_name, pick_dtype, quant_config
from docvault_tune.schema import read_jsonl

IGNORE = -100


@dataclass(slots=True)
class TrainConfig:
    base_model: str
    data: str
    out: str
    method: str = "lora"  # lora | qlora
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    lr: float = 2e-4
    epochs: float = 1.0
    max_steps: int = -1
    batch_size: int = 1
    grad_accum: int = 8
    max_len: int = 1024
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    logging_steps: int = 5
    gradient_checkpointing: bool = False
    dtype: str = "auto"
    limit: int | None = None
    seed: int = 0


def tokenize_example(
    tok, messages: list[dict[str, str]], max_len: int
) -> dict[str, list[int]] | None:
    """input_ids and labels with the prompt masked. None if it does not fit in max_len.

    Over-long examples are dropped rather than truncated: truncating from the right would cut
    off the answer, and from the left would cut off the instructions.
    """
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template does not extend the prompt; cannot mask it")
    completion = full[len(prompt) :]
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    c_ids = tok(completion, add_special_tokens=False).input_ids
    ids = p_ids + c_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [IGNORE] * len(p_ids) + c_ids}


def collate(pad_id: int):
    def fn(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            mask[i, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}

    return fn


def count_params(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def build_model(cfg: TrainConfig):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM

    dtype = pick_dtype(cfg.dtype)
    if cfg.method == "qlora":
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            dtype=dtype,
            quantization_config=quant_config("nf4", dtype),
            device_map="cpu",
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.gradient_checkpointing
        )
    elif cfg.method == "lora":
        model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=dtype)
        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
    else:
        raise ValueError(f"unknown method {cfg.method!r}")
    lora = LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=cfg.target_modules,
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora), dtype


def train(cfg: TrainConfig) -> dict[str, Any]:
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(cfg.seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    rows = list(read_jsonl(cfg.data))
    if cfg.limit:
        rows = rows[: cfg.limit]
    examples, skipped = [], 0
    for row in rows:
        ex = tokenize_example(tok, row["messages"], cfg.max_len)
        if ex is None:
            skipped += 1
        else:
            examples.append(ex)
    random.Random(cfg.seed).shuffle(examples)
    lengths = [len(e["input_ids"]) for e in examples]
    target_tokens = sum(sum(1 for x in e["labels"] if x != IGNORE) for e in examples)

    model, dtype = build_model(cfg)
    trainable, total = count_params(model)

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        lr_scheduler_type="cosine",
        warmup_steps=cfg.warmup_ratio,  # a float in [0, 1) is a ratio of total steps
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        save_strategy="no",
        report_to=[],
        use_cpu=not torch.cuda.is_available(),
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=cfg.seed,
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=examples,
        data_collator=collate(tok.pad_token_id),
    )
    start = time.perf_counter()
    result = trainer.train()
    seconds = time.perf_counter() - start

    seen = trainer.state.global_step * cfg.batch_size * cfg.grad_accum
    if cfg.max_steps < 0:  # the last accumulation window of an epoch can be partial
        seen = min(seen, round(len(examples) * cfg.epochs))
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    losses = [h for h in trainer.state.log_history if "loss" in h]
    metrics = {
        "config": asdict(cfg),
        "dtype": dtype_name(dtype),
        "cpu": cpu_model(),
        "torch_threads": torch.get_num_threads(),
        "examples": len(examples),
        "skipped_too_long": skipped,
        "mean_tokens": sum(lengths) / max(1, len(lengths)),
        "target_tokens": target_tokens,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": 100 * trainable / total,
        "optimizer_steps": trainer.state.global_step,
        "train_seconds": seconds,
        "examples_seen": seen,
        "seconds_per_example": seconds / max(1, seen),
        "final_loss": result.training_loss,
        "loss_curve": [{"step": h["step"], "loss": h["loss"]} for h in losses],
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "adapter_mb": sum(f.stat().st_size for f in (out / "adapter").glob("*.safetensors")) / 1e6,
    }
    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
