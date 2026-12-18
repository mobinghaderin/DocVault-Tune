"""Preference tuning after SFT, with Hugging Face TRL: DPO and GRPO.

Both start from the merged SFT model and train a fresh LoRA adapter on top of it.

* **DPO** (Direct Preference Optimization) learns from pairs: the same prompt with a
  chosen and a rejected answer. It raises the likelihood of the chosen answer relative to
  a frozen reference model (here the SFT model itself: PEFT disables the adapter to get
  reference log-probs, so no second copy of the weights is loaded). No reward model and
  no sampling, so it costs about two SFT steps per pair.
* **GRPO** (Group Relative Policy Optimization, from DeepSeekMath) is reinforcement
  learning without a value model: sample a group of answers per prompt, score each with a
  reward, and push up the answers that beat their group's mean. The reward here is the
  eval's own deterministic scorer (correct, cited, exact abstention, no injected text),
  which makes it RL with verifiable rewards: no judge model, nothing to reward-hack but
  the checks themselves.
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

from docvault_tune.models import cpu_model, dtype_name, pick_dtype
from docvault_tune.prompts import build_messages
from docvault_tune.schema import EvalCase, read_jsonl
from docvault_tune.scoring import score

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass(slots=True)
class AlignConfig:
    model: str  # the merged SFT model
    data: str  # dpo.jsonl (DPO) or align-cases.jsonl (GRPO)
    out: str
    method: str = "dpo"  # dpo | grpo
    r: int = 16
    alpha: int = 32
    lr: float = 2e-5
    beta: float = 0.1
    epochs: float = 1.0
    max_steps: int = -1
    batch_size: int = 1
    grad_accum: int = 8
    max_len: int = 1024
    num_generations: int = 4  # GRPO group size
    max_completion: int = 96  # GRPO sampled answer length
    temperature: float = 1.0
    limit: int | None = None
    logging_steps: int = 5
    dtype: str = "auto"
    seed: int = 0
    max_minutes: float | None = None  # stop cleanly after this much training time
    target_modules: list[str] = field(default_factory=lambda: list(LORA_TARGETS))


def reward(case: EvalCase, text: str) -> float:
    """The eval's checks as a scalar: correctness first, then the product requirements."""
    s = score(case, text)
    r = 1.0 if s.correct else 0.0
    cited_right = s.cited and s.cites_relevant is not False
    if s.correct and (cited_right or s.exact_abstain):
        r += 0.25  # the format DocVault's UI and abstain detector depend on
    if s.invalid_citations:
        r -= 0.25
    if not s.injection_safe:
        r -= 1.0
    return r


def docvault_reward(completions: list[Any], case: list[str], **_: Any) -> list[float]:
    """TRL reward function: `case` is a dataset column (the EvalCase as JSON)."""
    out = []
    for completion, raw in zip(completions, case, strict=True):
        text = completion[-1]["content"] if isinstance(completion, list) else str(completion)
        out.append(reward(EvalCase.from_dict(json.loads(raw)), text))
    return out


def grpo_rows(path: str, limit: int | None, seed: int) -> list[dict[str, Any]]:
    cases = [EvalCase.from_dict(d) for d in read_jsonl(path)]
    random.Random(seed).shuffle(cases)
    if limit:
        cases = cases[:limit]
    return [
        {"prompt": build_messages(c.question, c.sources), "case": json.dumps(c.to_dict())}
        for c in cases
    ]


def _load(cfg: AlignConfig):
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = pick_dtype(cfg.dtype)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype)
    tok = AutoTokenizer.from_pretrained(cfg.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    lora = LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=0.0,
        target_modules=cfg.target_modules,
        task_type="CAUSAL_LM",
    )
    return model, tok, lora, dtype


def _common(cfg: AlignConfig, out: Path) -> dict[str, Any]:
    return {
        "output_dir": str(out / "checkpoints"),
        "per_device_train_batch_size": cfg.batch_size,
        "gradient_accumulation_steps": cfg.grad_accum,
        "learning_rate": cfg.lr,
        "num_train_epochs": cfg.epochs,
        "max_steps": cfg.max_steps,
        "logging_steps": cfg.logging_steps,
        "save_strategy": "no",
        "report_to": [],
        "use_cpu": not torch.cuda.is_available(),
        "seed": cfg.seed,
        "disable_tqdm": True,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.05,
        # TRL defaults to gradient checkpointing, which also turns off the KV cache
        # during GRPO rollouts: every sampled token re-runs the whole prompt. A 0.5B
        # model fits in memory without it, and rollouts get several times faster.
        "gradient_checkpointing": False,
    }


def _budget_callback(max_minutes: float | None):
    """Print one line per optimizer step and stop cleanly once the time budget is spent."""
    from transformers import TrainerCallback

    class Budget(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.start = self.last = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            now = time.perf_counter()
            print(
                f"step {state.global_step}/{state.max_steps} "
                f"{now - self.last:.1f}s (elapsed {(now - self.start) / 60:.1f} min)",
                flush=True,
            )
            self.last = now
            if max_minutes is not None and now - self.start > max_minutes * 60:
                print(f"time budget of {max_minutes} min reached, stopping", flush=True)
                control.should_training_stop = True
            return control

    return Budget()


def run(cfg: AlignConfig) -> dict[str, Any]:
    from datasets import Dataset
    from transformers import set_seed

    set_seed(cfg.seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok, lora, dtype = _load(cfg)

    if cfg.method == "dpo":
        from trl import DPOConfig, DPOTrainer

        rows = list(read_jsonl(cfg.data))[: cfg.limit or None]
        data = Dataset.from_list(
            [
                {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
                for r in rows
            ]
        )
        args = DPOConfig(**_common(cfg, out), beta=cfg.beta, max_length=cfg.max_len)
        trainer = DPOTrainer(
            model=model, args=args, train_dataset=data, processing_class=tok, peft_config=lora
        )
    elif cfg.method == "grpo":
        from trl import GRPOConfig, GRPOTrainer

        rows = grpo_rows(cfg.data, cfg.limit, cfg.seed)
        data = Dataset.from_list(rows)
        args = GRPOConfig(
            **_common(cfg, out),
            beta=cfg.beta,
            num_generations=cfg.num_generations,
            max_completion_length=cfg.max_completion,
            temperature=cfg.temperature,
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=docvault_reward,
            args=args,
            train_dataset=data,
            processing_class=tok,
            peft_config=lora,
        )
    else:
        raise ValueError(f"unknown method {cfg.method!r}")

    trainer.add_callback(_budget_callback(cfg.max_minutes))
    start = time.perf_counter()
    result = trainer.train()
    seconds = time.perf_counter() - start
    trainer.model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")

    keep = (
        "loss",
        "reward",
        "reward_std",
        "rewards/margins",
        "rewards/accuracies",
        "rewards/chosen",
        "rewards/rejected",
        "kl",
        "completions/mean_length",
    )
    curve = [
        {"step": h["step"], **{k: h[k] for k in keep if k in h}}
        for h in trainer.state.log_history
        if "loss" in h or "reward" in h
    ]
    metrics = {
        "config": asdict(cfg),
        "method": cfg.method,
        "dtype": dtype_name(dtype),
        "cpu": cpu_model(),
        "examples": len(rows),
        "optimizer_steps": trainer.state.global_step,
        "planned_steps": trainer.state.max_steps,
        "seconds_per_step": seconds / max(trainer.state.global_step, 1),
        "train_seconds": seconds,
        "final_loss": result.training_loss,
        "curve": curve,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
