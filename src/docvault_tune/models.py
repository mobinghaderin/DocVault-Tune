"""Loading models (full precision, LoRA-merged, 8-bit, 4-bit) and generating answers on CPU.

Everything here runs without a GPU. GitHub's CPU runners are the reference hardware, so
the dtype is chosen from the CPU's instruction set: bfloat16 only when the CPU has native
bf16 matrix instructions (AVX512-BF16 or AMX), float32 otherwise, because emulated bf16
on an AVX2-only CPU is slower than plain float32.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

Quant = Literal["none", "int8", "nf4"]


@cache
def cpu_flags() -> frozenset[str]:
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return frozenset()
    for line in text.splitlines():
        if line.startswith("flags"):
            return frozenset(line.split(":", 1)[1].split())
    return frozenset()


@cache
def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def cpu_has_bf16() -> bool:
    return bool({"avx512_bf16", "amx_bf16"} & cpu_flags())


def pick_dtype(name: str = "auto") -> torch.dtype:
    if name == "auto":
        return torch.bfloat16 if torch.cuda.is_available() or cpu_has_bf16() else torch.float32
    return {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
    }[name]


def dtype_name(dtype: torch.dtype) -> str:
    return {torch.bfloat16: "bf16", torch.float32: "fp32", torch.float16: "fp16"}[dtype]


def quant_config(quant: Quant, compute: torch.dtype) -> BitsAndBytesConfig | None:
    if quant == "nf4":
        # QLoRA's format: 4-bit NormalFloat with double quantization of the scales.
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute,
        )
    if quant == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


@dataclass(slots=True)
class LoadSpec:
    model: str
    adapter: str | None = None
    quant: Quant = "none"
    dtype: str = "auto"


def load(spec: LoadSpec):
    """Returns (model, tokenizer). An adapter is merged into the weights unless quantized."""
    dtype = pick_dtype(spec.dtype)
    tok = AutoTokenizer.from_pretrained(spec.model)
    qc = quant_config(spec.quant, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        spec.model,
        dtype=dtype,
        quantization_config=qc,
        device_map="cpu" if qc is not None else None,
    )
    if spec.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec.adapter)
        if qc is None:
            model = model.merge_and_unload()
    model.eval()
    return model, tok


def footprint_mb(model) -> float:
    return model.get_memory_footprint() / 1e6


def merge(base: str, adapter: str, out: str, *, dtype: str = "bf16") -> None:
    """Fold LoRA weights into the base model (W' = W + B@A * alpha/r) and save it.

    A QLoRA adapter was trained against 4-bit weights but is merged into the 16-bit base
    here, which is the usual practice; the eval of the merged model measures what that
    mismatch costs.
    """
    from peft import PeftModel

    model = AutoModelForCausalLM.from_pretrained(base, dtype=pick_dtype(dtype))
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)


@dataclass(slots=True)
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float


class HFGenerator:
    """Greedy decoding with transformers, one request at a time (the no-batching baseline)."""

    def __init__(self, model, tokenizer, *, max_new_tokens: int = 192) -> None:
        self.model = model
        self.tok = tokenizer
        self.max_new_tokens = max_new_tokens

    def encode(self, messages: list[dict[str, str]]) -> torch.Tensor:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids

    @torch.inference_mode()
    def __call__(
        self, messages: list[dict[str, str]], max_new_tokens: int | None = None
    ) -> Generation:
        ids = self.encode(messages)
        start = time.perf_counter()
        out = self.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
        )
        seconds = time.perf_counter() - start
        new = out[0, ids.shape[1] :]
        text = self.tok.decode(new, skip_special_tokens=True)
        return Generation(text.strip(), ids.shape[1], int(new.shape[0]), seconds)


def kv_cache_bytes_per_token(config, bytes_per_value: int) -> int:
    """K and V, for every layer and KV head: 2 * layers * kv_heads * head_dim * bytes.

    Grouped-query attention is why small modern models are cheap to serve: Qwen2.5-0.5B has
    14 query heads but only 2 KV heads, so its cache is 7x smaller than full multi-head
    attention would need.
    """
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // heads
    return 2 * config.num_hidden_layers * kv_heads * head_dim * bytes_per_value


def kv_report(model: str, *, cache_gib: float = 4.0, context: int = 4096) -> dict[str, object]:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model)
    rows = {}
    for name, nbytes in (("fp32", 4), ("bf16", 2), ("fp8", 1)):
        per_tok = kv_cache_bytes_per_token(cfg, nbytes)
        tokens = int(cache_gib * 2**30 // per_tok)
        rows[name] = {
            "bytes_per_token": per_tok,
            "tokens_in_cache": tokens,
            "max_concurrent_full_context": round(tokens / context, 1),
        }
    heads = cfg.num_attention_heads
    kv_heads = getattr(cfg, "num_key_value_heads", None) or heads
    return {
        "model": model,
        "layers": cfg.num_hidden_layers,
        "query_heads": heads,
        "kv_heads": kv_heads,
        "gqa_saving": heads / kv_heads,
        "cache_gib": cache_gib,
        "context": context,
        "by_dtype": rows,
    }
