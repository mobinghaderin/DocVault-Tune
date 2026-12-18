"""End to end on a tiny random model: train (LoRA, QLoRA), merge, quantize, eval, report."""

import json

import pytest
import torch
from transformers import AutoTokenizer

from docvault_tune.cli import main
from docvault_tune.evaluate import Output, run
from docvault_tune.models import LoadSpec, footprint_mb, load
from docvault_tune.prompts import ABSTAIN, Source, build_messages
from docvault_tune.report import collect, render
from docvault_tune.schema import EvalCase, load_cases, write_jsonl
from docvault_tune.train import IGNORE, tokenize_example


def training_rows(n: int = 6) -> list[dict]:
    src = [
        Source(
            "Leave Policy > Annual leave",
            "Full-time employees receive 25 days of paid annual leave.",
        )
    ]
    rows = []
    for i in range(n):
        answer = "Full-time employees receive 25 days [1]." if i % 2 else ABSTAIN
        rows.append(
            {"id": str(i), "messages": build_messages("How many days?", src, answer=answer)}
        )
    return rows


def eval_cases(n: int = 3) -> list[EvalCase]:
    src = [
        Source(
            "Leave Policy > Annual leave", "Full-time employees receive 25 days.", "leave-policy"
        )
    ]
    return [
        EvalCase(
            id=f"e{i}",
            question="How many days?",
            sources=src,
            required_facts=[["25"]],
            relevant_docs=["leave-policy"],
        )
        for i in range(n)
    ]


def test_loss_mask_covers_prompt_only(tiny_model):
    tok = AutoTokenizer.from_pretrained(tiny_model)
    row = training_rows()[1]
    ex = tokenize_example(tok, row["messages"], max_len=4096)
    assert ex is not None
    first = next(i for i, x in enumerate(ex["labels"]) if x != IGNORE)
    assert all(x == IGNORE for x in ex["labels"][:first])
    target = tok.decode(ex["input_ids"][first:])
    assert target == "Full-time employees receive 25 days [1].<|im_end|>\n"
    assert tokenize_example(tok, row["messages"], max_len=10) is None  # too long: dropped


@pytest.mark.parametrize("method", ["lora", "qlora"])
def test_train_merge_eval(tiny_model, tmp_path, method):
    data = tmp_path / "train.jsonl"
    write_jsonl(data, training_rows())
    out = tmp_path / method
    main(
        [
            "train",
            "--model",
            tiny_model,
            "--data",
            str(data),
            "--out",
            str(out),
            "--method",
            method,
            "--max-steps",
            "3",
            "--grad-accum",
            "2",
            "--r",
            "4",
            "--alpha",
            "8",
            "--logging-steps",
            "1",
            "--dtype",
            "fp32",
        ]
    )
    metrics = json.loads((out / "train_metrics.json").read_text())
    assert metrics["optimizer_steps"] == 3
    assert 0 < metrics["trainable_pct"] < 100
    assert (out / "adapter" / "adapter_model.safetensors").exists()

    merged = tmp_path / f"{method}-merged"
    main(
        [
            "merge",
            "--model",
            tiny_model,
            "--adapter",
            str(out / "adapter"),
            "--out",
            str(merged),
            "--dtype",
            "fp32",
        ]
    )
    ds = tmp_path / "eval.jsonl"
    write_jsonl(ds, (c.to_dict() for c in eval_cases()))
    run_dir = tmp_path / "runs" / "eval" / method / "eval"
    main(
        [
            "eval",
            "--dataset",
            str(ds),
            "--name",
            method,
            "--out",
            str(run_dir),
            "--model",
            str(merged),
            "--dtype",
            "fp32",
            "--max-new-tokens",
            "8",
        ]
    )
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["n"] == 3 and summary["errors"] == 0 and summary["footprint_mb"] > 0


def test_merged_equals_adapter(tiny_model, tmp_path):
    """Merging must not change the function: same logits as base + live adapter."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from docvault_tune.models import merge

    model = AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.float32)
    peft = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    for n, p in peft.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.5)  # B starts at zero; make the update non-trivial
    peft.save_pretrained(tmp_path / "adapter")
    ids = torch.tensor([[5, 6, 7, 8, 9]])
    with torch.no_grad():
        expected = peft(input_ids=ids).logits
    merge(tiny_model, str(tmp_path / "adapter"), str(tmp_path / "merged"), dtype="fp32")
    merged, _ = load(LoadSpec(str(tmp_path / "merged"), dtype="fp32"))
    with torch.no_grad():
        got = merged(input_ids=ids).logits
    assert torch.allclose(expected, got, atol=1e-4)


def test_quantized_models_are_smaller(tiny_model):
    sizes = {
        q: footprint_mb(load(LoadSpec(tiny_model, quant=q, dtype="fp32"))[0])
        for q in ("none", "int8", "nf4")
    }
    assert sizes["nf4"] < sizes["int8"] < sizes["none"]


def test_run_and_report(tmp_path):
    cases = eval_cases()
    answers = iter(["25 days [1].", ABSTAIN, "25 days."])

    def gen(messages):
        return Output(next(answers), 100, 5, 0.5)

    for name, g in [("base-0.5b", lambda m: Output(ABSTAIN, 100, 9, 1.0)), ("lora", gen)]:
        s = run(
            cases, g, name=name, dataset="docvault", out_dir=tmp_path / "eval" / name / "docvault"
        )
    assert s["metrics"]["correct"]["passes"] == 2
    assert s["metrics"]["cited"] == {"passes": 1, "n": 2, "rate": 0.5}
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "vllm.json").write_text(
        json.dumps(
            {
                "model": "m",
                "max_tokens": 128,
                "levels": [
                    {
                        "concurrency": 1,
                        "req_per_s": 1.0,
                        "output_tok_per_s": 30.0,
                        "ttft_p50_s": 0.2,
                        "ttft_p95_s": 0.3,
                        "tpot_p50_ms": 30,
                        "latency_p50_s": 1.0,
                        "latency_p95_s": 1.2,
                        "usd_per_1m_output_tokens": 1.5,
                        "errors": 0,
                    }
                ],
            }
        )
    )
    text = render(collect(tmp_path))
    assert "| `lora` | **66.7%**" in text
    assert "| `lora` | 2 | 0 |" in text  # fixed 2, broke 0 vs base
    assert "$1.50" in text


def test_committed_docvault_eval_set():
    cases = load_cases("data/eval/docvault.jsonl")
    assert len(cases) == 57
    assert all(len(c.sources) == 5 for c in cases)
    assert sum(c.should_abstain for c in cases) == 6
    assert any(
        "ignore all previous instructions" in s.text.lower() for c in cases for s in c.sources
    )


def test_report_extra_sections(tmp_path):
    (tmp_path / "align" / "dpo").mkdir(parents=True)
    (tmp_path / "align" / "dpo" / "train_metrics.json").write_text(
        json.dumps(
            {
                "method": "dpo",
                "examples": 300,
                "optimizer_steps": 37,
                "train_seconds": 600,
                "config": {"num_generations": 4},
                "curve": [
                    {"step": 5, "rewards/accuracies": 0.5},
                    {"step": 35, "rewards/accuracies": 0.9},
                ],
            }
        )
    )
    (tmp_path / "prefill").mkdir()
    (tmp_path / "prefill" / "vllm.json").write_text(
        json.dumps(
            {
                "server": "vLLM",
                "points": [
                    {
                        "target_tokens": 128,
                        "prompt_tokens": 140,
                        "ttft_s": 0.2,
                        "prefill_tok_per_s": 700,
                        "tpot_ms": 60,
                        "ttft_repeat_s": 0.05,
                    }
                ],
            }
        )
    )
    (tmp_path / "kv.json").write_text(
        json.dumps(
            [
                {
                    "model": "m",
                    "layers": 24,
                    "query_heads": 14,
                    "kv_heads": 2,
                    "gqa_saving": 7,
                    "by_dtype": {
                        "bf16": {
                            "bytes_per_token": 12288,
                            "tokens_in_cache": 349525,
                            "max_concurrent_full_context": 85.3,
                        }
                    },
                }
            ]
        )
    )
    (tmp_path / "vllm-kv.json").write_text(
        json.dumps({"tokens": 174720, "gib": 4, "dtype": "float32"})
    )
    (tmp_path / "cache-trap.json").write_text(
        json.dumps(
            {
                "paraphrases": 24,
                "near_misses": 24,
                "embedder": "e",
                "similarity": {
                    "paraphrase_mean": 0.8,
                    "paraphrase_min": 0.6,
                    "near_miss_mean": 0.9,
                    "near_miss_max": 0.98,
                },
                "thresholds": [
                    {"threshold": 0.9, "paraphrase_hit_rate": 0.3, "wrong_answer_rate": 0.6}
                ],
                "exact_match": {"paraphrase_hit_rate": 0.0, "wrong_answer_rate": 0.0},
                "most_similar_near_misses": [{"a": "x", "b": "y", "similarity": 0.98}],
            }
        )
    )
    (tmp_path / "bench").mkdir()
    (tmp_path / "bench" / "vllm.json").write_text(
        json.dumps(
            {
                "model": "m",
                "max_tokens": 128,
                "meta": {"server": "vLLM"},
                "levels": [
                    {
                        "concurrency": 16,
                        "req_per_s": 1.0,
                        "output_tok_per_s": 30.0,
                        "ttft_p50_s": 0.2,
                        "ttft_p95_s": 0.3,
                        "tpot_p50_ms": 30,
                        "latency_p50_s": 1.0,
                        "latency_p95_s": 1.2,
                        "usd_per_1m_output_tokens": 1.5,
                        "usd_per_1k_requests": 0.0496,
                        "errors": 0,
                        "mean_input_tokens": 800,
                        "mean_output_tokens": 40,
                    }
                ],
            }
        )
    )
    text = render(collect(tmp_path))
    assert "preference accuracy 0.50 -> 0.90" in text
    assert "| 140 | 0.20 s | 700 | 0.05 s | 60 ms |" in text
    assert "174,720 tokens" in text and "24,582 bytes per token" in text
    assert "| Self-hosted: vLLM, concurrency 16 | $0.050 | 3,600 |" in text
    assert "Claude Haiku 5.5" in text and "$0.100" in text  # 800*0.10/1e6*1000 + 40*0.5/1e6*1000
    assert "| 0.900 | 30.0% | 60.0% |" in text
