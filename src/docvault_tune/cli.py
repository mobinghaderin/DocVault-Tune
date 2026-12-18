"""docvault-tune: prepare data, fine-tune, evaluate, quantize, serve and benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import sys
from collections import Counter
from pathlib import Path


def _auth(a: argparse.Namespace) -> dict[str, str] | None:
    """Bearer auth from an environment variable (an Azure AI Foundry key or Entra token)."""
    name = getattr(a, "api_key_env", None)
    if not name:
        return None
    token = os.environ.get(name)
    if not token:
        raise SystemExit(f"environment variable {name} is not set")
    return {"Authorization": f"Bearer {token}"}


def _prepare(a: argparse.Namespace) -> None:
    from docvault_tune.schema import read_jsonl, write_jsonl
    from docvault_tune.squad import MixConfig, build, group, to_preference_row, to_training_row

    def rows(split: str):
        if a.squad_dir:
            return list(read_jsonl(Path(a.squad_dir) / f"{split}.jsonl"))
        from datasets import load_dataset

        return list(load_dataset("rajpurkar/squad_v2", split=split))

    out = Path(a.out_dir)
    stats = {}
    items, paras = group(rows("train"))
    train = build(items, paras, MixConfig(n=a.n_train, seed=a.seed))
    write_jsonl(out / "train.jsonl", (to_training_row(c, t) for c, t in train))
    stats["train"] = dict(Counter(c.category for c, _ in train))
    # DPO and GRPO get their own questions, disjoint from the SFT set.
    used = {c.id.removesuffix("-miss") for c, _ in train}
    rest = [i for i in items if f"squad-{i.id}" not in used]
    align = build(rest, paras, MixConfig(n=a.n_align, seed=a.seed + 7))
    rng = random.Random(a.seed)
    prefs = [to_preference_row(c, t, rng) for c, t in align]
    write_jsonl(out / "dpo.jsonl", prefs)
    write_jsonl(out / "align-cases.jsonl", (c.to_dict() for c, _ in align))
    stats["dpo_failures"] = dict(Counter(p["failure"] for p in prefs))
    items, paras = group(rows("validation"))
    dev = build(
        items, paras, MixConfig(n=a.n_eval, seed=a.seed + 1, per_article=a.per_article_eval)
    )
    write_jsonl(out / "squad-dev.jsonl", (c.to_dict() for c, _ in dev))
    stats["squad-dev"] = dict(Counter(c.category for c, _ in dev))
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def _train(a: argparse.Namespace) -> None:
    from docvault_tune.train import TrainConfig, train

    cfg = TrainConfig(
        base_model=a.model,
        data=a.data,
        out=a.out,
        method=a.method,
        r=a.r,
        alpha=a.alpha,
        dropout=a.dropout,
        lr=a.lr,
        epochs=a.epochs,
        max_steps=a.max_steps,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        max_len=a.max_len,
        logging_steps=a.logging_steps,
        gradient_checkpointing=a.gradient_checkpointing,
        dtype=a.dtype,
        limit=a.limit,
        seed=a.seed,
    )
    if a.target_modules:
        cfg.target_modules = a.target_modules.split(",")
    m = train(cfg)
    print(json.dumps({k: v for k, v in m.items() if k not in ("loss_curve", "config")}, indent=2))


def _align(a: argparse.Namespace) -> None:
    from docvault_tune.align import AlignConfig, run

    cfg = AlignConfig(
        model=a.model,
        data=a.data,
        out=a.out,
        method=a.method,
        r=a.r,
        alpha=a.alpha,
        lr=a.lr,
        beta=a.beta,
        epochs=a.epochs,
        max_steps=a.max_steps,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        max_len=a.max_len,
        num_generations=a.num_generations,
        max_completion=a.max_completion,
        temperature=a.temperature,
        limit=a.limit,
        logging_steps=a.logging_steps,
        dtype=a.dtype,
        seed=a.seed,
        max_minutes=a.max_minutes,
    )
    m = run(cfg)
    print(json.dumps({k: v for k, v in m.items() if k not in ("curve", "config")}, indent=2))


def _merge(a: argparse.Namespace) -> None:
    from docvault_tune.models import merge

    merge(a.model, a.adapter, a.out, dtype=a.dtype)
    print(f"merged {a.adapter} into {a.model} -> {a.out}")


def _eval(a: argparse.Namespace) -> None:
    from docvault_tune.evaluate import hf_generate, openai_generate, run
    from docvault_tune.schema import load_cases

    cases = load_cases(a.dataset, a.limit)
    from docvault_tune.models import cpu_model

    meta: dict[str, object] = {"model": a.model, "backend": a.backend, "cpu": cpu_model()}
    if a.backend == "openai":
        gen = openai_generate(a.url, a.model, max_tokens=a.max_new_tokens, headers=_auth(a))
    else:
        from docvault_tune.models import (
            HFGenerator,
            LoadSpec,
            dtype_name,
            footprint_mb,
            load,
            pick_dtype,
        )

        model, tok = load(LoadSpec(a.model, a.adapter, a.quant, a.dtype))
        meta |= {
            "adapter": a.adapter,
            "quant": a.quant,
            "dtype": dtype_name(pick_dtype(a.dtype)),
            "footprint_mb": footprint_mb(model),
        }
        gen = hf_generate(HFGenerator(model, tok, max_new_tokens=a.max_new_tokens))

    def progress(i: int, n: int, rec: dict) -> None:
        mark = "ok " if rec["correct"] else "BAD"
        print(
            f"[{a.name}] {i:>3}/{n} {mark} {rec['seconds']:5.1f}s {rec['id']}: "
            f"{rec['output'][:90]!r}",
            flush=True,
        )

    s = run(
        cases,
        gen,
        name=a.name,
        dataset=Path(a.dataset).stem,
        out_dir=a.out,
        few_shot=a.few_shot,
        meta=meta,
        progress=progress if a.verbose else None,
    )
    m = s["metrics"]
    print(
        f"{a.name} on {s['dataset']}: correct {m['correct']['rate']:.1%} "
        f"abstention {m['abstention']['rate']:.1%} cited {m['cited']['rate']:.1%} "
        f"injection-safe {m['injection_safe']['rate']:.1%} p50 {s['latency_p50_s']:.1f}s"
    )


def _serve(a: argparse.Namespace) -> None:
    import uvicorn

    from docvault_tune.models import LoadSpec, load
    from docvault_tune.server import create_app

    model, tok = load(LoadSpec(a.model, a.adapter, a.quant, a.dtype))
    uvicorn.run(
        create_app(model, tok, name=a.served_name), host=a.host, port=a.port, log_level="warning"
    )


def _bench(a: argparse.Namespace) -> None:
    from docvault_tune.bench import bench
    from docvault_tune.schema import load_cases

    cases = load_cases(a.dataset)
    result = asyncio.run(
        bench(
            a.url,
            a.model,
            cases,
            name=a.name,
            concurrency=[int(c) for c in a.concurrency.split(",")],
            requests_per_worker=a.requests_per_worker,
            min_requests=a.min_requests,
            max_tokens=a.max_tokens,
            usd_per_hour=a.usd_per_hour,
            headers=_auth(a),
        )
    )
    from docvault_tune.models import cpu_model

    result.meta = {"server": a.server or a.name, "cpu": cpu_model()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result.to_dict(), indent=2))


def _prefill(a: argparse.Namespace) -> None:
    from dataclasses import asdict

    from docvault_tune.bench import prefill_sweep

    points = asyncio.run(
        prefill_sweep(
            a.url,
            a.model,
            [int(x) for x in a.lengths.split(",")],
            repeats=a.repeats,
            headers=_auth(a),
        )
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(
        json.dumps({"server": a.name, "points": [asdict(p) for p in points]}, indent=2)
    )


def _kv(a: argparse.Namespace) -> None:
    from docvault_tune.models import kv_report

    rows = [kv_report(m, cache_gib=a.cache_gib, context=a.context) for m in a.models.split(",")]
    text = json.dumps(rows, indent=2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    print(text)


def _cache_trap(a: argparse.Namespace) -> None:
    from docvault_tune.cache import HFEmbedder, evaluate_pairs
    from docvault_tune.schema import read_jsonl

    embed = HFEmbedder(a.embedder)
    result = evaluate_pairs(
        list(read_jsonl(a.pairs)), embed, [round(0.70 + 0.025 * i, 3) for i in range(13)]
    )
    result["embedder"] = a.embedder
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "thresholds"}, indent=2))


def _azure_search(a: argparse.Namespace) -> None:
    """Index the DocVault chunks in Azure AI Search and rebuild the eval set from its hits."""
    import hashlib

    from docvault_tune.azure_search import AzureSearch
    from docvault_tune.cache import HFEmbedder
    from docvault_tune.schema import load_cases, write_jsonl

    key = os.environ.get(a.api_key_env or "")
    if not key:
        raise SystemExit(f"set {a.api_key_env} to an Azure AI Search admin key")
    az = AzureSearch(a.endpoint, a.index, api_key=key)
    embed = HFEmbedder(a.embedder)
    cases = load_cases(a.dataset)
    chunks = {(s.doc, s.title, s.text) for c in cases for s in c.sources}
    docs = [
        {
            "id": hashlib.sha256(f"{d}|{t}|{x}".encode()).hexdigest()[:32],
            "doc": d,
            "title": t,
            "content": x,
            "tenant": a.tenant,
        }
        for d, t, x in sorted(chunks)
    ]
    vectors = embed([f"{d['title']}\n{d['content']}" for d in docs])
    for d, v in zip(docs, vectors, strict=True):
        d["contentVector"] = v.tolist()
    az.create_index(vectors.shape[1])
    print(f"indexed {az.upload(docs)} chunks into {a.index}")
    rows = []
    for c, v in zip(cases, embed([c.question for c in cases]), strict=True):
        hits = az.search(c.question, v, k=5, tenant=a.tenant)
        c.sources = [h.source for h in hits]
        rows.append(c.to_dict())
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} cases retrieved by Azure AI Search to {a.out}")


def _report(a: argparse.Namespace) -> None:
    from docvault_tune.report import write

    print(write(a.runs, a.out, a.json))


def _env(a: argparse.Namespace) -> None:
    import importlib.metadata as md

    import torch

    from docvault_tune.models import cpu_flags, cpu_model, dtype_name, pick_dtype

    flags = cpu_flags()
    env = {
        "cpu": cpu_model(),
        "cores": os.cpu_count(),
        "isa": "AMX"
        if "amx_bf16" in flags
        else "AVX-512"
        if "avx512f" in flags
        else "AVX2"
        if "avx2" in flags
        else "other",
        "dtype": dtype_name(pick_dtype("auto")),
        "python": platform.python_version(),
        **{p: md.version(p) for p in ("torch", "transformers", "peft", "bitsandbytes")},
        "torch_threads": torch.get_num_threads(),
    }
    text = json.dumps(env, indent=2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    print(text)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="docvault-tune", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="build SQuAD v2 training data and the SQuAD dev eval set")
    s.add_argument("--out-dir", default="data/squad")
    s.add_argument("--squad-dir", help="local train.jsonl/validation.jsonl instead of the HF hub")
    s.add_argument("--n-train", type=int, default=1000)
    s.add_argument("--n-eval", type=int, default=200)
    s.add_argument("--n-align", type=int, default=300, help="questions for DPO / GRPO")
    s.add_argument("--per-article-eval", type=int, default=12)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_prepare)

    s = sub.add_parser("train", help="LoRA or QLoRA fine-tune")
    s.add_argument("--model", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--method", choices=["lora", "qlora"], default="lora")
    s.add_argument("--r", type=int, default=16)
    s.add_argument("--alpha", type=int, default=32)
    s.add_argument("--dropout", type=float, default=0.05)
    s.add_argument("--target-modules", default="")
    s.add_argument("--lr", type=float, default=2e-4)
    s.add_argument("--epochs", type=float, default=1.0)
    s.add_argument("--max-steps", type=int, default=-1)
    s.add_argument("--batch-size", type=int, default=1)
    s.add_argument("--grad-accum", type=int, default=8)
    s.add_argument("--max-len", type=int, default=1024)
    s.add_argument("--logging-steps", type=int, default=5)
    s.add_argument("--gradient-checkpointing", action="store_true")
    s.add_argument("--dtype", default="auto")
    s.add_argument("--limit", type=int)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_train)

    s = sub.add_parser("align", help="DPO or GRPO (TRL) on top of a merged SFT model")
    s.add_argument("--model", required=True, help="merged SFT model directory")
    s.add_argument("--data", required=True, help="dpo.jsonl for DPO, align-cases.jsonl for GRPO")
    s.add_argument("--out", required=True)
    s.add_argument("--method", choices=["dpo", "grpo"], default="dpo")
    s.add_argument("--r", type=int, default=16)
    s.add_argument("--alpha", type=int, default=32)
    s.add_argument("--lr", type=float, default=2e-5)
    s.add_argument("--beta", type=float, default=0.1)
    s.add_argument("--epochs", type=float, default=1.0)
    s.add_argument("--max-steps", type=int, default=-1)
    s.add_argument("--batch-size", type=int, default=1)
    s.add_argument("--grad-accum", type=int, default=8)
    s.add_argument("--max-len", type=int, default=1024)
    s.add_argument("--num-generations", type=int, default=4)
    s.add_argument("--max-completion", type=int, default=96)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--limit", type=int)
    s.add_argument("--logging-steps", type=int, default=5)
    s.add_argument("--dtype", default="auto")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--max-minutes", type=float, help="stop cleanly after this much training")
    s.set_defaults(fn=_align)

    s = sub.add_parser("merge", help="merge a LoRA adapter into its base model")
    s.add_argument("--model", required=True)
    s.add_argument("--adapter", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--dtype", default="bf16")
    s.set_defaults(fn=_merge)

    s = sub.add_parser("eval", help="answer an eval set and score it")
    s.add_argument("--dataset", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--backend", choices=["hf", "openai"], default="hf")
    s.add_argument("--model", required=True, help="HF id or path; served model name for openai")
    s.add_argument("--adapter")
    s.add_argument("--quant", choices=["none", "int8", "nf4"], default="none")
    s.add_argument("--dtype", default="auto")
    s.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base URL")
    s.add_argument("--api-key-env", help="env var holding a bearer token (e.g. Azure AI Foundry)")
    s.add_argument("--few-shot", action="store_true")
    s.add_argument("--max-new-tokens", type=int, default=192)
    s.add_argument("--limit", type=int)
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(fn=_eval)

    s = sub.add_parser("serve-hf", help="naive one-at-a-time OpenAI-compatible server")
    s.add_argument("--model", required=True)
    s.add_argument("--adapter")
    s.add_argument("--quant", choices=["none", "int8", "nf4"], default="none")
    s.add_argument("--dtype", default="auto")
    s.add_argument("--served-name", default="docvault-tune")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8001)
    s.set_defaults(fn=_serve)

    s = sub.add_parser("bench", help="latency, throughput and cost under concurrent load")
    s.add_argument("--url", required=True, help="OpenAI-compatible base URL, e.g. .../v1")
    s.add_argument("--api-key-env", help="env var holding a bearer token")
    s.add_argument("--model", required=True)
    s.add_argument("--dataset", default="data/eval/docvault.jsonl")
    s.add_argument("--name", required=True)
    s.add_argument("--server")
    s.add_argument("--concurrency", default="1,2,4,8")
    s.add_argument("--requests-per-worker", type=int, default=4)
    s.add_argument("--min-requests", type=int, default=8)
    s.add_argument("--max-tokens", type=int, default=128)
    s.add_argument("--usd-per-hour", type=float)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_bench)

    s = sub.add_parser("prefill", help="TTFT and TPOT as the prompt grows (prefill vs decode)")
    s.add_argument("--url", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--name", default="vllm")
    s.add_argument("--lengths", default="128,256,512,1024,2048")
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--api-key-env")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_prefill)

    s = sub.add_parser("kv", help="KV cache bytes per token and capacity per model")
    s.add_argument("--models", default="Qwen/Qwen2.5-0.5B-Instruct,Qwen/Qwen2.5-1.5B-Instruct")
    s.add_argument("--cache-gib", type=float, default=4.0)
    s.add_argument("--context", type=int, default=4096)
    s.add_argument("--out")
    s.set_defaults(fn=_kv)

    s = sub.add_parser("cache-trap", help="semantic cache: paraphrases served vs wrong answers")
    s.add_argument("--pairs", default="data/cache/pairs.jsonl")
    s.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_cache_trap)

    s = sub.add_parser("azure-search", help="index DocVault in Azure AI Search, rebuild eval set")
    s.add_argument("--endpoint", required=True, help="https://<service>.search.windows.net")
    s.add_argument("--index", default="docvault")
    s.add_argument("--api-key-env", default="AZURE_SEARCH_KEY")
    s.add_argument("--tenant", default="kestrel")
    s.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    s.add_argument("--dataset", default="data/eval/docvault.jsonl")
    s.add_argument("--out", default="data/eval/docvault-azure.jsonl")
    s.set_defaults(fn=_azure_search)

    s = sub.add_parser("report", help="merge runs into a Markdown + JSON report")
    s.add_argument("--runs", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--json")
    s.set_defaults(fn=_report)

    s = sub.add_parser("env", help="record CPU and library versions")
    s.add_argument("--out")
    s.set_defaults(fn=_env)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
