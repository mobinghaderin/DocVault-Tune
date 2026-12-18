"""Run a model over an eval set and score every answer.

The same loop drives every backend: a local transformers model (base, LoRA-merged,
8-bit, 4-bit) or any OpenAI-compatible endpoint (the vLLM server, or the naive
transformers server). Records keep the raw output, so a report can be re-scored later.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from docvault_tune.prompts import FEW_SHOTS, build_messages
from docvault_tune.schema import EvalCase, read_jsonl, write_jsonl
from docvault_tune.scoring import score, summarize


@dataclass(slots=True)
class Output:
    text: str
    input_tokens: int
    output_tokens: int
    seconds: float


Generate = Callable[[list[dict[str, str]]], Output]


def openai_generate(
    base_url: str,
    model: str,
    *,
    max_tokens: int = 192,
    timeout: float = 600,
    headers: dict[str, str] | None = None,
) -> Generate:
    """Any OpenAI-compatible endpoint. `base_url` includes the version path, e.g.
    http://127.0.0.1:8000/v1 (vLLM) or https://<account>.services.ai.azure.com/openai/v1
    (Azure AI Foundry)."""
    client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, headers=headers)

    def gen(messages: list[dict[str, str]]) -> Output:
        start = time.perf_counter()
        r = client.post(
            "/chat/completions",
            json={"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0},
        )
        r.raise_for_status()
        body = r.json()
        usage = body.get("usage") or {}
        return Output(
            body["choices"][0]["message"]["content"] or "",
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            time.perf_counter() - start,
        )

    return gen


def hf_generate(generator) -> Generate:
    def gen(messages: list[dict[str, str]]) -> Output:
        g = generator(messages)
        return Output(g.text, g.input_tokens, g.output_tokens, g.seconds)

    return gen


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    i = min(len(s) - 1, max(0, round(q * (len(s) - 1))))
    return s[i]


def run(
    cases: list[EvalCase],
    gen: Generate,
    *,
    name: str,
    dataset: str,
    out_dir: str | Path,
    few_shot: bool = False,
    meta: dict[str, Any] | None = None,
    progress: Callable[[int, int, dict], None] | None = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, scores = [], []
    shots = FEW_SHOTS if few_shot else ()
    for i, case in enumerate(cases):
        messages = build_messages(case.question, case.sources, shots=shots)
        try:
            o = gen(messages)
            error = None
        except Exception as exc:  # a failed request is a failed case, not a crashed run
            o, error = Output("", 0, 0, 0.0), f"{type(exc).__name__}: {exc}"
        s = score(case, o.text)
        scores.append(s)
        rec = {
            "id": case.id,
            "category": case.category,
            "output": o.text,
            "error": error,
            "seconds": round(o.seconds, 3),
            "input_tokens": o.input_tokens,
            "output_tokens": o.output_tokens,
            **s.as_dict(),
        }
        records.append(rec)
        if progress:
            progress(i + 1, len(cases), rec)
    lat = [r["seconds"] for r in records if not r["error"]]
    summary = {
        "name": name,
        "dataset": dataset,
        "n": len(cases),
        "few_shot": few_shot,
        "errors": sum(1 for r in records if r["error"]),
        "metrics": summarize(scores),
        "latency_p50_s": statistics.median(lat) if lat else 0.0,
        "latency_p95_s": percentile(lat, 0.95),
        "mean_input_tokens": statistics.fmean(r["input_tokens"] for r in records) if records else 0,
        "mean_output_tokens": statistics.fmean(r["output_tokens"] for r in records)
        if records
        else 0,
        "by_category": _by_category(records),
        **(meta or {}),
    }
    write_jsonl(out_dir / "records.jsonl", records)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _by_category(records: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    cats: dict[str, list[bool]] = {}
    for r in records:
        cats.setdefault(r["category"], []).append(bool(r["correct"]))
    return {c: {"passes": sum(v), "n": len(v)} for c, v in sorted(cats.items())}


def load_run(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = Path(path)
    summary = json.loads((path / "summary.json").read_text())
    return summary, list(read_jsonl(path / "records.jsonl"))
