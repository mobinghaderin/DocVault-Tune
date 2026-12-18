"""Latency, throughput and cost of an OpenAI-compatible endpoint under concurrent load.

For each concurrency level, N workers send streaming chat requests back to back, using
real DocVault prompts (system rules + retrieved sources + question), and the client
measures per request:

* TTFT, time to first token: queueing + prefill of the ~700-token prompt.
* TPOT, time per output token after the first: the decode speed a user sees.
* End-to-end latency.

and per level: requests/s and output tokens/s across all workers. Cost per million
output tokens is the machine's hourly price divided by the tokens it produced in that
hour at that load: cheap hardware is not cheap if it is idle, and a fast server is cheap
only when it is kept busy.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import statistics
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from docvault_tune.evaluate import percentile
from docvault_tune.prompts import build_messages
from docvault_tune.schema import EvalCase


@dataclass(slots=True)
class RequestResult:
    ok: bool
    ttft: float = 0.0
    latency: float = 0.0
    output_tokens: int = 0
    input_tokens: int = 0
    error: str | None = None

    @property
    def tpot(self) -> float | None:
        if self.output_tokens <= 1:
            return None
        return (self.latency - self.ttft) / (self.output_tokens - 1)


@dataclass(slots=True)
class LevelResult:
    concurrency: int
    requests: int
    errors: int
    wall_s: float
    req_per_s: float
    output_tok_per_s: float
    ttft_p50_s: float
    ttft_p95_s: float
    tpot_p50_ms: float
    latency_p50_s: float
    latency_p95_s: float
    mean_input_tokens: float
    mean_output_tokens: float
    usd_per_1m_output_tokens: float | None = None
    usd_per_1k_requests: float | None = None


@dataclass(slots=True)
class BenchResult:
    name: str
    url: str
    model: str
    max_tokens: int
    usd_per_hour: float | None
    levels: list[LevelResult] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def one_request(
    client: httpx.AsyncClient, model: str, messages: list[dict[str, str]], max_tokens: int
) -> RequestResult:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    ttft = None
    pieces = 0
    usage: dict[str, int] = {}
    try:
        async with client.stream("POST", "/chat/completions", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices", []):
                    if choice.get("delta", {}).get("content"):
                        pieces += 1
                        if ttft is None:
                            ttft = time.perf_counter() - start
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        return RequestResult(ok=False, error=f"{type(exc).__name__}: {exc}")
    latency = time.perf_counter() - start
    return RequestResult(
        ok=True,
        ttft=ttft if ttft is not None else latency,
        latency=latency,
        output_tokens=usage.get("completion_tokens", pieces),
        input_tokens=usage.get("prompt_tokens", 0),
    )


async def run_level(
    client: httpx.AsyncClient,
    model: str,
    prompts: list[list[dict[str, str]]],
    concurrency: int,
    n_requests: int,
    max_tokens: int,
) -> tuple[list[RequestResult], float]:
    queue: asyncio.Queue[list[dict[str, str]]] = asyncio.Queue()
    for p in itertools.islice(itertools.cycle(prompts), n_requests):
        queue.put_nowait(p)
    results: list[RequestResult] = []

    async def worker() -> None:
        while True:
            try:
                messages = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            results.append(await one_request(client, model, messages, max_tokens))

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results, time.perf_counter() - start


def summarize_level(
    concurrency: int, results: list[RequestResult], wall: float, usd_per_hour: float | None
) -> LevelResult:
    ok = [r for r in results if r.ok]
    out_tokens = sum(r.output_tokens for r in ok)
    tok_s = out_tokens / wall if wall else 0.0
    req_s = len(ok) / wall if wall else 0.0
    tpots = [t for r in ok if (t := r.tpot) is not None]
    level = LevelResult(
        concurrency=concurrency,
        requests=len(results),
        errors=len(results) - len(ok),
        wall_s=wall,
        req_per_s=req_s,
        output_tok_per_s=tok_s,
        ttft_p50_s=statistics.median([r.ttft for r in ok]) if ok else 0.0,
        ttft_p95_s=percentile([r.ttft for r in ok], 0.95),
        tpot_p50_ms=1000 * statistics.median(tpots) if tpots else 0.0,
        latency_p50_s=statistics.median([r.latency for r in ok]) if ok else 0.0,
        latency_p95_s=percentile([r.latency for r in ok], 0.95),
        mean_input_tokens=statistics.fmean(r.input_tokens for r in ok) if ok else 0.0,
        mean_output_tokens=statistics.fmean(r.output_tokens for r in ok) if ok else 0.0,
    )
    if usd_per_hour and tok_s > 0:
        level.usd_per_1m_output_tokens = usd_per_hour / (tok_s * 3600) * 1e6
        level.usd_per_1k_requests = usd_per_hour / (req_s * 3600) * 1000
    return level


async def bench(
    url: str,
    model: str,
    cases: list[EvalCase],
    *,
    name: str,
    concurrency: list[int],
    requests_per_worker: int = 4,
    min_requests: int = 8,
    max_tokens: int = 128,
    usd_per_hour: float | None = None,
    request_timeout: float = 1800,
    log=print,
    headers: dict[str, str] | None = None,
) -> BenchResult:
    prompts = [build_messages(c.question, c.sources) for c in cases]
    result = BenchResult(
        name=name, url=url, model=model, max_tokens=max_tokens, usd_per_hour=usd_per_hour
    )
    async with httpx.AsyncClient(
        base_url=url.rstrip("/"), timeout=request_timeout, headers=headers
    ) as client:
        await one_request(client, model, prompts[0], 8)  # warm-up: load, compile, caches
        for c in concurrency:
            n = max(min_requests, c * requests_per_worker)
            results, wall = await run_level(client, model, prompts, c, n, max_tokens)
            level = summarize_level(c, results, wall, usd_per_hour)
            result.levels.append(level)
            log(
                f"[{name}] c={c:>3} n={n:>3} req/s={level.req_per_s:.2f} "
                f"tok/s={level.output_tok_per_s:.1f} ttft_p50={level.ttft_p50_s:.2f}s "
                f"tpot_p50={level.tpot_p50_ms:.0f}ms p95={level.latency_p95_s:.1f}s "
                f"err={level.errors}"
            )
    return result


# --- Prefill vs decode ---------------------------------------------------------------------
#
# Prefill processes the whole prompt in one forward pass: it is compute-bound and its cost
# grows with prompt length, which shows up as time to first token. Decode then produces
# one token per forward pass and re-reads all the weights and the KV cache each time: it is
# memory-bandwidth-bound, so time per output token barely depends on prompt length but
# the batch can share each weight read. The sweep below holds concurrency at 1 and grows
# the prompt, so TTFT should rise roughly linearly while TPOT stays nearly flat.

FILLER = (
    "Employees receive paid leave according to the policy in force on the first day of the "
    "calendar year, and managers approve requests in the HR portal. "
)


def filler_prompt(approx_tokens: int, salt: str = "") -> list[dict[str, str]]:
    """A prompt of about `approx_tokens` tokens. A unique `salt` at the very start defeats
    vLLM's automatic prefix caching, which would otherwise skip the prefill of any prompt
    it has seen before and make every TTFT look the same."""
    words = FILLER.split()
    n = max(1, int(approx_tokens * 0.75))  # ~0.75 English words per token
    text = " ".join(words[i % len(words)] for i in range(n))
    return [
        {
            "role": "user",
            "content": f"Ref {salt}.\n{text}\n\nIn one sentence, what is this text about?",
        }
    ]


@dataclass(slots=True)
class PrefillPoint:
    target_tokens: int
    prompt_tokens: float
    ttft_s: float
    prefill_tok_per_s: float
    tpot_ms: float
    ttft_repeat_s: float  # the identical prompt sent again: a prefix-cache hit on vLLM


async def prefill_sweep(
    url: str,
    model: str,
    lengths: list[int],
    *,
    repeats: int = 3,
    max_tokens: int = 32,
    headers: dict[str, str] | None = None,
    log=print,
) -> list[PrefillPoint]:
    points = []
    async with httpx.AsyncClient(base_url=url.rstrip("/"), timeout=1800, headers=headers) as c:
        await one_request(c, model, filler_prompt(64), 4)
        for n in lengths:
            rs, again = [], []
            for _ in range(repeats):
                messages = filler_prompt(n, uuid.uuid4().hex)
                rs.append(await one_request(c, model, messages, max_tokens))
                again.append(await one_request(c, model, messages, max_tokens))
            ok = [r for r in rs if r.ok]
            ok_again = [r for r in again if r.ok]
            if not ok:
                continue
            ttft = statistics.median(r.ttft for r in ok)
            prompt = statistics.fmean(r.input_tokens for r in ok)
            tpots = [t for r in ok if (t := r.tpot) is not None]
            p = PrefillPoint(
                n,
                prompt,
                ttft,
                prompt / ttft if ttft else 0.0,
                1000 * statistics.median(tpots) if tpots else 0.0,
                statistics.median(r.ttft for r in ok_again) if ok_again else 0.0,
            )
            points.append(p)
            log(
                f"prefill {p.prompt_tokens:6.0f} tok: ttft {p.ttft_s:.2f}s "
                f"({p.prefill_tok_per_s:.0f} tok/s), same prompt again {p.ttft_repeat_s:.2f}s, "
                f"tpot {p.tpot_ms:.0f} ms"
            )
    return points
