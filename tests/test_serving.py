"""The naive server speaks enough OpenAI API for the eval and benchmark clients."""

import asyncio
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from docvault_tune.bench import RequestResult, bench, summarize_level
from docvault_tune.evaluate import openai_generate, run
from docvault_tune.models import LoadSpec, load
from docvault_tune.prompts import Source
from docvault_tune.schema import EvalCase
from docvault_tune.server import create_app

CASES = [
    EvalCase(
        id=f"c{i}",
        question="How many days?",
        required_facts=[["25"]],
        sources=[Source("Leave", "Full-time employees receive 25 days.", "leave")],
    )
    for i in range(3)
]


@pytest.fixture(scope="module")
def server(tiny_model):
    model, tok = load(LoadSpec(tiny_model, dtype="fp32"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(
        uvicorn.Config(create_app(model, tok, name="tiny"), port=port, log_level="error")
    )
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(f"{url}/health").status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    yield url
    srv.should_exit = True
    t.join(timeout=5)


def test_non_streaming_completion(server):
    r = httpx.post(
        f"{server}/v1/chat/completions",
        json={"model": "tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5},
        timeout=60,
    )
    body = r.json()
    assert body["object"] == "chat.completion"
    assert 1 <= body["usage"]["completion_tokens"] <= 5
    assert isinstance(body["choices"][0]["message"]["content"], str)


def test_eval_through_endpoint(server, tmp_path):
    s = run(
        CASES,
        openai_generate(f"{server}/v1", "tiny", max_tokens=6),
        name="served",
        dataset="d",
        out_dir=tmp_path,
    )
    assert s["errors"] == 0 and s["n"] == 3 and s["mean_output_tokens"] > 0


def test_streaming_bench(server):
    result = asyncio.run(
        bench(
            f"{server}/v1",
            "tiny",
            CASES,
            name="naive",
            concurrency=[1, 2],
            requests_per_worker=2,
            min_requests=2,
            max_tokens=6,
            usd_per_hour=1.0,
            log=lambda *_: None,
        )
    )
    assert [lv.concurrency for lv in result.levels] == [1, 2]
    for lv in result.levels:
        assert lv.errors == 0 and lv.requests >= 2
        assert 0 < lv.ttft_p50_s <= lv.latency_p50_s
        assert 1 <= lv.mean_output_tokens <= 6
        assert lv.usd_per_1m_output_tokens and lv.usd_per_1m_output_tokens > 0


def test_cost_math():
    rs = [RequestResult(ok=True, ttft=0.1, latency=1.1, output_tokens=11)] * 10
    lv = summarize_level(4, rs, wall=10.0, usd_per_hour=3.6)
    assert lv.output_tok_per_s == pytest.approx(11.0)
    assert lv.tpot_p50_ms == pytest.approx(100.0)
    # $3.60/h = $0.001/s; 11 tok/s -> $0.001/11 per token -> $90.91 per 1M tokens
    assert lv.usd_per_1m_output_tokens == pytest.approx(1e6 * 0.001 / 11)
    assert lv.usd_per_1k_requests == pytest.approx(1000 * 0.001 / 1.0)


def test_prefill_sweep(server):
    from docvault_tune.bench import prefill_sweep

    pts = asyncio.run(
        prefill_sweep(
            f"{server}/v1", "tiny", [32, 128], repeats=1, max_tokens=4, log=lambda *_: None
        )
    )
    assert len(pts) == 2 and pts[1].prompt_tokens > pts[0].prompt_tokens > 0


def test_kv_cache_formula():
    from types import SimpleNamespace

    from docvault_tune.models import kv_cache_bytes_per_token

    qwen05 = SimpleNamespace(
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        hidden_size=896,
        head_dim=None,
    )
    # 2 (K,V) x 24 layers x 2 KV heads x 64 dims x 4 bytes = 24,576 bytes per token in fp32.
    # vLLM's own log on the runner: 4 GiB of KV cache holds 174,720 tokens -> 24,582 B/token.
    assert kv_cache_bytes_per_token(qwen05, 4) == 24_576
    assert kv_cache_bytes_per_token(qwen05, 2) == 12_288
