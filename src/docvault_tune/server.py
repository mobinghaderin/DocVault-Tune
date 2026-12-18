"""A naive OpenAI-compatible server around transformers' generate(): the baseline vLLM beats.

It serves one request at a time behind a lock, which is what a hand-rolled Flask/FastAPI
wrapper around `model.generate()` does in practice. Requests queue, so latency grows
linearly with load and throughput stays flat. vLLM's continuous batching and paged KV
cache are what this baseline lacks; the benchmark puts numbers on the difference.

Implements just enough of the API for the eval and benchmark clients: `GET /v1/models`
and `POST /v1/chat/completions`, with streaming (SSE) and token usage.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from typing import Any

import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import TextIteratorStreamer


class ChatRequest(BaseModel):
    model: str = "model"
    messages: list[dict[str, str]]
    max_tokens: int = 192
    temperature: float = 0.0
    stream: bool = False
    stream_options: dict[str, Any] | None = None


def create_app(model, tokenizer, *, name: str = "docvault-tune") -> FastAPI:
    app = FastAPI(title="DocVault Tune naive server")
    lock = asyncio.Lock()

    def encode(messages: list[dict[str, str]]) -> torch.Tensor:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids

    def kwargs(ids: torch.Tensor, req: ChatRequest) -> dict[str, Any]:
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "max_new_tokens": req.max_tokens,
            "do_sample": False,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        }

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": name, "object": "model"}]}

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest):
        rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        ids = encode(req.messages)
        n_in = int(ids.shape[1])
        if not req.stream:
            async with lock:
                out = await asyncio.to_thread(_generate, model, kwargs(ids, req))
            new = out[0, n_in:]
            text = tokenizer.decode(new, skip_special_tokens=True).strip()
            return {
                "id": rid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": n_in,
                    "completion_tokens": int(new.shape[0]),
                    "total_tokens": n_in + int(new.shape[0]),
                },
            }

        async def events():
            async with lock:
                streamer = TextIteratorStreamer(
                    tokenizer, skip_prompt=True, skip_special_tokens=True
                )
                counter = _Counter()
                thread = threading.Thread(
                    target=_generate,
                    args=(model, {**kwargs(ids, req), "streamer": _Tee(streamer, counter)}),
                )
                thread.start()
                it = iter(streamer)
                while True:
                    piece = await asyncio.to_thread(next, it, None)
                    if piece is None:
                        break
                    if piece:
                        yield _sse(rid, name, {"content": piece})
                thread.join()
                yield _sse(rid, name, {}, finish="stop")
                if (req.stream_options or {}).get("include_usage"):
                    usage = {
                        "prompt_tokens": n_in,
                        "completion_tokens": counter.n,
                        "total_tokens": n_in + counter.n,
                    }
                    yield (
                        "data: "
                        + json.dumps(
                            {
                                "id": rid,
                                "object": "chat.completion.chunk",
                                "model": name,
                                "choices": [],
                                "usage": usage,
                            }
                        )
                        + "\n\n"
                    )
                yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


@torch.inference_mode()
def _generate(model, kwargs: dict[str, Any]) -> torch.Tensor:
    return model.generate(**kwargs)


class _Counter:
    def __init__(self) -> None:
        self.n = 0
        self.first = True


class _Tee:
    """Counts generated tokens while forwarding them to the text streamer."""

    def __init__(self, streamer: TextIteratorStreamer, counter: _Counter) -> None:
        self.streamer = streamer
        self.counter = counter

    def put(self, value: torch.Tensor) -> None:
        if self.counter.first:  # generate() first puts the prompt; skip_prompt drops it
            self.counter.first = False
        else:
            self.counter.n += int(value.numel())
        self.streamer.put(value)

    def end(self) -> None:
        self.streamer.end()


def _sse(rid: str, name: str, delta: dict[str, str], finish: str | None = None) -> str:
    chunk = {
        "id": rid,
        "object": "chat.completion.chunk",
        "model": name,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return "data: " + json.dumps(chunk) + "\n\n"
