"""Semantic caching, and the trap in it.

A semantic cache embeds each question and, when a new question is "close enough" (cosine
similarity above a threshold), returns the stored answer instead of calling the model. It
looks like free latency and cost savings. The trap: embeddings measure topic, not meaning.
"How much parental leave does the *primary* caregiver get?" and "...the *secondary*
caregiver..." are nearly identical vectors with different answers (20 weeks vs 8), while a
genuine paraphrase with different words can score lower. So there is often no threshold
that serves paraphrases without also serving wrong answers.

`evaluate_pairs` measures exactly that on hand-labelled DocVault question pairs: for each
threshold, the share of true paraphrases served from cache (the saving) and the share of
near-misses served from cache (a wrong answer shown to a user, with a source citation that
makes it look trustworthy).

Safer patterns, also implemented here:

* scope every entry by tenant and corpus version, so one customer's answer is never served
  to another and an answer never outlives the documents it was built from;
* cache on a normalised exact key, which is safe but rarely hits;
* cache the expensive, question-independent work (embeddings, retrieval results) and let
  the model answer the actual question, which keeps most of the latency win.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Embed = Callable[[Sequence[str]], np.ndarray]


def normalize_question(q: str) -> str:
    q = unicodedata.normalize("NFKC", q).lower()
    q = re.sub(r"[^\w\s€$%-]", " ", q)
    return re.sub(r"\s+", " ", q).strip()


class HFEmbedder:
    """Mean-pooled, L2-normalised sentence embeddings from any HF encoder.

    Default: sentence-transformers/all-MiniLM-L6-v2 (384 dims), loaded with plain
    transformers so no extra dependency is needed.
    """

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from transformers import AutoModel, AutoTokenizer

        self.name = model
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).eval()

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        batch = self.tok(list(texts), padding=True, truncation=True, return_tensors="pt")
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        vecs = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        vecs = torch.nn.functional.normalize(vecs, dim=-1)
        return vecs.float().numpy()


@dataclass(slots=True)
class Entry:
    scope: tuple[str, str]  # (tenant, corpus version)
    question: str
    vector: np.ndarray
    answer: Any


@dataclass(slots=True)
class Hit:
    answer: Any
    similarity: float
    cached_question: str


@dataclass
class SemanticCache:
    embed: Embed
    threshold: float = 0.9
    exact_only: bool = False
    entries: list[Entry] = field(default_factory=list)

    def get(self, question: str, *, tenant: str, corpus_version: str) -> Hit | None:
        scope = (tenant, corpus_version)
        candidates = [e for e in self.entries if e.scope == scope]
        if not candidates:
            return None
        if self.exact_only:
            key = normalize_question(question)
            for e in candidates:
                if normalize_question(e.question) == key:
                    return Hit(e.answer, 1.0, e.question)
            return None
        v = self.embed([question])[0]
        sims = np.array([float(e.vector @ v) for e in candidates])
        best = int(sims.argmax())
        if sims[best] < self.threshold:
            return None
        return Hit(candidates[best].answer, float(sims[best]), candidates[best].question)

    def put(self, question: str, answer: Any, *, tenant: str, corpus_version: str) -> None:
        v = self.embed([question])[0]
        self.entries.append(Entry((tenant, corpus_version), question, v, answer))


def evaluate_pairs(
    pairs: list[dict[str, Any]], embed: Embed, thresholds: Sequence[float]
) -> dict[str, Any]:
    """For each threshold: paraphrases served (good) vs near-misses served (wrong answer)."""
    a = embed([p["a"] for p in pairs])
    b = embed([p["b"] for p in pairs])
    sims = (a * b).sum(axis=1)
    same = np.array([bool(p["same_answer"]) for p in pairs])
    rows = []
    for t in thresholds:
        served = sims >= t
        rows.append(
            {
                "threshold": float(t),
                "paraphrase_hit_rate": float(served[same].mean()) if same.any() else 0.0,
                "wrong_answer_rate": float(served[~same].mean()) if (~same).any() else 0.0,
            }
        )
    exact = np.array([normalize_question(p["a"]) == normalize_question(p["b"]) for p in pairs])
    safe = [r for r in rows if r["wrong_answer_rate"] == 0.0]
    ranked = np.argsort(-sims)
    return {
        "pairs": len(pairs),
        "paraphrases": int(same.sum()),
        "near_misses": int((~same).sum()),
        "similarity": {
            "paraphrase_mean": float(sims[same].mean()),
            "paraphrase_min": float(sims[same].min()),
            "near_miss_mean": float(sims[~same].mean()),
            "near_miss_max": float(sims[~same].max()),
        },
        "thresholds": rows,
        "best_safe_threshold": min(safe, key=lambda r: r["threshold"]) if safe else None,
        "exact_match": {
            "paraphrase_hit_rate": float(exact[same].mean()),
            "wrong_answer_rate": float(exact[~same].mean()),
        },
        "most_similar_near_misses": [
            {"a": pairs[i]["a"], "b": pairs[i]["b"], "similarity": round(float(sims[i]), 3)}
            for i in ranked
            if not same[i]
        ][:5],
        "least_similar_paraphrases": [
            {"a": pairs[i]["a"], "b": pairs[i]["b"], "similarity": round(float(sims[i]), 3)}
            for i in ranked[::-1]
            if same[i]
        ][:3],
    }
