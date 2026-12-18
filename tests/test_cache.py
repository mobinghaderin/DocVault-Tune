import numpy as np

from docvault_tune.cache import SemanticCache, evaluate_pairs, normalize_question


class FixedVocab:
    def __init__(self, corpus):
        self.vocab = sorted({w for t in corpus for w in normalize_question(t).split()})

    def __call__(self, texts):
        v = np.array(
            [[normalize_question(t).split().count(w) for w in self.vocab] for t in texts], float
        )
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


PRIMARY = "How much parental leave does the primary caregiver get?"
SECONDARY = "How much parental leave does the secondary caregiver get?"
PARAPHRASE = "How many weeks of leave can the primary caregiver take?"


def test_near_miss_is_more_similar_than_paraphrase():
    """The trap in one assertion: the wrong question looks closer than the right one."""
    embed = FixedVocab([PRIMARY, SECONDARY, PARAPHRASE])
    v = embed([PRIMARY, SECONDARY, PARAPHRASE])
    assert v[0] @ v[1] > v[0] @ v[2]


def test_cache_serves_the_wrong_answer_and_scopes_tenants():
    embed = FixedVocab([PRIMARY, SECONDARY, PARAPHRASE])
    cache = SemanticCache(embed, threshold=0.8)
    cache.put(PRIMARY, "20 weeks [1]", tenant="acme", corpus_version="v1")
    hit = cache.get(SECONDARY, tenant="acme", corpus_version="v1")
    assert hit is not None and hit.answer == "20 weeks [1]"  # wrong: the answer is 8 weeks
    assert cache.get(SECONDARY, tenant="globex", corpus_version="v1") is None  # other tenant
    assert cache.get(PRIMARY, tenant="acme", corpus_version="v2") is None  # docs changed

    exact = SemanticCache(embed, exact_only=True)
    exact.put(PRIMARY, "20 weeks [1]", tenant="acme", corpus_version="v1")
    assert exact.get(SECONDARY, tenant="acme", corpus_version="v1") is None
    assert exact.get(PRIMARY.upper() + "  ", tenant="acme", corpus_version="v1") is not None


def test_evaluate_pairs():
    pairs = [
        {"a": PRIMARY, "b": PARAPHRASE, "same_answer": True},
        {"a": PRIMARY, "b": SECONDARY, "same_answer": False},
    ]
    embed = FixedVocab([PRIMARY, SECONDARY, PARAPHRASE])
    r = evaluate_pairs(pairs, embed, [0.5, 0.95])
    low, high = r["thresholds"]
    assert low["paraphrase_hit_rate"] == 1.0 and low["wrong_answer_rate"] == 1.0
    assert high["paraphrase_hit_rate"] == 0.0 and high["wrong_answer_rate"] == 0.0
    assert r["similarity"]["near_miss_max"] > r["similarity"]["paraphrase_min"]
    assert r["exact_match"] == {"paraphrase_hit_rate": 0.0, "wrong_answer_rate": 0.0}


def test_committed_pairs_file():
    import json
    from pathlib import Path

    rows = [json.loads(line) for line in Path("data/cache/pairs.jsonl").read_text().splitlines()]
    assert len(rows) == 48 and sum(r["same_answer"] for r in rows) == 24
