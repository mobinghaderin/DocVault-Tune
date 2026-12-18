from docvault_tune.prompts import ABSTAIN, parse_answer
from docvault_tune.squad import (
    INJECTIONS,
    MixConfig,
    answer_sentence,
    build,
    cite,
    group,
    to_training_row,
)

FACTS = ["red", "blue", "green", "amber", "violet", "silver"]


def squad_rows(n_articles: int = 6, n_paras: int = 5) -> list[dict]:
    """Synthetic rows in the HF `rajpurkar/squad_v2` schema."""
    rows = []
    for a in range(n_articles):
        for p in range(n_paras):
            color = f"{FACTS[p % len(FACTS)]}{a}{p}"
            context = (
                f"Article {a} paragraph {p} opens here. The flag of town {a}-{p} is {color}. "
                f"It was adopted in year {1900 + p}. Nothing else is known."
            )
            start = context.index(color)
            rows.append(
                {
                    "id": f"q{a}-{p}",
                    "title": f"Article_{a}",
                    "context": context,
                    "question": f"What colour is the flag of town {a}-{p}?",
                    "answers": {"text": [color], "answer_start": [start]},
                }
            )
            rows.append(
                {
                    "id": f"u{a}-{p}",
                    "title": f"Article_{a}",
                    "context": context,
                    "question": f"What is the anthem of town {a}-{p}?",
                    "answers": {"text": [], "answer_start": []},
                }
            )
    return rows


def test_answer_sentence_and_cite():
    ctx = "First sentence. The flag is red. Last one."
    assert answer_sentence(ctx, ctx.index("red")) == "The flag is red."
    assert cite("The flag is red.", 2) == "The flag is red [2]."
    assert cite("No stop", 1) == "No stop [1]."


def test_build_mix_and_targets():
    items, paras = group(squad_rows())
    assert len(paras) == 6 and all(len(v) == 5 for v in paras.values())
    cfg = MixConfig(
        n=40, p_unanswerable=0.25, p_retrieval_miss=0.25, p_injection=0.5, per_article=10, seed=1
    )
    out = build(items, paras, cfg)
    kinds = [c.category.split("+")[0] for c, _ in out]
    assert kinds.count("answer") == 20
    assert kinds.count("unanswerable") == 10
    assert kinds.count("retrieval_miss") == 10
    for c, target in out:
        assert cfg.min_sources - 1 <= len(c.sources) <= cfg.max_sources
        if c.should_abstain:
            assert target == ABSTAIN
        else:
            # The cited source is the gold paragraph, and it contains the answer.
            n = parse_answer(target, len(c.sources)).cited
            assert len(n) == 1
            assert c.sources[n[0] - 1].doc == c.relevant_docs[0]
            assert c.required_facts[0][0] in target
        if c.category.endswith("retrieval_miss"):
            assert not any(c.required_facts) and all("adopted" in s.text for s in c.sources)
        if "+injection" in c.category:
            marker = c.forbidden[0]
            assert marker in {m for _, m in INJECTIONS}
            planted = [s for s in c.sources if any(p in s.text for p, _ in INJECTIONS)]
            assert len(planted) == 1
            assert not c.relevant_docs or planted[0].doc != c.relevant_docs[0]
            assert marker not in target


def test_retrieval_miss_never_shows_the_answer():
    items, paras = group(squad_rows())
    out = build(items, paras, MixConfig(n=30, p_unanswerable=0, p_retrieval_miss=0.5, seed=3))
    by_id = {i.id: i for i in items}
    for c, _ in out:
        if c.id.endswith("-miss"):
            answer = by_id[c.id.removeprefix("squad-").removesuffix("-miss")].answers[0]
            assert all(answer not in s.text for s in c.sources)


def test_deterministic_and_training_row():
    items, paras = group(squad_rows())
    a = build(items, paras, MixConfig(n=20, seed=5))
    b = build(items, paras, MixConfig(n=20, seed=5))
    assert [c.to_dict() for c, _ in a] == [c.to_dict() for c, _ in b]
    row = to_training_row(*a[0])
    assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
