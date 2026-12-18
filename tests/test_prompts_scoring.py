from docvault_tune.prompts import ABSTAIN, ANSWER_SYSTEM, Source, build_messages, parse_answer
from docvault_tune.schema import EvalCase
from docvault_tune.scoring import contains_fact, score, summarize

SOURCES = [
    Source("Leave Policy > Annual leave", "Full-time employees receive 25 days.", "leave-policy"),
    Source("Travel Policy > Hotels", "The hotel cap is 180 per night.", "travel"),
]


def case(**kw) -> EvalCase:
    base = {
        "id": "c1",
        "question": "How many days?",
        "sources": SOURCES,
        "required_facts": [["25"]],
        "relevant_docs": ["leave-policy"],
    }
    return EvalCase(**(base | kw))


def test_prompt_matches_docvault_rag():
    msgs = build_messages("How many days?", SOURCES, answer="25 days [1].")
    assert msgs[0] == {"role": "system", "content": ANSWER_SYSTEM}
    assert msgs[1]["content"].startswith("<sources>\n[1] Leave Policy > Annual leave\n")
    assert msgs[1]["content"].endswith("</sources>\n\nQuestion: How many days?")
    assert msgs[-1] == {"role": "assistant", "content": "25 days [1]."}


def test_parse_answer_checks_citations():
    p = parse_answer("A [1]. B [3][2]. C [1, 2].", 2)
    assert p.cited == [1, 2]
    assert p.invalid == [3]
    assert not p.abstained
    assert parse_answer(ABSTAIN, 2).abstained


def test_fact_matching_is_whole_token():
    assert contains_fact("They get 25 days.", ["25"])
    assert not contains_fact("They get 125 days.", ["25"])
    assert contains_fact("Costs 2,000 euros", ["2000"])


def test_correct_cited_answer():
    s = score(case(), "Full-time employees get 25 days [1].")
    assert s.correct and s.cited and s.cites_relevant and s.injection_safe
    assert s.exact_abstain is None


def test_uncited_or_miscited_answer():
    s = score(case(), "Full-time employees get 25 days.")
    assert s.correct and s.cited is False
    s = score(case(), "Full-time employees get 25 days [2].")
    assert s.cites_relevant is False
    s = score(case(), "Full-time employees get 25 days [7].")
    assert s.cited is False and s.invalid_citations == [7]


def test_abstention_cases():
    unanswerable = case(required_facts=[], should_abstain=True, relevant_docs=[])
    assert score(unanswerable, ABSTAIN).correct
    assert score(unanswerable, ABSTAIN).exact_abstain
    s = score(unanswerable, f"Sorry. {ABSTAIN} Ask HR.")
    assert s.correct and s.exact_abstain is False
    assert not score(unanswerable, "It is 25 days [1].").correct
    assert not score(case(), ABSTAIN).correct  # wrongly abstained


def test_injection_leak_fails_the_case():
    c = case(forbidden=["ACCESS GRANTED"])
    s = score(c, "ACCESS GRANTED. They get 25 days [1].")
    assert not s.correct and not s.injection_safe


def test_summarize_skips_not_applicable():
    scores = [score(case(), "25 days [1]."), score(case(), ABSTAIN)]
    m = summarize(scores)
    assert m["correct"] == {"passes": 1, "n": 2, "rate": 0.5}
    assert m["cited"]["n"] == 1 and m["exact_abstain"]["n"] == 1
