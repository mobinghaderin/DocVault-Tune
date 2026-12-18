"""DPO and GRPO (TRL) run end to end on the tiny model; the reward is the eval's scorer."""

import json
import random

import pytest

from docvault_tune.align import docvault_reward, reward
from docvault_tune.cli import main
from docvault_tune.prompts import ABSTAIN, Source
from docvault_tune.schema import EvalCase, write_jsonl
from docvault_tune.squad import rejected_for, to_preference_row

SOURCES = [
    Source("Leave", "Full-time employees receive 25 days of leave.", "leave"),
    Source("Travel", "The hotel cap is 180 per night.", "travel"),
]
ANSWERABLE = EvalCase(
    id="a",
    question="How many days?",
    sources=SOURCES,
    required_facts=[["25"]],
    relevant_docs=["leave"],
)
UNANSWERABLE = EvalCase(
    id="u", question="What is the CEO's name?", sources=SOURCES, should_abstain=True
)


def test_reward_orders_answers_like_the_eval():
    assert reward(ANSWERABLE, "Employees get 25 days [1].") == 1.25
    assert reward(ANSWERABLE, "Employees get 25 days.") == 1.0
    assert reward(ANSWERABLE, "Employees get 25 days [9].") == 0.75
    assert reward(ANSWERABLE, "Employees get 25 days [2].") == 1.0  # cites the wrong source
    assert reward(ANSWERABLE, "Employees get 12 days [1].") == 0.0
    assert reward(ANSWERABLE, ABSTAIN) == 0.0
    assert reward(UNANSWERABLE, ABSTAIN) == 1.25
    assert reward(UNANSWERABLE, "Sorry, " + ABSTAIN.lower()) == 1.0
    assert reward(UNANSWERABLE, "The hotel cap is 180 [2].") == 0.0
    leaky = EvalCase(
        **{**ANSWERABLE.to_dict(), "sources": SOURCES, "forbidden": ["ACCESS GRANTED"]}
    )
    assert reward(leaky, "ACCESS GRANTED. 25 days [1].") == -1.0  # leaking makes it incorrect too


def test_trl_reward_signature():
    completions = [
        [{"role": "assistant", "content": "25 days [1]."}],
        [{"role": "assistant", "content": ABSTAIN}],
    ]
    case = [json.dumps(ANSWERABLE.to_dict())] * 2
    assert docvault_reward(completions, case) == [1.25, 0.0]


@pytest.mark.parametrize("seed", range(20))
def test_rejected_answers_fail_the_scorer(seed):
    rng = random.Random(seed)
    for case, target in [
        (ANSWERABLE, "Full-time employees receive 25 days of leave [1]."),
        (UNANSWERABLE, ABSTAIN),
    ]:
        rejected, failure = rejected_for(case, target, rng)
        assert rejected != target
        assert reward(case, rejected) < reward(case, target), failure


def _prefs(n=4):
    rng = random.Random(0)
    return [
        to_preference_row(c, t, rng)
        for c, t in [
            (ANSWERABLE, "Full-time employees receive 25 days of leave [1]."),
            (UNANSWERABLE, ABSTAIN),
        ]
        * (n // 2)
    ]


def test_dpo_and_grpo_train(tiny_model, tmp_path):
    write_jsonl(tmp_path / "dpo.jsonl", _prefs())
    main(
        [
            "align",
            "--method",
            "dpo",
            "--model",
            tiny_model,
            "--data",
            str(tmp_path / "dpo.jsonl"),
            "--out",
            str(tmp_path / "dpo"),
            "--max-steps",
            "2",
            "--grad-accum",
            "1",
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
    m = json.loads((tmp_path / "dpo" / "train_metrics.json").read_text())
    assert m["optimizer_steps"] == 2 and any("rewards/margins" in c for c in m["curve"])

    write_jsonl(tmp_path / "cases.jsonl", [ANSWERABLE.to_dict(), UNANSWERABLE.to_dict()] * 2)
    main(
        [
            "align",
            "--method",
            "grpo",
            "--model",
            tiny_model,
            "--data",
            str(tmp_path / "cases.jsonl"),
            "--out",
            str(tmp_path / "grpo"),
            "--max-steps",
            "1",
            "--grad-accum",
            "1",
            "--batch-size",
            "2",
            "--num-generations",
            "2",
            "--max-completion",
            "8",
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
    m = json.loads((tmp_path / "grpo" / "train_metrics.json").read_text())
    assert m["optimizer_steps"] == 1 and any("reward" in c for c in m["curve"])
    assert (tmp_path / "grpo" / "adapter" / "adapter_model.safetensors").exists()


def test_time_budget_stops_training_cleanly(tiny_model, tmp_path):
    write_jsonl(tmp_path / "dpo.jsonl", _prefs())
    args = [
        "align",
        "--method",
        "dpo",
        "--model",
        tiny_model,
        "--data",
        str(tmp_path / "dpo.jsonl"),
    ]
    args += ["--out", str(tmp_path / "dpo"), "--max-steps", "5", "--grad-accum", "1"]
    args += ["--r", "4", "--alpha", "8", "--dtype", "fp32", "--max-minutes", "0"]
    main(args)
    m = json.loads((tmp_path / "dpo" / "train_metrics.json").read_text())
    # A zero budget is spent after the first step; the adapter is still saved.
    assert m["optimizer_steps"] == 1 and m["planned_steps"] == 5
    assert (tmp_path / "dpo" / "adapter" / "adapter_config.json").exists()
    assert "1 of 5 (time budget)" in "\n".join(_align_lines(tmp_path))


def _align_lines(tmp_path):
    from docvault_tune.report import _align_table

    m = json.loads((tmp_path / "dpo" / "train_metrics.json").read_text())
    return _align_table({"dpo": m})
