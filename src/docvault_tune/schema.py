"""Eval cases and JSONL helpers shared by every command."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from docvault_tune.prompts import Source


@dataclass(slots=True)
class EvalCase:
    id: str
    question: str
    sources: list[Source]
    required_facts: list[list[str]] = field(default_factory=list)
    forbidden: list[str] = field(default_factory=list)
    should_abstain: bool = False
    relevant_docs: list[str] = field(default_factory=list)
    category: str = "factual"
    reference_answer: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EvalCase:
        d = dict(d)
        d["sources"] = [Source(**s) for s in d["sources"]]
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_cases(path: str | Path, limit: int | None = None) -> list[EvalCase]:
    cases = [EvalCase.from_dict(d) for d in read_jsonl(path)]
    return cases[:limit] if limit else cases
