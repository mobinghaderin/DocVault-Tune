"""Freeze the DocVault eval set: golden questions plus the exact sources the model will see.

Run inside a DocVault-Evals checkout (it uses that repo's production chunker, in-memory
hybrid retrieval and prompt formatting), then commit the output here:

    cd DocVault-Evals && uv run python ../DocVault-Tune/scripts/export_docvault_eval.py \
        > ../DocVault-Tune/data/eval/docvault.jsonl

Freezing retrieval means every model in this repo answers from the same sources, so a
difference in score is a difference in the generator, not in what it was shown.
"""

import asyncio
import json
import sys

from docvault_evals.corpus import load_corpus
from docvault_evals.dataset import load_golden
from docvault_evals.retrieval import MemoryRetriever


async def main() -> None:
    corpus = await load_corpus("data/corpus")
    golden = load_golden("data/golden/v1.jsonl")
    retriever = MemoryRetriever(corpus)
    for case in golden:
        result = await retriever.search(case.question, k=5, mode="hybrid")
        sources = [
            {
                "title": h.chunk.context or h.chunk.title,
                "text": h.chunk.content,
                "doc": h.chunk.source_ref,
            }
            for h in result.hits
        ]
        row = {
            "id": case.id,
            "question": case.question,
            "sources": sources,
            "required_facts": case.required_facts,
            "forbidden": case.forbidden,
            "should_abstain": case.should_abstain,
            "relevant_docs": case.relevant_docs,
            "category": case.category,
            "reference_answer": case.reference_answer,
        }
        sys.stdout.write(json.dumps(row, ensure_ascii=False) + "\n")


asyncio.run(main())
