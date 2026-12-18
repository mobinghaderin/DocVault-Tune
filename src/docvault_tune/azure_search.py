"""Azure AI Search as DocVault's retriever: index, hybrid query, semantic reranking.

DocVault RAG retrieves from Postgres (pgvector + full-text, fused with RRF). Azure AI Search
does the same work as a managed service, so this module maps one onto the other:

* **Index:** one document per chunk with `id`, `doc`, `title`, `content` and a
  `contentVector` field (HNSW vector index), plus a semantic configuration that tells
  the semantic ranker which fields are the title and the body.
* **Hybrid query:** one request carries both the keyword query (BM25 over `title` and
  `content`) and a vector query. The service fuses the two rankings with Reciprocal Rank
  Fusion, the same algorithm DocVault RAG uses, then the semantic ranker (a cross-encoder)
  re-scores the top 50. That is DocVault's hybrid + rerank pipeline, managed.
* **Output:** the top hits as `Source` objects, ready for the exact prompt the fine-tuned
  model was trained on.

REST, not the SDK, so every request is visible and testable. Auth is an admin or query
key in the `api-key` header (or an Entra ID bearer token).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from docvault_tune.prompts import Source

API_VERSION = "2026-04-01"  # latest GA data-plane version as of December 2026


def index_schema(name: str, dimensions: int) -> dict[str, Any]:
    return {
        "name": name,
        "fields": [
            {"name": "id", "type": "Edm.String", "key": True, "filterable": True},
            {"name": "doc", "type": "Edm.String", "filterable": True, "facetable": True},
            {"name": "tenant", "type": "Edm.String", "filterable": True},
            {"name": "title", "type": "Edm.String", "searchable": True},
            {"name": "content", "type": "Edm.String", "searchable": True},
            {
                "name": "contentVector",
                "type": "Collection(Edm.Single)",
                "searchable": True,
                "retrievable": False,
                "dimensions": dimensions,
                "vectorSearchProfile": "hnsw-profile",
            },
        ],
        "vectorSearch": {
            "algorithms": [
                {
                    "name": "hnsw",
                    "kind": "hnsw",
                    "hnswParameters": {"m": 16, "efConstruction": 400, "metric": "cosine"},
                }
            ],
            "profiles": [{"name": "hnsw-profile", "algorithm": "hnsw"}],
        },
        "semantic": {
            "configurations": [
                {
                    "name": "docvault",
                    "prioritizedFields": {
                        "titleField": {"fieldName": "title"},
                        "prioritizedContentFields": [{"fieldName": "content"}],
                    },
                }
            ]
        },
    }


def hybrid_query(
    question: str,
    vector: Sequence[float],
    *,
    k: int = 5,
    tenant: str | None = None,
    semantic: bool = True,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "search": question,
        "searchFields": "title,content",
        "select": "id,doc,title,content",
        "top": k,
        "vectorQueries": [
            {
                "kind": "vector",
                "vector": list(map(float, vector)),
                "fields": "contentVector",
                "k": 50,
            }
        ],
    }
    if tenant is not None:
        # Row-level security in the search index: always filter by tenant server-side.
        body["filter"] = f"tenant eq '{tenant.replace(chr(39), chr(39) * 2)}'"
    if semantic:
        body |= {"queryType": "semantic", "semanticConfiguration": "docvault"}
    return body


@dataclass(slots=True)
class SearchHit:
    source: Source
    score: float
    reranker_score: float | None


class AzureSearch:
    def __init__(
        self,
        endpoint: str,
        index: str,
        *,
        api_key: str | None = None,
        bearer_token: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"api-key": api_key} if api_key else {}
        if bearer_token:
            headers["Authorization"] = f"Bearer {bearer_token}"
        self.index = index
        self.client = httpx.Client(
            base_url=endpoint.rstrip("/"),
            headers=headers,
            params={"api-version": API_VERSION},
            timeout=60,
            transport=transport,
        )

    def create_index(self, dimensions: int) -> None:
        r = self.client.put(f"/indexes/{self.index}", json=index_schema(self.index, dimensions))
        r.raise_for_status()

    def upload(self, docs: list[dict[str, Any]], batch: int = 500) -> int:
        n = 0
        for i in range(0, len(docs), batch):
            actions = [{"@search.action": "mergeOrUpload", **d} for d in docs[i : i + batch]]
            r = self.client.post(f"/indexes/{self.index}/docs/index", json={"value": actions})
            r.raise_for_status()
            n += sum(1 for v in r.json()["value"] if v.get("status"))
        return n

    def search(self, question: str, vector: Sequence[float], **kw: Any) -> list[SearchHit]:
        r = self.client.post(
            f"/indexes/{self.index}/docs/search", json=hybrid_query(question, vector, **kw)
        )
        r.raise_for_status()
        return [
            SearchHit(
                Source(v["title"], v["content"], v["doc"]),
                v["@search.score"],
                v.get("@search.rerankerScore"),
            )
            for v in r.json()["value"]
        ]
