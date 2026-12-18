"""Azure AI Search and Azure AI Foundry clients, against a mock transport (no subscription)."""

import json

import httpx

from docvault_tune.azure_search import API_VERSION, AzureSearch, hybrid_query, index_schema


def test_index_schema_has_vector_and_semantic_config():
    s = index_schema("docvault", 384)
    vec = next(f for f in s["fields"] if f["name"] == "contentVector")
    assert vec["dimensions"] == 384 and vec["vectorSearchProfile"] == "hnsw-profile"
    assert s["vectorSearch"]["profiles"][0]["algorithm"] == "hnsw"
    assert (
        s["semantic"]["configurations"][0]["prioritizedFields"]["titleField"]["fieldName"]
        == "title"
    )


def test_hybrid_query_filters_tenant_and_escapes_quotes():
    q = hybrid_query("leave days", [0.1, 0.2], k=5, tenant="o'brien")
    assert q["filter"] == "tenant eq 'o''brien'"
    assert q["vectorQueries"][0]["fields"] == "contentVector"
    assert q["queryType"] == "semantic" and q["top"] == 5


def test_client_requests_and_parses_hits():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.url.params["api-version"] == API_VERSION
        assert request.headers["api-key"] == "k"
        if request.url.path.endswith("/docs/search"):
            return httpx.Response(
                200,
                json={
                    "value": [
                        {
                            "id": "1",
                            "doc": "leave-policy",
                            "title": "Leave Policy > Annual leave",
                            "content": "Full-time employees receive 25 days.",
                            "@search.score": 0.03,
                            "@search.rerankerScore": 2.9,
                        }
                    ]
                },
            )
        if request.url.path.endswith("/docs/index"):
            n = len(json.loads(request.content)["value"])
            return httpx.Response(
                200, json={"value": [{"key": str(i), "status": True} for i in range(n)]}
            )
        return httpx.Response(201, json={})

    az = AzureSearch(
        "https://svc.search.windows.net",
        "docvault",
        api_key="k",
        transport=httpx.MockTransport(handler),
    )
    az.create_index(384)
    assert (
        az.upload(
            [{"id": "1", "doc": "d", "title": "t", "content": "c", "contentVector": [0.0] * 384}]
        )
        == 1
    )
    hits = az.search("annual leave", [0.0] * 384, k=5)
    assert hits[0].source.doc == "leave-policy" and hits[0].reranker_score == 2.9
    assert [r.method for r in seen] == ["PUT", "POST", "POST"]
    assert seen[0].url.path == "/indexes/docvault"


def test_foundry_endpoint_uses_openai_v1_with_bearer(monkeypatch):
    """Azure AI Foundry serves deployments on an OpenAI-compatible /openai/v1 route."""
    from docvault_tune import evaluate

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["model"] = json.loads(request.content)["model"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "25 days [1]."}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )

    real = httpx.Client
    monkeypatch.setattr(
        evaluate.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )
    gen = evaluate.openai_generate(
        "https://acct.services.ai.azure.com/openai/v1",
        "docvault-tune",
        headers={"Authorization": "Bearer tok"},
    )
    out = gen([{"role": "user", "content": "hi"}])
    assert out.text == "25 days [1]."
    assert captured == {
        "url": "https://acct.services.ai.azure.com/openai/v1/chat/completions",
        "auth": "Bearer tok",
        "model": "docvault-tune",
    }
