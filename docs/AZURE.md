# Running DocVault Tune on Azure

Everything in this repo runs on a laptop or a CPU GitHub runner. This page maps each piece
onto Azure for a production deployment: Azure AI Foundry for the model, Azure AI Search for
retrieval. The client code for both is in the repo and covered by tests against mock
transports; it has not been run against a live subscription.

## Azure AI Foundry: the model

Foundry exposes every deployment, Microsoft-hosted or partner models alike, on an
OpenAI-compatible route, so the eval and the load test work against it unchanged:

```bash
export FOUNDRY_TOKEN=...   # an API key, or an Entra ID token for https://ai.azure.com/.default
uv run docvault-tune eval --backend openai \
  --url https://<account>.services.ai.azure.com/openai/v1 --api-key-env FOUNDRY_TOKEN \
  --model <deployment-name> --name foundry --dataset data/eval/docvault.jsonl --out runs/eval/foundry/docvault
uv run docvault-tune bench --url https://<account>.services.ai.azure.com/openai/v1 \
  --api-key-env FOUNDRY_TOKEN --model <deployment-name> --name foundry --out runs/bench/foundry.json
```

The deployment name goes in the `model` field. There is no `api-version` on the `/openai/v1`
route.

Three ways to get the fine-tuned model into Foundry, cheapest first:

| Option | What you deploy | Billing | Fit for DocVault Tune |
|---|---|---|---|
| Serverless API of a catalog model | A Microsoft- or partner-hosted model (e.g. Claude, Llama) | Per token | The "API" side of the self-host vs API comparison. Claude models cost the same as on Anthropic's API. |
| Managed compute, LoRA adapter | An adapter registered against a matching catalog base model and a LoRA-enabled deployment template | Per GPU hour | The usual path for a LoRA: several adapters share one base deployment, each with its own deployment name. Requires the base to be in the Foundry catalog. |
| Managed compute, bring your own weights (preview) | Full SafeTensors weights trained elsewhere, such as `merged/` from `docvault-tune merge` | Per GPU hour | The merged model from this repo, if the base architecture has a compatible template. Limited preview at the time of writing. |

Managed compute bills every hour a GPU is allocated whether or not it serves traffic,
which is the same economics as the self-hosted vLLM numbers in the README: cheap per
token only when kept busy. Below a few thousand requests per hour a per-token API wins.

If Foundry's managed compute is not an option, the same `vllm/vllm-openai` container used
in this repo's workflow runs on Azure Container Apps (serverless GPUs) or AKS, behind the
same OpenAI-compatible API.

## Azure AI Search: retrieval

`src/docvault_tune/azure_search.py` replaces DocVault RAG's Postgres retrieval with Azure
AI Search (REST API `2026-04-01`):

- **Index** (`index_schema`): one document per chunk, keyword fields `title` and `content`,
  a `contentVector` field on an HNSW index (cosine), a `tenant` field for filtering, and a
  semantic configuration naming the title and body fields.
- **Hybrid query** (`hybrid_query`): the keyword query and a vector query in one request.
  The service fuses the two rankings with Reciprocal Rank Fusion, the same fusion DocVault
  RAG uses, then the semantic ranker (a cross-encoder) re-scores the top 50 results.
- **Tenant isolation**: every query carries `filter: tenant eq '<tenant>'`, applied
  server-side, which is the search-index equivalent of DocVault API's row-level security.

```bash
export AZURE_SEARCH_KEY=...   # admin key
uv run docvault-tune azure-search --endpoint https://<service>.search.windows.net \
  --index docvault --out data/eval/docvault-azure.jsonl
uv run docvault-tune eval --name lora-azure --model merged \
  --dataset data/eval/docvault-azure.jsonl --out runs/eval/lora-azure/docvault
```

The first command indexes the DocVault chunks (embedded with `all-MiniLM-L6-v2`, 384
dimensions), then re-runs retrieval for all 57 golden questions through Azure and writes a
new eval set in the same format. The second scores the fine-tuned model on what Azure
retrieved, so a retrieval change and a model change can be measured separately.
