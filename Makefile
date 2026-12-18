.DEFAULT_GOAL := help
.PHONY: help install lint fmt test data train train-qlora merge eval eval-base serve-hf vllm bench report

BASE ?= Qwen/Qwen2.5-0.5B-Instruct
METHOD ?= lora
N_TRAIN ?= 1000
USD_PER_HOUR ?= 0.1785
VLLM_IMAGE ?= vllm/vllm-openai-cpu:v0.35.0-x86_64

help: ## List available targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv with locked dependencies
	uv sync --locked

lint: ## Ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Format and autofix
	uv run ruff format .
	uv run ruff check --fix .

test: ## Offline tests on a tiny random model (train, merge, quantize, eval, serve, bench)
	HF_HUB_OFFLINE=1 uv run pytest -q

data: ## SQuAD v2 -> DocVault-shaped training data + held-out SQuAD eval set
	uv run docvault-tune prepare --out-dir data/squad --n-train $(N_TRAIN) --n-eval 200

train: ## Fine-tune the base model (METHOD=lora|qlora), about an hour on 4 CPU cores
	uv run docvault-tune train --model $(BASE) --data data/squad/train.jsonl \
		--out runs/train/$(METHOD) --method $(METHOD)

merge: ## Merge the adapter into a standalone model in merged/
	uv run docvault-tune merge --model $(BASE) --adapter runs/train/$(METHOD)/adapter --out merged --dtype auto

eval: ## Eval the merged model on the DocVault golden set
	uv run docvault-tune eval --name $(METHOD) --model merged --dataset data/eval/docvault.jsonl \
		--out runs/eval/$(METHOD)/docvault -v

eval-base: ## Eval the base model on the DocVault golden set
	uv run docvault-tune eval --name base-0.5b --model $(BASE) --dataset data/eval/docvault.jsonl \
		--out runs/eval/base-0.5b/docvault -v

serve-hf: ## Naive transformers server on :8001 (the baseline)
	uv run docvault-tune serve-hf --model merged --port 8001

vllm: ## vLLM CPU server on :8000 serving merged/
	docker run --rm --name vllm --security-opt seccomp=unconfined --cap-add SYS_NICE --shm-size=4g \
		-p 8000:8000 -v $(PWD)/merged:/model:ro -e VLLM_CPU_KVCACHE_SPACE=4 $(VLLM_IMAGE) \
		--model /model --served-model-name docvault-tune --max-model-len 4096 --max-num-seqs 16

bench: ## Load test the server on :8000
	uv run docvault-tune bench --url http://127.0.0.1:8000/v1 --model docvault-tune --name vllm \
		--concurrency 1,2,4,8,16 --usd-per-hour $(USD_PER_HOUR) --out runs/bench/vllm.json

report: ## Markdown report from runs/
	uv run docvault-tune report --runs runs --out runs/REPORT.md
