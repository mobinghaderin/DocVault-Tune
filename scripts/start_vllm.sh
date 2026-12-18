#!/usr/bin/env bash
# Start the vLLM CPU server on :8000 for the merged model in ./merged and wait until healthy.
# Usage: scripts/start_vllm.sh <omp-binding>   (auto, or a core list such as 0-3)
set -euo pipefail
BIND="${1:-auto}"
IMAGE="${VLLM_IMAGE:-vllm/vllm-openai-cpu:v0.35.0-x86_64}"
# Serve in the precision the CPU runs natively (bf16 needs AVX512-BF16 or AMX).
if grep -qE 'avx512_bf16|amx_bf16' /proc/cpuinfo; then DTYPE=bfloat16; else DTYPE=float32; fi
docker run -d --name vllm --security-opt seccomp=unconfined --cap-add SYS_NICE --shm-size=4g \
  -p 8000:8000 -v "$PWD/merged:/model:ro" \
  -e VLLM_CPU_KVCACHE_SPACE=4 -e VLLM_CPU_OMP_THREADS_BIND="$BIND" \
  "$IMAGE" --model /model --served-model-name docvault-tune --dtype "$DTYPE" \
  --max-model-len 4096 --max-num-seqs 16
timeout 1200 bash -c 'until curl -sf http://127.0.0.1:8000/health; do
  docker ps -q -f name=vllm | grep -q . || { docker logs vllm 2>&1 | tail -n 60; exit 1; }
  sleep 5; done'
curl -s http://127.0.0.1:8000/v1/models
