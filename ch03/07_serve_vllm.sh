#!/usr/bin/env bash
# Chapter 3, section 3.7: serve the merged model with vLLM.
#
#   --max-model-len 4096          caps context and therefore KV-cache reservation;
#                                 vLLM rejects longer prompts outright
#   --gpu-memory-utilization 0.9  fraction of TOTAL card memory, not free memory;
#                                 another resident process makes profiling fail
set -euo pipefail

MODEL="${1:-outputs/mistral-7b-merged}"

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name mistral-7b-ft \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --port 8000
