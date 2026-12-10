#!/usr/bin/env bash
# Chapter 3, section 3.7 (listing 3.9): serve the merged model with vLLM.
#
# Run this on the host, from the ch03 directory, after you exit the lab
# container. vLLM runs from its own pinned image. Do not pip-install it into
# the lab container: vLLM pins its own PyTorch build, and pip would replace
# the PyTorch that NVIDIA compiled for the NGC image.
#
#   --max-model-len 4096          caps context and therefore KV-cache reservation;
#                                 vLLM rejects longer prompts outright
#   --gpu-memory-utilization 0.9  fraction of TOTAL card memory, not free memory;
#                                 another resident process makes profiling fail
set -euo pipefail

MODEL_DIR="${1:-outputs/mistral-7b-merged}"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.5.0.post1}"

exec docker run --gpus all --ipc=host --rm -p 8000:8000 \
    -v "$(cd "$MODEL_DIR" && pwd)":/model \
    "$VLLM_IMAGE" \
    --model /model --served-model-name mistral-7b-ft \
    --max-model-len 4096 --gpu-memory-utilization 0.9
