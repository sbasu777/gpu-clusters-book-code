#!/usr/bin/env bash
# Chapter 3, sections 3.3 and 3.4: the canonical pinned run command.
#
#   --gpus all   forward every GPU (use --gpus '"device=0"' for one card)
#   --ipc=host   not optional: Docker's default 64 MB /dev/shm kills any
#                DataLoader with num_workers > 0 with a bus error
#   dated tag    never :latest; the tag is the first line of your run log
#
# Mounts this repo at /workspace/code and a persistent cache for model
# weights so a recycled rental does not re-download 14 GB.
set -euo pipefail

NGC_IMAGE="${NGC_IMAGE:-nvcr.io/nvidia/pytorch:24.05-py3}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE"

exec docker run --gpus all --ipc=host --rm -it \
  -v "$(cd "$(dirname "$0")/.." && pwd)":/workspace/code \
  -v "$HF_CACHE":/root/.cache/huggingface \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  -p 8000:8000 \
  -w /workspace/code/ch03 \
  "$NGC_IMAGE" "$@"
