#!/usr/bin/env bash
# Chapter 3, section 3.4: the five-item run log that makes a run reproducible.
#   1. driver version          2. NGC tag          3. Python package set
#   4. model revision SHA      5. dataset commit
# Run inside the container. Writes run_log_<timestamp>.txt.
set -euo pipefail

MODEL="${MODEL:-mistralai/Mistral-7B-v0.3}"
DATASET="${DATASET:-databricks/databricks-dolly-15k}"
OUT="run_log_$(date +%Y%m%d_%H%M%S).txt"

{
  echo "# run log $(date -Iseconds)"
  echo "driver_version: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  # NGC PyTorch images export NVIDIA_PYTORCH_VERSION (e.g. 24.05) inside the container.
  echo "ngc_tag: ${NGC_IMAGE:-nvcr.io/nvidia/pytorch:${NVIDIA_PYTORCH_VERSION:-unknown}-py3}"
  echo "model: $MODEL"
  echo "model_revision: $(python - <<PY
from huggingface_hub import HfApi
print(HfApi().model_info("$MODEL").sha)
PY
)"
  echo "dataset: $DATASET"
  echo "dataset_revision: $(python - <<PY
from huggingface_hub import HfApi
print(HfApi().dataset_info("$DATASET").sha)
PY
)"
  echo "## pip freeze"
  pip freeze
} > "$OUT"
echo "wrote $OUT"
