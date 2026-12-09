#!/usr/bin/env bash
# Chapter 3, section 3.7: build and serve a BF16 TensorRT-LLM engine for the
# merged Mistral 7B. A plain BF16 build takes 10 to 20 minutes on an H100.
# FP8 or AWQ calibration is a separate pass that adds 30 to 60 minutes and is
# not run here.
#
# Run inside the TensorRT-LLM release container that matches the NGC 24.05
# generation; the checkpoint converter for Mistral lives in examples/llama.
set -euo pipefail

TRTLLM_IMAGE="${TRTLLM_IMAGE:-nvcr.io/nvidia/tensorrt-llm/release:0.10.0}"
MODEL_DIR="${1:-outputs/mistral-7b-merged}"
CKPT_DIR="${CKPT_DIR:-outputs/trtllm-ckpt}"
ENGINE_DIR="${ENGINE_DIR:-outputs/trtllm-engine}"
MAX_SEQ="${MAX_SEQ:-4096}"
MAX_BATCH="${MAX_BATCH:-32}"

if [ -z "${INSIDE_TRTLLM:-}" ]; then
  exec docker run --gpus all --ipc=host --rm -it \
    -v "$(cd "$(dirname "$0")/.." && pwd)":/workspace/code -w /workspace/code/ch03 \
    -e INSIDE_TRTLLM=1 -p 8000:8000 "$TRTLLM_IMAGE" bash "$0" "$MODEL_DIR"
fi

# 1. Convert the HF checkpoint to TensorRT-LLM format (BF16, single GPU).
python /app/tensorrt_llm/examples/llama/convert_checkpoint.py \
  --model_dir "$MODEL_DIR" --output_dir "$CKPT_DIR" --dtype bfloat16 --tp_size 1

# 2. Build the engine. The engine is specific to this GPU, precision, batch
#    shape, and max sequence length; change any of them and build again.
trtllm-build --checkpoint_dir "$CKPT_DIR" --output_dir "$ENGINE_DIR" \
  --gemm_plugin bfloat16 --gpt_attention_plugin bfloat16 \
  --max_batch_size "$MAX_BATCH" --max_input_len "$MAX_SEQ" --max_seq_len "$MAX_SEQ" \
  --paged_kv_cache enable --remove_input_padding enable

# 3. Serve it with an OpenAI-compatible endpoint; 08_bench_decode.py works unchanged.
python /app/tensorrt_llm/examples/apps/openai_server.py "$ENGINE_DIR" \
  --tokenizer "$MODEL_DIR" --port 8000
