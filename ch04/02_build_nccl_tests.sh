#!/usr/bin/env bash
# Chapter 4, section 4.5: build nccl-tests once on the node (inside the container).
set -euo pipefail

NCCL_HOME="${NCCL_HOME:-/usr}"            # NGC images install NCCL under /usr/lib/x86_64-linux-gnu
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

[ -d nccl-tests ] || git clone https://github.com/NVIDIA/nccl-tests
cd nccl-tests
make -j MPI=0 CUDA_HOME="$CUDA_HOME" NCCL_HOME="$NCCL_HOME"
ls build/
