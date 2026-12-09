#!/usr/bin/env bash
# Chapter 3, section 3.5, test 2 of the validation ladder: dcgmi diag.
#
# Levels: -r 1 short, -r 2 medium (~2 min, the first-pass check),
#         -r 3 long (~15 min, pre-production), -r 4 extended.
# Needs nv-hostengine running and root. The NGC PyTorch image does not
# include DCGM, so run this from the host, or from a container image that
# carries it.
set -euo pipefail

LEVEL="${LEVEL:-2}"
IMAGE="${DCGM_IMAGE:-nvcr.io/nvidia/cuda:12.4.0-base-ubuntu22.04}"

if command -v dcgmi > /dev/null; then
  # DCGM installed on the host.
  pgrep -x nv-hostengine > /dev/null || sudo nv-hostengine
  sudo dcgmi diag -r "$LEVEL"
else
  # No DCGM on the host: run it from a container. The image must carry the
  # datacenter-gpu-manager package; if the one above does not on your
  # driver branch, substitute nvcr.io/nvidia/cloud-native/dcgm:3.3.5-1-ubuntu22.04.
  docker run --gpus all --rm --cap-add=SYS_ADMIN "$IMAGE" bash -c "
    command -v dcgmi >/dev/null || (apt-get update -qq && apt-get install -y -qq datacenter-gpu-manager) >/dev/null
    nv-hostengine
    dcgmi diag -r $LEVEL"
fi
