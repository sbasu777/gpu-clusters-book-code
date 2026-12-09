#!/usr/bin/env bash
# Chapter 3, section 3.5, test 1 of the validation ladder.
#
# Run inside the NGC PyTorch container. --memory=pinned is the flag that
# matters: pageable host memory reports 20 to 25 GB/s and reads as a failure
# when nothing is wrong. Healthy H100 SXM on PCIe Gen5 x16:
#   host-to-device   ~55 GB/s
#   device-to-host   ~55 GB/s
#   device-to-device ~2 TB/s   (copy-engine figure, not the 3.35 TB/s HBM peak)
set -euo pipefail

SAMPLE_DIR=/opt/cuda-samples/Samples/1_Utilities/bandwidthTest
GPU="${GPU:-0}"

if [ ! -x "$SAMPLE_DIR/bandwidthTest" ]; then
  echo "building bandwidthTest from CUDA samples"
  make -C "$SAMPLE_DIR" > /dev/null
fi

"$SAMPLE_DIR/bandwidthTest" --memory=pinned --device="$GPU"
