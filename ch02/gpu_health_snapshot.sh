#!/usr/bin/env bash
# Chapter 2, section 2.6: the csv-format nvidia-smi health read.
#
# Healthy H100 SXM under a fine-tune looks like:
#   0, NVIDIA H100 80GB HBM3, 62, 641 W, 700 W, 68421 MB, 81559 MB, 97%, 0
# Temperature well under 80 C, power loaded but not pinned at the cap, memory
# with headroom, uncorrectable ECC at 0. Treat utilization as "is it doing
# anything", not as a measure of efficiency.
set -euo pipefail

nvidia-smi --query-gpu=index,name,temperature.gpu,\
power.draw,power.limit,memory.used,memory.total,\
utilization.gpu,ecc.errors.uncorrected.volatile.total \
--format=csv
