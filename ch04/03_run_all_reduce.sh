#!/usr/bin/env bash
# Chapter 4, section 4.5 (Listing 4.5): the single-node bandwidth sweep.
#
#   -b 1M -e 4G -f 2   message sizes 1 MB to 4 GB, doubling
#   -g 8               all 8 GPUs in one process
#   -c 1               the default: checks the result against a reference and
#                      reports mismatches in the #wrong column
#   -w 0               (optional) skip the warmup iterations to see cold-start behavior
# Read the busbw column at 1 GB; grade it with check_busbw.py.
set -euo pipefail

NGPUS="${NGPUS:-8}"
EXTRA="${EXTRA:-}"          # e.g. EXTRA="-w 0"
BIN=nccl-tests/build

echo "### all_reduce_perf"
"$BIN/all_reduce_perf" -b 1M -e 4G -f 2 -g "$NGPUS" $EXTRA

if [ "${ALL_COLLECTIVES:-0}" = "1" ]; then
  for t in all_gather_perf reduce_scatter_perf broadcast_perf reduce_perf; do
    echo; echo "### $t"
    "$BIN/$t" -b 1M -e 1G -f 2 -g "$NGPUS" $EXTRA
  done
fi
