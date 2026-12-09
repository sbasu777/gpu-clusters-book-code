#!/usr/bin/env bash
# Listing 4.3: pin_workers.sh, called per rank by torchrun.
#
# numactl handles memory only and taskset owns the CPUs, because taskset -c
# overwrites whatever mask numactl set. "$@" is quoted so arguments with
# spaces survive. The LOCAL_RANK test hardcodes the GPU-to-NUMA mapping
# (GPUs 0-3 on node 0, 4-7 on node 1): verify yours with numa_map.sh and
# substitute your own core ranges.
#
# Usage: torchrun --standalone --nproc_per_node=8 --no-python ./pin_workers.sh train_ddp.py

RANK_LOCAL=${LOCAL_RANK:-0}

if [ "$RANK_LOCAL" -lt 4 ]; then
  NUMA_NODE=0; CORES="0-31,64-95"
else
  NUMA_NODE=1; CORES="32-63,96-127"
fi

exec numactl --membind=$NUMA_NODE \
  taskset -c $CORES python -u "$@"
