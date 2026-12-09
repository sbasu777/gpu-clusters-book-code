#!/usr/bin/env bash
# Chapter 4, section 4.3: which GPUs sit on which NUMA node.
# Typical 2-socket H100 server: GPUs 0-3 on NUMA 0, GPUs 4-7 on NUMA 1.
# EPYC with NPS > 1 reports 4 or 8 nodes instead; adjust pin_workers.sh to match.
set -euo pipefail

echo "== sockets and NUMA nodes (lscpu) =="
lscpu | grep -E "^(Socket|NUMA|CPU\(s\)|Thread)"
echo; echo "== numactl --hardware =="
numactl --hardware | grep -E "available|cpus"
echo; echo "== GPU -> CPU affinity / NUMA affinity (nvidia-smi topo -m, right-hand columns) =="
nvidia-smi topo -m | awk 'NR==1 || /^GPU[0-9]+/' | awk '{print $1, $(NF-1), $NF}'
echo
echo "Edit CORES and NUMA_NODE in pin_workers.sh to match the mapping above."
