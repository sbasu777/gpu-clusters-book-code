# Chapter 4, Table 4.2: the NCCL environment for first-run bring-up on one node.
# `source nccl_env.sh` before torchrun or nccl-tests. Unset NCCL_DEBUG and
# NCCL_IB_DISABLE before any production or multi-node run.

export NCCL_DEBUG=INFO                              # per-rank topology and channels on init; too noisy for production
export NCCL_DEBUG_FILE="${NCCL_DEBUG_FILE:-nccl_%h_%p.log}"   # one file per host/pid; feed it to parse_nccl_log.py
export NCCL_TOPO_DUMP_FILE="${NCCL_TOPO_DUMP_FILE:-nccl_topo.xml}"  # diff against a known-good node
# NCCL_NVLS_ENABLE: leave unset; the default, 2, uses NVLS whenever the hardware supports it.
#   Set it to 0 for one run to measure what NVLS contributes.
export NCCL_IB_DISABLE=1                            # single-node only: skip the InfiniBand probe
# export NCCL_SOCKET_IFNAME=eth0                    # only if NCCL picks the wrong bootstrap interface
# NCCL_P2P_LEVEL: leave unset; NCCL picks NVL on a Hopper baseboard
