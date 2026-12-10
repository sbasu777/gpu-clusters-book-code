#!/usr/bin/env bash
# Chapter 4, section 4.8: the single-node baseline, in the chapter's order.
#
#   1. all 8 GPUs visible, expected HBM, ECC on, no Xid in dmesg
#   2. nvidia-smi nvlink -s: 18 links per GPU (12 on A100)
#   3. nvidia-smi topo -m: NV18 (NV12) on every pair, no PXB/PHB/SYS
#   4. dcgmi diag -r 3 passes
#   5. all_reduce_perf at 1 GB hits the Table 4.3 target
#   6. a 30-minute DDP fine-tune holds the tokens/s per GPU you recorded when
#      the node was new (about 4,500 on H100 for the LoRA anchor run)
#
# Topology first: if that fails there is no point running diag, and if
# bandwidth fails there is no point running training. Every output is saved
# with a date stamp under baseline/ so you have something to diff later.
set -uo pipefail
cd "$(dirname "$0")"

GPU="${GPU:-h100}"
EXPECT="${EXPECT:-NV18}"
OUT="baseline/$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT"
export OUT

step() { echo; echo "==================== $1 ===================="; }

step "1-3 preflight: GPUs, Fabric Manager, MIG, NVLink links, topology"
OUT="$OUT" EXPECT="$EXPECT" ./01_node_preflight.sh | tee "$OUT/preflight.txt" || { echo "topology failed; stopping"; exit 1; }

step "4 dcgmi diag -r 3 (about 15 minutes)"
if command -v dcgmi >/dev/null; then
  LEVEL=3 ../ch03/03_dcgmi_diag.sh | tee "$OUT/dcgmi_diag.txt"
  grep -qi "fail" "$OUT/dcgmi_diag.txt" && { echo "dcgmi reported a failure; take the node out of rotation"; exit 1; }
else
  echo "dcgmi not available in this environment; run ../ch03/03_dcgmi_diag.sh from the host" | tee "$OUT/dcgmi_diag.txt"
fi

step "5 all_reduce_perf 1 MB to 4 GB"
[ -x nccl-tests/build/all_reduce_perf ] || ./02_build_nccl_tests.sh > "$OUT/nccl_tests_build.log" 2>&1
./03_run_all_reduce.sh | tee "$OUT/all_reduce.txt"
python3 check_busbw.py --gpu "$GPU" "$OUT/all_reduce.txt" | tee "$OUT/busbw_grade.txt" || { echo "bandwidth below target; stopping before training"; exit 1; }

step "6 DDP fine-tune (set STEPS lower for a quick pass)"
python3 nccl_version.py | tee "$OUT/nccl_version.txt"
source nccl_env.sh
NCCL_DEBUG_FILE="$OUT/nccl_%h_%p.log" torchrun --standalone --nproc_per_node=8 \
  train_ddp.py --gpu "$GPU" --steps "${STEPS:-200}" | tee "$OUT/train_ddp.txt"
python3 parse_nccl_log.py "$(ls "$OUT"/nccl_*.log | head -1)" | tee "$OUT/nccl_init.txt"

echo; echo "BASELINE COMPLETE: outputs in $OUT. Keep this directory."
