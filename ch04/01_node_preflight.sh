#!/usr/bin/env bash
# Chapter 4, section 4.2: the first thing to run on a new 8-GPU box.
#
# 1. Fabric Manager must be active and match the driver branch, or the
#    NVSwitch domain never forms and topo -m shows the catastrophic-mesh
#    signature for no hardware reason.
# 2. MIG must be disabled on every card, or the partitioned card sits out of the fabric.
# 3. nvidia-smi nvlink -s must show 18 active links per GPU (12 on A100).
# 4. nvidia-smi topo -m must show NV18 (NV12) on every pair.
# Saves dated copies under baseline/ for the diff you will want in 3 months.
set -uo pipefail

EXPECT="${EXPECT:-NV18}"          # NV12 for A100
OUT="${OUT:-baseline}/$(date +%Y%m%d)"
mkdir -p "$OUT"
status=0

echo "== driver and GPUs =="
nvidia-smi --query-gpu=index,name,memory.total,driver_version,ecc.mode.current --format=csv | tee "$OUT/gpus.csv"

echo; echo "== Fabric Manager =="
if systemctl is-active --quiet nvidia-fabricmanager; then
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  FM=$(nv-fabricmanager --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 | cut -d. -f1)
  echo "active; driver branch $DRV, fabricmanager branch ${FM:-unknown}"
  if [ -n "$FM" ] && [ "$FM" != "$DRV" ]; then echo "WARN: version branch mismatch"; status=1; fi
else
  echo "WARN: nvidia-fabricmanager is not active (needed for NVSwitch baseboards)"; status=1
fi

echo; echo "== MIG =="
nvidia-smi -q | grep -i -A1 "MIG Mode" | grep -i current | tee "$OUT/mig.txt"
if nvidia-smi -q | grep -i -A1 "MIG Mode" | grep -i current | grep -qi enabled; then
  echo "WARN: MIG enabled on at least one GPU; disable with nvidia-smi -i <n> -mig 0 and reboot"; status=1
fi

echo; echo "== Xid errors since boot =="
if dmesg 2>/dev/null | grep -q "NVRM: Xid"; then dmesg | grep "NVRM: Xid" | tail -5; status=1; else echo "none"; fi

echo; echo "== nvidia-smi nvlink -s =="
nvidia-smi nvlink -s | tee "$OUT/nvlink_status.txt" | python3 "$(dirname "$0")/check_nvlink_status.py" || status=1

echo; echo "== nvidia-smi topo -m =="
nvidia-smi topo -m | tee "$OUT/topo.txt" | python3 "$(dirname "$0")/check_topo.py" --expect "$EXPECT" || status=1

echo; echo "== nvidia-smi nvlink -e (error counters) =="
nvidia-smi nvlink -e | tee "$OUT/nvlink_errors.txt" | grep -vE ": 0$|^GPU|^\s*$" | head -20 || true

echo; [ $status -eq 0 ] && echo "PREFLIGHT PASS, outputs in $OUT" || echo "PREFLIGHT FAIL, see warnings above (outputs in $OUT)"
exit $status
