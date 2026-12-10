# Chapter 4: Eight GPUs in one server

Each step in the chapter says whether it runs on the host or inside the
container from chapter 3 (`../ch03/run_container.sh`).

| File | Book reference | Purpose |
|------|----------------|---------|
| `01_node_preflight.sh` | 4.2 | Fabric Manager status and version match, MIG off, `nvidia-smi nvlink -s`, `nvidia-smi topo -m`; saves dated copies to `baseline/` |
| `check_topo.py` | 4.2, listing 4.2 | The same parser as chapter 2: confirms NV18 (or NV12 on A100) on every GPU pair and flags the partial-fabric and broken-fabric patterns from section 4.2.3 |
| `check_nvlink_status.py` | 4.2, listing 4.1 | Parses `nvidia-smi nvlink -s` and reports any GPU with fewer active links than its peers |
| `numa_map.sh` | 4.3 | `lscpu`, `numactl --hardware`, and the affinity columns of `topo -m`: the GPU-to-socket mapping to verify before you pin |
| `pin_workers.sh` | 4.3, listing 4.3 | The per-rank launcher wrapper: `numactl --membind` plus `taskset -c`. Edit the core ranges to match your own `numa_map.sh` output |
| `pcie_monitor.sh` | 4.3 | `nvidia-smi dmon -s t`: PCIe throughput for each GPU once a second |
| `nccl_version.py` | 4.4 | Prints the NCCL version bundled with the installed PyTorch and warns when it is too old |
| `nccl_env.sh` | 4.4, table 4.2 | Bring-up environment for a single node: NCCL debug logging to a file, a topology dump, and the InfiniBand probe disabled. NVLS is left at its default. Source it for test runs, not for production |
| `parse_nccl_log.py` | 4.4.2, listing 4.4 | Reads an `NCCL_DEBUG=INFO` log: version, channel count and ring order, the "Connected all rings" and "Connected all trees" lines, and any build failures |
| `02_build_nccl_tests.sh` | 4.5 | Clones and builds `nccl-tests` |
| `03_run_all_reduce.sh` | 4.5, listing 4.5 | `all_reduce_perf -b 1M -e 4G -f 2 -g 8`. Set `ALL_COLLECTIVES=1` to run the other collectives too, and `EXTRA` to pass extra flags |
| `check_busbw.py` | 4.5, table 4.3 | Parses `all_reduce_perf` output and grades the 1 GB `busbw` against the target for the GPU generation. L40S has only a 32 GB/s ceiling, so its result is reported and not graded |
| `mfu.py` | 4.6, sidebar | Model FLOPs utilization from tokens per second, parameter count, and peak TFLOPS |
| `train_ddp.py` | 4.6.1 | The single-node LoRA fine-tune of Mistral 7B v0.3 under DDP (rank 16 on all the linear projections), with `gradient_as_bucket_view=True` and `bucket_cap_mb=25`. Prints tokens per second per GPU, MFU, and peak memory every 10 steps |
| `train_fsdp2.py` | 4.6.2 | The same workload under FSDP2 (`fully_shard` with `MixedPrecisionPolicy`), sharded per block and then at the top level. `--full-finetune` drops LoRA and trains every parameter. Needs PyTorch 2.6 or newer |
| `train_fsdp1_legacy.py` | 4.6.2 | The older `FullyShardedDataParallel` wrapper, for reading existing code |
| `_common.py` | 4.6 | Shared model loading, LoRA setup, data packing, and throughput logging for the 3 training scripts |
| `04_node_baseline.sh` | 4.8 | Runs the single-node health checklist in the chapter's order, stops at the first failure, and saves every output with a date stamp |
| `requirements.txt` | | Pinned packages, installed inside the container |

## The order the chapter uses

```bash
./01_node_preflight.sh                 # host: topology first; if this fails, stop here
./numa_map.sh                          # verify the GPU-to-NUMA mapping, then edit pin_workers.sh
python nccl_version.py
./02_build_nccl_tests.sh
source nccl_env.sh
./nccl-tests/build/all_reduce_perf -b 1G -e 1G -g 8
python parse_nccl_log.py nccl_*.log
./03_run_all_reduce.sh | tee baseline/all_reduce.txt
python check_busbw.py --gpu h100 baseline/all_reduce.txt

# DDP: 1 GPU first as the reference, then all 8
torchrun --standalone --nproc_per_node=1 train_ddp.py \
    --model mistralai/Mistral-7B-v0.3 --steps 50
torchrun --standalone --nproc_per_node=8 train_ddp.py \
    --model mistralai/Mistral-7B-v0.3

# FSDP2: needs PyTorch 2.6 or newer, so use a newer NGC PyTorch image than 24.05
python -c "import torch; print(torch.__version__)"
torchrun --standalone --nproc_per_node=8 train_fsdp2.py \
    --model mistralai/Mistral-7B-v0.3
torchrun --standalone --nproc_per_node=8 train_fsdp2.py \
    --model mistralai/Mistral-7B-v0.3 --full-finetune

./04_node_baseline.sh                  # the whole checklist, dated, in one go
```

## Notes

- The training scripts default to Mistral 7B v0.3, the model the chapter
  uses, so the `--model` flag above is optional. It is a gated repository on
  Hugging Face: accept the terms on the model page and set `HF_TOKEN`.
- Do not hold a LoRA run to the 40 percent MFU threshold from chapter 1,
  which applies to full-parameter training. For the LoRA fine-tune, the
  test of health is tokens per second per GPU against the baseline you
  saved when the node was new.
- `dcgmi diag` runs on the host and not in the container.
- Save the output of every check the first time you run it, with a date
  stamp, so that you have a baseline to compare against later.
