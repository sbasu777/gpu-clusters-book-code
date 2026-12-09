# Chapter 2: The modern NVIDIA GPU

| File | Book reference | Purpose |
|------|----------------|---------|
| `gpu_health_snapshot.sh` | Section 2.6, the `nvidia-smi` query | The CSV-format `nvidia-smi` query: temperature, power draw and limit, memory, utilization, uncorrectable ECC |
| `check_topo.py` | Section 2.6, the `nvidia-smi topo -m` output | Parses the topology matrix and flags any GPU pair that is not on NVLink (PIX, PXB, PHB, NODE, SYS) or that has fewer links than expected |
| `dcgm_watch.sh` | Section 2.6, `dcgmi` | Streams the counters you alert on: temperature, power, clock, throttle reasons, correctable and uncorrectable ECC. Needs `nv-hostengine` running on the host |
| `memory_budget.py` | Section 2.2.1, the 16 bytes per parameter rule | Training-state calculator: weights, gradients, master copy, and optimizer states, with an 8-bit Adam option |
| `roofline.py` | Section 2.2.2, figure 2.2 | Compute-bound against memory-bound time at BF16 and FP8, for the parts in `gpu_specs.py` |
| `gpu_specs.py` | Table 2.1 | The H200, H100, A100, and L40S columns of table 2.1 as data, imported by the calculators. The B200 column is not included |

## Quick start

On a node with GPUs:

```bash
./gpu_health_snapshot.sh            # one health line per GPU
nvidia-smi topo -m | python3 check_topo.py --expect NV18   # NV12 for A100
nvidia-smi nvlink --status          # every link should be active
./dcgm_watch.sh                     # Ctrl-C to stop
```

Anywhere, with no GPU:

```bash
python3 memory_budget.py --params 7e9      # 112 GB of training state for a full Adam fine-tune of a 7B model
python3 roofline.py                        # the two regimes in figure 2.2
```

The topology matrix tells you the links exist, not that they are healthy.
`nvidia-smi nvlink --status` shows the state of each link, and the NCCL
bandwidth test in chapter 4 is the final check.
