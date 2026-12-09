#!/usr/bin/env python3
"""Compute-bound versus memory-bound wall-clock at BF16 and FP8 (Figure 2.2).

For a kernel that moves `bytes` through HBM and performs `flops` of tensor-core
work, the wall-clock is roughly max(bytes / bandwidth, flops / peak). Lower
precision halves the compute term and leaves the memory term alone, so FP8
helps only when compute is the gate.

Two illustrative kernels on each part in Table 2.1:
  - a large matmul (prefill-style): 8192 x 8192 x 8192 BF16, compute-bound
  - a decode-style weight read: stream 14 GB of weights for one token, memory-bound
"""
from gpu_specs import GPUS


def wall_clock_ms(bytes_moved: float, flops: float, bw_tb_s: float, peak_tflops: float) -> tuple[float, float, str]:
    mem_ms = bytes_moved / (bw_tb_s * 1e12) * 1e3
    comp_ms = flops / (peak_tflops * 1e12) * 1e3
    return mem_ms, comp_ms, ("memory" if mem_ms >= comp_ms else "compute")


def main() -> None:
    n = 8192
    matmul = {"name": "8192^3 matmul (prefill-style)", "flops": 2 * n ** 3, "bytes": 3 * n * n * 2}
    decode = {"name": "14 GB weight read, 1 token (decode-style)", "flops": 2 * 7e9, "bytes": 14e9}
    for gpu in GPUS.values():
        print(f"\n{gpu.name}: {gpu.hbm_tb_s} TB/s, BF16 {gpu.bf16_dense_tflops:.0f} TFLOPs"
              + (f", FP8 {gpu.fp8_dense_tflops:.0f} TFLOPs" if gpu.fp8 else ", no FP8"))
        for k in (matmul, decode):
            for label, peak in (("BF16", gpu.bf16_dense_tflops), ("FP8", gpu.fp8_dense_tflops)):
                if peak == 0:
                    continue
                mem, comp, bound = wall_clock_ms(k["bytes"], k["flops"], gpu.hbm_tb_s, peak)
                print(f"  {k['name']:<42} {label}: memory {mem:7.2f} ms, compute {comp:7.2f} ms -> {bound}-bound, wall {max(mem, comp):7.2f} ms")


if __name__ == "__main__":
    main()
