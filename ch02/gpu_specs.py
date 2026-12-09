"""Table 2.1: the four NVIDIA parts most teams deploy, on operator-relevant dimensions.

Nominal vendor figures. What you achieve is lower; most of the book is about
closing that distance.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class GPU:
    name: str
    generation: str
    hbm_gb: float
    hbm_tb_s: float          # memory bandwidth, TB/s
    bf16_dense_tflops: float
    fp8: bool
    nvlink_gb_s: float       # bidirectional aggregate per GPU; 0 means no NVLink
    rated_power_w: int
    form_factor: str

    @property
    def fp8_dense_tflops(self) -> float:
        # FP8 packs twice as many values into the same tensor-core data path (section 2.2.2).
        return 2 * self.bf16_dense_tflops if self.fp8 else 0.0


GPUS = {
    "h200": GPU("H200", "Hopper", 141, 4.8, 990, True, 900, 700, "SXM"),
    "h100": GPU("H100", "Hopper", 80, 3.35, 990, True, 900, 700, "SXM or PCIe"),
    "a100": GPU("A100", "Ampere", 80, 2.0, 312, False, 600, 400, "SXM or PCIe"),
    "l40s": GPU("L40S", "Ada Lovelace", 48, 0.86, 362, True, 0, 350, "PCIe"),
}

# Effective inter-node bandwidth quoted throughout Chapter 2 and Chapter 4 (one 400 Gb/s link).
INTER_NODE_GB_S = 50
