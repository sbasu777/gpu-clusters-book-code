#!/usr/bin/env python3
"""Chapter 4, section 4.4: which NCCL did this PyTorch bundle?

2.21 (PyTorch 2.4, NGC 24.05) with NVLS gives ~480 GB/s busbw on 8 H100s;
2.18 gives ~380 GB/s on identical hardware. Below 2.20, upgrade the image.
"""
import torch

v = torch.cuda.nccl.version()
print(f"torch {torch.__version__}, NCCL {'.'.join(map(str, v))}")
if v < (2, 20):
    print("WARN: NCCL older than 2.20; NVLink Switch (NVLS) primitives unavailable, expect ~20 percent lower AllReduce busbw")
