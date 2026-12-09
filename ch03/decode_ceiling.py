#!/usr/bin/env python3
"""Chapter 3, section 3.7: the decode throughput ceiling.

Decoding reads all the weights once per generated token. 14 GB of BF16
weights against 3.35 TB/s of HBM3 is about 4 ms per token, which puts the
hardware ceiling near 240 tokens per second at batch 1. Landing at 140 is
roughly 60 percent of the ceiling, a normal result.
"""
import argparse


def ceiling(weight_bytes: float, hbm_bytes_per_s: float) -> tuple[float, float]:
    ms_per_token = weight_bytes / hbm_bytes_per_s * 1e3
    return ms_per_token, 1e3 / ms_per_token


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--params", type=float, default=7e9)
    p.add_argument("--bytes-per-param", type=float, default=2, help="2 BF16, 1 FP8/INT8")
    p.add_argument("--hbm-tb-s", type=float, default=3.35, help="3.35 H100, 4.8 H200, 2.0 A100, 0.86 L40S")
    p.add_argument("--measured", type=float, help="measured decode tok/s to compare")
    a = p.parse_args()
    ms, tps = ceiling(a.params * a.bytes_per_param, a.hbm_tb_s * 1e12)
    print(f"{a.params*a.bytes_per_param/1e9:.0f} GB of weights / {a.hbm_tb_s} TB/s = {ms:.1f} ms per token -> ceiling ~{tps:.0f} tok/s at batch 1")
    if a.measured:
        print(f"measured {a.measured:.0f} tok/s = {100*a.measured/tps:.0f} percent of ceiling")
