#!/usr/bin/env python3
"""Model FLOPs Utilization (Chapter 4, section 4.6 sidebar).

MFU = achieved training FLOPs per second / hardware peak. Training FLOPs
per token are approximated as 6 x parameters (2 forward, 4 backward); the
book's anchor run (Llama 3 8B LoRA, seq 4,096, micro-batch 8, 8 H100s)
lands at 40 to 50 percent and about 4,500 tokens/s per GPU. A LoRA run
does less useful arithmetic per byte moved than full fine-tuning, so the
60 to 70 percent figure people quote does not apply to it.
"""
import argparse

PEAK_BF16_TFLOPS = {"h100": 990, "h200": 990, "a100": 312, "l40s": 362, "b200": 2250}


def mfu(tokens_per_s_per_gpu: float, params: float, peak_tflops: float, flops_per_param_token: float = 6) -> float:
    return flops_per_param_token * params * tokens_per_s_per_gpu / (peak_tflops * 1e12)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokens-per-s", type=float, required=True, help="per GPU")
    p.add_argument("--params", type=float, default=8e9)
    p.add_argument("--gpu", default="h100", choices=sorted(PEAK_BF16_TFLOPS))
    a = p.parse_args()
    m = mfu(a.tokens_per_s, a.params, PEAK_BF16_TFLOPS[a.gpu])
    print(f"{a.tokens_per_s:,.0f} tok/s/GPU on {a.gpu.upper()} with {a.params/1e9:.0f}B params -> MFU {100*m:.0f} percent")
    if m < 0.2:
        print("below 20 percent: host, fabric, or kernel problem worth chasing")
