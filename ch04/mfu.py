#!/usr/bin/env python3
"""Model FLOPs Utilization (Chapter 4, section 4.6 sidebar).

MFU = achieved training FLOPs per second / hardware peak. Training FLOPs
per token are approximated as 6 x parameters (2 forward, 4 backward). The
book's anchor run (Mistral 7B v0.3 LoRA, seq 4,096, micro-batch 8, 8 H100s)
settles at about 4,500 tokens/s per GPU, which this estimate puts at about
20 percent. The 40 percent working threshold from chapter 1 is for
full-parameter training. The 6-FLOPs rule was written for that case too, so
for a LoRA run the percentage is only a rough guide: judge the run by
tokens per second against your own saved baseline.
"""
import argparse

PEAK_BF16_TFLOPS = {"h100": 990, "h200": 990, "a100": 312, "l40s": 362, "b200": 2250}


def mfu(tokens_per_s_per_gpu: float, params: float, peak_tflops: float, flops_per_param_token: float = 6) -> float:
    return flops_per_param_token * params * tokens_per_s_per_gpu / (peak_tflops * 1e12)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokens-per-s", type=float, required=True, help="per GPU")
    p.add_argument("--params", type=float, default=7.25e9)
    p.add_argument("--gpu", default="h100", choices=sorted(PEAK_BF16_TFLOPS))
    a = p.parse_args()
    m = mfu(a.tokens_per_s, a.params, PEAK_BF16_TFLOPS[a.gpu])
    print(f"{a.tokens_per_s:,.0f} tok/s/GPU on {a.gpu.upper()} with {a.params/1e9:.2f}B params -> MFU {100*m:.0f} percent")
    print("full-parameter training: 40 percent is the working threshold, 50 percent a stretch goal")
    print("LoRA: compare tokens/s per GPU with your saved baseline instead of holding the run to that threshold")
