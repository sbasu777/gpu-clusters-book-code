#!/usr/bin/env python3
"""Chapter 3, section 3.5, test 3 of the validation ladder.

A 60-second PyTorch loop: a few hundred MB of weights, ten optimizer steps on
random data, print the loss. The loss does not need to go down. What matters
is that the loop completes, the memory peak is a number you can verify with
nvidia-smi in another terminal, and the per-step time is in the ballpark.

Run on every card in an 8-GPU node (CUDA_VISIBLE_DEVICES=n) to isolate a
straggler: the slow card shows a longer step time with no error.
"""
import argparse
import time

import torch
import torch.nn as nn


def build_model(hidden: int, layers: int) -> nn.Module:
    blocks = []
    for _ in range(layers):
        blocks += [nn.Linear(hidden, 4 * hidden), nn.GELU(), nn.Linear(4 * hidden, hidden)]
    return nn.Sequential(*blocks)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--layers", type=int, default=8)      # ~270M params, ~540 MB in BF16
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--steps", type=int, default=10)
    args = p.parse_args()

    assert torch.cuda.is_available(), "no CUDA device visible; check --gpus all and the toolkit hook"
    dev = torch.device("cuda")
    torch.manual_seed(0)

    model = build_model(args.hidden, args.layers).to(dev, dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    print(f"{torch.cuda.get_device_name(dev)} | torch {torch.__version__} | cuda {torch.version.cuda}")
    print(f"model: {n_params/1e6:.0f}M params, {n_params*2/1e6:.0f} MB in BF16")

    x = torch.randn(args.batch, args.seq, args.hidden, device=dev, dtype=torch.bfloat16)
    y = torch.randn_like(x)
    torch.cuda.reset_peak_memory_stats()

    for step in range(args.steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(x)
        loss = nn.functional.mse_loss(out.float(), y.float())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1e3
        flops = 6 * n_params * args.batch * args.seq
        print(f"step {step:2d}  loss {loss.item():.4f}  {dt:7.1f} ms  {flops/dt/1e9:7.1f} TFLOP/s")

    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"peak GPU memory: {peak:.2f} GB (compare against nvidia-smi memory.used)")
    print("smoke test PASS")


if __name__ == "__main__":
    main()
