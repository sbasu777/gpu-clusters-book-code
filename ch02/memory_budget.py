#!/usr/bin/env python3
"""Training-state memory budget (Chapter 2, section 2.2.1; Chapter 4, section 4.6).

The rule of thumb: mixed-precision Adam costs 16 bytes per parameter before
activations.

    2  BF16 weights
    2  BF16 gradients
    4  FP32 master copy of the weights
    8  FP32 momentum and variance (Adam's two running averages)

A 7B model is 14 GB of weights and 112 GB of training state; it does not fit
on an 80 GB card. A 70B model is 1.12 TB and does not fit across 8 H100s
(640 GB) even when sharded. 8-bit Adam (bitsandbytes) stores momentum and
variance in 1 byte each; without an FP32 master copy that brings 70B to
about 420 GB, which does fit on 8 cards.

Usage:
    python3 memory_budget.py --params 7e9
    python3 memory_budget.py --params 70e9 --optimizer adam8bit --no-master --gpus 8 --hbm 80
"""
import argparse

GB = 1e9  # the book uses decimal GB throughout (7B params x 2 bytes = 14 GB)

OPTIMIZER_BYTES = {
    "adam": 8,       # FP32 momentum + FP32 variance
    "adam8bit": 2,   # 8-bit momentum + 8-bit variance (bitsandbytes)
    "sgd": 0,
}


def budget(params: float, optimizer: str = "adam", master_weights: bool = True,
           weight_bytes: int = 2, grad_bytes: int = 2) -> dict[str, float]:
    """Return the per-component budget in GB, plus the total."""
    comps = {
        "weights": params * weight_bytes / GB,
        "gradients": params * grad_bytes / GB,
        "master_fp32": params * 4 / GB if master_weights else 0.0,
        "optimizer": params * OPTIMIZER_BYTES[optimizer] / GB,
    }
    comps["total"] = sum(comps.values())
    comps["bytes_per_param"] = comps["total"] * GB / params
    return comps


def lora_budget(params: float, adapter_params: float, grad_checkpointing: bool = True) -> dict[str, float]:
    """Rough LoRA budget: frozen BF16 base plus adapter state plus activations.

    Chapter 3 lands Mistral 7B at about 18 GB with gradient checkpointing on
    and closer to 30 GB without it, at micro-batch 4 and sequence 2,048.
    """
    base = params * 2 / GB
    adapter = adapter_params * 16 / GB          # adapter trains with full Adam state
    activations = 4.0 if grad_checkpointing else 16.0   # empirical, that configuration
    return {"frozen_base_bf16": base, "adapter_state": adapter,
            "activations_est": activations, "total": base + adapter + activations}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--params", type=float, required=True, help="parameter count, e.g. 7e9")
    p.add_argument("--optimizer", default="adam", choices=sorted(OPTIMIZER_BYTES))
    p.add_argument("--no-master", action="store_true", help="drop the FP32 master copy (pure BF16 training)")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--hbm", type=float, default=80, help="HBM per GPU in GB")
    args = p.parse_args()

    b = budget(args.params, args.optimizer, not args.no_master)
    print(f"{args.params/1e9:.0f}B parameters, {args.optimizer}, "
          f"{'with' if not args.no_master else 'no'} FP32 master copy "
          f"({b['bytes_per_param']:.0f} bytes/param)")
    for k in ("weights", "gradients", "master_fp32", "optimizer"):
        print(f"  {k:<14}{b[k]:>10.0f} GB")
    print(f"  {'total':<14}{b['total']:>10.0f} GB   (before activations)")
    cap = args.gpus * args.hbm
    per_gpu = b["total"] / args.gpus
    verdict = "fits" if per_gpu < args.hbm * 0.9 else "does NOT fit"
    print(f"  sharded over {args.gpus} x {args.hbm:.0f} GB = {cap:.0f} GB: "
          f"{per_gpu:.0f} GB per GPU, {verdict} (90 percent of HBM, leaving room for activations)")


if __name__ == "__main__":
    main()
