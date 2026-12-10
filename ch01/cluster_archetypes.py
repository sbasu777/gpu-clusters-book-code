#!/usr/bin/env python3
"""Table 1.1 as data, plus a rough rack-power estimate.

The power figures are the per-node server draw from Chapter 2 (8 H100 SXM
plus CPUs, memory, NICs, and fans lands at 10 to 14 kW), multiplied by node
count. They are planning numbers, not measurements.
"""
import argparse

# Table 1.1: cluster size archetypes in the 2-to-64-GPU range.
ARCHETYPES = [
    {"gpus": "1 to 2", "nodes": 1, "use": "Local development, model sandboxing, small inference",
     "network": "PCIe, plus an NVLink bridge on cards that support one", "power_kw": "0.7 to 2"},
    {"gpus": "4 to 8", "nodes": 1, "use": "Fine-tuning, single-node training, batch inference",
     "network": "NVLink within node", "power_kw": "3 to 14"},
    {"gpus": "16", "nodes": 2, "use": "Multi-node training of mid-sized models, larger fine-tunes",
     "network": "InfiniBand or RoCEv2 between nodes", "power_kw": "8 to 25"},
    {"gpus": "32", "nodes": 4, "use": "Pre-training small to mid models, scaled fine-tuning",
     "network": "RDMA fabric on 1 leaf switch", "power_kw": "16 to 50"},
    {"gpus": "64", "nodes": 8, "use": "Distributed training at the top of this book's range, the edge of a single leaf tier",
     "network": "RDMA fabric on 1 or 2 leaf switches", "power_kw": "32 to 110"},
]

# Whole-server draw for an 8-GPU node, in kW (Chapter 2, section 2.4, and Table 4.1 TDPs).
NODE_KW = {
    "a100": (6.0, 8.0),    # 8 x 400 to 500 W plus host
    "h100": (10.0, 14.0),  # 8 x 700 W plus host
    "h200": (10.0, 14.0),  # same board, same TDP as H100
    "l40s": (4.0, 5.0),    # 8 x 350 W PCIe plus host
}


def rack_power_kw(nodes: int, gpu: str) -> tuple[float, float]:
    lo, hi = NODE_KW[gpu.lower()]
    return nodes * lo, nodes * hi


def print_table() -> None:
    print(f"{'GPUs':<8}{'Nodes':<7}{'Network':<55}{'Power (kW)':<12}Typical use")
    for a in ARCHETYPES:
        print(f"{a['gpus']:<8}{a['nodes']:<7}{a['network']:<55}{a['power_kw']:<12}{a['use']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nodes", type=int, help="number of 8-GPU nodes")
    p.add_argument("--gpu", default="h100", choices=sorted(NODE_KW))
    args = p.parse_args()
    print_table()
    if args.nodes:
        lo, hi = rack_power_kw(args.nodes, args.gpu)
        print(f"\n{args.nodes} x 8-GPU {args.gpu.upper()} nodes: roughly {lo:.0f} to {hi:.0f} kW sustained")
