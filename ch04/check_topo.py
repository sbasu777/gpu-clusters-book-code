#!/usr/bin/env python3
"""Parse `nvidia-smi topo -m` and confirm the full NVLink mesh.

Chapter 2, section 2.6, and Chapter 4, section 4.2. On a healthy Hopper
baseboard every off-diagonal GPU-to-GPU cell is NV18 (NV12 on A100). Any
PHB, PXB, or SYS between two GPUs on the same baseboard means the NVSwitch
path is broken and the firmware has fallen back to a path roughly an order
of magnitude slower.

Usage:
    nvidia-smi topo -m | python3 check_topo.py --expect NV18
    python3 check_topo.py --expect NV18 --file baseline/topo.txt

Exit status is 0 for a clean mesh, 1 for any degradation.
"""
import argparse
import re
import sys

NON_NVLINK = {"PIX", "PXB", "PHB", "NODE", "SYS"}


def parse_matrix(text: str) -> dict[tuple[str, str], str]:
    """Return {(gpu_a, gpu_b): link} for every GPU-to-GPU pair."""
    rows = [ln.split() for ln in text.splitlines() if ln.strip().startswith("GPU")]
    header = next((r for r in rows if r[0] == "GPU0" and len(r) > 1 and r[1] == "GPU1"), None)
    # Header row: GPU0 GPU1 ... ; data rows start with GPUn then the cells.
    if header is None:
        # Some drivers print the header as "\tGPU0\tGPU1..." which lstrip() folds into a data-looking row.
        header = rows[0]
    gpu_cols = [c for c in header if re.fullmatch(r"GPU\d+", c)]
    pairs = {}
    for r in rows:
        if r is header:
            continue
        if not re.fullmatch(r"GPU\d+", r[0]):
            continue
        cells = r[1:1 + len(gpu_cols)]
        if len(cells) != len(gpu_cols):
            continue
        for col, cell in zip(gpu_cols, cells):
            if col != r[0]:
                pairs[(r[0], col)] = cell
    return pairs


def check(pairs: dict, expect: str) -> list[str]:
    problems = []
    for (a, b), link in sorted(pairs.items()):
        if link in NON_NVLINK:
            problems.append(f"{a}->{b}: {link} (NVSwitch path broken; catastrophic-mesh signature)")
        elif link.startswith("NV") and link != expect:
            problems.append(f"{a}->{b}: {link}, expected {expect} (partial-mesh signature, dead lanes)")
        elif not link.startswith("NV"):
            problems.append(f"{a}->{b}: unrecognized link type {link!r}")
    return problems


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--expect", default="NV18", help="NV18 for H100/H200/B200, NV12 for A100")
    p.add_argument("--file", help="read saved topo output instead of stdin")
    args = p.parse_args()
    text = open(args.file).read() if args.file else sys.stdin.read()
    pairs = parse_matrix(text)
    if not pairs:
        print("could not find a GPU matrix in the input", file=sys.stderr)
        return 2
    n_gpus = len({a for a, _ in pairs})
    problems = check(pairs, args.expect)
    if problems:
        print(f"{n_gpus} GPUs: mesh DEGRADED, {len(problems)} bad pair(s)")
        for pr in problems:
            print("  " + pr)
        return 1
    print(f"{n_gpus} GPUs: full mesh, every pair {args.expect}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
