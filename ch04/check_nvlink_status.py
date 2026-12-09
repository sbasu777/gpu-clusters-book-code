#!/usr/bin/env python3
"""Parse `nvidia-smi nvlink -s` (Listing 4.1) and flag GPUs missing links.

Healthy H100/H200: 18 active links per GPU at 26.562 GB/s signaling
(25 GB/s usable per direction after encoding). A100: 12 links.
A GPU with fewer links than its peers has lost contact with one NVSwitch;
the fabric routes around it, and that GPU shows up later as the slow one.
"""
import re
import sys
from collections import OrderedDict


def parse(text: str) -> "OrderedDict[str, list[str]]":
    gpus: "OrderedDict[str, list[str]]" = OrderedDict()
    cur = None
    for ln in text.splitlines():
        m = re.match(r"GPU (\d+):", ln.strip())
        if m:
            cur = f"GPU{m.group(1)}"
            gpus[cur] = []
            continue
        m = re.match(r"Link (\d+):\s+(.+)", ln.strip())
        if m and cur is not None:
            gpus[cur].append(m.group(2).strip())
    return gpus


def main() -> int:
    gpus = parse(sys.stdin.read())
    if not gpus:
        print("no nvlink status found", file=sys.stderr)
        return 2
    counts = {g: sum(1 for s in links if "inactive" not in s.lower()) for g, links in gpus.items()}
    expected = max(counts.values())
    bad = {g: c for g, c in counts.items() if c < expected}
    for g, c in counts.items():
        print(f"  {g}: {c} active links" + ("" if c == expected else f"  <-- expected {expected}"))
    if bad:
        print(f"nvlink DEGRADED: {len(bad)} GPU(s) short of {expected} links")
        return 1
    print(f"nvlink OK: {len(gpus)} GPUs x {expected} active links")
    return 0


if __name__ == "__main__":
    sys.exit(main())
