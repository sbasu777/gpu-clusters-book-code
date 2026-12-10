#!/usr/bin/env python3
"""Grade all_reduce_perf output against Table 4.3.

Expected AllReduce busbw at 1 GB on a single 8-GPU node:
  A100 SXM4 (NVLink 3)   230 to 250 GB/s
  H100 SXM5 (NVLink 4)   470 to 490 GB/s   (NCCL 2.18: 380 to 410)
  H200 SXM5 (NVLink 4)   470 to 500 GB/s
  L40S PCIe (no NVLink)   under 32 GB/s     (bounded by the PCIe Gen4 x16 link rate)
  B200 SXM  (NVLink 5)   850 to 950 GB/s

Within 10 percent of the target: healthy. More than 20 percent below it:
degraded, even if everything else looks fine. L40S has no target range, only
the 32 GB/s ceiling, so its result is reported and not graded: compare it
with your own saved baseline.

Usage: python3 check_busbw.py --gpu h100 all_reduce.txt
"""
import argparse
import re
import sys

TARGETS = {  # (low, high) busbw GB/s at 1 GB
    "a100": (230, 250), "h100": (470, 490), "h200": (470, 500), "b200": (850, 950),
}
CEILINGS = {"l40s": 32}  # no NVLink: busbw cannot exceed the PCIe Gen4 x16 rate, GB/s per direction


def parse(text: str) -> list[tuple[int, float, float, int]]:
    """Return [(size_bytes, algbw, busbw, wrong)] from the out-of-place columns."""
    rows = []
    for ln in text.splitlines():
        if ln.lstrip().startswith("#") or not ln.strip():
            continue
        parts = ln.split()
        # size count type redop [root] time algbw busbw #wrong [time algbw busbw #wrong]
        if len(parts) >= 8 and parts[0].isdigit():
            try:
                # the first "d.dd" column after redop (and the optional root column) is the time
                i = next(k for k in range(3, 6) if re.fullmatch(r"\d+\.\d+", parts[k]))
                rows.append((int(parts[0]), float(parts[i + 1]), float(parts[i + 2]), int(parts[i + 3])))
            except (StopIteration, ValueError):
                continue
    return rows


def grade(busbw: float, gpu: str) -> tuple[str, float]:
    lo, hi = TARGETS[gpu]
    pct = 100 * busbw / lo
    if busbw >= lo * 0.9:
        return "HEALTHY", pct
    if busbw >= lo * 0.8:
        return "MARGINAL", pct
    return "DEGRADED", pct


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", default="h100", choices=sorted(TARGETS) + sorted(CEILINGS))
    p.add_argument("--size", type=int, default=1 << 30, help="message size to grade (bytes), default 1 GB")
    p.add_argument("file", nargs="?")
    a = p.parse_args()
    rows = parse(open(a.file).read() if a.file else sys.stdin.read())
    if not rows:
        print("no result rows found", file=sys.stderr)
        return 2
    wrong = sum(r[3] for r in rows)
    if wrong:
        print(f"DATA CHECK FAILED: {wrong} wrong elements across the sweep (bad HBM or flaky NVSwitch)")
    row = min(rows, key=lambda r: abs(r[0] - a.size))
    if a.gpu in CEILINGS:
        print(f"{row[0]/2**30:.0f} GiB: algbw {row[1]:.1f}  busbw {row[2]:.1f} GB/s  "
              f"(no NVLink; bounded by the PCIe rate of {CEILINGS[a.gpu]} GB/s) -> compare with your saved baseline")
        return 1 if wrong else 0
    verdict, pct = grade(row[2], a.gpu)
    lo, hi = TARGETS[a.gpu]
    print(f"{row[0]/2**30:.0f} GiB: algbw {row[1]:.1f}  busbw {row[2]:.1f} GB/s  "
          f"(target {lo} to {hi}, {pct:.0f} percent of floor) -> {verdict}")
    peak = max(rows, key=lambda r: r[2])
    print(f"peak busbw in sweep: {peak[2]:.1f} GB/s at {peak[0]/2**20:.0f} MiB")
    return 0 if verdict == "HEALTHY" and not wrong else 1


if __name__ == "__main__":
    sys.exit(main())
