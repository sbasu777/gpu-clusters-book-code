#!/usr/bin/env python3
"""Read an NCCL_DEBUG=INFO log (Listing 4.4) and report what matters.

  - NCCL version
  - channel count and the GPU order on each ring (should be identical across channels)
  - "Connected all rings" and "Connected all trees"
  - any "Connection failed" / "Channel build aborted" / WARN lines

Usage: python3 parse_nccl_log.py nccl_node1_1234.log
"""
import re
import sys


def parse(text: str) -> dict:
    info = {"version": None, "channels": {}, "rings": False, "trees": False, "bootstrap": None, "errors": []}
    for ln in text.splitlines():
        if m := re.search(r"NCCL version (\S+)", ln):
            info["version"] = m.group(1)
        elif m := re.search(r"Bootstrap : Using (\S+)", ln):
            info["bootstrap"] = m.group(1)
        elif m := re.search(r"Channel (\d+)/(\d+) :\s+([\d ]+)$", ln.strip()):
            idx, total, order = int(m.group(1)), int(m.group(2)), tuple(int(x) for x in m.group(3).split())
            info["channels"][idx] = order
            info["total_channels"] = total
        elif "Connected all rings" in ln:
            info["rings"] = True
        elif "Connected all trees" in ln:
            info["trees"] = True
        elif re.search(r"Connection failed|Channel build aborted|NCCL WARN|NCCL ERROR", ln):
            info["errors"].append(ln.strip())
    return info


def main() -> int:
    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else sys.stdin.read()
    info = parse(text)
    print(f"NCCL version: {info['version']}   bootstrap: {info['bootstrap']}")
    ch = info["channels"]
    if ch:
        orders = set(ch.values())
        print(f"channels: {len(ch)} seen of {info.get('total_channels')} built; "
              f"{'uniform ring order ' + str(next(iter(orders))) if len(orders) == 1 else 'ASYMMETRIC ring orders: ' + str(sorted(orders))}")
    else:
        print("channels: none found (was NCCL_DEBUG=INFO set on rank 0?)")
    print(f"rings connected: {info['rings']}   trees connected: {info['trees']}")
    ok = info["rings"] and info["trees"] and not info["errors"] and ch and len(set(ch.values())) == 1
    for e in info["errors"][:10]:
        print("  " + e)
    print("NCCL init OK" if ok else "NCCL init SUSPECT: investigate before training")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
