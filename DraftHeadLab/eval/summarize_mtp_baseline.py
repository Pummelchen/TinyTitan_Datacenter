#!/usr/bin/env python3
"""Summarize DHT-04 baseline reports (reports/dht04/K<K>_epoch.txt).

Parses NANO_CONTINUOUS4_EPOCH lines:
  NANO_CONTINUOUS4_EPOCH rank=0 prefillNew=%d decodeGen=%d wall=%.3fs(agg=%.2ftok/s)
    mtp[steps=%llu acc=%llu/%llu sl=%llu fb=%llu desync=%llu]
    L1hit=%llu L2hit=%llu PFhit=%llu NVMe=%llu swapIn=%llu swapOut=%llu IOGPU=%.1fMiB

Per request (counters reset per request):
  p     = acc / prop          (per-draft token acceptance)
  E[A]  = 1 + acc / steps    (accepted drafts per verify step + 1 bonus token)
  tok/s = decodeGen / wall   (aggregate decode throughput)

Usage: python3 eval/summarize_mtp_baseline.py reports/dht04
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

EPOCH_RE = re.compile(
    r"NANO_CONTINUOUS4_EPOCH rank=0 prefillNew=(\d+) decodeGen=(\d+) "
    r"wall=([\d.]+)s\(agg=([\d.]+)tok/s\) "
    r"mtp\[steps=(\d+) acc=(\d+)/(\d+) sl=(\d+) fb=(\d+) desync=(\d+)\] "
    r"L1hit=(\d+) L2hit=(\d+) PFhit=(\d+) NVMe=(\d+) "
    r"swapIn=(\d+) swapOut=(\d+) IOGPU=([\d.]+)MiB"
)


def parse_line(line: str) -> dict | None:
    m = EPOCH_RE.search(line)
    if not m:
        return None
    g = m.groups()
    return {
        "prefillNew": int(g[0]), "decodeGen": int(g[1]),
        "wall": float(g[2]), "aggTokS": float(g[3]),
        "steps": int(g[4]), "acc": int(g[5]), "prop": int(g[6]),
        "sl": int(g[7]), "fb": int(g[8]), "desync": int(g[9]),
        "L1hit": int(g[10]), "L2hit": int(g[11]), "PFhit": int(g[12]),
        "NVMe": int(g[13]), "swapIn": int(g[14]), "swapOut": int(g[15]),
        "IOGPUMiB": float(g[16]),
    }


def main() -> int:
    reports = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/dht04")
    rows = []
    for f in sorted(reports.glob("K*_epoch.txt")):
        k = f.name.split("_")[0]  # K0, K1, ...
        lines = [l for l in f.read_text().splitlines() if l.strip()]
        parsed = [p for p in (parse_line(l) for l in lines) if p]
        for i, p in enumerate(parsed):
            tag = "cold" if i == 0 else ("warm" if i == 1 else f"req{i}")
            p["K"] = k
            p["tag"] = tag
            if p["prop"] > 0:
                p["p"] = p["acc"] / p["prop"]
            else:
                p["p"] = None
            if p["steps"] > 0:
                p["EA"] = 1.0 + p["acc"] / p["steps"]
            else:
                p["EA"] = None
            rows.append(p)

    if not rows:
        print("no epoch lines found")
        return 1

    hdr = (f"{'K':>3} {'req':>5} {'tok/s':>7} {'wall_s':>7} {'gen':>5} "
           f"{'p':>6} {'E[A]':>5} {'steps':>6} {'acc/prop':>10} "
           f"{'NVMe':>6} {'swapOut':>7} {'IOGPU':>7}")
    print(hdr)
    for r in rows:
        p = f"{r['p']:.3f}" if r["p"] is not None else "  -"
        ea = f"{r['EA']:.2f}" if r["EA"] is not None else "  -"
        print(f"{r['K']:>3} {r['tag']:>5} {r['aggTokS']:7.2f} {r['wall']:7.2f} "
              f"{r['decodeGen']:5d} {p:>6} {ea:>5} {r['steps']:6d} "
              f"{r['acc']}/{r['prop']:<6} {r['NVMe']:6d} {r['swapOut']:7d} "
              f"{r['IOGPUMiB']:6.0f}M")

    # gate summary
    bad = [r for r in rows if r["swapOut"] > 0]
    print()
    print(f"zero-swap gate: {'PASS' if not bad else 'FAIL'} "
          f"({len(bad)} requests with swapOut>0)")
    iogpu_max = max(r["IOGPUMiB"] for r in rows)
    print(f"max IOGPU: {iogpu_max:.0f} MiB (cliff 4,300 MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
