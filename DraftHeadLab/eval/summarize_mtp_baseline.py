#!/usr/bin/env python3
"""Summarize DHT-04 baseline reports (`reports/dht04/*_epoch.txt`).

Parses `NANO_CONTINUOUS4_EPOCH` lines:
  NANO_CONTINUOUS4_EPOCH rank=0 prefillNew=%d decodeGen=%d wall=%.3fs(agg=%.2ftok/s)
    mtp[steps=%llu acc=%llu/%llu sl=%llu fb=%llu desync=%llu]
    L1hit=%llu L2hit=%llu PFhit=%llu NVMe=%llu swapIn=%llu swapOut=%llu IOGPU=%.1fMiB

BUG-07 Exact Engine Counter Reconciliation (`NanoDistributedBackend.swift:10790-11010`):
  In `stepSpeculativeMTP`:
  - `steps` (`mtpVerifySteps`) is incremented ONLY inside `verifyCausalTokens(tokens:)` (`V = 1 + drafts.count >= 2`).
    Each verify step consumes `1` verified bonus token + `acceptedCount` drafts = `1 + acceptedCount` tokens!
  - Whenever `NanoAdaptiveMTPGate` recommends `K = 0` (the 2 mandatory cold warmup steps or `< 88%` L1 hit rate),
    OR when `c1.top1Margin < c1MinMargin` (`1.25` default at `0%`), `stepSpeculativeMTP` takes the fast 1-token
    `advanceSingleToken` bypass (`1` token emitted, `0` verify steps, `0` proposed drafts, while `sl + fb` still
    increments on the `c1` margin check!).
  - Furthermore, step 0 (`sampleSlotInitialToken`, TTFT) emits `1` initial post-prefill token before the decode loop.

  Therefore, for a generation of `decodeGen` tokens:
    1. `verify_emitted = steps + acc`  (exact tokens produced by `verifyCausalTokens` passes)
    2. `bypass_steps   = max(0, (decodeGen - 1) - (steps + acc))`
       (exact count of `K = 0` / low-margin `c1` fast-bypass 1-token decode steps!)
    3. `total_decode_steps = 1 + steps + bypass_steps = decodeGen - acc`
       (1 initial TTFT sample + `steps` verify passes + `bypass_steps` 1-token decode passes!)
    4. `E[A]_verify  = 1 + acc / steps`
       (tokens emitted per speculative verify pass — bounded strictly by `[1.0, K + 1]`!)
    5. `E[A]_overall = decodeGen / (decodeGen - acc)`
       (effective tokens emitted per total model forward pass across verify + gated-bypass steps —
        bounded strictly by `[1.0, K + 1]`, reconciling why `decodeGen / steps` previously exceeded `K + 1`!)

Usage:
  python3 eval/summarize_mtp_baseline.py reports/dht04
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
    gen = int(g[1])
    steps = int(g[4])
    acc = int(g[5])
    prop = int(g[6])
    sl = int(g[7])
    fb = int(g[8])
    total_passes = max(1, gen - acc)
    bypass_steps = max(0, (gen - 1) - (steps + acc))
    return {
        "prefillNew": int(g[0]),
        "decodeGen": gen,
        "wall": float(g[2]),
        "aggTokS": float(g[3]),
        "steps": steps,
        "bypassSteps": bypass_steps,
        "totalPasses": total_passes,
        "acc": acc,
        "prop": prop,
        "sl": sl,
        "fb": fb,
        "desync": int(g[9]),
        "L1hit": int(g[10]),
        "L2hit": int(g[11]),
        "PFhit": int(g[12]),
        "NVMe": int(g[13]),
        "swapIn": int(g[14]),
        "swapOut": int(g[15]),
        "IOGPUMiB": float(g[16]),
        "p": (acc / prop) if prop > 0 else None,
        "EA_verify": (1.0 + acc / steps) if steps > 0 else None,
        "EA_overall": (gen / total_passes) if steps > 0 else 1.0,
        "stepMs_overall": (float(g[2]) * 1000.0 / total_passes),
    }


def main() -> int:
    reports = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/dht04")
    rows = []
    for f in sorted(reports.glob("*_epoch.txt")):
        label = f.name[: -len("_epoch.txt")]
        lines = [line for line in f.read_text().splitlines() if line.strip()]
        parsed = [p for p in (parse_line(line) for line in lines) if p]
        for i, p in enumerate(parsed):
            tag = "cold" if i == 0 else ("warm" if i == 1 else f"req{i}")
            p["label"] = label
            p["tag"] = tag
            rows.append(p)

    if not rows:
        print("no epoch lines found")
        return 1

    hdr = (
        f"{'cfg':>12} {'req':>5} {'tok/s':>7} {'wall_s':>7} {'gen':>5} "
        f"{'p':>6} {'EA_ver':>6} {'EA_all':>6} {'ver/byp':>9} {'step_ms':>7} "
        f"{'acc/prop':>10} {'NVMe':>6} {'swapOut':>7} {'IOGPU':>7}"
    )
    print(hdr)
    for r in rows:
        p = f"{r['p']:.3f}" if r["p"] is not None else "  -"
        ea_v = f"{r['EA_verify']:.2f}" if r["EA_verify"] is not None else "  -"
        ea_a = f"{r['EA_overall']:.2f}" if r["EA_overall"] is not None else " 1.00"
        vb = f"{r['steps']}/{r['bypassSteps']}"
        print(
            f"{r['label']:>12} {r['tag']:>5} {r['aggTokS']:7.2f} {r['wall']:7.2f} "
            f"{r['decodeGen']:5d} {p:>6} {ea_v:>6} {ea_a:>6} {vb:>9} {r['stepMs_overall']:7.1f} "
            f"{r['acc']}/{r['prop']:<6} {r['NVMe']:6d} {r['swapOut']:7d} "
            f"{r['IOGPUMiB']:6.0f}M"
        )

    bad = [r for r in rows if r["swapOut"] > 0]
    print()
    print(
        f"zero-swap gate: {'PASS' if not bad else 'FAIL'} "
        f"({len(bad)} requests with swapOut>0)"
    )
    iogpu_max = max(r["IOGPUMiB"] for r in rows)
    print(f"max IOGPU: {iogpu_max:.0f} MiB (cliff 4,300 MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
