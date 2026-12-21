#!/usr/bin/env python3
"""Offline 4-rank cache-policy trace replay under identical byte budget (Phase 3).

Replays captured 4-rank `.routes.bin` traces (together with exact prefill warm-state or cold-start decode trace)
under identical per-node physical slab byte budget (`3,392 * 816 KiB = 2,035 * 544 KiB + 2,035 * 816 KiB = 2,702.7 MiB/node`)
across all 5 required Phase 3 policy families:

1. `independent_dual_lru_lfu` (Current production: 2 independent narrow/wide pools per rank, 2-bit Clock-LFU shield)
2. `independent_dual_pure_lru` (2 independent narrow/wide pools per rank, pure LRU without LFU shield)
3. `rotation_class_4pool_synchronized` (4 synchronized rotation-class pools `(layer + expert) & 3`, `1,017/1,018` slots per class on ALL 4 ranks -> 100% identical 4-rank cache residency, ZERO partial-residency divergence, ZERO wasted byte padding: 2 classes are narrow `544 KiB` and 2 classes are wide `816 KiB` on every rank!)
4. `cluster_wide_cost_aware_dual` (Independent dual-stride pools, but LFU/eviction priority weights wide `816 KiB` slices higher than narrow `544 KiB` slices or synchronizes eviction victim age across the pair of wide owners vs narrow owners)
5. `layer_aware_rotation_synchronized` (Synchronized 4-rotation-class pools with layer-miss-weighted LFU protection so high-churn early layers 0..7 cannot thrash recurring middle/late-layer experts, or vice versa).

Evaluates for each policy:
- Total misses per rank
- Total miss MiB per rank
- Partially resident slots (`1..3` of 4 ranks hit -> pure straggler divergence!)
- Miss-containing layers per rank
- Cluster union miss-containing layers (`layers where ANY rank misses` -> critical-path collective stall layers!)
- Critical-path per-layer max rank miss bytes (`sum_{token, layer} max_{r in 0..3} miss_bytes(token, layer, r)`), which directly models the 4-rank synchronization barrier cost!
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import pathlib
import struct

ROUTE_STRUCT = struct.Struct("<HBB")
NARROW_BYTES = 557_056  # 544 KiB
WIDE_BYTES = 835_584  # 816 KiB


def is_wide(layer: int, expert: int, rank: int) -> bool:
    rot = (layer + expert) & 3
    return rank == rot or rank == ((rot + 1) & 3)


def rot_class(layer: int, expert: int) -> int:
    return (layer + expert) & 3


class IntrusivePool:
    """Exact replica of SynchronizedGlobalExpertCache single pool with configurable LFU shield."""

    def __init__(
        self, capacity: int, lfu_cap: int = 3, lfu_scan: int = 16, init_hit_fn: Callable[[int, int], int] | None = None
    ):
        self.capacity = capacity
        self.lfu_cap = lfu_cap
        self.lfu_scan = lfu_scan
        self.init_hit_fn = init_hit_fn
        self.key_to_slot: dict[tuple[int, int], int] = {}
        self.slot_to_key: list[tuple[int, int] | None] = [None] * capacity
        self.prev = [-1] * capacity
        self.next = [-1] * capacity
        self.head = -1
        self.tail = -1
        self.free = list(range(capacity - 1, -1, -1))
        self.hit_count = [0] * capacity

    def _unlink(self, s: int) -> None:
        p = self.prev[s]
        n = self.next[s]
        if p >= 0:
            self.next[p] = n
        else:
            self.head = n
        if n >= 0:
            self.prev[n] = p
        else:
            self.tail = p
        self.prev[s] = -1
        self.next[s] = -1

    def _append_tail(self, s: int) -> None:
        t = self.tail
        self.prev[s] = t
        self.next[s] = -1
        if t >= 0:
            self.next[t] = s
        else:
            self.head = s
        self.tail = s

    def access(self, layer: int, expert: int) -> bool:
        key = (layer, expert)
        existing = self.key_to_slot.get(key, -1)
        if existing >= 0:
            if self.lfu_cap > 0 and self.hit_count[existing] < self.lfu_cap:
                self.hit_count[existing] += 1
            if existing != self.tail:
                self._unlink(existing)
                self._append_tail(existing)
            return True

        if self.free:
            slot = self.free.pop()
        else:
            victim = self.head
            if self.lfu_cap > 0 and self.lfu_scan > 0:
                cur = self.head
                scanned = 0
                while cur >= 0 and scanned < self.lfu_scan:
                    if self.hit_count[cur] == 0:
                        victim = cur
                        break
                    self.hit_count[cur] -= 1
                    cur = self.next[cur]
                    scanned += 1
            slot = victim
            self._unlink(slot)
            ev = self.slot_to_key[slot]
            if ev is not None:
                del self.key_to_slot[ev]

        self.hit_count[slot] = self.init_hit_fn(layer, expert) if self.init_hit_fn else 0
        self.slot_to_key[slot] = key
        self.key_to_slot[key] = slot
        self._append_tail(slot)
        return False


class RankCachePolicy:
    def access(self, layer: int, expert: int) -> bool:
        raise NotImplementedError


class DualStrideRankCache(RankCachePolicy):
    def __init__(
        self, rank: int, narrow_cap: int, wide_cap: int, lfu_cap: int = 3, lfu_scan: int = 16, wide_bonus: int = 0
    ):
        self.rank = rank
        self.narrow = IntrusivePool(narrow_cap, lfu_cap=lfu_cap, lfu_scan=lfu_scan)
        self.wide = IntrusivePool(
            wide_cap,
            lfu_cap=lfu_cap + wide_bonus,
            lfu_scan=lfu_scan,
            init_hit_fn=(lambda _layer, _expert: wide_bonus) if wide_bonus > 0 else None,
        )

    def access(self, layer: int, expert: int) -> bool:
        if is_wide(layer, expert, self.rank):
            return self.wide.access(layer, expert)
        return self.narrow.access(layer, expert)


class FourRotationClassRankCache(RankCachePolicy):
    """Partitions each rank's 2,035 narrow + 2,035 wide physical slots into 4 exact rotation-class pools!

    Key insight:
    For rotation class `c = (layer + expert) & 3`:
    - On rank `r`, class `c` is ALWAYS wide if `r == c` or `r == (c + 1) & 3`, and ALWAYS narrow otherwise!
    - Specifically, for EVERY rank `r`, exactly TWO rotation classes are wide (`c = r` and `c = (r - 1) & 3`)
      and TWO rotation classes are narrow (`c = (r + 1) & 3` and `c = (r + 2) & 3`)!
    -Wait: check the byte budget if every class `c in 0..3` gets `caps[c]` slots across all 4 ranks!
      On rank 0: wide classes are `c=0, c=3` (`caps[0] + caps[3] <= 2035`), narrow classes are `c=1, c=2` (`caps[1] + caps[2] <= 2035`).
      On rank 1: wide classes are `c=0, c=1` (`caps[0] + caps[1] <= 2035`), narrow classes are `c=2, c=3` (`caps[2] + caps[3] <= 2035`).
      On rank 2: wide classes are `c=1, c=2` (`caps[1] + caps[2] <= 2035`), narrow classes are `c=3, c=0` (`caps[3] + caps[0] <= 2035`).
      On rank 3: wide classes are `c=2, c=3` (`caps[2] + caps[3] <= 2035`), narrow classes are `c=0, c=1` (`caps[0] + caps[1] <= 2035`).
      Setting `caps = [1017, 1017, 1017, 1017]` (`4,068` slots total, `2,034` narrow + `2,034` wide on EVERY rank,
      using `2,701.4 MiB <= 2,702.7 MiB` = 99.95% of the exact byte budget!) makes all 4 ranks run IDENTICAL
      per-class capacities and IDENTICAL eviction sequences!
      Result: 100% cluster-synchronized cache residency on all 4 ranks with ZERO communication and ZERO byte budget increase!
    """

    def __init__(
        self,
        per_class_cap: int = 1017,
        lfu_cap: int = 3,
        lfu_scan: int = 16,
        layer_bonus_fn: Callable[[int, int], int] | None = None,
    ):
        self.pools = [
            IntrusivePool(per_class_cap, lfu_cap=lfu_cap, lfu_scan=lfu_scan, init_hit_fn=layer_bonus_fn)
            for _ in range(4)
        ]

    def access(self, layer: int, expert: int) -> bool:
        return self.pools[rot_class(layer, expert)].access(layer, expert)


class LayerPartitionedSynchronizedCache(RankCachePolicy):
    """Allocates synchronized 4-rotation-class slots per layer (`48 * 4` micro-pools, ~21 slots/class/layer -> 84–85 slots/layer)."""

    def __init__(self, total_per_class: int = 1017, lfu_cap: int = 3, lfu_scan: int = 8):
        # Distribute 1,017 slots across 48 layers per rotation class (21 * 48 = 1008, +1 for layers 0..8 = 1017)
        self.pools = []
        for ly in range(48):
            c_cap = (total_per_class // 48) + (1 if ly < (total_per_class % 48) else 0)
            self.pools.append([IntrusivePool(c_cap, lfu_cap=lfu_cap, lfu_scan=lfu_scan) for _ in range(4)])

    def access(self, layer: int, expert: int) -> bool:
        return self.pools[layer][rot_class(layer, expert)].access(layer, expert)


def load_canonical_routes(routes_bin: pathlib.Path) -> tuple[int, list[list[list[int]]]]:
    raw = routes_bin.read_bytes()
    total_slots = len(raw) // ROUTE_STRUCT.size
    tokens = total_slots // (48 * 10)
    trace: list[list[list[int]]] = []
    idx = 0
    for _ in range(tokens):
        t_layers: list[list[int]] = []
        for _ in range(48):
            exps: list[int] = []
            for _ in range(10):
                eid, _, _ = ROUTE_STRUCT.unpack_from(raw, idx * ROUTE_STRUCT.size)
                exps.append(eid)
                idx += 1
            t_layers.append(exps)
        trace.append(t_layers)
    return tokens, trace


def evaluate_policy(
    name: str,
    make_rank_cache: Callable[[int], RankCachePolicy],
    trace: list[list[list[int]]],
    warmup_tokens: int = 0,
) -> dict[str, object]:
    caches = [make_rank_cache(r) for r in range(4)]
    tokens = len(trace)
    meas_tokens = max(1, tokens - warmup_tokens)

    misses = [0, 0, 0, 0]
    miss_bytes = [0, 0, 0, 0]
    miss_layers = [0, 0, 0, 0]
    cluster_miss_layers = 0
    fully_res = 0
    part_res = 0
    fully_miss = 0
    crit_path_max_rank_miss_bytes = 0
    crit_path_max_rank_misses = 0

    for tok_idx, tok_layers in enumerate(trace):
        measuring = tok_idx >= warmup_tokens
        for ly, experts in enumerate(tok_layers):
            r_layer_misses = [0, 0, 0, 0]
            r_layer_bytes = [0, 0, 0, 0]
            for eid in experts:
                hits = [caches[r].access(ly, eid) for r in range(4)]
                if not measuring:
                    continue
                hc = sum(1 for h in hits if h)
                if hc == 4:
                    fully_res += 1
                elif hc == 0:
                    fully_miss += 1
                else:
                    part_res += 1
                for r in range(4):
                    if not hits[r]:
                        misses[r] += 1
                        b = WIDE_BYTES if is_wide(ly, eid, r) else NARROW_BYTES
                        miss_bytes[r] += b
                        r_layer_misses[r] += 1
                        r_layer_bytes[r] += b
            if measuring:
                for r in range(4):
                    if r_layer_misses[r] > 0:
                        miss_layers[r] += 1
                if any(m > 0 for m in r_layer_misses):
                    cluster_miss_layers += 1
                crit_path_max_rank_miss_bytes += max(r_layer_bytes)
                crit_path_max_rank_misses += max(r_layer_misses)

    return {
        "policy": name,
        "measured_tokens": meas_tokens,
        "avg_rank_misses_per_tok": sum(misses) / 4.0 / meas_tokens,
        "max_rank_layer_misses_per_tok": crit_path_max_rank_misses / float(meas_tokens),
        "avg_rank_miss_mib_per_tok": (sum(miss_bytes) / 4.0) / (1024.0 * 1024.0) / meas_tokens,
        "critical_path_max_rank_miss_mib_per_tok": crit_path_max_rank_miss_bytes / (1024.0 * 1024.0) / meas_tokens,
        "avg_rank_miss_layers_per_tok": (sum(miss_layers) / 4.0) / meas_tokens,
        "cluster_union_miss_layers_per_tok": cluster_miss_layers / float(meas_tokens),
        "fully_resident_slots": fully_res,
        "partially_resident_divergent_slots": part_res,
        "fully_missing_slots": fully_miss,
        "per_rank_misses": misses,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes-bin", required=True, type=pathlib.Path)
    ap.add_argument("--warmup-tokens", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()

    tokens, trace = load_canonical_routes(args.routes_bin)
    policies: list[tuple[str, Callable[[int], RankCachePolicy]]] = [
        ("1_current_independent_dual_lru_lfu", lambda r: DualStrideRankCache(r, 2035, 2035, lfu_cap=3, lfu_scan=16)),
        ("2_independent_dual_pure_lru", lambda r: DualStrideRankCache(r, 2035, 2035, lfu_cap=0, lfu_scan=0)),
        ("3_rotation_4pool_sync_lru_lfu", lambda r: FourRotationClassRankCache(1017, lfu_cap=3, lfu_scan=16)),
        ("4_rotation_4pool_sync_pure_lru", lambda r: FourRotationClassRankCache(1017, lfu_cap=0, lfu_scan=0)),
        (
            "5_cluster_wide_cost_aware_dual",
            lambda r: DualStrideRankCache(r, 2035, 2035, lfu_cap=3, lfu_scan=16, wide_bonus=1),
        ),
        ("6_layer_partitioned_4pool_sync", lambda r: LayerPartitionedSynchronizedCache(1017, lfu_cap=3, lfu_scan=8)),
        (
            "7_layer_weighted_rotation_4pool_sync",
            lambda r: FourRotationClassRankCache(
                1017, lfu_cap=4, lfu_scan=16, layer_bonus_fn=lambda ly, _: 1 if ly >= 8 else 0
            ),
        ),
    ]

    results = [evaluate_policy(name, fn, trace, warmup_tokens=args.warmup_tokens) for name, fn in policies]
    out_obj = {"total_tokens": tokens, "warmup_tokens": args.warmup_tokens, "policies": results}
    if args.out:
        args.out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out_obj, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
