#!/usr/bin/env python3
"""Analyze 4-rank TTDD binary causal critical-path profiles (.events.bin, .routes.bin, .meta.json).

Produces:
1. Clock-offset & drift calibration bounds across the 4-rank ring (pre vs post generation).
2. Non-double-counted per-token critical-path wall-time reconstruction (Phase 2):
   - Total wall time
   - GPU busy time (merged hardware AGX execution intervals, no double counting across overlapped CBs)
   - GPU idle time
   - Unhidden NVMe wait (interval where GPU is idle and CPU is blocked waiting for missing expert DMA before CB2 submit)
   - NVMe worker queue delay (queueInsert -> workerStart across demand & speculative reads)
   - Collective arrival skew (in rank-0 clock frame: max_r(entry_r) - entry_self, bounded by RTT/2)
   - Pure post-ready transport & reduction time (return_self - max_r(entry_r))
   - CPU active / scheduling gaps (route select, cache resolve, prefetch harvest, CB submission/encoding outside GPU/NVMe/ring)
   - Useful vs wasted speculative I/O (scheduled, ready-before-access, claimed-in-flight, cancelled, evicted-unused)
   - Unattributed wall time
3. Phase 3 four-rank cache residency divergence & straggler analysis:
   - Exact 4-rank hit mask for every (token, layer, topK_slot)
   - Fully resident (4/4 hits), partially resident (1..3 hits -> divergent!), fully missing (0/4 hits)
   - Per-rank misses, miss bytes (544 KiB vs 816 KiB), miss-containing layers, cluster union miss layers
   - Per-layer max_r(duration_r) vs mean_r(duration_r) straggler tax across 96 synchronization boundaries/token
   - Recoverable Phase 4 NVMe single-expert overlap upper bound (ready earlier missing slices held behind slowest read in CB2).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import struct
from collections import defaultdict
from typing import Any

EVENT_STRUCT = struct.Struct("<QIIIBBBB")  # 24 bytes
ROUTE_STRUCT = struct.Struct("<HBB")  # 4 bytes

# CausalEventOp values
OP_CALIB = 1
OP_TOKEN_STEP = 2
OP_GPU_ATTN_ENC = 10
OP_GPU_ATTN_SUB = 11
OP_GPU_ATTN_HW = 12
OP_GPU_ATTN_OBS = 13
OP_GPU_ROUTER_ENC = 14
OP_GPU_ROUTER_SUB = 15
OP_GPU_ROUTER_USE = 16
OP_GPU_SHARED_HW = 17
OP_GPU_RES_SUB = 18
OP_GPU_RES_HW = 19
OP_GPU_RES_DONE = 20
OP_GPU_MISS_ENC = 21
OP_GPU_MISS_SUB = 22
OP_GPU_MISS_HW = 23
OP_GPU_MISS_DONE = 24
OP_GPU_SPEC_SUB = 25
OP_GPU_SPEC_HW = 26
OP_GPU_SPEC_DONE = 27
OP_GPU_PLE_SUB = 28
OP_GPU_PLE_HW = 29
OP_GPU_PLE_DONE = 30
OP_GPU_FINAL_SUB = 31
OP_GPU_FINAL_HW = 32
OP_GPU_FINAL_DONE = 33

OP_NVME_LOOKUP = 40
OP_NVME_Q_INS = 41
OP_NVME_W_START = 42
OP_NVME_PREAD = 43
OP_NVME_USABLE = 44
OP_NVME_CANCEL = 45
OP_NVME_FAIL = 46
OP_NVME_PF_USED = 47
OP_NVME_PF_EVICT = 48

OP_RING_COMP_DONE = 60
OP_RING_ENTRY = 61
OP_RING_SEND = 62
OP_RING_HOP1_PREV = 63
OP_RING_HOP1_NEXT = 64
OP_RING_RELAY = 65
OP_RING_HOP2 = 66
OP_RING_REDUCE = 67
OP_RING_RETURN = 68

OP_CPU_ROUTE = 80
OP_CPU_CACHE = 81
OP_CPU_PF_HARV = 82
OP_CPU_GPU_SUB = 83
OP_CPU_SYNC_WAIT = 84
OP_CPU_RING_WAIT = 85

GPU_HW_OPS = {
    OP_GPU_ATTN_HW,
    OP_GPU_SHARED_HW,
    OP_GPU_RES_HW,
    OP_GPU_MISS_HW,
    OP_GPU_SPEC_HW,
    OP_GPU_PLE_HW,
    OP_GPU_FINAL_HW,
}

FLAG_SPAN_MASK = 0x03
FLAG_INSTANT = 0
FLAG_START = 1
FLAG_END = 2

RING_PHASE_MASK = 0x0C
RING_PHASE_ATTN = 0 << 2
RING_PHASE_MOE = 1 << 2
RING_PHASE_AUX = 2 << 2
RING_PHASE_DECISION = 3 << 2

NVME_WIDE = 1 << 2
NVME_CACHE_HIT = 1 << 3
NVME_PF_HIT = 1 << 4
NVME_SPEC = 1 << 5
NVME_CLAIMED_WAIT = 1 << 6

ROUTE_HIT = 1 << 0
ROUTE_PF_READY = 1 << 1
ROUTE_PF_INFLIGHT = 1 << 2
ROUTE_DEMAND = 1 << 3
ROUTE_WIDE = 1 << 4


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return []
    valid.sort()
    merged = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def sum_intervals(intervals: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in intervals)


def subtract_intervals(base: list[tuple[int, int]], cut: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Returns intervals in `base` that do not overlap `cut` (both merged)."""
    if not base:
        return []
    if not cut:
        return base
    out: list[tuple[int, int]] = []
    j = 0
    for bs, be in base:
        cur = bs
        while j < len(cut) and cut[j][1] <= cur:
            j += 1
        k = j
        while k < len(cut) and cut[k][0] < be:
            cs, ce = cut[k]
            if cs > cur:
                out.append((cur, min(be, cs)))
            cur = max(cur, ce)
            if cur >= be:
                break
            k += 1
        if cur < be:
            out.append((cur, be))
    return out


def intersect_intervals(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def solve_clock_offsets(metas: dict[int, dict[str, Any]], key: str) -> dict[str, Any]:
    """Computes rank r -> rank 0 clock offsets (`t_rank0 = t_r - offset_r_minus_0`) and loop closure residual."""
    # link r -> (r+1)%4 gives (t_{r+1} - t_r)
    deltas: dict[int, int] = {}
    rtts_min: dict[int, int] = {}
    rtts_med: dict[int, int] = {}
    for r in range(4):
        samples = metas[r].get(key) or []
        if samples:
            s0 = samples[0]
            deltas[r] = int(s0["estimatedPeerMinusSelfNs"])
            rtts_min[r] = int(s0["rttMinNs"])
            rtts_med[r] = int(s0["rttMedianNs"])
        else:
            deltas[r] = 0
            rtts_min[r] = 0
            rtts_med[r] = 0
    closure = sum(deltas.values())
    # Distribute loop closure residual evenly across the 4 links (least-squares on 4-cycle)
    adj = [deltas[r] - closure / 4.0 for r in range(4)]
    offset_minus_r0 = {0: 0.0}
    for r in range(3):
        offset_minus_r0[r + 1] = offset_minus_r0[r] + adj[r]
    max_half_rtt = sum(rtts_min.values()) / 4.0
    return {
        "link_deltas_ns": deltas,
        "link_rtt_min_ns": rtts_min,
        "link_rtt_median_ns": rtts_med,
        "cycle_closure_error_ns": closure,
        "rank_minus_rank0_ns": offset_minus_r0,
        "uncertainty_bound_ns": max_half_rtt,
    }


def load_rank_events(path: pathlib.Path) -> list[tuple[int, int, int, int, int, int, int, int]]:
    data = path.read_bytes()
    n = len(data) // EVENT_STRUCT.size
    return [EVENT_STRUCT.unpack_from(data, i * EVENT_STRUCT.size) for i in range(n)]


def load_rank_routes(path: pathlib.Path, tokens: int) -> list[tuple[int, int]]:
    data = path.read_bytes()
    expected = tokens * 48 * 10
    n = min(expected, len(data) // ROUTE_STRUCT.size)
    out = []
    for i in range(n):
        eid, flg, _ = ROUTE_STRUCT.unpack_from(data, i * ROUTE_STRUCT.size)
        out.append((eid, flg))
    return out


def analyze(directory: pathlib.Path, tag: str) -> dict[str, Any]:
    metas = {r: json.loads((directory / f"{tag}-rank{r}.meta.json").read_text(encoding="utf-8")) for r in range(4)}
    pre_clock = solve_clock_offsets(metas, "preCalibration")
    post_clock = solve_clock_offsets(metas, "postCalibration")
    tok_count = min(metas[r]["decodeTokensRecorded"] for r in range(4))

    # Linear clock interpolation from pre to post across decode window for each rank relative to rank 0
    events_by_rank = {r: load_rank_events(directory / f"{tag}-rank{r}.events.bin") for r in range(4)}
    routes_by_rank = {r: load_rank_routes(directory / f"{tag}-rank{r}.routes.bin", tok_count) for r in range(4)}

    # Index token start/end per rank for drift interpolation
    tok_bounds: dict[int, dict[int, list[int]]] = {r: {} for r in range(4)}
    for r in range(4):
        for ts, tok, _, _, _, _, op, flg in events_by_rank[r]:
            if op == OP_TOKEN_STEP:
                b = tok_bounds[r].setdefault(tok, [0, 0])
                if (flg & FLAG_SPAN_MASK) == FLAG_START:
                    b[0] = ts
                elif (flg & FLAG_SPAN_MASK) == FLAG_END:
                    b[1] = ts

    r_t_first = {r: tok_bounds[r][0][0] for r in range(4) if 0 in tok_bounds[r]}
    r_t_last = {r: tok_bounds[r][tok_count - 1][1] for r in range(4) if (tok_count - 1) in tok_bounds[r]}

    def to_r0_ns(r: int, ts: int) -> int:
        if r == 0:
            return ts
        o_pre = pre_clock["rank_minus_rank0_ns"][r]
        o_post = post_clock["rank_minus_rank0_ns"][r]
        t0 = r_t_first.get(r, ts)
        t1 = r_t_last.get(r, ts + 1)
        frac = 0.0 if t1 <= t0 else max(0.0, min(1.0, (ts - t0) / float(t1 - t0)))
        off = o_pre + frac * (o_post - o_pre)
        return int(round(ts - off))

    # Collect cross-rank collective entry & return timestamps in Rank-0 clock frame:
    # key: (tok, layer, ring_phase) -> {rank: (comp_done, entry, hop2, ret)}
    coll_times: dict[tuple[int, int, int], dict[int, list[int]]] = defaultdict(
        lambda: {r: [0, 0, 0, 0] for r in range(4)}
    )
    for r in range(4):
        for ts, tok, _, _, _, ly, op, flg in events_by_rank[r]:
            if tok >= tok_count:
                continue
            if op in (OP_RING_COMP_DONE, OP_RING_ENTRY, OP_RING_HOP2, OP_RING_RETURN):
                ph = flg & RING_PHASE_MASK
                if ph in (RING_PHASE_ATTN, RING_PHASE_MOE) and ly < 48:
                    slot = coll_times[(tok, ly, ph)][r]
                    ts0 = to_r0_ns(r, ts)
                    if op == OP_RING_COMP_DONE:
                        slot[0] = ts0
                    elif op == OP_RING_ENTRY:
                        slot[1] = ts0
                    elif op == OP_RING_HOP2:
                        slot[2] = ts0
                    elif op == OP_RING_RETURN:
                        slot[3] = ts0

    # Per-rank critical-path mutually-exclusive timeline decomposition per token!
    rank_reports: dict[int, Any] = {}
    phase4_recoverable_ns_by_rank: dict[int, list[int]] = {r: [] for r in range(4)}

    for r in range(4):
        evs_by_tok: dict[int, list[tuple[int, int, int, int, int, int, int, int]]] = defaultdict(list)
        nvme_q_delays_ns: list[int] = []
        spec_q_delays_ns: list[int] = []
        demand_pread_ns: list[int] = []
        spec_pread_ns: list[int] = []
        spec_scheduled = 0
        spec_used_ready = 0
        spec_used_inflight = 0
        spec_cancelled = 0
        spec_evicted_unused = 0
        nvme_fallbacks = 0

        # Track queueInsert -> workerStart by (tok, ly, eid, is_spec)
        pending_q: dict[tuple[int, int, int, bool], int] = {}
        pending_pread: dict[tuple[int, int, int, bool], int] = {}

        for ev in events_by_rank[r]:
            ts, tok, aux, cb, rk, ly, op, flg = ev
            if tok < tok_count:
                evs_by_tok[tok].append(ev)
            is_spec = (flg & NVME_SPEC) != 0
            if op == OP_NVME_Q_INS:
                if is_spec:
                    spec_scheduled += 1
                pending_q[(tok, ly, aux, is_spec)] = ts
            elif op == OP_NVME_W_START:
                q_ts = pending_q.pop((tok, ly, aux, is_spec), None)
                if q_ts is not None and ts >= q_ts:
                    if is_spec:
                        spec_q_delays_ns.append(ts - q_ts)
                    else:
                        nvme_q_delays_ns.append(ts - q_ts)
            elif op == OP_NVME_PREAD:
                sp = flg & FLAG_SPAN_MASK
                if sp == FLAG_START:
                    pending_pread[(tok, ly, aux, is_spec)] = ts
                elif sp == FLAG_END:
                    st = pending_pread.pop((tok, ly, aux, is_spec), None)
                    if st is not None and ts >= st:
                        if is_spec:
                            spec_pread_ns.append(ts - st)
                        else:
                            demand_pread_ns.append(ts - st)
            elif op == OP_NVME_PF_USED:
                if (flg & NVME_CLAIMED_WAIT) != 0:
                    spec_used_inflight += 1
                else:
                    spec_used_ready += 1
            elif op == OP_NVME_CANCEL:
                spec_cancelled += 1
            elif op == OP_NVME_PF_EVICT:
                spec_evicted_unused += 1
            elif op == OP_NVME_FAIL:
                nvme_fallbacks += 1

        wall_ns_total = 0
        gpu_busy_ns_total = 0
        unhidden_nvme_ns_total = 0
        skew_wait_ns_total = 0
        pure_transport_ns_total = 0
        cpu_active_ns_total = 0
        unattributed_ns_total = 0
        gpu_hw_by_op: dict[int, int] = defaultdict(int)

        for tok in range(tok_count):
            t_start, t_end = tok_bounds[r].get(tok, [0, 0])
            if t_end <= t_start:
                continue
            base_iv = [(t_start, t_end)]
            wall_ns_total += t_end - t_start

            gpu_spans_raw: list[tuple[int, int]] = []
            gpu_starts: dict[tuple[int, int], int] = {}

            # Miss-layer NVMe wait window: [gpuResidentSubmit (or cpuPrefetchHarvest end), gpuMissingSubmit]
            layer_res_sub: dict[int, int] = {}
            layer_pf_end: dict[int, int] = {}
            layer_miss_sub: dict[int, int] = {}
            layer_res_hw_end: dict[int, int] = {}
            layer_demand_usable: dict[int, list[int]] = defaultdict(list)

            ring_skew_raw: list[tuple[int, int]] = []
            ring_trans_raw: list[tuple[int, int]] = []
            cpu_spans_raw: list[tuple[int, int]] = []
            cpu_starts: dict[tuple[int, int], int] = {}

            for ts, _, _, cb, _, ly, op, flg in evs_by_tok[tok]:
                sp = flg & FLAG_SPAN_MASK
                if op in GPU_HW_OPS:
                    if sp == FLAG_START:
                        gpu_starts[(op, cb)] = ts
                    elif sp == FLAG_END:
                        st = gpu_starts.pop((op, cb), None)
                        if st is not None and ts > st:
                            cs = max(t_start, st)
                            ce = min(t_end, ts)
                            if ce > cs:
                                gpu_spans_raw.append((cs, ce))
                                gpu_hw_by_op[op] += ce - cs
                            if op == OP_GPU_RES_HW and ly < 48:
                                layer_res_hw_end[ly] = max(layer_res_hw_end.get(ly, 0), ts)
                elif op == OP_GPU_RES_SUB and ly < 48:
                    layer_res_sub[ly] = ts
                elif op == OP_CPU_PF_HARV and sp == FLAG_END and ly < 48:
                    layer_pf_end[ly] = ts
                elif op == OP_GPU_MISS_SUB and ly < 48:
                    layer_miss_sub[ly] = ts
                elif op == OP_NVME_USABLE and (flg & NVME_SPEC) == 0 and ly < 48:
                    layer_demand_usable[ly].append(ts)

                if op in (
                    OP_CPU_ROUTE,
                    OP_CPU_CACHE,
                    OP_CPU_PF_HARV,
                    OP_GPU_ATTN_ENC,
                    OP_GPU_ROUTER_ENC,
                    OP_GPU_MISS_ENC,
                ):
                    if sp == FLAG_START:
                        cpu_starts[(op, ly)] = ts
                    elif sp == FLAG_END:
                        st = cpu_starts.pop((op, ly), None)
                        if st is not None and ts > st:
                            cpu_spans_raw.append((max(t_start, st), min(t_end, ts)))

            # Ring intervals for attnAR & moeAR across all 48 layers + aux collectives
            ring_entries_local: dict[tuple[int, int], int] = {}
            for ts, _, _, _, _, ly, op, flg in evs_by_tok[tok]:
                ph = flg & RING_PHASE_MASK
                if op == OP_RING_ENTRY:
                    ring_entries_local[(ly, ph)] = ts
                elif op == OP_RING_RETURN:
                    ent_local = ring_entries_local.pop((ly, ph), None)
                    if ent_local is not None and ts > ent_local:
                        if ph in (RING_PHASE_ATTN, RING_PHASE_MOE) and ly < 48:
                            ct = coll_times[(tok, ly, ph)]
                            entries_r0 = [ct[peer][1] for peer in range(4) if ct[peer][1] > 0]
                            self_ent_r0 = ct[r][1]
                            if len(entries_r0) == 4 and self_ent_r0 > 0:
                                last_ready_r0 = max(entries_r0)
                                skew_ns = max(0, last_ready_r0 - self_ent_r0)
                                total_coll_ns = ts - ent_local
                                skew_clamped = min(total_coll_ns, skew_ns)
                                mid = ent_local + skew_clamped
                                if mid > ent_local:
                                    ring_skew_raw.append((max(t_start, ent_local), min(t_end, mid)))
                                if ts > mid:
                                    ring_trans_raw.append((max(t_start, mid), min(t_end, ts)))
                            else:
                                ring_trans_raw.append((max(t_start, ent_local), min(t_end, ts)))
                        else:
                            ring_trans_raw.append((max(t_start, ent_local), min(t_end, ts)))

            nvme_wait_raw: list[tuple[int, int]] = []
            for ly, m_sub in layer_miss_sub.items():
                w_start = layer_res_sub.get(ly) or layer_pf_end.get(ly)
                if w_start is not None and m_sub > w_start:
                    nvme_wait_raw.append((max(t_start, w_start), min(t_end, m_sub)))
                # Phase 4 recoverable single-expert overlap bound on this layer:
                # Suppose missing slice(s) finished before m_sub AND after CB1 GPU finished (`res_hw_end`).
                # If >=2 demand reads existed, ready slices sat idle between max(res_hw_end, usable_i) and m_sub!
                usables = sorted(layer_demand_usable.get(ly) or [])
                if len(usables) >= 2:
                    gpu_free_at = max(layer_res_hw_end.get(ly, w_start or m_sub), w_start or 0)
                    # Earliest ready demand read could start on GPU at max(gpu_free_at, usables[0]) instead of m_sub!
                    earliest_start = max(gpu_free_at, usables[0])
                    if m_sub > earliest_start:
                        # Upper bound on GPU compute time (~0.18 ms/slice = 180_000 ns) hideable before m_sub:
                        ready_early = sum(1 for u in usables[:-1] if m_sub > max(gpu_free_at, u))
                        est_compute_ns = ready_early * 180_000
                        recoverable = min(m_sub - earliest_start, est_compute_ns)
                        phase4_recoverable_ns_by_rank[r].append(recoverable)
                else:
                    phase4_recoverable_ns_by_rank[r].append(0)

            # Mutually exclusive hierarchical attribution (zero double counting!):
            # 1) GPU hardware busy
            gpu_merged = merge_intervals(gpu_spans_raw)
            rem = subtract_intervals(base_iv, gpu_merged)

            # 2) Unhidden NVMe wait (while GPU is idle!)
            nvme_merged = intersect_intervals(rem, merge_intervals(nvme_wait_raw))
            rem = subtract_intervals(rem, nvme_merged)

            # 3) Collective arrival skew (while GPU is idle and not in NVMe wait)
            skew_merged = intersect_intervals(rem, merge_intervals(ring_skew_raw))
            rem = subtract_intervals(rem, skew_merged)

            # 4) Pure post-ready ring transport & reduction (while GPU is idle)
            trans_merged = intersect_intervals(rem, merge_intervals(ring_trans_raw))
            rem = subtract_intervals(rem, trans_merged)

            # 5) Explicit CPU work (route selection, cache lookup, prefetch harvest, CB encoding)
            cpu_merged = intersect_intervals(rem, merge_intervals(cpu_spans_raw))
            rem = subtract_intervals(rem, cpu_merged)

            # 6) Remaining gap (CB submission / driver handoff / OS scheduling gaps)
            gpu_busy_ns_total += sum_intervals(gpu_merged)
            unhidden_nvme_ns_total += sum_intervals(nvme_merged)
            skew_wait_ns_total += sum_intervals(skew_merged)
            pure_transport_ns_total += sum_intervals(trans_merged)
            cpu_active_ns_total += sum_intervals(cpu_merged)
            unattributed_ns_total += sum_intervals(rem)

        denom = max(1, tok_count) * 1_000_000.0
        op_names = {
            OP_GPU_ATTN_HW: "attn_gdn_qsa",
            OP_GPU_SHARED_HW: "router_and_shared",
            OP_GPU_RES_HW: "moe_hit_or_resident",
            OP_GPU_MISS_HW: "moe_missing_reduce",
            OP_GPU_SPEC_HW: "spec_router",
            OP_GPU_PLE_HW: "ple",
            OP_GPU_FINAL_HW: "final_lm_head",
        }
        rank_reports[r] = {
            "tokens": tok_count,
            "wall_ms_per_tok": wall_ns_total / denom,
            "gpu_busy_ms_per_tok": gpu_busy_ns_total / denom,
            "gpu_idle_ms_per_tok": (wall_ns_total - gpu_busy_ns_total) / denom,
            "unhidden_nvme_wait_ms_per_tok": unhidden_nvme_ns_total / denom,
            "collective_arrival_skew_ms_per_tok": skew_wait_ns_total / denom,
            "pure_post_ready_transport_ms_per_tok": pure_transport_ns_total / denom,
            "cpu_explicit_ms_per_tok": cpu_active_ns_total / denom,
            "cpu_submit_and_sched_gap_ms_per_tok": unattributed_ns_total / denom,
            "accounting_sum_ms_per_tok": (
                gpu_busy_ns_total
                + unhidden_nvme_ns_total
                + skew_wait_ns_total
                + pure_transport_ns_total
                + cpu_active_ns_total
                + unattributed_ns_total
            )
            / denom,
            "gpu_hw_breakdown_ms_per_tok": {op_names[k]: v / denom for k, v in sorted(gpu_hw_by_op.items())},
            "nvme_demand_queue_delay_us_median": (statistics.median(nvme_q_delays_ns) / 1000.0)
            if nvme_q_delays_ns
            else 0.0,
            "nvme_demand_queue_delay_us_p95": (
                sorted(nvme_q_delays_ns)[int(0.95 * (len(nvme_q_delays_ns) - 1))] / 1000.0
            )
            if nvme_q_delays_ns
            else 0.0,
            "nvme_demand_pread_ms_median": (statistics.median(demand_pread_ns) / 1e6) if demand_pread_ns else 0.0,
            "nvme_demand_pread_ms_p95": (sorted(demand_pread_ns)[int(0.95 * (len(demand_pread_ns) - 1))] / 1e6)
            if demand_pread_ns
            else 0.0,
            "nvme_demand_reads_count": len(demand_pread_ns),
            "nvme_spec_queue_delay_us_median": (statistics.median(spec_q_delays_ns) / 1000.0)
            if spec_q_delays_ns
            else 0.0,
            "nvme_spec_pread_ms_median": (statistics.median(spec_pread_ns) / 1e6) if spec_pread_ns else 0.0,
            "speculative_io": {
                "scheduled": spec_scheduled,
                "consumed_ready_zero_wait": spec_used_ready,
                "consumed_claimed_inflight": spec_used_inflight,
                "cancelled_before_start": spec_cancelled,
                "evicted_unused": spec_evicted_unused,
                "fallbacks_or_errors": nvme_fallbacks,
            },
            "phase4_est_recoverable_ms_per_tok": sum(phase4_recoverable_ns_by_rank[r]) / denom,
        }

    # Phase 3 four-rank route & cache residency divergence analysis!
    fully_resident = 0  # all 4 ranks cacheHit
    fully_missing_cache = 0  # 0/4 ranks cacheHit
    partially_resident = 0  # 1..3 ranks cacheHit (DIVERGENT!)
    route_mismatch_slots = 0

    fully_satisfied_no_io = 0  # all 4 ranks (cacheHit or pfReady)
    partially_stalled_io = 0  # 1..3 ranks had (pfInflight or demandRead) while peers were ready!
    fully_stalled_io = 0  # all 4 ranks had (pfInflight or demandRead)

    misses_per_rank = [0, 0, 0, 0]
    demand_reads_per_rank = [0, 0, 0, 0]
    miss_bytes_per_rank = [0, 0, 0, 0]
    miss_layers_per_rank = [0, 0, 0, 0]
    demand_layers_per_rank = [0, 0, 0, 0]
    cluster_any_cache_miss_layers = 0
    cluster_any_unhidden_io_layers = 0
    hit_mask_hist: dict[str, int] = defaultdict(int)
    unhidden_io_mask_hist: dict[str, int] = defaultdict(int)

    total_layers = tok_count * 48
    for tok in range(tok_count):
        for ly in range(48):
            base = (tok * 48 + ly) * 10
            rank_has_miss = [False, False, False, False]
            rank_has_unhidden = [False, False, False, False]
            for s in range(10):
                idx = base + s
                eids = [routes_by_rank[r][idx][0] for r in range(4)]
                flgs = [routes_by_rank[r][idx][1] for r in range(4)]
                if len(set(eids)) != 1:
                    route_mismatch_slots += 1
                hmask = 0
                iomask = 0
                for r in range(4):
                    f = flgs[r]
                    is_wide = (f & ROUTE_WIDE) != 0
                    slice_bytes = 835_584 if is_wide else 557_056
                    if (f & ROUTE_HIT) != 0:
                        hmask |= 1 << r
                    else:
                        misses_per_rank[r] += 1
                        miss_bytes_per_rank[r] += slice_bytes
                        rank_has_miss[r] = True
                    if (f & (ROUTE_DEMAND | ROUTE_PF_INFLIGHT)) != 0:
                        iomask |= 1 << r
                        rank_has_unhidden[r] = True
                    if (f & ROUTE_DEMAND) != 0:
                        demand_reads_per_rank[r] += 1
                hit_mask_hist[f"{hmask:04b}"] += 1
                unhidden_io_mask_hist[f"{iomask:04b}"] += 1
                if hmask == 0xF:
                    fully_resident += 1
                elif hmask == 0x0:
                    fully_missing_cache += 1
                else:
                    partially_resident += 1

                if iomask == 0x0:
                    fully_satisfied_no_io += 1
                elif iomask == 0xF:
                    fully_stalled_io += 1
                else:
                    partially_stalled_io += 1

            for r in range(4):
                if rank_has_miss[r]:
                    miss_layers_per_rank[r] += 1
                if rank_has_unhidden[r]:
                    demand_layers_per_rank[r] += 1
            if any(rank_has_miss):
                cluster_any_cache_miss_layers += 1
            if any(rank_has_unhidden):
                cluster_any_unhidden_io_layers += 1

    # Straggler analysis across the 96 synchronization boundaries/token:
    # For each token, measure local compute interval between previous collective return and current collective entry!
    attn_straggler_rank_counts = [0, 0, 0, 0]
    moe_straggler_rank_counts = [0, 0, 0, 0]
    sum_max_minus_mean_attn_ns = 0.0
    sum_max_minus_min_attn_ns = 0.0
    sum_max_minus_mean_moe_ns = 0.0
    sum_max_minus_min_moe_ns = 0.0

    for tok in range(tok_count):
        for ly in range(48):
            # Attention boundary skew: latest rank entry minus mean/min rank entry
            ca = coll_times[(tok, ly, RING_PHASE_ATTN)]
            ents_a = [ca[r][1] for r in range(4)]
            if all(e > 0 for e in ents_a):
                mx = max(ents_a)
                mn = min(ents_a)
                avg = sum(ents_a) / 4.0
                sum_max_minus_mean_attn_ns += mx - avg
                sum_max_minus_min_attn_ns += mx - mn
                attn_straggler_rank_counts[ents_a.index(mx)] += 1

            # MoE compute duration per rank = moe_entry_r - attn_return_r (pure local interval, clock-offset FREE!)
            cm = coll_times[(tok, ly, RING_PHASE_MOE)]
            ents_m = [cm[r][1] for r in range(4)]
            rets_a = [ca[r][3] for r in range(4)]
            if all(ents_m[r] > rets_a[r] > 0 for r in range(4)):
                durs = [ents_m[r] - rets_a[r] for r in range(4)]
                mx_d = max(durs)
                mn_d = min(durs)
                avg_d = sum(durs) / 4.0
                sum_max_minus_mean_moe_ns += mx_d - avg_d
                sum_max_minus_min_moe_ns += mx_d - mn_d
                moe_straggler_rank_counts[durs.index(mx_d)] += 1

    denom_ms = max(1, tok_count) * 1_000_000.0
    phase3_report = {
        "total_routed_slots_per_rank": tok_count * 48 * 10,
        "route_mismatch_slots_across_ranks": route_mismatch_slots,
        "cache_residency_slots": {
            "fully_resident_4of4": fully_resident,
            "partially_resident_1to3of4_divergent": partially_resident,
            "fully_missing_0of4": fully_missing_cache,
            "hit_mask_histogram": dict(sorted(hit_mask_hist.items())),
        },
        "unhidden_io_slots": {
            "zero_ranks_stalled_0of4": fully_satisfied_no_io,
            "partial_ranks_stalled_1to3of4": partially_stalled_io,
            "all_ranks_stalled_4of4": fully_stalled_io,
            "io_mask_histogram": dict(sorted(unhidden_io_mask_hist.items())),
        },
        "per_rank": {
            f"rank{r}": {
                "cache_misses": misses_per_rank[r],
                "cache_misses_per_tok": misses_per_rank[r] / max(1, tok_count),
                "demand_reads": demand_reads_per_rank[r],
                "demand_reads_per_tok": demand_reads_per_rank[r] / max(1, tok_count),
                "miss_mib_total": miss_bytes_per_rank[r] / (1024.0 * 1024.0),
                "miss_mib_per_tok": miss_bytes_per_rank[r] / (1024.0 * 1024.0) / max(1, tok_count),
                "cache_miss_layers_per_tok": miss_layers_per_rank[r] / max(1, tok_count),
                "unhidden_io_layers_per_tok": demand_layers_per_rank[r] / max(1, tok_count),
                "attn_straggler_wins": attn_straggler_rank_counts[r],
                "moe_straggler_wins": moe_straggler_rank_counts[r],
            }
            for r in range(4)
        },
        "cluster_layers": {
            "total_layers": total_layers,
            "any_cache_miss_layers_per_tok": cluster_any_cache_miss_layers / max(1, tok_count),
            "any_unhidden_io_layers_per_tok": cluster_any_unhidden_io_layers / max(1, tok_count),
        },
        "straggler_skew_ms_per_tok": {
            "attn_max_minus_mean_arrival_ms_per_tok": sum_max_minus_mean_attn_ns / denom_ms,
            "attn_max_minus_min_arrival_ms_per_tok": sum_max_minus_min_attn_ns / denom_ms,
            "moe_max_minus_mean_duration_ms_per_tok": sum_max_minus_mean_moe_ns / denom_ms,
            "moe_max_minus_min_duration_ms_per_tok": sum_max_minus_min_moe_ns / denom_ms,
        },
    }

    return {
        "tag": tag,
        "tokens_analyzed": tok_count,
        "metadata": metas,
        "clock_calibration": {
            "pre": pre_clock,
            "post": post_clock,
            "drift_minus_rank0_ns": {
                r: post_clock["rank_minus_rank0_ns"][r] - pre_clock["rank_minus_rank0_ns"][r] for r in range(4)
            },
        },
        "critical_path_by_rank": rank_reports,
        "phase3_residency_and_stragglers": phase3_report,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=pathlib.Path)
    ap.add_argument("--tag", default="causal")
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()

    report = analyze(args.dir, args.tag)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
