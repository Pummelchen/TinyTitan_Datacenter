# Prefill-only LZMESH — paired result (2026-12-09)

Branch: `research/lzmesh-prefill-only` (`c34c5023`), from
`research/lzmesh-planar`. **`main` is untouched.**

## Design

The prototype showed LZMESH helping prefill but costing 7–8% decode because
decompression competes with the decode loop. Prefill-only keeps the planar slab
layout but selects the store by phase:

| Phase | Sidecar | Read path |
| --- | --- | --- |
| Prefill (`anePrefillActive`) | compressed PlanarZeroScatter + LZMESH | `F_NOCACHE` read + parallel LZMESH decode |
| Decode / prefetch / demand misses | **uncompressed planar** sidecar | raw planar read into the slab, no decompression |

`TTDD_LZMESH_PREFILL_ONLY=1` plus `TTDD_LZMESH_DIR` (compressed) and
`TTDD_LZMESH_RAW_DIR` (raw planar). The packer gained `--no-compress` for the
raw planar sidecar; it writes `compressedBytes=0` entries, which
`NVMeSliceReader` copies directly.

Artifacts remain outside the verified packages:

- `~/Downloads/TTDD/lzmesh/rankN` — compressed, 14.44 GiB/rank
- `~/Downloads/TTDD/lzmesh-raw/rankN` — raw planar, 15.94 GiB/rank

The branch release is `bin/ttdd-lzmesh-po`, sha256
`7be7b16e2487aa2bb4e897108d682075436902cb40e89539eab8dc3d9e41ff6d`, built on
node1 with the standard `-O`/`-O2` flags.

## Correctness

Frozen 5-token gate with prefill-only enabled:
**`[3709, 5513, 4961, 328, 248044]` exact on all four ranks.** Both stores load
(compressed + raw planar) and the log confirms the planar store on each rank.
Rank-0 footprint ~4.85 GB, under the 5,120 MiB budget.

Disk side effect: nodes now hold ~30.4 GiB of sidecars each; free space is
~11–25 GiB depending on the node.

## Paired timing

Prompt `difference swift and c++ in detail in 10 chapters`, 512 tokens, 3,392
budget (4,070 slots).

| Pair | Path | TTFT | Prefill | Decode tok/s | Overall | Footprint |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | raw | 6.260 s | 6.186 s | 10.008 | 8.932 | 4,846 MB |
| 1 | prefill-only | **5.666 s** | **5.593 s** | 9.971 | 8.996 | 4,851 MB |
| 2 | raw | 6.258 s | 6.189 s | 9.616 | 8.619 | 4,821 MB |
| 2 | prefill-only | **5.651 s** | **5.581 s** | 9.516 | 8.627 | 4,851 MB |

Consistent direction:

- TTFT **−0.594 / −0.607 s (−9.5% / −9.7%)**
- Prefill **−0.593 / −0.608 s** (10.3 → 11.4 tok/s)
- Decode **−0.037 / −0.100 tok/s** (within run-to-run noise; no 7–8% penalty)
- Overall **+0.064 / +0.008 tok/s** (neutral within noise)

For reference, full-LZMESH decode was 9.05–9.28 tok/s; prefill-only restores
9.5–10.0 tok/s.

## Verdict

Prefill-only LZMESH works as intended: it keeps the compressed-read TTFT win and
removes the decode decompression penalty. It is the correct way to use LZMESH
if LZMESH is used at all.

It does **not** move the 14 tok/s target: decode remains ~9.5–10.0 tok/s, and the
overall gain is within noise while costing ~30.4 GiB of sidecars per node.
Reaching 14 tok/s still requires the GPU/host/ring gaps, not expert
compression. Not adopted as a default.

Evidence: `po-parity-rank{0..3}.json` on the nodes; `/tmp/po-{off2,on,on2}-*.log`
and the four `/tmp/bench_prompt.json` captures.
