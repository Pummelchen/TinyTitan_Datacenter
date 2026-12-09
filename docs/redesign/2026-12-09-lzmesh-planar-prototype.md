# LZMESH PlanarZeroScatter prototype — paired result (2026-12-09)

Branch: `research/lzmesh-planar` (commit `8a0d81d2`), forked from `main`
`918c8cd2`. **`main` is untouched.**

## What was built

The runtime LZMESH path already existed on `main` (`b8fab7e4`); this branch adds
the missing operational pieces so it can be exercised without touching the
verified weights:

- `tools/make_lzmesh_spec.py` — derives the packer's 24,576-entry source spec
  from the verified node manifest, in `layer*512 + expert` order, with 128/192
  channel counts and 544/816 KiB aligned records.
- `TTDD_LZMESH_DIR` — `ExpertLZMESHStore` reads `experts_lzmesh.{idx,bin}` from
  a directory outside the package. The current packages and weights are never
  repacked or modified.
- Sidecars live under `~/Downloads/TTDD/lzmesh/rank{0..3}`: **14.44 GiB** each
  (`experts_lzmesh.bin` + 589,840-byte index), packed by
  `tools/pack_experts_lzmesh.cpp` in ~50 s per node from the existing
  `payloads/routed_experts.bin`.

Release built on node1 with the attested flags (manual build; the receipt
builder intentionally refuses non-`main` branches): binary sha256
`a3a34fae46e7923456fdb44b2ba199f556a692652cda6fa63919c543299f1a6a`.

## Correctness

Frozen 5-token gate with `TTDD_EXPERT_LZMESH=1` and the separate sidecar root:
**`[3709, 5513, 4961, 328, 248044]` exact on all four ranks.** The log confirms
`PlanarZeroScatter + Apple LZMESH store active (24576 slices)`. Peak footprint
4,485,975,016–4,488,350,648 bytes (~4.28 GiB); swap residuals 47–108 MB.

## Paired timing

Prompt `difference swift and c++ in detail in 10 chapters`, 512 generated
tokens, 3,392 budget (4,070 slots), order A/B/A/B.

| Pair | Path | TTFT | Prefill | Decode tok/s | Overall tok/s | Wall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | raw (off) | 6.260 s | 6.186 s | 10.008 | 8.932 | 57.322 s |
| 1 | LZMESH (on) | **5.687 s** | **5.620 s** | 9.277 | 8.425 | 60.770 s |
| 2 | raw (off) | 6.295 s | 6.229 s | 9.876 | 8.822 | 58.036 s |
| 2 | LZMESH (on) | **5.721 s** | **5.655 s** | 9.047 | 8.231 | 62.205 s |

Direction is consistent in both pairs:

- TTFT: **−0.573 s / −0.574 s (−9.1%)**
- Prefill: **−0.566 s / −0.574 s** (10.3 → 11.3 tok/s)
- Decode: **−0.731 / −0.829 tok/s (−7.3% / −8.4%)**
- Overall: **−0.507 / −0.591 tok/s**

## Verdict

The prototype is correct and reproducible. It delivers the expected TTFT and
prefill improvement from compressed reads, but LZMESH decompression competes
with decode and costs **7–8% decode throughput** at the 10 tok/s baseline. Net
end-to-end is worse, and the 14 tok/s target is not reached. Not adopted as a
decode default.

The obvious next experiment is **prefill-only LZMESH**: use the compressed
sidecar for prefill reads (TTFT win) and the raw store for decode misses, so the
decode path never pays decompression. That requires a phase gate in the miss
loader and a new paired A/B.

Evidence: `lz-parity-rank{0..3}.json` on the nodes; `/tmp/lz-{off,on,off2,on2}-*.log`
and the four `/tmp/bench_prompt.json` captures on node1.
