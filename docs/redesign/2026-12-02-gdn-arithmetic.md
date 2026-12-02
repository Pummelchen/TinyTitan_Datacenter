# GDN arithmetic regression evidence — 2026-12-02

## Direct Q/K preparation result

The post-baseline Metal Q/K preparation was compared against scalar `sum += value * value`, `1 / sqrt(...)`, and the original FP16 output boundaries on node2. All **1,024/1,024** outputs matched bit-for-bit across mixed magnitudes and FP16 midpoint/tie-to-even cases. No Q/K normalization change was justified or made.

## Decay/beta mismatch

Direct comparison against the baseline Swift formulas found real differences in the Metal preparation helper:

- Decay mismatches in 10/12 cases, ranging from 1 to 106 ULP; the largest observed difference was at `x = 20.015625`.
- Beta mismatches in 3/12 cases.
- In a two-position, nonzero-recurrence fixture, 128/128 raw readouts differed at position 0 and 127/128 at position 1; 15,738/16,384 final recurrent-state FP32 values differed. Maximum raw-output and recurrent-state deltas were approximately `2.0489e-08` and `2.2352e-08`.
- This short fixture produced no FP16-rounded readout difference. That does not eliminate accumulated FP32-state risk and is not a model-parity claim.

## Minimal correction

`DistributedBackendAttention` retains the existing projections, convolution, Q/K normalization, and FP16 boundaries. After the existing preparation dispatch, it computes only decay and beta using the baseline Swift formulas, then synchronizes before recurrence. The original single command buffer is split at that point; recurrence, gated norm, and out-projection remain fused. Metal shader source has no final diff.

The correction preserves the FP16 `a`/`b` boundaries, BF16 `A_log`/`dt_bias`, and original `x > 20` softplus branch. Alternative `precise::` arithmetic reduced but did not eliminate mismatch; `log1p` was unavailable. Those experiments were reverted.

## Node-side verification

The same corrected source-free RuntimeTests bundle on node2 reported:

- Direct decay/beta: 24/24 outputs bit-identical.
- Two-position recurrence: zero raw-readout, FP16-readout, or recurrent-state differences.
- Q/K oracle: 1,024/1,024 bit-identical.
- Existing production local-GDN oracle: passing.

The test and correction were observed RED before implementation and GREEN afterward. No MacBook test/binary ran and no tolerance was changed.

## Physical four-node regression

A clean archive build of `1016cf74`, with native arm64/M2 release flags and binary SHA-256 `e3ac57ee6309442f519a1ee83fb8d2bae7ea29177540dabc9612377507499823`, completed the prompt-`[100]` regression over TB4Net. All four ranks emitted:

```text
[3709, 5513, 4876, 198, 285, 1992, 3360, 4497, 36016, 1174, 198, 285]
```

The frozen TT prefix **`3709,5513`** therefore passes after the decay/beta correction. The slowest-rank whole-decode rate was **1.426529 tok/s** over 11 steps; this is diagnostic short-run evidence, not a sustained performance result. Tokens after the frozen two-token reference are not independently validated. Peaks were 3,567,488,216; 3,558,280,456; 3,565,407,496; and 3,558,165,744 bytes by rank, all below 4,096 MiB. Every host began and ended with nonzero swap, and the measurement report says `windowComplete=false`, so zero-swap and full-window qualification still fail.
