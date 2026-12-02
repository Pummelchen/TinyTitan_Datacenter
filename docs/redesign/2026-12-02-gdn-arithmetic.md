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

The test and correction were observed RED before implementation and GREEN afterward. No MacBook test/binary ran. No tolerance was changed. No performance improvement, physical token-parity result, or full-suite result is claimed from this focused evidence; the correction requires an integrated test run and physical four-node regression.
