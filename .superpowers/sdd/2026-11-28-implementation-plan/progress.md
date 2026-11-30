# SDD ledger — plan: docs/redesign/2026-11-28-implementation-plan.md

Task unsharded-reference continuation: in progress from reviewed 8d72f9be.
Pre-flight: no shared-interface conflict; new composed operators consume the reviewed geometry, store, state, math, and trace interfaces without changing geometry or containment.
Ruling: execute inline on existing main in the user-designated node1 checkout — the user explicitly requires node1-only edits and a local commit; no worktree or subagent is permitted.
Task unsharded-reference continuation: RED confirmed in /Users/node1/Downloads/TTDD/unsharded-composed-red.log (missing UnshardedWeightProviding/UnshardedPLEGather and composed APIs). PLE source-gather RED log: unsharded-ple-red.log.
Ruling: trace LayerEntry carries optional position and duplicate identity includes it — repeated forward calls otherwise collide or overwrite evidence; legacy decoded entries without position remain optional/compatible.
Ruling: corrected QSA test oracle computes RoPE-dependent historical scores — initial running-average expectation was mathematically wrong; production was not changed to match it.
GREEN: unsharded-composed-green-5.log, 6 composed tests + 1 real-format PLE gather, 0 failures. Additional direct PLE/Q8 checks: unsharded-store-ple-green.log, 3 tests, 0 failures.
Final review: self-review (subagents explicitly prohibited). Reviewed source names against TT Qwen38FlashFamily, PLEHash, HyperConnection, GDN, QSAIndexer; no critical/important finding at this pass.
Review remediation a9417c05: RED review-fp16-transaction-red.log (missing snapshot and FP16 typed state).
Ruling: TT fixed-FP16 pipeline requires FP16 GDN conv tails, raw/pooled indexer state, PLE history, projection/HC/PLE/MoE boundaries and stored route weights; FP32 recurrence and routed accumulation remain FP32 per TT Metal.
Ruling: rollback snapshots include trace as well as residual/PLE/GDN/QSA/position because retry equality otherwise remains impossible after partial trace append.
GREEN: review-fp16-operators-green-5.log (12 Runtime + 2 Packer, 0 failures); review-transaction-nonzero-green-1.log rollback passed; review-nonzero-green-2.log nonzero full stack passed; review-math-green-3.log math passed.
Final review: self-review (subagents explicitly prohibited), checked TT FP16 scratch/gates and MoE routed sum rounding.
Routed Q4 re-review: TT keeps gateAcc/upAcc FP32 through SiLU×up; only combined activation rounds to FP16. Shared INT8 separate rounding unchanged.
RED review-routed-q4-red.log: scale 0.51/input 0.04 discriminates activation; actual extra-rounding 0.0006355047 vs expected 0.0006351471.
GREEN review-routed-q4-green.log: 7 routed/shared/math tests, 0 failures. Production change limited to two routed Q4 roundOutput flags.

Distributed one-layer review remediation d7f75e7e: RED logs review-distributed-cache-red.log, review-distributed-moe-red.log, review-distributed-hc-red.log. Added cache reservation/commit with full rollback, removed rank-local MoE finite throw, validated both HC writes, and replaced fake reduction coverage with real four-loopback transports. Focused GREEN review-distributed-focused-final.log (11 tests, 0 failures). Full suite GREEN review-distributed-full-final.log: exit 0, 152 passed, 2 skipped, 0 failed, zero warnings/errors. Local commit pending; no push/nodes/models/MacBook edits/subagents.
