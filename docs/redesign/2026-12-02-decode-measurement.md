# Measuring distributed decode at 32K

Run the reviewed release on all four ready nodes with the same frozen prompt, cache capacity, checkpoint interval, and measurement arguments. Each rank returns its usual report plus a common `decodeMeasurement` section. The final Thunderbolt all-gather checks rank order, effective measurement positions, and a digest over the prompt, generated tokens and run settings. A missing rank or inconsistent run fails the command.

## Decode window

`--decode-warmup W` excludes the first W decode steps. `--decode-window N` measures the following N consecutive steps. The first generated token comes from prefill. Accordingly `--max-tokens` must allow at least 1 + W + N generated tokens. Leave both flags unset for the existing whole-decode throughput report. EOS still ends generation immediately. An early EOS produces a partial window with `windowComplete = false`.

For example, use a frozen 32,640-token prompt with `--max-tokens 129 --decode-warmup 16 --decode-window 112`. Provided generation continues through the full window, the measured decode positions are 32,656 through 32,767 inclusive with zero-based indexing. This fills the 32,768-position context. Record the prompt identity and accepted target outputs alongside the reports. For sustained qualification, report repeated windows across the frozen cold/warm prompt set and disclose every early stop.

Use `slowestRankTokensPerSecond`, which divides the common count of measured decode steps by the longest rank interval. Timing includes time between steps and configured in-window checkpoints. The final report gather runs after timing. The legacy `decodeTokensPerSecond` field includes every decode step.

## Resource observations

The Mach task ledger supplies the process-lifetime physical-footprint high-water mark at prefill completion and after generation. This captures transient peaks during inference and includes process startup. The second sample can include a peak that occurred during prefill. Each node also reports host-wide swap bytes before package initialization and after inference, plus the change in the host's monotonic count of pages swapped out. An unavailable counter fails the run. Unrelated processes on a node can increase its swap counters.

`allRanksWithinMemoryAndSwapLimits` requires all four process peaks to fall within **5,120 MiB (5,368,709,120 bytes) per node**, both swap observations to equal zero, and zero newly swapped-out pages. Release qualification additionally requires a complete post-warmup window, correct same-source reference outputs, the required recovery and prefill evidence, and sustained throughput of at least 20 decode tokens/s at 32K in that same configuration.
