# Detached OpenCode CLI Multi-Stream Reality Check (`Mistral 5 Nano`, `8`-Bit KV)

- **Last Updated (UTC):** `2026-12-26T03:53:48Z`
- **Orchestrator PID:** `5133`
- **Status:** STOPPED EARLY — Default `0%` production cluster restored.
- **Completed Cells:** `2 / 24`
- **Model & CLI:** `/opt/homebrew/bin/opencode run --standalone --agent plan --archived --thinking --format json -m ttdd-mistral/mistral-5-nano`
- **Output Limit:** **Unlimited** (full 10-chapter agent responses)

## Results Overview Table

| Loss % | Parallel Streams (`+15s` stagger) | Exit Codes | Total Out Tokens | Wave Wall (s) | Aggregate `tok/s` | Mean Stream `tok/s` | Chapters (`S1..Sn`) | 4-Node Swapouts Delta |
|---:|---:|:---:|---:|---:|---:|---:|:---:|:---:|
| `0%` | `1` | `0` | `4918` | `626.7` | **`7.85`** | `7.85` | `10` | `0 (OK)` |
| `0%` | `2` | `143,143` | `0` | `356.2` | **`0.00`** | `0.00` | `0/0` | `0 (OK)` |

## Per-Stream Breakdown & Full Reply Files

### Loss `0%` — `1` Stream(s) (Aggregate `7.85 tok/s`, Wave `626.7 s`)
- **S1 (`+0s`, `swift_vs_cpp`):** rc=`0`, out_tok=`4918`, chars=`12986`, chapters=`10`, wall=`626.7s` (`7.85 tok/s`), errors/retries=`0` -> `logs/opencode-reality-check/full_replies/loss0_streams1_s1_swift_vs_cpp.md`

### Loss `0%` — `2` Stream(s) (Aggregate `0.00 tok/s`, Wave `356.2 s`)
- **S1 (`+0s`, `swift_vs_cpp`):** rc=`143`, out_tok=`0`, chars=`0`, chapters=`0`, wall=`356.2s` (`0.00 tok/s`), errors/retries=`0` -> `logs/opencode-reality-check/full_replies/loss0_streams2_s1_swift_vs_cpp.md`
- **S2 (`+15s`, `rust_vs_c99`):** rc=`143`, out_tok=`0`, chars=`0`, chapters=`0`, wall=`341.2s` (`0.00 tok/s`), errors/retries=`0` -> `logs/opencode-reality-check/full_replies/loss0_streams2_s2_rust_vs_c99.md`
