# Mistral 5 Nano — F_RDAHEAD expert-reader test

Date: 2026-12-19

The expert record reader uses reusable page-aligned buffers and `pread`. A
descriptor option `MISTRAL5NANO_F_RDAHEAD=1` was added to test readahead on the
816 KiB sequential record reads.

Canonical 64-token physical A/B/A:

| F_RDAHEAD | Decode |
|---|---:|
| 0 (default) | 9.7999 tok/s |
| 1 | 9.4565 tok/s |
| 0 (default) | 9.7204 tok/s |

Readahead regressed decode by ~3–4%; token output was unchanged. The option is
left env-gated and default-off.

Conclusion: the expert reader's existing pread/page-cache path is better than
F_RDAHEAD; no I/O gain here.

## Prefetch worker sweep (1/2/4)

Physical 64-token runs with all TTDD ranks verified zero:

| Workers | Decode |
|---:|---:|
| 1 | 8.2733 tok/s |
| 2 | 9.5785 tok/s |
| 4 (default) | **9.8317 tok/s** |
| 2 | 9.1454 tok/s |

Four workers remain the best setting; one worker is much slower and two is
below the default. No change.

## Current expert-cache capacity A/B

Canonical 64-token physical A/B/A with all ranks verified stopped:

| Cache slots/block | Decode | Hits/misses |
|---:|---:|---:|
| 1 | 9.6942 tok/s | 115 / 24,805 |
| 16 | 9.6532 tok/s | 9,555 / 15,365 |
| 1 | 9.8289 tok/s | 123 / 24,797 |

Cache-16 does not help physically and remains non-default.
