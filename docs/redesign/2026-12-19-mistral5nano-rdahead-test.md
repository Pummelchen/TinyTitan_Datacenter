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
