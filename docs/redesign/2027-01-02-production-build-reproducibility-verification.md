# Production build reproducibility verification (2027-01-02)

## Request and outcome

Per explicit user instruction, the production binaries were to be rebuilt from
current `main` and promoted, including the emergency fallback `ttdd-test`.
The clean rebuild **reproduced the already-deployed binary byte-for-byte**, so
no promotion was required; per owner decision ("document only") no node state
was changed and `ttdd-test` was left untouched.

## Why nothing was promotable

- Production sources live in `V1/Sources/` (+ shared `V2/` targets) and
  `Vendor/`; `git log ca9e6ed4..HEAD -- V1/ V2/ Vendor/` is **empty** — no
  production source changed since `ca9e6ed4`, the exact commit the deployed
  binary was built from (receipt `d045ea19…`, 2027-01-01).
- All 2027-01-02 work (Batches 42–46, V3-GATE-2048) is confined to the
  separate `V3/` package, which the production `ttdd` product does **not**
  link (`V3-only; production Nano engine untouched`).
- Build-tree sync proven directly: rsync checksum dry-runs of repo
  `V1/Sources/` and `V2/Sources/` against node1
  `~/Downloads/TTDD/tune-build/Sources/` returned **zero differences**;
  `tune-build/Package.swift` and `Package.resolved` are untouched since
  2026-12-31.

## Clean rebuild on node1

Build tree: `/Users/node1/Downloads/TTDD/tune-build` (scratch wiped first).
Command (verbatim, documented procedure):

```text
SOURCE_DATE_EPOCH=1798875655 ZERO_AR_DATE=1 swift build \
  --configuration release --product ttdd \
  --scratch-path /Users/node1/Downloads/TTDD/tune-build/.build/m2-release \
  --triple arm64-apple-macosx27.0 --disable-automatic-resolution --verbose \
  -Xswiftc -O -Xswiftc -target-cpu -Xswiftc apple-m2 -Xswiftc -warnings-as-errors \
  -Xcc -O2 -Xcc -mcpu=apple-m2 -Xcxx -O2 -Xcxx -mcpu=apple-m2
```

`SOURCE_DATE_EPOCH=1798875655` is the commit time of `main` HEAD `11bd4118`
(2027-01-02); the original 2027-01-01 build used `1798815162` (`ca9e6ed4`).

| Item | Value |
|---|---|
| Build result | 563 tasks, 0 errors, clean from wiped scratch |
| Artifact SHA-256 | `a06d19b1b9b4866266196ffdaace2703b553df21d63d9c4fe44874412b7a6ed8` |
| Size / architecture | `29,463,880` bytes, `arm64` |
| Deployed `bin/ttdd` (node1–node4) | `a06d19b1…` — **byte-identical** |
| Deployed `bin/ttdd-test` (node1–node4) | `a06d19b1…` — **byte-identical** |
| Compiler invocations (verified with `tools/build_m2_release.py` `verify_compiler_log`) | `66` Swift, `29` C, `0` C++ — all required flags present (`-O`, `-target-cpu apple-m2`, `-warnings-as-errors`; C `-O2 -mcpu=apple-m2` incl. `TB4NetC`; arm64 target), identical counts to the original `d045ea19…` receipt |
| Build log | `/tmp/ttdd_prod_build_20270102.log` on node1 |

## Conclusions

1. **The node1 toolchain produces byte-reproducible release builds**: a clean
   rebuild from current `main` HEAD `11bd4118` yields the exact deployed
   SHA-256 `a06d19b1…`, despite a different `SOURCE_DATE_EPOCH` than the
   original build.
2. **The deployed production binaries already match current `main` exactly** —
   `bin/ttdd` and `bin/ttdd-test` on all four nodes are byte-identical to what
   current main produces. No promotion was necessary; copying would have
   replaced identical bytes with identical bytes.
3. **The V3 engine work is not part of the production binary.** Shipping V3
   performance work to production requires explicitly wiring the `V3/` engine
   into the production serve path — a separate, scoped integration task.
4. `ttdd-monitor` was not rebuilt: monitor builds require advancing
   `MonitorVersion.current` first (separate flow per `AGENTS.md`), and its
   sources are likewise unchanged.

## Node state after this verification

- No files on node1–node4 were modified; previous binaries, receipts, and logs
  remain in place.
- Production remains **stopped** (no `ttdd serve`, no cluster watchdog);
  restore only on explicit owner request.
- Emergency fallback `bin/ttdd-test` remains at `a06d19b1…` on all four nodes,
  current with production.
