# Current-code production promotion and `ttdd-test` refresh (2027-01-01)

## Authorization and source

Per explicit user instruction, the current code on `main` was promoted to the
production binaries **and** to the emergency fallback `ttdd-test` binaries.

- Source commit: `ca9e6ed4568bf5b48ca6a8e96022547f39d45f98` (`main`, 2027-01-01).
- Production build tree on `node1`: `/Users/node1/Downloads/TTDD/tune-build`.
  Every file under `V1/Sources` matched the build tree's `Sources/` byte-for-byte
  before building; the tree also carries the shared `V2`/`V3` targets used by the
  assembled `ttdd` executable and the current low/high/max reasoning policy.
- Build host: `node1` only. Toolchain: Apple Swift 6.4.4 / Xcode 27.3, target
  `arm64-apple-macosx27.0`.

## Release build and receipt

Clean build command (recorded verbatim in the receipt):

```text
swift build --configuration release --product ttdd \
  --scratch-path /Users/node1/Downloads/TTDD/tune-build/.build/m2-release \
  --triple arm64-apple-macosx27.0 --disable-automatic-resolution --verbose \
  -Xswiftc -O -Xswiftc -target-cpu -Xswiftc apple-m2 -Xswiftc -warnings-as-errors \
  -Xcc -O2 -Xcc -mcpu=apple-m2 -Xcxx -O2 -Xcxx -mcpu=apple-m2
```

The clean `--product ttdd` build completed in `203.02 s` (`build_rc=0`).

| Item | Value |
|---|---|
| Artifact | `bin/ttdd` / `mistral-run/ttdd` / `bin/ttdd-test` / `mistral-run/ttdd-test` |
| SHA-256 | `a06d19b1b9b4866266196ffdaace2703b553df21d63d9c4fe44874412b7a6ed8` |
| Size / architecture | `29,463,880` bytes, `arm64`, linker-signed ad-hoc Mach-O |
| Build receipt | `d045ea1992166f3070cc88a2fef7cc97a93abfa5ad85bcee8b362674e46ff9bc` |
| Build log | `a8a1fcabc2d4092509061c2731481cba706fb123a0197bda1bc8bccc63be8949` |
| Compiler invocations | `66` Swift, `29` C, `0` C++ |
| Verified flags | Swift `-O -target-cpu apple-m2 -warnings-as-errors`; C/C++ `-O2 -mcpu=apple-m2` (including `TB4NetC` C99) |

The earlier full-package attempt also tried to build the stale pre-split
`V3/Sources/TTDDv3` target in the assembled tree, which fails
`-warnings-as-errors`; the production `ttdd` product does not link `TTDDv3`, so
the clean `--product ttdd` build was used and attests the full required compiler
set (`66` Swift, `29` C).

## Deployment across `node1`–`node4`

Each node received identical bytes and receipts (atomic replace, verified
SHA-256):

- `bin/ttdd` = `mistral-run/ttdd` = `bin/ttdd-test` = `mistral-run/ttdd-test`
  = `a06d19b1…` (`29,463,880` bytes).
- `bin/ttdd.build-receipt.json`, `bin/ttdd-test.build-receipt.json`,
  `mistral-run/ttdd.build-receipt.json`, and
  `mistral-run/ttdd-test.build-receipt.json` = `d045ea19…`; receipt artifact
  SHA-256 verified equal to `a06d19b1…`.
- `bin/ttdd.build.log` = `a8a1fcab…`.
- Previous binaries/receipts/log were preserved on each node under
  `run/promotion-backup-20270101/` before replacement.
- The prior production hash was `f510db69…`; the prior `ttdd-test` hash was
  `a1a0dc36…` from `1d43896d`.

The fallback hash checks in `tools/run_opencode_reality_detached.py`,
`tools/run_v2_all24_hardware_gates.py`, and
`V3/tools/run_v2_all24_hardware_gates.py` were updated to the promoted
`a06d19b1…` hash.

## Live verification

- Stopped the prior `tune-run/ttdd` processes, then started all four ranks from
  `/Users/node{1..4}/Downloads/TTDD/bin/ttdd` with `run/cluster.env`
  (2-session hot-KV profile: `TTDD_NANO_MAX_SESSIONS=2`, `8`-bit KV, `1M`
  context, `TTDD_NANO_QUALITY_LOSS_PCT=0`). The redundant
  `mistral-run/ttdd` and `mistral-run/ttdd-test` binaries (and their receipts)
  were removed on 2027-01-01 per owner direction; only `bin/ttdd` and
  `bin/ttdd-test` remain as the canonical binaries. `start-ttdd.sh`,
  `ttdd-watchdog.sh`, `start-ttdd-test.sh`, and the node ring scripts were
  updated to launch the `bin/` paths.
- All four ranks logged `sessions=2`, `kv=8bit`, `qLoss=0%`, `l1=2048`,
  `l2=128`, `ctxLimit=1048576`, and `server listening` on port `8089`.
- `GET http://100.121.201.101:8089/v1/models` returned HTTP 200 and
  `capabilities.reasoning_efforts = ["low","high","max"]`.
- Live `low` chat-completions smoke returned HTTP 200; `reasoning_effort:
  "medium"` returned HTTP 400 (`reasoning_effort must be one of low, high,
  max`).
- `run/ttdd-watchdog.paused` was removed and the cluster watchdog is active
  again.
