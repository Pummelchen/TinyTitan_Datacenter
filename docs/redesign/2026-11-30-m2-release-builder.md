# Native Apple M2 release builder

## Scope

`tools/build_m2_release.py` is the reproducible local release entry point for TTDD's SwiftPM products. It builds the complete package rather than naming one target, so every declared library and executable product uses the same release settings. The package currently declares one executable, `ttdd`, and the builder deliberately rejects a changed executable set until its single-artifact receipt layout is extended deliberately.

This is a build artifact, not a model-correctness or distributed-execution gate. It does not access nodes or model files, create tags, or publish a release.

## Command

From a clean checkout on `main`, using native macOS arm64 and Apple Swift 6.4:

```sh
python3 tools/build_m2_release.py
```

The builder refuses another host architecture, another Swift minor version, another branch, or uncommitted source. It uses the fixed scratch path `.build/m2-release` and recreates that path on every invocation so compiler-invocation verification cannot pass vacuously on an incremental build. Existing dependency resolution remains pinned by `Package.resolved`; no dependency is added.

The build command is equivalent to:

```sh
swift build --configuration release \
  --scratch-path .build/m2-release \
  --triple arm64-apple-macosx26.0 \
  --disable-automatic-resolution --verbose \
  -Xswiftc -O -Xswiftc -target-cpu -Xswiftc apple-m2 \
  -Xswiftc -warnings-as-errors \
  -Xcc -O2 -Xcc -mcpu=apple-m2 \
  -Xcxx -O2 -Xcxx -mcpu=apple-m2
```

`SOURCE_DATE_EPOCH` is set to the source commit timestamp and `ZERO_AR_DATE=1` is set for deterministic archive timestamps. The receipt records the exact absolute-path command used in the checkout.

## Verification and outputs

The verbose log is saved as `bin/ttdd.build.log`. Every logged `swiftc` invocation must contain `-O`, `-target-cpu apple-m2`, and the native arm64 target. TTDD's own invocations, identified by their `TinyTitanDatacenter.build` output paths, must also contain `-warnings-as-errors`; SwiftPM does not propagate that package unsafe flag to dependency targets. Every logged C or C++ compile invocation must contain `-O2`, `-mcpu=apple-m2`, and either `-arch arm64` or the native arm64 target. Absolute Clang response files are expanded before this check because Swift Build places the C flags in `common-args.resp`. A log with no Swift or no TTDD Swift compiler invocation is rejected.

Both the built executable and the delivered copy must make `lipo -archs` print exactly `arm64`. Outputs are:

- `bin/ttdd`: the contained native executable.
- `bin/ttdd.build-receipt.json`: schema-versioned JSON containing the source commit and commit time, full toolchain version, exact command and language flags, product names, compiler-invocation counts, artifact size and SHA-256, and build-log SHA-256.
- `bin/ttdd.build.log`: the compiler evidence authenticated by the receipt.

The `bin/` directory is intentionally ignored: running the builder produces local release evidence without committing generated binaries. The focused offline contract tests are `tools/tests/test_build_m2_release.py`:

```sh
python3 -m unittest tools.tests.test_build_m2_release -v
```
