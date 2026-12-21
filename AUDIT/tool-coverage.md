# TTDD Language-Standard & Tool-Coverage Proofs (§1)

Every language standard and tool-delegated check required by §1 was verified on primary host `node1` (`macOS 27.3`, `Xcode 27.3`, `Apple Swift 6.4.4`, `Apple clang 21.0.0 [clang-2100.5.3.3]`) by introducing deliberate violations and confirming that the build or scanner fails with non-zero exit status.

---

## 1. Enforced Build & Linter Configurations

- **Swift 6.4.4 (`Package.swift` + `.swiftlint.yml` + `.swift-format`):**
  - `Package.swift` sets `swift-tools-version: 6.4.4`, `.macOS(.v27)`, `.swiftLanguageMode(.v6)` (`SWIFT_VERSION = 6.0`), and `.unsafeFlags(["-strict-concurrency=complete", "-warnings-as-errors"])` (`SWIFT_STRICT_CONCURRENCY = complete`, `SWIFT_TREAT_WARNINGS_AS_ERRORS = YES`) on **every** Swift library, executable, and test target.
  - `.swiftlint.yml` runs via `swiftlint lint --strict` (all warnings elevated to build-failing errors) and explicitly enables `force_unwrapping`, `force_try`, `force_cast`, `implicitly_unwrapped_optional`, `fallthrough`, and structural hygiene rules across `Sources` and `Tests` (with zero file exclusions inside `Sources` or `Tests`).
  - `.swift-format` enforces deterministic Swift 6.4 formatting across `Sources` and `Tests`.
- **Strict C99 (`Package.swift` + `.clang-format` + `cppcheck`):**
  - `Package.swift` enforces `strictC99Flags` on every C target (`TB4NetC` with `-O2` per `AGENTS.md`, plus `TB4NetSwiftC`):
    ```swift
    let strictC99Flags: [String] = [
        "-std=c99",
        "-pedantic-errors",
        "-Werror",
        "-Wall",
        "-Wextra",
        "-Wshadow",
        "-Wconversion",
        "-Wsign-conversion",
        "-Wcast-qual",
        "-Wwrite-strings",
        "-Wformat=2",
        "-Wstrict-prototypes",
        "-Wmissing-prototypes",
    ]
    ```
  - Standalone C files (`tools/tb4net_layer_probe.c`, `tools/tb4net_saturation.c`, `tools/tests/tb4net_bpf_fault.c`) are compiled with the identical flag set.
- **Python (`ruff.toml`):**
  - `ruff.toml` pins `target-version = "py312"` and enables `E`, `F`, `W`, `B` (`flake8-bugbear`), `E722`, `S101` (`assert` in production/tooling scripts, exempted only in `tools/tests/**/*.py`), `PT` (`flake8-pytest-style`), `PLW1510` (`subprocess.run` without explicit `check`), and `DTZ` (naive datetime). `E501` is ignored; `UP015`/`PLW1514` are not selected.
- **SAST (`.semgrep.yml`):**
  - Custom blocking rules covering C non-literal format strings, unsafe C string functions (`strcpy`/`strcat`/`sprintf`/`gets`), Swift `Process`/`posix_spawn` shell injection, and Python `shell=True` / `eval` / `exec` / `pickle.loads` / dynamic `urllib` schemes.

---

## 2. Swift 6.4 Language-Standard & SwiftLint Proofs

### 2a. Swift 6 Complete Strict-Concurrency Rejection (`swift build` → Exit `1`)

**Deliberate Violation Snippet (injected into `Sources/Core/StrictConcurrencyProbe.swift`):**
```swift
import Foundation

final class NonSendableProbe {
    var mutableCount: Int = 0
}

actor ProbeActor {
    func consume(_ probe: NonSendableProbe) -> Int {
        probe.mutableCount += 1
        return probe.mutableCount
    }
}

public func triggerStrictConcurrencyFailure() async -> Int {
    let probe = NonSendableProbe()
    let actor = ProbeActor()
    Task.detached {
        probe.mutableCount += 2
    }
    return await actor.consume(probe)
}
```

**Compiler Output on `node1` (`swift build --target Core`):**
```text
Sources/Core/StrictConcurrencyProbe.swift:17:5: error: sending 'probe' risks causing data races [#RegionIsolation::SendingRisksDataRace]
15 |     let probe = NonSendableProbe()
16 |     let actor = ProbeActor()
17 |     Task.detached {
   |     `- error: sending 'probe' risks causing data races [#RegionIsolation::SendingRisksDataRace]
18 |         probe.mutableCount += 2
   |         `- note: task-isolated 'probe' is captured by a detached task; main actor-isolated uses in closure may race with later nonisolated uses
19 |     }
20 |     return await actor.consume(probe)
   |                                `- note: access can happen concurrently
Exit code: 1
```

### 2b. Swift Force-Unwrap Rejection (`swiftlint lint --strict` → Exit `2`)

**Deliberate Violation Snippet:**
```swift
public func triggerForceUnwrapProbe(_ value: Int?) -> Int {
    return value!
}
```

**Linter Output on `node1` (`swiftlint lint --strict`):**
```text
StrictConcurrencyProbe.swift:2:17: error: Force Unwrapping Violation: Force unwrapping should be avoided (force_unwrapping)
Done linting! Found 1 violation, 1 serious in 1 file.
Exit code: 2
```

---

## 3. Strict C99 (`-std=c99 -pedantic-errors -Werror ...`) Proofs

### 3a. Implicit Function Declaration & Missing Prototype Rejection (`clang` → Exit `1`)

**Deliberate Violation Snippet (`/tmp/ttdd_impl_decl_probe.c`):**
```c
int probe(void) {
    return undeclared_fn(42);
}
```

**Compiler Output on `node1`:**
```text
/tmp/ttdd_impl_decl_probe.c:2:12: error: call to undeclared function 'undeclared_fn'; ISO C99 and later do not support implicit function declarations [-Wimplicit-function-declaration]
    2 |     return undeclared_fn(42);
      |            ^
/tmp/ttdd_impl_decl_probe.c:1:5: error: no previous prototype for function 'probe' [-Werror,-Wmissing-prototypes]
    1 | int probe(void) {
      |     ^
2 errors generated.
Exit code: 1
```

### 3b. GNU Statement-Expression Extension Rejection (`-pedantic-errors` → Exit `1`)

**Deliberate Violation Snippet (`/tmp/ttdd_gnu_ext_probe.c`):**
```c
static int probe(void) {
    int x = ({ int y = 1; y; });
    return x;
}
```

**Compiler Output on `node1`:**
```text
/tmp/ttdd_gnu_ext_probe.c:2:14: error: use of GNU statement expression extension [-Werror,-Wgnu-statement-expression]
    2 |     int x = ({ int y = 1; y; });
      |              ^
1 error generated.
Exit code: 1
```

---

## 4. Python Ruff Tool-Coverage Proof (`ruff check --config ruff.toml` → Exit `1`)

**Deliberate Violation Snippet (`ruff_probe.py`):**
```python
import subprocess


def bad_fn(items=[]):
    assert items is not None
    try:
        subprocess.run(["true"])
    except:
        pass
```

**Linter Output on `node1` (`ruff check --config ruff.toml ruff_probe.py`):**
```text
B006 Do not use mutable data structures for argument defaults
  --> ruff_probe.py:4:18
   |
 4 | def bad_fn(items=[]):
   |                  ^^

S101 Use of `assert` detected
  --> ruff_probe.py:5:5
   |
 5 |     assert items is not None
   |     ^^^^^^

PLW1510 `subprocess.run` without explicit `check` argument
  --> ruff_probe.py:7:9
   |
 7 |         subprocess.run(["true"])
   |         ^^^^^^^^^^^^^^

E722 Do not use bare `except`
  --> ruff_probe.py:8:5
   |
 8 |     except:
   |     ^^^^^^

Found 4 errors.
Exit code: 1
```

---

## 5. SAST (`semgrep`) & C Static Analysis (`cppcheck`) Tool-Coverage Proofs

### 5a. Semgrep (`.semgrep.yml` → Exit `1`)

**Deliberate Violation Snippets (`probe.c` + `probe.py`):**
```c
// probe.c
#include <stdio.h>
#include <string.h>
void unsafe_c(const char *user, char *dst) {
    strcpy(dst, user);
    printf(user);
}
```
```python
# probe.py
import subprocess
def unsafe_py(cmd: str) -> None:
    subprocess.run(cmd, shell=True, check=True)
```

**Scanner Output on `node1` (`semgrep scan --config .semgrep.yml --error probe.c probe.py`):**
```text
  probe.c
   ❯❯❱ ttdd-c-banned-strcpy-sprintf
          Unsafe unbounded C string routine detected; use bounded memcpy or snprintf with checked lengths.
          4┆ strcpy(dst, user);
   ❯❯❱ ttdd-c-nonliteral-printf-format
          Non-literal format string passed to printf-family function (-Wformat-security / format-string injection risk).
          5┆ printf(user);

  probe.py
   ❯❯❱ ttdd-python-subprocess-shell-true
          subprocess invocation with shell=True risks command injection; pass argument list with shell=False.
          4┆ subprocess.run(cmd, shell=True, check=True)

Ran 7 rules on 2 files: 3 blocking findings.
Exit code: 1
```

### 5b. Cppcheck (`cppcheck --enable=warning,performance,portability --std=c99 --error-exitcode=1` → Exit `1`)

**Deliberate Violation Snippet (`null_probe.c`):**
```c
int deref_null(int flag) {
    int *p = 0;
    if (flag == 0) {
        return *p;
    }
    return 1;
}
```

**Analyzer Output on `node1`:**
```text
null_probe.c:4:17: error: Null pointer dereference: p [nullPointer]
        return *p;
                ^
Exit code: 1
```
