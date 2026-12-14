#!/usr/bin/env python3
"""Build and attest TTDD release products for native Apple M2 systems."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import shlex
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "bin"
SCRATCH_DIR = ROOT / ".build" / "m2-release"
ARTIFACT = OUTPUT_DIR / "ttdd"
RECEIPT = OUTPUT_DIR / "ttdd.build-receipt.json"
BUILD_LOG = OUTPUT_DIR / "ttdd.build.log"
TARGET = "arm64-apple-macosx26.0"
SWIFT_FLAGS = ["-O", "-target-cpu", "apple-m2", "-warnings-as-errors"]
C_FLAGS = ["-O2", "-mcpu=apple-m2"]
CXX_FLAGS = ["-O2", "-mcpu=apple-m2"]


class BuildVerificationError(RuntimeError):
    pass


def build_command(scratch: pathlib.Path) -> list[str]:
    command = [
        "swift",
        "build",
        "--configuration",
        "release",
        "--scratch-path",
        str(scratch),
        "--triple",
        TARGET,
        "--disable-automatic-resolution",
        "--verbose",
    ]
    for flag in SWIFT_FLAGS:
        command.extend(["-Xswiftc", flag])
    for flag in C_FLAGS:
        command.extend(["-Xcc", flag])
    for flag in CXX_FLAGS:
        command.extend(["-Xcxx", flag])
    return command


def passed_flags(command: list[str], language_flag: str) -> list[str]:
    return [
        command[index + 1]
        for index, value in enumerate(command[:-1])
        if value == language_flag
    ]


def _compiler_kind(words: list[str]) -> str | None:
    names = {pathlib.PurePath(word).name for word in words}
    if "swiftc" in names and "-c" in words:
        return "swift"
    if "clang++" in names and "-c" in words:
        return "cxx"
    if "clang" in names and "-c" in words:
        return "c"
    return None


def _require_sequence(words: list[str], flag: str, value: str, label: str) -> None:
    if not any(
        word == flag and index + 1 < len(words) and words[index + 1] == value
        for index, word in enumerate(words)
    ):
        raise BuildVerificationError(f"{label} compiler invocation lacks {flag} {value}")


def expand_response_files(words: list[str]) -> list[str]:
    expanded = []
    for word in words:
        if word.startswith("@/"):
            response = pathlib.Path(word[1:])
            try:
                expanded.extend(shlex.split(response.read_text(encoding="utf-8")))
            except OSError as exc:
                raise BuildVerificationError(f"cannot read response file {response}") from exc
        else:
            expanded.append(word)
    return expanded


def verify_compiler_log(log: str) -> dict[str, int]:
    counts = {"swift": 0, "c": 0, "cxx": 0}
    ttdd_swift = 0
    for line in log.splitlines():
        try:
            words = shlex.split(line)
        except ValueError as exc:
            raise BuildVerificationError(f"cannot parse compiler invocation: {line}") from exc
        kind = _compiler_kind(words)
        if kind is None:
            continue
        counts[kind] += 1
        if kind == "swift":
            _require_sequence(words, "-target-cpu", "apple-m2", "Swift")
            if "-O" not in words:
                raise BuildVerificationError("Swift compiler invocation lacks -O")
            if any("/TinyTitanDatacenter.build/" in word for word in words):
                ttdd_swift += 1
                if "-warnings-as-errors" not in words:
                    raise BuildVerificationError(
                        "TTDD Swift compiler invocation lacks -warnings-as-errors"
                    )
            if not any(
                word == "-target"
                and index + 1 < len(words)
                and words[index + 1] in {TARGET, "arm64-apple-macos26.0"}
                for index, word in enumerate(words)
            ):
                raise BuildVerificationError(
                    "Swift compiler invocation lacks the native arm64 target"
                )
        else:
            words = expand_response_files(words)
            if "-O2" not in words:
                raise BuildVerificationError(f"{kind.upper()} compiler invocation lacks -O2")
            if "-mcpu=apple-m2" not in words:
                raise BuildVerificationError(
                    f"{kind.upper()} compiler invocation lacks -mcpu=apple-m2"
                )
            has_arm64_arch = any(
                word == "-arch"
                and index + 1 < len(words)
                and words[index + 1] == "arm64"
                for index, word in enumerate(words)
            )
            has_arm64_target = any(
                word == "-target"
                and index + 1 < len(words)
                and words[index + 1] in {TARGET, "arm64-apple-macos26.0"}
                for index, word in enumerate(words)
            )
            if not (has_arm64_arch or has_arm64_target):
                raise BuildVerificationError(
                    f"{kind.upper()} compiler invocation lacks the native arm64 architecture"
                )
    if counts["swift"] == 0:
        raise BuildVerificationError("build log contains no Swift compiler invocations")
    if ttdd_swift == 0:
        raise BuildVerificationError("build log contains no TTDD Swift compiler invocations")
    return counts


def parse_lipo_archs(output: str) -> list[str]:
    architectures = output.split()
    if architectures != ["arm64"]:
        raise BuildVerificationError(
            f"artifact architectures must be exactly arm64, got {architectures!r}"
        )
    return architectures


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_receipt(
    commit: str,
    toolchain: str,
    command: list[str],
    binary: pathlib.Path,
    build_log: pathlib.Path,
    architectures: list[str],
    compiler_invocations: dict[str, int],
    products: list[str],
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "commit": commit,
        "toolchain": toolchain,
        "configuration": "release",
        "target": TARGET,
        "command": command,
        "flags": {
            "swift": SWIFT_FLAGS,
            "c": C_FLAGS,
            "cxx": CXX_FLAGS,
        },
        "products": products,
        "compiler_invocations": compiler_invocations,
        "artifact": {
            "path": "bin/ttdd",
            "architectures": architectures,
            "bytes": binary.stat().st_size,
            "sha256": sha256_file(binary),
        },
        "build_log": {
            "path": "bin/ttdd.build.log",
            "sha256": sha256_file(build_log),
        },
    }


def run_capture(command: list[str], cwd: pathlib.Path = ROOT) -> str:
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise BuildVerificationError(
            f"command failed ({completed.returncode}): {shlex.join(command)}\n"
            f"{completed.stdout}{completed.stderr}"
        )
    return completed.stdout.strip()


def require_build_host() -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise BuildVerificationError("M2 release builds require native macOS arm64")
    status = run_capture(["git", "status", "--porcelain", "--untracked-files=normal"])
    if status:
        raise BuildVerificationError("source tree must be clean before building a receipt")
    branch = run_capture(["git", "branch", "--show-current"])
    if branch != "main":
        raise BuildVerificationError(f"M2 release builds must run on main, got {branch!r}")


def executable_products() -> list[str]:
    package = json.loads(run_capture(["swift", "package", "dump-package"]))
    products = []
    for product in package.get("products", []):
        if "executable" in product.get("type", {}):
            products.append(product["name"])
    if not products:
        raise BuildVerificationError("package declares no executable products")
    return sorted(products)


def run_build(command: list[str], environment: dict[str, str]) -> None:
    with BUILD_LOG.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process:
            if process.stdout is None:
                raise BuildVerificationError("release build did not provide a stdout pipe")
            for line in process.stdout:
                sys.stdout.write(line)
                log.write(line)
            returncode = process.wait()
    if returncode != 0:
        raise BuildVerificationError(f"release build failed with exit code {returncode}")


def main() -> int:
    require_build_host()
    toolchain = run_capture(["swift", "--version"])
    match = re.search(r"Apple Swift version (\d+\.\d+)", toolchain)
    if match is None or match.group(1) != "6.4":
        raise BuildVerificationError(f"Swift 6.4 is required:\n{toolchain}")
    run_capture(["swiftlint", "lint", "--strict", "--config", ".swiftlint.yml"])
    commit = run_capture(["git", "rev-parse", "HEAD"])
    commit_time = run_capture(["git", "show", "-s", "--format=%ct", "HEAD"])
    products = executable_products()
    if "ttdd" not in products:
        raise BuildVerificationError("package does not declare the ttdd executable")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (ARTIFACT, RECEIPT):
        if path.exists():
            path.unlink()
    if SCRATCH_DIR.exists():
        shutil.rmtree(SCRATCH_DIR)
    SCRATCH_DIR.parent.mkdir(parents=True, exist_ok=True)

    command = build_command(SCRATCH_DIR)
    environment = os.environ.copy()
    environment["SOURCE_DATE_EPOCH"] = commit_time
    environment["ZERO_AR_DATE"] = "1"
    run_build(command, environment)
    compiler_invocations = verify_compiler_log(BUILD_LOG.read_text(encoding="utf-8"))

    bin_path = pathlib.Path(
        run_capture(
            [
                "swift",
                "build",
                "--configuration",
                "release",
                "--scratch-path",
                str(SCRATCH_DIR),
                "--triple",
                TARGET,
                "--show-bin-path",
            ]
        )
    )
    built_artifact = bin_path / "ttdd"
    architectures = parse_lipo_archs(run_capture(["lipo", "-archs", str(built_artifact)]))
    temporary_artifact = OUTPUT_DIR / ".ttdd.tmp"
    shutil.copy2(built_artifact, temporary_artifact)
    os.replace(temporary_artifact, ARTIFACT)
    parse_lipo_archs(run_capture(["lipo", "-archs", str(ARTIFACT)]))

    receipt = make_receipt(
        commit=commit,
        toolchain=toolchain,
        command=command,
        binary=ARTIFACT,
        build_log=BUILD_LOG,
        architectures=architectures,
        compiler_invocations=compiler_invocations,
        products=products,
    )
    receipt["source_commit_time"] = datetime.datetime.fromtimestamp(
        int(commit_time), datetime.timezone.utc
    ).isoformat().replace("+00:00", "Z")
    receipt["source_date_epoch"] = int(commit_time)
    temporary_receipt = OUTPUT_DIR / ".ttdd.build-receipt.json.tmp"
    temporary_receipt.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_receipt, RECEIPT)
    print(f"artifact: {ARTIFACT}")
    print(f"receipt: {RECEIPT}")
    print(f"sha256: {receipt['artifact']['sha256']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BuildVerificationError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
