#!/usr/bin/env python3
"""Build and attest TTDD release products for native Apple M2 systems."""

from __future__ import annotations

import argparse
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
TARGET = "arm64-apple-macosx27.0"
SWIFT_FLAGS = ["-O", "-target-cpu", "apple-m2", "-warnings-as-errors"]
C_FLAGS = ["-O2", "-mcpu=apple-m2"]
CXX_FLAGS = ["-O2", "-mcpu=apple-m2"]
KNOWN_PACKAGE_BUILD_DIRS = ("/TinyTitanDatacenter.build/", "/TTDDV3.build/")


class BuildVerificationError(RuntimeError):
    pass


def build_command(
    scratch: pathlib.Path,
    product: str | None = None,
    package_path: pathlib.Path | None = None,
) -> list[str]:
    command = [
        "swift",
        "build",
    ]
    if package_path is not None:
        command.extend(["--package-path", str(package_path)])
    command.extend([
        "--configuration",
        "release",
    ])
    if product is not None:
        command.extend(["--product", product])
    command.extend([
        "--scratch-path",
        str(scratch),
        "--triple",
        TARGET,
        "--disable-automatic-resolution",
        "--verbose",
    ])
    for flag in SWIFT_FLAGS:
        command.extend(["-Xswiftc", flag])
    for flag in C_FLAGS:
        command.extend(["-Xcc", flag])
    for flag in CXX_FLAGS:
        command.extend(["-Xcxx", flag])
    return command


def passed_flags(command: list[str], language_flag: str) -> list[str]:
    return [command[index + 1] for index, value in enumerate(command[:-1]) if value == language_flag]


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
        word == flag and index + 1 < len(words) and words[index + 1] == value for index, word in enumerate(words)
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
            if any(marker in word for marker in KNOWN_PACKAGE_BUILD_DIRS for word in words):
                ttdd_swift += 1
                if "-warnings-as-errors" not in words:
                    raise BuildVerificationError("TTDD Swift compiler invocation lacks -warnings-as-errors")
            if not any(
                word == "-target"
                and index + 1 < len(words)
                and words[index + 1] in {TARGET, "arm64-apple-macos27.0", "arm64-apple-macosx26.0", "arm64-apple-macos26.0"}
                for index, word in enumerate(words)
            ):
                raise BuildVerificationError("Swift compiler invocation lacks the native arm64 target")
        else:
            words = expand_response_files(words)
            if "-O2" not in words:
                raise BuildVerificationError(f"{kind.upper()} compiler invocation lacks -O2")
            if "-mcpu=apple-m2" not in words:
                raise BuildVerificationError(f"{kind.upper()} compiler invocation lacks -mcpu=apple-m2")
            has_arm64_arch = any(
                word == "-arch" and index + 1 < len(words) and words[index + 1] == "arm64"
                for index, word in enumerate(words)
            )
            has_arm64_target = any(
                word == "-target"
                and index + 1 < len(words)
                and words[index + 1] in {TARGET, "arm64-apple-macos27.0", "arm64-apple-macosx26.0", "arm64-apple-macos26.0"}
                for index, word in enumerate(words)
            )
            if not (has_arm64_arch or has_arm64_target):
                raise BuildVerificationError(f"{kind.upper()} compiler invocation lacks the native arm64 architecture")
    if counts["swift"] == 0:
        raise BuildVerificationError("build log contains no Swift compiler invocations")
    if ttdd_swift == 0:
        raise BuildVerificationError("build log contains no TTDD Swift compiler invocations")
    return counts


def parse_lipo_archs(output: str) -> list[str]:
    architectures = output.split()
    if architectures != ["arm64"]:
        raise BuildVerificationError(f"artifact architectures must be exactly arm64, got {architectures!r}")
    return architectures


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_receipt_path(path: pathlib.Path, root: pathlib.Path = ROOT) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def make_receipt(
    commit: str,
    toolchain: str,
    command: list[str],
    binary: pathlib.Path,
    build_log: pathlib.Path,
    architectures: list[str],
    compiler_invocations: dict[str, int],
    products: list[str],
    artifact_path: str = "bin/ttdd",
    build_log_path: str = "bin/ttdd.build.log",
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
            "path": artifact_path,
            "architectures": architectures,
            "bytes": binary.stat().st_size,
            "sha256": sha256_file(binary),
        },
        "build_log": {
            "path": build_log_path,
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
            f"command failed ({completed.returncode}): {shlex.join(command)}\n{completed.stdout}{completed.stderr}"
        )
    return completed.stdout.strip()


def resolve_package_dir(explicit: pathlib.Path | None = None, root: pathlib.Path = ROOT) -> pathlib.Path:
    if explicit is not None:
        candidate = explicit if explicit.is_absolute() else (root / explicit)
        if not (candidate / "Package.swift").is_file():
            raise BuildVerificationError(f"Package.swift not found under {candidate}")
        return candidate.resolve()
    if (root / "Package.swift").is_file():
        return root
    v3_dir = root / "V3"
    if (v3_dir / "Package.swift").is_file():
        return v3_dir
    return root


def _has_git_repo(directory: pathlib.Path) -> bool:
    completed = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=str(directory),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return completed.returncode == 0 and completed.stdout.strip() == "true"


def require_build_host(allow_non_git: bool = False) -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise BuildVerificationError("M2 release builds require native macOS arm64")
    if allow_non_git and not _has_git_repo(ROOT):
        return
    status = run_capture(["git", "status", "--porcelain", "--untracked-files=normal"])
    if status:
        raise BuildVerificationError("source tree must be clean before building a receipt")
    branch = run_capture(["git", "branch", "--show-current"])
    if branch != "main":
        raise BuildVerificationError(f"M2 release builds must run on main, got {branch!r}")


def executable_products(package_dir: pathlib.Path | None = None) -> list[str]:
    cmd = ["swift", "package"]
    if package_dir is not None and package_dir != ROOT:
        cmd.extend(["--package-path", str(package_dir)])
    cmd.append("dump-package")
    package = json.loads(run_capture(cmd))
    products = []
    for product in package.get("products", []):
        if "executable" in product.get("type", {}):
            products.append(product["name"])
    if not products:
        raise BuildVerificationError("package declares no executable products")
    return sorted(products)


def select_product(products: list[str], requested: str | None = None) -> str:
    if requested is not None:
        if requested not in products:
            raise BuildVerificationError(
                f"package does not declare the {requested} executable (available: {', '.join(products)})"
            )
        return requested
    if "ttdd" in products:
        return "ttdd"
    if "ttdd-v3" in products:
        return "ttdd-v3"
    raise BuildVerificationError("package does not declare the ttdd executable")


def run_build(command: list[str], environment: dict[str, str], build_log: pathlib.Path = BUILD_LOG) -> None:
    with build_log.open("w", encoding="utf-8") as log:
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package-dir",
        type=pathlib.Path,
        default=None,
        help="Directory containing Package.swift (auto-detects root Package.swift or V3/Package.swift).",
    )
    parser.add_argument(
        "--product",
        type=str,
        default=None,
        help="Executable product to build and attest (defaults to ttdd or ttdd-v3).",
    )
    parser.add_argument(
        "--single-product",
        action="store_true",
        help="Pass --product <name> to swift build instead of compiling every package target.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory for artifact, receipt, and build log (default: <root>/bin).",
    )
    parser.add_argument(
        "--scratch-dir",
        type=pathlib.Path,
        default=None,
        help="Scratch build directory (default: <root>/.build/m2-release).",
    )
    parser.add_argument(
        "--skip-swiftlint",
        action="store_true",
        help="Skip SwiftLint preflight (useful on headless build nodes without swiftlint installed).",
    )
    parser.add_argument(
        "--allow-non-git",
        action="store_true",
        help="Allow building in a synced non-git staging tree when --commit and --commit-epoch are supplied.",
    )
    parser.add_argument(
        "--commit",
        type=str,
        default=None,
        help="Explicit git commit SHA when building from a synced non-git staging tree.",
    )
    parser.add_argument(
        "--commit-epoch",
        type=int,
        default=None,
        help="Explicit SOURCE_DATE_EPOCH Unix timestamp when building from a synced non-git staging tree.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else [])
    if args.allow_non_git:
        require_build_host(allow_non_git=True)
    else:
        require_build_host()

    toolchain = run_capture(["swift", "--version"])
    match = re.search(r"Apple Swift version (\d+\.\d+\.\d+)", toolchain)
    if match is None or match.group(1) != "6.4.4":
        raise BuildVerificationError(f"Swift 6.4.4 is required:\n{toolchain}")

    swiftlint_status = "passed"
    if args.skip_swiftlint:
        swiftlint_status = "skipped (--skip-swiftlint)"
    else:
        run_capture(["swiftlint", "lint", "--strict", "--config", ".swiftlint.yml"])

    if args.allow_non_git and not _has_git_repo(ROOT):
        if not args.commit or args.commit_epoch is None:
            raise BuildVerificationError("--allow-non-git requires --commit and --commit-epoch")
        commit = args.commit
        commit_time = str(args.commit_epoch)
    else:
        commit = run_capture(["git", "rev-parse", "HEAD"])
        commit_time = run_capture(["git", "show", "-s", "--format=%ct", "HEAD"])

    package_dir = resolve_package_dir(args.package_dir)
    package_arg = package_dir if package_dir != ROOT else None
    if package_arg is None:
        products = executable_products()
    else:
        products = executable_products(package_arg)
    selected_product = select_product(products, args.product)
    if selected_product == "ttdd-test":
        raise BuildVerificationError("refusing to overwrite emergency fallback ttdd-test via build_m2_release.py")

    output_dir = (args.output_dir.resolve() if args.output_dir is not None else OUTPUT_DIR)
    scratch_dir = (args.scratch_dir.resolve() if args.scratch_dir is not None else SCRATCH_DIR)
    artifact = output_dir / selected_product
    receipt_file = output_dir / f"{selected_product}.build-receipt.json"
    build_log_file = output_dir / f"{selected_product}.build.log"

    output_dir.mkdir(parents=True, exist_ok=True)
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.parent.mkdir(parents=True, exist_ok=True)

    product_flag = selected_product if args.single_product else None
    if product_flag is None and package_arg is None:
        command = build_command(scratch_dir)
    else:
        command = build_command(scratch_dir, product=product_flag, package_path=package_arg)

    environment = os.environ.copy()
    environment["SOURCE_DATE_EPOCH"] = commit_time
    environment["ZERO_AR_DATE"] = "1"
    if build_log_file == BUILD_LOG:
        run_build(command, environment)
    else:
        run_build(command, environment, build_log=build_log_file)
    compiler_invocations = verify_compiler_log(build_log_file.read_text(encoding="utf-8"))

    show_bin_cmd = ["swift", "build"]
    if package_arg is not None:
        show_bin_cmd.extend(["--package-path", str(package_arg)])
    show_bin_cmd.extend([
        "--configuration",
        "release",
        "--scratch-path",
        str(scratch_dir),
        "--triple",
        TARGET,
        "--show-bin-path",
    ])
    bin_path = pathlib.Path(run_capture(show_bin_cmd))
    built_artifact = bin_path / selected_product
    temporary_artifact = output_dir / f".{selected_product}.tmp"
    shutil.copy2(built_artifact, temporary_artifact)
    architectures = parse_lipo_archs(run_capture(["lipo", "-archs", str(temporary_artifact)]))

    artifact_rel = _relative_receipt_path(artifact)
    build_log_rel = _relative_receipt_path(build_log_file)
    receipt = make_receipt(
        commit=commit,
        toolchain=toolchain,
        command=command,
        binary=temporary_artifact,
        build_log=build_log_file,
        architectures=architectures,
        compiler_invocations=compiler_invocations,
        products=products,
        artifact_path=artifact_rel,
        build_log_path=build_log_rel,
    )
    receipt["selected_product"] = selected_product
    receipt["swiftlint"] = swiftlint_status
    receipt["source_commit_time"] = (
        datetime.datetime.fromtimestamp(int(commit_time), datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    )
    receipt["source_date_epoch"] = int(commit_time)
    temporary_receipt = output_dir / f".{selected_product}.build-receipt.json.tmp"
    temporary_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary_artifact, artifact)
    os.replace(temporary_receipt, receipt_file)
    print(f"artifact: {artifact}")
    print(f"receipt: {receipt_file}")
    print(f"sha256: {receipt['artifact']['sha256']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except BuildVerificationError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
