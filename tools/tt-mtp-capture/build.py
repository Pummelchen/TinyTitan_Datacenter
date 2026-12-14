#!/usr/bin/env python3
"""Build the reduced pinned-TT capture tools without network resolution."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess

PIN = "f8c996d806123af5d8d0b1ca1a09980a3d50571a"
TOOL = pathlib.Path(__file__).resolve().parent
PROJECT = TOOL.parents[1]
REFERENCE = PROJECT / "tools" / "tt-node-reference"


def digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(arguments: list[str], *, cwd: pathlib.Path | None = None, timeout: int = 600) -> str:
    environment = os.environ.copy()
    environment["GIT_ALLOW_PROTOCOL"] = "file"
    try:
        result = subprocess.run(
            arguments,
            cwd=cwd,
            env=environment,
            text=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"command failed ({error.returncode}): {arguments}\n{error.stdout}") from error
    return result.stdout


def prepared_reference(explicit: pathlib.Path | None = None) -> tuple[pathlib.Path, pathlib.Path]:
    if explicit is not None:
        source = explicit.resolve()
    else:
        root = PROJECT / ".runtime" / "tt-node-reference"
        candidates = sorted(root.glob("*/source")) if root.is_dir() else []
        candidates = [path for path in candidates if (path.parent / "build").is_dir()]
        if len(candidates) != 1:
            raise ValueError("expected exactly one prepared TT reference; pass --prepared-reference")
        source = candidates[0]
    build = source.parent / "build"
    if not source.is_dir() or not build.is_dir():
        raise ValueError(f"attested prepared TT reference is missing: {source}")
    for relative in (
        "Package.swift",
        "Package.resolved",
        "sources/Engines/Qwen38FlashNext/Runtime/Inference/RealForwardRunner+MTP38.swift",
        "sources/Engines/Qwen38FlashNext/ModelIO/ResidentBuffer.swift",
    ):
        if not (source / relative).is_file():
            raise ValueError(f"prepared TT reference is incomplete: {source / relative}")
    return source, build


def stage_source(
    work: pathlib.Path, tt_repo: pathlib.Path | None, prepared: pathlib.Path | None
) -> tuple[pathlib.Path, pathlib.Path, str]:
    source = work / "source"
    if source.exists() or source.is_symlink():
        raise ValueError(f"refusing to replace existing staged source {source}")
    source.mkdir(parents=True)
    if tt_repo is not None:
        tt_repo = tt_repo.resolve()
        run(["git", "-C", str(tt_repo), "cat-file", "-e", PIN + "^{commit}"], timeout=30)
        with subprocess.Popen(
            ["git", "-C", str(tt_repo), "archive", PIN],
            stdout=subprocess.PIPE,
            env={**os.environ, "GIT_ALLOW_PROTOCOL": "file"},
        ) as archive:
            if archive.stdout is None:
                raise RuntimeError("git archive did not provide a stdout pipe")
            try:
                with archive.stdout:
                    subprocess.run(
                        ["tar", "-xf", "-", "-C", str(source)],
                        stdin=archive.stdout,
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=True,
                    )
                archive_status = archive.wait(timeout=30)
            except subprocess.CalledProcessError as error:
                raise ValueError(f"cannot extract pinned TT revision: {error.stderr}") from error
            except subprocess.TimeoutExpired:
                archive.kill()
                raise
        if archive_status:
            raise ValueError(f"cannot archive pinned TT revision: git exited {archive_status}")
        run(["patch", "-s", "-p1", "-i", str(REFERENCE / "tensor-windows.patch")], cwd=source, timeout=30)
        model_io = source / "sources/Engines/Qwen38FlashNext/ModelIO"
        shutil.copy2(REFERENCE / "TensorWindow.swift", model_io / "TensorWindow.swift")
        shutil.copy2(REFERENCE / "ResidentBuffer.swift", model_io / "ResidentBuffer.swift")
        _, reference_build = prepared_reference(prepared)
        provenance = "git-archive:" + PIN
    else:
        prepared, reference_build = prepared_reference(prepared)
        shutil.rmtree(source)
        shutil.copytree(prepared, source, copy_function=shutil.copy2)
        provenance = "prepared-reference:" + prepared.parent.name
    run(["patch", "-s", "-p1", "-i", str(TOOL / "capture.patch")], cwd=source, timeout=30)
    capture_source = source / "sources/TTMTPCapture"
    capture_source.mkdir()
    shutil.copy2(TOOL / "swift/TTMTPCapture.swift", capture_source / "TTMTPCapture.swift")
    shutil.copy2(TOOL / "swift/main.swift", capture_source / "main.swift")
    return source, reference_build, provenance


def seed_dependencies(build: pathlib.Path, reference_build: pathlib.Path) -> None:
    build.mkdir(parents=True, exist_ok=True)
    for name in ("checkouts", "repositories", "artifacts"):
        source = reference_build / name
        destination = build / name
        if source.exists() and not destination.exists():
            subprocess.run(
                ["cp", "-Rc", str(source), str(destination)],
                check=True,
                capture_output=True,
                timeout=120,
            )
    state = reference_build / "workspace-state.json"
    if state.exists() and not (build / "workspace-state.json").exists():
        shutil.copy2(state, build / "workspace-state.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tt-repo", type=pathlib.Path)
    parser.add_argument("--prepared-reference", type=pathlib.Path)
    parser.add_argument("--prepare-only", action="store_true")
    arguments = parser.parse_args()
    identity = hashlib.sha256()
    for path in (
        TOOL / "capture.patch",
        TOOL / "swift/TTMTPCapture.swift",
        TOOL / "swift/main.swift",
        REFERENCE / "tensor-windows.patch",
        REFERENCE / "TensorWindow.swift",
        REFERENCE / "ResidentBuffer.swift",
    ):
        identity.update(digest(path).encode())
    work = PROJECT / ".runtime" / "tt-mtp-capture" / identity.hexdigest()[:24]
    work.mkdir(parents=True, exist_ok=True)
    if arguments.tt_repo and arguments.prepared_reference:
        parser.error("--tt-repo and --prepared-reference are exclusive")
    receipt_path = work / "source-receipt.json"
    if (work / "source").is_dir() and receipt_path.is_file():
        source = work / "source"
        _, reference_build = prepared_reference(arguments.prepared_reference)
        receipt = json.loads(receipt_path.read_text())
    else:
        source, reference_build, provenance = stage_source(work, arguments.tt_repo, arguments.prepared_reference)
        receipt = {
            "tt_revision": PIN,
            "source": provenance,
            "capture_patch_sha256": digest(TOOL / "capture.patch"),
            "capture_source_sha256": digest(TOOL / "swift/TTMTPCapture.swift"),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    if arguments.prepare_only:
        print(source)
        return 0
    build = work / "build"
    seed_dependencies(build, reference_build)
    temporary = work / "tmp"
    temporary.mkdir(exist_ok=True)
    environment = os.environ.copy()
    environment["TMPDIR"] = str(temporary)
    environment["GIT_ALLOW_PROTOCOL"] = "file"
    for product in ("TinyTitanRepack", "TTMTPCapture"):
        result = subprocess.run(
            [
                "swift",
                "build",
                "--package-path",
                str(source),
                "--scratch-path",
                str(build),
                "--configuration",
                "release",
                "--disable-automatic-resolution",
                "--skip-update",
                "-j",
                "2",
                "--product",
                product,
            ],
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=900,
            check=False,
        )  # Always save the build log before raising on a failed build.
        (work / (product + ".build.log")).write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(f"{product} build failed; see {work / (product + '.build.log')}")
    bin_output = run(
        [
            "swift",
            "build",
            "--package-path",
            str(source),
            "--scratch-path",
            str(build),
            "--configuration",
            "release",
            "--disable-automatic-resolution",
            "--skip-update",
            "--show-bin-path",
        ],
        timeout=60,
    )
    bin_path = pathlib.Path(
        [line for line in bin_output.splitlines() if line.strip() and not line.startswith("warning:")][-1].strip()
    )
    products = {}
    for product in ("TinyTitanRepack", "TTMTPCapture"):
        binary = bin_path / product
        products[product] = {"path": str(binary), "sha256": digest(binary)}
    receipt["products"] = products
    (work / "source-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
