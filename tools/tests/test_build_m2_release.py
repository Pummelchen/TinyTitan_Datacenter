#!/usr/bin/env python3
"""Offline contract tests for the native Apple M2 release builder."""

from __future__ import annotations

import hashlib
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import build_m2_release as release


class BuildCommandTests(unittest.TestCase):
    def test_full_release_build_has_native_m2_flags_and_warnings_as_errors(self) -> None:
        command = release.build_command(pathlib.Path("/tmp/ttdd-m2-scratch"))

        self.assertEqual(command[:2], ["swift", "build"])
        self.assertIn("--configuration", command)
        self.assertEqual(command[command.index("--configuration") + 1], "release")
        self.assertIn("--triple", command)
        self.assertEqual(
            command[command.index("--triple") + 1], "arm64-apple-macosx26.0"
        )
        self.assertNotIn("--product", command)
        self.assertNotIn("--target", command)
        self.assertIn("-O", release.passed_flags(command, "-Xswiftc"))
        self.assertEqual(
            release.passed_flags(command, "-Xswiftc").count("apple-m2"), 1
        )
        self.assertIn("-target-cpu", release.passed_flags(command, "-Xswiftc"))
        self.assertIn("-warnings-as-errors", release.passed_flags(command, "-Xswiftc"))
        for language_flag in ("-Xcc", "-Xcxx"):
            self.assertIn("-O2", release.passed_flags(command, language_flag))
            self.assertIn("-mcpu=apple-m2", release.passed_flags(command, language_flag))


class CompilerLogTests(unittest.TestCase):
    def test_swift_compiler_invocations_require_release_m2_and_arm64(self) -> None:
        valid = (
            "/usr/bin/swiftc -c -O -warnings-as-errors "
            "-target arm64-apple-macosx26.0 -target-cpu apple-m2 Sources/CLI/main.swift\n"
        )
        self.assertEqual(release.verify_compiler_log(valid)["swift"], 1)

        for invalid in (
            valid.replace("-O ", "-Onone "),
            valid.replace("-warnings-as-errors ", ""),
            valid.replace("-target-cpu apple-m2", "-target-cpu generic"),
            valid.replace("arm64-apple-macosx26.0", "x86_64-apple-macosx26.0"),
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(release.BuildVerificationError):
                    release.verify_compiler_log(invalid)

    def test_c_and_cxx_compile_invocations_require_o2_and_m2(self) -> None:
        swift = (
            "/usr/bin/swiftc -c -O -warnings-as-errors "
            "-target arm64-apple-macosx26.0 -target-cpu apple-m2 Sources/CLI/main.swift\n"
        )
        valid = swift + (
            "/usr/bin/clang -c -O2 -mcpu=apple-m2 -arch arm64 source.c\n"
            "/usr/bin/clang++ -c -O2 -mcpu=apple-m2 -arch arm64 source.cpp\n"
        )
        self.assertEqual(release.verify_compiler_log(valid), {"swift": 1, "c": 1, "cxx": 1})

        for invalid in (
            swift + "clang -c -O2 -mcpu=apple-m1 -arch arm64 source.c\n",
            swift + "clang++ -c -O0 -mcpu=apple-m2 -arch arm64 source.cpp\n",
            swift + "clang -c -O2 -mcpu=apple-m2 -arch x86_64 source.c\n",
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(release.BuildVerificationError):
                    release.verify_compiler_log(invalid)

    def test_empty_build_log_cannot_verify_a_release(self) -> None:
        with self.assertRaises(release.BuildVerificationError):
            release.verify_compiler_log("Build complete!\n")


class ArtifactTests(unittest.TestCase):
    def test_lipo_architecture_must_be_exactly_native_arm64(self) -> None:
        self.assertEqual(release.parse_lipo_archs("arm64\n"), ["arm64"])
        for output in ("arm64 x86_64\n", "x86_64\n", "\n"):
            with self.subTest(output=output):
                with self.assertRaises(release.BuildVerificationError):
                    release.parse_lipo_archs(output)

    def test_receipt_binds_source_toolchain_flags_and_binary_sha256(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ttdd-m2-receipt-") as directory:
            binary = pathlib.Path(directory) / "ttdd"
            binary.write_bytes(b"abc")
            build_log = pathlib.Path(directory) / "build.log"
            build_log.write_text("compiler commands\n", encoding="utf-8")
            command = release.build_command(pathlib.Path("/tmp/ttdd-m2-scratch"))

            receipt = release.make_receipt(
                commit="0123456789abcdef",
                toolchain="Apple Swift version 6.4.2",
                command=command,
                binary=binary,
                build_log=build_log,
                architectures=["arm64"],
                compiler_invocations={"swift": 12, "c": 0, "cxx": 0},
                products=["ttdd"],
            )

        self.assertEqual(receipt["schema_version"], 1)
        self.assertEqual(receipt["commit"], "0123456789abcdef")
        self.assertEqual(receipt["toolchain"], "Apple Swift version 6.4.2")
        self.assertEqual(receipt["command"], command)
        self.assertEqual(receipt["products"], ["ttdd"])
        self.assertEqual(receipt["artifact"]["path"], "bin/ttdd")
        self.assertEqual(receipt["artifact"]["architectures"], ["arm64"])
        self.assertEqual(receipt["artifact"]["bytes"], 3)
        self.assertEqual(
            receipt["artifact"]["sha256"],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )
        self.assertEqual(
            hashlib.sha256(b"abc").hexdigest(), receipt["artifact"]["sha256"]
        )


if __name__ == "__main__":
    unittest.main()
