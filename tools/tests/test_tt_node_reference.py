#!/usr/bin/env python3
"""Offline behavioral tests for the pinned TT node-reference builder."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

if __package__:
    from . import ttdd_checks as check
else:
    import ttdd_checks as check


TOOLS = pathlib.Path(__file__).resolve().parents[1]
REFERENCE = TOOLS / "tt-node-reference"
PIN = "f8c996d806123af5d8d0b1ca1a09980a3d50571a"


class TTNodeReferenceBuildTests(unittest.TestCase):
    def setUp(self) -> None:
        parent = pathlib.Path(
            os.environ.get(
                "TTDD_TEST_ROOT",
                tempfile.mkdtemp(prefix="tt-node-reference-tests-"),
            )
        )
        parent.mkdir(parents=True, exist_ok=True)
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="case-", dir=parent))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.home = self.root / "home"
        self.ttdd = self.home / "Downloads" / "TTDD"
        self.project = self.ttdd / "cases" / "project"
        self.tools = self.project / "tools" / "tt-node-reference"
        self.tools.mkdir(parents=True)
        for name in ("build.sh", "tensor-windows.patch", "TensorWindow.swift", "ResidentBuffer.swift"):
            source = REFERENCE / name
            if source.exists():
                shutil.copy2(source, self.tools / name)
        self.repo = self.ttdd / "TinyTitan"
        self.repo.mkdir(parents=True)
        self._git("init", "-q")
        self._git("config", "user.email", "tests@example.invalid")
        self._git("config", "user.name", "TTDD Tests")
        (self.repo / "Package.swift").write_text("// fixture\n", encoding="utf-8")
        (self.repo / "original.txt").write_text("revision one\n", encoding="utf-8")
        self._git("add", ".")
        self._git("commit", "-q", "-m", "one")
        self.revision1 = self._git("rev-parse", "HEAD")
        (self.repo / "original.txt").write_text("revision two\n", encoding="utf-8")
        self._git("add", ".")
        self._git("commit", "-q", "-m", "two")
        self.revision2 = self._git("rev-parse", "HEAD")
        self.fake_bin = self.root / "fake-bin"
        self.fake_bin.mkdir()
        self.swift_log = self.root / "swift.jsonl"
        self._write_fake_commands()
        self.script = self._script_at_revision(self.revision1)

    def _git(self, *arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.repo), *arguments],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()

    def _script_at_revision(self, revision: str, name: str = "build.sh") -> pathlib.Path:
        target = self.tools / name
        target.write_text(
            (REFERENCE / "build.sh").read_text(encoding="utf-8").replace(PIN, revision),
            encoding="utf-8",
        )
        target.chmod(0o755)
        return target

    def _write_fake_commands(self) -> None:
        patch = self.fake_bin / "patch"
        patch.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
        patch.chmod(0o755)
        swift = self.fake_bin / "swift"
        swift.write_text(
            """#!/usr/bin/env python3
import json
import os
import pathlib
import sys
args = sys.argv[1:]
with open(os.environ['FAKE_SWIFT_LOG'], 'a', encoding='utf-8') as log:
    log.write(json.dumps({
        'args': args,
        'git_allow_protocol': os.environ.get('GIT_ALLOW_PROTOCOL'),
    }) + '\\n')
scratch = pathlib.Path(args[args.index('--scratch-path') + 1])
if '--show-bin-path' in args:
    print(scratch / 'release')
else:
    binary = scratch / 'release' / 'TinyTitanCLI'
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text('fake binary\\n', encoding='utf-8')
""",
            encoding="utf-8",
        )
        swift.chmod(0o755)

    def _run(self, script: pathlib.Path | None = None, checkout: str | None = None) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment["HOME"] = str(self.home)
        environment["PATH"] = f"{self.fake_bin}:{environment['PATH']}"
        environment["FAKE_SWIFT_LOG"] = str(self.swift_log)
        arguments = [str(script or self.script)]
        if checkout is not None:
            arguments.append(checkout)
        return subprocess.run(
            arguments,
            check=False,  # Each case asserts its expected exit status, including rejection paths.
            cwd=self.project,
            env=environment,
            capture_output=True,
            text=True,
            timeout=20,
        )

    def _calls(self) -> list[dict[str, object]]:
        if not self.swift_log.exists():
            return []
        return [json.loads(line) for line in self.swift_log.read_text(encoding="utf-8").splitlines()]

    def _source_path(self, call: dict[str, object]) -> pathlib.Path:
        arguments = call["args"]
        assert isinstance(arguments, list)
        return pathlib.Path(arguments[arguments.index("--package-path") + 1])

    def test_cache_reuses_only_identical_revision_and_overlay(self) -> None:
        first = self._run(checkout=str(self.repo))
        check.equal(first.returncode, 0, first.stderr)
        initial_source = self._source_path(self._calls()[0])

        second = self._run(checkout=str(self.repo))
        check.equal(second.returncode, 0, second.stderr)
        check.equal(self._source_path(self._calls()[2]), initial_source)
        check.equal((initial_source / "original.txt").read_text(encoding="utf-8"), "revision one\n")

        (self.tools / "tensor-windows.patch").write_text(
            (REFERENCE / "tensor-windows.patch").read_text(encoding="utf-8") + "\n# alternate overlay\n",
            encoding="utf-8",
        )
        overlay = self._run(checkout=str(self.repo))
        check.equal(overlay.returncode, 0, overlay.stderr)
        overlay_source = self._source_path(self._calls()[4])
        if overlay_source == initial_source:
            self.fail(f"Changed overlay reused {initial_source}")

        revision_script = self._script_at_revision(self.revision2, "build-revision-two.sh")
        changed = self._run(script=revision_script, checkout=str(self.repo))
        check.equal(changed.returncode, 0, changed.stderr)
        revision_source = self._source_path(self._calls()[6])
        if revision_source == initial_source:
            self.fail(f"Changed revision reused {initial_source}")
        check.equal((revision_source / "original.txt").read_text(encoding="utf-8"), "revision two\n")

    def test_modified_prepared_source_is_rejected_before_build(self) -> None:
        result = self._run(checkout=str(self.repo))
        check.equal(result.returncode, 0, result.stderr)
        source = self._source_path(self._calls()[0])
        (source / "original.txt").write_text("tampered\n", encoding="utf-8")

        rejected = self._run(checkout=str(self.repo))

        if rejected.returncode == 0:
            self.fail(f"Expected build rejection, got {rejected.stdout!r}")
        check.equal(len(self._calls()), 2)
        check.contains("modified", rejected.stderr.lower())
        check.equal((source / "original.txt").read_text(encoding="utf-8"), "tampered\n")

    def test_prepared_source_symlink_is_rejected_before_build(self) -> None:
        result = self._run(checkout=str(self.repo))
        check.equal(result.returncode, 0, result.stderr)
        source = self._source_path(self._calls()[0])
        escaped = self.home / "Downloads" / "escaped-source"
        source.rename(escaped)
        source.symlink_to(escaped, target_is_directory=True)

        rejected = self._run(checkout=str(self.repo))

        if rejected.returncode == 0:
            self.fail(f"Expected build rejection, got {rejected.stdout!r}")
        check.equal(len(self._calls()), 2)
        check.contains("symlink", rejected.stderr.lower())

    def test_default_and_custom_checkouts_are_contained_under_ttdd(self) -> None:
        default = self._run()
        check.equal(default.returncode, 0, default.stderr)
        custom = self._run(checkout=str(self.repo))
        check.equal(custom.returncode, 0, custom.stderr)

        outside = self.home / "Downloads" / "TinyTitan-outside"
        shutil.copytree(self.repo, outside)
        rejected = self._run(checkout=str(outside))
        if rejected.returncode == 0:
            self.fail(f"Expected build rejection, got {rejected.stdout!r}")
        check.contains("contained", rejected.stderr.lower())

        link = self.ttdd / "TinyTitan-link"
        link.symlink_to(outside, target_is_directory=True)
        rejected_link = self._run(checkout=str(link))
        if rejected_link.returncode == 0:
            self.fail(f"Expected build rejection, got {rejected_link.stdout!r}")
        check.contains("contained", rejected_link.stderr.lower())

    def test_build_disables_remote_git_and_dependency_resolution(self) -> None:
        result = self._run(checkout=str(self.repo))
        check.equal(result.returncode, 0, result.stderr)
        call = self._calls()[0]
        check.equal(call["git_allow_protocol"], "file")
        arguments = call["args"]
        assert isinstance(arguments, list)
        check.contains("--disable-automatic-resolution", arguments)
        check.contains("--skip-update", arguments)

    def test_overlay_is_well_formed_and_matches_tested_resident_buffer(self) -> None:
        overlay = (REFERENCE / "tensor-windows.patch").read_text(encoding="utf-8")
        source = self.root / "overlay-source"
        files = list(re.finditer(r"(?m)^--- a/(.+)$", overlay))
        for file_index, file_match in enumerate(files):
            end = files[file_index + 1].start() if file_index + 1 < len(files) else len(overlay)
            body = overlay[file_match.end() : end]
            original = (
                ["import Darwin", "import Foundation"]
                if file_match.group(1).endswith("ModelIO/ResidentBuffer.swift")
                else []
            )
            hunks = list(re.finditer(r"(?m)^@@ -(\d+)(?:,\d+)? \+[^\n]*$", body))
            for hunk_index, hunk in enumerate(hunks):
                hunk_end = hunks[hunk_index + 1].start() if hunk_index + 1 < len(hunks) else len(body)
                start = int(hunk.group(1))
                original.extend([""] * (start - 1 - len(original)))
                lines = body[hunk.end() : hunk_end].splitlines()[1:]
                for line in lines:
                    if line.startswith((" ", "-")):
                        original.append(line[1:])
            destination = source / file_match.group(1)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text("\n".join(original) + "\n", encoding="utf-8")

        applied = subprocess.run(
            [
                "patch",
                "-s",
                "-p1",
                "-i",
                str(REFERENCE / "tensor-windows.patch"),
            ],
            cwd=source,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        check.equal(applied.returncode, 0, applied.stderr)
        resident = source / "sources/Engines/Qwen38FlashNext/ModelIO/ResidentBuffer.swift"
        check.equal(resident.read_bytes(), (REFERENCE / "ResidentBuffer.swift").read_bytes())


if __name__ == "__main__":
    unittest.main()
