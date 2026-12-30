#!/usr/bin/env python3
"""Whole-engine multi-file genome codec for ShinkaEvolve.

Candidate format (language=swift):
    // EVOLVE-BLOCK-START
    === FILE: V3/Sources/TTDDv3/Foo.swift ===
    <file content>
    === FILE: Sources/TB4NetC/Bar.c ===
    <file content>
    // EVOLVE-BLOCK-END

Only files under the immutable allow-listed mutable engine roots are accepted.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

# Core compile-linked V3 engine tree (Swift + Metal-embedded + C/NEON).
# Vendor/TB4Net, CLI, monitor, packer and legacy trees are intentionally immutable.
MUTABLE_ROOTS: Tuple[str, ...] = (
    "V3/Sources/TTDDv3/",
    "Sources/MetalBackendV2/",
    "Sources/TB4NetC/",
    "Sources/TTDDMemoryBandwidth/",
)
ALLOWED_EXTENSIONS = {".swift", ".c", ".h", ".metal"}

MARKER_START_RE = re.compile(r"^\s*//\s*EVOLVE-BLOCK-START\s*$")
MARKER_END_RE = re.compile(r"^\s*//\s*EVOLVE-BLOCK-END\s*$")
HEADER_RE = re.compile(r"^\s*(?://\s*)?=== FILE: (.+?) ===\s*$")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def _is_allowed_path(rel: str) -> bool:
    if not rel or rel.startswith("/") or "\\" in rel:
        return False
    parts = Path(rel).parts
    if any(p in ("", ".", "..") for p in parts):
        return False
    if not any(rel.startswith(root) for root in MUTABLE_ROOTS):
        return False
    return Path(rel).suffix in ALLOWED_EXTENSIONS


def collect_source_files(repo_root: Path, roots: Iterable[str] = MUTABLE_ROOTS) -> List[str]:
    files: List[str] = []
    for root in roots:
        base = repo_root / root
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(repo_root).as_posix()
            if _is_allowed_path(rel):
                files.append(rel)
    return sorted(set(files))


def pack_genome(repo_root: Path, out_path: Path, roots: Iterable[str] = MUTABLE_ROOTS) -> int:
    files = collect_source_files(repo_root, roots)
    chunks: List[str] = ["// EVOLVE-BLOCK-START\n"]
    for rel in files:
        text = (repo_root / rel).read_text(encoding="utf-8")
        # Escape any nested marker lines so only the outermost markers count.
        safe_lines = []
        for line in text.splitlines(keepends=True):
            if MARKER_START_RE.match(line) or MARKER_END_RE.match(line):
                safe_lines.append("// [escaped-marker] " + line)
            else:
                safe_lines.append(line)
        if safe_lines and not safe_lines[-1].endswith("\n"):
            safe_lines.append("\n")
        chunks.append(f"=== FILE: {rel} ===\n")
        chunks.extend(safe_lines)
        if not chunks[-1].endswith("\n"):
            chunks.append("\n")
    chunks.append("// EVOLVE-BLOCK-END\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(chunks), encoding="utf-8")
    return len(files)


def parse_genome(program_path: Path) -> Tuple[Dict[str, str], List[str]]:
    """Return (files, errors). Validates markers, headers, paths and extensions."""
    errors: List[str] = []
    raw = Path(program_path).read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines(keepends=True)
    start_idx = None
    end_idx = None
    for i, line in enumerate(lines):
        if MARKER_START_RE.match(line):
            if start_idx is not None:
                errors.append(f"duplicate EVOLVE-BLOCK-START at line {i+1}")
            start_idx = i
        elif MARKER_END_RE.match(line):
            end_idx = i
            break
    if start_idx is None:
        errors.append("missing // EVOLVE-BLOCK-START")
    if end_idx is None:
        errors.append("missing // EVOLVE-BLOCK-END")
    if errors:
        return {}, errors
    if end_idx <= start_idx:
        return {}, ["EVOLVE-BLOCK-END precedes EVOLVE-BLOCK-START"]
    body = lines[start_idx + 1:end_idx]
    files: Dict[str, str] = {}
    current_path = None
    current_lines: List[str] = []
    saw_header = False

    def flush():
        nonlocal current_path, current_lines
        if current_path is None:
            return
        if not _is_allowed_path(current_path):
            errors.append(f"path outside allowed mutable Sources roots: {current_path}")
        elif current_path in files:
            errors.append(f"duplicate file header: {current_path}")
        else:
            files[current_path] = "".join(current_lines)

    for line in body:
        m = HEADER_RE.match(line)
        if m:
            if not saw_header and current_path is None and line.strip() and not HEADER_RE.match(line):
                errors.append("unexpected content before first file header")
            flush()
            saw_header = True
            current_path = m.group(1).strip()
            current_lines = []
        else:
            if current_path is None:
                if line.strip():
                    errors.append("content before first === FILE: ... === header")
                continue
            current_lines.append(line)
    flush()
    if not files and not errors:
        errors.append("genome contains no files")
    for rel in files:
        if not _is_allowed_path(rel):
            errors.append(f"path outside allowed mutable Sources roots: {rel}")
    return files, errors


def baseline_genome_path(task_dir: Path) -> Path:
    return task_dir / "initial.swift"


def load_baseline_files(task_dir: Path) -> Dict[str, str]:
    files, errors = parse_genome(baseline_genome_path(task_dir))
    if errors:
        raise RuntimeError(f"baseline genome invalid: {errors}")
    return files


def materialize_baseline(repo_root: Path, task_dir: Path) -> int:
    """Copy the immutable build scaffold into the persistent local build_cache workspace."""
    import shutil
    workspace = task_dir / "build_cache" / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    include = ["Package.swift", "Package.resolved", "Sources", "V3/Sources", "V3/Tests", "Tests", "Vendor"]
    for name in include:
        src = repo_root / name
        dst = workspace / name
        if not src.exists():
            continue
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".DS_Store", "*.orig", "*.rej"))
        else:
            shutil.copy2(src, dst)
    baseline = task_dir / "build_cache" / "baseline_files"
    baseline.mkdir(parents=True, exist_ok=True)
    files = load_baseline_files(task_dir)
    for rel, text in files.items():
        p = baseline / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    manifest = {rel: sha256_text(text) for rel, text in files.items()}
    (task_dir / "build_cache" / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return len(files)


def unpack_to_workspace(
    program_path: Path,
    task_dir: Path,
    workspace: Path | None = None,
) -> Tuple[List[str], List[str], List[str]]:
    """Sync candidate genome into persistent workspace by SHA-256 delta.

    Returns (changed, added, deleted) relative paths.
    """
    workspace = workspace or (task_dir / "build_cache" / "workspace")
    manifest_path = task_dir / "build_cache" / "manifest.json"
    old_manifest: Dict[str, str] = {}
    if manifest_path.exists():
        try:
            old_manifest = json.loads(manifest_path.read_text())
        except Exception:
            old_manifest = {}
    files, errors = parse_genome(program_path)
    if errors:
        raise ValueError("; ".join(errors))
    new_manifest: Dict[str, str] = {}
    changed: List[str] = []
    added: List[str] = []
    deleted: List[str] = []
    for rel, text in sorted(files.items()):
        h = sha256_text(text)
        new_manifest[rel] = h
        target = workspace / rel
        if not target.exists():
            added.append(rel)
        elif old_manifest.get(rel) != h:
            changed.append(rel)
        if old_manifest.get(rel) != h or not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    for rel in sorted(old_manifest):
        if rel not in files:
            target = workspace / rel
            if target.exists():
                target.unlink()
            deleted.append(rel)
    # Remove now-empty directories under mutable roots
    for root in MUTABLE_ROOTS:
        base = workspace / root
        if base.exists():
            for d in sorted([p for p in base.rglob("*") if p.is_dir()], key=lambda p: len(p.parts), reverse=True):
                try:
                    d.rmdir()
                except OSError:
                    pass
    manifest_path.write_text(json.dumps(new_manifest, indent=2, sort_keys=True))
    return changed, added, deleted


_CONST_RE = re.compile(
    r'(?P<str>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
    r"|(?P<num>\b(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?)[fFuUlL]?\b)"
    r"|(?P<bool>\b(?:true|false)\b)"
)


def _normalize_constants(line: str) -> str:
    line = _CONST_RE.sub("<C>", line)
    # Strip // comments and whitespace-only differences for structural comparison.
    line = re.sub(r"//.*$", "", line).strip()
    return line


def structural_diff_stats(candidate_files: Dict[str, str], baseline_files: Dict[str, str]) -> Dict[str, object]:
    import difflib
    changed_files = []
    added_files = sorted(set(candidate_files) - set(baseline_files))
    deleted_files = sorted(set(baseline_files) - set(candidate_files))
    structural_changed_lines = 0
    constant_only_changed_lines = 0
    total_changed_lines = 0
    per_file: Dict[str, Dict[str, int]] = {}
    for rel in sorted(set(candidate_files) & set(baseline_files)):
        a = baseline_files[rel]
        b = candidate_files[rel]
        if a == b:
            continue
        changed_files.append(rel)
        sm = difflib.SequenceMatcher(None, a.splitlines(), b.splitlines())
        f_struct = f_const = f_total = 0
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            old_lines = a.splitlines()[i1:i2]
            new_lines = b.splitlines()[j1:j2]
            f_total += max(len(old_lines), len(new_lines))
            if tag == "replace" and len(old_lines) == len(new_lines):
                for ol, nl in zip(old_lines, new_lines):
                    if _normalize_constants(ol) == _normalize_constants(nl):
                        f_const += 1
                    else:
                        f_struct += 1
            else:
                f_struct += max(len(old_lines), len(new_lines))
        per_file[rel] = {"structural": f_struct, "constant_only": f_const, "total": f_total}
        structural_changed_lines += f_struct
        constant_only_changed_lines += f_const
        total_changed_lines += f_total
    for rel in added_files:
        per_file[rel] = {"structural": len(candidate_files[rel].splitlines()), "constant_only": 0, "total": len(candidate_files[rel].splitlines())}
        structural_changed_lines += len(candidate_files[rel].splitlines())
    for rel in deleted_files:
        per_file[rel] = {"structural": len(baseline_files[rel].splitlines()), "constant_only": 0, "total": len(baseline_files[rel].splitlines())}
        structural_changed_lines += len(baseline_files[rel].splitlines())
    return {
        "changed_files": changed_files,
        "added_files": added_files,
        "deleted_files": deleted_files,
        "structural_changed_lines": structural_changed_lines,
        "constant_only_changed_lines": constant_only_changed_lines,
        "total_changed_lines": total_changed_lines,
        "per_file": per_file,
    }


def is_trivial_constant_tweak(candidate_files: Dict[str, str], baseline_files: Dict[str, str]) -> Tuple[bool, str]:
    if candidate_files == baseline_files:
        return False, "identical-to-baseline"
    stats = structural_diff_stats(candidate_files, baseline_files)
    if stats["changed_files"] or stats["added_files"] or stats["deleted_files"]:
        if (
            stats["structural_changed_lines"] == 0
            and stats["constant_only_changed_lines"] > 0
            and stats["constant_only_changed_lines"] <= 2
            and not stats["added_files"]
            and not stats["deleted_files"]
            and len(stats["changed_files"]) == 1
        ):
            return True, f"constant-only tweak ({stats['constant_only_changed_lines']} changed constant line(s))"
        if stats["structural_changed_lines"] == 0 and stats["constant_only_changed_lines"] == 0:
            return True, "whitespace/comment-only edit (no structural change)"
    return False, "structural-change"


def summarize_genome(program_path: Path, baseline_files: Dict[str, str]) -> Dict[str, object]:
    files, errors = parse_genome(program_path)
    if errors:
        return {"valid": False, "errors": errors}
    stats = structural_diff_stats(files, baseline_files)
    return {
        "valid": True,
        "files": len(files),
        "bytes": sum(len(v.encode("utf-8")) for v in files.values()),
        "changed_files": stats["changed_files"],
        "added_files": stats["added_files"],
        "deleted_files": stats["deleted_files"],
        "structural_changed_lines": stats["structural_changed_lines"],
        "constant_only_changed_lines": stats["constant_only_changed_lines"],
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["pack", "validate", "summary"])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--task-dir", default="shinka_task")
    ap.add_argument("--program", default="shinka_task/initial.swift")
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    task = Path(args.task_dir).resolve()
    if args.command == "pack":
        n = pack_genome(repo, repo / "shinka_task" / "initial.swift")
        print(f"packed {n} files")
    elif args.command in ("validate", "summary"):
        prog = Path(args.program)
        if not prog.is_absolute():
            prog = repo / prog
        baseline = load_baseline_files(repo / "shinka_task")
        print(json.dumps(summarize_genome(prog, baseline), indent=2))
