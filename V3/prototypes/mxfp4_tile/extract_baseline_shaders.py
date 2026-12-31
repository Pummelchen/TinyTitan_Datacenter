#!/usr/bin/env python3
"""Extract the production Metal shader source strings (bootstrap + Bimodal MoE)
into a standalone .metal file for the side prototype.

Reads (read-only):
  <src-root>/V3/Sources/MetalBackendV2/V3ShaderLibrary.swift
  <src-root>/V3/Sources/MetalBackendV2/BimodalLatentMoEShaders.swift
Writes:
  <out.metal>
"""
import argparse
import os
import re
import sys


def extract_multiline_string(path: str, decl: str) -> str:
    text = open(path, "r", encoding="utf-8").read()
    marker = decl + ' = """'
    idx = text.find(marker)
    if idx < 0:
        raise RuntimeError(f"marker not found in {path}: {decl}")
    start = idx + len(marker)
    if text[start:start + 1] == "\n":
        start += 1
    end = text.find('\n    """', start)
    if end < 0:
        raise RuntimeError(f"closing delimiter not found in {path}: {decl}")
    body = text[start:end]
    lines = body.split("\n")
    out = []
    for line in lines:
        if line.startswith("    "):
            out.append(line[4:])
        else:
            out.append(line)
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    shader_lib = os.path.join(args.src_root, "V3/Sources/MetalBackendV2/V3ShaderLibrary.swift")
    bimodal = os.path.join(args.src_root, "V3/Sources/MetalBackendV2/BimodalLatentMoEShaders.swift")
    bootstrap = extract_multiline_string(shader_lib, "public static let bootstrapSource: String")
    moe = extract_multiline_string(bimodal, "public static let source: String")
    combined = bootstrap + "\n\n" + moe + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(combined)
    print(f"wrote {args.out}: {len(combined)} bytes, {combined.count(chr(10))} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
