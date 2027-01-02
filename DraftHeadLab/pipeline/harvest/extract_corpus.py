#!/usr/bin/env python3
"""DHT-10 — corpus extractor: raw repo/text -> deduped, sharded JSONL.

Pipeline role (wiki §7): text corpus is the source of truth and is tiny; traces
are re-harvestable. This tool:
  1. reads raw text files (repos, docs, logs)
  2. normalizes + dedups (exact + near-dup via line-hash set)
  3. emits fixed-size JSONL shards {"text": ...} ready for the DHT-25 secrets
     scan and DHT-14 exclusion check BEFORE tokenization

Tekken tokenization is intentionally NOT here — tokenizer files live on the
nodes (pending until nodes are free); shards stay as text until then.

Usage:
  python3 pipeline/harvest/extract_corpus.py --input <dir|files> --out data/shards \
      [--shard-tokens 50000] [--max-shards N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

WS = re.compile(r"\s+")


def iter_texts(inputs: list[str]) -> list[str]:
    texts = []
    for pat in inputs:
        p = Path(pat)
        files = sorted(p.rglob("*")) if p.is_dir() else [p]
        for f in files:
            if not f.is_file():
                continue
            if f.suffix in (".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".bin", ".safetensors", ".npz", ".pyc"):
                continue
            try:
                data = f.read_bytes()
            except OSError:
                continue
            if b"\x00" in data[:4096]:
                continue
            text = data.decode("utf-8", errors="replace")
            if text.strip():
                texts.append(text)
    return texts


def dedup(texts: list[str]) -> tuple[list[str], int]:
    """Exact dedup on normalized full text + line-level dedup within text."""
    seen_full: set[str] = set()
    seen_lines: set[str] = set()
    out = []
    dropped = 0
    for t in texts:
        norm = WS.sub(" ", t.strip())
        h = hashlib.sha256(norm.encode()).hexdigest()
        if h in seen_full:
            dropped += 1
            continue
        seen_full.add(h)
        lines = []
        for line in t.splitlines():
            lh = hashlib.sha256(WS.sub(" ", line.strip()).encode()).hexdigest()
            if line.strip() and lh in seen_lines:
                dropped += 1
                continue
            seen_lines.add(lh)
            lines.append(line)
        out.append("\n".join(lines))
    return out, dropped


def rough_tokens(text: str) -> int:
    """Cheap token estimate (~4 chars/token) for shard sizing until Tekken lands."""
    return max(1, len(text) // 4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-tokens", type=int, default=50_000)
    ap.add_argument("--max-shards", type=int, default=0, help="0 = unlimited")
    args = ap.parse_args()

    texts = iter_texts(args.input)
    print(f"read {len(texts)} raw texts")
    texts, dropped = dedup(texts)
    print(f"after dedup: {len(texts)} texts ({dropped} duplicates dropped)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_idx = 0
    buf = ""
    buf_tokens = 0
    total_tokens = 0
    for t in texts:
        tt = rough_tokens(t)
        if buf and buf_tokens + tt > args.shard_tokens:
            _write_shard(out_dir, shard_idx, buf)
            shard_idx += 1
            if args.max_shards and shard_idx >= args.max_shards:
                print(f"reached --max-shards {args.max_shards}; stopping")
                break
            buf, buf_tokens = "", 0
        buf += t + "\n\n"
        buf_tokens += tt
        total_tokens += tt
    if buf and (not args.max_shards or shard_idx < args.max_shards):
        _write_shard(out_dir, shard_idx, buf)
        shard_idx += 1

    print(f"wrote {shard_idx} shards, ~{total_tokens} estimated tokens -> {out_dir}")
    print("NEXT (mandatory before training): python3 tools/scan_secrets.py <out> --fail-on-findings")
    print("NEXT: python3 eval/exclusion_list.py check --list eval/exclusion_list.json --shards '<out>/*.jsonl'")
    return 0


def _write_shard(out_dir: Path, idx: int, text: str) -> None:
    p = out_dir / f"shard-{idx:05d}.jsonl"
    with open(p, "w") as f:
        # one record per paragraph block keeps lines hashable for DHT-14
        for block in text.split("\n\n"):
            if block.strip():
                f.write(json.dumps({"text": block}) + "\n")


if __name__ == "__main__":
    sys.exit(main())
