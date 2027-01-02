#!/usr/bin/env python3
"""DHT-04 pilot eval — run trained draft head against captured labels.

Loads a trained checkpoint and measures top-1 agreement between the draft
head's predictions and the trunk model's argmax (captured labels).

Usage:
  ./.venv/bin/python eval/pilot_eval.py --data training.jsonl \
      --checkpoint train/ckpt-latest.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

HIDDEN = 3072
DRAFT_DIM = 768
VOCAB_SHORT = 16_384


class DraftHead(nn.Module):
    def __init__(self, vocab: int = VOCAB_SHORT, hidden: int = HIDDEN, draft_dim: int = DRAFT_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab, hidden)
        self.norm_e = nn.RMSNorm(hidden)
        self.norm_h = nn.RMSNorm(hidden)
        self.mtp_linear = nn.Linear(2 * hidden, draft_dim)
        self.expert_block = nn.Sequential(
            nn.Linear(draft_dim, draft_dim), nn.SiLU(), nn.Linear(draft_dim, draft_dim)
        )
        self.lm_head = nn.Linear(draft_dim, vocab, bias=False)

    def __call__(self, toks: mx.array, target_hidden: mx.array):
        emb = self.embedding(toks)
        concat = mx.concatenate(
            [self.norm_e(emb), self.norm_h(target_hidden)], axis=-1
        )
        d = self.mtp_linear(concat)
        d = d + self.expert_block(d)
        logits = self.lm_head(d)
        return logits, d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="training JSONL")
    ap.add_argument("--checkpoint", required=True, help="checkpoint .npz")
    ap.add_argument("--vocab", type=int, default=VOCAB_SHORT)
    args = ap.parse_args()

    # Load data
    records = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"loaded {len(records)} records")

    # Load model
    model = DraftHead(vocab=args.vocab)
    ck = mx.load(args.checkpoint)
    weights = {k[2:]: v for k, v in ck.items() if k.startswith("w.")}
    model.update(tree_unflatten(list(weights.items())))
    step = int(ck["step"].item()) if "step" in ck else -1
    print(f"loaded checkpoint (step={step})")

    # Run inference in batches
    batch_size = 64
    correct = 0
    total = 0
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        toks = mx.array([r["token"] for r in batch], dtype=mx.int32)
        # Clamp token IDs to vocab range
        toks = mx.clip(toks, 0, args.vocab - 1)
        hid = mx.array([r["hidden"] for r in batch], dtype=mx.float32)
        am = mx.array([r["argmax"] for r in batch], dtype=mx.int32)

        logits, _ = model(toks, hid)
        preds = mx.argmax(logits, axis=-1)

        # Only count argmax labels within vocab range
        valid = am < args.vocab
        correct += int((preds == am).sum().item())
        total += int(valid.sum().item())

    acc = correct / total if total > 0 else 0.0
    print(f"top-1 agreement: {correct}/{total} = {acc:.4f} ({acc*100:.2f}%)")
    print(f"random baseline: 1/{args.vocab} = {1/args.vocab:.6f} ({100/args.vocab:.4f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
