#!/usr/bin/env python3
"""DHT-04 / BUG-02 pilot eval — evaluate trained draft head against captured target argmaxes.

Automatically reads `vocab` and `draft_dim` from `<checkpoint>.config.json` (or `config.json`
in the checkpoint directory) when present, defaulting to full Tekken `262,144` vocab (`0%` OOV loss!).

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
from mlx.utils import tree_unflatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline" / "train"))
from train_head import DraftHead, HIDDEN, VOCAB_FULL  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="training or DHT2 capture JSONL")
    ap.add_argument("--checkpoint", required=True, help="checkpoint .npz")
    ap.add_argument("--vocab", type=int, default=None)
    ap.add_argument("--draft-dim", type=int, default=None)
    args = ap.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists() and ckpt_path.suffix == ".npz":
        alt = ckpt_path.with_suffix(".safetensors")
        if alt.exists():
            ckpt_path = alt
    cfg = {}
    for cand in (ckpt_path.with_suffix(".config.json"), ckpt_path.parent / "config.json"):
        if cand.exists():
            cfg = json.loads(cand.read_text())
            break

    vocab = args.vocab or int(cfg.get("vocab", VOCAB_FULL))
    draft_dim = args.draft_dim or int(cfg.get("draft_dim", 768))
    seed = int(cfg.get("seed", 42))
    mx.random.seed(seed)

    records = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"loaded {len(records)} records")

    model = DraftHead(vocab=vocab, hidden=HIDDEN, draft_dim=draft_dim)
    if not cfg.get("fp32", False):
        model.set_dtype(mx.bfloat16)
    if cfg.get("init_trunk") and Path(cfg["init_trunk"]).exists():
        from train_head import load_trunk_init  # noqa: E402
        load_trunk_init(Path(cfg["init_trunk"]), model, mx.float32 if cfg.get("fp32", False) else mx.bfloat16)
    ck = mx.load(str(ckpt_path))
    weights = {k[2:]: v for k, v in ck.items() if k.startswith("w.")}
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    step = int(ck["step"].item()) if "step" in ck else -1
    print(f"loaded checkpoint (step={step}, vocab={vocab}, draft_dim={draft_dim})")

    batch_size = 64
    correct = 0
    in_vocab_total = 0
    all_total = len(records)
    param_dtype = mx.float32 if cfg.get("fp32", False) else mx.bfloat16

    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        toks = mx.array([r["token"] for r in batch], dtype=mx.int32)
        toks = mx.clip(toks, 0, vocab - 1)
        hid = mx.array([r["hidden"] for r in batch], dtype=param_dtype)
        am = mx.array([r["argmax"] for r in batch], dtype=mx.int32)

        logits, _ = model(toks, hid)
        preds = mx.argmax(logits.astype(mx.float32), axis=-1)

        valid = am < vocab
        correct += int(mx.sum((preds == am) & valid).item())
        in_vocab_total += int(mx.sum(valid).item())

    in_vocab_acc = correct / in_vocab_total if in_vocab_total > 0 else 0.0
    end_to_end_acc = correct / all_total if all_total > 0 else 0.0
    oov_count = all_total - in_vocab_total
    print(
        f"top-1 agreement (all records):     {correct}/{all_total} = {end_to_end_acc:.4f} "
        f"({end_to_end_acc * 100:.2f}%, OOV={oov_count})"
    )
    print(
        f"top-1 agreement (in-vocab <{vocab}): {correct}/{in_vocab_total} = {in_vocab_acc:.4f} "
        f"({in_vocab_acc * 100:.2f}%)"
    )
    print(f"random baseline: 1/{vocab} = {1 / vocab:.7f} ({100 / vocab:.5f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
