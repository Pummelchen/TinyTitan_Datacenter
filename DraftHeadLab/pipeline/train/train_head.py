#!/usr/bin/env python3
"""DHT-07 — draft-head training loop (MLX).

Trains a speculative draft head on harvested (tokenID, finalHidden, targetArgmax)
records — the light single-point capture format defined by the DHT-23 design note
(docs/design/2027-01-02-interface.md). The head architecture mirrors the production
EAGLE-hybrid interface:

    input  = concat(normE(emb(token)), normH(targetHidden))   # [B, 2*H]
    hidden = mtp_linear(input)                                # [B, 2H -> D]
    logits = lm_head(draft_expert_block(hidden))              # [B, V_short]

Loss (DHT-23 §3/§4): CE(draftLogits, targetArgmax) + lambda * MSE(draftHidden, targetHidden).

Features:
  - checkpoint/resume (weights + optimizer + step) every N minutes (default 10)
  - train tok/s measurement (feeds DHT-22 harvest throttling)
  - bf16 params + gradient accumulation options (DHT-02 memory mitigations)
  - synthetic-data smoke mode (--synthetic) for MacBook testing without harvest data

Usage:
  ./.venv/bin/python pipeline/train/train_head.py --synthetic --steps 50 \
      --out reports/smoke_train --checkpoint-every-min 1
  ./.venv/bin/python pipeline/train/train_head.py --data data/shards/*.jsonl \
      --out reports/run1 --resume reports/run1/ckpt-latest.npz
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map, tree_flatten, tree_unflatten

HIDDEN = 3072          # Mistral5NanoModelGeometry.hiddenSize
DRAFT_DIM = 768        # mtp_linear output [768, 6144]
VOCAB_SHORT = 16_384    # shortlist lm_head rows (rank 0)


# ---------------------------------------------------------------- data

def load_records(paths: list[str]) -> list[dict]:
    """Load JSONL harvest records: {token:int, hidden:[float]*3072, argmax:int}."""
    records: list[dict] = []
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def synthetic_records(n: int, vocab: int = VOCAB_SHORT, seed: int = 0) -> list[dict]:
    """Deterministic synthetic records for smoke testing (NOT for real training).

    Token IDs and argmax labels are drawn from [0, vocab) so they are valid for a
    model trained with --vocab <vocab> (out-of-range IDs produce NaN gradients).
    """
    rng = mx.random.key(seed)
    hid = mx.random.normal(shape=(n, HIDDEN), key=rng) * 0.02
    toks = mx.random.randint(0, vocab, shape=(n,), key=rng)
    # argmax = a deterministic function of the hidden so the task is learnable
    proj = mx.random.normal(shape=(HIDDEN, vocab), key=rng) * 0.01
    argmax = mx.argmax(hid @ proj, axis=1)
    out = []
    hid_list = hid.tolist()
    tok_list = toks.tolist()
    am_list = argmax.tolist()
    for i in range(n):
        out.append({"token": int(tok_list[i]), "hidden": hid_list[i], "argmax": int(am_list[i])})
    return out


def batch_arrays(records: list[dict], idx: list[int]):
    toks = mx.array([records[i]["token"] for i in idx], dtype=mx.int32)
    hid = mx.array([records[i]["hidden"] for i in idx], dtype=mx.float32)
    am = mx.array([records[i]["argmax"] for i in idx], dtype=mx.int32)
    return toks, hid, am


# ---------------------------------------------------------------- model

class DraftHead(nn.Module):
    """Mirrors the production EAGLE-hybrid draft interface (DHT-23 design note §1)."""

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
        emb = self.embedding(toks)                      # [B, H]
        concat = mx.concatenate(
            [self.norm_e(emb), self.norm_h(target_hidden)], axis=-1
        )                                                # [B, 2H]
        d = self.mtp_linear(concat)                      # [B, D]
        d = d + self.expert_block(d)                     # residual, mirrors production
        logits = self.lm_head(d)                         # [B, V]
        return logits, d


# ---------------------------------------------------------------- training

def loss_fn(model: DraftHead, toks, hid, am, lam: float):
    logits, d = model(toks, hid)
    ce = mx.mean(nn.losses.cross_entropy(logits, am))
    # hidden-regression auxiliary: draft hidden should stay close to a projection
    # of the target hidden (feature stabilization, DHT-23 §3)
    mse = mx.mean(mx.square(d - mx.stop_gradient(hid[:, : d.shape[-1]])))
    return ce + lam * mse, ce, mse


def save_checkpoint(path: Path, model, optimizer, step: int, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat_w = tree_flatten(model.parameters())
    flat_o = tree_flatten(optimizer.state)
    arrays = {f"w.{k}": v for k, v in flat_w}
    arrays.update({f"o.{k}": v for k, v in flat_o})
    arrays["step"] = mx.array(step)
    mx.savez(str(path), **arrays)
    path.with_suffix(".config.json").write_text(json.dumps(cfg, indent=2))


def load_checkpoint(path: Path, model, optimizer) -> int:
    ck = mx.load(str(path))
    weights = {k[2:]: v for k, v in ck.items() if k.startswith("w.")}
    opt_state = {k[2:]: v for k, v in ck.items() if k.startswith("o.")}
    model.update(tree_unflatten(list(weights.items())))
    optimizer.state = tree_unflatten(list(opt_state.items()))
    return int(ck["step"].item())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", nargs="*", default=[], help="JSONL harvest shards")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic smoke data")
    ap.add_argument("--synthetic-records", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.1, help="hidden-MSE auxiliary weight")
    ap.add_argument("--vocab", type=int, default=VOCAB_SHORT)
    ap.add_argument("--bf16", action="store_true", help="cast params to bf16 (DHT-02 mitigation)")
    ap.add_argument("--grad-accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--out", required=True, help="output dir for checkpoints + metrics")
    ap.add_argument("--resume", help="checkpoint file to resume from")
    ap.add_argument("--checkpoint-every-min", type=float, default=10.0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        records = synthetic_records(args.synthetic_records, vocab=args.vocab)
    else:
        if not args.data:
            ap.error("need --data shards or --synthetic")
        records = load_records(args.data)
    print(f"loaded {len(records)} records")

    model = DraftHead(vocab=args.vocab)
    if args.bf16:
        model.set_dtype(mx.bfloat16)
    optimizer = optim.Adam(learning_rate=args.lr)

    start_step = 0
    if args.resume:
        start_step = load_checkpoint(Path(args.resume), model, optimizer)
        print(f"resumed from step {start_step}")

    cfg = vars(args)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    def total_loss_fn(m, t, h, a):
        return loss_fn(m, t, h, a, args.lam)[0]

    loss_and_grad = nn.value_and_grad(model, total_loss_fn)

    n = len(records)
    step = start_step
    tok_count = 0
    t0 = time.time()
    last_ckpt = time.time()
    metrics = []

    while step < args.steps:
        # deterministic shuffled batches
        epoch = step * args.batch * args.grad_accum
        idx = [(epoch + i) % n for i in range(args.batch * args.grad_accum)]

        total_loss = 0.0
        for g in range(args.grad_accum):
            chunk = idx[g * args.batch : (g + 1) * args.batch]
            toks, hid, am = batch_arrays(records, chunk)
            loss, grads = loss_and_grad(model, toks, hid, am)
            total_loss += float(loss)
            if g == 0:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
            tok_count += len(chunk)
        accum_grads = tree_map(lambda g: g / args.grad_accum, accum_grads)
        optimizer.update(model, accum_grads)
        mx.eval(model.parameters(), optimizer.state)

        step += 1
        now = time.time()
        if step % 10 == 0 or step == args.steps:
            el = now - t0
            toks_per_s = tok_count / el if el > 0 else 0.0
            m = {
                "step": step,
                "loss": total_loss / args.grad_accum,
                "tokens": tok_count,
                "elapsed_s": round(el, 2),
                "train_tok_s": round(toks_per_s, 1),
                "gpu_active_gib": round(mx.get_active_memory() / 2**30, 3),
                "gpu_cache_gib": round(mx.get_cache_memory() / 2**30, 3),
            }
            metrics.append(m)
            print(json.dumps(m))

        if now - last_ckpt >= args.checkpoint_every_min * 60 or step == args.steps:
            save_checkpoint(out / "ckpt-latest.npz", model, optimizer, step, cfg)
            save_checkpoint(out / f"ckpt-step{step}.npz", model, optimizer, step, cfg)
            last_ckpt = now
            print(f"checkpoint saved at step {step}")

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"done: {step} steps, {tok_count} tokens, metrics -> {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
