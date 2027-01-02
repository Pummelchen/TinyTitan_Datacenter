#!/usr/bin/env python3
"""DHT-07 / BUG-02 — draft-head training loop (MLX, full 262,144-token Tekken vocab).

Trains a speculative draft head on harvested `(tokenID, finalHidden[3072], targetArgmax)`
records — the single-point EAGLE-hybrid capture format defined by DHT-23
(`docs/design/2027-01-02-interface.md`).

BUG-02 Fix (Full-Vocab 262,144 Tekken Default + Frozen/BF16 Trunk Mode):
  Previously `train_head.py` defaulted to `VOCAB_SHORT = 16,384`, forcing 44%–51% of real
  Tekken 262,144-token records to be thrown away (`--max-vocab 16384`).
  In production (`NanoMTPDraftEngine`), the MTP head does NOT own a separate 16K embedding
  or 16K `lm_head`: it uses the full 262,144-row frozen trunk `tok_embeddings.weight` and
  the full 262,144-row frozen trunk `output.weight` (evaluating the top 16K shortlist +
  8,192 active-session tokens first, with automatic fallback to all 262,144 rows!).

  Accordingly:
  1. Default `--vocab` is now `262144` (full Tekken 262K vocabulary -> **0% OOV filtering!**),
     with `--bf16` enabled by default (`--fp32` opt-in) and `--freeze-vocab` supported when
     initializing from extracted trunk `tok_embeddings.weight` + `output.weight` (`--init-trunk`),
     cutting optimizer state on the two `[262144, 3072]` tables to **0 bytes**!
  2. Supports both `--draft-dim 3072` (exact production `mtp_linear [3072, 6144]` -> `lm_head [262144, 3072]`
     shape for direct `mxfp4_repack.py repack-trunk` compatibility!) and `--draft-dim 768`
     (compact standalone bottleneck mode for lightweight smoke runs).

Usage:
  ./.venv/bin/python pipeline/train/train_head.py --synthetic --steps 20 \
      --out reports/smoke_full262k
  ./.venv/bin/python pipeline/train/train_head.py --data reports/dht05/run5/training_full.jsonl \
      --vocab 262144 --draft-dim 3072 --batch 16 --steps 50 --out reports/train_full262k
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten

HIDDEN = 3072          # Mistral5NanoModelGeometry.hiddenSize
VOCAB_FULL = 262_144   # Full Tekken vocabulary (0% OOV loss!)
VOCAB_SHORT = 16_384   # Legacy rank-0 static shortlist size


def load_records(paths: list[str], max_vocab: int) -> tuple[list[dict], int]:
    """Load JSONL harvest records `{token:int, hidden:[float]*3072, argmax:int}`."""
    records: list[dict] = []
    skipped = 0
    for p in paths:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                tok = int(rec["token"])
                am = int(rec["argmax"])
                if not (0 <= tok < max_vocab and 0 <= am < max_vocab):
                    skipped += 1
                    continue
                records.append({"token": tok, "hidden": rec["hidden"], "argmax": am})
    return records, skipped


def synthetic_records(n: int, vocab: int = VOCAB_FULL, seed: int = 0) -> list[dict]:
    """Deterministic synthetic records across full `[0, vocab)` (including IDs > 200,000!)."""
    rng = mx.random.key(seed)
    k1, k2, k3 = mx.random.split(rng, 3)
    hid = mx.random.normal(shape=(n, HIDDEN), key=k1) * 0.02
    toks = mx.random.randint(0, vocab, shape=(n,), key=k2)
    # Sample target argmax across the full `[0, vocab)` range (exercising token IDs up to 262,143!)
    argmax = mx.random.randint(0, vocab, shape=(n,), key=k3)
    hid_list = hid.tolist()
    tok_list = toks.tolist()
    am_list = argmax.tolist()
    return [
        {"token": int(tok_list[i]), "hidden": hid_list[i], "argmax": int(am_list[i])}
        for i in range(n)
    ]


def batch_arrays(records: list[dict], idx: list[int], dtype):
    toks = mx.array([records[i]["token"] for i in idx], dtype=mx.int32)
    hid = mx.array([records[i]["hidden"] for i in idx], dtype=dtype)
    am = mx.array([records[i]["argmax"] for i in idx], dtype=mx.int32)
    return toks, hid, am


class DraftHead(nn.Module):
    """Mirrors the production `NanoMTPDraftEngine` EAGLE-hybrid interface (DHT-23 §1)."""

    def __init__(
        self,
        vocab: int = VOCAB_FULL,
        hidden: int = HIDDEN,
        draft_dim: int = HIDDEN,
    ):
        super().__init__()
        self.vocab = vocab
        self.hidden = hidden
        self.draft_dim = draft_dim
        self.embedding = nn.Embedding(vocab, hidden)
        self.norm_e = nn.RMSNorm(hidden)
        self.norm_h = nn.RMSNorm(hidden)
        self.mtp_linear = nn.Linear(2 * hidden, draft_dim, bias=False)
        self.expert_block = nn.Sequential(
            nn.Linear(draft_dim, draft_dim, bias=False),
            nn.SiLU(),
            nn.Linear(draft_dim, draft_dim, bias=False),
        )
        self.mtp_norm = nn.RMSNorm(draft_dim)
        self.lm_head = nn.Linear(draft_dim, vocab, bias=False)

    def __call__(self, toks: mx.array, target_hidden: mx.array):
        emb = self.embedding(toks)
        concat = mx.concatenate(
            [self.norm_e(emb), self.norm_h(target_hidden)], axis=-1
        )
        d = self.mtp_linear(concat)
        d = self.mtp_norm(d + self.expert_block(d))
        logits = self.lm_head(d)
        return logits, d


def loss_fn(model: DraftHead, toks, hid, am, lam: float):
    logits, d = model(toks, hid)
    # Compute CE in float32 so 262,144-class logsumexp never overflows BF16!
    ce = mx.mean(nn.losses.cross_entropy(logits.astype(mx.float32), am))
    target_slice = mx.stop_gradient(hid[:, : d.shape[-1]]).astype(mx.float32)
    mse = mx.mean(mx.square(d.astype(mx.float32) - target_slice))
    return ce + lam * mse, ce, mse


def save_checkpoint(
    path: Path,
    model: DraftHead,
    optimizer,
    step: int,
    cfg: dict,
    trainable_only: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    params = model.trainable_parameters() if trainable_only else model.parameters()
    flat_w = tree_flatten(params)
    flat_o = tree_flatten(optimizer.state)
    arrays = {f"w.{k}": v for k, v in flat_w}
    arrays.update({f"o.{k}": v for k, v in flat_o})
    arrays["step"] = mx.array(step)
    st_path = path.with_suffix(".safetensors") if path.suffix == ".npz" else path
    mx.save_safetensors(str(st_path), arrays)
    st_path.with_suffix(".config.json").write_text(json.dumps(cfg, indent=2))


def load_checkpoint(path: Path, model: DraftHead, optimizer) -> int:
    resolved = path
    if not resolved.exists() and resolved.suffix == ".npz":
        alt = resolved.with_suffix(".safetensors")
        if alt.exists():
            resolved = alt
    ck = mx.load(str(resolved))
    weights = {k[2:]: v for k, v in ck.items() if k.startswith("w.")}
    opt_state = {k[2:]: v for k, v in ck.items() if k.startswith("o.")}
    if weights:
        model.update(tree_unflatten(list(weights.items())))
    if opt_state:
        optimizer.state = tree_unflatten(list(opt_state.items()))
    return int(ck["step"].item()) if "step" in ck else 0


def load_trunk_init(path: Path, model: DraftHead, dtype) -> None:
    """Initialize `norm_e`, `norm_h`, `mtp_norm`, `mtp_linear`, and optional vocab shards
    from an `mxfp4_repack.py extract-trunk` `.npz` archive."""
    init = mx.load(str(path))
    updates: dict[str, mx.array] = {}
    mapping = {
        "mtp_norm_e.weight": "norm_e.weight",
        "mtp_norm_h.weight": "norm_h.weight",
        "mtp_norm.weight": "mtp_norm.weight",
        "mtp_linear.weight": "mtp_linear.weight",
        "tok_embeddings.weight": "embedding.weight",
        "output.weight": "lm_head.weight",
    }
    flat_cur = dict(tree_flatten(model.parameters()))
    for src_k, dst_k in mapping.items():
        if src_k in init and dst_k in flat_cur:
            arr = init[src_k].astype(dtype)
            if tuple(arr.shape) == tuple(flat_cur[dst_k].shape):
                updates[dst_k] = arr
                print(f"initialized {dst_k} from {src_k} {tuple(arr.shape)}")
    if updates:
        model.update(tree_unflatten(list(updates.items())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", nargs="*", default=[], help="JSONL harvest/training shards")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic smoke data")
    ap.add_argument("--synthetic-records", type=int, default=512)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=0.1, help="hidden-MSE auxiliary weight")
    ap.add_argument(
        "--vocab",
        type=int,
        default=VOCAB_FULL,
        help="vocabulary size (default: 262144 full Tekken vocab -> 0%% OOV filtering!)",
    )
    ap.add_argument(
        "--draft-dim",
        type=int,
        default=768,
        help="draft hidden dim (3072 matches full production mtp_linear/lm_head; 768 compact mode)",
    )
    ap.add_argument("--fp32", action="store_true", help="disable default BF16 parameter storage")
    ap.add_argument(
        "--freeze-vocab",
        action="store_true",
        default=True,
        help="freeze embedding + lm_head (default: True for 0 optimizer RAM & fast checkpoints; pass --train-vocab to unfreeze)",
    )
    ap.add_argument(
        "--train-vocab",
        action="store_true",
        help="unfreeze embedding + lm_head tables during training",
    )
    ap.add_argument("--init-trunk", help="optional trunk init .npz from mxfp4_repack.py extract-trunk")
    ap.add_argument("--grad-accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--out", required=True, help="output dir for checkpoints + metrics")
    ap.add_argument("--resume", help="checkpoint file to resume from")
    ap.add_argument("--checkpoint-every-min", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42, help="deterministic PRNG seed for model init")
    args = ap.parse_args()

    mx.random.seed(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    use_bf16 = not args.fp32
    param_dtype = mx.bfloat16 if use_bf16 else mx.float32

    if args.synthetic:
        records = synthetic_records(args.synthetic_records, vocab=args.vocab)
        skipped_oov = 0
    else:
        if not args.data:
            ap.error("need --data shards or --synthetic")
        records, skipped_oov = load_records(args.data, max_vocab=args.vocab)
        if not records:
            ap.error(f"0 valid records loaded for --vocab {args.vocab}")
    print(f"loaded {len(records)} records (skipped_oov={skipped_oov}, vocab={args.vocab})")

    model = DraftHead(vocab=args.vocab, hidden=HIDDEN, draft_dim=args.draft_dim)
    if use_bf16:
        model.set_dtype(mx.bfloat16)
    if args.init_trunk:
        load_trunk_init(Path(args.init_trunk), model, param_dtype)
    freeze_vocab = args.freeze_vocab and not args.train_vocab
    if freeze_vocab:
        model.embedding.freeze()
        model.lm_head.freeze()
    mx.eval(model.parameters())

    optimizer = optim.Adam(learning_rate=args.lr)

    start_step = 0
    if args.resume:
        start_step = load_checkpoint(Path(args.resume), model, optimizer)
        print(f"resumed from step {start_step}")

    cfg = vars(args)
    cfg["skipped_oov"] = skipped_oov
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
        epoch = step * args.batch * args.grad_accum
        idx = [(epoch + i) % n for i in range(args.batch * args.grad_accum)]

        total_loss = 0.0
        accum_grads = None
        for g in range(args.grad_accum):
            chunk = idx[g * args.batch : (g + 1) * args.batch]
            toks, hid, am = batch_arrays(records, chunk, param_dtype)
            loss, grads = loss_and_grad(model, toks, hid, am)
            loss_val = float(loss)
            if not (loss_val == loss_val):
                raise RuntimeError(f"NaN loss encountered at step {step}")
            total_loss += loss_val
            if accum_grads is None:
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
                "loss": round(total_loss / args.grad_accum, 5),
                "tokens": tok_count,
                "elapsed_s": round(el, 2),
                "train_tok_s": round(toks_per_s, 1),
                "gpu_active_gib": round(mx.get_active_memory() / 2**30, 3),
                "gpu_cache_gib": round(mx.get_cache_memory() / 2**30, 3),
            }
            metrics.append(m)
            print(json.dumps(m))

        if now - last_ckpt >= args.checkpoint_every_min * 60 or step == args.steps:
            save_checkpoint(
                out / "ckpt-latest.safetensors",
                model,
                optimizer,
                step,
                cfg,
                trainable_only=freeze_vocab,
            )
            save_checkpoint(
                out / f"ckpt-step{step}.safetensors",
                model,
                optimizer,
                step,
                cfg,
                trainable_only=freeze_vocab,
            )
            last_ckpt = now
            print(f"checkpoint saved at step {step}")

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"done: {step} steps, {tok_count} tokens, metrics -> {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
