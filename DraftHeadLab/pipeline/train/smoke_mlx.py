#!/usr/bin/env python3
"""DHT-02 smoke test: MLX training feasibility on this MacBook.

Trains a small MLP language-model-shaped network on synthetic data and reports
parameter count, wall time, steps/s, and peak RSS memory. Used to extrapolate
feasibility for the real draft head (wiki: realistic head 100-400M params,
Adam ~14-16 B/param; 1B does NOT fit in 8 GB).

This is a plain MLX script — NOT a TTDD binary — so it may run on the MacBook
(wiki §4). Usage:
    .venv/bin/python pipeline/train/smoke_mlx.py --dim 2048 --vocab 16384 --steps 50
"""
import argparse
import resource
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim


class TinyLM(nn.Module):
    def __init__(self, dim: int, vocab: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)
        self.head = nn.Linear(dim, vocab)

    def __call__(self, x):
        h = nn.gelu(self.fc1(x))
        h = self.fc2(h)
        return self.head(h)


def count_params(model) -> int:
    def walk(m):
        n = 0
        for _, v in m.items():
            if isinstance(v, dict) or hasattr(v, "items"):
                n += walk(v)
            elif isinstance(v, mx.array):
                n += v.size
        return n
    return walk(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    mx.random.seed(42)
    model = TinyLM(args.dim, args.vocab)
    n_params = count_params(model)
    print(f"params: {n_params:,} ({n_params/1e6:.1f}M)")
    print(f"device: {mx.default_device()}")

    opt = optim.Adam(learning_rate=args.lr)

    def loss_fn(model, x, y):
        logits = model(x)
        return mx.mean(nn.losses.cross_entropy(logits, y))

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    # Synthetic data (smoke only — real corpora arrive in Phase 2, wiki DHT-10..14)
    x = mx.random.randint(0, args.vocab, (args.batch, args.seq, args.dim // 64))
    x = mx.random.normal((args.batch, args.seq, args.dim))
    y = mx.random.randint(0, args.vocab, (args.batch, args.seq))

    # Warmup (compile)
    loss, grads = loss_and_grad(model, x, y)
    opt.update(model, grads)
    mx.eval(loss, model.parameters())

    t0 = time.perf_counter()
    peak_active = 0
    for step in range(args.steps):
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads)
        mx.eval(loss, model.parameters())
        peak_active = max(peak_active, mx.get_active_memory())
        if step % 10 == 0:
            print(f"step {step}: loss={float(loss):.4f}")
    dt = time.perf_counter() - t0

    # macOS ru_maxrss is in BYTES and does not track MLX GPU (unified memory)
    # allocations — mx.get_active_memory()/get_cache_memory() are authoritative.
    peak_cache = mx.get_cache_memory()
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tokens = args.steps * args.batch * args.seq
    total_gpu = peak_active + peak_cache
    print(f"\n=== DHT-02 smoke result ===")
    print(f"params:           {n_params:,}")
    print(f"steps:            {args.steps} in {dt:.2f}s ({args.steps/dt:.1f} steps/s)")
    print(f"tokens processed: {tokens:,} ({tokens/dt:,.0f} tok/s train throughput)")
    print(f"peak GPU active:  {peak_active/1024**3:.2f} GiB")
    print(f"peak GPU cache:   {peak_cache/1024**3:.2f} GiB")
    print(f"peak GPU total:   {total_gpu/1024**3:.2f} GiB  ({total_gpu/n_params:.1f} B/param incl. Adam+activations)")
    print(f"process RSS:      {rss_bytes/1024**2:.0f} MiB (CPU side only; not authoritative for MLX)")
    print(f"extrapolation: 400M-param head at same B/param -> {total_gpu/n_params*400e6/1024**3:.1f} GiB peak GPU")


if __name__ == "__main__":
    main()
