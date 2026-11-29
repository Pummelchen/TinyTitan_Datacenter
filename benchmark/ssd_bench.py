#!/usr/bin/env python3
import argparse
import ctypes
import hashlib
import json
import os
import random
import statistics
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

EXPERT_STRIDE = 2_768_896
ALIGNMENT = 16_384
F_NOCACHE = 48
SEED = 0x54544444


def set_nocache(descriptor):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.fcntl(descriptor, F_NOCACHE, 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def create_file(path, size):
    block = bytearray(os.urandom(ALIGNMENT * 256))  # 4 MiB non-compressible block
    with open(path, "xb", buffering=0) as output:
        # Bypass UBC on write so 8 GB nodes do not retain warm pages or trigger reclaim stalls.
        set_nocache(output.fileno())
        full_blocks = size // len(block)
        for i in range(full_blocks):
            block[0] = i & 0xFF
            block[1] = (i >> 8) & 0xFF
            output.write(block)
        rem = size % len(block)
        if rem:
            output.write(block[:rem])
        output.flush()
        os.fsync(output.fileno())
    time.sleep(2.0)  # let NVMe SLC write buffer settle before timed cold reads


def timed_read(descriptor, offset, size):
    start = time.perf_counter_ns()
    data = os.pread(descriptor, size, offset)
    elapsed = time.perf_counter_ns() - start
    if len(data) != size:
        raise OSError(f"short read: {len(data)} of {size}")
    return data[0], elapsed / 1000


def percentile(ordered, fraction):
    return ordered[int(fraction * (len(ordered) - 1))]


def measure(path, record_size, offsets, threads):
    latencies = []
    checksum = 0
    start = time.perf_counter_ns()
    with open(path, "rb", buffering=0) as source:
        set_nocache(source.fileno())
        if threads == 1:
            for offset in offsets:
                value, latency = timed_read(source.fileno(), offset, record_size)
                checksum ^= value
                latencies.append(latency)
        else:
            with ThreadPoolExecutor(max_workers=threads) as executor:
                values = executor.map(
                    lambda offset: timed_read(source.fileno(), offset, record_size), offsets
                )
                for value, latency in values:
                    checksum ^= value
                    latencies.append(latency)
    elapsed = time.perf_counter_ns() - start
    total = record_size * len(offsets)
    ordered = sorted(latencies)
    digest = hashlib.sha256()
    for offset in offsets:
        digest.update(struct.pack("!Q", offset))
    return {
        "record_bytes": record_size,
        "reads": len(offsets),
        "threads": threads,
        "offset_sha256": digest.hexdigest(),
        "elapsed_seconds": elapsed / 1e9,
        "gib_per_second": total / (elapsed / 1e9) / (1 << 30),
        "mean_completion_interval_us": elapsed / len(offsets) / 1000,
        "request_latency_us_median": statistics.median(latencies),
        "request_latency_us_p95": percentile(ordered, 0.95),
        "request_latency_us_p99": percentile(ordered, 0.99),
        "request_latency_us_max": ordered[-1],
        "checksum": checksum,
    }


def main():
    parser = argparse.ArgumentParser(description="Measure aligned SSDAI expert-sized pread throughput")
    parser.add_argument("--path", required=True)
    parser.add_argument("--size-gib", type=float, default=8)
    parser.add_argument("--reads", type=int, default=384)
    parser.add_argument("--threads", default="1,4")
    parser.add_argument("--record-bytes", type=int, default=EXPERT_STRIDE)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    path = Path(args.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = int(args.size_gib * (1 << 30))
    size -= size % args.record_bytes
    thread_counts = [int(value) for value in args.threads.split(",")]
    required = args.reads * len(thread_counts)
    available = size // args.record_bytes
    if available < required:
        raise ValueError("file must contain one distinct record for every read in every arm")
    if path.exists():
        raise FileExistsError(path)
    started = datetime.now(timezone.utc).isoformat()
    results = []
    try:
        create_file(path, size)
        offsets = random.Random(SEED).sample(
            range(0, size - args.record_bytes + 1, args.record_bytes), required
        )
        for arm, threads in enumerate(thread_counts):
            arm_offsets = offsets[arm * args.reads:(arm + 1) * args.reads]
            results.append(measure(path, args.record_bytes, arm_offsets, threads))
        print(json.dumps({
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "path": str(path),
            "file_bytes": size,
            "cache_policy": "F_NOCACHE",
            "alignment_bytes": ALIGNMENT,
            "seed": SEED,
            "offset_policy": "one random sample partitioned into disjoint arms without replacement",
            "results": results,
        }, indent=2))
    finally:
        if not args.keep:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
