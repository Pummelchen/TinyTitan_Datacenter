#!/usr/bin/env python3
"""
V2-M0.1 Real 4-Rank Router Trace & Shortcut Sample Capture Script.

Drives a live `ttdd serve` endpoint started with `TTDD_V2_TRACE_OUT_DIR=<dir>` on rank 0
to accumulate:
  1. >= 4,400 calibration tokens across 4 distinct domains:
       - `swift_cpp`
       - `python_rust`
       - `math_reasoning`
       - `tool_json`
  2. >= 1,100 holdout tokens across unseen holdout prompts (`split = "holdout"`).
  3. Atomic output of:
       - `<trace-dir>/v1_router_trace.json` (`schemaVersion == 2`, `traceQualified == true`)
       - `<trace-dir>/shortcut_samples_f32.bin` (`28 * 256 * 3072 * 4 == 88,080,384` bytes)

Supports both local control-file updates (`--trace-dir` directly accessible on the host running
this script, e.g. `node1`) and remote SSH control-file updates (`--ssh-host node1` when invoked
from a developer workstation targeting `http://100.121.201.101:8089/v1`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

EXPECTED_MOE_BLOCKS = 28
EXPECTED_EXPERTS = 512
EXPECTED_SHORTCUT_BYTES = 28 * 256 * 3072 * 4  # 88,080,384 bytes
MIN_CALIBRATION_TOKENS = 4096
MIN_CALIBRATION_DOMAINS = 4
MIN_HOLDOUT_TOKENS = 1024


def build_domain_prompts() -> Dict[str, List[str]]:
    """
    Returns 4 calibration domain prompt batches and 1 holdout prompt batch.
    Each domain combines substantial multi-paragraph technical context with an explicit
    long-form generation target (`max_tokens >= 900`) so prompt prefill + decode tokens
    comfortably exceed 1,150+ routed tokens per domain (>= 4,600 calibration tokens total)
    and >= 1,150 holdout tokens.
    """
    swift_cpp_prompt = (
        "Compare Swift 6 strict concurrency (`Sendable`, `Mutex`, region-based isolation, "
        "`~Copyable` move-only structs, inline buffers, and Metal `MTLSharedEvent` C interop) "
        "against modern C++23 (`std::atomic_ref`, `std::expected`, `std::mdspan`, cache-line "
        "aligned arenas, lock-free ring buffers, and explicit SIMD intrinsics) across ten "
        "detailed architectural sections:\n"
        "1. Value semantics, ARC vs RAII deterministic destruction, and move-only ownership.\n"
        "2. Compile-time data-race safety vs `std::memory_order` acquire/release fences.\n"
        "3. ABI stability, resilient generics witness tables vs monomorphized C++ templates.\n"
        "4. Zero-copy `UnsafeRawBufferPointer` / `Span` vs `std::span<const std::byte>`.\n"
        "5. Custom arena allocators, `posix_memalign`, `F_NOCACHE` NVMe streaming, and page faults.\n"
        "6. Inline C99 / Objective-C++ bridging headers vs pure C++ translation units.\n"
        "7. GPU command encoding latency, triple-buffered uniform rings, and residency sets.\n"
        "8. Error propagation (`throws(MyError)` typed throws vs `std::expected<T, E>` and `-fno-exceptions`).\n"
        "9. SIMD vectorization (`SIMD8<Float>` vs ARM Neon `float32x4_t` and Apple AMX/Metal SIMD-groups).\n"
        "10. Concrete side-by-side Swift 6 and C++23 code listings for a 64-byte-aligned SPSC ring queue."
    )

    python_rust_prompt = (
        "Design and implement a high-throughput distributed tensor artifact packager in both "
        "Rust (2024 edition) and Python 3.13 (orchestration + Ctypes/NumPy verification). "
        "Provide complete code and deep systems commentary covering:\n"
        "1. Memory-mapped safetensors header parsing with strict bounds checking and SHA-256 verification.\n"
        "2. Grouped symmetric int8 (`Q8_G32`) and 4D vector-quantized (`HOBBIT-2D32`) block codecs.\n"
        "3. Rayon work-stealing thread pools vs Python `concurrent.futures.ProcessPoolExecutor`.\n"
        "4. Zero-copy `bytemuck::Pod` / `#[repr(C, align(64))]` structs in Rust vs `memoryview` & `struct.unpack_from`.\n"
        "5. LBA-sorted `pread` / `pwrite` I/O scheduling and atomic temporary-file `rename` durability.\n"
        "6. Deterministic SplitMix64 reservoir sampling and K-means++ codebook initialization.\n"
        "7. Property-based round-trip SQNR and cosine-similarity regression testing.\n"
        "Include idiomatic, compilable Rust modules and a standalone Python verification harness."
    )

    math_reasoning_prompt = (
        "Derive and prove the following four results in numerical linear algebra, information theory, "
        "and speculative decoding step by step, showing every intermediate equation explicitly:\n"
        "Problem A: Let W in R^{m x n} be decomposed into a rank-r latent bottleneck U V^T plus a "
        "quantized sparse/routed residual. Derive the Frobenius and expected activation-weighted "
        "reconstruction error E_x[||(W - Q(W)) x||_2^2] when x has covariance Sigma_x, and prove "
        "why activation-weighted Hesse-style scaling minimizes output perturbation.\n"
        "Problem B: For k-means vector quantization in R^4 with b = 10 bits (1024 centroids) per 4-vector "
        "and shared E8M0 power-of-two block scale over 32 elements, compute the exact effective bits "
        "per weight including 1-2 FP16 outlier deltas and per-row FP16 gain, and derive the SQNR gain "
        "over scalar 2.5-bit uniform quantization under an isotropic Gaussian source.\n"
        "Problem C: Prove that tree-structured speculative rejection sampling with acceptance probability "
        "min(1, p_target(x) / p_draft(x)) and residual renormalization proportional to max(0, p_target - p_draft) "
        "preserves the exact target distribution p_target(x) at every verified depth d >= 1.\n"
        "Problem D: Derive the expected accepted tokens per verification wave E[A] for a branching tree "
        "with depth 2, root degree k_1 = 2, child degree k_2 = 1, and per-edge acceptance rates alpha_1, alpha_2."
    )

    tool_json_prompt = (
        "You are an autonomous datacenter cluster telemetry and deployment planner. Produce:\n"
        "1. A strict JSON Schema (Draft 2020-12) for a 4-node Thunderbolt-4 ring cluster manifest "
        "containing node hardware descriptors, raw L2 BPF interface MAC tables, Dual-Ring RDMA link "
        "credits, S3-FIFO expert cache watermarks (`pinnedMXFP4`, `pinnedHobbit`, `smallFIFO`, `mainFIFO`, "
        "`ghostFIFO`), and per-slot Continuous-16 KV/GDP state pool leases.\n"
        "2. Four realistic JSON tool-call payloads (`inspect_ring_counters`, `audit_nvme_pread_tail`, "
        "`rebalance_hot96_experts`, and `verify_zero_swap_gate`) with nested numeric arrays, ISO-8601 "
        "timestamps, SHA-256 digests, and fail-closed threshold assertions.\n"
        "3. A deterministic state-machine specification in JSON + TypeScript interfaces for handling "
        "mid-prefill HTTP client disconnects without breaking 4-rank lockstep collective execution."
    )

    return {
        "swift_cpp": [swift_cpp_prompt],
        "python_rust": [python_rust_prompt],
        "math_reasoning": [math_reasoning_prompt],
        "tool_json": [tool_json_prompt],
    }


def build_holdout_prompts() -> List[Tuple[str, str]]:
    """
    Distinct unseen holdout prompts spanning systems debugging, compiler design, and SQL/analytics
    so holdout routing coverage (`>= 1,100` tokens) tests true out-of-sample Zipf hit-rate stability.
    """
    holdout_compiler = (
        "Explain the complete middle-end and back-end compilation pipeline of a MLIR-to-Metal GPU "
        "shader compiler targeting Apple Silicon M2 architectures: SSA dominance frontiers, "
        "affine loop tiling for 8x8 `simdgroup_matrix` multiply-accumulate instructions, threadgroup "
        "shared-memory bank-conflict elimination via +4 half-element row padding, register pressure "
        "spilling thresholds at 32 KiB threadgroup memory, and instruction-level software pipelining."
    )
    holdout_storage = (
        "Write an in-depth technical postmortem and redesign specification for a distributed "
        "log-structured merge-tree (LSM) + SQLite WAL metadata store experiencing tail-latency spikes "
        "under concurrent NVMe `F_NOCACHE` reads: analyze APFS copy-on-write extent fragmentation, "
        "unified buffer cache thrashing, `pread` queue depth saturation, bloom-filter false-positive "
        "cascades, and deterministic compaction pacing."
    )
    return [
        ("holdout_compiler_gpu", holdout_compiler),
        ("holdout_storage_sql", holdout_storage),
    ]


class TraceControlDriver:
    def __init__(self, trace_dir: str, ssh_host: Optional[str] = None) -> None:
        self.trace_dir = trace_dir
        self.ssh_host = ssh_host
        self.flush_seq = int(time.time())
        self.reset_seq = 0

    def _expanded_local_dir(self) -> str:
        return os.path.expanduser(self.trace_dir)

    def write_control(
        self,
        split: str,
        domain: str,
        flush: bool = False,
        reset: bool = False,
    ) -> None:
        payload: Dict[str, Any] = {
            "split": split,
            "domain": domain,
        }
        if flush:
            self.flush_seq += 1
            payload["flushSequence"] = self.flush_seq
        if reset:
            self.reset_seq = int(time.time() * 1000)
            payload["resetSequence"] = self.reset_seq

        encoded = json.dumps(payload, indent=2, sort_keys=True)
        if self.ssh_host:
            remote_cmd = (
                f"mkdir -p {self.trace_dir} && "
                f"cat > {self.trace_dir}/.v2_trace_control.json.tmp && "
                f"mv {self.trace_dir}/.v2_trace_control.json.tmp {self.trace_dir}/v2_trace_control.json"
            )
            subprocess.run(
                ["ssh", self.ssh_host, remote_cmd],
                input=encoded.encode("utf-8"),
                check=True,
            )
        else:
            local_dir = self._expanded_local_dir()
            os.makedirs(local_dir, exist_ok=True)
            tmp_path = os.path.join(local_dir, ".v2_trace_control.json.tmp")
            dst_path = os.path.join(local_dir, "v2_trace_control.json")
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(encoded)
            os.replace(tmp_path, dst_path)

    def read_trace_json(self) -> Dict[str, Any]:
        if self.ssh_host:
            out = subprocess.check_output(
                ["ssh", self.ssh_host, f"cat {self.trace_dir}/v1_router_trace.json"]
            )
            return json.loads(out.decode("utf-8"))
        local_path = os.path.join(self._expanded_local_dir(), "v1_router_trace.json")
        with open(local_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def inspect_shortcut_samples(self) -> Tuple[int, int, float]:
        """Returns `(byte_size, finite_checked_floats, rms_sample)`."""
        if self.ssh_host:
            py_probe = (
                "import math, os, struct, sys; "
                f"p = os.path.expanduser('{self.trace_dir}/shortcut_samples_f32.bin'); "
                "sz = os.path.getsize(p); "
                "f = open(p, 'rb'); "
                "buf = f.read(min(sz, 65536)); "
                "vals = struct.unpack('<' + str(len(buf)//4) + 'f', buf); "
                "fin = sum(1 for v in vals if math.isfinite(v)); "
                "rms = math.sqrt(sum(v*v for v in vals)/max(1, len(vals))); "
                "print(f'{sz} {fin} {rms:.8f}')"
            )
            out = subprocess.check_output(
                ["ssh", self.ssh_host, f"python3 -c \"{py_probe}\""]
            ).decode("utf-8").strip()
            sz_s, fin_s, rms_s = out.split()
            return int(sz_s), int(fin_s), float(rms_s)

        local_path = os.path.join(self._expanded_local_dir(), "shortcut_samples_f32.bin")
        sz = os.path.getsize(local_path)
        with open(local_path, "rb") as fh:
            head = fh.read(min(sz, 65536))
        count = len(head) // 4
        vals = struct.unpack(f"<{count}f", head)
        finite_count = sum(1 for v in vals if math.isfinite(v))
        rms = math.sqrt(sum(v * v for v in vals) / max(1, count))
        return sz, finite_count, rms


def send_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: Optional[str],
    timeout_sec: float,
    seed: int,
) -> Tuple[int, int, str]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "cache_prompt": False,
        "stream": False,
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url=url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    usage = parsed.get("usage") or {}
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    choices = parsed.get("choices") or []
    text = ""
    if choices:
        msg = choices[0].get("message") or {}
        text = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
    return prompt_toks, comp_toks, text


def verify_artifacts(driver: TraceControlDriver) -> None:
    trace = driver.read_trace_json()
    schema_version = trace.get("schemaVersion")
    qualified = bool(trace.get("traceQualified"))
    cal_tokens = int(trace.get("calibrationTokens") or 0)
    hold_tokens = int(trace.get("holdoutTokens") or 0)
    cal_domains = trace.get("calibrationDomainTokens") or {}
    block_indices = trace.get("blockIndices") or []
    ffn_layers = trace.get("ffnLayers") or []
    cal_hits = trace.get("calibrationHits") or []
    hold_hits = trace.get("holdoutHits") or []

    errors: List[str] = []
    if schema_version != 2:
        errors.append(f"schemaVersion={schema_version} (expected 2)")
    if cal_tokens < MIN_CALIBRATION_TOKENS:
        errors.append(f"calibrationTokens={cal_tokens} (< {MIN_CALIBRATION_TOKENS})")
    non_empty_domains = {k: v for k, v in cal_domains.items() if int(v) > 0}
    if len(non_empty_domains) < MIN_CALIBRATION_DOMAINS:
        errors.append(
            f"distinct calibration domains={len(non_empty_domains)} (< {MIN_CALIBRATION_DOMAINS}): {cal_domains}"
        )
    if hold_tokens < MIN_HOLDOUT_TOKENS:
        errors.append(f"holdoutTokens={hold_tokens} (< {MIN_HOLDOUT_TOKENS})")
    if len(block_indices) != EXPECTED_MOE_BLOCKS or len(ffn_layers) != EXPECTED_MOE_BLOCKS:
        errors.append(
            f"blockIndices={len(block_indices)}, ffnLayers={len(ffn_layers)} (expected {EXPECTED_MOE_BLOCKS})"
        )
    if len(cal_hits) != EXPECTED_MOE_BLOCKS or any(len(row) != EXPECTED_EXPERTS for row in cal_hits):
        errors.append("calibrationHits shape mismatch (expected 28 x 512)")
    if len(hold_hits) != EXPECTED_MOE_BLOCKS or any(len(row) != EXPECTED_EXPERTS for row in hold_hits):
        errors.append("holdoutHits shape mismatch (expected 28 x 512)")
    if not qualified:
        errors.append("traceQualified is false")

    sz, finite_checked, rms = driver.inspect_shortcut_samples()
    if sz != EXPECTED_SHORTCUT_BYTES:
        errors.append(
            f"shortcut_samples_f32.bin size={sz} bytes (expected {EXPECTED_SHORTCUT_BYTES})"
        )
    if finite_checked <= 0 or rms <= 0.0 or not math.isfinite(rms):
        errors.append(
            f"shortcut_samples_f32.bin failed finite/non-zero probe (finite={finite_checked}, rms={rms})"
        )

    print(
        json.dumps(
            {
                "schemaVersion": schema_version,
                "traceQualified": qualified,
                "calibrationTokens": cal_tokens,
                "holdoutTokens": hold_tokens,
                "calibrationDomainTokens": non_empty_domains,
                "shortcutSamplesBytes": sz,
                "shortcutHeadRMS": round(rms, 6),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if errors:
        raise RuntimeError("V2-M0.1 trace qualification FAILED:\n  - " + "\n  - ".join(errors))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture real 4-rank V2-M0.1 router trace + 88,080,384-byte shortcut_samples_f32.bin"
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("TTDD_BASE_URL", "http://100.121.201.101:8089/v1"),
        help="OpenAI-compatible /v1 endpoint URL on rank 0",
    )
    parser.add_argument(
        "--model",
        default="mistral-5-nano",
        help="Served model identifier (default: mistral-5-nano)",
    )
    parser.add_argument(
        "--trace-dir",
        default=os.environ.get("TTDD_V2_TRACE_OUT_DIR", "~/Downloads/TTDD/models/mistral5nano-v2"),
        help="Rank-0 TTDD_V2_TRACE_OUT_DIR directory path",
    )
    parser.add_argument(
        "--ssh-host",
        default=None,
        help="Optional SSH host for rank 0 (e.g. 'node1') when running this client remotely",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("TTDD_API_KEY"),
        help="Optional Bearer API key if --require-auth is active",
    )
    parser.add_argument(
        "--calibration-max-tokens",
        type=int,
        default=1024,
        help="Max completion tokens per calibration domain request (default: 1024)",
    )
    parser.add_argument(
        "--holdout-max-tokens",
        type=int,
        default=640,
        help="Max completion tokens per holdout prompt request (default: 640)",
    )
    parser.add_argument(
        "--min-tokens-per-domain",
        type=int,
        default=1120,
        help="Minimum routed tokens required in each of the 4 calibration domains (default: 1120)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-request HTTP timeout in seconds (default: 600)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset any prior accumulated counters in rank 0 before starting capture",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing v1_router_trace.json and shortcut_samples_f32.bin without sending requests",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned domain/holdout schedule and exit without network or disk I/O",
    )
    args = parser.parse_args()

    domain_prompts = build_domain_prompts()
    holdout_prompts = build_holdout_prompts()

    if args.dry_run:
        print(f"[DRY-RUN] Target endpoint : {args.base_url} (model={args.model})")
        print(f"[DRY-RUN] Trace directory : {args.trace_dir} (ssh_host={args.ssh_host})")
        for dom, prompts in domain_prompts.items():
            print(
                f"  - calibration domain={dom}: {len(prompts)} prompt(s), "
                f"target>={args.min_tokens_per_domain} tokens, max_tokens={args.calibration_max_tokens}"
            )
        print(
            f"  - holdout split: {len(holdout_prompts)} prompt(s), "
            f"target>={MIN_HOLDOUT_TOKENS} tokens, max_tokens={args.holdout_max_tokens}"
        )
        return 0

    driver = TraceControlDriver(trace_dir=args.trace_dir, ssh_host=args.ssh_host)
    if args.verify_only:
        verify_artifacts(driver)
        return 0

    seed_counter = 20261229
    first_write = True

    # 1. Four calibration domains (>= 1,120 actual routed tokens each -> >= 4,480 calibration tokens total).
    # Note: `p_toks` includes the cached ~2,048-token system prompt snapshot, so always inspect actual
    # flushed `calibrationDomainTokens[domain]` (resuming seamlessly if prior rounds already accumulated tokens!).
    try:
        initial_trace = driver.read_trace_json() if not args.reset else {}
    except Exception:  # noqa: BLE001
        initial_trace = {}

    for domain, prompts in domain_prompts.items():
        driver.write_control(
            split="calibration",
            domain=domain,
            flush=False,
            reset=(args.reset and first_write),
        )
        first_write = False
        observed_domain_tokens = int(
            ((initial_trace.get("calibrationDomainTokens") or {}).get(domain)) or 0
        )
        round_idx = 1 if observed_domain_tokens > 0 else 0
        if observed_domain_tokens >= args.min_tokens_per_domain:
            print(
                f"[calibration/{domain}] resume_ok routed_actual={observed_domain_tokens} (>= {args.min_tokens_per_domain})"
            )
            continue
        while observed_domain_tokens < args.min_tokens_per_domain:
            base_prompt = prompts[round_idx % len(prompts)]
            prompt = (
                base_prompt
                if round_idx == 0
                else f"{base_prompt}\n\nFollow-up pass {round_idx + 1}: expand concrete edge cases, invariants, and numeric bounds."
            )
            t0 = time.time()
            p_toks, c_toks, _ = send_chat_completion(
                base_url=args.base_url,
                model=args.model,
                prompt=prompt,
                max_tokens=args.calibration_max_tokens,
                api_key=args.api_key,
                timeout_sec=args.timeout,
                seed=seed_counter,
            )
            seed_counter += 1
            round_idx += 1
            driver.write_control(split="calibration", domain=domain, flush=True)
            # Send a 1-token ping so rank 0 immediately executes `pollControlIfNeeded()` and flushes `v1_router_trace.json`
            send_chat_completion(
                base_url=args.base_url,
                model=args.model,
                prompt="ping",
                max_tokens=1,
                api_key=args.api_key,
                timeout_sec=args.timeout,
                seed=seed_counter,
            )
            seed_counter += 1
            time.sleep(0.1)
            try:
                cur_trace = driver.read_trace_json()
                actual_dom = int((cur_trace.get("calibrationDomainTokens") or {}).get(domain) or 0)
            except Exception:  # noqa: BLE001
                actual_dom = 0
            if actual_dom > 0:
                observed_domain_tokens = actual_dom
            else:
                routed_est = max(64, p_toks - 2048) + max(0, c_toks - 1)
                observed_domain_tokens += routed_est
            dt = time.time() - t0
            print(
                f"[calibration/{domain}] round={round_idx} prompt={p_toks} completion={c_toks} "
                f"routed_actual={observed_domain_tokens} elapsed={dt:.2f}s"
            )

    # 2. Holdout split (>= 1,100 actual unseen holdout tokens, factoring out the cached 2,048-tok system prompt)
    observed_holdout_tokens = int(initial_trace.get("holdoutTokens") or 0)
    holdout_round = 1 if observed_holdout_tokens > 0 else 0
    while observed_holdout_tokens < max(1120, MIN_HOLDOUT_TOKENS + 64):
        tag, base_prompt = holdout_prompts[holdout_round % len(holdout_prompts)]
        driver.write_control(split="holdout", domain=tag, flush=False)
        prompt = (
            base_prompt
            if holdout_round < len(holdout_prompts)
            else f"{base_prompt}\n\nAdditional verification scenario #{holdout_round + 1}: analyze failure modes and recovery guarantees."
        )
        t0 = time.time()
        p_toks, c_toks, _ = send_chat_completion(
            base_url=args.base_url,
            model=args.model,
            prompt=prompt,
            max_tokens=args.holdout_max_tokens,
            api_key=args.api_key,
            timeout_sec=args.timeout,
            seed=seed_counter,
        )
        seed_counter += 1
        holdout_round += 1
        driver.write_control(split="holdout", domain=tag, flush=True)
        send_chat_completion(
            base_url=args.base_url,
            model=args.model,
            prompt="ping",
            max_tokens=1,
            api_key=args.api_key,
            timeout_sec=args.timeout,
            seed=seed_counter,
        )
        seed_counter += 1
        time.sleep(0.1)
        try:
            cur_trace = driver.read_trace_json()
            actual_hold = int(cur_trace.get("holdoutTokens") or 0)
        except Exception:  # noqa: BLE001
            actual_hold = 0
        if actual_hold > 0:
            observed_holdout_tokens = actual_hold
        else:
            routed_est = max(64, p_toks - 2048) + max(0, c_toks - 1)
            observed_holdout_tokens += routed_est
        dt = time.time() - t0
        print(
            f"[holdout/{tag}] round={holdout_round} prompt={p_toks} completion={c_toks} "
            f"routed_actual={observed_holdout_tokens} elapsed={dt:.2f}s"
        )

    # Trigger final deterministic flush and send a lightweight 1-token ping if needed so rank 0
    # immediately polls `v2_trace_control.json` even if `generateUnifiedSingle` already flushed.
    driver.write_control(split="holdout", domain="holdout_final", flush=True)
    time.sleep(0.15)
    verify_artifacts(driver)
    print("[OK] V2-M0.1 router trace & shortcut_samples_f32.bin qualified.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP error {exc.code}: {detail}", file=sys.stderr)
        sys.exit(2)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
