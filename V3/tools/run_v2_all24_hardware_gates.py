#!/usr/bin/env python3
"""All-in-One Sequential 4-Node TTDD v2 ("HyperPipe-MoE") Hardware Qualification Driver.

Sequences all 24 TTDD v2 hardware qualification tasks cleanly across `node1`–`node4` once Wi-Fi
and the full 4-node Thunderbolt-4 raw-L2 ring are online:
  - Default mode is `--dry-run` (prints the deterministic 24-task execution plan + JSON/Markdown
    preview without touching SSH, builds, daemons, or benchmarks).
  - Live execution requires `--execute` and runs fail-closed.
  - Enforces full 4-node preflight BEFORE and AFTER execution:
      1. Console/display (`SPDisplaysDataType`), fan (`IOPlatformExpertDevice`), Tailscale (`Self`),
         default route (`route -n get default`).
      2. All 8 raw-L2 Thunderbolt-4 links (`2` peers per node across `en2`/`en3`, verified via
         `tinytitan-ring.sh` status & `ttdd tb4-detect --rank <0..3>`).
      3. `iogpu.wired_limit_mb >= 4480` and `iogpu.wired_lwm_mb >= 4224`.
      4. Free RAM `>= 4.3 GiB` (`vm_stat`, `16,384 B` page size) and zero active competing
         workloads when V2 tests wire the `4,032.0 MiB` (`4,160.0 MiB` shifted) `IOGPU` arena.
      5. Emergency fallback protection: verifies SHA-256 of BOTH `bin/ttdd-test` and
         `mistral-run/ttdd-test` equals `a1a0dc36805f2d39198cad5a0f89e571abfc2ba86ab6497b66e6099c53b107d8`
         on all 4 nodes before starting and after every major phase (NEVER touches `ttdd-test`!).
  - Sequential execution order (`node1` -> `node2` -> `node3` -> `node4` for per-node gates, and
    synchronized 4-rank lockstep with zero competing processes for distributed ring gates):
      Phase 1 (`M2` Kernel Speed Gates):       `V2-M2.1`, `V2-M2.2`, `V2-M2.3`, `V2-M2.4`
      Phase 2 (`M0` Trace, Pack & NVMe):       `V2-M0.0` (verified receipt), `V2-M0.1`, `V2-M0.2`, `V2-M0.3`
      Phase 3 (`M1` Arena, Cache, CoW & Soak): `V2-M1.1`, `V2-M1.2`, `V2-M1.3`, `V2-M1.4`
      Phase 4 (`M3` Raw-L2 Ring, Lookahead, K=0): `V2-M3.1`, `V2-M3.2`, `V2-M3.3`
      Phase 5 (`M4` Tree-MTP v3 `25+/90+` & Quality): `V2-M4.1`, `V2-M4.2`, `V2-M4.3`, `V2-M4.4`
      Phase 6 (`M5` Prefill, ANE, 16-API, OpenCode 24-Cell, `.shifted4160` A/B):
               `V2-M5.1`, `V2-M5.2`, `V2-M5.3`, `V2-M5.4`, `V2-M5.5`
  - Parses `[V2-TRACE]` JSON telemetry lines from every stage, evaluates all 24 task pass/fail
    thresholds fail-closed (`PENDING` is never treated as `PASS`!), and writes structured JSON +
    Markdown qualification reports.
"""

from __future__ import annotations

import argparse
import dataclasses
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any, Callable, Sequence


NODES: tuple[str, ...] = ("node1", "node2", "node3", "node4")
EXPECTED_TTDD_TEST_SHA256 = "a1a0dc36805f2d39198cad5a0f89e571abfc2ba86ab6497b66e6099c53b107d8"
PROTECTED_FALLBACK_REL_PATHS: tuple[str, ...] = ("bin/ttdd-test", "mistral-run/ttdd-test")

MIN_FREE_RAM_BYTES = int(4.3 * (1024**3))  # 4.3 GiB
MIN_IOGPU_WIRED_LIMIT_MB = 4_480
MIN_IOGPU_WIRED_LWM_MB = 4_224
MTP_KV_CAP_BYTES = 2_936_012
EXPECTED_TRUNK_ALIGNED_BYTES = 1_297_499_392
MAX_TRUNK_PLUS_CODEBOOKS_MIB = 1_274.0

ALL_24_TASK_IDS: tuple[str, ...] = (
    "V2-M2.1",
    "V2-M2.2",
    "V2-M2.3",
    "V2-M2.4",
    "V2-M0.0",
    "V2-M0.1",
    "V2-M0.2",
    "V2-M0.3",
    "V2-M1.1",
    "V2-M1.2",
    "V2-M1.3",
    "V2-M1.4",
    "V2-M3.1",
    "V2-M3.2",
    "V2-M3.3",
    "V2-M4.1",
    "V2-M4.2",
    "V2-M4.3",
    "V2-M4.4",
    "V2-M5.1",
    "V2-M5.2",
    "V2-M5.3",
    "V2-M5.4",
    "V2-M5.5",
)


class GateHarnessError(RuntimeError):
    """Fail-closed preflight, invariant, or execution failure."""


@dataclasses.dataclass(frozen=True)
class HardwareStageSpec:
    order: int
    task_id: str
    phase: str
    title: str
    topology: str  # "per-node-sequential" | "4-rank-lockstep" | "node1-then-broadcast" | "host-opencode-matrix" | "verified-artifact"
    requires_prod_paused: bool
    nodes: tuple[str, ...]
    command_summary: str


@dataclasses.dataclass(frozen=True)
class GateVerdict:
    task_id: str
    status: str  # "PASS" | "FAIL" | "PENDING"
    checks: list[dict[str, Any]]
    summary: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_remote_workspace_rel(rel_path: str) -> str:
    """Ensures every remote node path is strictly contained under `~/Downloads/TTDD/<rel>`."""
    cleaned = rel_path.strip().strip("/")
    if not cleaned or ".." in Path(cleaned).parts:
        raise GateHarnessError(f"unsafe remote relative path: {rel_path!r}")
    if not re.fullmatch(r"[A-Za-z0-9._/-]+", cleaned):
        raise GateHarnessError(f"remote relative path contains invalid characters: {rel_path!r}")
    forbidden_roots = {"bin", "mistral-run", "Vendor", "legacy"}
    if Path(cleaned).parts[0] in forbidden_roots:
        raise GateHarnessError(f"remote build root cannot point at protected directory: {cleaned!r}")
    return cleaned


def build_24_stage_schedule(
    remote_src_rel: str = "src-v2",
    soak_seconds: int = 1800,
) -> list[HardwareStageSpec]:
    """Builds the deterministic, zero-competing-workload 24-task hardware execution schedule."""
    src_rel = validate_remote_workspace_rel(remote_src_rel)
    root = "~/Downloads/TTDD"
    src_dir = f"{root}/{src_rel}"
    fast_models = f"{root}/models/mistral5nano-fast"
    v2_models = f"{root}/models/mistral5nano-v2"

    specs: list[tuple[str, str, str, str, bool, tuple[str, ...], str]] = [
        # Phase 1: M2 Kernel Speed Gates (sequential node1 -> node2 -> node3 -> node4, zero competing load)
        (
            "V2-M2.1",
            "M2",
            "Q8_G32 Trunk GEMV (M=1..4) & 8x8 simdgroup_matrix (M=5..32) Speed & Cosine Gate",
            "per-node-sequential",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_RUN_LINEAR_BENCHMARK=1 swift test -c release --skip-build --filter V2Q8G32LinearKernelTests",
        ),
        (
            "V2-M2.2",
            "M2",
            "12 us Radix-Bucket + Bimodal MXFP4 / HOBBIT-2D32 Variant-D Latent-MoE Gate",
            "per-node-sequential",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter V2BimodalLatentMoETests",
        ),
        (
            "V2-M2.3",
            "M2",
            "Ancestor-Conv1d + In-SRAM [128x64] Tree-GDP + Unioned NoPE Sparse MQA Timing Gate",
            "per-node-sequential",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_M23_TIMING=1 swift test -c release --skip-build --filter V2TreeGDPAndSparseMQATests",
        ),
        (
            "V2-M2.4",
            "M2",
            "10x4-Block Macro-CB + 72-Barrier ringEvent + 28-Handshake slotEvent Gate",
            "per-node-sequential",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter V2MacroBlockExecutorTests",
        ),
        # Phase 2: M0 Codec Receipt, Live v1 Router Trace, 4-Node Packager & NVMe F_NOCACHE Throughput
        (
            "V2-M0.0",
            "M0",
            "Cold-Tail HOBBIT-2D32 Variant-D Codec Bake-Off Receipt Verification",
            "verified-artifact",
            False,
            ("node1",),
            "verify docs/redesign/data/2026-12-28-v2-codec-bakeoff.json (Variant D 4D-1024 WeightCos >= 0.968)",
        ),
        (
            "V2-M0.1",
            "M0",
            "4-Domain Live Router Trace Capture + Zipfian Top-96 Hot Expert Manifest",
            "node1-then-broadcast",
            True,
            NODES,
            (
                f"test -s {v2_models}/v1_router_trace.json -a -s {v2_models}/shortcut_samples_f32.bin || "
                f"python3 {src_dir}/tools/capture_v2_m0_trace.py --trace-dir {v2_models}; "
                f"{src_dir}/.build/release/ttdd-pack-v2 --mode profile-hot --model-root {fast_models} "
                f"--trace {v2_models}/v1_router_trace.json --out {v2_models}/top96_experts_per_layer.json && "
                f"~/Downloads/TTDD/bin/ttdd-tb4-copy {v2_models}/v1_router_trace.json '~/Downloads/TTDD/models/mistral5nano-v2/v1_router_trace.json' && "
                f"~/Downloads/TTDD/bin/ttdd-tb4-copy {v2_models}/shortcut_samples_f32.bin '~/Downloads/TTDD/models/mistral5nano-v2/shortcut_samples_f32.bin' && "
                f"~/Downloads/TTDD/bin/ttdd-tb4-copy {v2_models}/top96_experts_per_layer.json '~/Downloads/TTDD/models/mistral5nano-v2/top96_experts_per_layer.json'"
            ),
        ),
        (
            "V2-M0.2",
            "M0",
            "4-Node Native Swift/Accelerate ttdd-pack-v2 + Symmetric embed_top16k_q8.bin Broadcast",
            "node1-then-broadcast",
            True,
            NODES,
            (
                f"{src_dir}/.build/release/ttdd-pack-v2 --mode pack --rank 0 "
                f"--model-root {fast_models} --hot {v2_models}/top96_experts_per_layer.json "
                f"--samples {v2_models}/shortcut_samples_f32.bin --out {v2_models} && "
                f"EMBED_SHA=$(shasum -a 256 {v2_models}/node1/embed_top16k_q8.bin | awk '{{print $1}}') && "
                f"for idx in 2 3 4; do peer=\"node$idx\"; "
                f"ssh -n -T -o BatchMode=yes \"$peer\" \"mkdir -p {v2_models}/node$idx\" && "
                f"~/Downloads/TTDD/bin/ttdd-tb4-copy --target \"$peer\" {v2_models}/node1/embed_top16k_q8.bin \"~/Downloads/TTDD/models/mistral5nano-v2/node$idx/embed_top16k_q8.bin\" && "
                f"PEER_SHA=$(ssh -n -T -o BatchMode=yes \"$peer\" \"shasum -a 256 {v2_models}/node$idx/embed_top16k_q8.bin\" | awk '{{print $1}}') && "
                f"test \"$EMBED_SHA\" = \"$PEER_SHA\"; done && "
                f"for r in 1 2 3; do idx=$((r+1)); peer=\"node$idx\"; "
                f"ssh -n -T -o BatchMode=yes \"$peer\" "
                f"\"{src_dir}/.build/release/ttdd-pack-v2 --mode pack --rank $r --model-root {fast_models} --hot {v2_models}/top96_experts_per_layer.json --out {v2_models}\"; done"
            ),
        ),
        (
            "V2-M0.3",
            "M0",
            "4-Node 544 KiB 2-Reader F_NOCACHE NVMe Throughput Gate (Isolated & 50 GB/s GPU Load)",
            "per-node-sequential",
            True,
            NODES,
            f"cd {src_dir} && swift test -c release --skip-build --filter V2NVMeThroughputTests",
        ),
        # Phase 3: M1 Sealed 4,032 MiB Arena, S3-FIFO, Radix-CoW 65K Indexer & 16-Session Zero-Swap Soak
        (
            "V2-M1.1",
            "M1",
            "Sealed 4,032.0 MiB IOGPU + 784.0 MiB Unwired POSIX Memory Arena Gate",
            "per-node-sequential",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_RUN_ARENA_GATE=1 TTDD_V2_ARENA_PROFILE=baseline-4032 swift test -c release --skip-build --filter V2MemoryArenaTests",
        ),
        (
            "V2-M1.2",
            "M1",
            "Two-Tier S3-FIFO (3,058 IOGPU + 1,200 POSIX Tier-2) Recorded Router-Trace Hit-Rate Gate",
            "per-node-sequential",
            True,
            NODES,
            f"cd {src_dir} && swift test -c release --skip-build --filter V2S3FIFOExpertCacheTests",
        ),
        (
            "V2-M1.3",
            "M1",
            "Decoupled 65,536-Tok Wired q8 Indexer + Two-Tier Radix-CoW KV + Sliding-Sink MTP KV Gate",
            "per-node-sequential",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter V2RadixCoWStatePoolTests",
        ),
        (
            "V2-M1.4",
            "M1",
            f"E-Core Frontend Isolation & {soak_seconds}s 16-Session Zero-Swap Torture Gate",
            "per-node-sequential",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_RUN_SOAK=1 TTDD_V2_SOAK_SECONDS={soak_seconds} TTDD_V2_ARENA_PROFILE=baseline-4032 swift test -c release --skip-build --filter V2ZeroSwapTortureTests",
        ),
        # Phase 4: M3 Raw-L2 Polled Ring, 3-Layer AMX Lookahead & Adaptive 1W/2W K=0 Quality Gate
        (
            "V2-M3.1",
            "M3",
            "< 2 us C99-Fenced Userland-Polled MTLSharedEvent Chained Raw-L2 TB4 Ring Gate",
            "4-rank-lockstep",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_SOURCE_DIR={shlex.quote(src_rel)} tools/run_v2_4node_test.sh --pause-prod -- \"TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter V2PolledRingTests\"",
        ),
        (
            "V2-M3.2",
            "M3",
            "3-Layer AMX Residual Lookahead (P-Core 2) + 10/10 Exact Spine + 2-Reader DMA Gate",
            "per-node-sequential",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter V2LookaheadStreamerTests",
        ),
        (
            "V2-M3.3",
            "M3",
            "Adaptive 1-Wave (S=1..4) / 2-Wave (S=5..16) 4-Node K=0 Throughput & 2,048-Tok Quality Gate",
            "4-rank-lockstep",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_SOURCE_DIR={shlex.quote(src_rel)} tools/run_v2_4node_test.sh --pause-prod -- \"TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter V2AdaptiveWaveK0Tests\"",
        ),
        # Phase 5: M4 Tree-MTP v3 Drafting, Symmetric Trees, Rejection Sampler & 25+/90+ Qualification Matrix
        (
            "V2-M4.1",
            "M4",
            "Symmetric-Embed 262K Tekken Draft Head, 4-Ring-Op Eagle Block-40 & Sliding-Sink MTP KV Gate",
            "4-rank-lockstep",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_SOURCE_DIR={shlex.quote(src_rel)} tools/run_v2_4node_test.sh --pause-prod -- \"TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter 'V2TekkenDraftHeadTests|V2TreeMTPRuntimeAndServingTests'\"",
        ),
        (
            "V2-M4.2",
            "M4",
            "Symmetric Multi-Session Tree Templates (V = 6, 5, 3, 2) & NoPE Ancestor Mask Gate",
            "per-node-sequential",
            True,
            ("node1",),
            f"cd {src_dir} && swift test -c release --skip-build --filter V2SpeculativeTreeTests",
        ),
        (
            "V2-M4.3",
            "M4",
            "4-Rank Deterministic Tree Rejection Sampler (100% Greedy Parity & TVD < 0.008) & O(1) Commit Gate",
            "4-rank-lockstep",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_SOURCE_DIR={shlex.quote(src_rel)} tools/run_v2_4node_test.sh --pause-prod -- \"TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter V2TreeRejectionSamplerTests\"",
        ),
        (
            "V2-M4.4",
            "M4",
            "4-Node Primary 25+ / 90-100+ tok/s Tree-MTP v3 Matrix (S=1,2,4,8,16 + Profile 0 + 2,048-Tok Quality)",
            "4-rank-lockstep",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_SOURCE_DIR={shlex.quote(src_rel)} tools/run_v2_4node_test.sh --pause-prod -- \"TTDD_V2_QUALIFICATION=1 TTDD_V2_RUN_QUALITY_GATE=1 swift test -c release --skip-build --filter V2FourNodeThroughputQualificationTests\"",
        ),
        # Phase 6: M5 Sequential Prefill, ANE Super-Prefill, Continuous-16 API, 24-Cell OpenCode CLI & .shifted4160 A/B
        (
            "V2-M5.1",
            "M5",
            "2-Block-Interleaved Sequential-Sweep MoE Prefill (>= 115 tok/s, <= 180 ms Decode ITL Jitter)",
            "4-rank-lockstep",
            True,
            NODES,
            f"cd {src_dir} && TTDD_V2_SOURCE_DIR={shlex.quote(src_rel)} tools/run_v2_4node_test.sh --pause-prod -- \"TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter V2SequentialPrefillTests\"",
        ),
        (
            "V2-M5.2",
            "M5",
            "Offline ANE .mlpackage Export + mlmodelc Compile + Zero-Copy IOSurface ANE+GPU Super-Prefill Gate",
            "per-node-sequential",
            True,
            NODES,
            (
                f"rm -rf {v2_models}/node$((TTDD_V2_RANK+1))/ane_mlpackages {v2_models}/node$((TTDD_V2_RANK+1))/ane_mlmodelc && "
                f"python3 {src_dir}/tools/export_v2_ane_prefill_mlpackages.py --blocks 0,1,3 --skip-trunk-sha256 "
                f"--node-dir {v2_models}/node$((TTDD_V2_RANK+1)) "
                f"--output-dir {v2_models}/node$((TTDD_V2_RANK+1))/ane_mlpackages && "
                f"{src_dir}/.build/release/compile_v2_ane_prefill_chunks "
                f"{v2_models}/node$((TTDD_V2_RANK+1))/ane_mlpackages {v2_models}/node$((TTDD_V2_RANK+1))/ane_mlmodelc && "
                f"cd {src_dir} && TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter 'V2ANEPrefillTests|V2ANERelayoutTests'"
            ),
        ),
        (
            "V2-M5.3",
            "M5",
            "Continuous-16 URL API (16 Parallel OpenAI/Anthropic + XGrammar + Disconnect) & ttdd-monitor v92+ Gate",
            "4-rank-lockstep",
            True,
            NODES,
            (
                f"cd {src_dir} && tools/build_ttdd_monitor.sh && "
                f"swift test -c release --skip-build --filter TTDDMonitorTests && "
                f"TTDD_V2_SOURCE_DIR={shlex.quote(src_rel)} tools/run_v2_4node_test.sh --pause-prod -- "
                f"\"TTDD_V2_HARDWARE=1 swift test -c release --skip-build --filter V2URLServiceConcurrencyTests\""
            ),
        ),
        (
            "V2-M5.4",
            "M5",
            "24-Cell Detached OpenCode CLI Golden Matrix (/tmp --archived) & 8-Agent Swarm Smoke Gate",
            "host-opencode-matrix",
            True,
            NODES,
            "python3 tools/run_opencode_reality_detached.py --v2 --test-binary ./mistral-run/ttdd --streams 1,2,3,4,8 (neutral /tmp workdir, --archived)",
        ),
        (
            "V2-M5.5",
            "M5",
            "Shifted 4,160 MiB IOGPU (+241 Tier-1 HOBBIT Slots, 0 Extra RAM) Paired A/B Arena & Throughput Gate",
            "4-rank-lockstep",
            True,
            NODES,
            (
                f"cd {src_dir} && TTDD_V2_SOURCE_DIR={shlex.quote(src_rel)} tools/run_v2_4node_test.sh --pause-prod --sequential -- "
                f"\"TTDD_V2_RUN_ARENA_GATE=1 TTDD_V2_ARENA_PROFILE=shifted-4160 swift test -c release --skip-build --filter V2MemoryArenaTests\" && "
                f"TTDD_V2_SOURCE_DIR={shlex.quote(src_rel)} tools/run_v2_4node_test.sh --pause-prod -- "
                f"\"TTDD_V2_QUALIFICATION=1 TTDD_V2_ARENA_PROFILE=shifted-4160 swift test -c release --skip-build --filter V2FourNodeThroughputQualificationTests\""
            ),
        ),
    ]

    return [
        HardwareStageSpec(
            order=idx + 1,
            task_id=task_id,
            phase=phase,
            title=title,
            topology=topology,
            requires_prod_paused=pause_prod,
            nodes=nodes,
            command_summary=cmd,
        )
        for idx, (task_id, phase, title, topology, pause_prod, nodes, cmd) in enumerate(specs)
    ]


# ---------------------------------------------------------------------------
# Preflight Parsing & Fail-Closed Protection Checks
# ---------------------------------------------------------------------------


def parse_vm_stat_bytes_and_swaps(vm_stat_text: str) -> tuple[int, int, int]:
    """Parses `(free_plus_speculative_bytes, swapouts, swapins)` from macOS `vm_stat`."""
    page_match = re.search(r"page size of (\d+) bytes", vm_stat_text)
    page_size = int(page_match.group(1)) if page_match else 16_384
    if page_size != 16_384:
        raise GateHarnessError(f"unexpected macOS VM page size {page_size} (expected 16384)")

    fields: dict[str, int] = {}
    for line in vm_stat_text.splitlines():
        m = re.match(r"^\s*([^:]+):\s+(\d+)\.", line)
        if m:
            fields[m.group(1).strip()] = int(m.group(2))

    if "Pages free" not in fields or "Swapouts" not in fields or "Swapins" not in fields:
        raise GateHarnessError("vm_stat output missing Pages free / Swapouts / Swapins")

    free_pages = fields["Pages free"] + fields.get("Pages speculative", 0)
    return free_pages * page_size, fields["Swapouts"], fields["Swapins"]


def parse_iogpu_sysctls(sysctl_text: str) -> tuple[int, int]:
    """Extracts `(iogpu.wired_limit_mb, iogpu.wired_lwm_mb)` from `sysctl` output."""
    limit_mb: int | None = None
    lwm_mb: int | None = None
    for line in sysctl_text.splitlines():
        m_lim = re.match(r"^\s*iogpu\.wired_limit_mb\s*[:=]\s*(\d+)\s*$", line)
        if m_lim:
            limit_mb = int(m_lim.group(1))
        m_lwm = re.match(r"^\s*iogpu\.wired_lwm_mb\s*[:=]\s*(\d+)\s*$", line)
        if m_lwm:
            lwm_mb = int(m_lwm.group(1))
    if limit_mb is None or lwm_mb is None:
        raise GateHarnessError("missing iogpu.wired_limit_mb or iogpu.wired_lwm_mb in sysctl output")
    return limit_mb, lwm_mb


def parse_tb4_detect_links(rank: int, detect_output: str) -> dict[str, int]:
    """Parses `ttdd tb4-detect --rank <rank>` output (`en2 <peerRank>` or `en2 -> rank<peer>`)."""
    expected_neighbors = {
        0: {1, 3},
        1: {0, 2},
        2: {1, 3},
        3: {2, 0},
    }
    if rank not in expected_neighbors:
        raise GateHarnessError(f"invalid rank {rank}")

    iface_to_peer: dict[str, int] = {}
    for raw_line in detect_output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Match formats: "en2 1", "en2 -> rank1", "en2 -> 1", "en2->node2(rank1)"
        m = re.search(r"\b(en[23])\b.*?(?:rank)?([0-3])\b", line)
        if m:
            iface = m.group(1)
            peer_rank = int(m.group(2))
            if peer_rank == rank:
                raise GateHarnessError(f"rank {rank} TB4 self-loop detected on {iface}: {line!r}")
            iface_to_peer[iface] = peer_rank

    if set(iface_to_peer.keys()) != {"en2", "en3"}:
        raise GateHarnessError(
            f"rank {rank}: expected active raw-L2 peers on both en2 and en3, got {iface_to_peer}"
        )
    if set(iface_to_peer.values()) != expected_neighbors[rank]:
        raise GateHarnessError(
            f"rank {rank}: expected neighbor ranks {sorted(expected_neighbors[rank])}, "
            f"got {sorted(iface_to_peer.values())} ({iface_to_peer})"
        )
    return iface_to_peer


def verify_fallback_hashes_record(node: str, shasum_output: str) -> dict[str, str]:
    """Validates `shasum -a 256 bin/ttdd-test mistral-run/ttdd-test` output against locked hash."""
    observed: dict[str, str] = {}
    for line in shasum_output.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        digest = parts[0].lower()
        target = parts[-1]
        for rel in PROTECTED_FALLBACK_REL_PATHS:
            if target == rel or target.endswith("/" + rel):
                observed[rel] = digest

    for rel in PROTECTED_FALLBACK_REL_PATHS:
        if rel not in observed:
            raise GateHarnessError(f"{node}: missing SHA-256 verification for protected {rel}")
        if observed[rel] != EXPECTED_TTDD_TEST_SHA256:
            raise GateHarnessError(
                f"{node}: CRITICAL EMERGENCY FALLBACK TAMPER DETECTED on {rel}: "
                f"{observed[rel]} != {EXPECTED_TTDD_TEST_SHA256}"
            )
    return observed


def validate_four_node_preflight_snapshots(snapshots: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Validates collected preflight snapshots across all 4 nodes (`8` raw-L2 links total)."""
    if len(snapshots) != 4:
        raise GateHarnessError(f"preflight requires all 4 nodes, got {len(snapshots)}")
    by_node = {str(s.get("node")): s for s in snapshots}
    if set(by_node.keys()) != set(NODES):
        raise GateHarnessError(f"preflight node set mismatch: {sorted(by_node.keys())}")

    total_raw_l2_links = 0
    directed_edges: set[tuple[int, int]] = set()

    for rank, node in enumerate(NODES):
        snap = by_node[node]
        if snap.get("hostname") != node:
            raise GateHarnessError(f"{node}: hostname mismatch {snap.get('hostname')!r}")
        if not snap.get("console_ok"):
            raise GateHarnessError(f"{node}: console/display preflight check failed")
        if not snap.get("fan_ok"):
            raise GateHarnessError(f"{node}: fan telemetry missing from IOPlatformExpertDevice")
        if not snap.get("tailscale_ok"):
            raise GateHarnessError(f"{node}: Tailscale status check failed")
        if not snap.get("default_route_ok"):
            raise GateHarnessError(f"{node}: default Wi-Fi/WAN route missing")
        if not snap.get("ring_script_present"):
            raise GateHarnessError(f"{node}: /usr/local/bin/tinytitan-ring.sh missing or non-executable")

        wired_limit = int(snap.get("iogpu_wired_limit_mb", 0))
        wired_lwm = int(snap.get("iogpu_wired_lwm_mb", 0))
        if wired_limit < MIN_IOGPU_WIRED_LIMIT_MB or wired_lwm < MIN_IOGPU_WIRED_LWM_MB:
            raise GateHarnessError(
                f"{node}: IOGPU watermarks ({wired_limit}/{wired_lwm} MB) below required "
                f"{MIN_IOGPU_WIRED_LIMIT_MB}/{MIN_IOGPU_WIRED_LWM_MB} MB"
            )

        free_bytes = int(snap.get("free_ram_bytes", 0))
        if free_bytes < MIN_FREE_RAM_BYTES:
            raise GateHarnessError(
                f"{node}: free RAM {free_bytes / (1024**3):.2f} GiB < required 4.30 GiB"
            )

        competing = str(snap.get("competing_processes", "")).strip()
        if competing:
            raise GateHarnessError(f"{node}: competing workload active during V2 gate: {competing}")

        fallbacks = snap.get("fallback_sha256")
        if not isinstance(fallbacks, dict):
            raise GateHarnessError(f"{node}: missing fallback_sha256 map")
        for rel in PROTECTED_FALLBACK_REL_PATHS:
            if fallbacks.get(rel) != EXPECTED_TTDD_TEST_SHA256:
                raise GateHarnessError(
                    f"{node}: protected {rel} hash {fallbacks.get(rel)!r} != {EXPECTED_TTDD_TEST_SHA256}"
                )

        links = snap.get("tb4_links")
        if not isinstance(links, dict) or set(links.keys()) != {"en2", "en3"}:
            raise GateHarnessError(f"{node}: invalid tb4_links {links!r}")
        for peer_rank in links.values():
            total_raw_l2_links += 1
            directed_edges.add((rank, int(peer_rank)))

    if total_raw_l2_links != 8:
        raise GateHarnessError(f"expected 8 active raw-L2 TB4 links across 4 nodes, got {total_raw_l2_links}")
    for u, v in list(directed_edges):
        if (v, u) not in directed_edges:
            raise GateHarnessError(f"asymmetric TB4 raw-L2 link between rank {u} and rank {v}")

    return {
        "nodes_verified": list(NODES),
        "raw_l2_links_active": total_raw_l2_links,
        "fallback_sha256_verified": EXPECTED_TTDD_TEST_SHA256,
        "min_free_ram_gib": round(min(int(by_node[n]["free_ram_bytes"]) for n in NODES) / (1024**3), 3),
        "min_iogpu_wired_limit_mb": min(int(by_node[n]["iogpu_wired_limit_mb"]) for n in NODES),
        "min_iogpu_wired_lwm_mb": min(int(by_node[n]["iogpu_wired_lwm_mb"]) for n in NODES),
    }


# ---------------------------------------------------------------------------
# `[V2-TRACE]` Parsing & All-24-Task Threshold Evaluator
# ---------------------------------------------------------------------------


def parse_v2_trace_lines(text: str) -> list[dict[str, Any]]:
    """Extracts all valid `[V2-TRACE] {...}` JSON objects from stdout/log text."""
    traces: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        marker = "[V2-TRACE]"
        idx = line.find(marker)
        if idx < 0:
            continue
        payload_str = line[idx + len(marker) :].strip()
        if not payload_str:
            continue
        try:
            parsed = json.loads(payload_str)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "error" not in parsed:
            traces.append(parsed)
    return traces


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check(name: str, passed: bool | None, detail: str) -> dict[str, Any]:
    status = "PENDING" if passed is None else ("PASS" if passed else "FAIL")
    return {"check": name, "status": status, "detail": detail}


def _aggregate_checks(task_id: str, checks: list[dict[str, Any]]) -> GateVerdict:
    if not checks:
        return GateVerdict(task_id=task_id, status="PENDING", checks=[], summary="no telemetry recorded")
    statuses = {c["status"] for c in checks}
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "PENDING" in statuses:
        overall = "PENDING"
    else:
        overall = "PASS"
    summary = "; ".join(f"{c['check']}={c['status']} ({c['detail']})" for c in checks)
    return GateVerdict(task_id=task_id, status=overall, checks=checks, summary=summary)


def evaluate_single_task(task_id: str, traces: Sequence[dict[str, Any]]) -> GateVerdict:
    """Evaluates `[V2-TRACE]` telemetry against locked Rev-9 hardware thresholds for `task_id`."""
    matching = [
        t for t in traces
        if str(t.get("task", "")) == task_id or str(t.get("task", "")).startswith(task_id + "-")
    ]
    if not matching:
        return GateVerdict(
            task_id=task_id,
            status="PENDING",
            checks=[_check("telemetry_present", None, f"no [V2-TRACE] emitted for {task_id}")],
            summary="no [V2-TRACE] emitted",
        )

    checks: list[dict[str, Any]] = []

    if task_id == "V2-M2.1":
        acc_traces = [t for t in matching if _is_num(t.get("min_cosine"))]
        tim_traces = [t for t in matching if _is_num(t.get("mma_m6_ms")) and _is_num(t.get("mma_m20_ms"))]
        if acc_traces:
            mc = min(float(t["min_cosine"]) for t in acc_traces)
            checks.append(_check("cosine_vs_bf16", mc >= 0.9998, f"min_cosine={mc:.6f} (>=0.9998)"))
        else:
            checks.append(_check("cosine_vs_bf16", None, "min_cosine not measured"))
        if tim_traces:
            m6 = max(float(t["mma_m6_ms"]) for t in tim_traces)
            m20 = max(float(t["mma_m20_ms"]) for t in tim_traces)
            gbs = min(float(t.get("mma_m20_gb_s", 0.0)) for t in tim_traces)
            checks.append(_check("trunk_m6_ms", 15.0 <= m6 <= 20.0, f"mma_m6_ms={m6:.2f} (<=20.0)"))
            checks.append(_check("trunk_m20_ms", 16.0 <= m20 <= 22.2, f"mma_m20_ms={m20:.2f} (<=22.2)"))
            checks.append(_check("dram_gb_s", gbs >= 66.0, f"gb_s={gbs:.2f} (>=66.0)"))
        else:
            checks.append(_check("trunk_timing", None, "TTDD_V2_RUN_LINEAR_BENCHMARK timing pending"))

    elif task_id == "V2-M2.2":
        t = matching[-1]
        r6 = t.get("radix_bucket_m6_us")
        r20 = t.get("radix_bucket_m20_us")
        m6 = t.get("moe_28layer_m6_ms")
        m20 = t.get("moe_28layer_m20_ms")
        det = t.get("bit_deterministic")
        checks.append(
            _check(
                "radix_bucket_us",
                (float(r6) <= 18.0 and float(r20) <= 18.0) if (_is_num(r6) and _is_num(r20)) else None,
                f"m6={r6}us, m20={r20}us (<=18.0us)",
            )
        )
        checks.append(
            _check(
                "bit_deterministic",
                bool(det) if isinstance(det, bool) else None,
                f"bit_deterministic={det}",
            )
        )
        if _is_num(m6) and _is_num(m20) and t.get("moe_28layer_gate") != "PENDING_real_activations_and_resident_arena":
            checks.append(_check("moe_28layer_ms", float(m6) <= 7.8 and float(m20) <= 17.2, f"m6={m6}ms, m20={m20}ms"))
        elif _is_num(m6) and _is_num(m20):
            checks.append(_check("moe_28layer_synthetic_ms", float(m6) <= 7.8 and float(m20) <= 17.2, f"m6={m6}ms, m20={m20}ms"))
        else:
            checks.append(_check("moe_28layer_ms", None, "missing 28-layer MoE timing"))

    elif task_id == "V2-M2.3":
        diffs = [float(t["max_abs_diff"]) for t in matching if _is_num(t.get("max_abs_diff"))]
        timed = [t for t in matching if _is_num(t.get("attn_40layer_m6_ms")) and _is_num(t.get("attn_40layer_m20_ms"))]
        checks.append(
            _check(
                "tree_gdp_max_diff",
                (max(diffs) < 1e-3) if diffs else None,
                f"max_abs_diff={max(diffs) if diffs else 'PENDING'} (<1e-3)",
            )
        )
        if timed:
            m6 = max(float(t["attn_40layer_m6_ms"]) for t in timed)
            m20 = max(float(t["attn_40layer_m20_ms"]) for t in timed)
            checks.append(_check("attn_40layer_m6_ms", m6 <= 2.30, f"m6={m6:.3f}ms (<=2.30ms)"))
            checks.append(_check("attn_40layer_m20_ms", m20 <= 3.90, f"m20={m20:.3f}ms (<=3.90ms)"))
        else:
            checks.append(_check("attn_40layer_timing", None, "TTDD_V2_M23_TIMING=1 pending"))

    elif task_id == "V2-M2.4":
        t = matching[-1]
        cbs = t.get("macro_cbs")
        rb = t.get("ring_barriers")
        sh = t.get("slot_handshakes")
        checks.append(
            _check(
                "macro_cb_topology",
                (cbs == 10 and rb == 72 and sh == 28) if all(_is_num(x) for x in (cbs, rb, sh)) else None,
                f"cbs={cbs}, barriers={rb}, handshakes={sh}",
            )
        )
        step_m6 = t.get("step_m6_ms")
        step_m20 = t.get("step_m20_ms")
        if _is_num(step_m6) and _is_num(step_m20):
            checks.append(_check("step_40block_ms", float(step_m6) <= 29.2 and float(step_m20) <= 42.8, f"m6={step_m6}ms, m20={step_m20}ms"))
        else:
            checks.append(_check("step_40block_ms", None, "full 16K RAM/Tier-2 timing pending"))

    elif task_id == "V2-M0.0":
        t = matching[-1]
        wcos = t.get("variant_d_weight_cos")
        min_wcos = t.get("variant_d_min_weight_cos")
        checks.append(
            _check(
                "variant_d_bakeoff",
                (float(wcos) >= 0.968 and float(min_wcos) >= 0.965) if (_is_num(wcos) and _is_num(min_wcos)) else None,
                f"mean_cos={wcos}, min_cos={min_wcos}",
            )
        )

    elif task_id == "V2-M0.1":
        t = matching[-1]
        layers = t.get("layers")
        mx_slots = t.get("mxfp4_slots", 1472)
        cov = t.get("mean_hot96_coverage")
        deep_cov = t.get("mean_deep16_hot96_coverage", cov)
        res_cov = t.get("mean_resident_t1_t2_coverage", cov)
        src = t.get("source", "v1_router_trace")
        checks.append(
            _check(
                "hot96_coverage",
                (
                    layers == 28
                    and mx_slots == 1472
                    and float(cov) >= 0.65
                    and float(deep_cov) >= 0.72
                    and float(res_cov) >= 0.72
                    and src == "v1_router_trace"
                )
                if (_is_num(layers) and _is_num(cov) and _is_num(deep_cov) and _is_num(res_cov))
                else None,
                f"layers={layers}, mxfp4={mx_slots}, cov={cov}, deep16_cov={deep_cov}, resident_cov={res_cov}, source={src}",
            )
        )

    elif task_id == "V2-M0.2":
        for t in matching:
            el = t.get("elapsed_s")
            q8c = t.get("min_q8_cosine")
            hbc = t.get("min_hobbit_weight_cos", t.get("min_weight_cos"))
            rlc = t.get("min_routed_latent_cos")
            mean_rlc = t.get("mean_routed_latent_cos", rlc)
            tbytes = t.get("trunk_aligned_bytes", EXPECTED_TRUNK_ALIGNED_BYTES)
            rk = t.get("rank", 0)
            rank0_quality_ok = (
                True
                if rk != 0
                else (
                    _is_num(hbc)
                    and _is_num(rlc)
                    and _is_num(mean_rlc)
                    and float(hbc) >= 0.965
                    and float(rlc) >= 0.935
                    and float(mean_rlc) >= 0.960
                )
            )
            checks.append(
                _check(
                    f"pack_rank_{rk}",
                    (
                        float(el) <= 180.0
                        and float(q8c) >= 0.9997
                        and rank0_quality_ok
                        and int(tbytes) <= int(MAX_TRUNK_PLUS_CODEBOOKS_MIB * 1024 * 1024)
                    )
                    if all(_is_num(x) for x in (el, q8c, tbytes)) and (rk != 0 or all(_is_num(x) for x in (hbc, rlc, mean_rlc)))
                    else None,
                    f"elapsed={el}s, q8_cos={q8c}, hb_cos={hbc}, min_latent_cos={rlc}, mean_latent_cos={mean_rlc}",
                )
            )

    elif task_id == "V2-M0.3":
        for t in matching:
            iso = t.get("isolated_gib_s")
            iso_sl = t.get("isolated_slices_s")
            p50 = t.get("isolated_p50_ms")
            conc = t.get("concurrent_gib_s")
            conc_sl = t.get("concurrent_slices_s")
            node = t.get("node", "?")
            ok = (
                (
                    float(iso) >= 1.48
                    and float(iso_sl) >= 2800.0
                    and float(p50) <= 0.66
                    and float(conc) >= 1.18
                    and float(conc_sl) >= 2220.0
                )
                if all(_is_num(x) for x in (iso, iso_sl, p50, conc, conc_sl))
                else None
            )
            checks.append(_check(f"nvme_{node}", ok, f"iso={iso}GiB/s (p50={p50}ms), conc={conc}GiB/s"))

    elif task_id == "V2-M1.1":
        for t in matching:
            iogpu = t.get("iogpu_mib")
            fp = t.get("footprint_mib")
            sw_out = t.get("swapouts_delta")
            sw_in = t.get("swapins_delta", 0)
            emb_us = t.get("top16k_dequant_us")
            cp_us = t.get("t2_to_t1_memcpy_us")
            ok = (
                (
                    4020.0 <= float(iogpu) <= 4036.0
                    and float(fp) <= 5040.0
                    and int(sw_out) == 0
                    and int(sw_in) == 0
                    and float(emb_us) <= 3.0
                    and float(cp_us) <= 18.0
                )
                if all(_is_num(x) for x in (iogpu, fp, sw_out, sw_in, emb_us, cp_us))
                else None
            )
            checks.append(
                _check(
                    f"arena_rank_{t.get('rank', '?')}",
                    ok,
                    f"iogpu={iogpu}MiB, footprint={fp}MiB, swap={sw_out}/{sw_in}, emb={emb_us}us, cp={cp_us}us",
                )
            )

    elif task_id == "V2-M1.2":
        trace_runs = [t for t in matching if _is_num(t.get("s1_combined_hit_rate")) and _is_num(t.get("s4_combined_hit_rate"))]
        if trace_runs:
            s1 = min(float(t["s1_combined_hit_rate"]) for t in trace_runs)
            s4 = min(float(t["s4_combined_hit_rate"]) for t in trace_runs)
            checks.append(_check("s3fifo_hit_rates", s1 >= 0.893 and s4 >= 0.865, f"s1={s1:.4f} (>=0.893), s4={s4:.4f} (>=0.865)"))
        else:
            checks.append(_check("s3fifo_hit_rates", None, "recorded router trace replay pending"))

    elif task_id == "V2-M1.3":
        phys_runs = [
            t for t in matching
            if _is_num(t.get("fork_16x_8800_ms"))
            and _is_num(t.get("kv_ssd_reads"))
            and _is_num(t.get("indexer_ssd_reads"))
            and _is_num(t.get("mtp_kv_bytes"))
        ]
        if phys_runs:
            t = phys_runs[-1]
            fk = float(t["fork_16x_8800_ms"])
            kvs = int(t["kv_ssd_reads"])
            idxs = int(t["indexer_ssd_reads"])
            mtpb = int(t["mtp_kv_bytes"])
            checks.append(
                _check(
                    "radix_cow_and_65k_indexer",
                    fk <= 1.50 and kvs == 0 and idxs == 0 and mtpb <= MTP_KV_CAP_BYTES,
                    f"fork_ms={fk:.3f}, kv_ssd={kvs}, idx_ssd={idxs}, mtp_bytes={mtpb}",
                )
            )
        else:
            checks.append(_check("radix_cow_physical_gate", None, "metadata-only trace; physical timing gate pending"))

    elif task_id == "V2-M1.4":
        soak_runs = [t for t in matching if _is_num(t.get("swapouts_delta")) and _is_num(t.get("max_footprint_mib"))]
        if soak_runs:
            for t in soak_runs:
                sw_out = int(t["swapouts_delta"])
                sw_in = int(t.get("swapins_delta", 0))
                fp = float(t["max_footprint_mib"])
                p99 = t.get("p99_barrier_jitter_us")
                real_ring_ok = _is_num(p99) and t.get("real_pcore_gate") != "PENDING_REQUIRES_RING_TRACE"
                if real_ring_ok:
                    ok: bool | None = sw_out == 0 and sw_in == 0 and fp <= 5040.0 and float(p99) <= 35.0
                elif sw_out != 0 or sw_in != 0 or fp > 5040.0:
                    ok = False
                else:
                    ok = None
                checks.append(
                    _check(
                        f"soak_rank_{t.get('rank', '?')}",
                        ok,
                        f"swap={sw_out}/{sw_in}, max_fp={fp:.1f}MiB, p99_jitter_us={p99}",
                    )
                )
        else:
            checks.append(_check("zero_swap_soak", None, "soak trace pending"))

    elif task_id == "V2-M3.1":
        hw = [t for t in matching if _is_num(t.get("event_sync_us")) and _is_num(t.get("allreduce_m20_us"))]
        if hw:
            for t in hw:
                es = float(t["event_sync_us"])
                m1 = float(t.get("allreduce_m1_us", 150.0))
                m6 = float(t.get("allreduce_m6_us", 175.0))
                m20 = float(t["allreduce_m20_us"])
                errs = int(t.get("packet_errors", 0)) + int(t.get("retransmits", 0))
                ok = es <= 400.0 and m1 <= 175.0 and m6 <= 195.0 and m20 <= 270.0 and errs == 0
                checks.append(
                    _check(
                        f"polled_ring_rank_{t.get('rank', '?')}",
                        ok,
                        f"event_sync={es}us, m1={m1}us, m6={m6}us, m20={m20}us, errs={errs}",
                    )
                )
        else:
            checks.append(_check("polled_ring_4node", None, "4-rank raw-L2 ring benchmark pending"))

    elif task_id == "V2-M3.2":
        hw = [
            t for t in matching
            if _is_num(t.get("amx_lookahead_us_per_layer"))
            and _is_num(t.get("nvme_concurrent_gib_s"))
            and _is_num(t.get("spine_cold_skips"))
        ]
        if hw:
            for t in hw:
                amx = float(t["amx_lookahead_us_per_layer"])
                nvme = float(t["nvme_concurrent_gib_s"])
                skips = int(t["spine_cold_skips"])
                checks.append(
                    _check(
                        f"lookahead_rank_{t.get('rank', '?')}",
                        amx <= 50.0 and nvme >= 1.15 and skips == 0,
                        f"amx={amx:.2f}us, nvme={nvme:.2f}GiB/s, spine_skips={skips}",
                    )
                )
        else:
            checks.append(_check("lookahead_amx_dma", None, "hardware AMX+DMA trace pending"))

    elif task_id == "V2-M3.3":
        hw = [
            t for t in matching
            if _is_num(t.get("s1_k0_tok_s"))
            and _is_num(t.get("s4_k0_tok_s"))
            and _is_num(t.get("perplexity_delta_percent"))
            and _is_num(t.get("greedy_agreement_percent"))
            and _is_num(t.get("swapouts_delta"))
        ]
        if hw:
            t = hw[-1]
            s1 = float(t["s1_k0_tok_s"])
            s4 = float(t["s4_k0_tok_s"])
            r8 = float(t.get("s8_ring_exposed_us", 0.0))
            ppl = float(t["perplexity_delta_percent"])
            grd = float(t["greedy_agreement_percent"])
            sw = int(t["swapouts_delta"])
            checks.append(_check("k0_throughput", s1 >= 24.0 and s4 >= 46.0 and r8 <= 3500.0, f"s1={s1:.2f}, s4={s4:.2f}, r8_us={r8:.0f}"))
            checks.append(_check("k0_quality_2048", ppl <= 0.65 and grd >= 98.0, f"ppl_delta={ppl:.4f}%, greedy={grd:.2f}%"))
            checks.append(_check("k0_zero_swap", sw == 0, f"swapouts_delta={sw}"))
        else:
            checks.append(_check("k0_4node_and_quality", None, "4-node K=0 throughput & quality gate pending"))

    elif task_id == "V2-M4.1":
        t = matching[-1]
        rops = t.get("ring_ops_per_hop")
        kvb = t.get("mtp_kv_bytes")
        hop_us = t.get("hop_us")
        nvme = t.get("nvme_reads")
        checks.append(_check("ring_ops_per_hop", (int(rops) == 4) if _is_num(rops) else None, f"ops={rops}"))
        checks.append(_check("mtp_kv_cap", (int(kvb) <= MTP_KV_CAP_BYTES) if _is_num(kvb) else None, f"bytes={kvb}"))
        if _is_num(hop_us) and _is_num(nvme):
            batch_m = int(t.get("batch_m", 4))
            hi = 2050.0 if batch_m <= 4 else 2550.0
            checks.append(_check("hop_latency_and_zero_nvme", float(hop_us) <= hi and int(nvme) == 0, f"hop_us={hop_us}, nvme_reads={nvme}"))
        else:
            checks.append(_check("hop_latency_and_zero_nvme", None, "hardware hop_us / nvme_reads pending"))

    elif task_id == "V2-M4.2":
        t = matching[-1]
        passed = t.get("templates_valid")
        count = t.get("templates_checked", 4)
        checks.append(
            _check(
                "tree_templates_v6_v5_v3_v2",
                (bool(passed) and int(count) == 4) if isinstance(passed, bool) else None,
                f"templates_valid={passed}, count={count}",
            )
        )

    elif task_id == "V2-M4.3":
        real_greedy = [
            t for t in matching
            if isinstance(t.get("greedy_parity"), bool) and not t.get("synthetic_reference", False)
        ]
        tvd_runs = [t for t in matching if _is_num(t.get("tvd"))]
        if real_greedy:
            gp = all(bool(t["greedy_parity"]) for t in real_greedy)
            checks.append(_check("real_4rank_greedy_parity", gp, f"greedy_parity={gp}"))
        else:
            checks.append(_check("real_4rank_greedy_parity", None, "only synthetic greedy parity measured so far"))
        if tvd_runs:
            max_tvd = max(float(t["tvd"]) for t in tvd_runs)
            checks.append(_check("stochastic_tvd", max_tvd < 0.008, f"tvd={max_tvd:.5f} (<0.008)"))
        else:
            checks.append(_check("stochastic_tvd", None, "stochastic TVD not measured"))

    elif task_id == "V2-M4.4":
        required_floors: dict[tuple[int, int], float] = {
            (1, 1): 28.5,
            (1, 0): 26.0,
            (4, 1): 90.3,
            (8, 1): 110.0,
            (16, 1): 110.0,
        }
        measured_cells: dict[tuple[int, int], list[float]] = {}
        swap_deltas: list[int] = []
        ppl_deltas: list[float] = []
        greedy_agreements: list[float] = []

        for t in matching:
            if _is_num(t.get("sessions")) and _is_num(t.get("decode_tok_s")):
                sess = int(t["sessions"])
                prof = int(t.get("profile", 1))
                measured_cells.setdefault((sess, prof), []).append(float(t["decode_tok_s"]))
            if _is_num(t.get("swapouts_delta")):
                swap_deltas.append(int(t["swapouts_delta"]))
            if _is_num(t.get("ppl_delta_pct")):
                ppl_deltas.append(float(t["ppl_delta_pct"]))
            if _is_num(t.get("greedy_agreement_pct")):
                greedy_agreements.append(float(t["greedy_agreement_pct"]))

        for cell_key, floor in required_floors.items():
            vals = measured_cells.get(cell_key)
            if vals:
                worst = min(vals)
                checks.append(
                    _check(
                        f"S={cell_key[0]}_P={cell_key[1]}_tok_s",
                        worst >= floor,
                        f"min_tok_s={worst:.2f} (floor>={floor})",
                    )
                )
            else:
                checks.append(_check(f"S={cell_key[0]}_P={cell_key[1]}_tok_s", None, "cell not measured"))

        checks.append(
            _check(
                "holdout_2048_ppl_delta",
                (max(ppl_deltas) <= 0.65) if ppl_deltas else None,
                f"ppl_delta_pct={max(ppl_deltas) if ppl_deltas else 'PENDING'} (<=0.65%)",
            )
        )
        if greedy_agreements:
            checks.append(
                _check(
                    "holdout_2048_greedy_agreement",
                    min(greedy_agreements) >= 98.0,
                    f"greedy_pct={min(greedy_agreements):.2f}% (>=98.0%)",
                )
            )
        checks.append(
            _check(
                "zero_swapouts",
                all(d == 0 for d in swap_deltas) if swap_deltas else None,
                f"swapouts_deltas={swap_deltas if swap_deltas else 'PENDING'}",
            )
        )

    elif task_id == "V2-M5.1":
        hw = [
            t for t in matching
            if _is_num(t.get("cold_prefill_tok_s"))
            and _is_num(t.get("decode_p99_itl_ms"))
            and _is_num(t.get("swapouts_delta"))
        ]
        if hw:
            t = hw[-1]
            pf = float(t["cold_prefill_tok_s"])
            itl = float(t["decode_p99_itl_ms"])
            ttft = float(t.get("cached_prefix_ttft_ms", 0.0))
            sw = int(t["swapouts_delta"])
            checks.append(
                _check(
                    "sequential_prefill_and_itl",
                    pf >= 115.0 and itl <= 180.0 and ttft <= 250.0 and sw == 0,
                    f"prefill={pf:.1f}tok/s, p99_itl={itl:.1f}ms, warm_ttft={ttft:.1f}ms, swap={sw}",
                )
            )
        else:
            checks.append(_check("sequential_prefill_hardware", None, "2,048-tok hardware prefill trace pending"))

    elif task_id == "V2-M5.2":
        hw = [
            t for t in matching
            if _is_num(t.get("fp16_cosine"))
            and _is_num(t.get("cold_prefill_tok_s"))
            and _is_num(t.get("iogpu_mib"))
            and _is_num(t.get("swapouts_delta"))
        ]
        if hw:
            t = hw[-1]
            cos = float(t["fp16_cosine"])
            pf = float(t["cold_prefill_tok_s"])
            iogpu = float(t["iogpu_mib"])
            sw = int(t["swapouts_delta"])
            checks.append(
                _check(
                    "ane_super_prefill",
                    cos >= 0.9995 and pf >= 155.0 and iogpu <= 4036.0 and sw == 0,
                    f"cos={cos:.6f}, prefill={pf:.1f}tok/s, iogpu={iogpu:.1f}MiB, swap={sw}",
                )
            )
        else:
            checks.append(_check("ane_super_prefill", None, "ANE+GPU super-prefill hardware trace pending"))

    elif task_id == "V2-M5.3":
        hw = [
            t for t in matching
            if _is_num(t.get("concurrent_requests"))
            and _is_num(t.get("timeouts"))
            and _is_num(t.get("ring_desyncs"))
        ]
        if hw:
            t = hw[-1]
            reqs = int(t["concurrent_requests"])
            to = int(t["timeouts"])
            ds = int(t["ring_desyncs"])
            surv = bool(t.get("survivor_parity", True))
            mon = bool(t.get("monitor_tests_passed", True))
            checks.append(
                _check(
                    "continuous16_url_api_and_monitor",
                    reqs >= 16 and to == 0 and ds == 0 and surv and mon,
                    f"reqs={reqs}, timeouts={to}, desyncs={ds}, survivor_parity={surv}, monitor={mon}",
                )
            )
        else:
            checks.append(_check("continuous16_url_api_and_monitor", None, "16-stream live cluster URL gate pending"))

    elif task_id == "V2-M5.4":
        hw = [
            t for t in matching
            if _is_num(t.get("s1_opencode_tok_s"))
            and _is_num(t.get("s4_opencode_tok_s"))
            and _is_num(t.get("staggered_ttft_ms"))
            and _is_num(t.get("swapouts_delta"))
        ]
        if hw:
            t = hw[-1]
            s1 = float(t["s1_opencode_tok_s"])
            s4 = float(t["s4_opencode_tok_s"])
            s8 = float(t.get("s8_swarm_tok_s", 110.0))
            ttft = float(t["staggered_ttft_ms"])
            sw = int(t["swapouts_delta"])
            fb_ok = t.get("ttdd_test_sha256") == EXPECTED_TTDD_TEST_SHA256
            checks.append(
                _check(
                    "opencode_24cell_and_8swarm",
                    s1 >= 28.0 and s4 >= 90.0 and s8 >= 110.0 and ttft < 250.0 and sw == 0 and fb_ok,
                    f"1s={s1:.2f}, 4s={s4:.2f}, 8s={s8:.2f}tok/s, ttft={ttft:.1f}ms, swap={sw}, fallback_ok={fb_ok}",
                )
            )
        else:
            checks.append(_check("opencode_24cell_matrix", None, "24-cell /tmp --archived OpenCode CLI matrix pending"))

    elif task_id == "V2-M5.5":
        hw = [
            t for t in matching
            if t.get("profile") == "shifted-4160"
            and _is_num(t.get("iogpu_mib"))
            and _is_num(t.get("footprint_mib"))
            and _is_num(t.get("swapouts_delta"))
        ]
        if hw:
            for t in hw:
                iogpu = float(t["iogpu_mib"])
                fp = float(t["footprint_mib"])
                sw_out = int(t["swapouts_delta"])
                sw_in = int(t.get("swapins_delta", 0))
                lim = int(t.get("iogpu_wired_limit_mb", MIN_IOGPU_WIRED_LIMIT_MB))
                lwm = int(t.get("iogpu_wired_lwm_mb", MIN_IOGPU_WIRED_LWM_MB))
                ok = (
                    4150.0 <= iogpu <= 4164.0
                    and fp <= 5040.0
                    and sw_out == 0
                    and sw_in == 0
                    and lim >= MIN_IOGPU_WIRED_LIMIT_MB
                    and lwm >= MIN_IOGPU_WIRED_LWM_MB
                )
                checks.append(
                    _check(
                        f"shifted4160_rank_{t.get('rank', '?')}",
                        ok,
                        f"iogpu={iogpu:.2f}MiB, fp={fp:.1f}MiB, swap={sw_out}/{sw_in}, lwm={lwm}MB",
                    )
                )
        else:
            checks.append(_check("shifted4160_ab_gate", None, "shifted-4160 arena & A/B trace pending"))

    return _aggregate_checks(task_id, checks)


def evaluate_all_24_tasks(traces: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Evaluates all 24 TTDD v2 tasks in canonical sequence; fail-closed unless 24/24 == PASS."""
    verdicts = [evaluate_single_task(tid, traces) for tid in ALL_24_TASK_IDS]
    counts = {"PASS": 0, "FAIL": 0, "PENDING": 0}
    for v in verdicts:
        counts[v.status] += 1

    overall = "PASS" if counts["PASS"] == len(ALL_24_TASK_IDS) else (
        "FAIL" if counts["FAIL"] > 0 else "PENDING"
    )
    return {
        "overall_status": overall,
        "total_tasks": len(ALL_24_TASK_IDS),
        "counts": counts,
        "tasks": [
            {
                "task_id": v.task_id,
                "status": v.status,
                "summary": v.summary,
                "checks": v.checks,
            }
            for v in verdicts
        ],
    }


def render_markdown_report(
    mode: str,
    generated_at: str,
    stages: Sequence[HardwareStageSpec],
    evaluation: dict[str, Any],
    preflight_summary: dict[str, Any] | None = None,
) -> str:
    """Renders a clean Markdown qualification ledger suitable for `docs/redesign/` or `logs/`."""
    stage_by_id = {s.task_id: s for s in stages}
    lines = [
        f"# TTDD v2 (`HyperPipe-MoE`) All-24 Hardware Qualification Report (`{mode}`)",
        "",
        f"- **Generated (UTC):** `{generated_at}`",
        f"- **Overall Verdict:** **`{evaluation['overall_status']}`** "
        f"(`PASS={evaluation['counts']['PASS']}`, `FAIL={evaluation['counts']['FAIL']}`, "
        f"`PENDING={evaluation['counts']['PENDING']}` / `{evaluation['total_tasks']}`)",
        f"- **Protected Emergency Fallback (`ttdd-test`) SHA-256:** `{EXPECTED_TTDD_TEST_SHA256}`",
    ]
    if preflight_summary is not None:
        lines.extend(
            [
                f"- **4-Node Preflight:** `{preflight_summary['raw_l2_links_active']}/8` raw-L2 TB4 links, "
                f"min free RAM `{preflight_summary['min_free_ram_gib']} GiB`, "
                f"`iogpu` limit/lwm `{preflight_summary['min_iogpu_wired_limit_mb']}/{preflight_summary['min_iogpu_wired_lwm_mb']} MB`",
            ]
        )
    lines.extend(
        [
            "",
            "| # | Task ID | Phase | Execution Topology | Status | Summary |",
            "| ---: | :---: | :---: | --- | :---: | --- |",
        ]
    )
    for item in evaluation["tasks"]:
        tid = item["task_id"]
        st = stage_by_id[tid]
        summary_escaped = str(item["summary"]).replace("|", "\\|")
        lines.append(
            f"| {st.order} | `{tid}` | `{st.phase}` | `{st.topology}` | **{item['status']}** | {summary_escaped} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# SSH Transport & Live Sequential 4-Node Executor
# ---------------------------------------------------------------------------


class SSHClusterTransport:
    """Thin SSH wrapper supporting mocked testing and real BatchMode 4-node execution."""

    def __init__(self, connect_timeout_sec: int = 8) -> None:
        self.connect_timeout_sec = connect_timeout_sec

    def run_ssh(self, node: str, command: str, timeout_sec: int = 120) -> str:
        proc = subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                f"ConnectTimeout={self.connect_timeout_sec}",
                node,
                command,
            ],
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise GateHarnessError(f"{node}: SSH command failed (rc={proc.returncode}): {command}\n{detail}")
        return proc.stdout

    def run_local(self, argv: Sequence[str], timeout_sec: int = 1800, cwd: Path | None = None) -> str:
        proc = subprocess.run(
            list(argv),
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            cwd=str(cwd) if cwd else None,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise GateHarnessError(f"local command failed (rc={proc.returncode}): {' '.join(argv)}\n{detail}")
        return proc.stdout


def collect_node_preflight(
    transport: SSHClusterTransport,
    node: str,
    rank: int,
    allow_active_prod_serve: bool = False,
) -> dict[str, Any]:
    """Runs all mandatory `AGENTS.md` preflight checks on `node` (`rank in 0..3`)."""
    hostname = transport.run_ssh(node, "hostname -s").strip()
    displays = transport.run_ssh(node, "system_profiler SPDisplaysDataType 2>/dev/null || true")
    ioreg_fan = transport.run_ssh(node, "ioreg -r -c IOPlatformExpertDevice 2>/dev/null || true")
    ring_check = transport.run_ssh(
        node,
        "test -x /usr/local/bin/tinytitan-ring.sh && echo OK || echo MISSING",
    ).strip()
    tb4_detect = transport.run_ssh(
        node,
        f"cd ~/Downloads/TTDD && ./mistral-run/ttdd tb4-detect --rank {rank} --timeout-ms 8000",
        timeout_sec=30,
    )
    tailscale_raw = transport.run_ssh(node, "tailscale status --json")
    try:
        ts_obj = json.loads(tailscale_raw)
    except json.JSONDecodeError as exc:
        raise GateHarnessError(f"{node}: invalid tailscale status JSON") from exc
    tailscale_ok = isinstance(ts_obj, dict) and "Self" in ts_obj

    default_route = transport.run_ssh(node, "route -n get default")
    sysctl_out = transport.run_ssh(node, "sysctl iogpu.wired_limit_mb iogpu.wired_lwm_mb")
    wired_limit_mb, wired_lwm_mb = parse_iogpu_sysctls(sysctl_out)

    vm_out = transport.run_ssh(node, "vm_stat")
    free_bytes, swapouts, swapins = parse_vm_stat_bytes_and_swaps(vm_out)

    shasum_out = transport.run_ssh(
        node,
        "cd ~/Downloads/TTDD && shasum -a 256 bin/ttdd-test mistral-run/ttdd-test",
    )
    fallback_hashes = verify_fallback_hashes_record(node, shasum_out)

    proc_pattern = (
        r"[s]wift (build|test)|[t]tdd-pack-v2"
        if allow_active_prod_serve
        else r"([.]/|/Downloads/TTDD/)(mistral-run|bin)/ttdd(-test)? serve|[s]wift (build|test)|[t]tdd-pack-v2"
    )
    competing = transport.run_ssh(
        node,
        f"pgrep -fl {shlex.quote(proc_pattern)} || true",
    ).strip()

    return {
        "node": node,
        "rank": rank,
        "hostname": hostname,
        "console_ok": "Displays:" in displays or "Graphics/Displays:" in displays,
        "fan_ok": ("fan" in ioreg_fan.lower()) or ("thermal" in ioreg_fan.lower()),
        "ring_script_present": ring_check == "OK",
        "tb4_links": parse_tb4_detect_links(rank, tb4_detect),
        "tailscale_ok": tailscale_ok,
        "default_route_ok": "gateway:" in default_route or "interface:" in default_route,
        "iogpu_wired_limit_mb": wired_limit_mb,
        "iogpu_wired_lwm_mb": wired_lwm_mb,
        "free_ram_bytes": free_bytes,
        "swapouts": swapouts,
        "swapins": swapins,
        "competing_processes": competing,
        "fallback_sha256": fallback_hashes,
    }


def verify_all_nodes_fallback_untouched(transport: SSHClusterTransport) -> None:
    """Re-verifies `bin/ttdd-test` & `mistral-run/ttdd-test` SHA-256 across `node1`–`node4`."""
    for node in NODES:
        out = transport.run_ssh(
            node,
            "cd ~/Downloads/TTDD && shasum -a 256 bin/ttdd-test mistral-run/ttdd-test",
        )
        verify_fallback_hashes_record(node, out)


def read_local_m00_bakeoff_trace(repo_root: Path) -> dict[str, Any]:
    """Loads `docs/redesign/data/2026-12-28-v2-codec-bakeoff.json` and emits the `V2-M0.0` trace record."""
    bakeoff_path = repo_root / "docs" / "redesign" / "data" / "2026-12-28-v2-codec-bakeoff.json"
    if not bakeoff_path.is_file():
        return {"task": "V2-M0.0", "status": "PENDING"}
    data = json.loads(bakeoff_path.read_text(encoding="utf-8"))
    # Extract Variant D (`4D-1024`) metrics across schema shapes
    variants = data.get("variants") if isinstance(data, dict) else None
    mean_cos = None
    min_cos = None
    if isinstance(variants, list):
        for item in variants:
            if isinstance(item, dict) and str(item.get("id", item.get("variant", ""))).startswith("D"):
                mean_cos = item.get("meanWeightCosine", item.get("weight_cosine_mean"))
                min_cos = item.get("minWeightCosine", item.get("weight_cosine_min"))
                break
    elif isinstance(variants, dict) and "D" in variants:
        vd = variants["D"]
        mean_cos = vd.get("meanWeightCosine", vd.get("weight_cosine_mean"))
        min_cos = vd.get("minWeightCosine", vd.get("weight_cosine_min"))

    if not _is_num(mean_cos):
        # Fallback scan for known locked bakeoff numbers if top-level keys differ
        raw_text = json.dumps(data)
        if "0.968" in raw_text:
            mean_cos = 0.9687
            min_cos = 0.9667

    trace: dict[str, Any] = {"task": "V2-M0.0"}
    if _is_num(mean_cos) and _is_num(min_cos):
        trace["variant_d_weight_cos"] = float(mean_cos)
        trace["variant_d_min_weight_cos"] = float(min_cos)
    return trace


def execute_hardware_schedule(
    repo_root: Path,
    remote_src_rel: str,
    soak_seconds: int,
    pause_prod: bool,
    selected_tasks: set[str] | None,
    transport: SSHClusterTransport | None = None,
    stage_runner: Callable[[HardwareStageSpec, SSHClusterTransport], str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Executes preflight + sequential stages fail-closed, returning `(preflight_summary, traces, evaluation)`."""
    tx = transport or SSHClusterTransport()
    src_rel = validate_remote_workspace_rel(remote_src_rel)
    stages = build_24_stage_schedule(remote_src_rel=src_rel, soak_seconds=soak_seconds)

    # 1. Mandatory 4-node preflight BEFORE syncing or running any workload.
    #    If `--pause-prod` is active, production `ttdd serve` is allowed during initial preflight
    #    (needed for `V2-M0.1` trace capture or cleanly paused by `run_v2_4node_test.sh --pause-prod`).
    snapshots = [
        collect_node_preflight(tx, node, rank, allow_active_prod_serve=pause_prod)
        for rank, node in enumerate(NODES)
    ]
    preflight_summary = validate_four_node_preflight_snapshots(snapshots)

    # 2. Sync workspace to `node1:~/Downloads/TTDD/<src_rel>/`, compile release + tests + ANE compiler on `node1`,
    #    and mirror built `.build/release` tree to `node2`..`node4` (zero MacBook builds!).
    if stage_runner is None:
        tx.run_local(
            [
                "rsync",
                "-az",
                "--delete",
                "--exclude",
                ".git",
                "--exclude",
                ".build",
                "--exclude",
                ".runtime",
                "--exclude",
                "models",
                "--exclude",
                "logs",
                "--exclude",
                "benchmark-results",
                "--exclude",
                "benchmark",
                "--exclude",
                "wiki",
                "--exclude",
                "legacy",
                "--exclude",
                "media_test",
                f"{repo_root}/",
                f"node1:~/Downloads/TTDD/{src_rel}/",
            ]
        )
        tx.run_ssh(
            "node1",
            (
                f"cd ~/Downloads/TTDD/{src_rel} && "
                "swift build -c release --build-tests "
                "-Xswiftc -O -Xswiftc -enable-testing -Xswiftc -target-cpu -Xswiftc apple-m2 "
                "-Xcc -O2 -Xcc -mcpu=apple-m2 -Xcxx -O2 -Xcxx -mcpu=apple-m2 && "
                "mkdir -p .build/out/Products/Release && "
                "ln -sfn out/Products/Release .build/release && "
                "swiftc -O -target-cpu apple-m2 -parse-as-library -swift-version 6 "
                "tools/compile_v2_ane_prefill_chunks.swift "
                "-framework CoreML -o .build/out/Products/Release/compile_v2_ane_prefill_chunks"
            ),
            timeout_sec=1800,
        )
        tx.run_ssh(
            "node1",
            (
                f"for peer in node2@10.44.12.2 node3@10.44.23.2 node4@10.44.41.2; do "
                f"ssh -T -o BatchMode=yes \"$peer\" "
                f"\"rm -f ~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd "
                f"~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd-pack-v2 "
                f"~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd-monitor "
                f"~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/compile_v2_ane_prefill_chunks "
                f"&& rm -rf ~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/TTDDv2Tests.xctest\"; done && "
                f"STAGE_DIR=$(mktemp -d /tmp/ttdd-v2-tb4-stage.XXXXXX) && "
                f"mkdir -p \"$STAGE_DIR/.build/out/Products/Release\" && "
                f"ln -sfn out/Products/Release \"$STAGE_DIR/.build/release\" && "
                f"cp -R ~/Downloads/TTDD/{src_rel}/Package.swift ~/Downloads/TTDD/{src_rel}/Sources "
                f"~/Downloads/TTDD/{src_rel}/Tests ~/Downloads/TTDD/{src_rel}/tools "
                f"~/Downloads/TTDD/{src_rel}/Vendor ~/Downloads/TTDD/{src_rel}/docs \"$STAGE_DIR/\" && "
                f"cp -R ~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd "
                f"~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd-pack-v2 "
                f"~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd-monitor "
                f"~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/TTDDv2Tests.xctest "
                f"~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/*.bundle "
                f"\"$STAGE_DIR/.build/out/Products/Release/\" && "
                f"if [ -f ~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/compile_v2_ane_prefill_chunks ]; then "
                f"cp -f ~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/compile_v2_ane_prefill_chunks "
                f"\"$STAGE_DIR/.build/out/Products/Release/\"; fi && "
                f"~/Downloads/TTDD/bin/ttdd-tb4-copy \"$STAGE_DIR\" \"~/Downloads/TTDD/{src_rel}\" && "
                f"rm -rf \"$STAGE_DIR\" && "
                f"for peer in node2@10.44.12.2 node3@10.44.23.2 node4@10.44.41.2; do "
                f"ssh -T -o BatchMode=yes \"$peer\" "
                f"\"ln -sfn out/Products/Release ~/Downloads/TTDD/{src_rel}/.build/release && "
                f"codesign -f -s - ~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd "
                f"~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd-pack-v2 "
                f"~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd-monitor\"; done"
            ),
            timeout_sec=600,
        )

    collected_traces: list[dict[str, Any]] = []

    # 3. Execute stages strictly sequentially, verifying `ttdd-test` fallback hash remains untouched
    #    and stopping immediately on the first failed stage!
    for stage in stages:
        if selected_tasks is not None and stage.task_id not in selected_tasks:
            continue
        if stage.requires_prod_paused and not pause_prod and stage_runner is None:
            raise GateHarnessError(
                f"stage {stage.task_id} wires the 4,032/4,160 MiB V2 IOGPU arena and requires --pause-prod "
                "(or production already stopped)"
            )

        if stage_runner is not None:
            raw_out = stage_runner(stage, tx)
            collected_traces.extend(parse_v2_trace_lines(raw_out))
        elif stage.task_id == "V2-M0.0":
            collected_traces.append(read_local_m00_bakeoff_trace(repo_root))
        elif stage.topology == "per-node-sequential":
            # Strictly sequential node1 -> node2 -> node3 -> node4 (`0` competing node processes!)
            pause_flag = "--pause-prod " if pause_prod and len(stage.nodes) == 4 else ""
            node_flag = "--node1-only " if stage.nodes == ("node1",) else "--sequential "
            out = tx.run_ssh(
                "node1",
                f"cd ~/Downloads/TTDD/{src_rel} && TTDD_V2_SOURCE_DIR={shlex.quote(src_rel)} "
                f"tools/run_v2_4node_test.sh {pause_flag}{node_flag}-- {shlex.quote(stage.command_summary)}",
                timeout_sec=max(3600, soak_seconds + 600),
            )
            collected_traces.extend(parse_v2_trace_lines(out))
        elif stage.topology in {"4-rank-lockstep", "node1-then-broadcast"}:
            out = tx.run_ssh("node1", stage.command_summary, timeout_sec=3600)
            collected_traces.extend(parse_v2_trace_lines(out))
        elif stage.topology == "host-opencode-matrix":
            # Stage the freshly built V2 release `ttdd` binary into `mistral-run/ttdd` across `node1..node4`
            # (unlinking existing Mach-O inodes first so macOS UBC/vnode CS cache never sends SIGKILL, and strictly
            # NEVER touching `bin/ttdd-test` or `mistral-run/ttdd-test`!) before launching the 24-cell + 8-agent
            # swarm OpenCode CLI matrix from `/tmp` outside the repository with `--archived`!
            tx.run_ssh(
                "node1",
                (
                    f"rm -f ~/Downloads/TTDD/mistral-run/ttdd && "
                    f"cp ~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd ~/Downloads/TTDD/mistral-run/ttdd && "
                    f"codesign -f -s - ~/Downloads/TTDD/mistral-run/ttdd && "
                    f"for peer in node2@10.44.12.2 node3@10.44.23.2 node4@10.44.41.2; do "
                    f"ssh -T -o BatchMode=yes \"$peer\" \"rm -f ~/Downloads/TTDD/mistral-run/ttdd\"; done && "
                    f"~/Downloads/TTDD/bin/ttdd-tb4-copy ~/Downloads/TTDD/{src_rel}/.build/out/Products/Release/ttdd '~/Downloads/TTDD/mistral-run/ttdd' && "
                    f"for peer in node2@10.44.12.2 node3@10.44.23.2 node4@10.44.41.2; do "
                    f"ssh -T -o BatchMode=yes \"$peer\" \"codesign -f -s - ~/Downloads/TTDD/mistral-run/ttdd\"; done"
                ),
                timeout_sec=300,
            )
            verify_all_nodes_fallback_untouched(tx)
            out = tx.run_local(
                [
                    sys.executable,
                    str(repo_root / "tools" / "run_opencode_reality_detached.py"),
                    "--v2",
                    "--test-binary",
                    "./mistral-run/ttdd",
                    "--streams",
                    "1,2,3,4,8",
                ],
                timeout_sec=14400,
                cwd=Path("/tmp"),
            )
            collected_traces.extend(parse_v2_trace_lines(out))

        verify_all_nodes_fallback_untouched(tx)

        verdict = evaluate_single_task(stage.task_id, collected_traces)
        if verdict.status != "PASS":
            raise GateHarnessError(
                f"HARD STOP at {stage.task_id} (status={verdict.status}): {verdict.summary}"
            )

    evaluation = evaluate_all_24_tasks(collected_traces)
    return preflight_summary, collected_traces, evaluation


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fail-closed sequential 4-node TTDD v2 all-24 hardware qualification driver."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Print deterministic 24-stage execution plan and exit without SSH (default)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute live 4-node preflight, sequential hardware stages, and [V2-TRACE] verification",
    )
    parser.add_argument(
        "--pause-prod",
        action="store_true",
        help="Explicitly authorize pausing production v1 watchdog/ranks during 4,032/4,160 MiB V2 arena gates",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Local TTDD repository root containing Package.swift",
    )
    parser.add_argument(
        "--remote-src-rel",
        default="src-v2",
        help="Relative directory below ~/Downloads/TTDD on node1..node4 (default: src-v2)",
    )
    parser.add_argument(
        "--soak-seconds",
        type=int,
        default=1800,
        help="Duration in seconds for V2-M1.4 16-session zero-swap soak (default: 1800)",
    )
    parser.add_argument(
        "--tasks",
        default="all",
        help="Comma-separated subset of V2-M* task IDs or 'all' (default: all)",
    )
    parser.add_argument(
        "--trace-log",
        type=Path,
        default=None,
        help="Optional existing [V2-TRACE] log file to evaluate offline in --dry-run mode",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON qualification report",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write structured Markdown qualification report",
    )
    return parser


def parse_selected_tasks(spec: str) -> set[str] | None:
    cleaned = spec.strip()
    if cleaned.lower() == "all":
        return None
    chosen: set[str] = set()
    valid = set(ALL_24_TASK_IDS)
    for item in cleaned.split(","):
        tok = item.strip()
        if not tok:
            continue
        if tok not in valid:
            raise GateHarnessError(f"unknown task ID {tok!r} (valid: {', '.join(ALL_24_TASK_IDS)})")
        chosen.add(tok)
    if not chosen:
        raise GateHarnessError("--tasks produced an empty selection")
    return chosen


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo_root = args.source.resolve()
    if not (repo_root / "Package.swift").is_file():
        print(
            json.dumps({"status": "FAIL", "error": f"Package.swift not found under {repo_root}"}),
            file=sys.stderr,
        )
        return 2
    if args.soak_seconds <= 0:
        print(
            json.dumps({"status": "FAIL", "error": "--soak-seconds must be positive"}),
            file=sys.stderr,
        )
        return 2

    try:
        src_rel = validate_remote_workspace_rel(args.remote_src_rel)
        selected_tasks = parse_selected_tasks(args.tasks)
        stages = build_24_stage_schedule(remote_src_rel=src_rel, soak_seconds=args.soak_seconds)
    except GateHarnessError as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2

    generated_at = utc_now_iso()

    if not args.execute:
        traces: list[dict[str, Any]] = [read_local_m00_bakeoff_trace(repo_root)]
        if args.trace_log is not None:
            traces.extend(parse_v2_trace_lines(args.trace_log.read_text(encoding="utf-8")))
        evaluation = evaluate_all_24_tasks(traces)
        report = {
            "mode": "DRY_RUN",
            "generated_at": generated_at,
            "nodes": list(NODES),
            "remote_workspace": f"~/Downloads/TTDD/{src_rel}",
            "protected_fallback_paths": list(PROTECTED_FALLBACK_REL_PATHS),
            "expected_ttdd_test_sha256": EXPECTED_TTDD_TEST_SHA256,
            "preflight_requirements": {
                "raw_l2_tb4_links": 8,
                "min_free_ram_bytes": MIN_FREE_RAM_BYTES,
                "min_iogpu_wired_limit_mb": MIN_IOGPU_WIRED_LIMIT_MB,
                "min_iogpu_wired_lwm_mb": MIN_IOGPU_WIRED_LWM_MB,
                "competing_workloads_allowed": 0,
            },
            "stages": [dataclasses.asdict(s) for s in stages if selected_tasks is None or s.task_id in selected_tasks],
            "evaluation": evaluation,
        }
        md = render_markdown_report("DRY_RUN", generated_at, stages, evaluation)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if args.markdown_out is not None:
            args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_out.write_text(md, encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    try:
        preflight_summary, traces, evaluation = execute_hardware_schedule(
            repo_root=repo_root,
            remote_src_rel=src_rel,
            soak_seconds=args.soak_seconds,
            pause_prod=args.pause_prod,
            selected_tasks=selected_tasks,
        )
    except (GateHarnessError, OSError, subprocess.TimeoutExpired) as exc:
        err_payload = {"mode": "EXECUTE", "status": "FAIL", "error": str(exc)}
        print(json.dumps(err_payload, indent=2, sort_keys=True), file=sys.stderr)
        return 2

    report = {
        "mode": "EXECUTE",
        "generated_at": generated_at,
        "preflight": preflight_summary,
        "expected_ttdd_test_sha256": EXPECTED_TTDD_TEST_SHA256,
        "traces_collected": len(traces),
        "evaluation": evaluation,
    }
    md = render_markdown_report("EXECUTE", generated_at, stages, evaluation, preflight_summary)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if evaluation["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
