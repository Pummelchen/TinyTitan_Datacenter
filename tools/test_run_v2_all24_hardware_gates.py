#!/usr/bin/env python3
"""Unit tests for `tools/run_v2_all24_hardware_gates.py`."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout


SCRIPT_PATH = Path(__file__).resolve().parent / "run_v2_all24_hardware_gates.py"
SPEC = importlib.util.spec_from_file_location("run_v2_all24_hardware_gates", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


def make_passing_24_traces() -> list[dict]:
    """Constructs realistic passing `[V2-TRACE]` payloads covering all 24 TTDD v2 tasks."""
    return [
        # M2
        {"task": "V2-M2.1-accuracy", "min_cosine": 0.99991},
        {"task": "V2-M2.1", "mma_m6_ms": 18.4, "mma_m20_ms": 20.8, "mma_m20_gb_s": 70.2},
        {
            "task": "V2-M2.2",
            "radix_bucket_m6_us": 11.4,
            "radix_bucket_m20_us": 13.8,
            "moe_28layer_m6_ms": 6.9,
            "moe_28layer_m20_ms": 15.8,
            "bit_deterministic": True,
        },
        {"task": "V2-M2.3", "max_abs_diff": 0.00042, "attn_40layer_m6_ms": 2.05, "attn_40layer_m20_ms": 3.45},
        {"task": "V2-M2.4", "macro_cbs": 10, "ring_barriers": 72, "slot_handshakes": 28, "step_m6_ms": 27.1, "step_m20_ms": 40.2},
        # M0
        {"task": "V2-M0.0", "variant_d_weight_cos": 0.9687, "variant_d_min_weight_cos": 0.9667},
        {"task": "V2-M0.1", "source": "v1_router_trace", "layers": 28, "mxfp4_slots": 1472, "mean_hot96_coverage": 0.758},
        {
            "task": "V2-M0.2",
            "rank": 0,
            "elapsed_s": 94.2,
            "min_q8_cosine": 0.99985,
            "min_hobbit_weight_cos": 0.9671,
            "min_routed_latent_cos": 0.9932,
            "trunk_aligned_bytes": 1_297_499_392,
        },
        {
            "task": "V2-M0.3",
            "node": "node1",
            "isolated_gib_s": 1.54,
            "isolated_slices_s": 2910.0,
            "isolated_p50_ms": 0.59,
            "concurrent_gib_s": 1.24,
            "concurrent_slices_s": 2340.0,
        },
        # M1
        {
            "task": "V2-M1.1",
            "rank": 0,
            "iogpu_mib": 4032.03125,
            "footprint_mib": 4988.0,
            "swapouts_delta": 0,
            "swapins_delta": 0,
            "top16k_dequant_us": 1.8,
            "t2_to_t1_memcpy_us": 7.1,
        },
        {"task": "V2-M1.2", "s1_combined_hit_rate": 0.912, "s4_combined_hit_rate": 0.879},
        {"task": "V2-M1.3", "fork_16x_8800_ms": 0.82, "kv_ssd_reads": 0, "indexer_ssd_reads": 0, "mtp_kv_bytes": 2_822_976},
        {"task": "V2-M1.4", "rank": 0, "swapouts_delta": 0, "swapins_delta": 0, "max_footprint_mib": 5012.0, "p99_barrier_jitter_us": 24.5},
        # M3
        {"task": "V2-M3.1", "rank": 0, "event_sync_us": 285.0, "allreduce_m1_us": 152.0, "allreduce_m6_us": 176.0, "allreduce_m20_us": 248.0, "packet_errors": 0, "retransmits": 0},
        {"task": "V2-M3.2", "rank": 0, "amx_lookahead_us_per_layer": 38.0, "nvme_concurrent_gib_s": 1.22, "spine_cold_skips": 0},
        {
            "task": "V2-M3.3",
            "s1_k0_tok_s": 25.8,
            "s4_k0_tok_s": 49.4,
            "s8_ring_exposed_us": 2950.0,
            "perplexity_delta_percent": 0.41,
            "greedy_agreement_percent": 98.7,
            "swapouts_delta": 0,
        },
        # M4
        {"task": "V2-M4.1", "ring_ops_per_hop": 4, "mtp_kv_bytes": 2_822_976, "batch_m": 4, "hop_us": 1820.0, "nvme_reads": 0},
        {"task": "V2-M4.2", "templates_valid": True, "templates_checked": 4},
        {"task": "V2-M4.3", "greedy_parity": True, "synthetic_reference": False, "tvd": 0.0041},
        {"task": "V2-M4.4", "sessions": 1, "profile": 1, "decode_tok_s": 34.2, "swapouts_delta": 0},
        {"task": "V2-M4.4", "sessions": 1, "profile": 0, "decode_tok_s": 27.6, "swapouts_delta": 0},
        {"task": "V2-M4.4", "sessions": 4, "profile": 1, "decode_tok_s": 98.4, "swapouts_delta": 0},
        {"task": "V2-M4.4", "sessions": 8, "profile": 1, "decode_tok_s": 119.5, "swapouts_delta": 0},
        {"task": "V2-M4.4", "sessions": 16, "profile": 1, "decode_tok_s": 134.1, "swapouts_delta": 0},
        {"task": "V2-M4.4", "ppl_delta_pct": 0.44, "greedy_agreement_pct": 98.6, "swapouts_delta": 0},
        # M5
        {"task": "V2-M5.1", "cold_prefill_tok_s": 128.4, "decode_p99_itl_ms": 142.0, "cached_prefix_ttft_ms": 185.0, "swapouts_delta": 0},
        {"task": "V2-M5.2", "fp16_cosine": 0.99982, "cold_prefill_tok_s": 164.0, "iogpu_mib": 4032.1, "swapouts_delta": 0},
        {"task": "V2-M5.3", "concurrent_requests": 16, "timeouts": 0, "ring_desyncs": 0, "survivor_parity": True, "monitor_tests_passed": True},
        {
            "task": "V2-M5.4",
            "s1_opencode_tok_s": 33.1,
            "s4_opencode_tok_s": 95.8,
            "s8_swarm_tok_s": 116.2,
            "staggered_ttft_ms": 192.0,
            "swapouts_delta": 0,
            "ttdd_test_sha256": DRIVER.EXPECTED_TTDD_TEST_SHA256,
        },
        {
            "task": "V2-M5.5",
            "profile": "shifted-4160",
            "rank": 0,
            "iogpu_mib": 4160.0625,
            "footprint_mib": 5008.0,
            "swapouts_delta": 0,
            "swapins_delta": 0,
            "iogpu_wired_limit_mb": 4480,
            "iogpu_wired_lwm_mb": 4224,
        },
    ]


class FakeSSHTransport(DRIVER.SSHClusterTransport):
    """Deterministic fake 4-node cluster SSH transport for testing preflight & sequential execution."""

    def __init__(self, tamper_fallback_on: str | None = None, break_link_on: str | None = None) -> None:
        super().__init__(connect_timeout_sec=1)
        self.tamper_fallback_on = tamper_fallback_on
        self.break_link_on = break_link_on
        self.commands_by_node: list[tuple[str, str]] = []

    def run_ssh(self, node: str, command: str, timeout_sec: int = 120) -> str:
        self.commands_by_node.append((node, command))
        rank = DRIVER.NODES.index(node)
        if "hostname" in command:
            return f"{node}\n"
        if "SPDisplaysDataType" in command:
            return "Graphics/Displays:\n  Apple M2\n"
        if "IOPlatformExpertDevice" in command:
            return '  "fan-speed" = 1200\n'
        if "tinytitan-ring.sh" in command:
            return "OK\n"
        if "tb4-detect" in command:
            if self.break_link_on == node:
                return f"en2 {(rank + 1) % 4}\n"
            return f"en2 {(rank + 1) % 4}\nen3 {(rank + 3) % 4}\n"
        if "tailscale status" in command:
            return json.dumps({"Self": {"HostName": node}})
        if "route -n get default" in command:
            return "   route to: default\n    gateway: 192.168.1.1\n"
        if "sysctl iogpu" in command:
            return "iogpu.wired_limit_mb: 4480\niogpu.wired_lwm_mb: 4224\n"
        if command == "vm_stat":
            # 300,000 pages * 16,384 B = 4.577 GiB (> 4.3 GiB requirement)
            return (
                "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                "Pages free:                              295000.\n"
                "Pages speculative:                         5000.\n"
                "Swapins:                                      0.\n"
                "Swapouts:                                     0.\n"
            )
        if "shasum -a 256 bin/ttdd-test" in command:
            h = "0" * 64 if self.tamper_fallback_on == node else DRIVER.EXPECTED_TTDD_TEST_SHA256
            return f"{h}  bin/ttdd-test\n{h}  mistral-run/ttdd-test\n"
        if "pgrep -fl" in command:
            return ""
        raise AssertionError(f"unexpected SSH command on {node}: {command}")


class RunV2All24HardwareGatesTests(unittest.TestCase):
    def test_dry_run_plan_lists_all_24_stages_in_exact_order_and_writes_reports(self) -> None:
        stages = DRIVER.build_24_stage_schedule()
        self.assertEqual(len(stages), 24)
        self.assertEqual(tuple(s.task_id for s in stages), DRIVER.ALL_24_TASK_IDS)
        # Verify M2 comes before M0.1 -> M0.2 -> M0.3 -> M1 -> M3 -> M4 -> M5
        self.assertEqual([s.phase for s in stages[:4]], ["M2", "M2", "M2", "M2"])
        self.assertEqual([s.task_id for s in stages[4:8]], ["V2-M0.0", "V2-M0.1", "V2-M0.2", "V2-M0.3"])
        self.assertEqual(stages[-1].task_id, "V2-M5.5")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            json_out = root / "plan.json"
            md_out = root / "plan.md"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = DRIVER.main(["--json-out", str(json_out), "--markdown-out", str(md_out)])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["mode"], "DRY_RUN")
            self.assertEqual(len(parsed["stages"]), 24)
            self.assertEqual(parsed["expected_ttdd_test_sha256"], DRIVER.EXPECTED_TTDD_TEST_SHA256)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())
            self.assertIn("TTDD v2 (`HyperPipe-MoE`) All-24 Hardware Qualification Report", md_out.read_text())

    def test_all_24_task_thresholds_pass_pending_and_fail_closed(self) -> None:
        # 1. Empty trace list -> 24/24 PENDING (never PASS!)
        empty_eval = DRIVER.evaluate_all_24_tasks([])
        self.assertEqual(empty_eval["overall_status"], "PENDING")
        self.assertEqual(empty_eval["counts"]["PENDING"], 24)
        self.assertEqual(empty_eval["counts"]["PASS"], 0)

        # 2. Full 24-task golden trace list -> 24/24 PASS!
        passing_traces = make_passing_24_traces()
        pass_eval = DRIVER.evaluate_all_24_tasks(passing_traces)
        for item in pass_eval["tasks"]:
            self.assertEqual(item["status"], "PASS", f"{item['task_id']} did not PASS: {item['summary']}")
        self.assertEqual(pass_eval["overall_status"], "PASS")
        self.assertEqual(pass_eval["counts"]["PASS"], 24)

        # 3. Any single violation (e.g., S=4 < 90.3 tok/s, swapouts > 0, or synthetic-only M4.3) -> FAIL / PENDING
        regressed_m44 = [
            dict(t, decode_tok_s=88.9) if (t.get("task") == "V2-M4.4" and t.get("sessions") == 4) else dict(t)
            for t in passing_traces
        ]
        fail_eval = DRIVER.evaluate_all_24_tasks(regressed_m44)
        self.assertEqual(fail_eval["overall_status"], "FAIL")
        self.assertEqual(fail_eval["counts"]["FAIL"], 1)

        swap_regressed = [
            dict(t, swapouts_delta=1) if t.get("task") == "V2-M1.1" else dict(t)
            for t in passing_traces
        ]
        self.assertEqual(DRIVER.evaluate_all_24_tasks(swap_regressed)["overall_status"], "FAIL")

        synthetic_m43 = [
            dict(t, synthetic_reference=True) if t.get("task") == "V2-M4.3" else dict(t)
            for t in passing_traces
        ]
        synth_eval = DRIVER.evaluate_all_24_tasks(synthetic_m43)
        self.assertEqual(synth_eval["overall_status"], "PENDING")
        m43_entry = next(x for x in synth_eval["tasks"] if x["task_id"] == "V2-M4.3")
        self.assertEqual(m43_entry["status"], "PENDING")

    def test_preflight_enforces_8_raw_l2_links_iogpu_ram_and_ttdd_test_hash(self) -> None:
        ok_tx = FakeSSHTransport()
        snaps = [DRIVER.collect_node_preflight(ok_tx, n, r) for r, n in enumerate(DRIVER.NODES)]
        summary = DRIVER.validate_four_node_preflight_snapshots(snaps)
        self.assertEqual(summary["raw_l2_links_active"], 8)
        self.assertEqual(summary["fallback_sha256_verified"], DRIVER.EXPECTED_TTDD_TEST_SHA256)

        # Tampered ttdd-test hash on node3 -> fails closed immediately!
        tampered_tx = FakeSSHTransport(tamper_fallback_on="node3")
        with self.assertRaises(DRIVER.GateHarnessError) as ctx:
            DRIVER.collect_node_preflight(tampered_tx, "node3", 2)
        self.assertIn("FALLBACK TAMPER DETECTED", str(ctx.exception))

        # Degraded 7-link ring (broken en3 on node2) -> fails closed immediately!
        degraded_tx = FakeSSHTransport(break_link_on="node2")
        with self.assertRaises(DRIVER.GateHarnessError):
            DRIVER.collect_node_preflight(degraded_tx, "node2", 1)

        # Low free RAM (< 4.3 GiB) or low IOGPU lwm (< 4224) -> fails closed!
        low_ram = [dict(s) for s in snaps]
        low_ram[3] = dict(low_ram[3], free_ram_bytes=int(4.1 * (1024**3)))
        with self.assertRaises(DRIVER.GateHarnessError):
            DRIVER.validate_four_node_preflight_snapshots(low_ram)

        low_iogpu = [dict(s) for s in snaps]
        low_iogpu[1] = dict(low_iogpu[1], iogpu_wired_lwm_mb=4096)
        with self.assertRaises(DRIVER.GateHarnessError):
            DRIVER.validate_four_node_preflight_snapshots(low_iogpu)

    def test_execute_schedule_runs_all_24_stages_and_halts_on_first_failure_or_tamper(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        traces_by_task: dict[str, list[dict]] = {}
        for t in make_passing_24_traces():
            key = str(t["task"]).split("-accuracy")[0]
            traces_by_task.setdefault(key, []).append(t)

        tx = FakeSSHTransport()
        executed_order: list[str] = []

        def fake_runner(stage: DRIVER.HardwareStageSpec, _tx: DRIVER.SSHClusterTransport) -> str:
            executed_order.append(stage.task_id)
            lines = [f"[V2-TRACE] {json.dumps(obj)}" for obj in traces_by_task.get(stage.task_id, [])]
            return "\n".join(lines) + "\n"

        preflight, traces, evaluation = DRIVER.execute_hardware_schedule(
            repo_root=repo_root,
            remote_src_rel="src-v2",
            soak_seconds=60,
            pause_prod=True,
            selected_tasks=None,
            transport=tx,
            stage_runner=fake_runner,
        )
        self.assertEqual(tuple(executed_order), DRIVER.ALL_24_TASK_IDS)
        self.assertEqual(preflight["raw_l2_links_active"], 8)
        self.assertEqual(evaluation["overall_status"], "PASS")
        self.assertGreaterEqual(len(traces), 24)

        # Verify mid-run HARD STOP if a stage emits a failing trace (later stages must NOT execute!)
        stopped_order: list[str] = []

        def failing_m03_runner(stage: DRIVER.HardwareStageSpec, _tx: DRIVER.SSHClusterTransport) -> str:
            stopped_order.append(stage.task_id)
            if stage.task_id == "V2-M0.3":
                bad = {
                    "task": "V2-M0.3",
                    "node": "node4",
                    "isolated_gib_s": 1.12,
                    "isolated_slices_s": 2100.0,
                    "isolated_p50_ms": 0.90,
                    "concurrent_gib_s": 0.95,
                    "concurrent_slices_s": 1800.0,
                }
                return f"[V2-TRACE] {json.dumps(bad)}\n"
            lines = [f"[V2-TRACE] {json.dumps(obj)}" for obj in traces_by_task.get(stage.task_id, [])]
            return "\n".join(lines) + "\n"

        with self.assertRaises(DRIVER.GateHarnessError) as stop_ctx:
            DRIVER.execute_hardware_schedule(
                repo_root=repo_root,
                remote_src_rel="src-v2",
                soak_seconds=60,
                pause_prod=True,
                selected_tasks=None,
                transport=FakeSSHTransport(),
                stage_runner=failing_m03_runner,
            )
        self.assertIn("HARD STOP at V2-M0.3", str(stop_ctx.exception))
        self.assertEqual(stopped_order[-1], "V2-M0.3")
        self.assertNotIn("V2-M1.1", stopped_order)

    def test_remote_workspace_validation_rejects_protected_or_unsafe_paths(self) -> None:
        self.assertEqual(DRIVER.validate_remote_workspace_rel("src-v2"), "src-v2")
        for unsafe in ("", "../outside", "bin", "mistral-run", "Vendor/foo", "bad space"):
            with self.subTest(unsafe=unsafe):
                with self.assertRaises(DRIVER.GateHarnessError):
                    DRIVER.validate_remote_workspace_rel(unsafe)

        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            rc = DRIVER.main(["--tasks", "V2-NONEXISTENT"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
