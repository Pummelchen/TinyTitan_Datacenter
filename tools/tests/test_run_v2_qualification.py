#!/usr/bin/env python3
import importlib.util
import json
from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "run_v2_qualification.py"
SPEC = importlib.util.spec_from_file_location("run_v2_qualification", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class QualificationHarnessTests(unittest.TestCase):
    def test_remote_root_is_fail_closed(self):
        self.assertTrue(MODULE.remote_root_is_safe("~/Downloads/TTDD/agent7-v2-test-123"))
        self.assertEqual(
            MODULE.normalize_remote_root("/Users/node1/Downloads/TTDD/agent7-v2-test-123"),
            "~/Downloads/TTDD/agent7-v2-test-123",
        )
        for root in (
            "~/Downloads/TTDD/src-v2",
            "~/Downloads/TTDD/bin",
            "~/Downloads/TTDD/../outside",
            "/tmp/v2-test",
            "~/Downloads/TTDD//absolute",
            "~/Downloads/TTDD/has space",
        ):
            self.assertFalse(MODULE.remote_root_is_safe(root), root)

    def test_ring_evidence_requires_connected_symmetric_degree_two_graph(self):
        evidence = {
            "node1": {"peers": ["node2", "node4"]},
            "node2": {"peers": ["node1", "node3"]},
            "node3": {"peers": ["node2", "node4"]},
            "node4": {"peers": ["node1", "node3"]},
        }
        MODULE.validate_ring_evidence(evidence)
        evidence["node2"]["peers"] = ["node1"]
        with self.assertRaises(MODULE.HarnessError):
            MODULE.validate_ring_evidence(evidence)

    def test_vm_stat_and_trace_parsing(self):
        free, swaps = MODULE.parse_vm_stat(
            "mach virtual memory statistics: (page size of 16384 bytes)\n"
            "Pages free: 1000\nSwapouts: 42\n"
        )
        self.assertEqual(free, 16_384_000)
        self.assertEqual(swaps, 42)
        traces = MODULE.parse_traces(
            'noise\n[V2-TRACE] {"task":"V2-M4.3","tvd":0.004}\n'
            '[V2-TRACE] not-json\n'
        )
        self.assertEqual(traces, [{"task": "V2-M4.3", "tvd": 0.004}])

    def test_missing_measurements_are_pending_not_pass(self):
        gates = MODULE.evaluate_gates([
            {
                "task": "V2-M4.1",
                "ring_ops_per_hop": 4,
                "mtp_kv_bytes": MODULE.MTP_KV_CAP_BYTES,
                "hardware_timing_measured": False,
            }
        ])
        by_name = {gate["gate"]: gate["status"] for gate in gates}
        self.assertEqual(by_name["M4.1 ring ops/hop"], "PASS")
        self.assertEqual(by_name["M4.1 MTP KV cap"], "PASS")
        self.assertEqual(by_name["M4.1 hop latency"], "PENDING")
        self.assertEqual(by_name["M4.1 zero NVMe reads"], "PENDING")
        self.assertEqual(by_name["M4.4 four-node throughput/quality"], "PENDING")

    def test_engine_readiness_is_explicit_and_fail_closed(self):
        self.assertFalse(MODULE.engine_qualification_ready({}))
        self.assertFalse(MODULE.engine_qualification_ready({"qualificationReady": False}))
        self.assertFalse(MODULE.engine_qualification_ready({"qualificationReady": "true"}))
        self.assertTrue(MODULE.engine_qualification_ready({"qualificationReady": True}))

    def test_m44_pending_trace_has_pending_quality_and_swap_gates(self):
        gates = MODULE.evaluate_gates([
            {
                "task": "V2-M4.4",
                "status": "PENDING",
                "distributed_benchmark": False,
            }
        ])
        by_name = {gate["gate"]: gate["status"] for gate in gates}
        self.assertEqual(by_name["M4.4 throughput"], "PENDING")
        self.assertEqual(by_name["M4.4 perplexity delta"], "PENDING")
        self.assertEqual(by_name["M4.4 swapouts"], "PENDING")

    def test_synthetic_parity_does_not_claim_real_model_parity(self):
        gates = MODULE.evaluate_gates([
            {
                "task": "V2-M4.3",
                "greedy_parity": True,
                "greedy_tokens": 512,
                "synthetic_reference": True,
                "tvd": 0.004,
            }
        ])
        by_name = {gate["gate"]: gate["status"] for gate in gates}
        self.assertEqual(by_name["M4.3 synthetic greedy parity"], "PASS")
        self.assertEqual(by_name["M4.3 stochastic TVD"], "PASS")
        self.assertEqual(by_name["M4.3 real K=0 model parity"], "PENDING")


if __name__ == "__main__":
    unittest.main()
