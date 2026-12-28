import Darwin
import Foundation
import Metal
import TTDDv2
import XCTest

final class V2MemoryArenaTests: XCTestCase {
    func testExactBudgetConstants() {
        XCTAssertEqual(V2MemoryArena.trunkBytes, 1_335_885_824)
        XCTAssertEqual(V2MemoryArena.expertArenaBytes, 2_398_748_672)
        XCTAssertEqual(V2MemoryArena.stateAndKVBytes, 385_875_968)
        XCTAssertEqual(V2MemoryArena.scratchRingBytes, 107_380_736)
        XCTAssertEqual(V2MemoryArena.posixTier2ExpertBytes, 668_467_200)
        XCTAssertEqual(V2MemoryArena.posixTier2KVBytes, 100_139_008)
        XCTAssertEqual(V2MemoryArena.posixTop16KEmbedBytes, 53_477_376)

        let totalIOGPUMiB = Double(
            V2MemoryArena.trunkBytes
                + V2MemoryArena.expertArenaBytes
                + V2MemoryArena.stateAndKVBytes
                + V2MemoryArena.scratchRingBytes
        ) / (1024.0 * 1024.0)
        XCTAssertGreaterThanOrEqual(totalIOGPUMiB, 4020.0)
        XCTAssertLessThanOrEqual(totalIOGPUMiB, 4036.0)
    }

    /// Full `4,032.0 MiB` `IOGPU` + `784.0 MiB` POSIX hardware allocation gate (`V2-M1.1`).
    /// Guarded by `TTDD_V2_RUN_ARENA_GATE=1` so running unit tests alongside live production `ttdd` v1
    /// never double-wires `8 GiB` `IOGPU`; `tools/run_v2_4node_test.sh --pause-prod` sets `TTDD_V2_RUN_ARENA_GATE=1`.
    func testSealed4032MiBIOGPUAnd784MiBPOSIXHardwareGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_RUN_ARENA_GATE"] == "1" else {
            throw XCTSkip("set TTDD_V2_RUN_ARENA_GATE=1 (with v1 paused on 8 GB nodes) to run the 4,032 MiB wired IOGPU arena gate")
        }
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            XCTFail("Metal device unavailable")
            return
        }

        let v2Root = URL(fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/models/mistral5nano-v2")
        var nodeDir: URL? = nil
        var nodeLabel = "unknown"
        for r in 0..<4 {
            let cand = v2Root.appendingPathComponent("node\(r + 1)", isDirectory: true)
            if FileManager.default.fileExists(atPath: cand.appendingPathComponent("manifest_v2.json").path) {
                nodeDir = cand
                nodeLabel = "node\(r + 1)"
                break
            }
        }

        let before = V2MemoryArena.readFootprintAndSwap()
        let arena = try V2MemoryArena(device: device, commandQueue: queue, v2NodeDirectory: nodeDir)
        XCTAssertTrue(arena.isSealed)

        // Benchmark Top-16K local RAM embedding dequantize (`<= 3 us` gate)
        var embDst = [Float](repeating: 0, count: V2Constants.hiddenSize)
        let embIters = 1_000
        let tEmb0 = DispatchTime.now().uptimeNanoseconds
        embDst.withUnsafeMutableBufferPointer { dstBuf in
            for i in 0..<embIters {
                arena.dequantizeTop16KEmbedding(tokenID: (i * 17) & 16_383, into: dstBuf.baseAddress!)
            }
        }
        let embUs = Double(DispatchTime.now().uptimeNanoseconds - tEmb0) / 1_000.0 / Double(embIters)

        // Benchmark Tier-2 POSIX `544 KiB` `memcpy` into Dynamic Tier-1 `expertArenaBuffer` (`<= 10 us` gate)
        let copyIters = 256
        let tCopy0 = DispatchTime.now().uptimeNanoseconds
        for i in 0..<copyIters {
            let src = arena.posixTier2ExpertSlotPointer(i % V2Constants.tier2PosixExpertSlots)
            let dst = arena.dynamicTier1SlotPointer(i % V2Constants.dynamicTier1HobbitSlots)
            memcpy(dst, src, V2Constants.hobbitSliceBytes)
        }
        let copyUs = Double(DispatchTime.now().uptimeNanoseconds - tCopy0) / 1_000.0 / Double(copyIters)

        let after = V2MemoryArena.readFootprintAndSwap()
        let swapoutsDelta = after.swapouts >= before.swapouts ? (after.swapouts - before.swapouts) : 0

        V2Trace.emit([
            "task": "V2-M1.1",
            "node": nodeLabel,
            "iogpu_mib": Double(String(format: "%.3f", arena.wiredIOGPUMiB)) ?? arena.wiredIOGPUMiB,
            "footprint_mib": Double(String(format: "%.2f", after.physFootprintMiB)) ?? after.physFootprintMiB,
            "swapouts_delta": swapoutsDelta,
            "top16k_dequant_us": Double(String(format: "%.3f", embUs)) ?? embUs,
            "t2_to_t1_memcpy_us": Double(String(format: "%.3f", copyUs)) ?? copyUs
        ])

        XCTAssertGreaterThanOrEqual(arena.wiredIOGPUMiB, 4020.0)
        XCTAssertLessThanOrEqual(arena.wiredIOGPUMiB, 4036.0)
        XCTAssertLessThanOrEqual(after.physFootprintMiB, 5040.0)
        XCTAssertEqual(swapoutsDelta, 0)
        XCTAssertLessThanOrEqual(embUs, 3.0)
        XCTAssertLessThanOrEqual(copyUs, 10.0)
    }
}
