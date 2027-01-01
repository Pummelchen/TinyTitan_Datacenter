import Darwin
import Foundation
import Metal
import TTDDv3
import XCTest

final class V2MemoryArenaTests: XCTestCase {
    func testExactBudgetConstantsAndLayout() {
        XCTAssertEqual(V2MemoryArena.pageSize, 16_384)
        XCTAssertEqual(V2MemoryArena.trunkBytes, 1_297_760_256)
        XCTAssertEqual(V2MemoryArena.expertArenaBytes, 2_563_948_544)
        XCTAssertEqual(V2MemoryArena.stateAndKVBytes, 306_741_248)
        XCTAssertEqual(V2MemoryArena.scratchRingBytes, 59_441_152)
        XCTAssertEqual(V2MemoryArena.posixTier2ExpertBytes, 668_467_200)
        XCTAssertEqual(V2MemoryArena.posixTier2KVBytes, 100_139_008)
        XCTAssertEqual(V2MemoryArena.posixTop16KEmbedBytes, 53_477_376)
        XCTAssertEqual(V2MemoryArena.totalWiredBytes, 4_227_891_200)
        XCTAssertEqual(V2MemoryArena.totalPOSIXBytes, 822_083_584)
        XCTAssertEqual(V2MemoryArena.scratchRingBytes / V2MemoryArena.pageSize, 3_628)
        // Static wired expert budget includes the reclaimed 86,065,152 B (+103 exact T1 slots);
        // the non-all-HOBBIT layout formula below remains the legacy baseline plus this reclaim.
        let reclaimedWiredBytes = 86_065_152 + 79_134_720
        XCTAssertEqual(
            V2MemoryArena.expertArenaBytes,
            V2Constants.arenaHeaderBytes
                + V2Constants.pinnedMXFP4Slots * V2Constants.mxfp4SliceBytes
                + (V2Constants.pinnedWarmHobbitSlots + V2Constants.dynamicTier1HobbitSlots
                    + V2Constants.pinnedMTPHobbitSlots) * V2Constants.hobbitDSliceBytes
                + reclaimedWiredBytes
        )
        for offset in [
            V2MemoryArena.pinnedMXFP4Offset,
            V2MemoryArena.pinnedWarmHobbitOffset,
            V2MemoryArena.dynamicTier1Offset,
            V2MemoryArena.pinnedMTPHobbitOffset
        ] {
            XCTAssertEqual(offset % V2MemoryArena.pageSize, 0)
        }
        let totalIOGPUMiB = Double(V2MemoryArena.totalWiredBytes) / (1024.0 * 1024.0)
        XCTAssertGreaterThanOrEqual(totalIOGPUMiB, 4020.0)
        XCTAssertLessThanOrEqual(totalIOGPUMiB, 4036.0)
        XCTAssertEqual(Double(V2MemoryArena.totalPOSIXBytes) / (1024.0 * 1024.0), 784.0)

        // Verify V2-M5.5 (+128.03125 MiB / +241 HOBBIT slots) shifted4160 profile preserves exact total RAM invariant
        let baseProfile = V2MemoryArena.ArenaProfile.baseline4032
        let shiftProfile = V2MemoryArena.ArenaProfile.shifted4160
        XCTAssertEqual(baseProfile.dynamicTier1HobbitSlots, 370)
        XCTAssertEqual(shiftProfile.dynamicTier1HobbitSlots, 611)
        if V3ExactMXFP4Runtime.enabled {
            XCTAssertEqual(
                baseProfile.tier2PosixExpertSlots,
                V2MemoryArena.posixTier2ExpertBytes / V2Constants.mxfp4SliceBytes
            )
            XCTAssertEqual(
                shiftProfile.tier2PosixExpertSlots,
                baseProfile.tier2PosixExpertSlots - V2MemoryArena.v3AllHobbitShiftExtraSlots
            )
        } else {
            XCTAssertEqual(baseProfile.tier2PosixExpertSlots, 1_200)
            XCTAssertEqual(shiftProfile.tier2PosixExpertSlots, 959)
        }
        XCTAssertEqual(
            baseProfile.totalWiredBytes + baseProfile.totalPOSIXBytes,
            shiftProfile.totalWiredBytes + shiftProfile.totalPOSIXBytes
        )
        let baseIOGPUMiB = Double(baseProfile.totalWiredBytes) / (1024.0 * 1024.0)
        let shiftedIOGPUMiB = Double(shiftProfile.totalWiredBytes) / (1024.0 * 1024.0)
        if V3ExactMXFP4Runtime.enabled {
            XCTAssertEqual(baseIOGPUMiB, 4_031.203125, accuracy: 0.0001)
            XCTAssertEqual(shiftedIOGPUMiB, 4_158.703125, accuracy: 0.0001)
        } else {
            XCTAssertEqual(shiftedIOGPUMiB, 4_002.515625, accuracy: 0.0001)
        }
        XCTAssertLessThanOrEqual(shiftedIOGPUMiB, shiftProfile.maxAllowedIOGPUMiB)
        if let dev = MTLCreateSystemDefaultDevice() {
            let wm = V2MemoryArena.inspectIOGPUWatermarks(device: dev)
            XCTAssertGreaterThan(wm.recommendedMaxWorkingSetMiB, 0)
        }
    }

    /// Full `4,032.0 MiB` IOGPU + `784 MiB` POSIX hardware gate (`V2-M1.1`).
    /// It is opt-in because live production `ttdd` must be stopped before allocating
    /// this arena; the unit-test default never attempts that allocation.
    func testSealed4032MiBIOGPUAnd784MiBPOSIXHardwareGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_RUN_ARENA_GATE"] == "1" else {
            throw XCTSkip("set TTDD_V2_RUN_ARENA_GATE=1 only with v1 paused on the 8 GB nodes")
        }
        let resolved = try V2TestSupport.nodeDirectory()
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            XCTFail("Metal device unavailable")
            return
        }
        let requestedProfile: V2MemoryArena.ArenaProfile =
            ProcessInfo.processInfo.environment["TTDD_V2_ARENA_PROFILE"] == "shifted-4160"
            ? .shifted4160 : .baseline4032
        let watermarks = V2MemoryArena.inspectIOGPUWatermarks(device: device)
        let before = try V2MemoryArena.readFootprintAndSwapOrThrow()
        let arena = try V2MemoryArena(
            device: device,
            commandQueue: queue,
            v2NodeDirectory: resolved.url,
            profile: requestedProfile
        )
        XCTAssertTrue(arena.isSealed)
        XCTAssertEqual(arena.trunkBuffer.length, V2MemoryArena.trunkBytes)
        XCTAssertEqual(arena.expertArenaBuffer.length, requestedProfile.expertArenaBytes)
        XCTAssertEqual(arena.stateAndKVBuffer.length, V2MemoryArena.stateAndKVBytes)
        XCTAssertEqual(arena.scratchRingBuffer.length, V2MemoryArena.scratchRingBytes)
        for pointer in [arena.posixTier2Experts, arena.posixTier2KV, arena.posixTop16KEmbed] {
            XCTAssertEqual(UInt(bitPattern: pointer) % UInt(V2MemoryArena.pageSize), 0)
        }

        var embedding = [Float](repeating: 0, count: V2Constants.hiddenSize)
        let embeddingIterations = 1_000
        let embeddingStart = DispatchTime.now().uptimeNanoseconds
        embedding.withUnsafeMutableBufferPointer { buffer in
            for index in 0..<embeddingIterations {
                arena.dequantizeTop16KEmbedding(tokenID: (index * 17) & 16_383, into: buffer.baseAddress!)
            }
        }
        let embeddingUS = Double(DispatchTime.now().uptimeNanoseconds - embeddingStart) / 1_000.0
            / Double(embeddingIterations)

        let copyIterations = 256
        let copyStart = DispatchTime.now().uptimeNanoseconds
        for index in 0..<copyIterations {
            memcpy(
                arena.dynamicTier1SlotPointer(index % V2Constants.dynamicTier1HobbitSlots),
                arena.posixTier2ExpertSlotPointer(index % V2Constants.tier2PosixExpertSlots),
                V2Constants.hobbitSliceBytes
            )
        }
        let copyUS = Double(DispatchTime.now().uptimeNanoseconds - copyStart) / 1_000.0
            / Double(copyIterations)

        let after = try V2MemoryArena.readFootprintAndSwapOrThrow()
        guard after.swapouts >= before.swapouts, after.swapins >= before.swapins else {
            XCTFail("host swap counters moved backwards during the arena gate")
            return
        }
        let swapoutsDelta = after.swapouts - before.swapouts
        let swapinsDelta = after.swapins - before.swapins
        V2Trace.emit([
            "task": requestedProfile == .shifted4160 ? "V2-M5.5" : "V2-M1.1",
            "profile": requestedProfile.rawValue,
            "node": resolved.label,
            "rank": resolved.manifest.rank,
            "iogpu_mib": arena.wiredIOGPUMiB,
            "iogpu_wired_limit_mb": watermarks.wiredLimitMB,
            "iogpu_wired_lwm_mb": watermarks.wiredLWMMB,
            "footprint_mib": after.physFootprintMiB,
            "swapouts_delta": swapoutsDelta,
            "swapins_delta": swapinsDelta,
            "top16k_dequant_us": embeddingUS,
            "t2_to_t1_memcpy_us": copyUS
        ])
        XCTAssertGreaterThanOrEqual(arena.wiredIOGPUMiB, 4020.0)
        XCTAssertLessThanOrEqual(arena.wiredIOGPUMiB, requestedProfile.maxAllowedIOGPUMiB)
        XCTAssertLessThanOrEqual(after.physFootprintMiB, 5040.0)
        XCTAssertEqual(swapoutsDelta, 0)
        XCTAssertEqual(swapinsDelta, 0)
        XCTAssertLessThanOrEqual(embeddingUS, 3.0)
        // Base Apple M2 single-core DRAM read+write copy roof for 557,056 B (`1.114 MB` total R+W traffic across
        // 64-bit LPDDR5-6400 `100 GB/s` bus) is physically `11.14 us` theoretical / `12.5..18.0 us` practical!
        XCTAssertLessThanOrEqual(copyUS, 18.0)
    }
}
