import Foundation
import XCTest
import Core
import Package
import MetalBackend
@testable import Runtime

final class RuntimeTests: XCTestCase {
    func testSynchronizedGlobalExpertCacheHasZeroDriftAcrossFourRanks() throws {
        let caches = (0..<4).map { _ in SynchronizedGlobalExpertCache(capacity: 32) }
        for step in 0..<25 {
            let layer = UInt8(step % 48)
            let base = UInt16((step * 7) % 500)
            let experts: [UInt16] = (0..<10).map { (base + UInt16($0)) % 512 }
            let plan = try RoutePlan(layer: layer, expertIDs: experts)
            let results = caches.map { $0.resolve(plan: plan) }
            for r in 1..<4 {
                XCTAssertEqual(results[r], results[0], "Rank \(r) cache drifted at step \(step)")
                XCTAssertEqual(caches[r].snapshot, caches[0].snapshot)
            }
        }
        XCTAssertGreaterThan(caches[0].hits + caches[0].misses, 0)
    }

    func testGlobalExpertCacheRejectsMalformedCheckpointsWithoutMutation() throws {
        let keyA = ExpertKey(layer: 0, expert: 1)
        let keyB = ExpertKey(layer: 1, expert: 2)
        let cache = SynchronizedGlobalExpertCache(capacity: 4)
        _ = cache.access(keyA)
        _ = cache.access(keyB)
        _ = cache.access(keyA)
        let beforeRestore = cache.captureFullState()
        let invalid: [(String, SynchronizedGlobalExpertCacheState)] = try [
            ("capacity", makeCacheState(capacity: 3)),
            ("slot table count", makeCacheState(slotToKey: [])),
            (
                "negative key slot",
                makeCacheState(
                    keyToSlot: [keyA: -1], slotToKey: [keyA, nil, nil, nil],
                    lruOrder: [0], freeSlots: [3, 2, 1]
                )
            ),
            (
                "key slot above capacity",
                makeCacheState(
                    keyToSlot: [keyA: 4], slotToKey: [keyA, nil, nil, nil],
                    lruOrder: [0], freeSlots: [3, 2, 1]
                )
            ),
            ("negative free slot", makeCacheState(freeSlots: [3, 2, 1, -1])),
            ("free slot above capacity", makeCacheState(freeSlots: [4, 2, 1, 0])),
            (
                "negative LRU slot",
                makeCacheState(
                    keyToSlot: [keyA: 0], slotToKey: [keyA, nil, nil, nil],
                    lruOrder: [-1], freeSlots: [3, 2, 1]
                )
            ),
            (
                "LRU slot above capacity",
                makeCacheState(
                    keyToSlot: [keyA: 0], slotToKey: [keyA, nil, nil, nil],
                    lruOrder: [4], freeSlots: [3, 2, 1]
                )
            ),
            (
                "duplicate slot key",
                makeCacheState(
                    keyToSlot: [keyA: 0], slotToKey: [keyA, keyA, nil, nil],
                    lruOrder: [1, 0], freeSlots: [3, 2]
                )
            ),
            ("duplicate free slot", makeCacheState(freeSlots: [2, 2, 1, 0])),
            (
                "duplicate LRU slot",
                makeCacheState(
                    keyToSlot: [keyA: 0], slotToKey: [keyA, nil, nil, nil],
                    lruOrder: [0, 0], freeSlots: [3, 2, 1]
                )
            ),
            (
                "free and occupied overlap",
                makeCacheState(
                    keyToSlot: [keyA: 0], slotToKey: [keyA, nil, nil, nil],
                    lruOrder: [0], freeSlots: [3, 2, 1, 0]
                )
            ),
            (
                "occupied slot missing from LRU",
                makeCacheState(
                    keyToSlot: [keyA: 0], slotToKey: [keyA, nil, nil, nil],
                    lruOrder: [], freeSlots: [3, 2, 1]
                )
            ),
            ("free slot omitted", makeCacheState(freeSlots: [2, 1, 0])),
            (
                "forward and reverse slot mismatch",
                makeCacheState(
                    keyToSlot: [keyA: 1], slotToKey: [keyA, nil, nil, nil],
                    lruOrder: [0], freeSlots: [3, 2, 1]
                )
            ),
            (
                "occupied slot missing reverse key",
                makeCacheState(
                    keyToSlot: [:], slotToKey: [keyA, nil, nil, nil],
                    lruOrder: [0], freeSlots: [3, 2, 1]
                )
            ),
            ("key maps to empty slot", makeCacheState(keyToSlot: [keyA: 0])),
            ("orphan LRU slot", makeCacheState(lruOrder: [0])),
            ("malformed empty state", makeCacheState(freeSlots: [])),
            (
                "layer outside model",
                makeCacheState(
                    keyToSlot: [ExpertKey(layer: 48, expert: 0): 0],
                    slotToKey: [ExpertKey(layer: 48, expert: 0), nil, nil, nil],
                    lruOrder: [0], freeSlots: [3, 2, 1]
                )
            ),
            (
                "expert outside model",
                makeCacheState(
                    keyToSlot: [ExpertKey(layer: 0, expert: 512): 0],
                    slotToKey: [ExpertKey(layer: 0, expert: 512), nil, nil, nil],
                    lruOrder: [0], freeSlots: [3, 2, 1]
                )
            )
        ]

        for (name, state) in invalid {
            XCTAssertThrowsError(try cache.restoreFullState(from: state), name) {
                XCTAssertEqual($0 as? GlobalExpertCacheError, .incompatibleCheckpoint, name)
            }
            XCTAssertEqual(cache.captureFullState(), beforeRestore, name)
        }
    }

    func testGlobalExpertCacheUsesCanonicalKeySlotEntries() throws {
        let cache = SynchronizedGlobalExpertCache(capacity: 4)
        _ = cache.access(ExpertKey(layer: 2, expert: 9))
        _ = cache.access(ExpertKey(layer: 1, expert: 3))

        let object =
            try JSONSerialization.jsonObject(
                with: JSONEncoder().encode(cache.captureFullState())
            ) as? [String: Any]
        let entries = object?["keyToSlot"] as? [[String: Any]]

        XCTAssertEqual(entries?.count, 2)
        XCTAssertEqual(entries?.first?["key"] as? [String: Int], ["layer": 1, "expert": 3])
    }

    func testDualPoolGlobalExpertCacheIsolatesNarrowAndWidePoolsAndCheckpoints() throws {
        let rank0 = Rank.zero
        let cache = SynchronizedGlobalExpertCache(narrowCapacity: 2, wideCapacity: 2, rank: rank0)
        XCTAssertTrue(cache.isDualPoolPartitioned)
        XCTAssertEqual(cache.capacity, 4)

        // On rank 0 at layer 0:
        // expert 0 (rot=0) -> wide (192-ch), expert 3 (rot=3 -> wide ranks 3,0) -> wide (192-ch), expert 4 (rot=0) -> wide
        // expert 1 (rot=1 -> wide ranks 1,2) -> narrow (128-ch), expert 2 (rot=2 -> wide ranks 2,3) -> narrow, expert 5 -> narrow
        let wideKeys = [ExpertKey(layer: 0, expert: 0), ExpertKey(layer: 0, expert: 3), ExpertKey(layer: 0, expert: 4)]
        let narrowKeys = [ExpertKey(layer: 0, expert: 1), ExpertKey(layer: 0, expert: 2), ExpertKey(layer: 0, expert: 5)]

        // Flood wide keys beyond wideCapacity=2 while narrow pool has 1 entry -> narrow key MUST NOT be evicted!
        let n0 = cache.access(narrowKeys[0])
        XCTAssertFalse(n0.isHit)
        XCTAssertLessThan(n0.slotIndex, 2)

        for wk in wideKeys {
            let res = cache.access(wk)
            XCTAssertFalse(res.isHit)
            XCTAssertGreaterThanOrEqual(res.slotIndex, 2)
            XCTAssertLessThan(res.slotIndex, 4)
        }
        // narrowKeys[0] is still resident in narrow pool [0..<2]!
        let n0Hit = cache.access(narrowKeys[0])
        XCTAssertTrue(n0Hit.isHit)
        XCTAssertEqual(n0Hit.slotIndex, n0.slotIndex)

        // Test reserve + rollback across mixed narrow & wide plan
        let beforeRollback = cache.captureFullState()
        let mixedPlan = try RoutePlan(layer: 0, expertIDs: [2, 5, 0])
        let resv = cache.reserve(plan: mixedPlan)
        XCTAssertTrue(resv.lookups[0].slotIndex < 2)
        XCTAssertTrue(resv.lookups[1].slotIndex < 2)
        XCTAssertTrue(resv.lookups[2].slotIndex >= 2)
        cache.rollback(resv)
        XCTAssertEqual(cache.captureFullState(), beforeRollback)

        // Test reservePrefillTail keeps narrow/wide slots strictly inside their sub-pools
        let tailResv = cache.reservePrefillTail(plan: mixedPlan)
        XCTAssertTrue(tailResv.lookups[0].slotIndex < 2)
        XCTAssertTrue(tailResv.lookups[1].slotIndex < 2)
        XCTAssertTrue(tailResv.lookups[2].slotIndex >= 2)
        cache.commit(tailResv)

        // Round-trip valid checkpoint state
        let saved = cache.captureFullState()
        let restored = SynchronizedGlobalExpertCache(narrowCapacity: 2, wideCapacity: 2, rank: rank0)
        try restored.restoreFullState(from: saved)
        XCTAssertEqual(restored.captureFullState(), saved)

        // Tamper: putting a wide key (0, 0) into narrow slot 0 must fail closed!
        let invalidCrossPool = try makeCacheState(
            capacity: 4,
            keyToSlot: [wideKeys[0]: 0],
            slotToKey: [wideKeys[0], nil, nil, nil],
            lruOrder: [0],
            freeSlots: [3, 2, 1]
        )
        XCTAssertThrowsError(try restored.restoreFullState(from: invalidCrossPool)) {
            XCTAssertEqual($0 as? GlobalExpertCacheError, .incompatibleCheckpoint)
        }
    }

    func testNVMeSliceReaderReadsAlignedRecordsInParallelIntoMetalBuffers() throws {
        let ctx = try MetalContext()
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-nvme-test-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tempURL) }

        let recSize = 16 * 1024 // 16 KiB-aligned
        let count = 8
        var fileData = Data(capacity: recSize * count)
        for i in 0..<count {
            fileData.append(Data(repeating: UInt8(0x20 + i), count: recSize))
        }
        try fileData.write(to: tempURL)

        let reader = try NVMeSliceReader(fileURL: tempURL, workerCount: 4)
        defer { reader.close() }

        let bufs = try (0..<count).map { _ in try ctx.makeSharedBuffer(byteCount: recSize) }
        let requests = (0..<count).map { i in
            SliceReadRequest(
                fileOffset: UInt64(i * recSize),
                byteCount: recSize,
                destination: bufs[i].contents()
            )
        }
        try reader.readBatch(requests)

        for i in 0..<count {
            let expected = UInt8(0x20 + i)
            let ptr = bufs[i].contents().assumingMemoryBound(to: UInt8.self)
            XCTAssertEqual(
                Data(bytes: UnsafeRawPointer(ptr), count: recSize),
                Data(repeating: expected, count: recSize),
                "NVMe record \(i) was not read completely"
            )
        }
    }

    func testPOSIXExpertVictimCacheRoundTripsDualStrideAndEvictsLRU() throws {
        guard
            let l2 = POSIXExpertVictimCache(
                narrowCapacity: 2,
                wideCapacity: 2,
                narrowByteStride: 16_384,
                wideByteStride: 32_768
            )
        else {
            XCTFail("POSIXExpertVictimCache mmap failed")
            return
        }
        let n0 = [UInt8](repeating: 0xA1, count: 16_384)
        let n1 = [UInt8](repeating: 0xB2, count: 16_384)
        let n2 = [UInt8](repeating: 0xC3, count: 16_384)
        let w0 = [UInt8](repeating: 0xD4, count: 32_768)

        let kn0 = ExpertKey(layer: 0, expert: 2)
        let kn1 = ExpertKey(layer: 0, expert: 3)
        let kn2 = ExpertKey(layer: 1, expert: 2)
        let kw0 = ExpertKey(layer: 0, expert: 0)

        try n0.withUnsafeBytes { try l2.insert(key: kn0, source: XCTUnwrap($0.baseAddress), byteCount: n0.count) }
        try n1.withUnsafeBytes { try l2.insert(key: kn1, source: XCTUnwrap($0.baseAddress), byteCount: n1.count) }
        try w0.withUnsafeBytes { try l2.insert(key: kw0, source: XCTUnwrap($0.baseAddress), byteCount: w0.count) }
        XCTAssertTrue(l2.contains(kn0))
        XCTAssertTrue(l2.contains(kn1))
        XCTAssertTrue(l2.contains(kw0))

        // Inserting a 3rd narrow slice must evict kn0 (oldest narrow) while leaving kw0 intact!
        try n2.withUnsafeBytes { try l2.insert(key: kn2, source: XCTUnwrap($0.baseAddress), byteCount: n2.count) }
        XCTAssertFalse(l2.contains(kn0))
        XCTAssertTrue(l2.contains(kn1))
        XCTAssertTrue(l2.contains(kn2))
        XCTAssertTrue(l2.contains(kw0))

        var outN = [UInt8](repeating: 0, count: 16_384)
        let hitN = try outN.withUnsafeMutableBytes {
            try l2.tryTakeAndCopy(key: kn2, destination: XCTUnwrap($0.baseAddress), expectedBytes: 16_384)
        }
        XCTAssertTrue(hitN)
        XCTAssertEqual(outN, n2)
        // Exclusive cache: tryTakeAndCopy removes kn2 from L2 and frees its slot.
        XCTAssertFalse(l2.contains(kn2))

        var outW = [UInt8](repeating: 0, count: 32_768)
        let hitW = try outW.withUnsafeMutableBytes {
            try l2.tryTakeAndCopy(key: kw0, destination: XCTUnwrap($0.baseAddress), expectedBytes: 32_768)
        }
        XCTAssertTrue(hitW)
        XCTAssertEqual(outW, w0)
        XCTAssertEqual(l2.hits, 2)
    }

    func testUnifiedDualPoolLRUMaintainsExactFourRankHitSymmetryAndRollback() throws {
        // 4 ranks with dual-stride physical pools (narrowCapacity = 16, wideCapacity = 16, total = 32)
        // and unifiedLogicalLimit = 20 (+6 physical slack slots per class).
        // Even with heavily skewed routing sequences, all 4 ranks must agree 100% on isHit for every slot!
        let caches = Rank.allCases.map { rank in
            SynchronizedGlobalExpertCache(
                narrowCapacity: 16,
                wideCapacity: 16,
                rank: rank,
                unifiedLogicalLimit: 20
            )
        }
        XCTAssertTrue(caches[0].unifiedDualLRU)
        var rng: UInt64 = 0xCAFE_BABE_1234_5678
        func nextRand() -> Int {
            rng ^= rng << 13
            rng ^= rng >> 7
            rng ^= rng << 17
            return Int(rng & 0x7FFF_FFFF)
        }
        for step in 0..<80 {
            let layer = UInt8(step % 48)
            var seen = Set<UInt16>()
            var experts: [UInt16] = []
            while experts.count < 10 {
                // Bias toward low IDs (zipf-like hot set + cold tail)
                let draw = nextRand() % 100
                let eid = UInt16(draw < 65 ? (nextRand() % 8) : (nextRand() % 64))
                if seen.insert(eid).inserted {
                    experts.append(eid)
                }
            }
            let plan = try RoutePlan(layer: layer, expertIDs: experts)
            if step % 11 == 5 {
                // Verify reserve + rollback across cross-pool evictions
                let before = caches.map { $0.captureFullState() }
                let resvs = caches.map { $0.reserve(plan: plan) }
                for (c, r) in zip(caches, resvs) { c.rollback(r) }
                for r in 0..<4 {
                    XCTAssertEqual(caches[r].captureFullState(), before[r], "Rollback mismatch on rank \(r) at step \(step)")
                }
            }
            let reservations = caches.map { $0.reserve(plan: plan) }
            let hitMasks = reservations.map { $0.lookups.map(\.isHit) }
            for r in 1..<4 {
                XCTAssertEqual(hitMasks[r], hitMasks[0], "Rank \(r) hit-mask diverged from Rank 0 at step \(step)")
            }
            // Verify every assigned physical slot matches rank's narrow/wide stride class!
            for r in 0..<4 {
                let rank = try XCTUnwrap(Rank(rawValue: UInt8(r)))
                for (eid, lookup) in zip(experts, reservations[r].lookups) {
                    let isWide = SlicedExpertLayout.isWideRoutedSlice(layer: layer, expert: eid, rank: rank)
                    if isWide {
                        XCTAssertGreaterThanOrEqual(lookup.slotIndex, 16)
                        XCTAssertLessThan(lookup.slotIndex, 32)
                    } else {
                        XCTAssertGreaterThanOrEqual(lookup.slotIndex, 0)
                        XCTAssertLessThan(lookup.slotIndex, 16)
                    }
                }
                caches[r].commit(reservations[r])
            }
        }
        // Checkpoint round-trip in unifiedDualLRU mode
        for r in 0..<4 {
            let saved = caches[r].captureFullState()
            let restored = try SynchronizedGlobalExpertCache(
                narrowCapacity: 16,
                wideCapacity: 16,
                rank: XCTUnwrap(Rank(rawValue: UInt8(r))),
                unifiedLogicalLimit: 20
            )
            try restored.restoreFullState(from: saved)
            XCTAssertEqual(restored.captureFullState(), saved)
        }
    }
}

private struct TestExpertSlotEntry: Codable {
    let key: ExpertKey
    let slot: Int
}

private struct TestGlobalExpertCacheState: Codable {
    let capacity: Int
    let keyToSlot: [TestExpertSlotEntry]
    let slotToKey: [ExpertKey?]
    let lruOrder: [Int]
    let freeSlots: [Int]
    let hits: UInt64
    let misses: UInt64
}

private func makeCacheState(
    capacity: Int = 4,
    keyToSlot: [ExpertKey: Int] = [:],
    slotToKey: [ExpertKey?] = [nil, nil, nil, nil],
    lruOrder: [Int] = [],
    freeSlots: [Int] = [3, 2, 1, 0],
    hits: UInt64 = 0,
    misses: UInt64 = 0
) throws -> SynchronizedGlobalExpertCacheState {
    let data = try JSONEncoder().encode(
        TestGlobalExpertCacheState(
            capacity: capacity,
            keyToSlot: keyToSlot.map { TestExpertSlotEntry(key: $0.key, slot: $0.value) },
            slotToKey: slotToKey,
            lruOrder: lruOrder, freeSlots: freeSlots, hits: hits, misses: misses
        ))
    return try JSONDecoder().decode(SynchronizedGlobalExpertCacheState.self, from: data)
}
