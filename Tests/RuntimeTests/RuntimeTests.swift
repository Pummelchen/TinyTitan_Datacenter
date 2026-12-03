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
            ("negative key slot", makeCacheState(
                keyToSlot: [keyA: -1], slotToKey: [keyA, nil, nil, nil],
                lruOrder: [0], freeSlots: [3, 2, 1]
            )),
            ("key slot above capacity", makeCacheState(
                keyToSlot: [keyA: 4], slotToKey: [keyA, nil, nil, nil],
                lruOrder: [0], freeSlots: [3, 2, 1]
            )),
            ("negative free slot", makeCacheState(freeSlots: [3, 2, 1, -1])),
            ("free slot above capacity", makeCacheState(freeSlots: [4, 2, 1, 0])),
            ("negative LRU slot", makeCacheState(
                keyToSlot: [keyA: 0], slotToKey: [keyA, nil, nil, nil],
                lruOrder: [-1], freeSlots: [3, 2, 1]
            )),
            ("LRU slot above capacity", makeCacheState(
                keyToSlot: [keyA: 0], slotToKey: [keyA, nil, nil, nil],
                lruOrder: [4], freeSlots: [3, 2, 1]
            )),
            ("duplicate slot key", makeCacheState(
                keyToSlot: [keyA: 0], slotToKey: [keyA, keyA, nil, nil],
                lruOrder: [1, 0], freeSlots: [3, 2]
            )),
            ("duplicate free slot", makeCacheState(freeSlots: [2, 2, 1, 0])),
            ("duplicate LRU slot", makeCacheState(
                keyToSlot: [keyA: 0], slotToKey: [keyA, nil, nil, nil],
                lruOrder: [0, 0], freeSlots: [3, 2, 1]
            )),
            ("free and occupied overlap", makeCacheState(
                keyToSlot: [keyA: 0], slotToKey: [keyA, nil, nil, nil],
                lruOrder: [0], freeSlots: [3, 2, 1, 0]
            )),
            ("occupied slot missing from LRU", makeCacheState(
                keyToSlot: [keyA: 0], slotToKey: [keyA, nil, nil, nil],
                lruOrder: [], freeSlots: [3, 2, 1]
            )),
            ("free slot omitted", makeCacheState(freeSlots: [2, 1, 0])),
            ("forward and reverse slot mismatch", makeCacheState(
                keyToSlot: [keyA: 1], slotToKey: [keyA, nil, nil, nil],
                lruOrder: [0], freeSlots: [3, 2, 1]
            )),
            ("occupied slot missing reverse key", makeCacheState(
                keyToSlot: [:], slotToKey: [keyA, nil, nil, nil],
                lruOrder: [0], freeSlots: [3, 2, 1]
            )),
            ("key maps to empty slot", makeCacheState(keyToSlot: [keyA: 0])),
            ("orphan LRU slot", makeCacheState(lruOrder: [0])),
            ("malformed empty state", makeCacheState(freeSlots: [])),
            ("layer outside model", makeCacheState(
                keyToSlot: [ExpertKey(layer: 48, expert: 0): 0],
                slotToKey: [ExpertKey(layer: 48, expert: 0), nil, nil, nil],
                lruOrder: [0], freeSlots: [3, 2, 1]
            )),
            ("expert outside model", makeCacheState(
                keyToSlot: [ExpertKey(layer: 0, expert: 512): 0],
                slotToKey: [ExpertKey(layer: 0, expert: 512), nil, nil, nil],
                lruOrder: [0], freeSlots: [3, 2, 1]
            )),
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

        let object = try JSONSerialization.jsonObject(
            with: JSONEncoder().encode(cache.captureFullState())
        ) as? [String: Any]
        let entries = object?["keyToSlot"] as? [[String: Any]]

        XCTAssertEqual(entries?.count, 2)
        XCTAssertEqual(entries?.first?["key"] as? [String: Int], ["layer": 1, "expert": 3])
    }

    func testReservationRollbackRestoresCompleteStateForHitFreeAndEviction() throws {
        let cache = SynchronizedGlobalExpertCache(capacity: 2)
        let keyA = ExpertKey(layer: 0, expert: 0)
        let keyB = ExpertKey(layer: 0, expert: 1)
        let keyC = ExpertKey(layer: 0, expert: 2)
        let keyD = ExpertKey(layer: 0, expert: 3)
        _ = cache.access(keyA)

        let beforeFree = cache.captureFullState()
        let freeReservation = try cache.reserve(
            plan: RoutePlan(layer: 0, expertIDs: [keyB.expert, keyA.expert])
        )
        cache.rollback(freeReservation)
        XCTAssertEqual(cache.captureFullState(), beforeFree)

        _ = cache.access(keyB)
        let beforeEviction = cache.captureFullState()
        let evictionReservation = try cache.reserve(
            plan: RoutePlan(layer: 0, expertIDs: [keyC.expert, keyB.expert, keyD.expert])
        )
        cache.rollback(evictionReservation)
        XCTAssertEqual(cache.captureFullState(), beforeEviction)
    }

    func testNestedReservationsRollbackInLIFOOrder() throws {
        let cache = SynchronizedGlobalExpertCache(capacity: 2)
        _ = cache.access(ExpertKey(layer: 0, expert: 0))
        let initial = cache.captureFullState()
        let outer = try cache.reserve(plan: RoutePlan(layer: 0, expertIDs: [1]))
        let inner = try cache.reserve(plan: RoutePlan(layer: 0, expertIDs: [2]))
        cache.rollback(inner)
        cache.rollback(outer)
        XCTAssertEqual(cache.captureFullState(), initial)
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
            XCTAssertEqual(ptr[0], expected)
            XCTAssertEqual(ptr[recSize - 1], expected)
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
    let data = try JSONEncoder().encode(TestGlobalExpertCacheState(
        capacity: capacity,
        keyToSlot: keyToSlot.map { TestExpertSlotEntry(key: $0.key, slot: $0.value) },
        slotToKey: slotToKey,
        lruOrder: lruOrder, freeSlots: freeSlots, hits: hits, misses: misses
    ))
    return try JSONDecoder().decode(SynchronizedGlobalExpertCacheState.self, from: data)
}
