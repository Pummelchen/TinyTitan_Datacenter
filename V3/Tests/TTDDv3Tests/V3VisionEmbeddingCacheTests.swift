import Core
import Foundation
import Mistral5Nano
import XCTest

final class V3VisionEmbeddingCacheTests: XCTestCase {
    private func makeIsolatedCacheStore() throws -> (TTDDCacheStore, URL) {
        let dir = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.v3-vis-cache-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        let store = TTDDCacheStore(
            directory: dir,
            metricsPath: dir.appendingPathComponent("metrics.json"),
            quotaBytes: 256 * 1024 * 1024,
            rank: 0,
            enabled: true
        )
        XCTAssertTrue(store.enabled)
        XCTAssertTrue(store.operational)
        return (store, dir)
    }

    private func makeDummyVisionSidecar(in root: URL, payloadTag: UInt8 = 1) throws {
        let visDir = root.appendingPathComponent("vision", isDirectory: true)
        try FileManager.default.createDirectory(at: visDir, withIntermediateDirectories: true)
        let header = try JSONSerialization.data(withJSONObject: [
            "vision_language_adapter.w_out.weight": [
                "dtype": "BF16",
                "shape": [2, 2],
                "data_offsets": [0, 8]
            ]
        ])
        var headerLen = UInt64(header.count).littleEndian
        var fileData = Data()
        withUnsafeBytes(of: &headerLen) { fileData.append(contentsOf: $0) }
        fileData.append(header)
        fileData.append(contentsOf: [payloadTag, 2, 3, 4, 5, 6, 7, 8])
        try fileData.write(to: visDir.appendingPathComponent("vision_weights.safetensors"))
    }

    func testBF16PackUnpackAndSQLiteRoundTripParityWithin1e6() throws {
        let (sqlStore, rootDir) = try makeIsolatedCacheStore()
        try makeDummyVisionSidecar(in: rootDir, payloadTag: 0x11)

        let cache = Mistral5NanoVisionEmbeddingCache(maxRAMBytes: 64 * 1024 * 1024)
        let gw = 4
        let gh = 3
        let hs = Mistral5NanoVisionEncoder.textHiddenSize // 3,072
        let count = gw * gh * hs

        var rng = NanoSplitMix64(seed: 0x5151_2027_CAFE_7171)
        var rawRows = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let v = Float(rng.nextUnit() * 4.0 - 2.0)
            // Post-projector rows are canonicalized to BF16 (`roundBF16InPlace`) matching `nano_wide_init_from_f32`:
            rawRows[i] = Mistral5NanoVisionEmbeddingCache.bf16ToF32(
                Mistral5NanoVisionEmbeddingCache.f32ToBF16(v)
            )
        }
        let original = Mistral5NanoVisionOutput(
            gridWidth: gw,
            gridHeight: gh,
            hiddenSize: hs,
            rows: rawRows,
            timestamp: 1.5
        )

        let mediaBytes = Data((0..<1_024).map { UInt8($0 & 0xFF) })
        let key = Mistral5NanoVisionEncoder.computeMediaCacheDigest(
            mediaBytes: mediaBytes,
            packagesRoot: rootDir,
            rasterParamsTag: "kind=image|maxPix=2048",
            cache: cache
        )

        // 1. Initial lookup misses both RAM and SQLite `.visionEmbedding`:
        XCTAssertNil(cache.lookup(key: key, persistentStore: sqlStore))
        XCTAssertEqual(cache.misses, 1)

        // 2. Store into 64 MiB RAM LRU + SQLite `.visionEmbedding`, then hit RAM:
        cache.store(key: key, outputs: [original], persistentStore: sqlStore)
        XCTAssertEqual(cache.ramEntryCount, 1)
        let ramLoaded = try XCTUnwrap(cache.lookup(key: key, persistentStore: sqlStore))
        XCTAssertEqual(ramLoaded.count, 1)
        XCTAssertEqual(cache.ramHits, 1)

        var maxDiffRAM: Float = 0
        for i in 0..<count {
            let d = abs(ramLoaded[0].rows[i] - original.rows[i])
            if d > maxDiffRAM { maxDiffRAM = d }
        }
        XCTAssertEqual(maxDiffRAM, 0.0)
        XCTAssertLessThanOrEqual(maxDiffRAM, 1.5e-6)

        // 3. Clear 64 MiB RAM LRU and verify cold SQLite `.visionEmbedding` blob reload + repromotion into RAM:
        cache.clearRAM()
        XCTAssertEqual(cache.ramEntryCount, 0)
        XCTAssertEqual(cache.usedRAMBytes, 0)

        let diskLoaded = try XCTUnwrap(cache.lookup(key: key, persistentStore: sqlStore))
        XCTAssertEqual(diskLoaded.count, 1)
        XCTAssertEqual(cache.diskHits, 1)
        XCTAssertEqual(cache.ramEntryCount, 1)
        XCTAssertEqual(diskLoaded[0].gridWidth, gw)
        XCTAssertEqual(diskLoaded[0].gridHeight, gh)
        XCTAssertEqual(diskLoaded[0].hiddenSize, hs)
        XCTAssertEqual(diskLoaded[0].timestamp, 1.5)

        var maxDiffDisk: Float = 0
        for i in 0..<count {
            let d = abs(diskLoaded[0].rows[i] - original.rows[i])
            if d > maxDiffDisk { maxDiffDisk = d }
            // Also verify downstream BF16 wide-stream ingestion (`nano_wide_init_from_f32`) is 0-ULP bit-identical!
            XCTAssertEqual(
                Mistral5NanoVisionEmbeddingCache.f32ToBF16(diskLoaded[0].rows[i]),
                Mistral5NanoVisionEmbeddingCache.f32ToBF16(original.rows[i])
            )
        }
        XCTAssertEqual(maxDiffDisk, 0.0)
        XCTAssertLessThanOrEqual(maxDiffDisk, 1.5e-6)

        // Verify `TTDDCacheStore` metrics record `.visionEmbedding` (`id == "vision_embedding"`):
        let metrics = sqlStore.snapshotMetrics()
        let visStat = try XCTUnwrap(metrics.caches["vision_embedding"])
        XCTAssertEqual(visStat.entries, 1)
        XCTAssertGreaterThanOrEqual(visStat.hits, 2)
        XCTAssertEqual(visStat.misses, 1)
    }

    func testBoundedRAMLRUEvictsOldestEntriesCleanly() throws {
        // Use a small 256 KiB RAM budget (while verifying default constant == 64 MiB!) to test LRU eviction deterministically:
        XCTAssertEqual(Mistral5NanoVisionEmbeddingCache.defaultMaxRAMBytes, 64 * 1024 * 1024)
        let (sqlStore, _) = try makeIsolatedCacheStore()
        // Disable persistent fallback on `disabledStore` so `lookup` probes strictly RAM LRU residency!
        let disabledDir = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.v3-vis-dis-\(UUID().uuidString)", directoryHint: .isDirectory)
        addTeardownBlock { try? FileManager.default.removeItem(at: disabledDir) }
        let disabledStore = TTDDCacheStore(directory: disabledDir, quotaBytes: 1024, rank: 0, enabled: false)
        _ = sqlStore

        // Each 4x4x3072 BF16 entry costs `4 * 4 * 3072 * 2 = 98,304 B` (~96 KiB) + 104 B overhead -> max 2 fit in 256 KiB!
        let cache = Mistral5NanoVisionEmbeddingCache(maxRAMBytes: 256 * 1024)
        func makeOut(_ fill: Float) -> Mistral5NanoVisionOutput {
            let bf = Mistral5NanoVisionEmbeddingCache.bf16ToF32(
                Mistral5NanoVisionEmbeddingCache.f32ToBF16(fill)
            )
            return Mistral5NanoVisionOutput(
                gridWidth: 4,
                gridHeight: 4,
                hiddenSize: 3_072,
                rows: [Float](repeating: bf, count: 4 * 4 * 3_072),
                timestamp: nil
            )
        }

        cache.store(key: "k1", outputs: [makeOut(0.25)], persistentStore: disabledStore)
        cache.store(key: "k2", outputs: [makeOut(0.50)], persistentStore: disabledStore)
        XCTAssertEqual(cache.ramEntryCount, 2)
        XCTAssertLessThanOrEqual(cache.usedRAMBytes, 256 * 1024)

        // Touch `k1` so `k2` becomes LRU oldest, then insert `k3`: `k2` must be evicted while `k1` and `k3` remain!
        XCTAssertNotNil(cache.lookup(key: "k1", persistentStore: disabledStore))
        cache.store(key: "k3", outputs: [makeOut(0.75)], persistentStore: disabledStore)
        XCTAssertEqual(cache.ramEntryCount, 2)
        XCTAssertLessThanOrEqual(cache.usedRAMBytes, 256 * 1024)
        XCTAssertNil(cache.lookup(key: "k2", persistentStore: disabledStore), "LRU oldest k2 must be evicted")
        XCTAssertNotNil(cache.lookup(key: "k1", persistentStore: disabledStore), "MRU touched k1 must remain resident")
        XCTAssertNotNil(cache.lookup(key: "k3", persistentStore: disabledStore), "Newly inserted k3 must be resident")
    }

    func testCacheDigestSeparatesMediaBytesRasterParamsSidecarUpdatesAndSyntheticMilestoneTokens() throws {
        let (_, rootDir) = try makeIsolatedCacheStore()
        try makeDummyVisionSidecar(in: rootDir, payloadTag: 0x21)
        let cache = Mistral5NanoVisionEmbeddingCache()

        let imgA = Data([1, 2, 3, 4, 5, 6, 7, 8])
        let imgB = Data([1, 2, 3, 4, 5, 6, 7, 9])

        let keyA1 = Mistral5NanoVisionEncoder.computeMediaCacheDigest(
            mediaBytes: imgA, packagesRoot: rootDir, rasterParamsTag: "kind=pdf|edge=1024", cache: cache
        )
        let keyB1 = Mistral5NanoVisionEncoder.computeMediaCacheDigest(
            mediaBytes: imgB, packagesRoot: rootDir, rasterParamsTag: "kind=pdf|edge=1024", cache: cache
        )
        let keyA512 = Mistral5NanoVisionEncoder.computeMediaCacheDigest(
            mediaBytes: imgA, packagesRoot: rootDir, rasterParamsTag: "kind=pdf|edge=512", cache: cache
        )
        XCTAssertNotEqual(keyA1, keyB1, "Distinct media bytes must never collide")
        XCTAssertNotEqual(keyA1, keyA512, "Distinct raster params must never collide")

        // Mutate vision sidecar weights (and size) -> sidecarIdentityHash must auto-invalidate!
        let visFile = rootDir.appendingPathComponent("vision/vision_weights.safetensors")
        var updated = try Data(contentsOf: visFile)
        updated.append(contentsOf: [9, 9, 9, 9])
        try updated.write(to: visFile)
        let keyAAfterSidecarUpdate = Mistral5NanoVisionEncoder.computeMediaCacheDigest(
            mediaBytes: imgA, packagesRoot: rootDir, rasterParamsTag: "kind=pdf|edge=1024", cache: cache
        )
        XCTAssertNotEqual(keyA1, keyAAfterSidecarUpdate, "Vision sidecar modification must auto-invalidate digest")

        // Synthetic milestone tokens for prefix KV disambiguation must stay in `1_000 ..< vocabSize` and separate A vs B:
        let synA = Mistral5NanoVisionEncoder.syntheticMilestoneTokens(forMediaDigest: keyA1)
        let synB = Mistral5NanoVisionEncoder.syntheticMilestoneTokens(forMediaDigest: keyB1)
        XCTAssertEqual(synA.count, 4)
        XCTAssertNotEqual(synA, synB)
        XCTAssertTrue(synA.allSatisfy { $0 >= 1_000 && $0 < 262_144 })
    }
}
