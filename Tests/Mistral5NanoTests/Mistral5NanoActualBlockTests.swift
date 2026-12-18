import Foundation
import Darwin
import Metal
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoActualBlockTests: XCTestCase {
    func testActualFullModelLocalTimingWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let context = try MetalContext()
        let collectives = StubCollectives(rank: rank, worldSize: 4)
        let topLevel = try loader.loadTopLevel(rank: rank)
        let weights = try loader.loadAllBlocks(geometry: geometry)
        let cacheSlots = Int(
            ProcessInfo.processInfo.environment["MISTRAL5NANO_LOCAL_CACHE_SLOTS"]
                ?? "16") ?? 16
        let cache = loader.makeExpertCache(capacityPerBlock: cacheSlots)
        let fixedExperts =
            ProcessInfo.processInfo.environment["MISTRAL5NANO_LOCAL_FIXED_EXPERTS"] == "1"
        let moeBlock = try XCTUnwrap(geometry.blocks.first { block in
            if case .moe = block.ffn { return true }
            return false
        })
        let fixedRecord = try reader.readExpertRecord(
            kind: .routed, block: moeBlock.block, expert: 0)
        let expertProvider: (Int, Int) throws -> Data = fixedExperts
            ? { _, _ in fixedRecord }
            : { block, expert in
                try cache.record(block: block, expert: expert)
            }
        let model = try Mistral5NanoModel(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, context: context,
            expertRecordAt: expertProvider)
        print("MISTRAL_LOCAL_ALLOC model=\(context.device.currentAllocatedSize)")
        let firstStart = Date()
        _ = try model.forward(token: 0)
        print("MISTRAL_LOCAL_ALLOC after_first=\(context.device.currentAllocatedSize)")
        let firstSeconds = Date().timeIntervalSince(firstStart)
        let secondStart = Date()
        _ = try model.forward(token: 1)
        let secondSeconds = Date().timeIntervalSince(secondStart)
        let localTokens = Int(
            ProcessInfo.processInfo.environment["MISTRAL5NANO_LOCAL_TOKENS"]
                ?? "2") ?? 2
        var extraSeconds = 0.0
        for token in 2..<max(2, localTokens) {
            let start = Date()
            _ = try model.forward(token: token)
            extraSeconds += Date().timeIntervalSince(start)
        }
        print("MISTRAL_LOCAL_ALLOC after_second=\(context.device.currentAllocatedSize)")
        let statistics = cache.statistics
        print("MISTRAL_LOCAL_TIMING cacheSlots=\(cacheSlots) fixedExperts=\(fixedExperts) first=\(firstSeconds) second=\(secondSeconds) hits=\(statistics.hits) misses=\(statistics.misses)")
        if localTokens > 2 {
            print("MISTRAL_LOCAL_MULTI tokens=\(localTokens) extraSeconds=\(extraSeconds) hits=\(statistics.hits) misses=\(statistics.misses)")
        }
        XCTAssertGreaterThan(firstSeconds, 0)
        XCTAssertGreaterThan(secondSeconds, 0)
    }

    func testActualBlockTimingBreakdownWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoBlockLoader(reader: reader)
        let context = try MetalContext()
        let collectives = StubCollectives(rank: rank, worldSize: 4)
        let cache = Mistral5NanoModelLoader(reader: reader)
            .makeExpertCache(capacityPerBlock: 16)
        let fixedExperts =
            environment["MISTRAL5NANO_LOCAL_FIXED_EXPERTS"] == "1"
        var total = 0.0
        for block in geometry.blocks {
            let weights = try loader.load(block: block)
            let executor = try Mistral5NanoBlockExecutor(
                block: block, rank: rank, worldSize: 4, context: context)
            let streams = makeStreams()
            let fixedRecord: Data?
            if fixedExperts, case .moe = block.ffn {
                fixedRecord = try reader.readExpertRecord(
                    kind: .routed, block: block.block, expert: 0)
            } else {
                fixedRecord = nil
            }
            let recordAt: (Int) throws -> Data = fixedExperts
                ? { _ in fixedRecord! }
                : { expert in
                    try cache.record(block: block.block, expert: expert)
                }
            _ = try executor.forward(
                streams: streams, position: 0, weights: weights,
                collectives: collectives, expertRecordAt: recordAt)
            let start = Date()
            _ = try executor.forward(
                streams: streams, position: 1, weights: weights,
                collectives: collectives, expertRecordAt: recordAt)
            let seconds = Date().timeIntervalSince(start)
            total += seconds
            print("MISTRAL_BLOCK_TIMING block=\(block.block) mixer=\(block.mixer) ffn=\(String(describing: block.ffn)) second=\(seconds)")
        }
        print("MISTRAL_BLOCK_TIMING_TOTAL \(total)")
        XCTAssertGreaterThan(total, 0)
    }

    func testActualLMHeadTimingWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let context = try MetalContext()
        let topLevel = try loader.loadTopLevel(rank: rank)
        let readout = try Mistral5NanoFinalReadout()
        let lmHead = try Mistral5NanoLMHead(context: context)
        let streams = makeStreams()
        let hidden = try readout.read(
            streams: streams, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm)
        _ = try lmHead.localLogits(
            hidden: hidden, weights: topLevel.lmHead)
        let oldStart = Date()
        _ = try lmHead.localLogits(
            hidden: hidden, weights: topLevel.lmHead)
        let oldSeconds = Date().timeIntervalSince(oldStart)

        let fusedStart = Date()
        let command = try lmHead.makeCommandBuffer()
        let hiddenBuffer = try readout.encodeRead(
            streams: streams, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm, command: command)
        let logitsBuffer = try lmHead.encodeLocalLogits(
            hiddenBuffer: hiddenBuffer, weights: topLevel.lmHead,
            command: command)
        command.commit()
        command.waitUntilCompleted()
        let fusedSeconds = Date().timeIntervalSince(fusedStart)
        XCTAssertEqual(command.status, .completed)
        XCTAssertEqual(
            logitsBuffer.length,
            topLevel.lmHead.localRows * MemoryLayout<Float>.stride)
        print("MISTRAL_LMHEAD_TIMING old=\(oldSeconds) fused=\(fusedSeconds)")
        XCTAssertGreaterThan(oldSeconds, 0)
        XCTAssertGreaterThan(fusedSeconds, 0)
    }

    func testActualAllBlocksResidentTimingWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let modelLoader = Mistral5NanoModelLoader(reader: reader)
        let context = try MetalContext()
        let collectives = StubCollectives(rank: rank, worldSize: 4)
        let weights = try modelLoader.loadAllBlocks(geometry: geometry)
        let executors = try geometry.blocks.map { block in
            try Mistral5NanoBlockExecutor(
                block: block, rank: rank, worldSize: 4, context: context)
        }
        let cache = modelLoader.makeExpertCache(capacityPerBlock: 16)
        let embeddingBits = [UInt16](
            repeating: BF16.fromFloat(0.001),
            count: Mistral5NanoModelGeometry.hiddenSize)
        let streams = try Mistral5NanoResidualInitialization.initialStreams(
            embeddingBF16: embeddingBits.withUnsafeBytes { Data($0) })
        func runToken(_ token: Int) throws -> [Double] {
            var current = streams
            var times: [Double] = []
            for (index, block) in geometry.blocks.enumerated() {
                let recordAt: (Int) throws -> Data = { expert in
                    try cache.record(block: block.block, expert: expert)
                }
                let blockStart = Date()
                current = try executors[index].forward(
                    streams: current, position: token,
                    weights: weights[index], collectives: collectives,
                    expertRecordAt: recordAt)
                times.append(Date().timeIntervalSince(blockStart))
            }
            _ = current
            return times
        }
        _ = try runToken(0)
        let start = Date()
        let blockTimes = try runToken(1)
        let seconds = Date().timeIntervalSince(start)
        print("MISTRAL_ALL_RESIDENT_TIMING second=\(seconds) perblock_total=\(blockTimes.reduce(0, +)) max=\(blockTimes.max() ?? 0)")
        XCTAssertGreaterThan(seconds, 0)
    }

    func testActualExpertKernelTimingWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let moeBlock = try XCTUnwrap(geometry.blocks.first { block in
            if case .moe = block.ffn { return true }
            return false
        })
        let records = try (0..<10).map { expert in
            try reader.readExpertRecord(
                kind: .routed, block: moeBlock.block, expert: expert)
        }
        let sameRecords = [Data](repeating: records[0], count: 10)
        let context = try MetalContext()
        let kernel = try Mistral5NanoExpertKernel(context: context)
        let weights = [Float](repeating: 0.1, count: 10)
        let input = [Float](repeating: 0.01, count: 768)
        _ = try kernel.forwardTopK(
            records: records, weights: weights, input: input)
        let distinctStart = Date()
        _ = try kernel.forwardTopK(
            records: records, weights: weights, input: input)
        let distinctSeconds = Date().timeIntervalSince(distinctStart)
        _ = try kernel.forwardTopK(
            records: sameRecords, weights: weights, input: input)
        let sameStart = Date()
        _ = try kernel.forwardTopK(
            records: sameRecords, weights: weights, input: input)
        let sameSeconds = Date().timeIntervalSince(sameStart)
        print("MISTRAL_EXPERT_TIMING distinct=\(distinctSeconds) same=\(sameSeconds)")
        XCTAssertGreaterThan(distinctSeconds, 0)
        XCTAssertGreaterThan(sameSeconds, 0)
    }

    func testActualExpertRecordReadTimingWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let blocks = geometry.blocks.filter { block in
            if case .moe = block.ffn { return true }
            return false
        }
        let ids: [(block: Int, expert: Int)] = blocks.flatMap { block in
            (0..<10).map { (block.block, (block.block + $0 * 17) % 512) }
        }
        let sequentialStart = Date()
        for id in ids {
            _ = try reader.readExpertRecord(
                kind: .routed, block: id.block, expert: id.expert)
        }
        let sequentialSeconds = Date().timeIntervalSince(sequentialStart)

        final class ReadErrorBox: @unchecked Sendable {
            let lock = NSLock()
            var failure: Error?
            func set(_ error: Error) {
                lock.lock()
                failure = error
                lock.unlock()
            }
            func get() -> Error? {
                lock.lock()
                defer { lock.unlock() }
                return failure
            }
        }
        let errorBox = ReadErrorBox()
        let parallelStart = Date()
        DispatchQueue.concurrentPerform(iterations: ids.count) { index in
            do {
                let id = ids[index]
                _ = try reader.readExpertRecord(
                    kind: .routed, block: id.block, expert: id.expert)
            } catch {
                errorBox.set(error)
            }
        }
        let parallelSeconds = Date().timeIntervalSince(parallelStart)
        if let error = errorBox.get() {
            throw error
        }
        print("MISTRAL_EXPERT_READ_TIMING sequential=\(sequentialSeconds) parallel=\(parallelSeconds)")
        XCTAssertGreaterThan(sequentialSeconds, 0)
        XCTAssertGreaterThan(parallelSeconds, 0)
    }

    func testActualBF16GEMVShapeTimingWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["MISTRAL5NANO_PACKAGE_ROOT"] != nil
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let context = try MetalContext()
        let kernel = try Mistral5NanoBF16LinearKernel(context: context)
        let page = Int(getpagesize())
        let shapes = [
            (4, 3072), (18, 3072), (128, 3072), (256, 3072),
            (512, 3072), (768, 3072), (1024, 3072), (2304, 3072), (3072, 3072),
            (256, 3072), (1024, 1024), (768, 1024),
        ]
        for (rows, columns) in shapes {
            let byteCount = rows * columns * 2
            let allocation = ((byteCount + page - 1) / page) * page
            var pointer: UnsafeMutableRawPointer?
            let status = posix_memalign(&pointer, page, allocation)
            guard status == 0, let pointer else {
                throw Mistral5NanoMetalError.invalidBuffer("allocation failed")
            }
            memset(pointer, 0, allocation)
            let weights = Data(
                bytesNoCopy: pointer, count: byteCount,
                deallocator: .custom { pointer, _ in free(pointer) })
            let input = [Float](repeating: 0.01, count: columns)
            _ = try kernel.gemv(
                weights: weights, input: input, rows: rows, columns: columns)
            let start = Date()
            for _ in 0..<5 {
                _ = try kernel.gemv(
                    weights: weights, input: input, rows: rows, columns: columns)
            }
            let seconds = Date().timeIntervalSince(start) / 5
            print("MISTRAL_BF16_GEMV_TIMING rows=\(rows) cols=\(columns) seconds=\(seconds)")
        }
    }

    func testActualOneMillionContextCapacityWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let context = try MetalContext()
        let collectives = StubCollectives(rank: rank, worldSize: 4)
        let topLevel = try loader.loadTopLevel(rank: rank)
        let weights = try loader.loadAllBlocks(geometry: geometry)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try Mistral5NanoModel(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, context: context,
            kvCacheDirectory: directory,
            expertRecordAt: { block, expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block, expert: expert)
            })
        let modelResident = auditResidentBytes()
        let modelMetal = context.device.currentAllocatedSize
        let worldSize = 4
        let maximumRows = Mistral5NanoModelGeometry.contextLength / worldSize
        let sparseBlocks = geometry.blocks.filter { block in
            if case .sparseMQA = block.mixer { return true }
            return false
        }
        let maximumBytes = UInt64(maximumRows * 1024)
        for block in sparseBlocks {
            let file = directory.appendingPathComponent("block-\(block.block).kv")
            let handle = try FileHandle(forUpdating: file)
            try handle.truncate(atOffset: maximumBytes)
            try handle.close()
        }
        var keyStorages: [Mistral5NanoIndexerKeyStorage] = []
        keyStorages.reserveCapacity(sparseBlocks.count)
        for _ in sparseBlocks {
            let storage = try Mistral5NanoIndexerKeyStorage(
                device: context.device, maximumRows: maximumRows,
                initialCapacity: maximumRows)
            for _ in 0..<maximumRows {
                _ = try storage.reserveSlot()
            }
            XCTAssertEqual(storage.count, maximumRows)
            memset(storage.bf16Buffer.contents(), 0, maximumRows * 128 * 2)
            keyStorages.append(storage)
        }
        withExtendedLifetime((model, keyStorages)) {}
        let finalResident = auditResidentBytes()
        let finalMetal = context.device.currentAllocatedSize
        let indexerBytes = UInt64(sparseBlocks.count) * UInt64(maximumRows * 128 * 2)
        let kvBytes = UInt64(sparseBlocks.count) * maximumBytes
        print(
            "MISTRAL_1M_CAPACITY model_resident=\(modelResident ?? 0) "
                + "final_resident=\(finalResident ?? 0) "
                + "model_metal=\(modelMetal) final_metal=\(finalMetal) "
                + "indexer_bytes=\(indexerBytes) kv_file_bytes=\(kvBytes) "
                + "sparse_layers=\(sparseBlocks.count) rows=\(maximumRows)")
        XCTAssertEqual(sparseBlocks.count, 8)
        XCTAssertEqual(indexerBytes, 536_870_912)
        XCTAssertEqual(kvBytes, 2_147_483_648)
    }

    func testActualFullModelIOPathInvarianceWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let context = try MetalContext()
        let collectives = StubCollectives(rank: rank, worldSize: 4)
        let topLevel = try loader.loadTopLevel(rank: rank)
        let weights = try loader.loadAllBlocks(geometry: geometry)
        let cache = loader.makeExpertCache(capacityPerBlock: 1)
        var cachedModel: Mistral5NanoModel? = try Mistral5NanoModel(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, context: context,
            expertRecordAt: { block, expert in
                try cache.record(block: block, expert: expert)
            })
        let cachedLogits = try cachedModel!.forward(token: 0)
        let cacheStatistics = cache.statistics
        cachedModel = nil
        let directModel = try Mistral5NanoModel(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, context: context,
            expertRecordAt: { block, expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block, expert: expert)
            })
        let directLogits = try directModel.forward(token: 0)
        print(
            "MISTRAL_IO_INVARIANCE equal=\(cachedLogits == directLogits) "
                + "logits=\(cachedLogits.count) hits=\(cacheStatistics.hits) "
                + "misses=\(cacheStatistics.misses)")
        XCTAssertEqual(cachedLogits.count, 65_536)
        XCTAssertEqual(cachedLogits, directLogits)
    }

    func testActualOneMillionPositionDecodeWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let context = try MetalContext()
        let collectives = StubCollectives(rank: rank, worldSize: 4)
        let topLevel = try loader.loadTopLevel(rank: rank)
        let weights = try loader.loadAllBlocks(geometry: geometry)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try Mistral5NanoModel(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, context: context,
            kvCacheDirectory: directory,
            expertRecordAt: { block, expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block, expert: expert)
            })
        let position = Mistral5NanoModelGeometry.contextLength - 1
        try model.seedContextForAudit(position: position)
        let seededResident = auditResidentBytes()
        let start = Date()
        let token = try model.forwardGreedy(token: 0)
        let seconds = Date().timeIntervalSince(start)
        let finalResident = auditResidentBytes()
        print(
            "MISTRAL_1M_DECODE position=\(position) seconds=\(seconds) "
                + "token=\(token) seeded_resident=\(seededResident ?? 0) "
                + "final_resident=\(finalResident ?? 0) "
                + "metal=\(context.device.currentAllocatedSize)")
        XCTAssertGreaterThanOrEqual(token, 0)
        XCTAssertLessThan(token, 262_144)
    }

    func testActualMoEComponentTimingWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let block = try XCTUnwrap(geometry.blocks.first { candidate in
            if case .moe = candidate.ffn { return true }
            return false
        })
        let loader = Mistral5NanoBlockLoader(reader: reader)
        let blockWeights = try loader.load(block: block)
        guard case .moe(let weights) = blockWeights.ffn else {
            XCTFail("expected an MoE block")
            return
        }
        let record = try reader.readExpertRecord(
            kind: .routed, block: block.block, expert: 0)
        let records = [Data](repeating: record, count: 10)
        let shortcut = [Float](repeating: 0.01, count: 3072)
        let ffnInput = [Float](repeating: 0.02, count: 3072)
        let context = try MetalContext()
        let moe = try Mistral5NanoMoEFFN(context: context)
        let routed = try Mistral5NanoRoutedMoE(context: context)
        let shared = try Mistral5NanoClampedFFN(context: context)
        let repetitions = 4
        let routing = try moe.routing(weights: weights, shortcut: shortcut)
        func average(_ body: () throws -> Void) rethrows -> Double {
            let start = Date()
            for _ in 0..<repetitions {
                try body()
            }
            return Date().timeIntervalSince(start) / Double(repetitions)
        }
        let routeSeconds = try average {
            _ = try moe.routing(weights: weights, shortcut: shortcut)
        }
        let downSeconds = try average {
            _ = try routed.down(weights: weights.routed, input: shortcut)
        }
        let sharedSeconds = try average {
            _ = try shared.forward(input: ffnInput, weights: weights.shared)
        }
        let latent = [Float](repeating: 0.01, count: 768)
        let expertSeconds = try average {
            _ = try routed.routedExperts(
                latent: latent, routing: routing, records: records)
        }
        let finishSeconds = try average {
            _ = try routed.normAndUp(
                weights: weights.routed, latent: latent)
        }
        let combinedSeconds = try average {
            _ = try moe.forwardCombined(
                ffnInput: ffnInput, shortcut: shortcut, weights: weights,
                routing: routing, records: { records },
                allReduce: { $0 })
        }
        print(
            "MISTRAL_MOE_COMPONENT route=\(routeSeconds) "
                + "down=\(downSeconds) shared=\(sharedSeconds) "
                + "experts=\(expertSeconds) finish=\(finishSeconds) "
                + "combined=\(combinedSeconds)")
        XCTAssertGreaterThan(combinedSeconds, 0)
    }

    func testActualPrivateExpertMTLIOTimingWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let block = try XCTUnwrap(geometry.blocks.first { candidate in
            if case .moe = candidate.ffn { return true }
            return false
        })
        let topK = Mistral5NanoModelGeometry.topKExperts
        let experts = Array(0..<topK)
        let recordBytes = Int(Mistral5NanoLayout.expertRecordBytes)
        let records = try experts.map {
            try reader.readExpertRecord(
                kind: .routed, block: block.block, expert: $0)
        }
        let context = try MetalContext()
        let device = context.device
        let kernel = try Mistral5NanoExpertKernel(context: context)
        let descriptor = MTLIOCommandQueueDescriptor()
        descriptor.type = .concurrent
        descriptor.priority = .high
        guard let ioQueue = try? device.makeIOCommandQueue(descriptor: descriptor)
        else {
            throw XCTSkip("MTLIO queue unavailable")
        }
        let locations = try experts.map {
            try reader.expertRecordLocation(
                kind: .routed, block: block.block, expert: $0)
        }
        var handles: [URL: MTLIOFileHandle] = [:]
        for location in locations where handles[location.url] == nil {
            handles[location.url] = try device.makeIOFileHandle(url: location.url)
        }
        let privateBuffers = experts.map { _ in
            device.makeBuffer(
                length: recordBytes, options: .storageModePrivate)!
        }
        func loadPrivate() throws {
            guard let command = ioQueue.makeCommandBuffer() else {
                throw NSError(domain: "mtlio", code: 1)
            }
            for (index, location) in locations.enumerated() {
                command.load(
                    privateBuffers[index], offset: 0, size: recordBytes,
                    sourceHandle: handles[location.url]!,
                    sourceHandleOffset: location.offset)
            }
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .complete else {
                throw NSError(domain: "mtlio", code: 2)
            }
        }
        try loadPrivate()
        let weights = [Float](repeating: 0.1, count: topK)
        let input = [Float](repeating: 0.01, count: Mistral5NanoExpertWeights.w1Columns)
        let shared = try kernel.forwardTopK(
            records: records, weights: weights, input: input)
        let privateOut = try kernel.forwardTopK(
            recordBuffers: privateBuffers, weights: weights, input: input)
        let equal = shared == privateOut
        let repetitions = 10
        func measure(_ body: () throws -> Void) rethrows -> Double {
            let start = Date()
            for _ in 0..<repetitions { try body() }
            return Date().timeIntervalSince(start) / Double(repetitions)
        }
        let sharedSeconds = try measure {
            _ = try kernel.forwardTopK(
                records: records, weights: weights, input: input)
        }
        let privateSeconds = try measure {
            _ = try kernel.forwardTopK(
                recordBuffers: privateBuffers, weights: weights, input: input)
        }
        let loadSeconds = try measure { try loadPrivate() }
        print(
            "MISTRAL_PRIVATE_EXPERT shared=\(sharedSeconds) "
                + "private=\(privateSeconds) load=\(loadSeconds) equal=\(equal)")
        XCTAssertGreaterThan(sharedSeconds, 0)
    }

    func testActualGDPProjectionConcatTimingWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let block = try XCTUnwrap(geometry.blocks.first { candidate in
            if case .gdp = candidate.mixer, case .none = candidate.ffn {
                return true
            }
            return false
        })
        let loader = Mistral5NanoBlockLoader(reader: reader)
        let blockWeights = try loader.load(block: block)
        guard case .gdp(let attentionWeights) = blockWeights.attention else {
            XCTFail("expected a GDP block")
            return
        }
        let context = try MetalContext()
        let kernel = try Mistral5NanoBF16LinearKernel(context: context)
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        var input = [Float](repeating: 0.01, count: hidden)
        let inputBuffer = context.device.makeBuffer(
            bytes: &input, length: input.count * MemoryLayout<Float>.stride,
            options: .storageModeShared)!
        let rows = [
            attentionWeights.wq.count / 2 / hidden,
            attentionWeights.wk.count / 2 / hidden,
            attentionWeights.wv.count / 2 / hidden,
            attentionWeights.woGate.count / 2 / hidden,
            attentionWeights.wDecay.count / 2 / hidden,
            attentionWeights.wBeta.count / 2 / hidden,
        ]
        let totalRows = rows.reduce(0, +)
        var combined = Data()
        combined.reserveCapacity(totalRows * hidden * 2)
        combined.append(attentionWeights.wq)
        combined.append(attentionWeights.wk)
        combined.append(attentionWeights.wv)
        combined.append(attentionWeights.woGate)
        combined.append(attentionWeights.wDecay)
        combined.append(attentionWeights.wBeta)
        let outputBuffer = context.device.makeBuffer(
            length: totalRows * MemoryLayout<Float>.stride,
            options: .storageModeShared)!
        let repetitions = 20
        func measure(_ body: () throws -> Void) rethrows -> Double {
            let start = Date()
            for _ in 0..<repetitions { try body() }
            return Date().timeIntervalSince(start) / Double(repetitions)
        }
        let batch = try measure {
            let command = try kernel.makeCommandBuffer()
            _ = try kernel.encodeGEMVBatch(
                weights: [
                    attentionWeights.wq, attentionWeights.wk,
                    attentionWeights.wv, attentionWeights.woGate,
                    attentionWeights.wDecay, attentionWeights.wBeta,
                ],
                input: input, rows: rows, command: command)
            guard context.commitAndSpinWait(command) else {
                throw Mistral5NanoMetalError.commandFailed("batch command failed")
            }
        }
        let fused = try measure {
            let command = try kernel.makeCommandBuffer()
            try kernel.encodeGEMV(
                weights: combined, inputBuffer: inputBuffer,
                outputBuffer: outputBuffer, rows: totalRows,
                columns: hidden, command: command)
            guard context.commitAndSpinWait(command) else {
                throw Mistral5NanoMetalError.commandFailed("fused command failed")
            }
        }
        print(
            "MISTRAL_GDP_PROJECTION batch=\(batch) fused=\(fused) "
                + "rows=\(rows) totalRows=\(totalRows)")
    }

    func testActualGDPBlockComponentTimingWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let block = try XCTUnwrap(geometry.blocks.first { candidate in
            if case .gdp = candidate.mixer, case .none = candidate.ffn {
                return true
            }
            return false
        })
        let loader = Mistral5NanoBlockLoader(reader: reader)
        let blockWeights = try loader.load(block: block)
        guard case .gdp(let attentionWeights) = blockWeights.attention else {
            XCTFail("expected a GDP block")
            return
        }
        let streams = makeStreams()
        let context = try MetalContext()
        let decoder = try Mistral5NanoDecoderBlock(context: context)
        let gdp = try Mistral5NanoGDPAttention(context: context)
        let inputs = try decoder.readInputs(
            streams: streams, attention: blockWeights.wide.attention,
            shortcut: blockWeights.wide.shortcut)
        let update = try gdp.decode(
            input: inputs.mixer, weights: attentionWeights)
        _ = try decoder.writeUpdate(
            streams: streams, update: update,
            connection: blockWeights.wide.attention)
        let repetitions = 4
        func average(_ body: () throws -> Void) rethrows -> Double {
            let start = Date()
            for _ in 0..<repetitions {
                try body()
            }
            return Date().timeIntervalSince(start) / Double(repetitions)
        }
        let readSeconds = try average {
            _ = try decoder.readInputs(
                streams: streams, attention: blockWeights.wide.attention,
                shortcut: blockWeights.wide.shortcut)
        }
        let attentionSeconds = try average {
            _ = try gdp.decode(
                input: inputs.mixer, weights: attentionWeights)
        }
        let writeSeconds = try average {
            _ = try decoder.writeUpdate(
                streams: streams, update: update,
                connection: blockWeights.wide.attention)
        }
        print(
            "MISTRAL_GDP_COMPONENT read=\(readSeconds) "
                + "attention=\(attentionSeconds) write=\(writeSeconds) "
                + "sum=\(readSeconds + attentionSeconds + writeSeconds)")
        XCTAssertGreaterThan(attentionSeconds, 0)
    }

    private func auditResidentBytes() -> UInt64? {
        var info = mach_task_basic_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<mach_task_basic_info_data_t>.size
                / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(
                to: integer_t.self, capacity: Int(count)
            ) { rebound in
                task_info(
                    mach_task_self_,
                    task_flavor_t(MACH_TASK_BASIC_INFO),
                    rebound, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        return UInt64(info.resident_size)
    }

    func testActualNodeBlockExecutesWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoBlockLoader(reader: reader)
        let context = try MetalContext()
        let collectives = StubCollectives(rank: rank, worldSize: 4)
        let streams = makeStreams()

        let gdpBlock = geometry.blocks[0]
        let gdpExecutor = try Mistral5NanoBlockExecutor(
            block: gdpBlock, rank: rank, worldSize: 4, context: context)
        let gdpOutput = try gdpExecutor.forward(
            streams: streams, position: 0,
            weights: try loader.load(block: gdpBlock),
            collectives: collectives)
        XCTAssertEqual(gdpOutput.count, streams.count)
        assertFinite(gdpOutput)

        let sparseBlock = geometry.blocks[3]
        let sparseExecutor = try Mistral5NanoBlockExecutor(
            block: sparseBlock, rank: rank, worldSize: 4, context: context)
        let sparseWeights = try loader.load(block: sparseBlock)
        let recordAt: (Int) throws -> Data = { expert in
            try reader.readExpertRecord(
                kind: .routed, block: sparseBlock.block, expert: expert)
        }
        var sparseOutput = Data()
        for position in 0...rank {
            sparseOutput = try sparseExecutor.forward(
                streams: streams, position: position,
                weights: sparseWeights, collectives: collectives,
                expertRecordAt: recordAt)
        }
        XCTAssertEqual(sparseOutput.count, streams.count)
        assertFinite(sparseOutput)
    }

    func testAllFortyActualBlocksExecuteWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoBlockLoader(reader: reader)
        let context = try MetalContext()
        let collectives = StubCollectives(rank: rank, worldSize: 4)
        var streams = makeStreams()
        XCTAssertEqual(geometry.blocks.count, 40)
        for block in geometry.blocks {
            let executor = try Mistral5NanoBlockExecutor(
                block: block, rank: rank, worldSize: 4, context: context)
            let weights = try loader.load(block: block)
            let recordAt: (Int) throws -> Data = { expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block.block, expert: expert)
            }
            streams = try executor.forward(
                streams: streams, position: 0, weights: weights,
                collectives: collectives, expertRecordAt: recordAt)
            XCTAssertEqual(streams.count, Mistral5NanoModelGeometry.wideResidualStreams
                * Mistral5NanoModelGeometry.hiddenSize * 2)
            assertFinite(streams)
        }
    }

    func testActualFortyBlockReadoutAndLogitsWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let blockLoader = Mistral5NanoBlockLoader(reader: reader)
        let modelLoader = Mistral5NanoModelLoader(reader: reader)
        let context = try MetalContext()
        let collectives = StubCollectives(rank: rank, worldSize: 4)
        let topLevel = try modelLoader.loadTopLevel(rank: rank)
        let localEmbedding = try Mistral5NanoEmbedding.localEmbedding(
            token: 0, weights: topLevel.embedding)
        let embedding = try collectives.allReduce(
            localEmbedding, layer: 0xFF, phase: .attention)
        let embeddingBits = embedding.map { BF16.fromFloat($0) }
        var streams = try Mistral5NanoResidualInitialization.initialStreams(
            embeddingBF16: embeddingBits.withUnsafeBytes { Data($0) })
        for block in geometry.blocks {
            let executor = try Mistral5NanoBlockExecutor(
                block: block, rank: rank, worldSize: 4, context: context)
            let weights = try blockLoader.load(block: block)
            let recordAt: (Int) throws -> Data = { expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block.block, expert: expert)
            }
            streams = try executor.forward(
                streams: streams, position: 0, weights: weights,
                collectives: collectives, expertRecordAt: recordAt)
        }
        let readout = try Mistral5NanoFinalReadout()
        let hidden = try readout.read(
            streams: streams, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm)
        let lmHead = try Mistral5NanoLMHead(context: context)
        let localLogits = try lmHead.localLogits(
            hidden: hidden, weights: topLevel.lmHead)
        let command = try lmHead.makeCommandBuffer()
        let hiddenBuffer = try readout.encodeRead(
            streams: streams, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm, command: command)
        let logitsBuffer = try lmHead.encodeLocalLogits(
            hiddenBuffer: hiddenBuffer, weights: topLevel.lmHead,
            command: command)
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        let fusedPointer = logitsBuffer.contents().bindMemory(
            to: Float.self, capacity: localLogits.count)
        let fusedLogits = Array(UnsafeBufferPointer(
            start: fusedPointer, count: localLogits.count))
        XCTAssertEqual(fusedLogits, localLogits)
        let logits = try collectives.allGatherLogits(localLogits)
        XCTAssertEqual(logits.count, 65_536)
        XCTAssertTrue(logits.allSatisfy(\.isFinite))
    }

    func testActualMultiTokenBlockStateWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoBlockLoader(reader: reader)
        let context = try MetalContext()
        let collectives = StubCollectives(rank: rank, worldSize: 4)
        let streams = makeStreams()
        for blockIndex in [0, 3] {
            let block = geometry.blocks[blockIndex]
            let executor = try Mistral5NanoBlockExecutor(
                block: block, rank: rank, worldSize: 4, context: context)
            let weights = try loader.load(block: block)
            let recordAt: (Int) throws -> Data = { expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block.block, expert: expert)
            }
            for position in 0..<4 {
                let output = try executor.forward(
                    streams: streams, position: position, weights: weights,
                    collectives: collectives, expertRecordAt: recordAt)
                XCTAssertEqual(output.count, streams.count)
                assertFinite(output)
            }
        }
    }

    private func makeStreams() -> Data {
        let bits = [UInt16](
            repeating: BF16.fromFloat(0.001),
            count: Mistral5NanoModelGeometry.wideResidualStreams
                * Mistral5NanoModelGeometry.hiddenSize)
        return bits.withUnsafeBytes { Data($0) }
    }

    private func assertFinite(_ data: Data) {
        XCTAssertTrue(data.withUnsafeBytes { raw in
            (0..<(raw.count / 2)).allSatisfy { index in
                BF16.toFloat(raw.loadUnaligned(
                    fromByteOffset: index * 2, as: UInt16.self)).isFinite
            }
        })
    }

    private final class StubCollectives: Mistral5NanoCollectives {
        let rank: Int
        let worldSize: Int

        init(rank: Int, worldSize: Int) {
            self.rank = rank
            self.worldSize = worldSize
        }

        func allReduce(
            _ values: [Float], layer: Int, phase: Mistral5NanoReductionPhase
        ) throws -> [Float] {
            values
        }

        func allGatherQueries(_ local: [Float]) throws -> [Float] {
            Array(repeating: local, count: worldSize).flatMap { $0 }
        }

        func globalIndexerTopK(
            _ localCandidates: [Mistral5NanoIndexerCandidate], topK: Int
        ) throws -> [Int] {
            try Mistral5NanoTopKMerge.merge([localCandidates], topK: topK)
        }

        func allGatherSparsePartials(
            _ local: Mistral5NanoSparsePartial
        ) throws -> [Mistral5NanoSparsePartial] {
            Array(repeating: local, count: worldSize)
        }

        func allGatherLogits(_ local: [Float]) throws -> [Float] {
            local
        }
    }
}
