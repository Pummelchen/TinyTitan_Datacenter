import Core
import Darwin
import Foundation
import Transport
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoModelTests: XCTestCase {
    func testTwoBlockTrunkForwardAndPrefill() throws {
        let context = try MetalContext()
        let blocks = [
            Mistral5NanoModelGeometry.Block(
                block: 0, mixer: .gdp, ffn: .dense, sublayers: [0, 1]),
            Mistral5NanoModelGeometry.Block(
                block: 3, mixer: .sparseMQA, ffn: .moe, sublayers: [5, 6]),
        ]
        let weights = [makeGDPDenseWeights(), makeSparseMoEWeights()]
        let topLevel = Mistral5NanoTopLevelWeights(
            embedding: Mistral5NanoEmbeddingWeights(
                weightBF16: Data(count: 4 * 3072 * 2),
                localStart: 0, localRows: 4),
            lmHead: Mistral5NanoLMHeadWeights(
                weightBF16: Data(count: 4 * 3072 * 2),
                localStart: 0, localRows: 4),
            finalNorm: Data(count: 3072 * 2),
            finalReadLogit: Data(count: 6))
        let record = Data(count: Int(Mistral5NanoLayout.expertRecordBytes))
        let model = try Mistral5NanoModel(
            blocks: blocks, weights: weights, topLevel: topLevel,
            collectives: FakeCollectives(), context: context,
            expertRecordAt: { _, _ in record })
        let logits = try model.forward(token: 0)
        XCTAssertEqual(logits.count, 4)
        XCTAssertEqual(model.processedTokens, 1)
        XCTAssertTrue(logits.allSatisfy(\.isFinite))

        let prefilled = try model.prefill(tokens: [0, 0])
        XCTAssertEqual(prefilled.count, 4)
        XCTAssertEqual(model.processedTokens, 3)
        XCTAssertTrue(prefilled.allSatisfy(\.isFinite))

        model.reset()
        XCTAssertEqual(model.processedTokens, 0)
        let afterReset = try model.forward(token: 0)
        XCTAssertEqual(afterReset, logits)
    }

    func testGreedyGenerationLoop() throws {
        let context = try MetalContext()
        let blocks = [
            Mistral5NanoModelGeometry.Block(
                block: 0, mixer: .gdp, ffn: .dense, sublayers: [0, 1]),
            Mistral5NanoModelGeometry.Block(
                block: 3, mixer: .sparseMQA, ffn: .moe, sublayers: [5, 6]),
        ]
        let model = try Mistral5NanoModel(
            blocks: blocks,
            weights: [makeGDPDenseWeights(), makeSparseMoEWeights()],
            topLevel: Mistral5NanoTopLevelWeights(
                embedding: Mistral5NanoEmbeddingWeights(
                    weightBF16: Data(count: 4 * 3072 * 2),
                    localStart: 0, localRows: 4),
                lmHead: Mistral5NanoLMHeadWeights(
                    weightBF16: Data(count: 4 * 3072 * 2),
                    localStart: 0, localRows: 4),
                finalNorm: Data(count: 3072 * 2),
                finalReadLogit: Data(count: 6)),
            collectives: FakeCollectives(), context: context,
            expertRecordAt: { _, _ in
                Data(count: Int(Mistral5NanoLayout.expertRecordBytes))
            })
        let generated = try model.generate(
            promptTokens: [0], maxNewTokens: 2, eosID: 2)
        XCTAssertEqual(generated, [0, 0])
        XCTAssertEqual(model.processedTokens, 2)

        model.reset()
        let fullLogits = try model.prefill(tokens: [0])
        let firstExpected = try Mistral5NanoSampler.greedy(logits: fullLogits)
        let secondExpected = try Mistral5NanoSampler.greedy(
            logits: try model.forward(token: firstExpected))
        model.reset()
        let firstGreedy = try model.prefillGreedy(tokens: [0])
        let secondGreedy = try model.forwardGreedy(token: firstGreedy)
        XCTAssertEqual([firstGreedy, secondGreedy], [firstExpected, secondExpected])
        XCTAssertEqual(model.processedTokens, 2)
    }

    func testPrefillMatchesSequentialForwardLogits() throws {
        let context = try MetalContext()
        let blocks = [
            Mistral5NanoModelGeometry.Block(
                block: 0, mixer: .gdp, ffn: .dense, sublayers: [0, 1]),
            Mistral5NanoModelGeometry.Block(
                block: 3, mixer: .sparseMQA, ffn: .moe, sublayers: [5, 6]),
        ]
        let makeModel = {
            try Mistral5NanoModel(
                blocks: blocks,
                weights: [self.makeGDPDenseWeights(), self.makeSparseMoEWeights()],
                topLevel: Mistral5NanoTopLevelWeights(
                    embedding: Mistral5NanoEmbeddingWeights(
                        weightBF16: Data(count: 4 * 3072 * 2),
                        localStart: 0, localRows: 4),
                    lmHead: Mistral5NanoLMHeadWeights(
                        weightBF16: Data(count: 4 * 3072 * 2),
                        localStart: 0, localRows: 4),
                    finalNorm: Data(count: 3072 * 2),
                    finalReadLogit: Data(count: 6)),
                collectives: FakeCollectives(), context: context,
                expertRecordAt: { _, _ in
                    Data(count: Int(Mistral5NanoLayout.expertRecordBytes))
                })
        }
        let prefillModel = try makeModel()
        let sequentialModel = try makeModel()
        let tokens = (0..<65).map { $0 % 4 }
        let prefilled = try prefillModel.prefill(tokens: tokens)
        var sequential: [Float] = []
        for token in tokens {
            sequential = try sequentialModel.forward(token: token)
        }
        XCTAssertEqual(prefilled, sequential)
        XCTAssertEqual(prefillModel.processedTokens, tokens.count)
        XCTAssertEqual(sequentialModel.processedTokens, tokens.count)
    }

    func testContextLimitIsEnforced() throws {
        let context = try MetalContext()
        let blocks = [
            Mistral5NanoModelGeometry.Block(
                block: 0, mixer: .gdp, ffn: .dense, sublayers: [0, 1]),
            Mistral5NanoModelGeometry.Block(
                block: 3, mixer: .sparseMQA, ffn: .moe, sublayers: [5, 6]),
        ]
        let model = try Mistral5NanoModel(
            blocks: blocks,
            weights: [makeGDPDenseWeights(), makeSparseMoEWeights()],
            topLevel: Mistral5NanoTopLevelWeights(
                embedding: Mistral5NanoEmbeddingWeights(
                    weightBF16: Data(count: 4 * 3072 * 2),
                    localStart: 0, localRows: 4),
                lmHead: Mistral5NanoLMHeadWeights(
                    weightBF16: Data(count: 4 * 3072 * 2),
                    localStart: 0, localRows: 4),
                finalNorm: Data(count: 3072 * 2),
                finalReadLogit: Data(count: 6)),
            collectives: FakeCollectives(), context: context,
            contextLimit: 2,
            expertRecordAt: { _, _ in
                Data(count: Int(Mistral5NanoLayout.expertRecordBytes))
            })
        _ = try model.prefill(tokens: [0, 0])
        XCTAssertEqual(model.processedTokens, 2)
        XCTAssertThrowsError(try model.forward(token: 0))
        model.reset()
        XCTAssertEqual(model.processedTokens, 0)
        XCTAssertThrowsError(try model.prefill(tokens: [0, 0, 0]))
        XCTAssertEqual(model.processedTokens, 0)
    }

    func testFourRankTwoBlockModelOverInProcessRing() throws {
        let digest = Digest.sha256(Data("mistral-model-ring".utf8))
        let next = (0..<4).map { _ in ModelRingChannel() }
        let previous = (0..<4).map { _ in ModelRingChannel() }
        for rank in 0..<4 {
            next[rank].peer = previous[(rank + 1) % 4]
            previous[(rank + 1) % 4].peer = next[rank]
        }
        let transports = (0..<4).map { rank in
            BidirectionalRingTransport(
                rank: Rank(rawValue: UInt8(rank))!,
                clusterDigest: digest,
                sockNext: next[rank],
                sockPrev: previous[rank],
                maxPayloadBytes: 1 << 20,
                forceFP32Wire: true)
        }
        let blocks = [
            Mistral5NanoModelGeometry.Block(
                block: 0, mixer: .gdp, ffn: .dense, sublayers: [0, 1]),
            Mistral5NanoModelGeometry.Block(
                block: 3, mixer: .sparseMQA, ffn: .moe, sublayers: [5, 6]),
        ]
        let weights = [makeGDPDenseWeights(), makeSparseMoEWeights()]
        let record = Data(count: Int(Mistral5NanoLayout.expertRecordBytes))
        let contexts = try (0..<4).map { _ in try MetalContext() }
        let models = try (0..<4).map { rank in
            let topLevel = Mistral5NanoTopLevelWeights(
                embedding: Mistral5NanoEmbeddingWeights(
                    weightBF16: Data(count: 4 * 3072 * 2),
                    localStart: rank * 4, localRows: 4),
                lmHead: Mistral5NanoLMHeadWeights(
                    weightBF16: Data(count: 4 * 3072 * 2),
                    localStart: rank * 4, localRows: 4),
                finalNorm: Data(count: 3072 * 2),
                finalReadLogit: Data(count: 6))
            return try Mistral5NanoModel(
                blocks: blocks, weights: weights, topLevel: topLevel,
                collectives: Mistral5NanoRingCollectives(
                    transport: transports[rank]),
                context: contexts[rank],
                expertRecordAt: { _, _ in record })
        }
        let boxes = models.map { ModelHolder($0) }
        let group = DispatchGroup()
        let errors = ModelErrorBox()
        let results = ModelResultBox()
        for rank in 0..<4 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                do {
                    try transports[rank].performHandshake()
                    let logits = try boxes[rank].value.forward(token: 0)
                    let expected = try Mistral5NanoSampler.greedy(
                        logits: logits)
                    boxes[rank].value.reset()
                    let greedy = try boxes[rank].value.prefillGreedy(
                        tokens: [0])
                    guard greedy == expected else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "distributed greedy mismatch rank \(rank)")
                    }
                    results.set(rank, logits)
                } catch {
                    errors.append("rank \(rank): \(error)")
                }
            }
        }
        XCTAssertEqual(group.wait(timeout: .now() + .seconds(30)), .success)
        for transport in transports { transport.close() }
        XCTAssertTrue(errors.values.isEmpty, errors.values.joined(separator: "\n"))
        for rank in 0..<4 {
            let logits = try XCTUnwrap(results.value(rank))
            XCTAssertEqual(logits.count, 16)
            XCTAssertTrue(logits.allSatisfy(\.isFinite))
        }
    }

    private final class FakeCollectives: Mistral5NanoCollectives {
        let rank = 0
        let worldSize = 4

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

    private func makeWide() -> Mistral5NanoWideConnectionWeights {
        Mistral5NanoWideConnectionWeights(
            read: Mistral5NanoWideReadWeights(
                readLogit: Data(count: 6),
                normWeight: Data(count: 3072 * 2)),
            writeLogit: Data(count: 6),
            retentionLogit: Data(count: 6))
    }

    private func makeShortcut() -> Mistral5NanoWideReadWeights {
        Mistral5NanoWideReadWeights(
            readLogit: Data(count: 6),
            normWeight: Data(count: 3072 * 2))
    }

    private func makeGDPDenseWeights() -> Mistral5NanoLoadedBlockWeights {
        Mistral5NanoLoadedBlockWeights(
            block: 0,
            wide: Mistral5NanoBlockWideWeights(
                attention: makeWide(), ffn: makeWide(), shortcut: nil),
            attention: .gdp(Mistral5NanoGDPAttentionWeights(
                wq: Data(count: 768 * 3072 * 2),
                wk: Data(count: 2304 * 3072 * 2),
                wv: Data(count: 1152 * 3072 * 2),
                wo: Data(count: 3072 * 384 * 2),
                woGate: Data(count: 384 * 3072 * 2),
                qConv: Data(count: 768 * 4 * 2),
                kConv: Data(count: 2304 * 4 * 2),
                vConv: Data(count: 1152 * 4 * 2),
                wBeta: Data(count: 18 * 3072 * 2),
                wDecay: Data(count: 6 * 3072 * 2),
                aLog: Data(count: 6 * 2),
                dtBias: Data(count: 6 * 2),
                oNorm: Data(count: 384 * 2))),
            ffn: .dense(Mistral5NanoClampedFFNWeights(
                w1: Data(count: 3072 * 3072 * 2),
                w2: Data(count: 3072 * 3072 * 2),
                localIntermediateSize: 3072)))
    }

    private func makeSparseMoEWeights() -> Mistral5NanoLoadedBlockWeights {
        Mistral5NanoLoadedBlockWeights(
            block: 3,
            wide: Mistral5NanoBlockWideWeights(
                attention: makeWide(), ffn: makeWide(),
                shortcut: makeShortcut()),
            attention: .sparse(Mistral5NanoSparseMQAWeights(
                attention: Mistral5NanoSparseAttentionWeights(
                    wq: Data(count: 1024 * 3072 * 2),
                    wk: Data(count: 256 * 3072 * 2),
                    wv: Data(count: 256 * 3072 * 2),
                    wo: Data(count: 3072 * 1024 * 2)),
                indexer: Mistral5NanoIndexerWeights(
                    qInputNormWeight: Data(count: 3072 * 2),
                    qInputNormBias: Data(count: 3072 * 2),
                    wqB: Data(count: 512 * 3072 * 2),
                    wk: Data(count: 128 * 3072 * 2),
                    kNormWeight: Data(count: 128 * 2),
                    kNormBias: Data(count: 128 * 2),
                    weightsProj: Data(count: 4 * 3072 * 2)))),
            ffn: .moe(Mistral5NanoMoEFFNWeights(
                routed: Mistral5NanoRoutedMoEWeights(
                    gate: Data(count: 512 * 3072 * 2),
                    routerBiases: [Float](repeating: 0, count: 512),
                    down: Data(count: 768 * 3072 * 2),
                    latentNorm: Data(count: 768 * 2),
                    up: Data(count: 3072 * 768 * 2)),
                shared: Mistral5NanoClampedFFNWeights(
                    w1: Data(count: 1024 * 3072 * 2),
                    w2: Data(count: 3072 * 1024 * 2),
                    localIntermediateSize: 1024))))
    }
}

private final class ModelHolder: @unchecked Sendable {
    let value: Mistral5NanoModel
    init(_ value: Mistral5NanoModel) { self.value = value }
}

private final class ModelErrorBox: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String] = []
    func append(_ message: String) {
        lock.lock()
        storage.append(message)
        lock.unlock()
    }
    var values: [String] {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }
}

private final class ModelResultBox: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Int: [Float]] = [:]
    func set(_ rank: Int, _ logits: [Float]) {
        lock.lock()
        storage[rank] = logits
        lock.unlock()
    }
    func value(_ rank: Int) -> [Float]? {
        lock.lock()
        defer { lock.unlock() }
        return storage[rank]
    }
}

private final class ModelRingChannel: FrameChannel, @unchecked Sendable {
    private struct Frame {
        let header: WireFrameHeader
        let payload: Data
    }
    private let lock = NSCondition()
    private var inbox: [Frame] = []
    private var closed = false
    var peer: ModelRingChannel!
    var supportsNonBlockingInlineSend: Bool { false }

    func sendFrame(
        header: WireFrameHeader, payload: UnsafeRawPointer?
    ) throws {
        let data = payload.map {
            Data(bytes: $0, count: Int(header.payloadLength))
        } ?? Data()
        let target: ModelRingChannel
        lock.lock()
        let isClosed = closed
        target = peer
        lock.unlock()
        guard !isClosed else { throw TransportError.peerClosed }
        target.enqueue(Frame(header: header, payload: data))
    }

    func flushInlineTransfers() throws {}

    func recvFrame(
        expectedType: WireMessageType, expectedSequenceID: UInt64,
        expectedDigestPrefix: UInt64, expectedLayer: UInt8,
        expectedHop: UInt8, expectedLength: UInt32,
        payloadBuffer: UnsafeMutableRawPointer, expectedSenderRank: UInt8?
    ) throws -> WireFrameHeader {
        lock.lock()
        let deadline = Date().addingTimeInterval(10)
        while inbox.isEmpty && !closed {
            if !lock.wait(until: deadline) {
                lock.unlock()
                throw TransportError.ioFailed(
                    operation: "modelRing.recv", errno: ETIMEDOUT)
            }
        }
        guard !inbox.isEmpty else {
            lock.unlock()
            throw TransportError.peerClosed
        }
        let frame = inbox.removeFirst()
        lock.unlock()
        guard frame.header.messageType == expectedType.rawValue,
            frame.payload.count == Int(expectedLength)
        else {
            throw TransportError.unexpectedPayloadLength(
                expected: expectedLength, actual: UInt32(frame.payload.count))
        }
        if let expectedSenderRank,
            frame.header.senderRank != expectedSenderRank
        {
            throw TransportError.unexpectedSenderRank(
                expected: expectedSenderRank, actual: frame.header.senderRank)
        }
        frame.payload.copyBytes(
            to: payloadBuffer.assumingMemoryBound(to: UInt8.self),
            count: frame.payload.count)
        return frame.header
    }

    func close() {
        lock.lock()
        closed = true
        lock.broadcast()
        lock.unlock()
    }

    private func enqueue(_ frame: Frame) {
        lock.lock()
        if !closed {
            inbox.append(frame)
            lock.signal()
        }
        lock.unlock()
    }
}
