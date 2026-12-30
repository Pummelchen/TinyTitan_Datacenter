import Core
import Darwin
import Foundation
import XCTest
import Transport
@testable import Mistral5Nano

final class Mistral5NanoRingCollectivesTests: XCTestCase {
    func testFourRankCollectivesOverInProcessRing() throws {
        let digest = Digest.sha256(Data("mistral-ring-collectives".utf8))
        let next = (0..<4).map { _ in FakeFrameChannel() }
        let previous = (0..<4).map { _ in FakeFrameChannel() }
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
                maxPayloadBytes: 4 << 20,
                forceFP32Wire: true)
        }
        let group = DispatchGroup()
        let errors = ErrorBox()
        for rank in 0..<4 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                do {
                    try transports[rank].performHandshake()
                    let collectives = Mistral5NanoRingCollectives(
                        transport: transports[rank])
                    let values = [Float](repeating: Float(rank + 1), count: 4)
                    let reduced = try collectives.allReduce(
                        values, layer: 0, phase: .attention)
                    guard reduced == [Float](repeating: 10, count: 4) else {
                        throw TestError.message("bad all-reduce \(reduced)")
                    }
                    let pair = try collectives.allReducePair(
                        values, values.map { $0 * 10 }, layer: 1,
                        phase: .attention)
                    guard pair.first == [Float](repeating: 10, count: 4),
                        pair.second == [Float](repeating: 100, count: 4)
                    else {
                        throw TestError.message("bad paired all-reduce \(pair)")
                    }
                    let batch = [Float](
                        repeating: Float(rank + 1), count: 64 * 3072)
                    let batchReduced = try collectives.allReduce(
                        batch, layer: 0xFF, phase: .attention)
                    guard batchReduced.count == batch.count,
                        batchReduced.allSatisfy({ $0 == 10 })
                    else {
                        throw TestError.message(
                            "bad batched embedding all-reduce")
                    }
                    let largeBatch = [Float](
                        repeating: Float(rank + 1), count: 256 * 3072)
                    let largeReduced = try collectives.allReduce(
                        largeBatch, layer: 0xFF, phase: .attention)
                    guard largeReduced.count == largeBatch.count,
                        largeReduced.allSatisfy({ $0 == 10 })
                    else {
                        throw TestError.message(
                            "bad large embedding all-reduce")
                    }
                    let query = try collectives.allGatherQueries(
                        [Float(rank), Float(rank) + 0.5])
                    guard query == [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]
                    else {
                        throw TestError.message("bad query gather \(query)")
                    }
                    let topK = try collectives.globalIndexerTopK(
                        [Mistral5NanoIndexerCandidate(
                            score: Float(4 - rank), position: rank)],
                        topK: 2)
                    guard topK == [0, 1] else {
                        throw TestError.message("bad indexer merge \(topK)")
                    }
                    let partial = Mistral5NanoSparsePartial(
                        attended: [Float](repeating: Float(rank), count: 1024),
                        lse: [Float](repeating: Float(rank + 1), count: 4))
                    let partials = try collectives.allGatherSparsePartials(partial)
                    guard partials.count == 4,
                        partials[rank].lse == partial.lse
                    else {
                        throw TestError.message("bad partial gather")
                    }
                    let logits = try collectives.allGatherLogits(
                        [Float(rank)])
                    guard logits == [0, 1, 2, 3] else {
                        throw TestError.message("bad logit gather \(logits)")
                    }
                    let longLogits = (0..<65536).map {
                        Float(($0 % 251) + rank * 1000)
                    }
                    let gatheredLogits = try collectives.allGatherLogits(longLogits)
                    guard gatheredLogits.count == 4 * 65536,
                        gatheredLogits[0] == 0,
                        gatheredLogits[65536] == 1000,
                        gatheredLogits[2 * 65536 + 123] == 2123,
                        gatheredLogits[3 * 65536] == 3000
                    else {
                        throw TestError.message("bad full-logit gather")
                    }
                    let argmax = try collectives.globalArgmax(
                        localLogits: [Float(rank), Float(rank) + 3])
                    guard argmax == 7 else {
                        throw TestError.message("bad distributed argmax \(argmax)")
                    }
                    let tiedArgmax = try collectives.globalArgmax(
                        localLogits: [5, 5])
                    guard tiedArgmax == 0 else {
                        throw TestError.message(
                            "bad distributed tie argmax \(tiedArgmax)")
                    }
                    let sparseStage = try collectives.gatherSparseStage(
                        localCandidates: [Mistral5NanoIndexerCandidate(
                            score: Float(4 - rank), position: rank)],
                        localQuery: [Float(rank), Float(rank) + 0.5],
                        topK: 2)
                    guard sparseStage.globalTopK == [0, 1],
                        sparseStage.allQueries
                            == [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]
                    else {
                        throw TestError.message("bad combined sparse gather")
                    }
                } catch {
                    errors.append("rank \(rank): \(error)")
                }
            }
        }
        XCTAssertEqual(group.wait(timeout: .now() + .seconds(20)), .success)
        for transport in transports { transport.close() }
        XCTAssertTrue(errors.values.isEmpty, errors.values.joined(separator: "\n"))
    }

    private enum TestError: Error, CustomStringConvertible {
        case message(String)
        var description: String {
            switch self {
            case .message(let message): return message
            }
        }
    }
}

private final class ErrorBox: @unchecked Sendable {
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

private final class FakeFrameChannel: FrameChannel, @unchecked Sendable {
    private struct Frame {
        let header: WireFrameHeader
        let payload: Data
    }

    private let lock = NSCondition()
    private var inbox: [Frame] = []
    private var closed = false
    var peer: FakeFrameChannel!

    var supportsNonBlockingInlineSend: Bool { false }

    func sendFrame(
        header: WireFrameHeader, payload: UnsafeRawPointer?
    ) throws {
        let data = payload.map {
            Data(bytes: $0, count: Int(header.payloadLength))
        } ?? Data()
        let target: FakeFrameChannel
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
                    operation: "fakeRing.recv", errno: ETIMEDOUT)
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
