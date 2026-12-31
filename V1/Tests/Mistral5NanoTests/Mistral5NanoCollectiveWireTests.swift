import Foundation
import XCTest
@testable import Mistral5Nano

final class Mistral5NanoCollectiveWireTests: XCTestCase {
    func testCandidateGatherRoundTripAndTopKMerge() throws {
        let lists = [
            [
                Mistral5NanoIndexerCandidate(score: 5, position: 0),
                Mistral5NanoIndexerCandidate(score: 3, position: 4),
            ],
            [Mistral5NanoIndexerCandidate(score: 6, position: 1)],
            [
                Mistral5NanoIndexerCandidate(score: 6, position: 2),
                Mistral5NanoIndexerCandidate(score: 4, position: 6),
            ],
            [Mistral5NanoIndexerCandidate(score: 2, position: 3)],
        ]
        let width = 3
        let payloads = try lists.map {
            try Mistral5NanoCollectiveWire.encodeCandidates($0, width: width)
        }
        let gathered = payloads.reduce(into: Data()) { $0.append($1) }
        let decoded = try Mistral5NanoCollectiveWire.decodeCandidates(
            gathered, ranks: 4, width: width)
        XCTAssertEqual(decoded.map(\.count), [2, 1, 2, 1])
        let merged = try Mistral5NanoTopKMerge.merge(decoded, topK: 3)
        XCTAssertEqual(merged, [0, 1, 2])
    }

    func testSparsePartialGatherRoundTrip() throws {
        let local = Mistral5NanoSparsePartial(
            attended: (0..<4096).map { Float($0 % 97) / 13 },
            lse: (0..<16).map { Float($0) / 3 })
        let payload = Mistral5NanoCollectiveWire.encodePartial(local)
        let gathered = payload + payload + payload + payload
        let decoded = try Mistral5NanoCollectiveWire.decodePartials(
            gathered, ranks: 4, headCount: 16, headDim: 256)
        XCTAssertEqual(decoded.count, 4)
        XCTAssertEqual(decoded[0].attended, local.attended)
        XCTAssertEqual(decoded[0].lse, local.lse)
    }
}
