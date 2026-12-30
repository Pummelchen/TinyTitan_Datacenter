import Foundation
import TTDDv3
import XCTest

final class V2MetricsWriterTests: XCTestCase {
    func testAtomicSidecarRoundTripWithUnmeasuredOptionals() throws {
        let directory = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.v2-metrics-writer-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }

        let writer = V2MetricsWriter(rank: 0, directory: directory)
        writer.update(
            activeSessions: 16,
            waveMode: "2W",
            treeWidthV: 2,
            meanAcceptedTokens: nil,
            tier1HitPercent: nil,
            tier2HitPercent: nil,
            indexerTokens: 65_536,
            kvRamTokens: 42_752,
            nvmeGiBPerSecond: nil,
            iogpuMiB: 4_032.03125,
            footprintMiB: nil,
            swapoutsDelta: 0,
            swapinsDelta: 0
        )
        writer.writeNow()
        let path = directory.appendingPathComponent("ttdd-rank0.v2.metrics.json")
        let data = try Data(contentsOf: path)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertNotNil(object["iogpu_mib"])
        XCTAssertNil(object["iogpu_m_i_b"])
        let decoder = JSONDecoder()
        let snapshot = try decoder.decode(V2MetricsSnapshot.self, from: data)
        XCTAssertEqual(snapshot.rank, 0)
        XCTAssertEqual(snapshot.activeSessions, 16)
        XCTAssertEqual(snapshot.waveMode, "2W")
        XCTAssertEqual(snapshot.treeWidthV, 2)
        XCTAssertNil(snapshot.meanAcceptedTokens)
        XCTAssertNil(snapshot.tier1HitPercent)
        XCTAssertNil(snapshot.nvmeGiBPerSecond)
        XCTAssertEqual(snapshot.indexerTokens, 65_536)
        XCTAssertEqual(snapshot.kvRamTokens, 42_752)
        XCTAssertEqual(snapshot.iogpuMiB, 4_032.03125)
        XCTAssertEqual(snapshot.swapoutsDelta, 0)
        XCTAssertEqual(snapshot.swapinsDelta, 0)
        XCTAssertGreaterThan(snapshot.updatedAt, 0)
        XCTAssertEqual(writer.snapshot()?.activeSessions, 16)
    }
}
