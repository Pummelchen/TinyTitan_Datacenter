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

    func testTimerPublishesUpdatedSnapshotWithinOneSecond() throws {
        let directory = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.v2-metrics-timer-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }

        let writer = V2MetricsWriter(rank: 1, directory: directory)
        writer.update(
            activeSessions: 3,
            waveMode: "1W",
            treeWidthV: 1,
            indexerTokens: 1_024,
            kvRamTokens: 2_048,
            iogpuMiB: 4_032.0,
            swapoutsDelta: 0,
            swapinsDelta: 0
        )
        let path = directory.appendingPathComponent("ttdd-rank1.v2.metrics.json")
        let deadline = Date().addingTimeInterval(1.2)
        var decoded: V2MetricsSnapshot?
        while Date() < deadline {
            if let data = try? Data(contentsOf: path),
               let snapshot = try? JSONDecoder().decode(V2MetricsSnapshot.self, from: data),
               snapshot.activeSessions == 3 {
                decoded = snapshot
                break
            }
            Thread.sleep(forTimeInterval: 0.05)
        }
        let snapshot = try XCTUnwrap(decoded, "0.25 s timer did not publish the updated snapshot within 1.2 s")
        XCTAssertEqual(snapshot.rank, 1)
        XCTAssertEqual(snapshot.waveMode, "1W")
        XCTAssertEqual(snapshot.kvRamTokens, 2_048)
    }
}
