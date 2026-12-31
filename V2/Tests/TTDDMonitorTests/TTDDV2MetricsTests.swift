import Foundation
import XCTest

@testable import TTDDMonitor

final class TTDDV2MetricsTests: XCTestCase {
    private func makeDirectory() throws -> URL {
        let url = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.monitor-v2-tests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    private func sample(updatedAt: Double = 1_000.0) -> TTDDV2MetricsFile {
        TTDDV2MetricsFile(
            rank: 0,
            pid: Int32(ProcessInfo.processInfo.processIdentifier),
            activeSessions: 16,
            waveMode: "2W",
            treeWidthV: 2,
            meanAcceptedTokens: 8.75,
            tier1HitPercent: 86.5,
            tier2HitPercent: 8.8,
            indexerTokens: 65_536,
            kvRamTokens: 42_752,
            nvmeGiBPerSecond: 1.55,
            iogpuMiB: 4_032.03125,
            footprintMiB: 5_020.0,
            swapoutsDelta: 0,
            swapinsDelta: 0,
            updatedAt: updatedAt
        )
    }

    private func options() -> MonitorRenderOptions {
        MonitorRenderOptions(
            tb4MaxBytesPerSecond: 10e9,
            ssdMaxBytesPerSecond: 1.5e9,
            pollIntervalSeconds: 1.0,
            historySeconds: 300,
            color: false,
            view: .v2,
            historyMetric: .pcpu,
            aneMaxGBs: 64,
            socMaxGBs: 100,
            theme: .neonGreen
        )
    }

    private func node(rank: Int, file: TTDDV2MetricsFile?, age: Double? = nil) -> NodeDisplay {
        NodeDisplay(
            rank: rank,
            hardware: nil,
            metrics: nil,
            linkAge: nil,
            latencyMilliseconds: nil,
            isLocal: rank == 0,
            cache: nil,
            kvDisk: nil,
            v2: file,
            v2AgeSeconds: age
        )
    }

    private func render(_ nodes: [NodeDisplay]) -> [String] {
        MonitorRenderer.render(
            nodes: nodes,
            histories: (0..<4).map { _ in NodeHistory(capacity: 2) },
            monthlyUsage: nil,
            servedModel: "mistral-5-nano-v2",
            columns: 160,
            rows: 30,
            options: options()
        )
    }

    func testSidecarDecodeOptionalFieldsFreshnessAndStaleRendering() throws {
        let directory = try makeDirectory()
        let now = Date().timeIntervalSince1970
        let json = """
        {
          "rank": 0,
          "pid": 42,
          "active_sessions": 16,
          "wave_mode": "2W",
          "tree_width_v": 2,
          "indexer_tokens": 65536,
          "kv_ram_tokens": 42752,
          "iogpu_mib": 4032.03125,
          "swapouts_delta": 0,
          "swapins_delta": 0,
          "updated_at": \(now)
        }
        """
        let path = directory.appendingPathComponent("ttdd-rank0.v2.metrics.json")
        try Data(json.utf8).write(to: path)
        let reader = TTDDV2MetricsReader(rank: 0, searchDirectoriesOverride: [directory])
        let snapshot = try XCTUnwrap(reader.latestSnapshot(nowEpoch: now + 1))
        XCTAssertNil(snapshot.file.meanAcceptedTokens)
        XCTAssertNil(snapshot.file.tier1HitPercent)
        XCTAssertNil(snapshot.file.nvmeGiBPerSecond)
        XCTAssertTrue(snapshot.isValid(maxima: .default), "\(snapshot.file)")
        XCTAssertEqual(reader.current(nowEpoch: now + 1)?.activeSessions, 16)
        XCTAssertNil(reader.current(nowEpoch: now + 10))

        let lines = render((0..<4).map { node(rank: $0, file: $0 == 0 ? snapshot.file : nil, age: 10) })
        let text = lines.joined(separator: "\n")
        XCTAssertTrue(text.contains("values=n/a"))
        XCTAssertFalse(text.contains("T1=100.0%"))
    }

    func testConfigMaximaAndValidation() throws {
        let configured = try MonitorDynamicConfig.decodeMerged(from: Data(#"{"v2":{"sessions_max":16,"indexer_tokens_max":65536,"kv_tokens_max":65536,"iogpu_max_mib":4096}}"#.utf8))
        XCTAssertEqual(configured.v2.sessionsMax, 16)
        XCTAssertEqual(configured.v2.indexerTokensMax, 65_536)
        XCTAssertEqual(configured.v2.kvTokensMax, 65_536)
        XCTAssertEqual(configured.v2.iogpuMaxMiB, 4_096)
        let defaults = try MonitorDynamicConfig.decodeMerged(from: MonitorDynamicConfig.defaultJSONData())
        XCTAssertEqual(defaults.v2, .default)
        XCTAssertEqual(defaults.v2.iogpuMaxMiB, 4_224)

        var idleK0 = sample()
        idleK0 = TTDDV2MetricsFile(
            rank: idleK0.rank, pid: idleK0.pid, activeSessions: 0,
            waveMode: "1W", treeWidthV: 1,
            meanAcceptedTokens: nil, tier1HitPercent: nil, tier2HitPercent: nil,
            indexerTokens: 0, kvRamTokens: 0, nvmeGiBPerSecond: nil,
            iogpuMiB: 4_160.0625, footprintMiB: 5_020.0,
            swapoutsDelta: 0, swapinsDelta: 0, updatedAt: idleK0.updatedAt)
        XCTAssertTrue(idleK0.isValid)

        var invalid = sample()
        invalid = TTDDV2MetricsFile(
            rank: invalid.rank, pid: invalid.pid, activeSessions: 17,
            waveMode: invalid.waveMode, treeWidthV: invalid.treeWidthV,
            meanAcceptedTokens: invalid.meanAcceptedTokens,
            tier1HitPercent: invalid.tier1HitPercent, tier2HitPercent: invalid.tier2HitPercent,
            indexerTokens: invalid.indexerTokens, kvRamTokens: invalid.kvRamTokens,
            nvmeGiBPerSecond: invalid.nvmeGiBPerSecond, iogpuMiB: invalid.iogpuMiB,
            footprintMiB: invalid.footprintMiB, swapoutsDelta: invalid.swapoutsDelta,
            swapinsDelta: invalid.swapinsDelta, updatedAt: invalid.updatedAt)
        XCTAssertFalse(invalid.isValid)
        XCTAssertTrue(sample().isValid)

        var noLookups = sample()
        noLookups = TTDDV2MetricsFile(
            rank: noLookups.rank, pid: noLookups.pid, activeSessions: noLookups.activeSessions,
            waveMode: noLookups.waveMode, treeWidthV: noLookups.treeWidthV,
            meanAcceptedTokens: nil, tier1HitPercent: nil, tier2HitPercent: nil,
            indexerTokens: noLookups.indexerTokens, kvRamTokens: noLookups.kvRamTokens,
            nvmeGiBPerSecond: nil, iogpuMiB: noLookups.iogpuMiB,
            footprintMiB: nil, swapoutsDelta: 0, swapinsDelta: 0, updatedAt: noLookups.updatedAt)
        XCTAssertTrue(noLookups.isValid)
        let text = render((0..<4).map { node(rank: $0, file: $0 == 0 ? noLookups : nil, age: 0) }).joined(separator: "\n")
        XCTAssertTrue(text.contains("accepted=n/a"))
        XCTAssertTrue(text.contains("T1=n/a"))
        XCTAssertFalse(text.contains("T1=100.0%"))
    }

    func testV2ViewLiveValuesAndUnavailableNodes() {
        let file = sample()
        let lines = render((0..<4).map { node(rank: $0, file: $0 == 0 ? file : nil, age: $0 == 0 ? 0.5 : nil) })
        let text = lines.joined(separator: "\n")
        XCTAssertTrue(text.contains("[HYPERPIPE-16]"))
        XCTAssertTrue(text.contains("Mistral 5 Nano V2") == false, "V2 view has its own title")
        XCTAssertTrue(text.contains("16s 2W V=2"))
        XCTAssertTrue(text.contains("accepted=8.75"))
        XCTAssertTrue(text.contains("T1=86.5%"))
        XCTAssertTrue(text.contains("T2=8.8%"))
        XCTAssertTrue(text.contains("IDX=65536"))
        XCTAssertTrue(text.contains("KV-RAM=42752"))
        XCTAssertTrue(text.contains("NVMe=1.55 GiB/s"))
        XCTAssertTrue(text.contains("IOGPU=4032.03 MiB"))
        XCTAssertTrue(text.contains("swap=0/0"))
        XCTAssertTrue(text.contains("values=n/a"))
    }

    func testNodeTelemetryV2RoundTripAndOldPayload() throws {
        let file = sample()
        let telemetry = NodeTelemetry(
            rank: 0, hostname: "node1", capturedAt: 1_000,
            hardware: HardwareSample(), ttdd: nil, cache: nil, kvDisk: nil,
            v2: file, v2AgeSeconds: 0.5)
        let data = try JSONEncoder().encode(telemetry)
        let decoded = try JSONDecoder().decode(NodeTelemetry.self, from: data)
        XCTAssertEqual(decoded.v2, file)
        XCTAssertEqual(decoded.v2AgeSeconds, 0.5)

        var object = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
        object.removeValue(forKey: "v2")
        object.removeValue(forKey: "v2AgeSeconds")
        let oldData = try JSONSerialization.data(withJSONObject: object)
        let old = try JSONDecoder().decode(NodeTelemetry.self, from: oldData)
        XCTAssertNil(old.v2)
        XCTAssertNil(old.v2AgeSeconds)
    }

    func testArgumentsAndModelDetection() throws {
        let parsed = try parseArguments(["--view", "v2", "--v2-metrics-file", "/tmp/v2.json"])
        XCTAssertEqual(parsed.view, .v2)
        XCTAssertEqual(parsed.v2MetricsFile, "/tmp/v2.json")
        XCTAssertEqual(
            TTDDMetricsReader.classifyServeArguments(["ttdd", "serve", "--engine", "mistral-v2"]),
            "mistral-5-nano-v2"
        )
        XCTAssertEqual(
            TTDDMetricsReader.classifyServeArguments(["ttdd", "serve", "--engine=mistral-v2"]),
            "mistral-5-nano-v2"
        )
    }
}
