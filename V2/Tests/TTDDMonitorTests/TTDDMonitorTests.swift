import Darwin
import Foundation
import XCTest

import TB4Net
import TTDDMonitorNative

@testable import TTDDMonitor

// MARK: - Shared temp-directory helpers (NB-137)

private func makeMonitorTempDirectory(_ label: String) throws -> URL {
    let url = FileManager.default.temporaryDirectory
        .appending(
            path: "ttdd-monitor-tests-\(label)-\(UUID().uuidString)",
            directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

private func removeMonitorTempDirectories(_ urls: [URL]) {
    for url in urls {
        try? FileManager.default.removeItem(at: url)
    }
}

private func macBytes(_ text: String) -> [UInt8] {
    text.split(separator: ":").compactMap { UInt8($0, radix: 16) }
}

// MARK: - Telemetry frame encode/decode/oversized (NB-142, NB-150)

final class TelemetryFrameTests: XCTestCase {
    private func rawFrame(
        etherType: UInt16 = TelemetryFrame.etherType,
        magic: [UInt8] = TelemetryFrame.magic,
        version: UInt8 = TelemetryFrame.version,
        kind: UInt8 = 2,
        ttl: UInt8 = 2,
        origin: UInt8 = 1,
        sequence: UInt32 = 5,
        payloadLength: Int? = nil,
        payload: Data = Data("{}".utf8),
        srcMAC: [UInt8] = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]
    ) -> Data {
        var bytes: [UInt8] = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
        bytes.append(contentsOf: srcMAC)
        bytes.append(UInt8(etherType >> 8))
        bytes.append(UInt8(etherType & 0xFF))
        bytes.append(contentsOf: magic)
        bytes.append(version)
        bytes.append(kind)
        bytes.append(ttl)
        bytes.append(origin)
        bytes.append(UInt8(sequence & 0xFF))
        bytes.append(UInt8((sequence >> 8) & 0xFF))
        bytes.append(UInt8((sequence >> 16) & 0xFF))
        bytes.append(UInt8((sequence >> 24) & 0xFF))
        let length = payloadLength ?? payload.count
        bytes.append(UInt8(length & 0xFF))
        bytes.append(UInt8((length >> 8) & 0xFF))
        bytes.append(0)
        bytes.append(0)
        bytes.append(contentsOf: payload)
        return Data(bytes)
    }

    func testEncodeDecodeRoundTrip() throws {
        let payload = Data((0..<200).map { UInt8($0 % 251) })
        let frame = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 2, sequence: 7, payload: payload)
        let mac: [UInt8] = [0x36, 0x3D, 0x2F, 0x85, 0x0D, 0x00]
        guard let encoded = frame.encodeChecked(sourceMAC: mac) else {
            return XCTFail("encodeChecked failed for a valid frame")
        }
        XCTAssertEqual(
            encoded.count,
            TelemetryFrame.ethernetHeaderLength + TelemetryFrame.headerLength + payload.count)
        let decoded = try XCTUnwrap(TelemetryFrame.decode(encoded))
        XCTAssertEqual(decoded.kind, .sample)
        XCTAssertEqual(decoded.ttl, 2)
        XCTAssertEqual(decoded.originRank, 2)
        XCTAssertEqual(decoded.sequence, 7)
        XCTAssertEqual(decoded.payload, payload)
        XCTAssertEqual(decoded.sourceMAC, mac)
    }

    func testEncodeRejectsOversizedPayload() {
        // NB-142: a payload above the 8,984-byte jumbo limit must be refused,
        // never silently truncated into undecodable JSON.
        let huge = Data(count: TelemetryFrame.maxPayloadBytes + 1)
        let frame = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 1, sequence: 1, payload: huge)
        XCTAssertNil(frame.encodeChecked(sourceMAC: [0, 1, 2, 3, 4, 5]))
        XCTAssertTrue(frame.encode(sourceMAC: [0, 1, 2, 3, 4, 5]).isEmpty)
    }

    func testEncodeAcceptsMaximumPayload() throws {
        let payload = Data(count: TelemetryFrame.maxPayloadBytes)
        let frame = TelemetryFrame(
            kind: .sample, ttl: 1, originRank: 3, sequence: UInt32.max, payload: payload)
        guard let encoded = frame.encodeChecked(sourceMAC: [1, 2, 3, 4, 5, 6]) else {
            return XCTFail("max-size payload must encode")
        }
        let decoded = try XCTUnwrap(TelemetryFrame.decode(encoded))
        XCTAssertEqual(decoded.payload.count, TelemetryFrame.maxPayloadBytes)
        XCTAssertEqual(decoded.sequence, UInt32.max)
        XCTAssertEqual(decoded.ttl, 1)
    }

    func testEncodeRejectsBadSourceMAC() {
        let frame = TelemetryFrame(
            kind: .poll, ttl: 2, originRank: 0, sequence: 1, payload: Data())
        XCTAssertNil(frame.encodeChecked(sourceMAC: [1, 2, 3]))
    }

    func testDecodeRejectsBadEtherType() {
        XCTAssertNil(TelemetryFrame.decode(rawFrame(etherType: 0x88B5)))
    }

    func testDecodeRejectsBadMagic() {
        XCTAssertNil(TelemetryFrame.decode(rawFrame(magic: [1, 2, 3, 4])))
    }

    func testDecodeRejectsBadVersion() {
        XCTAssertNil(TelemetryFrame.decode(rawFrame(version: 2)))
    }

    func testDecodeRejectsUnknownKind() {
        XCTAssertNil(TelemetryFrame.decode(rawFrame(kind: 9)))
    }

    func testDecodeRejectsTruncatedFrame() {
        XCTAssertNil(TelemetryFrame.decode(Data(rawFrame().prefix(20))))
    }

    func testDecodeRejectsPayloadLengthBeyondBuffer() {
        // Header claims 500 payload bytes but only 10 are present.
        XCTAssertNil(
            TelemetryFrame.decode(rawFrame(payloadLength: 500, payload: Data(count: 10))))
    }

    func testDecodeAcceptsValidControlFrame() throws {
        let decoded = try XCTUnwrap(TelemetryFrame.decode(rawFrame()))
        XCTAssertEqual(decoded.kind, .sample)
        XCTAssertEqual(decoded.originRank, 1)
        XCTAssertEqual(decoded.sequence, 5)
        XCTAssertEqual(decoded.payload, Data("{}".utf8))
        XCTAssertEqual(decoded.sourceMAC, [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF])
    }
}

// MARK: - Telemetry ring authorization (NB-150)

final class TelemetryAuthorizationTests: XCTestCase {
    func testDirectNeighborAccepted() throws {
        // node1 (rank 0) clockwise endpoint (index 1) peers with node2 (rank 1);
        // node2's en2 MAC is the source of frames arriving on that link.
        let node2 = try XCTUnwrap(WebTransportTB4RingNode.find(nodeID: 2))
        let frame = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 1, sequence: 1, payload: Data(),
            sourceMAC: macBytes(node2.ccwMAC))
        XCTAssertTrue(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 0, endpointIndex: 1))
    }

    func testDirectNeighborWrongTTLRejected() throws {
        let node2 = try XCTUnwrap(WebTransportTB4RingNode.find(nodeID: 2))
        let frame = TelemetryFrame(
            kind: .sample, ttl: 1, originRank: 1, sequence: 1, payload: Data(),
            sourceMAC: macBytes(node2.ccwMAC))
        XCTAssertFalse(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 0, endpointIndex: 1))
    }

    func testRelayedOppositeNodeAcceptedAtTTL1() throws {
        let node2 = try XCTUnwrap(WebTransportTB4RingNode.find(nodeID: 2))
        // node3 (rank 2) is node1's opposite rank; a relayed frame arrives via
        // the direct peer's MAC with ttl decremented to 1.
        let frame = TelemetryFrame(
            kind: .sample, ttl: 1, originRank: 2, sequence: 1, payload: Data(),
            sourceMAC: macBytes(node2.ccwMAC))
        XCTAssertTrue(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 0, endpointIndex: 1))
    }

    func testRelayedOppositeNodeAtTTL2Rejected() throws {
        let node2 = try XCTUnwrap(WebTransportTB4RingNode.find(nodeID: 2))
        let frame = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 2, sequence: 1, payload: Data(),
            sourceMAC: macBytes(node2.ccwMAC))
        XCTAssertFalse(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 0, endpointIndex: 1))
    }

    func testSelfOriginRejected() throws {
        let node2 = try XCTUnwrap(WebTransportTB4RingNode.find(nodeID: 2))
        let frame = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 0, sequence: 1, payload: Data(),
            sourceMAC: macBytes(node2.ccwMAC))
        XCTAssertFalse(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 0, endpointIndex: 1))
    }

    func testUnknownSourceMACRejected() {
        let frame = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 1, sequence: 1, payload: Data(),
            sourceMAC: [0x01, 0x02, 0x03, 0x04, 0x05, 0x06])
        XCTAssertFalse(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 0, endpointIndex: 1))
    }

    func testMissingSourceMACRejected() {
        let frame = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 1, sequence: 1, payload: Data())
        XCTAssertFalse(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 0, endpointIndex: 1))
    }

    func testTTLAboveTwoRejected() throws {
        let node2 = try XCTUnwrap(WebTransportTB4RingNode.find(nodeID: 2))
        let frame = TelemetryFrame(
            kind: .sample, ttl: 3, originRank: 1, sequence: 1, payload: Data(),
            sourceMAC: macBytes(node2.ccwMAC))
        XCTAssertFalse(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 0, endpointIndex: 1))
    }

    func testRankOutOfRangeRejected() throws {
        let node2 = try XCTUnwrap(WebTransportTB4RingNode.find(nodeID: 2))
        let frame = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 1, sequence: 1, payload: Data(),
            sourceMAC: macBytes(node2.ccwMAC))
        XCTAssertFalse(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 4, endpointIndex: 1))
        let bogusOrigin = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 9, sequence: 1, payload: Data(),
            sourceMAC: macBytes(node2.ccwMAC))
        XCTAssertFalse(
            TelemetryFrame.isAuthorizedRingFrame(bogusOrigin, localRank: 0, endpointIndex: 1))
    }

    func testWrongEndpointPeerRejected() throws {
        // node4's MAC does not match node1's clockwise peer (node2).
        let node4 = try XCTUnwrap(WebTransportTB4RingNode.find(nodeID: 4))
        let frame = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 3, sequence: 1, payload: Data(),
            sourceMAC: macBytes(node4.ccwMAC))
        XCTAssertFalse(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 0, endpointIndex: 1))
    }

    func testInvalidEndpointIndexRejected() throws {
        let node2 = try XCTUnwrap(WebTransportTB4RingNode.find(nodeID: 2))
        let frame = TelemetryFrame(
            kind: .sample, ttl: 2, originRank: 1, sequence: 1, payload: Data(),
            sourceMAC: macBytes(node2.ccwMAC))
        XCTAssertFalse(
            TelemetryFrame.isAuthorizedRingFrame(frame, localRank: 0, endpointIndex: 5))
    }
}

// MARK: - Telemetry seen-cache dedup (NB-150)

final class TelemetrySeenCacheTests: XCTestCase {
    func testDeduplicatesOriginAndSequence() {
        let cache = TelemetrySeenCache()
        XCTAssertTrue(cache.claim(kind: 2, origin: 1, sequence: 1))
        XCTAssertFalse(cache.claim(kind: 2, origin: 1, sequence: 1))
        XCTAssertTrue(cache.claim(kind: 2, origin: 1, sequence: 2))
        XCTAssertTrue(cache.claim(kind: 3, origin: 1, sequence: 1))
        XCTAssertTrue(cache.claim(kind: 2, origin: 2, sequence: 1))
    }
}

// MARK: - NodeTelemetry Codable + build skew (NB-142)

final class NodeTelemetryCodingTests: XCTestCase {
    func testRoundTrip() throws {
        let telemetry = NodeTelemetry(
            rank: 2,
            hostname: "node3",
            capturedAt: 1_700_000_000,
            hardware: HardwareSample(
                pcpuUsage: 0.25, gpuUtilization: 0.5, ramTotal: 16 << 30,
                ramUsed: 8 << 30, gpuAvailable: true, memoryAvailable: true),
            ttdd: nil,
            ttddAgeSeconds: 1.5,
            cache: nil,
            kvDisk: nil)
        let data = try JSONEncoder().encode(telemetry)
        let decoded = try JSONDecoder().decode(NodeTelemetry.self, from: data)
        XCTAssertEqual(decoded.rank, 2)
        XCTAssertEqual(decoded.hostname, "node3")
        XCTAssertEqual(decoded.capturedAt, 1_700_000_000)
        XCTAssertEqual(decoded.ttddAgeSeconds, 1.5)
        XCTAssertEqual(decoded.hardware.pcpuUsage, 0.25, accuracy: 1e-9)
        XCTAssertTrue(decoded.hardware.gpuAvailable)
        XCTAssertEqual(decoded.hardware.ramTotal, 16 << 30)
        XCTAssertNil(decoded.ttdd)
        XCTAssertNil(decoded.cache)
        XCTAssertNil(decoded.kvDisk)
    }

    func testBuildSkewTolerantDecode() throws {
        // NB-142: an agent build that omits optional telemetry metadata keys
        // must still decode; rank and hardware stay required.
        let json = """
            {"rank": 1, "hardware": {"pcpuUsage": 0.5, "memoryAvailable": true, \
            "ramTotal": 8589934592, "ramUsed": 4294967296}}
            """
        let decoded = try JSONDecoder().decode(NodeTelemetry.self, from: Data(json.utf8))
        XCTAssertEqual(decoded.rank, 1)
        XCTAssertEqual(decoded.hostname, "")
        XCTAssertEqual(decoded.capturedAt, 0)
        XCTAssertNil(decoded.ttddAgeSeconds)
        XCTAssertNil(decoded.ttdd)
        XCTAssertNil(decoded.cache)
        XCTAssertNil(decoded.kvDisk)
        XCTAssertEqual(decoded.hardware.pcpuUsage, 0.5, accuracy: 1e-9)
        XCTAssertTrue(decoded.hardware.memoryAvailable)
        XCTAssertEqual(decoded.hardware.ramTotal, 8589934592)
    }

    func testMissingRankStillRejected() {
        let json = #"{"hostname": "node2", "hardware": {}}"#
        XCTAssertThrowsError(
            try JSONDecoder().decode(NodeTelemetry.self, from: Data(json.utf8)))
    }
}

// MARK: - HardwareSample Codable skew + ANE fallback (NB-142, NB-143)

final class HardwareSampleTests: XCTestCase {
    func testDecodeMissingFieldsUseDefaults() throws {
        let decoded = try JSONDecoder().decode(HardwareSample.self, from: Data("{}".utf8))
        XCTAssertEqual(decoded.pcpuUsage, 0)
        XCTAssertNil(decoded.socBandwidthGBs)
        XCTAssertNil(decoded.socBandwidthAvailable)
        XCTAssertNil(decoded.diskTotalBytes)
        XCTAssertNil(decoded.diskFreeBytes)
        XCTAssertFalse(decoded.gpuAvailable)
        XCTAssertFalse(decoded.ioReportAvailable)
        XCTAssertFalse(decoded.networkAvailable)
        XCTAssertEqual(decoded.ramTotal, 0)
    }

    func testDecodePartialSkewPayload() throws {
        let json = """
            {"pcpuUsage": 0.75, "ramTotal": 17179869184, "ramUsed": 8589934592, \
            "socBandwidthAvailable": true, "socBandwidthGBs": 42.5}
            """
        let decoded = try JSONDecoder().decode(HardwareSample.self, from: Data(json.utf8))
        XCTAssertEqual(decoded.pcpuUsage, 0.75, accuracy: 1e-9)
        XCTAssertEqual(decoded.ecpuUsage, 0)
        XCTAssertEqual(decoded.ramTotal, 17179869184)
        XCTAssertEqual(decoded.ramUsed, 8589934592)
        XCTAssertEqual(try XCTUnwrap(decoded.socBandwidthGBs), 42.5, accuracy: 1e-9)
        XCTAssertEqual(decoded.socBandwidthAvailable, true)
        XCTAssertFalse(decoded.gpuAvailable)
    }

    func testAneUsageRatioPreferenceOrder() throws {
        // PMP residency wins when positive.
        let pmp = HardwareSample(aneUtilization: 0.4, aneUtilizationAvailable: true)
        XCTAssertEqual(try XCTUnwrap(pmp.aneUsageRatio(maxBandwidthGBs: 64)), 0.4, accuracy: 1e-9)
        // Zero PMP residency must not suppress the power fallback.
        let zeroPmpWithPower = HardwareSample(
            anePower: 4.0, aneUtilization: 0.0, aneUtilizationAvailable: true)
        XCTAssertEqual(
            try XCTUnwrap(zeroPmpWithPower.aneUsageRatio(maxBandwidthGBs: 64)), 0.5, accuracy: 1e-9)
        // Bandwidth fallback against the configured ceiling.
        let bandwidth = HardwareSample(aneBandwidthGBs: 32.0, aneBandwidthAvailable: true)
        XCTAssertEqual(
            try XCTUnwrap(bandwidth.aneUsageRatio(maxBandwidthGBs: 64)), 0.5, accuracy: 1e-9)
        // No signal at all: unavailable, not a confident 0%.
        XCTAssertNil(HardwareSample().aneUsageRatio(maxBandwidthGBs: 64))
        // Positive-residency PMP with no other signal reports the PMP value.
        let zeroPmpOnly = HardwareSample(aneUtilization: 0.0, aneUtilizationAvailable: true)
        XCTAssertEqual(
            try XCTUnwrap(zeroPmpOnly.aneUsageRatio(maxBandwidthGBs: 64)), 0.0, accuracy: 1e-9)
    }

    func testTB4TotalBytesPerSecond() {
        let sample = HardwareSample(tb4RxBytesPerSecond: 1e9, tb4TxBytesPerSecond: 2e9)
        XCTAssertEqual(sample.tb4TotalBytesPerSecond, 3e9, accuracy: 1.0)
    }
}

// MARK: - History timestamp windowing (NB-139)

final class MetricHistoryTests: XCTestCase {
    func testWindowDropsOldSamplesByTimestamp() {
        var history = MetricHistory(capacity: 100, windowSeconds: 10)
        for second in 0...20 {
            history.append(Double(second), at: Double(second))
        }
        // cutoff = 20 - 10 = 10; timestamps below the cutoff drop → t=10...20 remain.
        XCTAssertEqual(history.values.count, 11)
        XCTAssertEqual(history.values.first, 10)
        XCTAssertEqual(history.values.last, 20)
    }

    func testCapacityBound() {
        var history = MetricHistory(capacity: 5)
        for index in 0..<10 {
            history.append(Double(index))
        }
        XCTAssertEqual(history.values, [5, 6, 7, 8, 9])
    }

    func testWindowKeepsAtLeastTwoRecent() {
        var history = MetricHistory(capacity: 50, windowSeconds: 1.0)
        for second in 0..<10 {
            history.append(Double(second), at: Double(second))
        }
        XCTAssertGreaterThanOrEqual(history.values.count, 2)
    }

    func testResetClearsValues() {
        var history = MetricHistory(capacity: 8, windowSeconds: 5)
        history.append(1, at: 100)
        history.append(2, at: 101)
        history.reset()
        XCTAssertTrue(history.values.isEmpty)
    }

    func testNodeHistoryWindowSecondsPlumbing() {
        // NB-139: NodeHistory must forward the configured window to every metric.
        var node = NodeHistory(capacity: 10, windowSeconds: 5)
        node.pcpu.append(0.1, at: 1000)
        node.pcpu.append(0.2, at: 1001)
        node.pcpu.append(0.3, at: 1010)
        // cutoff = 1005 drops t=1000; the two-most-recent floor keeps t=1001.
        XCTAssertEqual(node.pcpu.values, [0.2, 0.3])
    }
}

final class SparklineTests: XCTestCase {
    func testRenderRowsCountAndWidth() {
        let rows = Sparkline.renderRows(values: [0.1, 0.5, 1.0], width: 10, scale: 1.0, rows: 2)
        XCTAssertEqual(rows.count, 2)
        for row in rows {
            XCTAssertEqual(row.count, 10)
        }
    }

    func testRenderSingleRow() {
        let line = Sparkline.render(values: [0.0, 0.25, 0.75, 1.0], width: 4, scale: 1.0)
        XCTAssertEqual(line.count, 4)
    }

    func testEmptyValuesRenderBlank() {
        let rows = Sparkline.renderRows(values: [], width: 6, scale: nil, rows: 3)
        XCTAssertEqual(rows.count, 3)
        for row in rows {
            XCTAssertEqual(row, "      ")
        }
    }
}

// MARK: - Deadline-based tick scheduling (NB-139)

final class MonitorDeadlineTests: XCTestCase {
    func testNormalCadenceAdvancesByOneInterval() {
        let schedule = advanceMonitorDeadline(
            previousDeadlineNs: 1_000, nowNs: 1_000, intervalNs: 1_000_000_000)
        XCTAssertEqual(schedule.nextDeadlineNs, 1_000_001_000)
        XCTAssertGreaterThanOrEqual(schedule.waitSeconds, 0.025 - 1e-9)
        XCTAssertLessThanOrEqual(schedule.waitSeconds, 1.0 + 1e-9)
    }

    func testOverrunSkipsAheadWithoutZeroWait() {
        // A tick that overran 10+ intervals must jump to a future boundary and
        // never return a zero/negative wait (100% CPU burn regression).
        let now: UInt64 = 10_500_000_000
        let schedule = advanceMonitorDeadline(
            previousDeadlineNs: 0, nowNs: now, intervalNs: 1_000_000_000)
        XCTAssertGreaterThan(schedule.nextDeadlineNs, now)
        XCTAssertGreaterThanOrEqual(schedule.waitSeconds, 0.025 - 1e-9)
    }

    func testMinimumFloorApplies() {
        let now: UInt64 = 1_000_000_000
        // candidate deadline 1.01e9 < minTarget 1.025e9 → wait floored at 25 ms.
        let schedule = advanceMonitorDeadline(
            previousDeadlineNs: now - 990_000_000, nowNs: now, intervalNs: 1_000_000_000)
        XCTAssertEqual(schedule.waitSeconds, 0.025, accuracy: 1e-9)
        XCTAssertEqual(schedule.nextDeadlineNs, 1_010_000_000)
    }

    func testWaitNeverBelowFloorAcrossIrregularCadence() {
        var previous: UInt64 = 0
        let interval: UInt64 = 500_000_000
        for step in 0..<200 {
            let now = UInt64(step) * 37_000_000
            let schedule = advanceMonitorDeadline(
                previousDeadlineNs: previous, nowNs: now, intervalNs: interval)
            XCTAssertGreaterThanOrEqual(
                schedule.waitSeconds, 0.025 - 1e-9, "step \(step) wait too small")
            XCTAssertGreaterThan(schedule.nextDeadlineNs, now, "step \(step) deadline behind")
            previous = schedule.nextDeadlineNs
        }
    }
}

// MARK: - Escape-sequence parsing (NB-146)

final class TerminalInputTests: XCTestCase {
    func testBareEscapeQuits() {
        let action = Terminal.consumeInputAction([27])
        XCTAssertEqual(action.key, 27)
        XCTAssertEqual(action.consumed, 1)
    }

    func testPlainKeysPassThrough() {
        XCTAssertEqual(Terminal.consumeInputAction([113]).key, 113)  // q
        XCTAssertEqual(Terminal.consumeInputAction([110]).key, 110)  // n
        XCTAssertEqual(Terminal.consumeInputAction([99]).key, 99)    // c
        XCTAssertEqual(Terminal.consumeInputAction([3]).key, 3)      // Ctrl-C
    }

    func testAltChordSwallowedWithoutQuitting() {
        let action = Terminal.consumeInputAction([27, 113])  // Alt+q
        XCTAssertNil(action.key)
        XCTAssertEqual(action.consumed, 2)
    }

    func testArrowKeysDoNotQuit() {
        for ending in [UInt8(0x41), 0x42, 0x43, 0x44] {  // A B C D
            let action = Terminal.consumeInputAction([27, 0x5B, ending])
            XCTAssertNil(action.key)
            XCTAssertEqual(action.consumed, 3)
        }
    }

    func testCSIWithParametersSwallowed() {
        // ESC [ 1 ; 5 A
        let action = Terminal.consumeInputAction([27, 0x5B, 0x31, 0x3B, 0x35, 0x41])
        XCTAssertNil(action.key)
        XCTAssertEqual(action.consumed, 6)
    }

    func testSS3FunctionKeysSwallowed() {
        let action = Terminal.consumeInputAction([27, 0x4F, 0x50])  // ESC O P (F1)
        XCTAssertNil(action.key)
        XCTAssertEqual(action.consumed, 3)
    }

    func testIncompleteSequencesSwallowed() {
        let csi = Terminal.consumeInputAction([27, 0x5B])
        XCTAssertNil(csi.key)
        XCTAssertEqual(csi.consumed, 2)
        let empty = Terminal.consumeInputAction([])
        XCTAssertNil(empty.key)
        XCTAssertEqual(empty.consumed, 0)
    }

    func testInvalidCSIIntermediateSwallowed() {
        let action = Terminal.consumeInputAction([27, 0x5B, 0x07])
        XCTAssertNil(action.key)
        XCTAssertEqual(action.consumed, 2)
    }
}

// MARK: - Cache metrics freshness (NB-136)

final class CacheMetricsReaderTests: XCTestCase {
    private var tempDirectories: [URL] = []

    override func tearDown() {
        removeMonitorTempDirectories(tempDirectories)
        tempDirectories.removeAll()
    }

    private func writeCacheFile(
        _ directory: URL,
        rank: Int,
        updatedAt: Int?,
        enabled: Bool = true,
        operational: Bool = true,
        withKV: Bool = false,
        hits: UInt64 = 10,
        misses: UInt64 = 0
    ) throws {
        var json = "{\"rank\": \(rank), \"enabled\": \(enabled), \"operational\": \(operational), \"caches\": {"
        if hits + misses > 0 {
            json += "\"prefix_snapshot\": {\"kind_id\": 0, \"hits\": \(hits), \"misses\": \(misses)}"
        }
        json += "}"
        if let updatedAt {
            json += ", \"updated_at\": \(updatedAt)"
        }
        if withKV {
            json += ", \"kv\": {\"kv_bits\": 8, \"indexer_bits\": 8, \"sessions\": 1, \"context_limit\": 32768}"
        }
        json += "}"
        try Data(json.utf8).write(
            to: directory.appending(path: "ttdd-cache.metrics.json"))
    }

    func testFreshestFileWinsAcrossDirectories() throws {
        // NB-136: an older stale file in an earlier search directory must never
        // shadow a newer live file in a later directory.
        let now = Date().timeIntervalSince1970
        let olderDir = try makeMonitorTempDirectory("cache-older")
        let newerDir = try makeMonitorTempDirectory("cache-newer")
        tempDirectories = [olderDir, newerDir]
        try writeCacheFile(olderDir, rank: 1, updatedAt: Int(now - 3600))
        try writeCacheFile(newerDir, rank: 2, updatedAt: Int(now - 1))
        let reader = TTDDCacheMetricsReader(
            explicitPath: nil, searchDirectoriesOverride: [olderDir, newerDir])
        let file = try XCTUnwrap(reader.current(nowEpoch: now))
        XCTAssertEqual(file.rank, 2)
        let age = try XCTUnwrap(file.observedAgeSeconds)
        XCTAssertEqual(age, 1.0, accuracy: 1.5)
    }

    func testStaleFileReportsObservedAge() throws {
        let now = Date().timeIntervalSince1970
        let dir = try makeMonitorTempDirectory("cache-stale")
        tempDirectories = [dir]
        try writeCacheFile(dir, rank: 0, updatedAt: Int(now - 120))
        let reader = TTDDCacheMetricsReader(
            explicitPath: nil, searchDirectoriesOverride: [dir])
        let file = try XCTUnwrap(reader.current(nowEpoch: now))
        let age = try XCTUnwrap(file.observedAgeSeconds)
        XCTAssertGreaterThanOrEqual(age, 119)
        XCTAssertLessThanOrEqual(age, 121)
    }

    func testMtimeFallbackWithoutUpdatedAt() throws {
        let dir = try makeMonitorTempDirectory("cache-mtime")
        tempDirectories = [dir]
        try writeCacheFile(dir, rank: 3, updatedAt: nil)
        let reader = TTDDCacheMetricsReader(
            explicitPath: nil, searchDirectoriesOverride: [dir])
        let file = try XCTUnwrap(reader.current())
        XCTAssertNil(file.updatedAt)
        let age = try XCTUnwrap(file.observedAgeSeconds)
        XCTAssertLessThan(age, 30)
    }

    func testExplicitPathWinsAndNeverFallsBack() throws {
        let explicit = try makeMonitorTempDirectory("cache-explicit")
        let search = try makeMonitorTempDirectory("cache-search")
        tempDirectories = [explicit, search]
        try writeCacheFile(explicit, rank: 1, updatedAt: Int(Date().timeIntervalSince1970))
        let reader = TTDDCacheMetricsReader(
            explicitPath: explicit.appending(path: "ttdd-cache.metrics.json").path,
            searchDirectoriesOverride: [search])
        let file = try XCTUnwrap(reader.current())
        XCTAssertEqual(file.rank, 1)

        let missing = TTDDCacheMetricsReader(
            explicitPath: search.appending(path: "missing.json").path,
            searchDirectoriesOverride: [search])
        XCTAssertNil(missing.current())
    }

    func testDisabledFileStillReturnedForStatusRendering() throws {
        let dir = try makeMonitorTempDirectory("cache-disabled")
        tempDirectories = [dir]
        try writeCacheFile(
            dir, rank: 0, updatedAt: Int(Date().timeIntervalSince1970), enabled: false)
        let reader = TTDDCacheMetricsReader(
            explicitPath: nil, searchDirectoriesOverride: [dir])
        let file = try XCTUnwrap(reader.current())
        XCTAssertEqual(file.enabled, false)
    }
}

// MARK: - Cache view status rendering (NB-136, NB-150)

final class RendererCacheStatusTests: XCTestCase {
    private func renderCacheView(nodes: [NodeDisplay], columns: Int = 134, rows: Int = 38) -> [String] {
        var all = nodes
        while all.count < 4 {
            all.append(
                NodeDisplay(
                    rank: all.count, hardware: nil, metrics: nil, linkAge: nil,
                    latencyMilliseconds: nil, isLocal: false, cache: nil, kvDisk: nil))
        }
        return MonitorRenderer.render(
            nodes: all,
            histories: (0..<4).map { _ in NodeHistory(capacity: 2) },
            monthlyUsage: nil,
            servedModel: nil,
            columns: columns,
            rows: rows,
            options: MonitorRenderOptions(
                tb4MaxBytesPerSecond: 10e9,
                ssdMaxBytesPerSecond: 1.5e9,
                pollIntervalSeconds: 1.0,
                historySeconds: 300,
                color: false,
                view: .cache,
                historyMetric: .pcpu,
                aneMaxGBs: 64,
                socMaxGBs: 100,
                theme: .neonGreen))
    }

    private func cacheFile(
        rank: Int,
        enabled: Bool?,
        operational: Bool?,
        updatedAt: Double?,
        hits: UInt64,
        misses: UInt64,
        withKV: Bool
    ) -> TTDDCacheMetricsFile {
        var caches: [String: TTDDCacheStatFile] = [:]
        if hits + misses > 0 {
            caches["prefix_snapshot"] = TTDDCacheStatFile(
                id: "prefix_snapshot", kindId: 0, label: nil, hits: hits, misses: misses,
                entries: nil, bytes: nil)
        }
        let kv = withKV
            ? TTDDKVStatsFile(
                kvBits: 8, indexerBits: 8, sessions: 1, contextLimit: 32768, hotBytes: nil,
                indexerBytes: nil, diskBytes: nil, diskFiles: nil, maxContextBytes: nil,
                sharedMode: nil, updatedAt: nil)
            : nil
        return TTDDCacheMetricsFile(
            rank: rank, enabled: enabled, operational: operational, quotaBytes: nil,
            usedBytes: nil, actualBytes: nil, updatedAt: updatedAt, caches: caches, kv: kv)
    }

    private func node(
        rank: Int,
        cache: TTDDCacheMetricsFile?,
        linkAge: TimeInterval?,
        withHardware: Bool = true
    ) -> NodeDisplay {
        NodeDisplay(
            rank: rank,
            hardware: withHardware ? HardwareSample(memoryAvailable: true) : nil,
            metrics: nil,
            linkAge: linkAge,
            latencyMilliseconds: nil,
            isLocal: false,
            cache: cache,
            kvDisk: nil)
    }

    private func ideaRow(_ lines: [String]) throws -> String {
        try XCTUnwrap(lines.first { $0.contains("1 Persistent KV snapshot") })
    }

    func testLiveStaleDisabledAbsentCells() throws {
        let now = Date().timeIntervalSince1970
        let nodes = [
            node(rank: 0, cache: cacheFile(rank: 0, enabled: true, operational: true, updatedAt: now, hits: 10, misses: 0, withKV: false), linkAge: nil),
            node(rank: 1, cache: cacheFile(rank: 1, enabled: false, operational: true, updatedAt: now, hits: 10, misses: 0, withKV: false), linkAge: nil),
            node(rank: 2, cache: cacheFile(rank: 2, enabled: true, operational: true, updatedAt: now - 600, hits: 10, misses: 0, withKV: true), linkAge: nil),
            node(rank: 3, cache: nil, linkAge: nil),
        ]
        let row = try ideaRow(renderCacheView(nodes: nodes))
        XCTAssertTrue(row.contains("100.0%"), "live node must render its hit rate: \(row)")
        XCTAssertTrue(row.contains("DISABLED"), "disabled node must render DISABLED: \(row)")
        XCTAssertTrue(row.contains("STALE"), "stale node with KV heartbeat must render STALE: \(row)")
        XCTAssertTrue(row.contains("--"), "absent node must render --: \(row)")
    }

    func testIdleNodeHeartbeatGatedOffStaysLive() throws {
        // NB-136: enabled+operational store, KV heartbeat gated off (kv == nil),
        // fresh telemetry link → LIVE instead of false STALE.
        let idle = cacheFile(
            rank: 0, enabled: true, operational: true,
            updatedAt: Date().timeIntervalSince1970 - 3600, hits: 7, misses: 3, withKV: false)
        let lines = renderCacheView(nodes: [node(rank: 0, cache: idle, linkAge: 1.0)])
        let row = try ideaRow(lines)
        XCTAssertTrue(row.contains("70.0%"), "idle node must stay LIVE and show its rate: \(row)")
    }

    func testIdleNodeFallbackRequiresFreshLink() throws {
        // linkAge above 5 s disables the heartbeat fallback → STALE.
        let idle = cacheFile(
            rank: 0, enabled: true, operational: true,
            updatedAt: Date().timeIntervalSince1970 - 3600, hits: 7, misses: 3, withKV: false)
        let lines = renderCacheView(nodes: [node(rank: 0, cache: idle, linkAge: 30.0)])
        let row = try ideaRow(lines)
        XCTAssertTrue(row.contains("STALE"), "stale link must fall back to STALE: \(row)")
        XCTAssertFalse(row.contains("70.0%"), "stale node must not show a live rate: \(row)")
    }

    func testRemoteClockSkewSafeFreshness() throws {
        // NB-150: node-local observedAgeSeconds + monotonic linkAge decide LIVE,
        // never the remote updatedAt against node1's wall clock.
        var skewed = cacheFile(
            rank: 0, enabled: true, operational: true, updatedAt: 1_000_000,
            hits: 5, misses: 5, withKV: false)
        skewed.observedAgeSeconds = 2.0
        let lines = renderCacheView(
            nodes: [node(rank: 0, cache: skewed, linkAge: 0.5)])
        let row = try ideaRow(lines)
        XCTAssertTrue(row.contains("50.0%"), "skewed-but-fresh node must render LIVE: \(row)")
        XCTAssertFalse(row.contains("STALE"), "skewed updatedAt must not force STALE: \(row)")
    }

    func testGroupedCacheViewRendersGaugesMiniBarsSubCachesAndSharedKVMode() throws {
        let now = Date().timeIntervalSince1970
        let caches: [String: TTDDCacheStatFile] = [
            "prefix_snapshot": TTDDCacheStatFile(
                id: "prefix_snapshot", kindId: 0, label: nil, hits: 18, misses: 2, entries: 4, bytes: 1 << 20),
            "expert_warm": TTDDCacheStatFile(
                id: "expert_warm", kindId: 2, label: nil, hits: 75, misses: 25, entries: 6, bytes: 2 << 20),
            "tokenization": TTDDCacheStatFile(
                id: "tokenization", kindId: 4, label: nil, hits: 40, misses: 10, entries: 12, bytes: 1 << 18),
            "exact_response": TTDDCacheStatFile(
                id: "exact_response", kindId: 7, label: nil, hits: 3, misses: 1, entries: 3, bytes: 1 << 16),
        ]
        let subs: [String: TTDDCacheStatFile] = [
            "ram": TTDDCacheStatFile(id: "ram", kindId: 4, label: nil, hits: 9, misses: 1, entries: nil, bytes: nil),
            "ssd": TTDDCacheStatFile(id: "ssd", kindId: 4, label: nil, hits: 4, misses: 1, entries: nil, bytes: nil),
            "tok": TTDDCacheStatFile(id: "tok", kindId: 4, label: nil, hits: 8, misses: 2, entries: nil, bytes: nil),
        ]
        let kv = TTDDKVStatsFile(
            kvBits: 8,
            indexerBits: 8,
            sessions: 4,
            contextLimit: 1_048_576,
            hotBytes: 129_000_000,
            indexerBytes: 1_107_296_256,
            diskBytes: 536_870_912,
            diskFiles: 32,
            maxContextBytes: 4_563_402_752,
            sharedMode: true,
            updatedAt: now
        )
        let rich = TTDDCacheMetricsFile(
            rank: 0,
            enabled: true,
            operational: true,
            quotaBytes: 16 * 1_073_741_824,
            usedBytes: 2 * 1_073_741_824,
            actualBytes: 3 * 1_073_741_824,
            updatedAt: now,
            caches: caches,
            subCaches: subs,
            kv: kv,
            observedAgeSeconds: 1.0
        )
        let hw = HardwareSample(
            diskTotalBytes: 250 * 1_073_741_824,
            diskFreeBytes: 110 * 1_073_741_824,
            memoryAvailable: true
        )
        let nodes = (0..<4).map { rank in
            NodeDisplay(
                rank: rank, hardware: hw, metrics: nil, linkAge: 0.2,
                latencyMilliseconds: 0.6, isLocal: rank == 0, cache: rich, kvDisk: nil)
        }
        let lines = MonitorRenderer.render(
            nodes: nodes,
            histories: (0..<4).map { _ in NodeHistory(capacity: 2) },
            monthlyUsage: nil,
            servedModel: "mistral-5-nano",
            columns: 140,
            rows: 38,
            options: MonitorRenderOptions(
                tb4MaxBytesPerSecond: 10e9,
                ssdMaxBytesPerSecond: 1.5e9,
                pollIntervalSeconds: 1.0,
                historySeconds: 300,
                color: true,
                view: .cache,
                historyMetric: .pcpu,
                aneMaxGBs: 64,
                socMaxGBs: 100,
                theme: .neonGreen))
        let joined = lines.joined(separator: "\n")
        XCTAssertTrue(joined.contains("CACHE & KV"), "title should reflect CACHE & KV")
        XCTAssertTrue(joined.contains("Mistral 5 Nano"), "title should include served model")
        XCTAssertTrue(joined.contains("PREFIX & KV CHECKPOINTS"), "group 1 header expected")
        XCTAssertTrue(joined.contains("EXPERT & WEIGHT RESIDENCY"), "group 2 header expected")
        XCTAssertTrue(joined.contains("PROMPT, GRAMMAR & TOOLS"), "group 3 header expected")
        XCTAssertTrue(joined.contains("EXACT RESPONSE DEDUP"), "group 4 header expected")
        XCTAssertTrue(joined.contains("■"), "start-page-style filled bar glyphs expected")
        XCTAssertTrue(joined.contains("□"), "neon-green outlined empty bar glyphs expected")
        XCTAssertTrue(joined.contains("[4x1M]"), "shared 4x1M KV mode tag expected")
        XCTAssertTrue(joined.contains("r:90%"), "RAM sub-cache hit rate expected")
        XCTAssertTrue(joined.contains("[t]"), "footer should match full keymap incl. [t] Theme")
    }
}

// MARK: - Renderer layout / themes / usage lines (v88/v89 preserved)

final class RendererLayoutTests: XCTestCase {
    private func offlineNodes() -> [NodeDisplay] {
        (0..<4).map { rank in
            NodeDisplay(
                rank: rank, hardware: nil, metrics: nil, linkAge: nil,
                latencyMilliseconds: nil, isLocal: rank == 0, cache: nil, kvDisk: nil)
        }
    }

    private func render(
        nodes: [NodeDisplay],
        monthlyUsage: TTDDMonthlyUsage?,
        servedModel: String?,
        columns: Int,
        rows: Int,
        view: MonitorView = .now,
        color: Bool = false,
        theme: MonitorTheme = .neonGreen
    ) -> [String] {
        MonitorRenderer.render(
            nodes: nodes,
            histories: (0..<4).map { _ in NodeHistory(capacity: 2) },
            monthlyUsage: monthlyUsage,
            servedModel: servedModel,
            columns: columns,
            rows: rows,
            options: MonitorRenderOptions(
                tb4MaxBytesPerSecond: 10e9,
                ssdMaxBytesPerSecond: 1.5e9,
                pollIntervalSeconds: 1.0,
                historySeconds: 300,
                color: color,
                view: view,
                historyMetric: .pcpu,
                aneMaxGBs: 64,
                socMaxGBs: 100,
                theme: theme))
    }

    func testNowViewFitsBounds() {
        for columns in [20, 40, 80, 100, 134, 160] {
            for rows in [10, 24, 38] {
                let lines = render(
                    nodes: offlineNodes(), monthlyUsage: nil, servedModel: nil,
                    columns: columns, rows: rows)
                XCTAssertGreaterThanOrEqual(lines.count, 1)
                XCTAssertLessThanOrEqual(lines.count, rows)
                for line in lines {
                    XCTAssertLessThanOrEqual(
                        line.count, columns,
                        "NOW \(columns)x\(rows) line too wide: \(line.count)")
                }
            }
        }
    }

    func testCacheViewFitsBounds() {
        for columns in [20, 40, 80, 100, 134, 160] {
            for rows in [10, 24, 38] {
                let lines = render(
                    nodes: offlineNodes(), monthlyUsage: nil, servedModel: nil,
                    columns: columns, rows: rows, view: .cache)
                XCTAssertGreaterThanOrEqual(lines.count, 1)
                XCTAssertLessThanOrEqual(lines.count, rows)
                for line in lines {
                    XCTAssertLessThanOrEqual(
                        line.count, columns,
                        "CACHE \(columns)x\(rows) line too wide: \(line.count)")
                }
            }
        }
    }

    func testClusterLinesPreserveV89Indentation() throws {
        // v88/v89 (2473abd6 + 98d5dfa4): cluster section indented two columns,
        // label text indented two additional spaces, blank line above Prefill,
        // two blank lines below Decode.
        let metrics = TTDDMetricsSnapshot(
            file: TTDDMetricsFile(
                rank: 0, pid: 1, model: nil, state: "decode", promptTokens: 0,
                maxTokens: 0, prefillTokens: 0, prefillElapsedMs: 0, prefillTokPerSec: 12,
                decodeTokens: 0, decodeElapsedMs: 0, decodeTokPerSec: 8, attempt: 0,
                maxAttempts: 0, lastError: nil, updatedAt: 0),
            ageSeconds: 0.5)
        var nodes = offlineNodes()
        nodes[0] = NodeDisplay(
            rank: 0, hardware: nil, metrics: metrics, linkAge: 0,
            latencyMilliseconds: nil, isLocal: true, cache: nil, kvDisk: nil)
        let lines = render(
            nodes: nodes, monthlyUsage: nil, servedModel: nil, columns: 134, rows: 38)
        XCTAssertEqual(lines[2].trimmingCharacters(in: .whitespaces), "")
        let prefill = try XCTUnwrap(lines.first { $0.contains("Cluster Prefill") })
        let decode = try XCTUnwrap(lines.first { $0.contains("Cluster Decode") })
        XCTAssertTrue(prefill.hasPrefix("    Cluster Prefill"), "v89 indent: \(prefill)")
        XCTAssertTrue(decode.hasPrefix("    Cluster Decode"), "v89 indent: \(decode)")
        XCTAssertTrue(prefill.contains("12"), "prefill rate beside bar: \(prefill)")
        XCTAssertTrue(decode.contains("8"), "decode rate beside bar: \(decode)")
        // The two cluster lines are adjacent, followed by two blank lines.
        let prefillIndex = try XCTUnwrap(lines.firstIndex { $0 == prefill })
        XCTAssertEqual(lines[prefillIndex + 1], decode)
        XCTAssertEqual(lines[prefillIndex + 2].trimmingCharacters(in: .whitespaces), "")
        XCTAssertEqual(lines[prefillIndex + 3].trimmingCharacters(in: .whitespaces), "")
    }

    func testNoColorStripsANSI() {
        let lines = render(
            nodes: offlineNodes(), monthlyUsage: nil, servedModel: nil,
            columns: 134, rows: 38, color: false, theme: .color)
        for line in lines {
            XCTAssertFalse(line.contains("\u{1B}"), "no-color frame must be plain: \(line)")
        }
    }

    func testNeonThemeRemovesBoldAndOutlinesEmptyCells() {
        let lines = render(
            nodes: offlineNodes(), monthlyUsage: nil, servedModel: nil,
            columns: 134, rows: 38, color: true, theme: .neonGreen)
        let text = lines.joined(separator: "\n")
        XCTAssertFalse(text.contains("\u{1B}[1m"), "neon theme drops bold")
        XCTAssertTrue(text.contains("□"), "empty gauge cells outlined")
        XCTAssertFalse(text.contains("░"), "dotted cells replaced in neon theme")
    }

    func testUsageLinesRendered() throws {
        let none = render(
            nodes: offlineNodes(), monthlyUsage: nil, servedModel: nil,
            columns: 134, rows: 38)
        XCTAssertTrue(none.contains { $0.contains("TOKENS (1 Month) unavailable") })

        let usage = TTDDMonthlyUsage(
            generatedAt: 0, windowStart: 0, windowEnd: 1, windowDays: 30,
            latestSequence: 1, requestCount: 1, inputTokens: 1_000_000,
            outputTokens: 100_000, cacheReadTokens: 200_000, cacheWriteTokens: 50_000,
            totalInputTokens: 1_250_000, totalTokens: 1_350_000,
            modelUsage: nil, latestModel: nil)
        let lines = render(
            nodes: offlineNodes(), monthlyUsage: usage, servedModel: "mistral-5-nano",
            columns: 160, rows: 38)
        let tokenLine = try XCTUnwrap(lines.first { $0.contains("TOKENS (1 Month)") })
        XCTAssertTrue(tokenLine.contains("1.35M"), "compact total: \(tokenLine)")
        XCTAssertTrue(tokenLine.contains("16%"), "cache-hit percentage: \(tokenLine)")
        let costLine = try XCTUnwrap(lines.first { $0.contains("Cost USD") })
        XCTAssertTrue(costLine.contains("$0.14"), "mistral-priced total: \(costLine)")
    }
}

// MARK: - updateHistories plumbing (NB-139 timestamps)

final class UpdateHistoriesTests: XCTestCase {
    func testAppendsHardwareAndMetricValues() {
        var histories = (0..<4).map { _ in NodeHistory(capacity: 8, windowSeconds: nil) }
        let hardware = HardwareSample(
            pcpuUsage: 0.4, ecpuUsage: 0.2, aneBandwidthGBs: 16, socBandwidthGBs: 50,
            gpuUtilization: 0.6, ramTotal: 100, ramUsed: 25,
            tb4RxBytesPerSecond: 5e8, tb4TxBytesPerSecond: 5e8,
            ssdReadBytesPerSecond: 3e8, aneBandwidthAvailable: true,
            socBandwidthAvailable: true, gpuAvailable: true, memoryAvailable: true)
        let metrics = TTDDMetricsSnapshot(
            file: TTDDMetricsFile(
                rank: 0, pid: 1, model: nil, state: "decode", promptTokens: 0,
                maxTokens: 0, prefillTokens: 0, prefillElapsedMs: 0, prefillTokPerSec: 12,
                decodeTokens: 0, decodeElapsedMs: 0, decodeTokPerSec: 8, attempt: 0,
                maxAttempts: 0, lastError: nil, updatedAt: 0),
            ageSeconds: 0)
        let displays = [
            NodeDisplay(
                rank: 0, hardware: hardware, metrics: metrics, linkAge: 0,
                latencyMilliseconds: nil, isLocal: true, cache: nil, kvDisk: nil),
            NodeDisplay(
                rank: 1, hardware: nil, metrics: nil, linkAge: nil,
                latencyMilliseconds: nil, isLocal: false, cache: nil, kvDisk: nil),
            NodeDisplay(
                rank: 2, hardware: nil, metrics: nil, linkAge: nil,
                latencyMilliseconds: nil, isLocal: false, cache: nil, kvDisk: nil),
            NodeDisplay(
                rank: 3, hardware: nil, metrics: nil, linkAge: nil,
                latencyMilliseconds: nil, isLocal: false, cache: nil, kvDisk: nil),
        ]
        updateHistories(
            displays: displays, histories: &histories,
            options: MonitorOptions(), timestampSeconds: 500)
        XCTAssertEqual(histories[0].pcpu.values, [0.4])
        XCTAssertEqual(histories[0].ecpu.values, [0.2])
        XCTAssertEqual(histories[0].gpu.values, [0.6])
        XCTAssertEqual(histories[0].ram.values, [0.25])
        XCTAssertEqual(histories[0].socBW.values, [0.5])
        XCTAssertEqual(histories[0].tb4.values, [0.1])
        XCTAssertEqual(histories[0].ssd.values, [0.2])
        XCTAssertEqual(histories[0].ane.values, [0.25])
        XCTAssertEqual(histories[0].prefill.values, [12])
        XCTAssertEqual(histories[0].decode.values, [8])
        // Offline nodes record zeros.
        XCTAssertEqual(histories[1].pcpu.values, [0])
        XCTAssertEqual(histories[1].prefill.values, [0])
    }
}

// MARK: - Usage reset timeout / no-mkdir (NB-147)

final class TTDDUsageReaderTests: XCTestCase {
    private var tempDirectories: [URL] = []

    override func tearDown() {
        removeMonitorTempDirectories(tempDirectories)
        tempDirectories.removeAll()
    }

    private func writeSummary(
        _ directory: URL,
        requestCount: Int = 5,
        inputTokens: Int = 100,
        outputTokens: Int = 50,
        windowStart: Double
    ) throws {
        let now = Date().timeIntervalSince1970
        let usage = TTDDMonthlyUsage(
            generatedAt: now, windowStart: windowStart, windowEnd: now,
            windowDays: 365.0 / 12.0, latestSequence: requestCount,
            requestCount: requestCount, inputTokens: inputTokens,
            outputTokens: outputTokens, cacheReadTokens: 10, cacheWriteTokens: 5,
            totalInputTokens: inputTokens + 15, totalTokens: inputTokens + 65,
            modelUsage: nil, latestModel: nil)
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        try encoder.encode(usage).write(
            to: directory.appending(path: "ttdd-usage-monthly.json"))
    }

    private func writeRecords(
        _ directory: URL,
        _ entries: [
            (
                model: String, createdAt: Int, inputTokens: Int, outputTokens: Int,
                cacheReadTokens: Int, cacheWriteTokens: Int)
        ]
    ) throws {
        let lines = entries.map { entry in
            "{\"model\": \"\(entry.model)\", \"createdAt\": \(entry.createdAt), "
                + "\"inputTokens\": \(entry.inputTokens), \"outputTokens\": \(entry.outputTokens), "
                + "\"cacheReadTokens\": \(entry.cacheReadTokens), "
                + "\"cacheWriteTokens\": \(entry.cacheWriteTokens)}"
        }
        let text = lines.joined(separator: "\n") + "\n"
        try Data(text.utf8).write(to: directory.appending(path: "ttdd-usage.jsonl"))
    }

    func testRequestFileCreatedWhenServeLive() throws {
        let dir = try makeMonitorTempDirectory("usage-live")
        tempDirectories = [dir]
        try writeSummary(dir, windowStart: Date().timeIntervalSince1970 - 86400)
        let reader = TTDDUsageReader(explicitPath: nil, searchDirectoriesOverride: [dir])
        XCTAssertTrue(reader.requestReset(serveIsLive: true))
        XCTAssertTrue(
            FileManager.default.fileExists(
                atPath: dir.appending(path: "ttdd-usage-reset.request").path))
        XCTAssertTrue(reader.isResetPending(serveIsLive: true))
    }

    func testPendingResetTimesOutAndCleansUp() throws {
        // NB-147: an unconsumed request must expire instead of wedging the
        // display at zero forever.
        let dir = try makeMonitorTempDirectory("usage-timeout")
        tempDirectories = [dir]
        try writeSummary(dir, windowStart: Date().timeIntervalSince1970 - 86400)
        let requestURL = dir.appending(path: "ttdd-usage-reset.request")
        try Data().write(to: requestURL)
        let staleDate = Date().addingTimeInterval(-(TTDDUsageReader.resetPendingTimeoutSeconds + 5))
        try FileManager.default.setAttributes(
            [.modificationDate: staleDate], ofItemAtPath: requestURL.path)
        let reader = TTDDUsageReader(explicitPath: nil, searchDirectoriesOverride: [dir])
        XCTAssertFalse(reader.isResetPending(serveIsLive: true, now: Date()))
        XCTAssertFalse(FileManager.default.fileExists(atPath: requestURL.path))
    }

    func testStaleRequestCleanedWhenServeDown() throws {
        // NB-147: rank 0 not running → request cleaned and ledger reset directly.
        let dir = try makeMonitorTempDirectory("usage-down")
        tempDirectories = [dir]
        let now = Int(Date().timeIntervalSince1970)
        try writeSummary(dir, windowStart: Double(now - 86400))
        try writeRecords(dir, [("mistral-5-nano", now - 100, 100, 50, 10, 5)])
        try Data().write(to: dir.appending(path: "ttdd-usage-reset.request"))
        let reader = TTDDUsageReader(explicitPath: nil, searchDirectoriesOverride: [dir])
        XCTAssertFalse(reader.isResetPending(serveIsLive: false, now: Date()))
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: dir.appending(path: "ttdd-usage-reset.request").path))
        let recordsData = try Data(contentsOf: dir.appending(path: "ttdd-usage.jsonl"))
        XCTAssertTrue(recordsData.isEmpty, "offline reset must truncate the ledger")
        let usage = try XCTUnwrap(reader.current())
        XCTAssertEqual(usage.requestCount, 0)
    }

    func testReadonlyActionsNeverCreateRunDirectory() throws {
        // NB-147: read-only lookups must never mkdir a missing run directory.
        let parent = try makeMonitorTempDirectory("usage-parent")
        tempDirectories = [parent]
        let missing = parent.appending(path: "run", directoryHint: .isDirectory)
        let reader = TTDDUsageReader(explicitPath: nil, searchDirectoriesOverride: [missing])
        XCTAssertNil(reader.current())
        XCTAssertFalse(reader.isResetPending(serveIsLive: true))
        XCTAssertFalse(reader.requestReset(serveIsLive: true))
        XCTAssertFalse(reader.requestReset(serveIsLive: false))
        var isDir: ObjCBool = false
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: missing.path, isDirectory: &isDir))
    }

    func testCurrentReadsSummaryAndLedger() throws {
        let dir = try makeMonitorTempDirectory("usage-current")
        tempDirectories = [dir]
        let now = Int(Date().timeIntervalSince1970)
        try writeSummary(
            dir, requestCount: 2, inputTokens: 300, outputTokens: 130,
            windowStart: Double(now - 86400))
        try writeRecords(dir, [
            ("mistral-5-nano", now - 100, 100, 50, 10, 5),
            ("qwen3.8-flash-next", now - 50, 200, 80, 20, 8),
        ])
        let reader = TTDDUsageReader(explicitPath: nil, searchDirectoriesOverride: [dir])
        let usage = try XCTUnwrap(reader.current())
        XCTAssertEqual(usage.requestCount, 2)
        XCTAssertEqual(usage.latestModel, "qwen3.8-flash-next")
        let byModel = usage.modelUsageByModel()
        let mistral = try XCTUnwrap(byModel[.mistral5Nano])
        XCTAssertEqual(mistral.requestCount, 1)
        XCTAssertEqual(mistral.inputTokens, 100)
        XCTAssertEqual(mistral.outputTokens, 50)
        let qwen = try XCTUnwrap(byModel[.qwen38Flash])
        XCTAssertEqual(qwen.inputTokens, 200)
        XCTAssertEqual(qwen.outputTokens, 80)
    }
}

// MARK: - Usage model math

final class TTDDUsageModelTests: XCTestCase {
    func testClassify() {
        XCTAssertEqual(TTDDUsageModel.classify("mistral-5-nano"), .mistral5Nano)
        XCTAssertEqual(TTDDUsageModel.classify("Nemochonk-7B"), .mistral5Nano)
        XCTAssertEqual(TTDDUsageModel.classify("qwen3.8-flash-next"), .qwen38Flash)
        XCTAssertEqual(TTDDUsageModel.classify(""), .qwen38Flash)
    }

    func testModelUsageAddAndMerge() {
        var usage = TTDDModelUsage(model: .mistral5Nano)
        usage.add(inputTokens: 10, outputTokens: 4, cacheReadTokens: 2, cacheWriteTokens: 1)
        usage.add(inputTokens: -5, outputTokens: 6, cacheReadTokens: 0, cacheWriteTokens: 0)
        XCTAssertEqual(usage.requestCount, 2)
        XCTAssertEqual(usage.inputTokens, 10)  // negative deltas clamp to 0
        XCTAssertEqual(usage.outputTokens, 10)
        let other = TTDDModelUsage(
            model: .mistral5Nano, requestCount: 1, inputTokens: 1, outputTokens: 1,
            cacheReadTokens: 1, cacheWriteTokens: 1)
        usage.merge(other)
        XCTAssertEqual(usage.requestCount, 3)
        XCTAssertEqual(usage.inputTokens, 11)
        XCTAssertEqual(usage.totalInputTokens, 16)  // 11 + 3 + 2
        XCTAssertEqual(usage.totalTokens, 27)       // 16 + 11
    }

    func testAllocatedCostCentsSumsToTotal() {
        let costs = [0.005, 0.0049, 0.0051, 0.0025]
        let allocated = TTDDMonthlyUsage.allocateCombinedCostCents(costs)
        XCTAssertEqual(
            allocated.input + allocated.output + allocated.cacheRead + allocated.cacheWrite,
            allocated.total)
        XCTAssertEqual(
            allocated.total, Int((costs.reduce(0, +) * 100.0).rounded()))
    }

    func testModelUsageByModelFallbackSemantics() throws {
        let usage = TTDDMonthlyUsage(
            generatedAt: 0, windowStart: 0, windowEnd: 1, windowDays: 30,
            latestSequence: 1, requestCount: 3, inputTokens: 100, outputTokens: 40,
            cacheReadTokens: 10, cacheWriteTokens: 5, totalInputTokens: 115,
            totalTokens: 155, modelUsage: nil, latestModel: nil)
        // nil ledger → fallback model bills the summary totals.
        let fallback = usage.modelUsageByModel(fallbackModel: .mistral5Nano)
        let mistral = try XCTUnwrap(fallback[.mistral5Nano])
        XCTAssertEqual(mistral.requestCount, 3)
        XCTAssertEqual(mistral.inputTokens, 100)
        // Empty ledger (post-reset) → all per-model costs zero.
        var reset = usage
        reset.modelUsage = []
        let zeros = reset.modelUsageByModel()
        for model in TTDDUsageModel.allCases {
            let entry = try XCTUnwrap(zeros[model])
            XCTAssertEqual(entry.totalTokens, 0)
        }
        // Non-empty ledger → per-model totals, missing models zero.
        var ledger = usage
        ledger.modelUsage = [
            TTDDModelUsage(
                model: .qwen38Flash, requestCount: 2, inputTokens: 50, outputTokens: 20,
                cacheReadTokens: 5, cacheWriteTokens: 2)
        ]
        let split = ledger.modelUsageByModel()
        let qwen = try XCTUnwrap(split[.qwen38Flash])
        XCTAssertEqual(qwen.requestCount, 2)
        let nano = try XCTUnwrap(split[.mistral5Nano])
        XCTAssertEqual(nano.requestCount, 0)
    }

    func testZeroUsage() {
        let zero = TTDDMonthlyUsage.zero(at: 1000)
        XCTAssertEqual(zero.requestCount, 0)
        XCTAssertEqual(zero.totalTokens, 0)
        XCTAssertEqual(zero.windowEnd, 1000)
        XCTAssertEqual(zero.windowDays, 365.0 / 12.0, accuracy: 1e-9)
    }

    func testPricingCost() {
        XCTAssertEqual(
            TTDDUsagePricing.cost(tokens: 1_000_000, perMillion: 0.15), 0.15, accuracy: 1e-12)
        XCTAssertEqual(TTDDUsagePricing.cost(tokens: -5, perMillion: 0.15), 0)
        XCTAssertEqual(TTDDUsagePricing.mistral5Nano.inputPerMillion, 0.105, accuracy: 1e-12)
        XCTAssertEqual(TTDDUsagePricing.qwen38Flash.outputPerMillion, 0.47, accuracy: 1e-12)
    }
}

// MARK: - TTDD metrics reader / model detection (NB-141)

final class TTDDMetricsReaderTests: XCTestCase {
    private var tempDirectories: [URL] = []

    override func tearDown() {
        removeMonitorTempDirectories(tempDirectories)
        tempDirectories.removeAll()
    }

    private func writeMetrics(
        _ url: URL,
        pid: Int32,
        state: String,
        updatedAt: Double,
        model: String? = "mistral-5-nano",
        prefill: Double = 10
    ) throws {
        let file = TTDDMetricsFile(
            rank: 0, pid: pid, model: model, state: state, promptTokens: 100,
            maxTokens: 200, prefillTokens: 100, prefillElapsedMs: 1000,
            prefillTokPerSec: prefill, decodeTokens: 50, decodeElapsedMs: 1000,
            decodeTokPerSec: 5, attempt: 1, maxAttempts: 3, lastError: nil,
            updatedAt: updatedAt)
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        try encoder.encode(file).write(to: url)
    }

    func testLiveSnapshotRequiresActiveStateAndAlivePid() throws {
        let dir = try makeMonitorTempDirectory("metrics-live")
        tempDirectories = [dir]
        let now = Date().timeIntervalSince1970
        let url = dir.appending(path: "ttdd-rank0.metrics.json")
        let reader = TTDDMetricsReader(explicitPath: url.path)

        try writeMetrics(url, pid: getpid(), state: "decode", updatedAt: now)
        let snapshot = try XCTUnwrap(reader.current())
        XCTAssertEqual(snapshot.file.state, "decode")
        XCTAssertTrue(snapshot.isLive)

        try writeMetrics(url, pid: getpid(), state: "idle", updatedAt: now)
        XCTAssertNil(reader.current(), "fresh but idle must not render as live")
        XCTAssertNotNil(reader.latestSnapshot(), "idle snapshot stays readable")

        // A PID beyond kern.maxpid is always dead.
        try writeMetrics(url, pid: 1_073_741_822, state: "decode", updatedAt: now)
        let dead = try XCTUnwrap(reader.latestSnapshot())
        XCTAssertFalse(dead.isProcessAlive)
        XCTAssertNil(reader.current(), "dead writer must not render as live")

        try writeMetrics(url, pid: getpid(), state: "decode", updatedAt: now - 30)
        XCTAssertNil(reader.current(), "stale file must not render as live")
    }

    func testLatestMetricsFilePrefersNewestAcrossDirectories() throws {
        let older = try makeMonitorTempDirectory("metrics-older")
        let newer = try makeMonitorTempDirectory("metrics-newer")
        tempDirectories = [older, newer]
        let olderURL = older.appending(path: "ttdd-rank0.metrics.json")
        let newerURL = newer.appending(path: "ttdd-rank0.metrics.json")
        try writeMetrics(
            olderURL, pid: getpid(), state: "decode",
            updatedAt: Date().timeIntervalSince1970, model: "old-file", prefill: 1)
        try writeMetrics(
            newerURL, pid: getpid(), state: "decode",
            updatedAt: Date().timeIntervalSince1970, model: "new-file", prefill: 2)
        // The older file gets an older mtime; selection is mtime-based.
        try FileManager.default.setAttributes(
            [.modificationDate: Date().addingTimeInterval(-600)], ofItemAtPath: olderURL.path)
        let reader = TTDDMetricsReader(explicitPath: nil, searchDirectoriesOverride: [older, newer])
        let snapshot = try XCTUnwrap(reader.latestSnapshot())
        XCTAssertEqual(snapshot.file.model, "new-file")
    }

    func testCurrentModelFromLiveSnapshot() throws {
        let dir = try makeMonitorTempDirectory("metrics-model")
        tempDirectories = [dir]
        let url = dir.appending(path: "ttdd-rank0.metrics.json")
        try writeMetrics(
            url, pid: getpid(), state: "idle",
            updatedAt: Date().timeIntervalSince1970, model: "mistral-5-nano")
        let reader = TTDDMetricsReader(explicitPath: url.path)
        let detection = reader.currentModel()
        XCTAssertEqual(detection.model, "mistral-5-nano")
        XCTAssertTrue(detection.isLive)
    }

    func testClassifyServeArguments() {
        XCTAssertEqual(
            TTDDMetricsReader.classifyServeArguments(["ttdd", "serve-mistral"]),
            "mistral-5-nano")
        XCTAssertEqual(
            TTDDMetricsReader.classifyServeArguments(["/opt/ttdd", "serve", "--engine", "mistral"]),
            "mistral-5-nano")
        XCTAssertEqual(
            TTDDMetricsReader.classifyServeArguments(["ttdd", "serve", "--engine=qwen"]),
            "qwen3.8-flash-next")
        XCTAssertEqual(
            TTDDMetricsReader.classifyServeArguments(
                ["ttdd", "serve", "--model", "models/mistral5nano-fast"]),
            "mistral-5-nano")
        XCTAssertEqual(
            TTDDMetricsReader.classifyServeArguments(["mistral-run/ttdd", "serve"]),
            "mistral-5-nano")
        XCTAssertEqual(
            TTDDMetricsReader.classifyServeArguments(["ttdd", "serve"]),
            "qwen3.8-flash-next")
        XCTAssertEqual(
            TTDDMetricsReader.classifyServeArguments(["ttdd-test", "serve-pipeline"]),
            "qwen3.8-flash-next")
        XCTAssertNil(TTDDMetricsReader.classifyServeArguments(["ttdd"]), "no subcommand")
        XCTAssertNil(TTDDMetricsReader.classifyServeArguments(["ls", "-la"]), "not ttdd")
        XCTAssertNil(TTDDMetricsReader.classifyServeArguments([]), "empty argv")
    }
}

// MARK: - KV disk scanner

final class NanoKVDiskScannerTests: XCTestCase {
    private var tempDirectories: [URL] = []

    override func tearDown() {
        removeMonitorTempDirectories(tempDirectories)
        tempDirectories.removeAll()
    }

    func testScanDirectoryCountsOnlyKVBinFiles() throws {
        let dir = try makeMonitorTempDirectory("kv-disk")
        tempDirectories = [dir]
        try Data(count: 1024).write(to: dir.appending(path: "nano-kv-0.bin"))
        try Data(count: 2048).write(to: dir.appending(path: "nano-kv-rank0-1.bin"))
        try Data(count: 512).write(to: dir.appending(path: "nano-kv-2.bin"))
        try Data(count: 4096).write(to: dir.appending(path: "other.bin"))
        try Data(count: 4096).write(to: dir.appending(path: "nano-kv-3.txt"))
        let sample = try XCTUnwrap(NanoKVDiskScanner.scanDirectory(dir))
        XCTAssertEqual(sample.diskBytes, 3584)
        XCTAssertEqual(sample.diskFiles, 3)
    }

    func testScanDirectoryMissingReturnsNil() {
        let missing = URL(
            fileURLWithPath: "/definitely/not/here-\(UUID().uuidString)",
            isDirectory: true)
        XCTAssertNil(NanoKVDiskScanner.scanDirectory(missing))
    }
}

// MARK: - Native sampler (NB-140, NB-143, NB-144, NB-145, NB-149)

final class TTDDMonitorNativeTests: XCTestCase {
    func testSamplerCreateSampleDestroy() {
        let handle = ttdd_monitor_native_create()
        guard let sampler = handle else {
            return XCTFail("native sampler creation failed")
        }
        defer { ttdd_monitor_native_destroy(sampler) }
        Thread.sleep(forTimeInterval: 0.03)
        var first = TTDMonitorNativeSample()
        XCTAssertTrue(ttdd_monitor_native_sample(sampler, &first))
        Thread.sleep(forTimeInterval: 0.06)
        var second = TTDMonitorNativeSample()
        XCTAssertTrue(ttdd_monitor_native_sample(sampler, &second))

        // sysctl/host_statistics/statfs always work on macOS.
        XCTAssertTrue(second.memory_available)
        XCTAssertGreaterThan(second.ram_total, 0)
        XCTAssertGreaterThan(second.ram_used, 0)
        XCTAssertGreaterThan(second.disk_total_bytes, 0)
        // IOReport/GPU/network availability is environment-dependent; when a
        // signal IS available it must be plausible (never a confident bogus 0
        // from a missing channel — NB-143).
        if second.io_report_available {
            XCTAssertGreaterThanOrEqual(second.pcpu_usage, 0)
            XCTAssertLessThanOrEqual(second.pcpu_usage, 1)
            XCTAssertGreaterThanOrEqual(second.ecpu_usage, 0)
            XCTAssertLessThanOrEqual(second.ecpu_usage, 1)
        }
        if second.gpu_available {
            XCTAssertGreaterThanOrEqual(second.gpu_utilization, 0)
            XCTAssertLessThanOrEqual(second.gpu_utilization, 1)
        }
        if second.network_available {
            XCTAssertGreaterThanOrEqual(second.tb4_rx_bytes_per_sec, 0)
            XCTAssertGreaterThanOrEqual(second.tb4_tx_bytes_per_sec, 0)
        }
        if second.soc_bandwidth_available {
            XCTAssertGreaterThanOrEqual(second.soc_bandwidth_gb_s, 0)
        }
    }

    func testSamplerRejectsNullArguments() {
        XCTAssertFalse(ttdd_monitor_native_sample(nil, nil))
    }
}

// MARK: - Argument parsing / key map (NB-148 docs reconciliation)

final class MonitorArgumentTests: XCTestCase {
    func testDefaults() throws {
        let options = try parseArguments([])
        XCTAssertEqual(options.rank, 0)
        XCTAssertEqual(options.intervalMilliseconds, 1_000)
        XCTAssertEqual(options.historySeconds, 300)
        XCTAssertEqual(options.view, .now)
        XCTAssertEqual(options.historyMetric, .pcpu)
        XCTAssertFalse(options.agent)
        XCTAssertFalse(options.once)
        XCTAssertFalse(options.noColor)
        XCTAssertEqual(options.intervalSeconds, 1.0, accuracy: 1e-12)
        XCTAssertEqual(options.tb4MaxBytesPerSecond, 10e9, accuracy: 1.0)
        XCTAssertEqual(options.ssdMaxBytesPerSecond, 1.5e9, accuracy: 1.0)
    }

    func testFullArgumentSet() throws {
        let options = try parseArguments([
            "--agent", "--rank", "3", "--interval-ms", "500", "--history-seconds", "60",
            "--metrics-file", "/tmp/m.json", "--usage-file", "/tmp/u.json",
            "--cache-metrics-file", "/tmp/c.json", "--tb4-gbps", "40",
            "--ssd-max-gb-s", "2", "--ane-max-gb-s", "32", "--soc-max-gb-s", "80",
            "--once", "--no-color", "--view", "cache", "--history-metric", "soc",
        ])
        XCTAssertTrue(options.agent)
        XCTAssertEqual(options.rank, 3)
        XCTAssertEqual(options.intervalMilliseconds, 500)
        XCTAssertEqual(options.historySeconds, 60, accuracy: 1e-12)
        XCTAssertEqual(options.metricsFile, "/tmp/m.json")
        XCTAssertEqual(options.usageFile, "/tmp/u.json")
        XCTAssertEqual(options.cacheMetricsFile, "/tmp/c.json")
        XCTAssertEqual(options.tb4Gbps, 40, accuracy: 1e-12)
        XCTAssertEqual(options.ssdMaxGBs, 2, accuracy: 1e-12)
        XCTAssertEqual(options.aneMaxGBs, 32, accuracy: 1e-12)
        XCTAssertEqual(options.socMaxGBs, 80, accuracy: 1e-12)
        XCTAssertTrue(options.once)
        XCTAssertTrue(options.noColor)
        XCTAssertEqual(options.view, .cache)
        XCTAssertEqual(options.historyMetric, .socBW)
    }

    func testHistoryMetricAliases() throws {
        XCTAssertEqual(
            try parseArguments(["--history-metric", "SOC"]).historyMetric, .socBW)
        XCTAssertEqual(
            try parseArguments(["--history-metric", "socbw"]).historyMetric, .socBW)
        XCTAssertEqual(
            try parseArguments(["--history-metric", "ram"]).historyMetric, .ram)
        XCTAssertEqual(
            try parseArguments(["--history-metric", "ssd"]).historyMetric, .ssd)
    }

    func testHistoryMetricKeyOrderMatchesDocumentedMap() {
        // Keys 1...8 map to HistoryMetric.allCases in order (NB-148 doc match).
        XCTAssertEqual(
            HistoryMetric.allCases.map(\.title),
            ["RAM", "SOC", "GPU", "ANE", "P-CPU", "E-CPU", "TB4", "SSD"])
    }

    func testRejectsInvalidArguments() {
        XCTAssertThrowsError(try parseArguments(["--rank", "4"]))
        XCTAssertThrowsError(try parseArguments(["--rank", "-1"]))
        XCTAssertThrowsError(try parseArguments(["--rank"]))
        XCTAssertThrowsError(try parseArguments(["--interval-ms", "100"]))
        XCTAssertThrowsError(try parseArguments(["--history-seconds", "5"]))
        XCTAssertThrowsError(try parseArguments(["--tb4-gbps", "0"]))
        XCTAssertThrowsError(try parseArguments(["--tb4-gbps", "nan"]))
        XCTAssertThrowsError(try parseArguments(["--view", "bogus"]))
        XCTAssertThrowsError(try parseArguments(["--history-metric", "bogus"]))
        XCTAssertThrowsError(try parseArguments(["--bogus"]))
    }

    func testUsageTextCoversKeysAndViews() {
        let text = usage()
        XCTAssertTrue(text.contains("--view"))
        XCTAssertTrue(text.contains("--cache-metrics-file"))
        XCTAssertTrue(text.contains("--config-file"))
        XCTAssertTrue(text.contains("--soc-max-gb-s"))
        XCTAssertTrue(text.contains("CACHE"))
        XCTAssertTrue(text.contains("Keys:"))
    }

    func testConfigFileArgumentAndExplicitCliOverridePrecedence() throws {
        var dyn = MonitorDynamicConfig.default
        dyn.gauges.tb4GbpsMax = 120.0
        dyn.gauges.ssdMaxGBs = 3.0
        dyn.gauges.socMaxGBs = 200.0
        dyn.gauges.aneMaxGBs = 32.0

        let implicit = try parseArguments(["--config-file", "/tmp/monitor-cfg.json"])
        XCTAssertEqual(implicit.configFile, "/tmp/monitor-cfg.json")
        let resolvedImplicit = implicit.applying(dynamicConfig: dyn)
        XCTAssertEqual(resolvedImplicit.tb4Gbps, 120.0, accuracy: 1e-9)
        XCTAssertEqual(resolvedImplicit.ssdMaxGBs, 3.0, accuracy: 1e-9)
        XCTAssertEqual(resolvedImplicit.socMaxGBs, 200.0, accuracy: 1e-9)
        XCTAssertEqual(resolvedImplicit.aneMaxGBs, 32.0, accuracy: 1e-9)

        let explicit = try parseArguments(["--ssd-max-gb-s", "1.8", "--tb4-gbps", "40"])
        let resolvedExplicit = explicit.applying(dynamicConfig: dyn)
        XCTAssertEqual(resolvedExplicit.ssdMaxGBs, 1.8, accuracy: 1e-9, "CLI flag overrides dynamic config")
        XCTAssertEqual(resolvedExplicit.tb4Gbps, 40.0, accuracy: 1e-9, "CLI flag overrides dynamic config")
        XCTAssertEqual(resolvedExplicit.socMaxGBs, 200.0, accuracy: 1e-9, "unspecified flags adopt dynamic config")
    }
}

// MARK: - Dynamic SHA-256 config loader & power-of-2 cache maxima

final class MonitorDynamicConfigTests: XCTestCase {
    private var tempDirectories: [URL] = []

    override func tearDown() {
        removeMonitorTempDirectories(tempDirectories)
        tempDirectories.removeAll()
    }

    func testPowerOfTwoDefaultsAndDefaultJSONRoundTrip() throws {
        let cfg = MonitorDynamicConfig.default
        XCTAssertEqual(cfg.reloadIntervalSeconds, 60.0, accuracy: 1e-9)
        XCTAssertEqual(cfg.cache.sqliteNodeMaxGiB, 32.0, accuracy: 1e-9)
        XCTAssertEqual(cfg.cache.resolvedSqliteClusterMaxBytes, 128.0 * 1_073_741_824.0, accuracy: 1.0)
        XCTAssertEqual(cfg.cache.kvRamDcpNodeMaxMiB, 1024.0, accuracy: 1e-9)
        XCTAssertEqual(
            cfg.cache.resolvedClusterKvRamMaxBytes(anySharedMode: false),
            4.0 * 1_073_741_824.0, accuracy: 1.0)
        XCTAssertEqual(cfg.cache.kvRamSharedNodeMaxMiB, 2048.0, accuracy: 1e-9)
        XCTAssertEqual(
            cfg.cache.resolvedClusterKvRamMaxBytes(anySharedMode: true),
            8.0 * 1_073_741_824.0, accuracy: 1.0)
        XCTAssertEqual(cfg.cache.kvDiskDcpNodeMaxGiB, 8.0, accuracy: 1e-9)
        XCTAssertEqual(cfg.cache.kvDiskSharedNodeMaxGiB, 16.0, accuracy: 1e-9)

        let decoded = try MonitorDynamicConfig.decodeMerged(from: MonitorDynamicConfig.defaultJSONData())
        XCTAssertEqual(decoded.cache.sqliteNodeMaxGiB, 32.0, accuracy: 1e-9)
        XCTAssertEqual(decoded.cache.sqliteClusterMaxGiB, 128.0)
        XCTAssertEqual(decoded.cache.kvRamDcpNodeMaxMiB, 1024.0, accuracy: 1e-9)
        XCTAssertEqual(decoded.cache.kvRamSharedNodeMaxMiB, 2048.0, accuracy: 1e-9)
    }

    func testLoaderChecksEveryMinuteViaSHA256AndHandlesMalformedEdits() throws {
        let dir = try makeMonitorTempDirectory("monitor-config")
        tempDirectories = [dir]
        let fileURL = dir.appending(path: MonitorDynamicConfig.defaultFileName)

        let loader = MonitorConfigLoader(
            explicitPath: nil,
            searchDirectoriesOverride: [dir],
            bootstrapIfMissing: true
        )
        // t=0: bootstraps missing file and loads initial SHA-256.
        let initial = loader.refreshIfNeeded(nowMonotonicSeconds: 0.0, force: true)
        XCTAssertTrue(initial.reloaded)
        XCTAssertTrue(FileManager.default.fileExists(atPath: fileURL.path))
        let firstSHA = try XCTUnwrap(loader.currentSHA256())
        XCTAssertEqual(initial.config.cache.sqliteNodeMaxGiB, 32.0, accuracy: 1e-9)

        // Modify file on disk to 64 GiB node / 256 GiB cluster.
        let updatedJSON = """
            {
              "reload_interval_seconds": 60,
              "cache": {
                "sqlite_node_max_gib": 64.0,
                "sqlite_cluster_max_gib": 256.0,
                "kv_disk_dcp_node_max_gib": 16.0
              }
            }
            """
        try Data(updatedJSON.utf8).write(to: fileURL, options: .atomic)

        // t=30s (< 60s reload interval): skipped without reading disk.
        let skipped = loader.refreshIfNeeded(nowMonotonicSeconds: 30.0)
        XCTAssertFalse(skipped.reloaded)
        XCTAssertEqual(skipped.config.cache.sqliteNodeMaxGiB, 32.0, accuracy: 1e-9)

        // t=60s: interval reached -> SHA-256 changed -> reloads 64/256 GiB maxima!
        let reloaded = loader.refreshIfNeeded(nowMonotonicSeconds: 60.0)
        XCTAssertTrue(reloaded.reloaded)
        XCTAssertEqual(reloaded.config.cache.sqliteNodeMaxGiB, 64.0, accuracy: 1e-9)
        XCTAssertEqual(reloaded.config.cache.sqliteClusterMaxGiB, 256.0)
        XCTAssertEqual(reloaded.config.cache.kvDiskDcpNodeMaxGiB, 16.0, accuracy: 1e-9)
        let secondSHA = try XCTUnwrap(loader.currentSHA256())
        XCTAssertNotEqual(firstSHA, secondSHA)

        // t=120s with identical file bytes (same SHA-256): no reload.
        let unchanged = loader.refreshIfNeeded(nowMonotonicSeconds: 120.0)
        XCTAssertFalse(unchanged.reloaded)
        XCTAssertEqual(loader.currentSHA256(), secondSHA)

        // t=180s with malformed partial JSON: preserves 64/256 GiB and does not latch broken SHA.
        try Data("{ broken json".utf8).write(to: fileURL, options: .atomic)
        let malformed = loader.refreshIfNeeded(nowMonotonicSeconds: 180.0)
        XCTAssertFalse(malformed.reloaded)
        XCTAssertEqual(malformed.config.cache.sqliteNodeMaxGiB, 64.0, accuracy: 1e-9)
        XCTAssertEqual(loader.currentSHA256(), secondSHA)
    }

    func testCacheViewReflectsDynamicMaximaWithoutRecompile() throws {
        let now = Date().timeIntervalSince1970
        let kv = TTDDKVStatsFile(
            kvBits: 8, indexerBits: 16, sessions: 4, contextLimit: 1_048_576,
            hotBytes: 128 * 1_048_576, indexerBytes: 16 * 1_048_576,
            diskBytes: 1 * 1_073_741_824, diskFiles: 32,
            maxContextBytes: 4_563_402_752, sharedMode: false, updatedAt: now)
        let cache = TTDDCacheMetricsFile(
            rank: 0, enabled: true, operational: true,
            quotaBytes: 16 * 1_073_741_824,
            usedBytes: 16 * 1_073_741_824,
            actualBytes: 16 * 1_073_741_824,
            updatedAt: now,
            caches: [
                "prefix_snapshot": TTDDCacheStatFile(
                    id: "prefix_snapshot", kindId: 0, label: nil,
                    hits: 10, misses: 2, entries: 8, bytes: 1 << 20)
            ],
            subCaches: nil,
            kv: kv,
            observedAgeSeconds: 1.0)
        let hw = HardwareSample(
            diskTotalBytes: 228 * 1_073_741_824,
            diskFreeBytes: 128 * 1_073_741_824,
            memoryAvailable: true)
        let nodes = (0..<4).map { rank in
            NodeDisplay(
                rank: rank, hardware: hw, metrics: nil, linkAge: 0.1,
                latencyMilliseconds: 0.5, isLocal: rank == 0, cache: cache, kvDisk: nil)
        }

        // Render with default 32G/node (128G cluster) & 8G/node (32G cluster) KV disk maxima.
        let defaultText = MonitorRenderer.render(
            nodes: nodes,
            histories: (0..<4).map { _ in NodeHistory(capacity: 2) },
            monthlyUsage: nil,
            servedModel: "mistral-5-nano",
            columns: 140,
            rows: 38,
            options: MonitorRenderOptions(
                tb4MaxBytesPerSecond: 10e9, ssdMaxBytesPerSecond: 1.5e9,
                pollIntervalSeconds: 1.0, historySeconds: 300, color: false,
                view: .cache, historyMetric: .pcpu, aneMaxGBs: 64, socMaxGBs: 100,
                theme: .neonGreen)
        ).joined(separator: "\n")
        XCTAssertTrue(defaultText.contains("64.0/128G"), "cluster SQLite uses 128G default: \(defaultText)")
        XCTAssertTrue(defaultText.contains("16.0/32G"), "node SQLite uses 32G default: \(defaultText)")
        XCTAssertTrue(defaultText.contains("1.00/8G"), "node KV disk uses 8G DCP default: \(defaultText)")

        // Dynamically update config maxima to 64G/node (256G cluster) & 16G/node KV disk.
        var customCache = MonitorCacheMaxima()
        customCache.sqliteNodeMaxGiB = 64.0
        customCache.sqliteClusterMaxGiB = 256.0
        customCache.kvDiskDcpNodeMaxGiB = 16.0
        let updatedText = MonitorRenderer.render(
            nodes: nodes,
            histories: (0..<4).map { _ in NodeHistory(capacity: 2) },
            monthlyUsage: nil,
            servedModel: "mistral-5-nano",
            columns: 140,
            rows: 38,
            options: MonitorRenderOptions(
                tb4MaxBytesPerSecond: 10e9, ssdMaxBytesPerSecond: 1.5e9,
                pollIntervalSeconds: 1.0, historySeconds: 300, color: false,
                view: .cache, historyMetric: .pcpu, aneMaxGBs: 64, socMaxGBs: 100,
                theme: .neonGreen, cacheMaxima: customCache)
        ).joined(separator: "\n")
        XCTAssertTrue(updatedText.contains("64.0/256G"), "cluster SQLite updates to 256G: \(updatedText)")
        XCTAssertTrue(updatedText.contains("16.0/64G"), "node SQLite updates to 64G: \(updatedText)")
        XCTAssertTrue(updatedText.contains("1.00/16G"), "node KV disk updates to 16G: \(updatedText)")
    }
}

// MARK: - V3 / 2-session monitor coverage

final class V3MonitorCoverageTests: XCTestCase {
    private func options(view: MonitorView) -> MonitorRenderOptions {
        MonitorRenderOptions(
            tb4MaxBytesPerSecond: 10e9, ssdMaxBytesPerSecond: 1.5e9,
            pollIntervalSeconds: 1.0, historySeconds: 300, color: false,
            view: view, historyMetric: .pcpu, aneMaxGBs: 64, socMaxGBs: 100,
            theme: .neonGreen)
    }

    func testKVProfileShowsTwoSessionHotWindowAndV3EngineTag() throws {
        let now = Date().timeIntervalSince1970
        let v1KV = TTDDKVStatsFile(
            kvBits: 8, indexerBits: 8, sessions: 2, contextLimit: 1_048_576,
            hotBytes: 162_660_352, indexerBytes: 2_162_688, diskBytes: 0,
            diskFiles: 16, maxContextBytes: 2_281_701_376, sharedMode: false,
            updatedAt: now, hotWindowTokens: 65_536, engine: "mistral-5-nano")
        let v3KV = TTDDKVStatsFile(
            kvBits: 8, indexerBits: 8, sessions: 16, contextLimit: 65_536,
            hotBytes: 188_748_608, indexerBytes: 69_206_016, diskBytes: 0,
            diskFiles: 1, maxContextBytes: 285_212_672, sharedMode: false,
            updatedAt: now, hotWindowTokens: 42_752, engine: "v3-exact-mxfp4")
        func cache(_ kv: TTDDKVStatsFile) -> TTDDCacheMetricsFile {
            TTDDCacheMetricsFile(
                rank: 0, enabled: true, operational: true, quotaBytes: 32 << 30,
                usedBytes: 1 << 20, actualBytes: 1 << 20, updatedAt: now,
                caches: [:], subCaches: nil, kv: kv, observedAgeSeconds: 0.5)
        }
        let nodes: [NodeDisplay] = [
            NodeDisplay(rank: 0, hardware: HardwareSample(memoryAvailable: true), metrics: nil,
                linkAge: 0.1, latencyMilliseconds: 0.5, isLocal: true, cache: cache(v1KV), kvDisk: nil),
            NodeDisplay(rank: 1, hardware: HardwareSample(memoryAvailable: true), metrics: nil,
                linkAge: 0.1, latencyMilliseconds: 0.5, isLocal: false, cache: cache(v3KV), kvDisk: nil,
                v2: TTDDV2MetricsFile(engine: "v3-exact-mxfp4", rank: 1, pid: 1,
                    activeSessions: 1, waveMode: "1W", treeWidthV: 1,
                    indexerTokens: 1024, kvRamTokens: 1024, iogpuMiB: 4032.03,
                    updatedAt: now), v2AgeSeconds: 0.2),
            NodeDisplay(rank: 2, hardware: nil, metrics: nil, linkAge: nil,
                latencyMilliseconds: nil, isLocal: false, cache: nil, kvDisk: nil),
            NodeDisplay(rank: 3, hardware: nil, metrics: nil, linkAge: nil,
                latencyMilliseconds: nil, isLocal: false, cache: nil, kvDisk: nil),
        ]
        let cacheText = MonitorRenderer.render(
            nodes: nodes, histories: (0..<4).map { _ in NodeHistory(capacity: 2) },
            monthlyUsage: nil, servedModel: "mistral-5-nano-v3", columns: 160, rows: 38,
            options: options(view: .cache)).joined(separator: "\n")
        XCTAssertTrue(cacheText.contains("Mistral 5 Nano V3"), cacheText)
        XCTAssertTrue(cacheText.contains("8b/8b 2s 1M/64K [DCP]"), cacheText)
        XCTAssertTrue(cacheText.contains("8b/8b 16s 64K/42K [V3]"), cacheText)
        XCTAssertTrue(cacheText.contains("[x] V3"), "all-page footer advertises V3 view")

        let v3Nodes = nodes.map { node -> NodeDisplay in
            var copy = node
            if copy.rank == 0 { copy.v2 = nodes[1].v2; copy.v2AgeSeconds = 0.2 }
            return copy
        }
        let v3Text = MonitorRenderer.render(
            nodes: v3Nodes, histories: (0..<4).map { _ in NodeHistory(capacity: 2) },
            monthlyUsage: nil, servedModel: "mistral-5-nano-v3", columns: 160, rows: 30,
            options: options(view: .v3)).joined(separator: "\n")
        XCTAssertTrue(v3Text.contains("[V3-EXACT] node1"), v3Text)
        XCTAssertTrue(v3Text.contains("engine=v3-exact-mxfp4"), v3Text)
    }

    func testCacheMetricsReaderDoesNotLetV2SidecarShadowLiveMetrics() throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "v3-monitor-metrics-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let liveURL = dir.appending(path: "ttdd-rank0.metrics.json")
        let v2URL = dir.appending(path: "ttdd-rank0.v2.metrics.json")
        let now = Date().timeIntervalSince1970
        let liveJSON = """
        {"rank":0,"pid":\(getpid()),"model":"mistral-5-nano","state":"decode",
         "prompt_tokens":10,"max_tokens":20,"prefill_tokens":10,"prefill_elapsed_ms":1,
         "prefill_tok_per_sec":100,"decode_tokens":4,"decode_elapsed_ms":1,
         "decode_tok_per_sec":12,"attempt":1,"max_attempts":1,"updated_at":\(now)}
        """
        let v2JSON = """
        {"engine":"v3-exact-mxfp4","rank":0,"pid":\(getpid()),"active_sessions":1,
         "wave_mode":"1W","tree_width_v":1,"indexer_tokens":1024,"kv_ram_tokens":1024,
         "iogpu_mib":4032.0,"swapouts_delta":0,"swapins_delta":0,"updated_at":\(now)}
        """
        try Data(liveJSON.utf8).write(to: liveURL)
        try Data(v2JSON.utf8).write(to: v2URL)
        try FileManager.default.setAttributes(
            [.modificationDate: Date(timeIntervalSinceNow: -10)], ofItemAtPath: liveURL.path)
        let reader = TTDDMetricsReader(explicitPath: nil, searchDirectoriesOverride: [dir])
        let snapshot = try XCTUnwrap(reader.latestSnapshot())
        XCTAssertEqual(snapshot.file.model, "mistral-5-nano")
        XCTAssertEqual(snapshot.file.decodeTokPerSec, 12.0, accuracy: 1e-9)
    }

    func testFreshV3SidecarKeepsIdleCacheLiveWhileV1StaleRemainsStale() throws {
        let now = Date().timeIntervalSince1970
        let kv = TTDDKVStatsFile(
            kvBits: 8, indexerBits: 8, sessions: 1, contextLimit: 65_536,
            hotBytes: 1 << 20, indexerBytes: 1 << 20, diskBytes: 0, diskFiles: 1,
            maxContextBytes: 1 << 20, sharedMode: false, updatedAt: now - 120,
            hotWindowTokens: 42_752, engine: "v3-exact-mxfp4")
        let staleCache = TTDDCacheMetricsFile(
            rank: 0, enabled: true, operational: true, quotaBytes: 1 << 30,
            usedBytes: 0, actualBytes: 0, updatedAt: now - 120,
            caches: ["prefix_snapshot": TTDDCacheStatFile(
                id: "prefix_snapshot", kindId: 0, label: nil,
                hits: 9, misses: 1, entries: 1, bytes: 1)],
            subCaches: nil, kv: kv, observedAgeSeconds: 120)
        let v3 = TTDDV2MetricsFile(
            engine: "v3-exact-mxfp4", rank: 0, pid: 1, activeSessions: 0,
            waveMode: "1W", treeWidthV: 1, indexerTokens: 0, kvRamTokens: 0,
            iogpuMiB: 4032.03, updatedAt: now)
        let live = NodeDisplay(
            rank: 0, hardware: HardwareSample(memoryAvailable: true), metrics: nil,
            linkAge: 0.1, latencyMilliseconds: 0.5, isLocal: true,
            cache: staleCache, kvDisk: nil, v2: v3, v2AgeSeconds: 0.2)
        let stale = NodeDisplay(
            rank: 1, hardware: HardwareSample(memoryAvailable: true), metrics: nil,
            linkAge: 0.1, latencyMilliseconds: 0.5, isLocal: false,
            cache: staleCache, kvDisk: nil)
        let nodes: [NodeDisplay] = [live, stale,
            NodeDisplay(rank: 2, hardware: nil, metrics: nil, linkAge: nil,
                latencyMilliseconds: nil, isLocal: false, cache: nil, kvDisk: nil),
            NodeDisplay(rank: 3, hardware: nil, metrics: nil, linkAge: nil,
                latencyMilliseconds: nil, isLocal: false, cache: nil, kvDisk: nil)]
        let text = MonitorRenderer.render(
            nodes: nodes, histories: (0..<4).map { _ in NodeHistory(capacity: 2) },
            monthlyUsage: nil, servedModel: "mistral-5-nano-v3", columns: 160, rows: 38,
            options: options(view: .cache)).joined(separator: "\n")
        XCTAssertTrue(text.contains("90.0%"), text)
        XCTAssertTrue(text.contains("STALE"), "v1 node without v3 sidecar remains stale")
    }
}
