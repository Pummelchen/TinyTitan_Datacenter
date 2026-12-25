import Foundation
import XCTest
@testable import Core

final class CoreTests: XCTestCase {
    func testRankAcceptsOnlyTheFourClusterRanks() throws {
        for value in UInt8(0)...UInt8(3) {
            XCTAssertEqual(try XCTUnwrap(Rank(rawValue: value)).rawValue, value)
        }
        XCTAssertNil(Rank(rawValue: 4))
        XCTAssertNil(Rank(rawValue: UInt8.max))
    }

    func testRankCodableIsAValidatedInteger() throws {
        XCTAssertEqual(try canonicalEncode(Rank.three), Data("3".utf8))
        XCTAssertEqual(try JSONDecoder().decode(Rank.self, from: Data("0".utf8)), Rank(rawValue: 0))
        XCTAssertThrowsError(try JSONDecoder().decode(Rank.self, from: Data("4".utf8)))
    }

    func testNodeIDMapsCanonicalNamesToUniqueRanks() throws {
        let nodes = try (1...4).map { try NodeID(name: "node\($0)") }
        XCTAssertEqual(nodes.map(\.name), ["node1", "node2", "node3", "node4"])
        XCTAssertEqual(nodes.map(\.rank.rawValue), [0, 1, 2, 3])
        XCTAssertEqual(Set(nodes.map(\.rank)).count, 4)
        XCTAssertEqual(try NodeID(name: "node3", rank: Rank.two), nodes[2])
    }

    func testNodeIDRejectsInvalidNamesAndRankMismatch() {
        for name in ["", "Node1", "node_1", "node5", "node1.local", " node1", "node1 "] {
            XCTAssertThrowsError(try NodeID(name: name), "accepted invalid node name: \(name)")
        }
        XCTAssertThrowsError(try NodeID(name: "node1", rank: Rank.one))
    }

    func testNodeIDCodableUsesCanonicalNameAndValidatesIt() throws {
        let node = try NodeID(name: "node2")
        XCTAssertEqual(try canonicalEncode(node), Data("\"node2\"".utf8))
        XCTAssertEqual(try JSONDecoder().decode(NodeID.self, from: Data("\"node2\"".utf8)), node)
        XCTAssertThrowsError(try JSONDecoder().decode(NodeID.self, from: Data("\"NODE2\"".utf8)))
    }

    func testDigestRequiresExactly32BytesAndCanonicalLowercaseHex() throws {
        let bytes = Data((0..<32).map(UInt8.init))
        let digest = try Digest(bytes: bytes)
        XCTAssertEqual(digest.bytes, bytes)
        XCTAssertEqual(digest.hex, "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f")
        XCTAssertEqual(try Digest(hex: digest.hex), digest)

        for count in [0, 31, 33] {
            XCTAssertThrowsError(try Digest(bytes: Data(repeating: 0, count: count)))
        }
        for hex in [
            "", String(repeating: "0", count: 63), String(repeating: "0", count: 65),
            String(repeating: "A", count: 64), String(repeating: "g", count: 64)
        ] {
            XCTAssertThrowsError(try Digest(hex: hex), "accepted invalid digest hex: \(hex)")
        }
        XCTAssertThrowsError(try JSONDecoder().decode(Digest.self, from: Data("\"\(String(repeating: "A", count: 64))\"".utf8)))
    }

    func testSHA256UsesTheStandardContentDigest() throws {
        XCTAssertEqual(
            Digest.sha256(Data("abc".utf8)).hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        )
    }

    func testClusterIdentityRequiresExactlyFourDistinctRanks() throws {
        let identity = try makeIdentity()
        XCTAssertEqual(identity.nodePackageDigests.count, 4)

        for count in 0..<4 {
            let entries = try (0..<count).map {
                (try NodeID(name: "node\($0 + 1)"), try Digest(bytes: Data(repeating: UInt8($0), count: 32)))
            }
            XCTAssertThrowsError(try makeIdentity(entries: entries))
        }

        let duplicateRank = """
            {
              "modelIdentity":"synthetic-model",
              "nodePackageDigests":[
                {"digest":"\(zeroHex)","node":"node1"},
                {"digest":"\(zeroHex)","node":"node1"},
                {"digest":"\(zeroHex)","node":"node3"},
                {"digest":"\(zeroHex)","node":"node4"}
              ],
              "packageFormatVersion":1,
              "protocolVersion":1,
              "topologyIdentity":"synthetic-ring"
            }
            """
        XCTAssertThrowsError(try JSONDecoder().decode(ClusterIdentity.self, from: Data(duplicateRank.utf8)))
    }

    func testClusterIdentityCanonicalDigestIsIndependentOfDictionaryOrder() throws {
        let forward = try makeIdentity()
        let reversed = try makeIdentity(entries: Array(try identityEntries().reversed()))
        XCTAssertEqual(forward, reversed)
        XCTAssertEqual(try forward.canonicalEncoding(), try reversed.canonicalEncoding())
        XCTAssertEqual(try forward.canonicalDigest(), try reversed.canonicalDigest())
    }

    func testClusterIdentityDigestChangesForEveryBoundField() throws {
        let baseline = try makeIdentity().canonicalDigest()
        XCTAssertNotEqual(try makeIdentity(protocolVersion: 2).canonicalDigest(), baseline)
        XCTAssertNotEqual(try makeIdentity(packageFormatVersion: 2).canonicalDigest(), baseline)
        XCTAssertNotEqual(try makeIdentity(modelIdentity: "synthetic-model-b").canonicalDigest(), baseline)
        XCTAssertNotEqual(try makeIdentity(topologyIdentity: "synthetic-ring-b").canonicalDigest(), baseline)

        var changedEntries = try identityEntries()
        changedEntries[2].1 = try Digest(bytes: Data(repeating: 0xff, count: 32))
        XCTAssertNotEqual(try makeIdentity(entries: changedEntries).canonicalDigest(), baseline)
    }

    func testClusterIdentityDigestUsesDomainSeparation() throws {
        let identity = try makeIdentity()
        XCTAssertNotEqual(try identity.canonicalDigest(), Digest.sha256(try identity.canonicalEncoding()))
    }

    func testPackageVerificationStatesHaveDistinctStableCodableNames() throws {
        let states: [PackageVerificationState] = [.synthetic, .unverified, .verified]
        XCTAssertEqual(
            try states.map { try canonicalEncode($0) },
            [
                Data("\"synthetic\"".utf8), Data("\"unverified\"".utf8), Data("\"verified\"".utf8)
            ])
        for state in states {
            XCTAssertEqual(try JSONDecoder().decode(PackageVerificationState.self, from: canonicalEncode(state)), state)
        }
    }

    func testRunAndSequenceIDsPreserveFullUInt64ValuesWithoutRandomness() throws {
        let run = RunID(rawValue: UInt64.max)
        let sequence = SequenceID(rawValue: 0)
        XCTAssertEqual(run.rawValue, UInt64.max)
        XCTAssertEqual(sequence.rawValue, 0)
        XCTAssertEqual(try canonicalEncode(run), Data("\(UInt64.max)".utf8))
        XCTAssertEqual(try canonicalEncode(sequence), Data("0".utf8))
        XCTAssertEqual(try JSONDecoder().decode(RunID.self, from: canonicalEncode(run)), run)
        XCTAssertEqual(try JSONDecoder().decode(SequenceID.self, from: canonicalEncode(sequence)), sequence)
    }

    func testPinnedSerialWorkerMaintainsPersistentUserInteractivePthreadAndFIFO() throws {
        let worker = PinnedSerialWorker(label: "ttdd.test.pinned", affinityTag: 2, spinMicroseconds: 100)
        defer { worker.shutdown() }

        let expectedTID = worker.pinnedThreadID
        XCTAssertNotEqual(expectedTID, 0)

        let lock = NSLock()
        nonisolated(unsafe) var observedTIDs: [UInt64] = []
        nonisolated(unsafe) var observedOrder: [Int] = []
        nonisolated(unsafe) var observedQoS: [qos_class_t] = []

        let grp = DispatchGroup()
        for step in 0..<64 {
            grp.enter()
            worker.async {
                var tid: UInt64 = 0
                _ = pthread_threadid_np(nil, &tid)
                var qos = QOS_CLASS_UNSPECIFIED
                var rel: Int32 = 0
                _ = pthread_get_qos_class_np(pthread_self(), &qos, &rel)
                lock.lock()
                observedTIDs.append(tid)
                observedOrder.append(step)
                observedQoS.append(qos)
                lock.unlock()
                grp.leave()
            }
        }
        grp.wait()

        XCTAssertEqual(observedOrder, Array(0..<64))
        XCTAssertEqual(Set(observedTIDs), [expectedTID])
        XCTAssertTrue(observedQoS.allSatisfy { $0 == QOS_CLASS_USER_INTERACTIVE })

        for iter in 0..<256 {
            var localCaptured = iter
            let syncResult = try worker.sync { () -> (UInt64, Int) in
                localCaptured += 1
                var tid: UInt64 = 0
                _ = pthread_threadid_np(nil, &tid)
                let nested = try worker.sync { localCaptured }
                return (tid, nested)
            }
            XCTAssertEqual(syncResult.0, expectedTID)
            XCTAssertEqual(syncResult.1, iter + 1)
        }
    }

    func testMachVMStatsCaptureAndDeltaZeroSwapClassification() {
        let snap1 = MachVMStatsSnapshot.capture()
        XCTAssertGreaterThan(snap1.pageins, 0)
        let snap2 = MachVMStatsSnapshot.capture()
        let liveDelta = snap2.delta(since: snap1)
        XCTAssertEqual(liveDelta.isZeroSwap, liveDelta.swapins == 0 && liveDelta.swapouts == 0)

        let base = MachVMStatsSnapshot(pageins: 100, pageouts: 10, swapins: 5, swapouts: 2, compressions: 50, decompressions: 20)
        let same = MachVMStatsSnapshot(pageins: 120, pageouts: 10, swapins: 5, swapouts: 2, compressions: 60, decompressions: 25)
        let d0 = same.delta(since: base)
        XCTAssertTrue(d0.isZeroSwap)
        XCTAssertEqual(d0.pageins, 20)
        XCTAssertEqual(d0.decompressions, 5)

        let swappedIn = MachVMStatsSnapshot(pageins: 130, pageouts: 10, swapins: 6, swapouts: 2, compressions: 60, decompressions: 25)
        XCTAssertFalse(swappedIn.delta(since: base).isZeroSwap)
    }
}

private let zeroHex = String(repeating: "0", count: 64)

private func identityEntries(seed: UInt8 = 0) throws -> [(NodeID, Digest)] {
    try (1...4).map {
        (try NodeID(name: "node\($0)"), try Digest(bytes: Data(repeating: UInt8($0) &+ seed, count: 32)))
    }
}

private func makeIdentity(
    protocolVersion: UInt16 = 1,
    packageFormatVersion: UInt16 = 1,
    modelIdentity: String = "synthetic-model",
    topologyIdentity: String = "synthetic-ring",
    entries: [(NodeID, Digest)]? = nil
) throws -> ClusterIdentity {
    try ClusterIdentity(
        protocolVersion: protocolVersion,
        packageFormatVersion: packageFormatVersion,
        modelIdentity: modelIdentity,
        topologyIdentity: topologyIdentity,
        nodePackageDigests: Dictionary(uniqueKeysWithValues: entries ?? identityEntries())
    )
}

private func canonicalEncode<T: Encodable>(_ value: T) throws -> Data {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    return try encoder.encode(value)
}
