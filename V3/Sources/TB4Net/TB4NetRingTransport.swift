import Core
import Foundation
import Transport

public extension BidirectionalRingTransport {
    static func connect(
        rank: Rank,
        topology: RingTopology,
        clusterDigest: Digest,
        maxPayloadBytes: Int = 128 * 1024,
        timeoutSeconds: Int = 10,
        forceFP32Wire: Bool = false
    ) throws -> BidirectionalRingTransport {
        try TB4NetRingConnector.connect(
            rank: rank,
            topology: topology,
            clusterDigest: clusterDigest,
            maxPayloadBytes: maxPayloadBytes,
            timeoutSeconds: timeoutSeconds,
            forceFP32Wire: forceFP32Wire
        )
    }
}

struct TB4NetBenchmarkConnection {
    let transport: BidirectionalRingTransport
    let next: TB4NetFrameChannel
    let previous: TB4NetFrameChannel
}

public enum TB4NetRingConnector {
    public static func connect(
        rank: Rank,
        topology: RingTopology,
        clusterDigest: Digest,
        maxPayloadBytes: Int = 128 * 1024,
        timeoutSeconds: Int = 10,
        forceFP32Wire: Bool = false
    ) throws -> BidirectionalRingTransport {
        try connectForBenchmark(
            rank: rank,
            topology: topology,
            clusterDigest: clusterDigest,
            maxPayloadBytes: maxPayloadBytes,
            timeoutSeconds: timeoutSeconds,
            forceFP32Wire: forceFP32Wire
        ).transport
    }

    static func connectForBenchmark(
        rank: Rank,
        topology: RingTopology,
        clusterDigest: Digest,
        maxPayloadBytes: Int,
        timeoutSeconds: Int,
        forceFP32Wire: Bool = false
    ) throws -> TB4NetBenchmarkConnection {
        guard maxPayloadBytes >= 0,
            maxPayloadBytes <= Int(WireFrameHeader.maxPayloadBytes),
            timeoutSeconds > 0,
            timeoutSeconds <= Int(UInt32.max) / 1_000
        else { throw TB4NetFrameChannelError.invalidArgument }
        let endpoint = topology.endpoints(for: rank)
        let previousRank = Rank.allCases[Int((rank.rawValue + 3) & 3)]
        let previous = topology.endpoints(for: previousRank)
        let timeoutMilliseconds = UInt32(timeoutSeconds) * 1_000
        let maxMessageBytes = UInt32(max(maxPayloadBytes, 32)) + UInt32(WireFrameHeader.byteCount)
        let next: TB4NetFrameChannel
        let previousChannel: TB4NetFrameChannel
        if topology.requiresThunderboltValidation {
            let discoveryTimeout =
                ProcessInfo.processInfo.environment["TTDD_TB4_DISCOVERY_TIMEOUT_MS"]
                .flatMap { UInt32($0) } ?? TB4CableDiscovery.defaultTimeoutMilliseconds
            let links = try TB4CableDiscovery.discover(
                rank: rank, timeoutMilliseconds: discoveryTimeout)
            let pair = try TB4CableDiscovery.nextAndPreviousLinks(rank: rank, links: links)
            next = try TB4NetFrameChannel(
                localInterface: pair.next.interfaceName,
                localMAC: pair.next.localMAC,
                peerMAC: pair.next.peerMAC,
                localPort: endpoint.bindNextPort,
                peerPort: endpoint.connectNextPort,
                timeoutMilliseconds: timeoutMilliseconds,
                maxMessageBytes: maxMessageBytes
            )
            do {
                previousChannel = try TB4NetFrameChannel(
                    localInterface: pair.previous.interfaceName,
                    localMAC: pair.previous.localMAC,
                    peerMAC: pair.previous.peerMAC,
                    localPort: endpoint.bindPrevPort,
                    peerPort: previous.bindNextPort,
                    timeoutMilliseconds: timeoutMilliseconds,
                    maxMessageBytes: maxMessageBytes
                )
            } catch {
                next.close()
                throw error
            }
        } else {
            next = try TB4NetFrameChannel(
                localHost: endpoint.bindNextIP,
                localPort: endpoint.bindNextPort,
                peerHost: endpoint.connectNextIP,
                peerPort: endpoint.connectNextPort,
                timeoutMilliseconds: timeoutMilliseconds,
                maxMessageBytes: maxMessageBytes
            )
            do {
                previousChannel = try TB4NetFrameChannel(
                    localHost: endpoint.bindPrevIP,
                    localPort: endpoint.bindPrevPort,
                    peerHost: previous.bindNextIP,
                    peerPort: previous.bindNextPort,
                    timeoutMilliseconds: timeoutMilliseconds,
                    maxMessageBytes: maxMessageBytes
                )
            } catch {
                next.close()
                throw error
            }
        }
        let transport = BidirectionalRingTransport(
            rank: rank,
            clusterDigest: clusterDigest,
            sockNext: next,
            sockPrev: previousChannel,
            maxPayloadBytes: maxPayloadBytes,
            forceFP32Wire: forceFP32Wire
        )
        do {
            try transport.performHandshake()
        } catch {
            transport.close()
            throw error
        }
        return TB4NetBenchmarkConnection(
            transport: transport,
            next: next,
            previous: previousChannel
        )
    }
}
