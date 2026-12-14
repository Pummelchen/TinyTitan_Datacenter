import Foundation
import Core

/// Direct point-to-point ring link endpoints for one rank in the 4-node ring.
public struct RankEndpoints: Equatable, Sendable {
    public let rank: Rank
    public let bindPrevIP: String
    public let bindPrevPort: UInt16
    public let bindNextIP: String
    public let bindNextPort: UInt16
    public let connectNextIP: String
    public let connectNextPort: UInt16

    public init(
        rank: Rank,
        bindPrevIP: String,
        bindPrevPort: UInt16,
        bindNextIP: String? = nil,
        bindNextPort: UInt16? = nil,
        connectNextIP: String,
        connectNextPort: UInt16
    ) {
        self.rank = rank
        self.bindPrevIP = bindPrevIP
        self.bindPrevPort = bindPrevPort
        self.bindNextIP = bindNextIP ?? bindPrevIP
        self.bindNextPort = bindNextPort ?? connectNextPort
        self.connectNextIP = connectNextIP
        self.connectNextPort = connectNextPort
    }
}

/// Physical 4-node ring topology (`node1 -- node2 -- node3 -- node4 -- node1`).
public struct RingTopology: Equatable, Sendable {
    public let endpoints: [RankEndpoints]

    public init(endpoints: [RankEndpoints]) {
        precondition(endpoints.count == 4, "RingTopology requires exactly 4 ranks")
        self.endpoints = endpoints
    }

    public func endpoints(for rank: Rank) -> RankEndpoints {
        endpoints[Int(rank.rawValue)]
    }

    public var requiresThunderboltValidation: Bool {
        endpoints.contains {
            $0.bindPrevIP != "127.0.0.1" || $0.bindNextIP != "127.0.0.1"
                || $0.connectNextIP != "127.0.0.1"
        }
    }

    /// Production direct Thunderbolt 4 `/30` ring (`10.44.x.x`, MTU 9000).
    public static func productionThunderbolt(port: UInt16 = 44550) -> RingTopology {
        let prevBindIPs = ["10.44.41.1", "10.44.12.2", "10.44.23.2", "10.44.34.2"]
        let nextLocalIPs = ["10.44.12.1", "10.44.23.1", "10.44.34.1", "10.44.41.2"]
        let nextPeerIPs = ["10.44.12.2", "10.44.23.2", "10.44.34.2", "10.44.41.1"]
        return RingTopology(
            endpoints: Rank.allCases.enumerated().map { r, rank in
                RankEndpoints(
                    rank: rank,
                    bindPrevIP: prevBindIPs[r],
                    bindPrevPort: port,
                    bindNextIP: nextLocalIPs[r],
                    bindNextPort: port,
                    connectNextIP: nextPeerIPs[r],
                    connectNextPort: port
                )
            })
    }

    /// Validates the current rank's two physical links before any production connection.
    public static func validatedProductionThunderbolt(rank: Rank, port: UInt16 = 44550) throws -> RingTopology {
        let topology = productionThunderbolt(port: port)
        let endpoints = topology.endpoints(for: rank)
        let nextLocalIPs = ["10.44.12.1", "10.44.23.1", "10.44.34.1", "10.44.41.2"]
        let previousPeerIPs = ["10.44.41.2", "10.44.12.1", "10.44.23.1", "10.44.34.1"]
        let index = Int(rank.rawValue)
        let previous = try ThunderboltLinkDiscoverer.discover(localAddress: endpoints.bindPrevIP)
        let next = try ThunderboltLinkDiscoverer.discover(localAddress: nextLocalIPs[index])
        try previous.requirePeer(previousPeerIPs[index])
        try next.requirePeer(endpoints.connectNextIP)
        return topology
    }

    /// Local 4-rank `127.0.0.1` loopback ring for deterministic unit & integration testing.
    public static func loopback(basePort: UInt16) -> RingTopology {
        RingTopology(
            endpoints: Rank.allCases.enumerated().map { r, rank in
                let nextR = (r + 1) & 3
                return RankEndpoints(
                    rank: rank,
                    bindPrevIP: "127.0.0.1",
                    bindPrevPort: basePort + UInt16(r),
                    bindNextPort: basePort + 4 + UInt16(r),
                    connectNextIP: "127.0.0.1",
                    connectNextPort: basePort + UInt16(nextR)
                )
            })
    }
}
