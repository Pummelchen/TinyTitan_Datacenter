import Foundation
import TTDDCore

/// Direct point-to-point ring link endpoints for one rank in the 4-node ring.
public struct RankEndpoints: Equatable, Sendable {
    public let rank: Rank
    public let bindPrevIP: String
    public let bindPrevPort: UInt16
    public let connectNextIP: String
    public let connectNextPort: UInt16

    public init(
        rank: Rank,
        bindPrevIP: String,
        bindPrevPort: UInt16,
        connectNextIP: String,
        connectNextPort: UInt16
    ) {
        self.rank = rank
        self.bindPrevIP = bindPrevIP
        self.bindPrevPort = bindPrevPort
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

    /// Production direct Thunderbolt 4 `/30` ring (`10.44.x.x`, MTU 9000).
    public static func productionThunderbolt(port: UInt16 = 44550) -> RingTopology {
        let prevBindIPs = ["10.44.41.1", "10.44.12.2", "10.44.23.2", "10.44.34.2"]
        let nextPeerIPs = ["10.44.12.2", "10.44.23.2", "10.44.34.2", "10.44.41.1"]
        return RingTopology(endpoints: (0..<4).map { r in
            RankEndpoints(
                rank: Rank(rawValue: UInt8(r))!,
                bindPrevIP: prevBindIPs[r],
                bindPrevPort: port,
                connectNextIP: nextPeerIPs[r],
                connectNextPort: port
            )
        })
    }

    /// Local 4-rank `127.0.0.1` loopback ring for deterministic unit & integration testing.
    public static func loopback(basePort: UInt16) -> RingTopology {
        RingTopology(endpoints: (0..<4).map { r in
            let nextR = (r + 1) & 3
            return RankEndpoints(
                rank: Rank(rawValue: UInt8(r))!,
                bindPrevIP: "127.0.0.1",
                bindPrevPort: basePort + UInt16(r),
                connectNextIP: "127.0.0.1",
                connectNextPort: basePort + UInt16(nextR)
            )
        })
    }
}
