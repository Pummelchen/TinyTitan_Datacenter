import Core
import Foundation
import Transport

public struct TB4DiscoveredLink: Equatable, Sendable {
    public let interfaceName: String
    public let localMAC: [UInt8]
    public let peerRank: UInt8
    public let peerMAC: [UInt8]

    public init(interfaceName: String, localMAC: [UInt8], peerRank: UInt8, peerMAC: [UInt8]) {
        self.interfaceName = interfaceName
        self.localMAC = localMAC
        self.peerRank = peerRank
        self.peerMAC = peerMAC
    }
}

public enum TB4CableDiscoveryError: Error, CustomStringConvertible, Sendable {
    case interfaceCount(Int)
    case discoveryFailed(Int32)
    case timeout(String)
    case unlikelyPeer(String)
    case hardwareIdentityMismatch(String)

    public var description: String {
        switch self {
        case .interfaceCount(let count):
            "TB4 cable detection requires exactly 2 Thunderbolt interfaces, found \(count)"
        case .discoveryFailed(let status):
            "TB4 cable peer discovery failed with status \(status)"
        case .timeout(let detail):
            "TB4 cable peer discovery timed out: \(detail)"
        case .unlikelyPeer(let detail):
            "TB4 cable topology is not a rank-order ring: \(detail)"
        case .hardwareIdentityMismatch(let detail):
            "TB4 cable hardware MAC/rank validation failed: \(detail)"
        }
    }
}

@_silgen_name("wt_tb4_discover_peers")
private func wtDiscoverPeers(
    _ ifnames: UnsafePointer<UnsafePointer<CChar>?>?,
    _ ifCount: UInt32,
    _ localRank: UInt8,
    _ peerRanks: UnsafeMutablePointer<UInt8>,
    _ peerMACs: UnsafeMutablePointer<UInt8>,
    _ timeoutMs: UInt32
) -> Int32

public enum TB4CableDiscovery {
    public static let defaultTimeoutMilliseconds: UInt32 = 15_000

    private static func formatMAC(_ bytes: [UInt8]) -> String {
        bytes.map { String(format: "%02x", $0) }.joined(separator: ":")
    }

    public static func validateHardwareIdentity(
        rank: Rank,
        link: TB4DiscoveredLink,
        requirePermanentTable: Bool = ProcessInfo.processInfo.environment["TTDD_TB4_ALLOW_UNLISTED_MAC"] != "1"
    ) throws {
        guard link.localMAC.count == 6, link.peerMAC.count == 6 else {
            throw TB4CableDiscoveryError.hardwareIdentityMismatch(
                "\(link.interfaceName) invalid MAC byte length")
        }
        guard link.peerRank <= 3, link.peerRank != rank.rawValue else {
            throw TB4CableDiscoveryError.hardwareIdentityMismatch(
                "\(link.interfaceName) invalid peer rank \(link.peerRank) for local rank \(rank.rawValue)")
        }
        let allZero = [UInt8](repeating: 0, count: 6)
        guard link.localMAC != link.peerMAC,
            link.peerMAC != allZero,
            (link.peerMAC[0] & 1) == 0
        else {
            throw TB4CableDiscoveryError.hardwareIdentityMismatch(
                "\(link.interfaceName) invalid/multicast/self peer MAC \(formatMAC(link.peerMAC))")
        }
        if requirePermanentTable {
            let localMACText = formatMAC(link.localMAC)
            let peerMACText = formatMAC(link.peerMAC)
            let expectedLocalNodeID = rank.rawValue &+ 1
            let expectedPeerNodeID = link.peerRank &+ 1
            guard let localNode = WebTransportTB4RingNode.find(mac: localMACText),
                localNode.nodeID == expectedLocalNodeID
            else {
                throw TB4CableDiscoveryError.hardwareIdentityMismatch(
                    "\(link.interfaceName) local MAC \(localMACText) is not authorized for rank \(rank.rawValue)")
            }
            guard let peerNode = WebTransportTB4RingNode.find(mac: peerMACText),
                peerNode.nodeID == expectedPeerNodeID
            else {
                throw TB4CableDiscoveryError.hardwareIdentityMismatch(
                    "\(link.interfaceName) peer MAC \(peerMACText) is not authorized for peer rank \(link.peerRank)")
            }
        }
    }

    public static func discover(
        rank: Rank,
        timeoutMilliseconds: UInt32 = TB4CableDiscovery.defaultTimeoutMilliseconds
    ) throws -> [TB4DiscoveredLink] {
        let hardware = try ThunderboltLinkDiscoverer.discoverHardwareInterfaces()
        guard hardware.count == 2 else {
            throw TB4CableDiscoveryError.interfaceCount(hardware.count)
        }
        let cStrings: [UnsafeMutablePointer<CChar>?] = hardware.map { item in
            strdup(item.name)
        }
        defer { cStrings.forEach { pointer in free(pointer) } }
        let pointers: [UnsafePointer<CChar>?] = cStrings.map { pointer in
            pointer.map { UnsafePointer($0) }
        }
        var peerRanks = [UInt8](repeating: 0xFF, count: hardware.count)
        var peerMACs = [UInt8](repeating: 0, count: hardware.count * 6)
        let status = pointers.withUnsafeBufferPointer { buffer in
            wtDiscoverPeers(
                buffer.baseAddress, UInt32(hardware.count), rank.rawValue,
                &peerRanks, &peerMACs, timeoutMilliseconds)
        }
        guard status == 0 else {
            if status == -3 {
                throw TB4CableDiscoveryError.timeout(
                    hardware.map(\.name).joined(separator: ", "))
            }
            throw TB4CableDiscoveryError.discoveryFailed(status)
        }
        var links: [TB4DiscoveredLink] = []
        links.reserveCapacity(hardware.count)
        for (index, item) in hardware.enumerated() {
            let start = index * 6
            let link = TB4DiscoveredLink(
                interfaceName: item.name,
                localMAC: item.macAddress,
                peerRank: peerRanks[index],
                peerMAC: Array(peerMACs[start..<(start + 6)])
            )
            try validateHardwareIdentity(rank: rank, link: link)
            links.append(link)
        }
        return links
    }

    public static func nextAndPreviousLinks(
        rank: Rank,
        links: [TB4DiscoveredLink],
        requirePermanentTable: Bool = ProcessInfo.processInfo.environment["TTDD_TB4_ALLOW_UNLISTED_MAC"] != "1"
    ) throws -> (next: TB4DiscoveredLink, previous: TB4DiscoveredLink) {
        for link in links {
            try validateHardwareIdentity(
                rank: rank,
                link: link,
                requirePermanentTable: requirePermanentTable
            )
        }
        let current = Int(rank.rawValue)
        let nextRank = UInt8((current + 1) & 3)
        let previousRank = UInt8((current + 3) & 3)
        let nextMatches = links.filter { $0.peerRank == nextRank }
        let prevMatches = links.filter { $0.peerRank == previousRank }
        guard nextMatches.count == 1,
            prevMatches.count == 1,
            let next = nextMatches.first,
            let previous = prevMatches.first,
            next.interfaceName != previous.interfaceName,
            next.peerMAC != previous.peerMAC
        else {
            let observed = links.map { "\($0.interfaceName)->rank\($0.peerRank)" }
                .joined(separator: ", ")
            throw TB4CableDiscoveryError.unlikelyPeer(
                "rank \(current) expected distinct next=\(nextRank) previous=\(previousRank), observed \(observed)")
        }
        return (next, previous)
    }
}
