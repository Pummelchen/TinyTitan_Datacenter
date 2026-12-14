import CryptoKit
import Foundation

public enum CoreError: Error, Equatable, Sendable {
    case invalidRank(UInt8)
    case invalidNodeName(String)
    case nodeRankMismatch(name: String, rank: UInt8)
    case invalidDigestLength(Int)
    case invalidDigestHex
    case invalidClusterNodeCount(Int)
    case duplicateClusterNode(String)
    case duplicateClusterRank(UInt8)
}

public enum Rank: UInt8, CaseIterable, Hashable, Comparable, Sendable {
    case zero = 0
    case one = 1
    case two = 2
    case three = 3

    public static func < (lhs: Rank, rhs: Rank) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

extension Rank: Codable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let rawValue = try container.decode(UInt8.self)
        guard let rank = Rank(rawValue: rawValue) else {
            throw CoreError.invalidRank(rawValue)
        }
        self = rank
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

public struct NodeID: Hashable, Sendable {
    public let name: String
    public let rank: Rank

    private static let canonicalRanks: [String: UInt8] = [
        "node1": 0,
        "node2": 1,
        "node3": 2,
        "node4": 3
    ]

    public init(name: String) throws {
        guard let rawRank = Self.canonicalRanks[name], let rank = Rank(rawValue: rawRank) else {
            throw CoreError.invalidNodeName(name)
        }
        self.name = name
        self.rank = rank
    }

    public init(name: String, rank: Rank) throws {
        let canonical = try NodeID(name: name)
        guard canonical.rank == rank else {
            throw CoreError.nodeRankMismatch(name: name, rank: rank.rawValue)
        }
        self = canonical
    }
}

extension NodeID: Codable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        try self.init(name: container.decode(String.self))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(name)
    }
}

public struct Digest: Hashable, Sendable {
    public let bytes: Data

    public init(bytes: Data) throws {
        guard bytes.count == SHA256.byteCount else {
            throw CoreError.invalidDigestLength(bytes.count)
        }
        self.bytes = bytes
    }

    public init(hex: String) throws {
        let characters = Array(hex.utf8)
        guard characters.count == SHA256.byteCount * 2 else {
            throw CoreError.invalidDigestLength(characters.count / 2)
        }

        var bytes = Data()
        bytes.reserveCapacity(SHA256.byteCount)
        for index in stride(from: 0, to: characters.count, by: 2) {
            guard let high = Self.hexNibble(characters[index]),
                let low = Self.hexNibble(characters[index + 1])
            else {
                throw CoreError.invalidDigestHex
            }
            bytes.append(high << 4 | low)
        }
        self.bytes = bytes
    }

    public var hex: String {
        bytes.map { String(format: "%02x", $0) }.joined()
    }

    private init(hash: SHA256.Digest) {
        self.bytes = Data(hash)
    }

    /// Fixed-width SHA-256 constants in network byte order.
    package init(sha256Words: (UInt64, UInt64, UInt64, UInt64)) {
        let words = [sha256Words.0, sha256Words.1, sha256Words.2, sha256Words.3]
        self.bytes = words.map(\.bigEndian).withUnsafeBytes { Data($0) }
    }

    public static func sha256(_ content: Data) -> Digest {
        Digest(hash: SHA256.hash(data: content))
    }

    public static func sha256(domain: String, content: Data) -> Digest {
        var preimage = Data(domain.utf8)
        preimage.append(0)
        preimage.append(content)
        return sha256(preimage)
    }

    private static func hexNibble(_ character: UInt8) -> UInt8? {
        switch character {
        case UInt8(ascii: "0")...UInt8(ascii: "9"):
            character - UInt8(ascii: "0")
        case UInt8(ascii: "a")...UInt8(ascii: "f"):
            character - UInt8(ascii: "a") + 10
        default:
            nil
        }
    }
}

extension Digest: Codable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        try self.init(hex: container.decode(String.self))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(hex)
    }
}

public enum CanonicalJSON {
    public static func encode<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return try encoder.encode(value)
    }
}

public struct ClusterIdentity: Equatable, Sendable {
    public let protocolVersion: UInt16
    public let packageFormatVersion: UInt16
    public let modelIdentity: String
    public let topologyIdentity: String
    public let nodePackageDigests: [NodeID: Digest]

    public init(
        protocolVersion: UInt16,
        packageFormatVersion: UInt16,
        modelIdentity: String,
        topologyIdentity: String,
        nodePackageDigests: [NodeID: Digest]
    ) throws {
        guard nodePackageDigests.count == 4 else {
            throw CoreError.invalidClusterNodeCount(nodePackageDigests.count)
        }
        var ranks = Set<Rank>()
        for node in nodePackageDigests.keys {
            guard ranks.insert(node.rank).inserted else {
                throw CoreError.duplicateClusterRank(node.rank.rawValue)
            }
        }

        self.protocolVersion = protocolVersion
        self.packageFormatVersion = packageFormatVersion
        self.modelIdentity = modelIdentity
        self.topologyIdentity = topologyIdentity
        self.nodePackageDigests = nodePackageDigests
    }

    public func canonicalEncoding() throws -> Data {
        try CanonicalJSON.encode(self)
    }

    public func canonicalDigest() throws -> Digest {
        Digest.sha256(domain: "TTDD.cluster-identity.v1", content: try canonicalEncoding())
    }
}

extension ClusterIdentity: Codable {
    private struct NodePackageDigest: Codable {
        let node: NodeID
        let digest: Digest
    }

    private enum CodingKeys: String, CodingKey {
        case protocolVersion
        case packageFormatVersion
        case modelIdentity
        case topologyIdentity
        case nodePackageDigests
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let entries = try container.decode([NodePackageDigest].self, forKey: .nodePackageDigests)
        var digests: [NodeID: Digest] = [:]
        for entry in entries {
            guard digests.updateValue(entry.digest, forKey: entry.node) == nil else {
                throw CoreError.duplicateClusterNode(entry.node.name)
            }
        }
        try self.init(
            protocolVersion: container.decode(UInt16.self, forKey: .protocolVersion),
            packageFormatVersion: container.decode(UInt16.self, forKey: .packageFormatVersion),
            modelIdentity: container.decode(String.self, forKey: .modelIdentity),
            topologyIdentity: container.decode(String.self, forKey: .topologyIdentity),
            nodePackageDigests: digests
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(protocolVersion, forKey: .protocolVersion)
        try container.encode(packageFormatVersion, forKey: .packageFormatVersion)
        try container.encode(modelIdentity, forKey: .modelIdentity)
        try container.encode(topologyIdentity, forKey: .topologyIdentity)
        let entries =
            nodePackageDigests
            .sorted { $0.key.rank < $1.key.rank }
            .map { NodePackageDigest(node: $0.key, digest: $0.value) }
        try container.encode(entries, forKey: .nodePackageDigests)
    }
}

public enum PackageVerificationState: String, Codable, CaseIterable, Sendable {
    case synthetic
    case unverified
    case verified
}

public struct RunID: RawRepresentable, Hashable, Sendable {
    public let rawValue: UInt64

    public init(rawValue: UInt64) {
        self.rawValue = rawValue
    }
}

extension RunID: Codable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        self.init(rawValue: try container.decode(UInt64.self))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

public struct SequenceID: RawRepresentable, Hashable, Sendable {
    public let rawValue: UInt64

    public init(rawValue: UInt64) {
        self.rawValue = rawValue
    }
}

extension SequenceID: Codable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        self.init(rawValue: try container.decode(UInt64.self))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}
