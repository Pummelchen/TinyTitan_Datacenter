import Foundation
import Core

public enum PackageError: Error, Equatable, Sendable {
    case emptyTensorID
    case nonPositiveDimension(index: Int)
    case byteRangeOverflow(offset: UInt64, length: UInt64)
    case unalignedPayloadRange(offset: UInt64, length: UInt64)
    case emptyPath
    case absolutePath(String)
    case escapingPath(String)
    case invalidPath(String)
    case duplicateReplica(UInt8)
    case ownerListedAsReplica(UInt8)
    case duplicateConsumer(UInt8)
    case nodeRankMismatch
    case formatVersionMismatch(manifest: UInt16, cluster: UInt16)
    case placementNotPhysicalOnNode(tensor: String, node: String)
    case overlappingPayloadRange(path: String, first: ByteRange, second: ByteRange)
    case invalidClusterManifestCount(Int)
    case duplicateManifestRank(UInt8)
    case clusterIdentityMismatch
    case missingAuthoritativeCoverage(String)
    case duplicateAuthoritativeCoverage(String)
    case logicalCoverageGap(tensor: String, expected: UInt64, actual: UInt64)
    case logicalCoverageOverlap(String)
    case logicalCoverageExtentMismatch(tensor: String, expected: UInt64, actual: UInt64)
    case invalidLogicalDimension(Int)
    case inconsistentLogicalGeometry(String)
    case invalidStoragePrecision(String)
    case mixedLogicalCoverage(String)
    case missingPhysicalReplica(tensor: String, rank: UInt8)
    case mismatchedPhysicalReplica(tensor: String, rank: UInt8)
    case invalidLayer(UInt8)
    case invalidExpert(UInt16)
    case invalidPLEHead(UInt8)
    case invalidQSAHead(UInt8)
    case invalidRoutePlan
    case duplicateRouteExpert(UInt16)
    case invalidContainmentRoot(String)
    case symlinkNotAllowed(String)
    case missingContainedFile(String)
    case notRegularFile(String)
}

public struct TensorID: Hashable, Sendable {
    public let rawValue: String

    public init(rawValue: String) throws {
        guard !rawValue.isEmpty else { throw PackageError.emptyTensorID }
        self.rawValue = rawValue
    }
}

extension TensorID: Codable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        try self.init(rawValue: container.decode(String.self))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

public struct TensorShape: Equatable, Sendable {
    public let dimensions: [UInt64]

    public init(dimensions: [UInt64]) throws {
        for (index, dimension) in dimensions.enumerated() where dimension == 0 {
            throw PackageError.nonPositiveDimension(index: index)
        }
        self.dimensions = dimensions
    }
}

extension TensorShape: Codable {
    private enum CodingKeys: String, CodingKey {
        case dimensions
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(dimensions: container.decode([UInt64].self, forKey: .dimensions))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(dimensions, forKey: .dimensions)
    }
}

public struct ByteRange: Equatable, Hashable, Sendable {
    public let offset: UInt64
    public let length: UInt64
    public let end: UInt64

    public init(offset: UInt64, length: UInt64) throws {
        guard offset <= UInt64.max - length else {
            throw PackageError.byteRangeOverflow(offset: offset, length: length)
        }
        self.offset = offset
        self.length = length
        self.end = offset + length
    }

    internal var isPayloadAligned: Bool {
        length > 0 && offset.isMultiple(of: 16 * 1024) && length.isMultiple(of: 16 * 1024)
    }
}

extension ByteRange: Codable {
    private enum CodingKeys: String, CodingKey {
        case offset
        case length
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            offset: container.decode(UInt64.self, forKey: .offset),
            length: container.decode(UInt64.self, forKey: .length)
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(offset, forKey: .offset)
        try container.encode(length, forKey: .length)
    }
}

public struct PackagePath: Hashable, Sendable {
    public let rawValue: String

    public init(rawValue: String) throws {
        guard !rawValue.isEmpty else { throw PackageError.emptyPath }
        guard !rawValue.hasPrefix("/") else { throw PackageError.absolutePath(rawValue) }
        guard !rawValue.hasSuffix("/"), !rawValue.contains("\\"), !rawValue.utf8.contains(0) else {
            throw PackageError.invalidPath(rawValue)
        }
        let segments = rawValue.split(separator: "/", omittingEmptySubsequences: false)
        for segment in segments {
            if segment == ".." {
                throw PackageError.escapingPath(rawValue)
            }
            if segment.isEmpty || segment == "." {
                throw PackageError.invalidPath(rawValue)
            }
        }
        self.rawValue = rawValue
    }
}

extension PackagePath: Codable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        try self.init(rawValue: container.decode(String.self))
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

public struct TensorPlacement: Equatable, Sendable {
    public let tensor: TensorID
    public let shape: TensorShape
    public let logicalRange: ByteRange?
    public let logicalDimension: Int
    public let payloadPath: PackagePath
    public let payloadRange: ByteRange
    public let authoritativeOwner: Rank
    public let physicalReplicas: [Rank]
    public let consumers: [Rank]
    /// Storage precision of this record. Absent means the slot default (an
    /// inline Q8/Q4 tile); `"BF16"` marks a record the converter promoted.
    public let precision: String?

    /// The only non-default storage precision the format defines: a raw
    /// `bf16` dense record written by the promoted-weight converter.
    public static let bf16Precision = "BF16"

    /// Whether this record is stored as a promoted raw `bf16` dense record.
    public var isPromotedBF16: Bool { precision == Self.bf16Precision }

    public var physicalRanks: [Rank] {
        [authoritativeOwner] + physicalReplicas
    }

    public init(
        tensor: TensorID,
        shape: TensorShape,
        logicalRange: ByteRange?,
        logicalDimension: Int = 0,
        payloadPath: PackagePath,
        payloadRange: ByteRange,
        authoritativeOwner: Rank,
        physicalReplicas: [Rank],
        consumers: [Rank],
        precision: String? = nil
    ) throws {
        var replicaSet = Set<Rank>()
        for replica in physicalReplicas {
            guard replica != authoritativeOwner else {
                throw PackageError.ownerListedAsReplica(replica.rawValue)
            }
            guard replicaSet.insert(replica).inserted else {
                throw PackageError.duplicateReplica(replica.rawValue)
            }
        }
        var consumerSet = Set<Rank>()
        for consumer in consumers {
            guard consumerSet.insert(consumer).inserted else {
                throw PackageError.duplicateConsumer(consumer.rawValue)
            }
        }
        // Storage precision is a closed vocabulary: the runtime selects a kernel
        // by it, so an unknown marker must fail at load rather than be ignored.
        if let precision, precision != TensorPlacement.bf16Precision {
            throw PackageError.invalidStoragePrecision(precision)
        }

        self.tensor = tensor
        self.shape = shape
        self.logicalRange = logicalRange
        self.logicalDimension = logicalDimension
        self.payloadPath = payloadPath
        self.payloadRange = payloadRange
        self.authoritativeOwner = authoritativeOwner
        self.physicalReplicas = physicalReplicas.sorted()
        self.consumers = consumers.sorted()
        self.precision = precision
    }
}

extension TensorPlacement: Codable {
    private enum CodingKeys: String, CodingKey {
        case tensor
        case shape
        case logicalRange
        case logicalDimension
        case payloadPath
        case payloadRange
        case authoritativeOwner
        case physicalReplicas
        case consumers
        case precision
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            tensor: container.decode(TensorID.self, forKey: .tensor),
            shape: container.decode(TensorShape.self, forKey: .shape),
            logicalRange: container.decodeIfPresent(ByteRange.self, forKey: .logicalRange),
            logicalDimension: container.decodeIfPresent(Int.self, forKey: .logicalDimension) ?? 0,
            payloadPath: container.decode(PackagePath.self, forKey: .payloadPath),
            payloadRange: container.decode(ByteRange.self, forKey: .payloadRange),
            authoritativeOwner: container.decode(Rank.self, forKey: .authoritativeOwner),
            physicalReplicas: container.decode([Rank].self, forKey: .physicalReplicas),
            consumers: container.decode([Rank].self, forKey: .consumers),
            precision: container.decodeIfPresent(String.self, forKey: .precision)
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(tensor, forKey: .tensor)
        try container.encode(shape, forKey: .shape)
        try container.encodeIfPresent(logicalRange, forKey: .logicalRange)
        try container.encode(logicalDimension, forKey: .logicalDimension)
        try container.encode(payloadPath, forKey: .payloadPath)
        try container.encode(payloadRange, forKey: .payloadRange)
        try container.encode(authoritativeOwner, forKey: .authoritativeOwner)
        try container.encode(physicalReplicas, forKey: .physicalReplicas)
        try container.encode(consumers, forKey: .consumers)
        try container.encodeIfPresent(precision, forKey: .precision)
    }
}
