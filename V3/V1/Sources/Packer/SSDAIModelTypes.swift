import Foundation

public struct SSDAIQuantization: Codable, Equatable, Sendable {
    public let weightBits: Int
    public let scheme: String
    public let scaleType: String
    public let biasType: String
    public let groupSize: Int
}

public struct SSDAISourceFile: Codable, Equatable, Sendable {
    public let size: UInt64
    public let sha256: String
}

public struct SSDAIArchitecture: Decodable, Sendable {
    public let family: String
    public let hiddenSize: Int
    public let ffnIntermediate: Int
    public let moeIntermediateSize: Int
    public let numLayers: Int
    public let numExperts: Int
    public let vocabSize: Int
    public let numHeads: Int
    public let numKVHeads: Int
    public let fullHeadDim: Int
    public let attnOutputGate: Bool?
    public let linearNumKHeads: Int?
    public let linearNumVHeads: Int?
    public let linearKeyHeadDim: Int?
    public let linearValueHeadDim: Int?
}

public struct SSDAISourceManifest: Decodable, Sendable {
    public let magic: String
    public let versionMajor: Int
    public let versionMinor: Int
    public let modelID: String
    public let sourceSnapshotHash: String?
    public let arch: SSDAIArchitecture
    public let quant: [String: SSDAIQuantization]
    public let files: [String: SSDAISourceFile]
    public let expertsPerLayer: Int
    public let numLayers: Int
    public let expertStride: UInt64

    public var hiddenSize: Int { arch.hiddenSize }
    public var intermediateSize: Int { arch.moeIntermediateSize }
}

public struct SSDAIInstallReceipt: Decodable, Sendable {
    public let schemaVersion: Int
    public let toolVersion: String
    public let verificationTimestamp: String
    public let sourceRevision: String
    public let modelDirectoryPath: String
    public let manifestSha256: String
    public let files: [String: SSDAISourceFile]
}

public struct SSDAISubTensor: Decodable, Sendable {
    public let offset: UInt64
    public let size: UInt64
    public let dtype: String
    public let shape: [UInt32]
    public let bits: Int?
}

struct SSDAIExpertLayoutEntry: Decodable, Sendable {
    let expert: Int?
    let offset: UInt64
    let size: UInt64
    let tensors: [String: SSDAISubTensor]
}

struct SSDAILayerLayoutEntry: Decodable, Sendable {
    let layer: Int
    let file: String
    let experts: [SSDAIExpertLayoutEntry]
    let expertsPerLayer: Int?
}

struct SSDAIPackedLayout: Decodable, Sendable {
    let expertStride: UInt64
    let numLayers: Int
    let expertsPerLayer: Int
    let compression: String?
    let layers: [SSDAILayerLayoutEntry]
}

public struct SSDAIPackedExpert: Sendable {
    public let layer: Int
    public let expert: Int
    public let tensors: [String: SSDAITensorEntry]
}

public struct SSDAIPLEConstants: Decodable, Sendable {
    public let layerMultipliers: [Int64]
    public let eosTokenID: Int
    public let ngramSize: Int
    public let headsPerNgram: Int
    public let ngramHeadsOffsets: [UInt64]
    public let ngramHeadsVocabSizes: [UInt64]
    public let pleNHeads: Int
    public let pleHeadDim: Int
    public let tableFile: String
    public let tableDtype: String

    enum CodingKeys: String, CodingKey {
        case layerMultipliers = "layer_multipliers"
        case eosTokenID = "eos_token_id"
        case ngramSize = "ngram_size"
        case headsPerNgram = "heads_per_ngram"
        case ngramHeadsOffsets = "ngram_heads_offsets"
        case ngramHeadsVocabSizes = "ngram_heads_vocab_sizes"
        case pleNHeads = "ple_n_heads"
        case pleHeadDim = "ple_head_dim"
        case tableFile = "table_file"
        case tableDtype = "table_dtype"
    }
}
