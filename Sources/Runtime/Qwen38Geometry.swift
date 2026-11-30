import Foundation
import Packer

public enum Qwen38GeometryError: Error, Equatable, Sendable {
    case invalidSource(String)
    case missingTokenizerEOS
    case inconsistentLayerMask
}

public struct Qwen38Geometry: Equatable, Sendable {
    public enum LayerKind: String, Codable, Sendable {
        case gdn
        case qsa
    }

    public let layerKinds: [LayerKind]
    public let gdnLayers: [Int]
    public let qsaLayers: [Int]
    public let hiddenDim = 2560
    public let hcStreams = 4
    public let hcLowRank = 320
    public let expertCount = 512
    public let expertIntermediate = 640
    public let gdnKeyHeads = 16
    public let gdnValueHeads = 48
    public let gdnKeyDim = 128
    public let gdnValueDim = 128
    public let gdnConvKernelSize = 4
    public let qsaHeads = 24
    public let qsaKVHeads = 2
    public let qsaHeadDim = 256
    public let indexerHeads = 4
    public let indexerKVHeads = 1
    public let indexerHeadDim = 128
    public let indexerBudget = 2048
    public let indexerCompressRatio = 4
    public let topKExperts = 10
    public let ropeTheta = 10_000_000.0
    public let qsaRotaryDim = 64
    public let pleLayers = [1]
    public let pleHeads = 16
    public let pleHeadDim = 160
    public let pleNgramSize = 3
    public let pleConvKernelSize = 4
    public let eosTokenID: Int
    public let vocabSize = 248320

    public init(reader: SSDAIReader) throws {
        try self.init(
            manifestData: Data(contentsOf: reader.rootURL.appendingPathComponent("manifest.json")),
            tokenizerConfigData: reader.readSourceFile(atRelativePath: "tokenizer/tokenizer_config.json"),
            pleConstantsData: Data(contentsOf: reader.rootURL.appendingPathComponent("ple_constants.json"))
        )
    }

    public init(manifestData: Data, tokenizerConfigData: Data, pleConstantsData: Data) throws {
        let source: SourceDocument
        let tokenizer: TokenizerDocument
        let ple: PLEDocument
        do {
            source = try JSONDecoder().decode(SourceDocument.self, from: manifestData)
            tokenizer = try JSONDecoder().decode(TokenizerDocument.self, from: tokenizerConfigData)
            ple = try JSONDecoder().decode(PLEDocument.self, from: pleConstantsData)
        } catch {
            throw Qwen38GeometryError.invalidSource("strict Qwen 3.8 decode failed: \(error)")
        }
        let arch = source.arch
        guard tokenizer.eosToken != nil else { throw Qwen38GeometryError.missingTokenizerEOS }
        let expectedMask = Array(repeating: [2, 2, 2, 1], count: 12).flatMap { $0 }
        guard arch.fullAttentionLayerMask == expectedMask,
              arch.pleLayerIndices == [1]
        else { throw Qwen38GeometryError.inconsistentLayerMask }
        guard arch.family == "qwen38flash",
              arch.hiddenSize == hiddenDim,
              arch.ffnIntermediate == expertIntermediate,
              arch.moeIntermediateSize == expertIntermediate,
              arch.numLayers == 48,
              arch.numExperts == expertCount,
              arch.vocabSize == vocabSize,
              arch.numHeads == qsaHeads,
              arch.numKVHeads == qsaKVHeads,
              arch.fullHeadDim == qsaHeadDim,
              arch.attnOutputGate == true,
              arch.hcCount == hcStreams,
              arch.hcLowRank == hcLowRank,
              arch.linearNumKHeads == gdnKeyHeads,
              arch.linearNumVHeads == gdnValueHeads,
              arch.linearKeyHeadDim == gdnKeyDim,
              arch.linearValueHeadDim == gdnValueDim,
              arch.linearConvKernelSize == gdnConvKernelSize,
              arch.indexerNumHeads == indexerHeads,
              arch.indexerNumKVHeads == indexerKVHeads,
              arch.indexerHeadDim == indexerHeadDim,
              arch.indexerBudget == indexerBudget,
              arch.indexerCompressRatio == indexerCompressRatio,
              arch.ropeTheta == ropeTheta,
              arch.fullRopeTheta == ropeTheta,
              arch.partialRotaryFactor == 0.25,
              arch.topKExperts == topKExperts,
              arch.pleEmbedDim == pleHeads * pleHeadDim,
              arch.pleConvKernelSize == pleConvKernelSize,
              arch.pleNgramSize == pleNgramSize,
              arch.routerNormTopK == true,
              arch.sharedExpertGated == true,
              arch.tieWordEmbeddings == false,
              ple.ngramSize == pleNgramSize,
              ple.pleNHeads == pleHeads,
              ple.pleHeadDim == pleHeadDim,
              ple.eosTokenID >= 0,
              ple.eosTokenID < vocabSize
        else {
            let checks: [(String, Bool)] = [
                ("family", arch.family == "qwen38flash"), ("hidden", arch.hiddenSize == hiddenDim),
                ("ffn", arch.ffnIntermediate == expertIntermediate), ("moe", arch.moeIntermediateSize == expertIntermediate),
                ("layers", arch.numLayers == 48), ("experts", arch.numExperts == expertCount), ("vocab", arch.vocabSize == vocabSize),
                ("heads", arch.numHeads == qsaHeads), ("kv", arch.numKVHeads == qsaKVHeads), ("headDim", arch.fullHeadDim == qsaHeadDim),
                ("gate", arch.attnOutputGate == true), ("hc", arch.hcCount == hcStreams), ("rank", arch.hcLowRank == hcLowRank),
                ("gdnK", arch.linearNumKHeads == gdnKeyHeads), ("gdnV", arch.linearNumVHeads == gdnValueHeads),
                ("gdnKD", arch.linearKeyHeadDim == gdnKeyDim), ("gdnVD", arch.linearValueHeadDim == gdnValueDim),
                ("conv", arch.linearConvKernelSize == gdnConvKernelSize), ("idxH", arch.indexerNumHeads == indexerHeads),
                ("idxKV", arch.indexerNumKVHeads == indexerKVHeads), ("idxD", arch.indexerHeadDim == indexerHeadDim),
                ("budget", arch.indexerBudget == indexerBudget), ("ratio", arch.indexerCompressRatio == indexerCompressRatio),
                ("theta", arch.ropeTheta == ropeTheta), ("fullTheta", arch.fullRopeTheta == ropeTheta),
                ("rotary", arch.partialRotaryFactor == 0.25), ("topK", arch.topKExperts == topKExperts),
                ("pleD", arch.pleEmbedDim == pleHeads * pleHeadDim), ("pleConv", arch.pleConvKernelSize == pleConvKernelSize),
                ("ngram", arch.pleNgramSize == pleNgramSize), ("routerNorm", arch.routerNormTopK == true),
                ("sharedGate", arch.sharedExpertGated == true), ("untied", arch.tieWordEmbeddings == false),
                ("pleNgram", ple.ngramSize == pleNgramSize), ("pleHeads", ple.pleNHeads == pleHeads),
                ("pleDim", ple.pleHeadDim == pleHeadDim), ("eosLow", ple.eosTokenID >= 0), ("eosHigh", ple.eosTokenID < vocabSize),
            ]
            let failed = checks.filter { !$0.1 }.map(\.0).joined(separator: ",")
            throw Qwen38GeometryError.invalidSource("Qwen 3.8 constants differ: \(failed)")
        }
        eosTokenID = ple.eosTokenID
        let kinds = expectedMask.map { $0 == 1 ? LayerKind.qsa : LayerKind.gdn }
        layerKinds = kinds
        gdnLayers = kinds.indices.filter { kinds[$0] == .gdn }
        qsaLayers = kinds.indices.filter { kinds[$0] == .qsa }
    }
}

private struct SourceDocument: Decodable {
    let arch: Arch
}

private struct Arch: Decodable {
    let family: String
    let hiddenSize: Int
    let ffnIntermediate: Int
    let moeIntermediateSize: Int
    let numLayers: Int
    let numExperts: Int
    let vocabSize: Int
    let numHeads: Int
    let numKVHeads: Int
    let fullHeadDim: Int
    let attnOutputGate: Bool
    let hcCount: Int
    let hcLowRank: Int
    let linearNumKHeads: Int
    let linearNumVHeads: Int
    let linearKeyHeadDim: Int
    let linearValueHeadDim: Int
    let linearConvKernelSize: Int
    let indexerNumHeads: Int
    let indexerNumKVHeads: Int
    let indexerHeadDim: Int
    let indexerBudget: Int
    let indexerCompressRatio: Int
    let ropeTheta: Double
    let fullRopeTheta: Double
    let partialRotaryFactor: Double
    let topKExperts: Int
    let fullAttentionLayerMask: [Int]
    let pleLayerIndices: [Int]
    let pleEmbedDim: Int
    let pleConvKernelSize: Int
    let pleNgramSize: Int
    let routerNormTopK: Bool
    let sharedExpertGated: Bool
    let tieWordEmbeddings: Bool
}

private struct TokenizerDocument: Decodable {
    let eosToken: String?

    enum CodingKeys: String, CodingKey {
        case eosToken = "eos_token"
    }
}

private struct PLEDocument: Decodable {
    let eosTokenID: Int
    let ngramSize: Int
    let pleNHeads: Int
    let pleHeadDim: Int

    enum CodingKeys: String, CodingKey {
        case eosTokenID = "eos_token_id"
        case ngramSize = "ngram_size"
        case pleNHeads = "ple_n_heads"
        case pleHeadDim = "ple_head_dim"
    }
}
