import Foundation

/// Typed execution geometry for Mistral 5 Nano (NemoChonk).
///
/// This is derived from the already-validated cluster architecture. It does not
/// parse the source `params.json`; that will be added when the model-specific
/// configuration loader is wired into the runtime.
public struct Mistral5NanoModelGeometry: Equatable, Sendable {
    public enum Mixer: String, Sendable {
        case gdp
        case sparseMQA = "sparse"
    }

    public enum FFN: String, Sendable {
        case moe
        case dense
        case none
    }

    public struct Block: Equatable, Sendable {
        public let block: Int
        public let mixer: Mixer
        public let ffn: FFN
        public let sublayers: [Int]

        /// The source checkpoint names the mixer on the first sublayer.
        public var mixerLayer: Int {
            sublayers[0]
        }

        /// Source naming uses the second sublayer for a dense FFN and the first
        /// (shared with the mixer) for a MoE FFN.
        public var ffnLayer: Int? {
            switch ffn {
            case .none:
                return nil
            case .moe:
                return sublayers[0]
            case .dense:
                return sublayers.last
            }
        }
    }

    public static let hiddenSize = 3072
    public static let ranks = 4
    public static let denseFFNIntermediateSize = 12_288
    public static let vocabularySize = 262_144
    public static let contextLength = 1_048_576
    public static let attentionHeads = 16
    public static let kvHeads = 1
    public static let attentionHeadDim = 256
    public static let dsaTopK = 2048
    public static let dsaIndexerHeads = 4
    public static let dsaIndexerHeadDim = 128
    public static let gdpQKHeads = 24
    public static let gdpVHeads = 24
    public static let gdpQKHeadDim = 128
    public static let gdpVHeadDim = 64
    public static let gdpConvKernelSize = 4
    public static let gdpHouseholderCount = 3
    public static let routedExperts = 512
    public static let topKExperts = 10
    public static let sharedExperts = 1
    public static let expertHiddenSize = 4096
    public static let expertLatentSize = 768
    public static let rmsNormEps = 1e-5
    public static let routedScale = 3.16
    public static let wideResidualStreams = 3
    public static let wideResidualMaxForget = 0.1
    public static let squaredReLUTanhClampScale = 16.0
    public static let visionLayers = 30
    public static let visionHiddenSize = 2048
    public static let visionIntermediateSize = 6144
    public static let visionAttentionHeads = 16
    public static let mtpLayers = 1
    public static let mtpDepth = 3

    public let blocks: [Block]
    public let gdpBlockIndices: [Int]
    public let sparseBlockIndices: [Int]
    public let moeBlockIndices: [Int]
    public let denseBlockIndices: [Int]
    public let noFFNBlockIndices: [Int]
    public let sublayerToBlock: [Int]
    public let routedExpertBlocksByBlock: [Int: Mistral5NanoExpertBlock]
    public let mtpExpertBlocks: [Mistral5NanoExpertBlock]

    public init(reader: Mistral5NanoPackageReader) throws {
        let architecture = reader.cluster.architecture
        var blocks: [Block] = []
        blocks.reserveCapacity(architecture.blocks.count)
        var gdp: [Int] = []
        var sparse: [Int] = []
        var moe: [Int] = []
        var dense: [Int] = []
        var noFFN: [Int] = []
        var sublayerToBlock = Array(repeating: -1, count: 72)
        for rawBlock in architecture.blocks {
            guard let mixer = Mixer(rawValue: rawBlock.mixer),
                let ffn = FFN(rawValue: rawBlock.ffn)
            else {
                throw Mistral5NanoPackageError.invalidGeometry(
                    "unsupported mixer/FFN in block \(rawBlock.block)")
            }
            for sublayer in rawBlock.sublayers {
                guard sublayerToBlock.indices.contains(sublayer),
                    sublayerToBlock[sublayer] == -1
                else {
                    throw Mistral5NanoPackageError.invalidGeometry(
                        "invalid sublayer mapping in block \(rawBlock.block)")
                }
                sublayerToBlock[sublayer] = rawBlock.block
            }
            let block = Block(
                block: rawBlock.block, mixer: mixer, ffn: ffn,
                sublayers: rawBlock.sublayers)
            blocks.append(block)
            switch mixer {
            case .gdp: gdp.append(rawBlock.block)
            case .sparseMQA: sparse.append(rawBlock.block)
            }
            switch ffn {
            case .moe: moe.append(rawBlock.block)
            case .dense: dense.append(rawBlock.block)
            case .none: noFFN.append(rawBlock.block)
            }
        }
        guard sublayerToBlock.allSatisfy({ $0 >= 0 }) else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "sublayer map does not cover 0...71")
        }
        let routed = Dictionary(
            uniqueKeysWithValues: reader.cluster.expertLayout.routedBlocks.map {
                ($0.block, $0)
            })
        self.blocks = blocks
        self.gdpBlockIndices = gdp
        self.sparseBlockIndices = sparse
        self.moeBlockIndices = moe
        self.denseBlockIndices = dense
        self.noFFNBlockIndices = noFFN
        self.sublayerToBlock = sublayerToBlock
        self.routedExpertBlocksByBlock = routed
        self.mtpExpertBlocks = reader.cluster.expertLayout.mtpBlocks
    }
}
