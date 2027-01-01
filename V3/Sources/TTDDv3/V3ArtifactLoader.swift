import CryptoKit
import Darwin
import Foundation
import Metal
import Package

/// Validated byte offsets inside `V2MemoryArena.trunkBuffer` for every `Q8_G32` and verbatim
/// `BF16`/`F32` tensor packed into `trunk_v2.bin` + `codebooks4d_v2.bin` (`V2-M0.2` / `V2-M3.3`).
public struct V2TrunkTensorLayout: Sendable {
    public struct RawSlice: Equatable, Sendable {
        public let name: String
        public let format: V2NodeManifest.TensorStorageFormat
        public let shape: [Int]
        public let offset: Int
        public let byteCount: Int

        public init(
            name: String,
            format: V2NodeManifest.TensorStorageFormat,
            shape: [Int],
            offset: Int,
            byteCount: Int
        ) {
            self.name = name
            self.format = format
            self.shape = shape
            self.offset = offset
            self.byteCount = byteCount
        }
    }

    public struct Q8MatrixSlice: Equatable, Sendable {
        public let name: String
        public let rows: Int
        public let cols: Int
        public let qsOffset: Int
        public let scalesOffset: Int
        public let byteCount: Int

        public init(
            name: String,
            rows: Int,
            cols: Int,
            qsOffset: Int,
            scalesOffset: Int,
            byteCount: Int
        ) {
            self.name = name
            self.rows = rows
            self.cols = cols
            self.qsOffset = qsOffset
            self.scalesOffset = scalesOffset
            self.byteCount = byteCount
        }
    }

    public struct WideReadHandles: Equatable, Sendable {
        public let readLogit: RawSlice   // [3] BF16
        public let normWeight: RawSlice  // [3072] BF16
    }

    public struct WideConnectionHandles: Equatable, Sendable {
        public let read: WideReadHandles
        public let writeLogit: RawSlice      // [3] BF16
        public let retentionLogit: RawSlice  // [3] BF16
    }

    public struct GDPBlockHandles: Equatable, Sendable {
        public let wq: Q8MatrixSlice         // [768, 3072] Q8_G32
        public let wk: Q8MatrixSlice         // [2304, 3072] Q8_G32
        public let wv: Q8MatrixSlice         // [1152, 3072] Q8_G32
        public let woGate: Q8MatrixSlice     // [384, 3072] Q8_G32
        public let wDecay: RawSlice          // [6, 3072] BF16
        public let wBeta: RawSlice           // [18, 3072] BF16
        public let qConv: RawSlice           // [768, 4] BF16
        public let kConv: RawSlice           // [2304, 4] BF16
        public let vConv: RawSlice           // [1152, 4] BF16
        public let aLog: RawSlice            // [6] BF16/F32
        public let dtBias: RawSlice          // [6] BF16/F32
        public let oNorm: RawSlice           // [384] BF16
        public let wo: Q8MatrixSlice         // [3072, 384] Q8_G32
    }

    public struct SparseBlockHandles: Equatable, Sendable {
        public let wq: Q8MatrixSlice         // [1024, 3072] Q8_G32
        public let wk: Q8MatrixSlice         // [256, 3072] Q8_G32
        public let wv: Q8MatrixSlice         // [256, 3072] Q8_G32
        public let wo: Q8MatrixSlice         // [3072, 1024] Q8_G32
        public let indexerWK: Q8MatrixSlice  // [128, 3072] Q8_G32
        public let indexerWQB: Q8MatrixSlice // [512, 3072] Q8_G32
        public let indexerWeightsProj: RawSlice // [4, 3072] BF16
        public let qInputNormWeight: RawSlice   // [3072] BF16
        public let qInputNormBias: RawSlice     // [3072] BF16
        public let kNormWeight: RawSlice        // [128] BF16
        public let kNormBias: RawSlice          // [128] BF16
    }

    public struct DenseFFNHandles: Equatable, Sendable {
        public let w1: Q8MatrixSlice         // [3072, 3072] Q8_G32
        public let w2: Q8MatrixSlice         // [3072, 3072] Q8_G32
    }

    public struct MoEFFNHandles: Equatable, Sendable {
        public let moeOrdinal: Int
        public let downProj: Q8MatrixSlice   // [768, 3072] Q8_G32
        public let gate: RawSlice            // [512, 3072] BF16
        public let routerBiases: RawSlice    // [512] F32 (or BF16 if legacy; validated below)
        public let latentNorm: RawSlice      // [768] BF16
        public let upProjShard: Q8MatrixSlice // [3072, 192] Q8_G32 (4-way column-sharded in V2!)
        public let sharedW1: Q8MatrixSlice   // [1024, 3072] Q8_G32 (TP4 shard of 4096 shared intermediate)
        public let sharedW2: Q8MatrixSlice   // [3072, 1024] Q8_G32 (TP4 shard of 4096 shared intermediate)
    }

    public enum AttentionHandles: Equatable, Sendable {
        case gdp(GDPBlockHandles)
        case sparse(SparseBlockHandles)
    }

    public enum FFNHandles: Equatable, Sendable {
        case dense(DenseFFNHandles)
        case moe(MoEFFNHandles)
    }

    public struct BlockHandles: Equatable, Sendable {
        public let descriptor: V2MacroBlockExecutor.BlockKindDescriptor
        public let attentionWide: WideConnectionHandles
        public let ffnWide: WideConnectionHandles?
        public let shortcutWide: WideReadHandles?
        public let attention: AttentionHandles
        public let ffn: FFNHandles?
    }

    public struct TopLevelHandles: Equatable, Sendable {
        public let finalReadLogit: RawSlice  // [3] BF16
        public let finalNorm: RawSlice       // [3072] BF16
        public let lmHead: Q8MatrixSlice     // [65536, 3072] Q8_G32
    }

    public struct MTPBlockHandles: Equatable, Sendable {
        public let normE: RawSlice           // [3072] BF16
        public let normH: RawSlice           // [3072] BF16
        public let normOut: RawSlice         // [3072] BF16
        public let linearShard: Q8MatrixSlice // [3072, 1536] Q8_G32 (4-way column-sharded in V2!)
        public let attentionNorm: RawSlice   // [3072] BF16
        public let ffnNorm: RawSlice         // [3072] BF16
        public let shortcutPreNorm: RawSlice // [3072] BF16
        public let attention: SparseBlockHandles
        public let moe: MoEFFNHandles
    }

    public let blocks: [BlockHandles]       // exact count == 40
    public let moeBlockIndices: [Int]       // exact count == 28
    public let topLevel: TopLevelHandles
    public let mtp: MTPBlockHandles?
    public let codebooksOffsetInTrunk: Int  // 29 * 8,192 B = 237,568 B (`[0..<28]` target + `[28]` MTP)
    public let allRecordsByName: [String: V2NodeManifest.TensorRecord]
}

/// Complete fail-closed loaded V2 node state (`V2-M3.3` / `V2-M4.4` / `V2-M5.3`).
public final class V2LoadedNodeArtifacts: @unchecked Sendable {
    public let rank: Int
    public let nodeName: String
    public let v2RootDirectory: URL
    public let nodeDirectory: URL
    public let manifest: V2NodeManifest
    public let arena: V2MemoryArena
    public let trunkLayout: V2TrunkTensorLayout
    public let expertCache: V2S3FIFOExpertCache
    public let nvmeReader: V2NVMeReader
    public let embeddingShardURL: URL
    public let expertsTailURL: URL
    public let preloadedTier2ExpertCount: Int

    // Pre-converted FP32 router biases (`[28][512]`) kept alive for `V2LookaheadGateLayer` and GPU/CPU routing.
    private let routerBiasStorage: UnsafeMutablePointer<Float>
    private let mtpRouterBiasStorage: UnsafeMutablePointer<Float>

    public init(
        rank: Int,
        nodeName: String,
        v2RootDirectory: URL,
        nodeDirectory: URL,
        manifest: V2NodeManifest,
        arena: V2MemoryArena,
        trunkLayout: V2TrunkTensorLayout,
        expertCache: V2S3FIFOExpertCache,
        nvmeReader: V2NVMeReader,
        embeddingShardURL: URL,
        expertsTailURL: URL,
        preloadedTier2ExpertCount: Int,
        routerBiasFloats: [[Float]],
        mtpRouterBiasFloats: [Float]
    ) {
        precondition(routerBiasFloats.count == V2Constants.moeBlockCount)
        self.rank = rank
        self.nodeName = nodeName
        self.v2RootDirectory = v2RootDirectory
        self.nodeDirectory = nodeDirectory
        self.manifest = manifest
        self.arena = arena
        self.trunkLayout = trunkLayout
        self.expertCache = expertCache
        self.nvmeReader = nvmeReader
        self.embeddingShardURL = embeddingShardURL
        self.expertsTailURL = expertsTailURL
        self.preloadedTier2ExpertCount = preloadedTier2ExpertCount

        let ptr = UnsafeMutablePointer<Float>.allocate(capacity: V2Constants.moeBlockCount * 512)
        for ord in 0..<V2Constants.moeBlockCount {
            let row = routerBiasFloats[ord]
            for e in 0..<512 {
                ptr[ord * 512 + e] = e < row.count ? row[e] : 0
            }
        }
        self.routerBiasStorage = ptr

        let mtpPtr = UnsafeMutablePointer<Float>.allocate(capacity: 512)
        for e in 0..<512 {
            mtpPtr[e] = e < mtpRouterBiasFloats.count ? mtpRouterBiasFloats[e] : 0
        }
        self.mtpRouterBiasStorage = mtpPtr
    }

    deinit {
        routerBiasStorage.deallocate()
        mtpRouterBiasStorage.deallocate()
    }

    /// Returns pointer to `512` FP32 router biases for target MoE ordinal `0..<28` (or `28` for MTP Block 40).
    @inline(__always)
    public func routerBiasPointer(moeOrdinal: Int) -> UnsafePointer<Float> {
        if moeOrdinal == V2Constants.moeBlockCount {
            return UnsafePointer(mtpRouterBiasStorage)
        }
        precondition((0..<V2Constants.moeBlockCount).contains(moeOrdinal))
        return UnsafePointer(routerBiasStorage.advanced(by: moeOrdinal * 512))
    }

    /// Builds the 28 borrowed `V2LookaheadGateLayer` views into `arena.trunkBuffer` + `routerBiasStorage`.
    public func makeLookaheadGateLayers() -> [V2LookaheadGateLayer] {
        let trunkRaw = arena.trunkBuffer.contents()
        var gates: [V2LookaheadGateLayer] = []
        gates.reserveCapacity(V2Constants.moeBlockCount)
        for blk in trunkLayout.blocks {
            guard case .moe(let moeH) = blk.ffn else { continue }
            let gatePtr = trunkRaw
                .advanced(by: moeH.gate.offset)
                .assumingMemoryBound(to: UInt16.self)
            let biasPtr = routerBiasPointer(moeOrdinal: moeH.moeOrdinal)
            var readLogitPtr: UnsafePointer<UInt16>? = nil
            var normWeightPtr: UnsafePointer<UInt16>? = nil
            if let shortWide = blk.shortcutWide {
                readLogitPtr = UnsafePointer(trunkRaw
                    .advanced(by: shortWide.readLogit.offset)
                    .assumingMemoryBound(to: UInt16.self))
                normWeightPtr = UnsafePointer(trunkRaw
                    .advanced(by: shortWide.normWeight.offset)
                    .assumingMemoryBound(to: UInt16.self))
            }
            gates.append(V2LookaheadGateLayer(
                gateBF16: gatePtr, routerBias: biasPtr,
                shortcutReadLogitBF16: readLogitPtr,
                shortcutNormWeightBF16: normWeightPtr
            ))
        }
        precondition(gates.count == V2Constants.moeBlockCount)
        return gates
    }
}

/// Fail-closed `V2-M0.2` / `V2-M3.3` packed node artifact validator & loader.
///
/// Validates byte sizes, SHA-256 digests, alignment, and tensor schema of every packed binary file
/// under `models/mistral5nano-v2/node<rank+1>/` before sealing `V2MemoryArena`, constructing
/// `V2S3FIFOExpertCache` + `V2NVMeReader`, and preloading Tier-2 `posixTier2Experts` warm slices.
public enum V2ArtifactLoader {
    public enum LoaderError: Error, Equatable, CustomStringConvertible, Sendable {
        case invalidRank(Int)
        case missingFile(String)
        case invalidManifest(String)
        case fileSizeMismatch(file: String, expected: UInt64, actual: UInt64)
        case digestMismatch(file: String, expected: String, actual: String)
        case tensorSchemaInvalid(String)
        case ioFailure(String)

        public var description: String {
            switch self {
            case .invalidRank(let r):
                return "V2ArtifactLoader invalid rank \(r) (expected 0...3)"
            case .missingFile(let path):
                return "V2ArtifactLoader missing required artifact: \(path)"
            case .invalidManifest(let msg):
                return "V2ArtifactLoader invalid manifest_v2.json: \(msg)"
            case .fileSizeMismatch(let file, let expected, let actual):
                return "V2ArtifactLoader size mismatch for \(file): expected \(expected) B, actual \(actual) B"
            case .digestMismatch(let file, let expected, let actual):
                return "V2ArtifactLoader SHA-256 mismatch for \(file): expected \(expected), actual \(actual)"
            case .tensorSchemaInvalid(let msg):
                return "V2ArtifactLoader trunk tensor layout invalid: \(msg)"
            case .ioFailure(let msg):
                return "V2ArtifactLoader I/O failure: \(msg)"
            }
        }
    }

    public static let expectedFileSizes: [String: UInt64] = [
        "trunk_v2.bin": V2Constants.expectedTrunkFileBytes,                      // 1,297,514,496 B
        "codebooks4d_v2.bin": UInt64(29 * V2Constants.codebook4DLayerBytes),     //       237,568 B
        "embed_v2.bin": UInt64(V2Constants.vocabShardRows * V2Constants.q8EmbedRowBytes), // 213,909,504 B
        "embed_top16k_q8.bin": UInt64(V2MemoryArena.posixTop16KEmbedBytes),      //    53,477,376 B
        "experts_hot_v2.bin": UInt64(
            V2Constants.pinnedMXFP4Slots * V2Constants.mxfp4SliceBytes
            + V2Constants.pinnedWarmHobbitSlots * V2Constants.hobbitDSliceBytes
        ),                                                                       // 1,907,359,744 B
        "mtp_experts_v2.bin": UInt64(
            V2Constants.pinnedMTPHobbitSlots * V2Constants.hobbitDSliceBytes
        ),                                                                       //   285,212,672 B
        "experts_tail_v2.bin": UInt64(
            V2Constants.totalTargetExperts * V2Constants.hobbitDSliceBytes
        )                                                                        // 7,985,954,816 B
    ]

    public struct Options: Equatable, Sendable {
        public var verifyDigests: Bool
        public var enforceProductionFileSizes: Bool
        public var preloadTier2WarmExperts: Bool
        public var maxTier2PreloadCount: Int?
        public var arenaProfile: V2MemoryArena.ArenaProfile
        public var nvmeBounceWindowSlices: Int

        public init(
            verifyDigests: Bool = true,
            enforceProductionFileSizes: Bool = true,
            preloadTier2WarmExperts: Bool = true,
            maxTier2PreloadCount: Int? = nil,
            arenaProfile: V2MemoryArena.ArenaProfile = .baseline4032,
            nvmeBounceWindowSlices: Int = 32
        ) {
            self.verifyDigests = verifyDigests
            self.enforceProductionFileSizes = enforceProductionFileSizes
            self.preloadTier2WarmExperts = preloadTier2WarmExperts
            self.maxTier2PreloadCount = maxTier2PreloadCount
            self.arenaProfile = arenaProfile
            self.nvmeBounceWindowSlices = nvmeBounceWindowSlices
        }
    }

    /// Resolves `node<rank+1>` under `v2RootDirectory` (or accepts `node<rank+1>` directly if passed).
    public static func resolveNodeDirectory(v2RootDirectory: URL, rank: Int) throws -> URL {
        guard (0...3).contains(rank) else {
            throw LoaderError.invalidRank(rank)
        }
        let expectedNodeName = "node\(rank + 1)"
        if v2RootDirectory.lastPathComponent == expectedNodeName {
            return v2RootDirectory
        }
        return v2RootDirectory.appendingPathComponent(expectedNodeName, isDirectory: true)
    }

    /// Lightweight fail-closed preflight check verifying `manifest_v2.json` and all 7 artifact files
    /// exist with matching sizes (and optionally streaming `F_NOCACHE` SHA-256 digests) BEFORE
    /// allocating the `4,032 MiB` wired `V2MemoryArena`.
    @discardableResult
    public static func validateNodeArtifacts(
        v2RootDirectory: URL,
        rank: Int,
        verifyDigests: Bool = true,
        enforceProductionFileSizes: Bool = true
    ) throws -> V2NodeManifest {
        let nodeDir = try resolveNodeDirectory(v2RootDirectory: v2RootDirectory, rank: rank)
        let manifestURL = nodeDir.appendingPathComponent("manifest_v2.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw LoaderError.missingFile(manifestURL.path)
        }
        let manifestData: Data
        do {
            manifestData = try Data(contentsOf: manifestURL)
        } catch {
            throw LoaderError.ioFailure("cannot read \(manifestURL.path): \(error)")
        }
        let manifest: V2NodeManifest
        do {
            manifest = try JSONDecoder().decode(V2NodeManifest.self, from: manifestData)
        } catch {
            throw LoaderError.invalidManifest("\(error)")
        }

        guard manifest.schemaVersion == 1 else {
            throw LoaderError.invalidManifest("unsupported schemaVersion \(manifest.schemaVersion) (expected 1)")
        }
        guard manifest.rank == rank else {
            throw LoaderError.invalidManifest("manifest rank \(manifest.rank) != requested rank \(rank)")
        }
        let expectedNode = "node\(rank + 1)"
        guard manifest.nodeName == expectedNode else {
            throw LoaderError.invalidManifest("manifest nodeName '\(manifest.nodeName)' != '\(expectedNode)'")
        }
        guard !manifest.sourceManifestDigest.isEmpty else {
            throw LoaderError.invalidManifest("empty sourceManifestDigest")
        }
        if enforceProductionFileSizes {
            guard manifest.trunkRawBytes == V2Constants.expectedTrunkRawBytes,
                  manifest.trunkAlignedBytes == V2Constants.expectedTrunkAlignedBytes
            else {
                throw LoaderError.invalidManifest(
                    "trunk byte counts (\(manifest.trunkRawBytes), \(manifest.trunkAlignedBytes)) != locked Rev-9 (\(V2Constants.expectedTrunkRawBytes), \(V2Constants.expectedTrunkAlignedBytes))"
                )
            }
        } else {
            guard manifest.trunkRawBytes <= manifest.trunkAlignedBytes,
                  manifest.trunkAlignedBytes <= UInt64(V2MemoryArena.trunkBytes)
            else {
                throw LoaderError.invalidManifest("trunkAlignedBytes exceeds V2MemoryArena.trunkBytes")
            }
        }

        var entriesByName: [String: V2NodeManifest.FileEntry] = [:]
        for entry in manifest.files {
            guard entriesByName.updateValue(entry, forKey: entry.name) == nil else {
                throw LoaderError.invalidManifest("duplicate file entry '\(entry.name)'")
            }
        }

        for (fileName, prodExpectedBytes) in expectedFileSizes.sorted(by: { $0.key < $1.key }) {
            guard let entry = entriesByName[fileName] else {
                throw LoaderError.invalidManifest("manifest.files missing required entry '\(fileName)'")
            }
            if enforceProductionFileSizes && entry.byteCount != prodExpectedBytes {
                throw LoaderError.fileSizeMismatch(
                    file: fileName,
                    expected: prodExpectedBytes,
                    actual: entry.byteCount
                )
            }
            let fileURL = resolveArtifactFileURL(nodeDirectory: nodeDir, fileName: fileName)
            guard FileManager.default.fileExists(atPath: fileURL.path) else {
                throw LoaderError.missingFile(fileURL.path)
            }
            let actualSize = try statFileBytes(fileURL)
            guard actualSize == entry.byteCount else {
                throw LoaderError.fileSizeMismatch(
                    file: fileName,
                    expected: entry.byteCount,
                    actual: actualSize
                )
            }
            guard entry.sha256.count == 64 else {
                throw LoaderError.invalidManifest("invalid SHA-256 hex length for \(fileName)")
            }
            if verifyDigests {
                let actualSHA = try sha256FileFNOCACHE(fileURL)
                guard actualSHA.lowercased() == entry.sha256.lowercased() else {
                    throw LoaderError.digestMismatch(
                        file: fileName,
                        expected: entry.sha256.lowercased(),
                        actual: actualSHA.lowercased()
                    )
                }
            }
        }

        // Validate hotExpertSlots partition (`1,472` MXFP4 + `1,216` HOBBIT = `2,688` total)
        guard manifest.hotExpertSlots.count == V2Constants.pinnedHotTargetSlots else {
            throw LoaderError.invalidManifest(
                "hotExpertSlots count \(manifest.hotExpertSlots.count) != \(V2Constants.pinnedHotTargetSlots)"
            )
        }
        let mxfp4Slots = manifest.hotExpertSlots.filter(\.isMXFP4).count
        let hobbitSlots = manifest.hotExpertSlots.count - mxfp4Slots
        guard mxfp4Slots == V2Constants.pinnedMXFP4Slots,
              hobbitSlots == V2Constants.pinnedWarmHobbitSlots
        else {
            throw LoaderError.invalidManifest(
                "hotExpertSlots MXFP4/HOBBIT split (\(mxfp4Slots)/\(hobbitSlots)) != (1472/1216)"
            )
        }

        return manifest
    }

    /// Validates, allocates, seals, and populates `V2LoadedNodeArtifacts` for `rank` (`0...3`).
    public static func loadNode(
        device: MTLDevice,
        commandQueue: MTLCommandQueue? = nil,
        v2RootDirectory: URL,
        rank: Int,
        geometry: Mistral5NanoModelGeometry? = nil,
        options: Options = Options()
    ) throws -> V2LoadedNodeArtifacts {
        let nodeDir = try resolveNodeDirectory(v2RootDirectory: v2RootDirectory, rank: rank)
        let rootDir = nodeDir.deletingLastPathComponent()
        let manifest = try validateNodeArtifacts(
            v2RootDirectory: rootDir,
            rank: rank,
            verifyDigests: options.verifyDigests,
            enforceProductionFileSizes: options.enforceProductionFileSizes
        )

        let blocks = V2MacroBlockExecutor.canonical40BlockTopology(geometry: geometry)
        let trunkEntryBytes = Int(
            manifest.files.first(where: { $0.name == "trunk_v2.bin" })?.byteCount
                ?? V2Constants.expectedTrunkFileBytes
        )
        let codebooksOffset = V2Constants.alignUp(trunkEntryBytes, to: V2MemoryArena.pageSize)
        let trunkLayout = try buildAndValidateTrunkLayout(
            manifest: manifest,
            blocks: blocks,
            codebooksOffsetInTrunk: codebooksOffset
        )

        // Allocate & seal the 4-MTLBuffer + 3-POSIX V2MemoryArena (loads trunk_v2.bin, codebooks4d_v2.bin,
        // experts_hot_v2.bin, mtp_experts_v2.bin, and embed_top16k_q8.bin via F_NOCACHE).
        let arena = try V2MemoryArena(
            device: device,
            commandQueue: commandQueue,
            v2NodeDirectory: nodeDir,
            profile: options.arenaProfile
        )
        guard arena.codebooksOffsetInTrunk == codebooksOffset else {
            throw LoaderError.tensorSchemaInvalid(
                "arena codebooksOffsetInTrunk \(arena.codebooksOffsetInTrunk) != expected \(codebooksOffset)"
            )
        }

        // Decode FP32 router biases for all 28 target MoE blocks (+ MTP block 40 if present) from trunkBuffer
        let trunkBase = arena.trunkBuffer.contents()
        var routerBiasFloats: [[Float]] = []
        routerBiasFloats.reserveCapacity(V2Constants.moeBlockCount)
        for blk in trunkLayout.blocks {
            if case .moe(let moeH) = blk.ffn {
                routerBiasFloats.append(try decodeRouterBiases(from: trunkBase, slice: moeH.routerBiases))
            }
        }
        let mtpBiases: [Float]
        if let mtp = trunkLayout.mtp {
            mtpBiases = try decodeRouterBiases(from: trunkBase, slice: mtp.moe.routerBiases)
        } else {
            mtpBiases = [Float](repeating: 0, count: 512)
        }

        let expertsTailURL: URL
        if V2MemoryArena.v3AllHobbit {
            let source = V2MemoryArena.resolveAllHobbitExpertSource(nodeDir: nodeDir)
            let expectedAllHobbitBytes = UInt64(V2Constants.totalTargetExperts)
                * UInt64(V2Constants.hobbitSliceBytes)
            let values = try? source.resourceValues(forKeys: [.fileSizeKey])
            let actualBytes = UInt64(values?.fileSize ?? 0)
            guard actualBytes == expectedAllHobbitBytes else {
                throw LoaderError.fileSizeMismatch(
                    file: source.path,
                    expected: expectedAllHobbitBytes,
                    actual: actualBytes
                )
            }
            expertsTailURL = source
        } else {
            expertsTailURL = nodeDir.appendingPathComponent("experts_tail_v2.bin")
        }
        let embedShardURL = nodeDir.appendingPathComponent("embed_v2.bin")
        let nvmeReader = try V2NVMeReader(
            fileURL: expertsTailURL,
            bounceWindowSlices: max(2, options.nvmeBounceWindowSlices)
        )
        let expertCache = V2S3FIFOExpertCache(
            moeBlockIndices: trunkLayout.moeBlockIndices,
            hotExpertSlots: manifest.hotExpertSlots,
            arena: arena
        )

        var preloadedTier2 = 0
        if options.preloadTier2WarmExperts
            && ProcessInfo.processInfo.environment["TTDD_V3_NO_T2_PRELOAD"] != "1" {
            let maxCount = min(
                arena.tier2PosixExpertSlots,
                options.maxTier2PreloadCount ?? arena.tier2PosixExpertSlots
            )
            preloadedTier2 = try preloadInitialWarmTier2Experts(
                expertCache: expertCache,
                nvmeReader: nvmeReader,
                v2RootDirectory: rootDir,
                moeBlockIndices: trunkLayout.moeBlockIndices,
                hotExpertSlots: manifest.hotExpertSlots,
                routerBiasFloats: routerBiasFloats,
                targetCount: maxCount
            )
        }

        return V2LoadedNodeArtifacts(
            rank: rank,
            nodeName: manifest.nodeName,
            v2RootDirectory: rootDir,
            nodeDirectory: nodeDir,
            manifest: manifest,
            arena: arena,
            trunkLayout: trunkLayout,
            expertCache: expertCache,
            nvmeReader: nvmeReader,
            embeddingShardURL: embedShardURL,
            expertsTailURL: expertsTailURL,
            preloadedTier2ExpertCount: preloadedTier2,
            routerBiasFloats: routerBiasFloats,
            mtpRouterBiasFloats: mtpBiases
        )
    }

    // MARK: - Trunk Tensor Directory Validation (`340` Q8_G32 + `740` BF16/F32)

    public static func buildAndValidateTrunkLayout(
        manifest: V2NodeManifest,
        blocks: [V2MacroBlockExecutor.BlockKindDescriptor],
        codebooksOffsetInTrunk: Int
    ) throws -> V2TrunkTensorLayout {
        guard blocks.count == 40 else {
            throw LoaderError.tensorSchemaInvalid("expected 40 blocks, got \(blocks.count)")
        }
        let maxTrunkEnd = codebooksOffsetInTrunk
        guard maxTrunkEnd + 29 * V2Constants.codebook4DLayerBytes <= V2MemoryArena.trunkBytes else {
            throw LoaderError.tensorSchemaInvalid("trunk + codebooks exceed V2MemoryArena.trunkBytes")
        }

        var map: [String: V2NodeManifest.TensorRecord] = [:]
        map.reserveCapacity(manifest.trunkTensors.count)
        for rec in manifest.trunkTensors {
            guard map.updateValue(rec, forKey: rec.name) == nil else {
                throw LoaderError.tensorSchemaInvalid("duplicate trunk tensor '\(rec.name)'")
            }
            guard rec.offset % UInt64(V2Constants.tensorAlign) == 0 else {
                throw LoaderError.tensorSchemaInvalid(
                    "tensor '\(rec.name)' offset \(rec.offset) is not \(V2Constants.tensorAlign)-byte aligned"
                )
            }
            guard rec.byteCount > 0,
                  rec.offset <= UInt64(maxTrunkEnd),
                  UInt64(rec.byteCount) <= UInt64(maxTrunkEnd) - rec.offset
            else {
                throw LoaderError.tensorSchemaInvalid("tensor '\(rec.name)' range out of trunk bounds")
            }
        }

        func requireRaw(
            _ name: String,
            expectedShape: [Int],
            allowedFormats: Set<V2NodeManifest.TensorStorageFormat> = [.bf16, .f32]
        ) throws -> V2TrunkTensorLayout.RawSlice {
            guard let rec = map[name] else {
                throw LoaderError.tensorSchemaInvalid("missing required tensor '\(name)'")
            }
            guard allowedFormats.contains(rec.format) else {
                throw LoaderError.tensorSchemaInvalid(
                    "tensor '\(name)' has format \(rec.format.rawValue), expected \(allowedFormats.map(\.rawValue))"
                )
            }
            guard rec.shape == expectedShape else {
                throw LoaderError.tensorSchemaInvalid(
                    "tensor '\(name)' shape \(rec.shape) != expected \(expectedShape)"
                )
            }
            let elemCount = expectedShape.reduce(1, *)
            let elemBytes = (rec.format == .f32) ? 4 : 2
            guard rec.byteCount == elemCount * elemBytes else {
                throw LoaderError.tensorSchemaInvalid(
                    "tensor '\(name)' byteCount \(rec.byteCount) != \(elemCount * elemBytes)"
                )
            }
            return V2TrunkTensorLayout.RawSlice(
                name: name,
                format: rec.format,
                shape: rec.shape,
                offset: Int(rec.offset),
                byteCount: rec.byteCount
            )
        }

        func requireQ8(_ name: String, rows: Int, cols: Int) throws -> V2TrunkTensorLayout.Q8MatrixSlice {
            guard let rec = map[name] else {
                throw LoaderError.tensorSchemaInvalid("missing required Q8_G32 tensor '\(name)'")
            }
            guard rec.format == .q8G32 else {
                throw LoaderError.tensorSchemaInvalid(
                    "tensor '\(name)' has format \(rec.format.rawValue), expected Q8_G32"
                )
            }
            guard rec.shape == [rows, cols], cols % V2Constants.q8GroupSize == 0 else {
                throw LoaderError.tensorSchemaInvalid(
                    "Q8_G32 tensor '\(name)' shape \(rec.shape) != [\(rows), \(cols)]"
                )
            }
            let qsBytes = rows * cols
            let scaleBytes = rows * (cols / V2Constants.q8GroupSize) * 2
            let expectedTotal = qsBytes + scaleBytes
            guard rec.byteCount == expectedTotal else {
                throw LoaderError.tensorSchemaInvalid(
                    "Q8_G32 tensor '\(name)' byteCount \(rec.byteCount) != expected \(expectedTotal)"
                )
            }
            let expectedScalesOff = rec.offset + UInt64(qsBytes)
            if let sOff = rec.q8ScalesOffset {
                guard sOff == expectedScalesOff else {
                    throw LoaderError.tensorSchemaInvalid(
                        "Q8_G32 tensor '\(name)' q8ScalesOffset \(sOff) != \(expectedScalesOff)"
                    )
                }
            }
            return V2TrunkTensorLayout.Q8MatrixSlice(
                name: name,
                rows: rows,
                cols: cols,
                qsOffset: Int(rec.offset),
                scalesOffset: Int(expectedScalesOff),
                byteCount: rec.byteCount
            )
        }

        func parseSparseAttention(prefix: String) throws -> V2TrunkTensorLayout.SparseBlockHandles {
            let attn = "\(prefix).attention"
            let idx = "\(attn).indexer"
            return V2TrunkTensorLayout.SparseBlockHandles(
                wq: try requireQ8("\(attn).wq.weight", rows: 1_024, cols: 3_072),
                wk: try requireQ8("\(attn).wk.weight", rows: 256, cols: 3_072),
                wv: try requireQ8("\(attn).wv.weight", rows: 256, cols: 3_072),
                wo: try requireQ8("\(attn).wo.weight", rows: 3_072, cols: 1_024),
                indexerWK: try requireQ8("\(idx).wk.weight", rows: 128, cols: 3_072),
                indexerWQB: try requireQ8("\(idx).wq_b.weight", rows: 512, cols: 3_072),
                indexerWeightsProj: try requireRaw("\(idx).weights_proj.weight", expectedShape: [4, 3_072], allowedFormats: [.bf16]),
                qInputNormWeight: try requireRaw("\(idx).q_input_norm.weight", expectedShape: [3_072], allowedFormats: [.bf16]),
                qInputNormBias: try requireRaw("\(idx).q_input_norm.bias", expectedShape: [3_072], allowedFormats: [.bf16]),
                kNormWeight: try requireRaw("\(idx).k_norm.weight", expectedShape: [128], allowedFormats: [.bf16]),
                kNormBias: try requireRaw("\(idx).k_norm.bias", expectedShape: [128], allowedFormats: [.bf16])
            )
        }

        func parseMoEFFN(prefix: String, moeOrdinal: Int) throws -> V2TrunkTensorLayout.MoEFFNHandles {
            V2TrunkTensorLayout.MoEFFNHandles(
                moeOrdinal: moeOrdinal,
                downProj: try requireQ8("\(prefix).routed_expert_down_proj.weight", rows: 768, cols: 3_072),
                gate: try requireRaw("\(prefix).gate.weight", expectedShape: [512, 3_072], allowedFormats: [.bf16]),
                routerBiases: try requireRaw("\(prefix).router_biases", expectedShape: [512], allowedFormats: [.f32, .bf16]),
                latentNorm: try requireRaw("\(prefix).routed_expert_norm.weight", expectedShape: [768], allowedFormats: [.bf16]),
                upProjShard: try requireQ8("\(prefix).routed_expert_up_proj.weight", rows: 3_072, cols: 192),
                sharedW1: try requireQ8("\(prefix).shared_experts.w1.weight", rows: 1_024, cols: 3_072),
                sharedW2: try requireQ8("\(prefix).shared_experts.w2.weight", rows: 3_072, cols: 1_024)
            )
        }

        var blockHandles: [V2TrunkTensorLayout.BlockHandles] = []
        blockHandles.reserveCapacity(40)
        var moeBlockIndices: [Int] = []
        moeBlockIndices.reserveCapacity(V2Constants.moeBlockCount)

        for blk in blocks {
            let mPrefix = "layers.\(blk.mixerLayer)"
            let attnWide = V2TrunkTensorLayout.WideConnectionHandles(
                read: V2TrunkTensorLayout.WideReadHandles(
                    readLogit: try requireRaw("\(mPrefix).attention_connection.reader.read_logit", expectedShape: [3], allowedFormats: [.bf16]),
                    normWeight: try requireRaw("\(mPrefix).attention_norm.weight", expectedShape: [3_072], allowedFormats: [.bf16])
                ),
                writeLogit: try requireRaw("\(mPrefix).attention_connection.writer.write_logit", expectedShape: [3], allowedFormats: [.bf16]),
                retentionLogit: try requireRaw("\(mPrefix).attention_connection.writer.discount.retention_logit", expectedShape: [3], allowedFormats: [.bf16])
            )

            let attnHandles: V2TrunkTensorLayout.AttentionHandles
            switch blk.mixer {
            case .gdp:
                let a = "\(mPrefix).attention"
                attnHandles = .gdp(
                    V2TrunkTensorLayout.GDPBlockHandles(
                        wq: try requireQ8("\(a).wq.weight", rows: 768, cols: 3_072),
                        wk: try requireQ8("\(a).wk.weight", rows: 2_304, cols: 3_072),
                        wv: try requireQ8("\(a).wv.weight", rows: 1_152, cols: 3_072),
                        woGate: try requireQ8("\(a).wo_gate.weight", rows: 384, cols: 3_072),
                        wDecay: try requireRaw("\(a).w_decay.weight", expectedShape: [6, 3_072], allowedFormats: [.bf16]),
                        wBeta: try requireRaw("\(a).w_beta.weight", expectedShape: [18, 3_072], allowedFormats: [.bf16]),
                        qConv: try requireRaw("\(a).q_conv1d.weight", expectedShape: [768, 4], allowedFormats: [.bf16]),
                        kConv: try requireRaw("\(a).k_conv1d.weight", expectedShape: [2_304, 4], allowedFormats: [.bf16]),
                        vConv: try requireRaw("\(a).v_conv1d.weight", expectedShape: [1_152, 4], allowedFormats: [.bf16]),
                        aLog: try requireRaw("\(a).decay.A_log", expectedShape: [6], allowedFormats: [.bf16, .f32]),
                        dtBias: try requireRaw("\(a).decay.dt_bias", expectedShape: [6], allowedFormats: [.bf16, .f32]),
                        oNorm: try requireRaw("\(a).o_norm.weight", expectedShape: [384], allowedFormats: [.bf16]),
                        wo: try requireQ8("\(a).wo.weight", rows: 3_072, cols: 384)
                    )
                )
            case .sparseMQA:
                attnHandles = .sparse(try parseSparseAttention(prefix: mPrefix))
            }

            var ffnWide: V2TrunkTensorLayout.WideConnectionHandles?
            var shortcutWide: V2TrunkTensorLayout.WideReadHandles?
            var ffnHandles: V2TrunkTensorLayout.FFNHandles?

            if let ffnLayer = blk.ffnLayer {
                let fPrefix = "layers.\(ffnLayer)"
                ffnWide = V2TrunkTensorLayout.WideConnectionHandles(
                    read: V2TrunkTensorLayout.WideReadHandles(
                        readLogit: try requireRaw("\(fPrefix).ffn_connection.reader.read_logit", expectedShape: [3], allowedFormats: [.bf16]),
                        normWeight: try requireRaw("\(fPrefix).ffn_norm.weight", expectedShape: [3_072], allowedFormats: [.bf16])
                    ),
                    writeLogit: try requireRaw("\(fPrefix).ffn_connection.writer.write_logit", expectedShape: [3], allowedFormats: [.bf16]),
                    retentionLogit: try requireRaw("\(fPrefix).ffn_connection.writer.discount.retention_logit", expectedShape: [3], allowedFormats: [.bf16])
                )

                switch blk.ffn {
                case .dense:
                    ffnHandles = .dense(
                        V2TrunkTensorLayout.DenseFFNHandles(
                            w1: try requireQ8("\(fPrefix).ffn.ffn.w1.weight", rows: 3_072, cols: 3_072),
                            w2: try requireQ8("\(fPrefix).ffn.ffn.w2.weight", rows: 3_072, cols: 3_072)
                        )
                    )
                case .moe:
                    moeBlockIndices.append(blk.blockIndex)
                    shortcutWide = V2TrunkTensorLayout.WideReadHandles(
                        readLogit: try requireRaw("\(fPrefix).shortcut_moe_reader.read_logit", expectedShape: [3], allowedFormats: [.bf16]),
                        normWeight: try requireRaw("\(fPrefix).shortcut_moe_pre_norm.weight", expectedShape: [3_072], allowedFormats: [.bf16])
                    )
                    ffnHandles = .moe(try parseMoEFFN(prefix: fPrefix, moeOrdinal: blk.moeOrdinal))
                case .none:
                    break
                }
            }

            blockHandles.append(
                V2TrunkTensorLayout.BlockHandles(
                    descriptor: blk,
                    attentionWide: attnWide,
                    ffnWide: ffnWide,
                    shortcutWide: shortcutWide,
                    attention: attnHandles,
                    ffn: ffnHandles
                )
            )
        }

        guard moeBlockIndices.count == V2Constants.moeBlockCount else {
            throw LoaderError.tensorSchemaInvalid("expected 28 MoE blocks, got \(moeBlockIndices.count)")
        }

        let topLevel = V2TrunkTensorLayout.TopLevelHandles(
            finalReadLogit: try requireRaw(Mistral5NanoGlobalTensorNames.finalReadLogit, expectedShape: [3], allowedFormats: [.bf16]),
            finalNorm: try requireRaw(Mistral5NanoGlobalTensorNames.finalNorm, expectedShape: [3_072], allowedFormats: [.bf16]),
            lmHead: try requireQ8(Mistral5NanoGlobalTensorNames.output, rows: V2Constants.vocabShardRows, cols: 3_072)
        )

        let mtpHandles: V2TrunkTensorLayout.MTPBlockHandles?
        if map["mtp_linear.weight"] != nil {
            let p = "mtp_layers.0"
            mtpHandles = V2TrunkTensorLayout.MTPBlockHandles(
                normE: try requireRaw("mtp_norm_e.weight", expectedShape: [3_072], allowedFormats: [.bf16]),
                normH: try requireRaw("mtp_norm_h.weight", expectedShape: [3_072], allowedFormats: [.bf16]),
                normOut: try requireRaw("mtp_norm.weight", expectedShape: [3_072], allowedFormats: [.bf16]),
                linearShard: try requireQ8("mtp_linear.weight", rows: 3_072, cols: 1_536),
                attentionNorm: try requireRaw("\(p).attention_norm.weight", expectedShape: [3_072], allowedFormats: [.bf16]),
                ffnNorm: try requireRaw("\(p).ffn_norm.weight", expectedShape: [3_072], allowedFormats: [.bf16]),
                shortcutPreNorm: try requireRaw("\(p).shortcut_moe_pre_norm.weight", expectedShape: [3_072], allowedFormats: [.bf16]),
                attention: try parseSparseAttention(prefix: p),
                moe: try parseMoEFFN(prefix: p, moeOrdinal: V2Constants.moeBlockCount)
            )
        } else {
            mtpHandles = nil
        }

        return V2TrunkTensorLayout(
            blocks: blockHandles,
            moeBlockIndices: moeBlockIndices,
            topLevel: topLevel,
            mtp: mtpHandles,
            codebooksOffsetInTrunk: codebooksOffsetInTrunk,
            allRecordsByName: map
        )
    }

    // MARK: - Initial Warm Tier-2 POSIX Expert Preload (`posixTier2Experts` + `V2S3FIFOExpertCache`)

    private static func preloadInitialWarmTier2Experts(
        expertCache: V2S3FIFOExpertCache,
        nvmeReader: V2NVMeReader,
        v2RootDirectory: URL,
        moeBlockIndices: [Int],
        hotExpertSlots: [V2NodeManifest.HotExpertSlotEntry],
        routerBiasFloats: [[Float]],
        targetCount: Int
    ) throws -> Int {
        guard targetCount > 0 else { return 0 }

        var pinnedSet = Set<Int>()
        let pinnedEntries = V2MemoryArena.v3AllHobbit
            ? V2MemoryArena.allHobbitSeedEntries(from: hotExpertSlots)
            : hotExpertSlots
        pinnedSet.reserveCapacity(pinnedEntries.count)
        for s in pinnedEntries {
            pinnedSet.insert(s.moeOrdinal * 512 + Int(s.expertID))
        }

        // Prefer empirical next-43 warm Tier-2 rankings from `top96_experts_per_layer.json` (`V2-M0.1` recorded router trace)
        // when present in `v2RootDirectory`, falling back cleanly to `router_biases` DESC!
        let hotManifestURL = v2RootDirectory.appendingPathComponent("top96_experts_per_layer.json")
        let empiricalWarmByOrd: [[UInt16]]? = {
            guard let data = try? Data(contentsOf: hotManifestURL),
                  let hot = try? JSONDecoder().decode(V2HotExpertManifest.self, from: data),
                  hot.layers.count == V2Constants.moeBlockCount
            else {
                return nil
            }
            let lists = hot.layers.map { $0.tier2WarmExpertIDsByHits ?? [] }
            return lists.contains(where: { !$0.isEmpty }) ? lists : nil
        }()

        // Rank non-pinned cold-tail experts per MoE block (empirical recorded hits first, then router bias DESC, tie: lower expertID),
        // then round-robin across the 28 MoE layers (`~42..43` next-hottest experts/layer = `1,200` slots)
        // so every layer gets balanced warm Tier-2 coverage before the first user token arrives!
        var candidatesByLayer: [[Int]] = []
        candidatesByLayer.reserveCapacity(V2Constants.moeBlockCount)
        for ord in 0..<V2Constants.moeBlockCount {
            var ordered: [Int] = []
            ordered.reserveCapacity(512 - V2Constants.hotExpertsPerLayer)
            var used = Set<Int>()
            if let emp = empiricalWarmByOrd?[ord] {
                for rawID in emp {
                    let eid = Int(rawID)
                    if (0..<512).contains(eid), !pinnedSet.contains(ord * 512 + eid), used.insert(eid).inserted {
                        ordered.append(eid)
                    }
                }
            }
            let biases = routerBiasFloats[ord]
            var nonPinned: [(eid: Int, bias: Float)] = []
            nonPinned.reserveCapacity(512 - V2Constants.hotExpertsPerLayer)
            for eid in 0..<512 where !pinnedSet.contains(ord * 512 + eid) && !used.contains(eid) {
                let b = eid < biases.count ? biases[eid] : 0
                nonPinned.append((eid, b))
            }
            nonPinned.sort {
                if $0.bias != $1.bias { return $0.bias > $1.bias }
                return $0.eid < $1.eid
            }
            ordered.append(contentsOf: nonPinned.map(\.eid))
            candidatesByLayer.append(ordered)
        }

        var selected: [(moeOrdinal: Int, blockIndex: Int, expertID: Int, fileOffset: UInt64, intoMain: Bool)] = []
        selected.reserveCapacity(targetCount)
        var rankCursor = 0
        while selected.count < targetCount {
            var addedInRound = false
            for ord in 0..<V2Constants.moeBlockCount where selected.count < targetCount {
                if rankCursor < candidatesByLayer[ord].count {
                    let eid = candidatesByLayer[ord][rankCursor]
                    let fileOff = UInt64(ord * 512 + eid) * UInt64(V2Constants.hobbitSliceBytes)
                    selected.append((ord, moeBlockIndices[ord], eid, fileOff, false))
                    addedInRound = true
                }
            }
            if !addedInRound { break }
            rankCursor += 1
        }

        // Distribute the warm Tier-2 preload across Main (80% = 960 slots) and Small (20% = 240 slots)
        // so every MoE layer keeps ~34 main + ~9 small warmed experts instead of churning one tiny FIFO!
        // Quotas are assigned in RANK order (hottest first) HERE, before the LBA sort below reorders
        // `selected` for the sequential NVMe sweep — queue placement must follow hotness, not file offset
        // (previously the quotas were applied after the LBA sort, so placement correlated with
        // expertID instead of hotness and the hottest experts could land in the evicted-first Small queue).
        let mainTotal = (selected.count * 4) / 5
        let mainQuotaBase = mainTotal / max(1, V2Constants.moeBlockCount)
        let mainQuotaRemainder = mainTotal - mainQuotaBase * V2Constants.moeBlockCount
        var perLayerRankSeen = [Int](repeating: 0, count: V2Constants.moeBlockCount)
        for i in selected.indices {
            let ord = selected[i].moeOrdinal
            let mainQuota = mainQuotaBase + (ord < mainQuotaRemainder ? 1 : 0)
            selected[i].intoMain = perLayerRankSeen[ord] < mainQuota
            perLayerRankSeen[ord] += 1
        }

        // Sort globally by physical LBA fileOffset so the startup preload sweeps `experts_tail_v2.bin` sequentially!
        selected.sort { $0.fileOffset < $1.fileOffset }

        let window = nvmeReader.bounceWindowSlices
        guard let bounce0 = nvmeReader.bounceBuffer0, let bounce1 = nvmeReader.bounceBuffer1 else {
            throw V2NVMeReader.ReaderError.allocFailed(window * V2Constants.hobbitSliceBytes)
        }
        var loaded = 0
        for batchStart in stride(from: 0, to: selected.count, by: window) {
            let batchEnd = min(batchStart + window, selected.count)
            var reqs: [V2NVMeReader.ReadRequest] = []
            reqs.reserveCapacity(batchEnd - batchStart)
            for idx in batchStart..<batchEnd {
                let localSlot = idx - batchStart
                let dst = (localSlot < window / 2)
                    ? bounce0.advanced(by: localSlot * V2Constants.hobbitSliceBytes)
                    : bounce1.advanced(by: (localSlot - window / 2) * V2Constants.hobbitSliceBytes)
                reqs.append(
                    V2NVMeReader.ReadRequest(
                        fileOffset: selected[idx].fileOffset,
                        destination: dst,
                        byteCount: V2Constants.hobbitSliceBytes
                    )
                )
            }
            _ = try nvmeReader.readBatchLBASorted(reqs)
            for idx in batchStart..<batchEnd {
                let item = selected[idx]
                let req = reqs[idx - batchStart]
                let intoMain = item.intoMain
                // V3: preload the warm tier-2 set into POSIX only. The coalesced
                // adaptive IOGPU pool starts with the 1,216 hot HOBBIT slices and
                // must not be churned at startup; real routes promote T2 on demand.
                try expertCache.insertPrefetchWarm(
                    blockIdx: item.blockIndex,
                    expertID: item.expertID,
                    sliceData: req.destination,
                    epoch: 0,
                    intoMain: intoMain
                )
                loaded += 1
            }
        }
        expertCache.resetTelemetry()
        return loaded
    }

    // MARK: - Low-Level `F_NOCACHE` I/O & Hashing Helpers

    private static func resolveArtifactFileURL(nodeDirectory: URL, fileName: String) -> URL {
        let localURL = nodeDirectory.appendingPathComponent(fileName)
        if fileName == "embed_top16k_q8.bin" && !FileManager.default.fileExists(atPath: localURL.path) {
            let rootURL = nodeDirectory.deletingLastPathComponent().appendingPathComponent(fileName)
            if FileManager.default.fileExists(atPath: rootURL.path) {
                return rootURL
            }
        }
        return localURL
    }

    private static func statFileBytes(_ url: URL) throws -> UInt64 {
        var st = stat()
        guard stat(url.path, &st) == 0 else {
            throw LoaderError.ioFailure("stat(\(url.path)) failed errno=\(errno)")
        }
        guard st.st_size >= 0 else {
            throw LoaderError.ioFailure("negative file size on \(url.path)")
        }
        return UInt64(st.st_size)
    }

    public static func sha256FileFNOCACHE(_ url: URL) throws -> String {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw LoaderError.ioFailure("open(\(url.path)) failed errno=\(errno)")
        }
        defer { close(fd) }
        _ = fcntl(fd, F_NOCACHE, 1)

        let chunkSize = 4 * 1024 * 1024
        var buf: UnsafeMutableRawPointer?
        guard posix_memalign(&buf, V2Constants.pageSize, chunkSize) == 0, let buf else {
            throw LoaderError.ioFailure("posix_memalign(\(chunkSize)) failed")
        }
        defer { free(buf) }

        var hasher = SHA256()
        var offset: off_t = 0
        while true {
            let n = pread(fd, buf, chunkSize, offset)
            if n < 0 {
                if errno == EINTR { continue }
                throw LoaderError.ioFailure("pread(\(url.path)) failed errno=\(errno)")
            }
            if n == 0 { break }
            hasher.update(bufferPointer: UnsafeRawBufferPointer(start: buf, count: n))
            offset += off_t(n)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func decodeRouterBiases(
        from trunkBase: UnsafeRawPointer,
        slice: V2TrunkTensorLayout.RawSlice
    ) throws -> [Float] {
        let raw = trunkBase.advanced(by: slice.offset)
        switch slice.format {
        case .f32:
            guard slice.byteCount == 512 * 4 else {
                throw LoaderError.tensorSchemaInvalid("router_biases F32 byteCount \(slice.byteCount) != 2048")
            }
            var out = [Float](repeating: 0, count: 512)
            for i in 0..<512 {
                let bits = raw.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)
                out[i] = Float(bitPattern: UInt32(littleEndian: bits))
            }
            return out
        case .bf16:
            guard slice.byteCount == 512 * 2 else {
                throw LoaderError.tensorSchemaInvalid("router_biases BF16 byteCount \(slice.byteCount) != 1024")
            }
            let u16 = raw.assumingMemoryBound(to: UInt16.self)
            return (0..<512).map { i in
                Float(bitPattern: UInt32(UInt16(littleEndian: u16[i])) << 16)
            }
        case .q8G32:
            throw LoaderError.tensorSchemaInvalid("router_biases cannot be Q8_G32")
        }
    }
}
