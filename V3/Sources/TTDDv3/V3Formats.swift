import Foundation

// MARK: - V2 Page & File Format Constants (Rev 9 Locked Spec)

public enum V2Constants {
    public static let pageSize: Int = 16_384
    public static let tensorAlign: Int = 256
    public static let hiddenSize: Int = 3_072
    public static let expertLatentSize: Int = 768
    public static let expertLocalIntermediate: Int = 1_024
    public static let routedExpertsPerBlock: Int = 512
    public static let topKExperts: Int = 10
    public static let routedScalingFactor: Float = 3.16
    public static let moeBlockCount: Int = 28
    public static let totalTargetExperts: Int = 28 * 512 // 14,336
    public static let hotExpertsPerLayer: Int = 96
    public static let pinnedHotTargetSlots: Int = 28 * 96 // 2,688
    public static let pinnedMXFP4Slots: Int = 1_472
    public static let pinnedWarmHobbitSlots: Int = 1_216
    public static let dynamicTier1HobbitSlots: Int = 370
    public static let pinnedMTPHobbitSlots: Int = 512
    public static let totalArenaSlots: Int = 3_570 // 3,058 target + 512 MTP
    public static let tier2PosixExpertSlots: Int = 1_200

    public static let mxfp4SliceBytes: Int = 835_584   // 816.000 KiB = 51 * 16,384 B
    /// Fixed Variant-D HOBBIT slice size (MTP pinned experts + legacy V2 artifacts).
    public static let hobbitDSliceBytes: Int = 557_056 // 544.000 KiB = 34 * 16,384 B
    /// Active target expert slice size: exact all-MXFP4 default mode (`835,584 B`,
    /// opt out via `TTDD_V3_ALL_MXFP4=0`) or active HOBBIT variant (`TTDD_V3_HOBBIT_VARIANT=D|G|E`).
    public static var hobbitSliceBytes: Int {
        V3ExactMXFP4Runtime.enabled ? mxfp4SliceBytes : V3VariantRuntime.sliceBytes
    }
    public static let arenaHeaderBytes: Int = 65_536   //  64.000 KiB =  4 * 16,384 B

    public static let q8GroupSize: Int = 32
    public static let top16KEmbedRows: Int = 16_384
    public static let vocabShardRows: Int = 65_536
    public static let q8EmbedRowBytes: Int = 3_072 + (3_072 / 32) * 2 // 3,264 B
    public static let codebook4DCentroids: Int = 1_024
    public static let codebook4DLayerBytes: Int = 1_024 * 4 * 2 // 8,192 B (1,024 x half4, Variant D / MTP)
    /// Active target HOBBIT variant codebook layer size (`centroidCount * 4 * 2`).
    public static var targetCodebookLayerBytes: Int { V3VariantRuntime.codebookLayerBytes }
    public static let expectedTrunkRawBytes: UInt64 = 1_297_422_526
    public static let expectedTrunkAlignedBytes: UInt64 = 1_297_499_392 // includes final 256 B pad
    public static let expectedTrunkFileBytes: UInt64 = 1_297_514_496 // includes final 16 KiB page pad

    @inline(__always)
    public static func alignUp(_ value: Int, to alignment: Int) -> Int {
        precondition(alignment > 0 && (alignment & (alignment - 1)) == 0, "alignment must be power of two")
        return (value + alignment - 1) & ~(alignment - 1)
    }

    @inline(__always)
    public static func alignUpU64(_ value: UInt64, to alignment: UInt64) -> UInt64 {
        precondition(alignment > 0 && (alignment & (alignment - 1)) == 0, "alignment must be power of two")
        return (value + alignment - 1) & ~(alignment - 1)
    }
}

// MARK: - Locked HOBBIT-2D32 (Variant D: Per-Layer 4D-1024 + Fixed-Stride Outliers) Byte Layout

public enum Hobbit2D32Layout {
    public static let sliceBytes: Int = 557_056 // 34 * 16,384 B
    public static let magic: UInt32 = 0x4432_4248 // "HB2D" little-endian
    public static let version: UInt32 = 1

    public static let w1Rows: Int = 1_024
    public static let w1Cols: Int = 768
    public static let w1BlocksPerRow: Int = 24 // 768 / 32
    public static let w1BlockCount: Int = 24_576

    public static let w2Rows: Int = 768
    public static let w2Cols: Int = 1_024
    public static let w2BlocksPerRow: Int = 32 // 1024 / 32
    public static let w2BlockCount: Int = 24_576

    public static let blockPackedBytes: Int = 10 // 8 groups * 10-bit 4D centroid index = 80 bits

    public static let w1IndicesOffset: Int = 0
    public static let w1IndicesBytes: Int  = 245_760

    public static let w2IndicesOffset: Int = 245_760
    public static let w2IndicesBytes: Int  = 245_760

    public static let w1ScalesOffset: Int  = 491_520
    public static let w1ScalesBytes: Int   = 24_576

    public static let w2ScalesOffset: Int  = 516_096
    public static let w2ScalesBytes: Int   = 24_576

    public static let w1OutliersOffset: Int = 540_672
    public static let w1OutliersPerRow: Int = 1
    public static let w1OutliersBytes: Int  = 4_096 // 1,024 * {UInt16 col, Float16 delta}

    public static let w2OutliersOffset: Int = 544_768
    public static let w2OutliersPerRow: Int = 2
    public static let w2OutliersBytes: Int  = 6_144 // 768 * 2 * {UInt16 col, Float16 delta}

    public static let w1GainsOffset: Int = 550_912
    public static let w1GainsBytes: Int  = 2_048 // 1,024 * Float16

    public static let w2GainsOffset: Int = 552_960
    public static let w2GainsBytes: Int  = 1_536 // 768 * Float16

    public static let reservedCodebookOffset: Int = 554_496
    public static let reservedCodebookBytes: Int  = 128

    public static let headerOffset: Int = 554_624
    public static let headerBytes: Int  = 12 // magic (4B) + version (4B) + crc32 (4B)

    public static let paddingOffset: Int = 554_636
    public static let paddingBytes: Int  = 2_420

    /// Standard IEEE 802.3 CRC-32 over `bytes[0..<count]`.
    public static func crc32(_ ptr: UnsafePointer<UInt8>, count: Int) -> UInt32 {
        var crc: UInt32 = 0xFFFF_FFFF
        for i in 0..<count {
            crc ^= UInt32(ptr[i])
            for _ in 0..<8 {
                let mask = UInt32(bitPattern: -Int32(crc & 1))
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask)
            }
        }
        return ~crc
    }
}

/// Parameterized `HOBBIT-2D32` variant layout (`V2-M0.0` bake-off variants G/E fallback).
/// Variant D remains the locked default (`10-bit`, `1,024` centroids, `557,056 B` slice).
/// Variant G: `11-bit`, `2,048` centroids, `606,208 B`; Variant E: `12-bit`, `4,096`, `655,360 B`.
public struct HobbitVariantLayout: Equatable, Sendable {
    public let name: String
    public let centroidCount: Int
    public let indexBits: Int
    public let packedBlockBytes: Int
    public let sliceBytes: Int
    public let codebookLayerBytes: Int

    public let blockCount: Int
    public let w1IndicesOffset: Int
    public let w1IndicesBytes: Int
    public let w2IndicesOffset: Int
    public let w2IndicesBytes: Int
    public let w1ScalesOffset: Int
    public let w1ScalesBytes: Int
    public let w2ScalesOffset: Int
    public let w2ScalesBytes: Int
    public let w1OutliersOffset: Int
    public let w1OutliersPerRow: Int
    public let w1OutliersBytes: Int
    public let w2OutliersOffset: Int
    public let w2OutliersPerRow: Int
    public let w2OutliersBytes: Int
    public let w1GainsOffset: Int
    public let w1GainsBytes: Int
    public let w2GainsOffset: Int
    public let w2GainsBytes: Int
    public let reservedCodebookOffset: Int
    public let reservedCodebookBytes: Int
    public let headerOffset: Int
    public let paddingBytes: Int

    public init(name: String, centroidCount: Int, indexBits: Int) {
        precondition((10...12).contains(indexBits))
        precondition(centroidCount == (1 << indexBits))
        self.name = name
        self.centroidCount = centroidCount
        self.indexBits = indexBits
        let packed = (8 * indexBits + 7) / 8
        self.packedBlockBytes = packed
        let blocks = Hobbit2D32Layout.w1BlockCount // == w2BlockCount == 24,576
        self.blockCount = blocks
        let idxBytes = blocks * packed
        let scalesBytes = blocks
        var cur = 0
        func take(_ n: Int) -> Int { let o = cur; cur += n; return o }
        self.w1IndicesOffset = take(idxBytes)
        self.w1IndicesBytes = idxBytes
        self.w2IndicesOffset = take(idxBytes)
        self.w2IndicesBytes = idxBytes
        self.w1ScalesOffset = take(scalesBytes)
        self.w1ScalesBytes = scalesBytes
        self.w2ScalesOffset = take(scalesBytes)
        self.w2ScalesBytes = scalesBytes
        self.w1OutliersOffset = take(4_096)
        self.w1OutliersPerRow = 1
        self.w1OutliersBytes = 4_096
        self.w2OutliersOffset = take(6_144)
        self.w2OutliersPerRow = 2
        self.w2OutliersBytes = 6_144
        self.w1GainsOffset = take(2_048)
        self.w1GainsBytes = 2_048
        self.w2GainsOffset = take(1_536)
        self.w2GainsBytes = 1_536
        self.reservedCodebookOffset = take(128)
        self.reservedCodebookBytes = 128
        self.headerOffset = take(12)
        self.paddingBytes = V2Constants.alignUp(cur, to: 16_384) - cur
        self.sliceBytes = cur + paddingBytes
        self.codebookLayerBytes = centroidCount * 4 * 2
    }

    public static let d = HobbitVariantLayout(name: "D", centroidCount: 1_024, indexBits: 10)
    public static let g = HobbitVariantLayout(name: "G", centroidCount: 2_048, indexBits: 11)
    public static let e = HobbitVariantLayout(name: "E", centroidCount: 4_096, indexBits: 12)

    public static func named(_ raw: String?) -> HobbitVariantLayout? {
        switch (raw ?? "D").uppercased() {
        case "D": return .d
        case "G": return .g
        case "E": return .e
        default: return nil
        }
    }
}

/// Exact lossless all-MXFP4 mode (default since 2027-01-02; opt out with
/// `TTDD_V3_ALL_MXFP4=0` or an explicit `TTDD_V3_HOBBIT_VARIANT=D|G|E`): every routed expert is
/// streamed/cached as its `835,584 B` MXFP4 record from `mistral5nano-fast/nodeN/experts.bin`
/// (already contiguous in `moeOrdinal * 512 + expertID` order), giving quality-gate parity
/// with Profile 0 while using the normal K0 decode pipeline + lookahead prefetch.
/// HOBBIT D/G/E codecs fail the hard quality gate (ppl Δ +5% to +15.9%), so exact mode is
/// the default and the lossy variants remain explicit opt-ins for codec experiments only.
public enum V3ExactMXFP4Runtime {
    public static let enabled: Bool = {
        let env = ProcessInfo.processInfo.environment
        if let raw = env["TTDD_V3_ALL_MXFP4"] { return raw != "0" }
        if let raw = env["TTDD_V3_HOBBIT_VARIANT"] {
            return raw.uppercased() == "MXFP4" || raw.uppercased() == "0"
        }
        return true
    }()
}

/// Process-wide active target HOBBIT variant selected by `TTDD_V3_HOBBIT_VARIANT` (`D`/`G`/`E`).
/// Defaults to locked Variant D; MTP Block-40 always stays Variant D (`hobbitDSliceBytes`).
public enum V3VariantRuntime {
    public static let variant: HobbitVariantLayout = {
        let raw = ProcessInfo.processInfo.environment["TTDD_V3_HOBBIT_VARIANT"]
        return HobbitVariantLayout.named(raw) ?? .d
    }()
    public static var name: String { variant.name }
    public static var isVariant: Bool { variant.name != "D" }
    public static var sliceBytes: Int { variant.sliceBytes }
    public static var codebookLayerBytes: Int { variant.codebookLayerBytes }
    public static var centroidCount: Int { variant.centroidCount }
    public static var indexBits: Int { variant.indexBits }
    public static var packedBlockBytes: Int { variant.packedBlockBytes }
    /// Sibling artifact directory name: D=`mistral5nano-v3`, G=`mistral5nano-v3g`, E=`mistral5nano-v3e`.
    public static var artifactRootName: String {
        variant.name == "D" ? "mistral5nano-v3" : "mistral5nano-v3\(variant.name.lowercased())"
    }
}

/// Shared HOBBIT `"HB2D"` header/CRC constants across all variants.
extension HobbitVariantLayout {
    public static let magic: UInt32 = Hobbit2D32Layout.magic
    public static let version: UInt32 = Hobbit2D32Layout.version

    public static func crc32(_ ptr: UnsafePointer<UInt8>, count: Int) -> UInt32 {
        Hobbit2D32Layout.crc32(ptr, count: count)
    }
}

// MARK: - V2-M0.1 Hot Expert Manifest Schema

public struct V2HotExpertManifest: Codable, Equatable, Sendable {
    public let schemaVersion: Int       // = 2
    public let hotCountPerLayer: Int    // = 96
    public let mxfp4SlotCount: Int      // = 1_472
    public let calibrationTokens: Int
    public let holdoutTokens: Int
    public let meanHoldoutCoverage: Double
    /// Optional provenance flag: true only when built from a real v1 router trace.  Missing or
    /// false values fail closed in the packager; proxy/diagnostic manifests cannot be promoted.
    public let traceQualified: Bool?
    public let layers: [LayerHotExperts] // count == 28, in geometry.moeBlockIndices order

    public struct LayerHotExperts: Codable, Equatable, Sendable {
        public let blockIndex: Int              // geometry.moeBlockIndices[ord] (e.g. 3, 4, 5, 7, ...)
        public let ffnLayer: Int                // geometry.blocks[blockIndex].ffnLayer!
        public let hotExpertIDsByHits: [UInt16] // count == 96, unique in 0..<512, sorted by hits DESC (tie: lower ID)
        public let hitCounts: [UInt32]          // count == 96, parallel to hotExpertIDsByHits
        public let mxfp4Count: Int              // 52 or 53, sum across 28 layers == 1,472
        public let estimatedCoverage: Double    // fraction of holdout top-10 routing hits covered by the 96
        public let tier2WarmExpertIDsByHits: [UInt16]? // optional next-43 warm Tier-2 expert IDs ranked by calibration hits DESC
        public let estimatedResidentCoverage: Double?  // optional holdout coverage of pinned 96 + preloaded Tier-2 warm experts

        public init(
            blockIndex: Int,
            ffnLayer: Int,
            hotExpertIDsByHits: [UInt16],
            hitCounts: [UInt32],
            mxfp4Count: Int,
            estimatedCoverage: Double,
            tier2WarmExpertIDsByHits: [UInt16]? = nil,
            estimatedResidentCoverage: Double? = nil
        ) {
            self.blockIndex = blockIndex
            self.ffnLayer = ffnLayer
            self.hotExpertIDsByHits = hotExpertIDsByHits
            self.hitCounts = hitCounts
            self.mxfp4Count = mxfp4Count
            self.estimatedCoverage = estimatedCoverage
            self.tier2WarmExpertIDsByHits = tier2WarmExpertIDsByHits
            self.estimatedResidentCoverage = estimatedResidentCoverage
        }
    }

    public init(
        schemaVersion: Int = 2,
        hotCountPerLayer: Int = V2Constants.hotExpertsPerLayer,
        mxfp4SlotCount: Int = V2Constants.pinnedMXFP4Slots,
        calibrationTokens: Int,
        holdoutTokens: Int,
        meanHoldoutCoverage: Double,
        layers: [LayerHotExperts],
        traceQualified: Bool? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.hotCountPerLayer = hotCountPerLayer
        self.mxfp4SlotCount = mxfp4SlotCount
        self.calibrationTokens = calibrationTokens
        self.holdoutTokens = holdoutTokens
        self.meanHoldoutCoverage = meanHoldoutCoverage
        self.layers = layers
        self.traceQualified = traceQualified
    }

    public enum ManifestError: Error, CustomStringConvertible, Sendable {
        case invalidLayerCount(Int)
        case invalidExpertTableSize(Int)
        case invalidSchema(String)
        case invalidLayer(String)
        case invalidHotTable(String)
        case invalidMXFP4Split(String)
        case invalidCoverage(String)

        public var description: String {
            switch self {
            case .invalidLayerCount(let n):
                return "expected \(V2Constants.moeBlockCount) MoE layers, got \(n)"
            case .invalidExpertTableSize(let n):
                return "expected \(V2Constants.routedExpertsPerBlock) experts, got \(n)"
            case .invalidSchema(let message):
                return "invalid hot-expert schema: \(message)"
            case .invalidLayer(let message):
                return "invalid hot-expert layer: \(message)"
            case .invalidHotTable(let message):
                return "invalid hot-expert table: \(message)"
            case .invalidMXFP4Split(let message):
                return "invalid MXFP4 slot split: \(message)"
            case .invalidCoverage(let message):
                return "invalid routing coverage: \(message)"
            }
        }
    }

    /// Deterministically ranks top-96 experts per MoE layer (`hits DESC`, tie -> lower expert ID)
    /// and assigns `52` or `53` `MXFP4` slots (`sum == 1,472`, tie -> lower `blockIndex`).
    public static func buildFromHitTables(
        blockIndices: [Int],
        ffnLayers: [Int],
        calibrationHits: [[UInt32]],
        holdoutHits: [[UInt32]],
        calibrationTokens: Int,
        holdoutTokens: Int,
        traceQualified: Bool? = nil
    ) throws -> V2HotExpertManifest {
        guard blockIndices.count == V2Constants.moeBlockCount,
              ffnLayers.count == V2Constants.moeBlockCount,
              calibrationHits.count == V2Constants.moeBlockCount,
              holdoutHits.count == V2Constants.moeBlockCount
        else {
            throw ManifestError.invalidLayerCount(blockIndices.count)
        }
        guard Set(blockIndices).count == blockIndices.count else {
            throw ManifestError.invalidLayer("blockIndex values must be unique")
        }
        guard calibrationTokens >= 0, holdoutTokens >= 0 else {
            throw ManifestError.invalidSchema("token counts must be non-negative")
        }

        var rankedPerLayer: [[(id: UInt16, hits: UInt32)]] = []
        var tier2WarmPerLayer: [[UInt16]] = []
        rankedPerLayer.reserveCapacity(V2Constants.moeBlockCount)
        tier2WarmPerLayer.reserveCapacity(V2Constants.moeBlockCount)
        // Round-robin Tier-2 POSIX (`1,200` slots) across 28 layers: first 24 layers get 43 warm slots, last 4 get 42 (`24*43 + 4*42 == 1,200`).
        let baseT2 = V2Constants.tier2PosixExpertSlots / V2Constants.moeBlockCount // 42
        let extraT2 = V2Constants.tier2PosixExpertSlots % V2Constants.moeBlockCount // 24
        for ord in 0..<V2Constants.moeBlockCount {
            let cal = calibrationHits[ord]
            let hold = holdoutHits[ord]
            guard cal.count == V2Constants.routedExpertsPerBlock else {
                throw ManifestError.invalidExpertTableSize(cal.count)
            }
            guard hold.count == V2Constants.routedExpertsPerBlock else {
                throw ManifestError.invalidExpertTableSize(hold.count)
            }
            var pairs: [(id: UInt16, hits: UInt32)] = []
            pairs.reserveCapacity(V2Constants.routedExpertsPerBlock)
            for e in 0..<V2Constants.routedExpertsPerBlock {
                pairs.append((UInt16(e), cal[e]))
            }
            pairs.sort {
                if $0.hits != $1.hits { return $0.hits > $1.hits }
                return $0.id < $1.id
            }
            rankedPerLayer.append(Array(pairs.prefix(V2Constants.hotExpertsPerLayer)))
            let t2Count = baseT2 + (ord < extraT2 ? 1 : 0)
            let warmStart = V2Constants.hotExpertsPerLayer
            let warmEnd = min(pairs.count, warmStart + t2Count)
            tier2WarmPerLayer.append(pairs[warmStart..<warmEnd].map(\.id))
        }

        let baseMXFP4 = 52
        let extraNeeded = V2Constants.pinnedMXFP4Slots - baseMXFP4 * V2Constants.moeBlockCount // 16
        let extraOrdinals: Set<Int> = Set(
            (0..<V2Constants.moeBlockCount).sorted { lhs, rhs in
                let lh = rankedPerLayer[lhs][baseMXFP4].hits
                let rh = rankedPerLayer[rhs][baseMXFP4].hits
                if lh != rh { return lh > rh }
                return blockIndices[lhs] < blockIndices[rhs]
            }.prefix(extraNeeded)
        )

        var layers: [LayerHotExperts] = []
        layers.reserveCapacity(V2Constants.moeBlockCount)
        var covSum = 0.0
        for ord in 0..<V2Constants.moeBlockCount {
            let top96 = rankedPerLayer[ord]
            let ids = top96.map(\.id)
            let counts = top96.map(\.hits)
            let warmT2 = tier2WarmPerLayer[ord]
            let hotSet = Set(ids.map(Int.init))
            let residentSet = hotSet.union(warmT2.map(Int.init))
            let hold = holdoutHits[ord]
            var covered: UInt64 = 0
            var residentCovered: UInt64 = 0
            var total: UInt64 = 0
            for e in 0..<V2Constants.routedExpertsPerBlock {
                let h = UInt64(hold[e])
                total += h
                if hotSet.contains(e) { covered += h }
                if residentSet.contains(e) { residentCovered += h }
            }
            let cov = total > 0 ? Double(covered) / Double(total) : 0.0
            let resCov = total > 0 ? Double(residentCovered) / Double(total) : 0.0
            covSum += cov
            layers.append(
                LayerHotExperts(
                    blockIndex: blockIndices[ord],
                    ffnLayer: ffnLayers[ord],
                    hotExpertIDsByHits: ids,
                    hitCounts: counts,
                    mxfp4Count: baseMXFP4 + (extraOrdinals.contains(ord) ? 1 : 0),
                    estimatedCoverage: cov,
                    tier2WarmExpertIDsByHits: warmT2,
                    estimatedResidentCoverage: resCov
                )
            )
        }

        let manifest = V2HotExpertManifest(
            calibrationTokens: calibrationTokens,
            holdoutTokens: holdoutTokens,
            meanHoldoutCoverage: covSum / Double(V2Constants.moeBlockCount),
            layers: layers,
            traceQualified: traceQualified
        )
        try manifest.validate()
        return manifest
    }

    /// Validates the complete on-disk contract before a manifest is consumed by the packager.
    /// This is deliberately strict: a malformed hot set must never silently produce a different
    /// set of pinned experts on another rank.
    public func validate() throws {
        guard schemaVersion == 2 else {
            throw ManifestError.invalidSchema("schemaVersion must be 2, got \(schemaVersion)")
        }
        guard hotCountPerLayer == V2Constants.hotExpertsPerLayer else {
            throw ManifestError.invalidSchema("hotCountPerLayer must be 96")
        }
        guard mxfp4SlotCount == V2Constants.pinnedMXFP4Slots else {
            throw ManifestError.invalidSchema("mxfp4SlotCount must be 1,472")
        }
        guard layers.count == V2Constants.moeBlockCount else {
            throw ManifestError.invalidLayerCount(layers.count)
        }
        guard calibrationTokens >= 0, holdoutTokens >= 0 else {
            throw ManifestError.invalidSchema("token counts must be non-negative")
        }
        guard meanHoldoutCoverage.isFinite,
              (0.0...1.0).contains(meanHoldoutCoverage)
        else {
            throw ManifestError.invalidCoverage("meanHoldoutCoverage must be finite and in [0,1]")
        }

        var seenBlocks = Set<Int>()
        var coverageSum = 0.0
        var mxfp4Total = 0
        for layer in layers {
            guard !seenBlocks.contains(layer.blockIndex) else {
                throw ManifestError.invalidLayer("duplicate blockIndex \(layer.blockIndex)")
            }
            seenBlocks.insert(layer.blockIndex)
            guard layer.ffnLayer >= 0 else {
                throw ManifestError.invalidLayer("block \(layer.blockIndex) has negative ffnLayer")
            }
            guard layer.hotExpertIDsByHits.count == V2Constants.hotExpertsPerLayer,
                  layer.hitCounts.count == V2Constants.hotExpertsPerLayer
            else {
                throw ManifestError.invalidHotTable(
                    "block \(layer.blockIndex) must contain 96 IDs and 96 parallel hit counts"
                )
            }
            guard Set(layer.hotExpertIDsByHits).count == V2Constants.hotExpertsPerLayer,
                  layer.hotExpertIDsByHits.allSatisfy({ $0 < V2Constants.routedExpertsPerBlock })
            else {
                throw ManifestError.invalidHotTable(
                    "block \(layer.blockIndex) IDs must be unique and in 0..<512"
                )
            }
            for index in 1..<layer.hotExpertIDsByHits.count {
                let previousHits = layer.hitCounts[index - 1]
                let currentHits = layer.hitCounts[index]
                guard previousHits > currentHits
                        || (previousHits == currentHits
                            && layer.hotExpertIDsByHits[index - 1] < layer.hotExpertIDsByHits[index])
                else {
                    throw ManifestError.invalidHotTable(
                        "block \(layer.blockIndex) is not sorted by hits DESC / ID ASC at \(index)"
                    )
                }
            }
            guard layer.mxfp4Count == 52 || layer.mxfp4Count == 53 else {
                throw ManifestError.invalidMXFP4Split(
                    "block \(layer.blockIndex) must have 52 or 53 MXFP4 slots"
                )
            }
            mxfp4Total += layer.mxfp4Count
            guard layer.estimatedCoverage.isFinite,
                  (0.0...1.0).contains(layer.estimatedCoverage)
            else {
                throw ManifestError.invalidCoverage(
                    "block \(layer.blockIndex) coverage must be finite and in [0,1]"
                )
            }
            coverageSum += layer.estimatedCoverage
        }
        guard mxfp4Total == V2Constants.pinnedMXFP4Slots else {
            throw ManifestError.invalidMXFP4Split("expected 1,472 total slots, got \(mxfp4Total)")
        }
        let extraMXFP4Ordinals = Set(
            layers.indices.sorted { lhs, rhs in
                let leftHits = layers[lhs].hitCounts[52]
                let rightHits = layers[rhs].hitCounts[52]
                if leftHits != rightHits { return leftHits > rightHits }
                return layers[lhs].blockIndex < layers[rhs].blockIndex
            }.prefix(16)
        )
        for (ordinal, layer) in layers.enumerated() {
            let expectedCount = 52 + (extraMXFP4Ordinals.contains(ordinal) ? 1 : 0)
            guard layer.mxfp4Count == expectedCount else {
                throw ManifestError.invalidMXFP4Split(
                    "block \(layer.blockIndex) has \(layer.mxfp4Count), expected \(expectedCount) from rank-53 hits"
                )
            }
        }
        let expectedMean = coverageSum / Double(V2Constants.moeBlockCount)
        guard abs(expectedMean - meanHoldoutCoverage) <= 1e-9 else {
            throw ManifestError.invalidCoverage(
                "meanHoldoutCoverage \(meanHoldoutCoverage) != layer mean \(expectedMean)"
            )
        }
    }
}

// MARK: - V2-M0.2 Packed Node Manifest Schema (`manifest_v2.json`)

public struct V2NodeManifest: Codable, Equatable, Sendable {
    public enum TensorStorageFormat: String, Codable, Sendable {
        case q8G32 = "Q8_G32"
        case bf16 = "BF16"
        case f32 = "F32"
    }

    public struct TensorRecord: Codable, Equatable, Sendable {
        public let name: String
        public let format: TensorStorageFormat
        public let shape: [Int]
        public let offset: UInt64
        public let byteCount: Int
        public let q8ScalesOffset: UInt64?

        public init(
            name: String,
            format: TensorStorageFormat,
            shape: [Int],
            offset: UInt64,
            byteCount: Int,
            q8ScalesOffset: UInt64? = nil
        ) {
            self.name = name
            self.format = format
            self.shape = shape
            self.offset = offset
            self.byteCount = byteCount
            self.q8ScalesOffset = q8ScalesOffset
        }
    }

    public struct FileEntry: Codable, Equatable, Sendable {
        public let name: String
        public let byteCount: UInt64
        public let sha256: String

        public init(name: String, byteCount: UInt64, sha256: String) {
            self.name = name
            self.byteCount = byteCount
            self.sha256 = sha256
        }
    }

    public struct HotExpertSlotEntry: Codable, Equatable, Sendable {
        public let moeOrdinal: Int
        public let blockIndex: Int
        public let expertID: UInt16
        public let isMXFP4: Bool
        public let fileOffset: UInt64
        public let arenaOffset: UInt64
        public let byteCount: Int

        public init(
            moeOrdinal: Int,
            blockIndex: Int,
            expertID: UInt16,
            isMXFP4: Bool,
            fileOffset: UInt64,
            arenaOffset: UInt64,
            byteCount: Int
        ) {
            self.moeOrdinal = moeOrdinal
            self.blockIndex = blockIndex
            self.expertID = expertID
            self.isMXFP4 = isMXFP4
            self.fileOffset = fileOffset
            self.arenaOffset = arenaOffset
            self.byteCount = byteCount
        }
    }

    public let schemaVersion: Int // = 1
    public let rank: Int
    public let nodeName: String
    public let sourceManifestDigest: String
    public let trunkRawBytes: UInt64
    public let trunkAlignedBytes: UInt64
    public let files: [FileEntry]
    public let trunkTensors: [TensorRecord]
    public let hotExpertSlots: [HotExpertSlotEntry]

    public init(
        schemaVersion: Int = 1,
        rank: Int,
        nodeName: String,
        sourceManifestDigest: String,
        trunkRawBytes: UInt64,
        trunkAlignedBytes: UInt64,
        files: [FileEntry],
        trunkTensors: [TensorRecord],
        hotExpertSlots: [HotExpertSlotEntry]
    ) {
        self.schemaVersion = schemaVersion
        self.rank = rank
        self.nodeName = nodeName
        self.sourceManifestDigest = sourceManifestDigest
        self.trunkRawBytes = trunkRawBytes
        self.trunkAlignedBytes = trunkAlignedBytes
        self.files = files
        self.trunkTensors = trunkTensors
        self.hotExpertSlots = hotExpertSlots
    }
}
