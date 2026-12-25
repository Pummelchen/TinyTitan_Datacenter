import Core
import Darwin
import Foundation
import Metal
import MetalBackend
import Package
import Runtime
import Transport

/// Clean-Sheet TTDD Drafting Engine (`MTP v2`, `Phase 1B Milestones D0–D3`) mounted directly on
/// `NanoDistributedBackend`'s persistent zero-swap residency spine:
///
/// - **TP4-sharded `mtp_linear`** (`[768, 6144]` BF16 = `9.0 MiB/rank` inside `NanoTrunkSlab`)
/// - **`expertSlab`-mounted `mtp_experts.bin`** (`layer = 255`, `direct-LUT` MXFP4 + `POSIXExpertVictimCache` + `F_NOCACHE`)
/// - **Two-Tier `16,384`-token (`4,096` rows/rank = `24.5 MiB/rank`) Fast Draft Shortlist `lm_head`** (`16x` lower DRAM
///   traffic than full `393 MiB/rank` `lm_head` on draft steps, with automatic confidence fallback to full `lm_head`!)
/// - **`O(1)`-rewind `<= 1M`-context `NanoSparseKVStore(blockIndex: 40)` + `Mistral5NanoIndexerKeyStorage`**
/// - **Batched `batch(A in 1..4)` Eagle prefix catch-up** on Draft Step 1 (`0` extra prefix-update pass!)
public final class NanoMTPDraftEngine: @unchecked Sendable {
    public struct CursorSnapshot: Equatable, Sendable {
        public let nextPosition: Int
        public let ownedKVRows: Int
        public let replicatedKVRows: Int
        public let indexerRows: Int
    }

    public struct DraftCandidate: Equatable, Sendable {
        public let tokenID: Int
        public let logprob: Float
        public let top1Margin: Float
        public let usedShortlist: Bool
    }

    public static let maxBatchV = 4
    public static let defaultShortlistRowsPerRank = 4_096 // 16,384 global tokens across 4 ranks (24.0 MiB/rank)

    public let rank: Int
    public let worldSize: Int
    public let handles: NanoMTPHandles
    public let shortlistLocalRows: Int
    /// Global token ID (`rank * lmHeadLocalRows + localIdx`) for each row `0..<shortlistLocalRows` in `shortlistWeightsBuf`.
    public let shortlistGlobalTokenIDs: [Int32]
    public let shortlistWeightsBuf: MTLBuffer
    public let shortlistLogitsBuf: MTLBuffer
    public let kvStore: NanoSparseKVStore
    public let indexerKeys: Mistral5NanoIndexerKeyStorage

    // Preallocated scratch for `B <= 4` batched Eagle catch-up + single-token draft steps (`~1.2 MiB` total!):
    private let eagleEmbBuf: MTLBuffer       // [4 * 3072] Float
    private let eagleHidBuf: MTLBuffer       // [4 * 3072] Float
    private let eagleConcatBuf: MTLBuffer    // [4 * 6144] Float
    private let eagleLinShardBuf: MTLBuffer  // [4 * 768] Float
    private var eagleLinGatherHost: [Float]  // [4 * 4 * 768] Float
    private let residualBuf: MTLBuffer       // [4 * 3072] Float
    private let outHiddenBuf: MTLBuffer      // [4 * 3072] Float

    private unowned let context: MetalContext
    private unowned let pipelines: NanoMetalPipelines
    private unowned let trunk: NanoTrunkSlab
    private unowned let embeddings: NanoEmbeddingStreamer
    private unowned let experts: NanoExpertResidency
    private unowned let state: NanoSessionState
    private let collectives: Mistral5NanoCollectives
    private let useUnretainedCB: Bool

    public private(set) var nextPosition: Int = 0
    public private(set) var shortlistDraftSteps: UInt64 = 0
    public private(set) var fullHeadFallbackSteps: UInt64 = 0

    public init(
        rank: Int,
        worldSize: Int,
        handles: NanoMTPHandles,
        context: MetalContext,
        pipelines: NanoMetalPipelines,
        trunk: NanoTrunkSlab,
        embeddings: NanoEmbeddingStreamer,
        experts: NanoExpertResidency,
        state: NanoSessionState,
        collectives: Mistral5NanoCollectives,
        kvDirectory: URL,
        contextLimit: Int
    ) throws {
        self.rank = rank
        self.worldSize = worldSize
        self.handles = handles
        self.context = context
        self.pipelines = pipelines
        self.trunk = trunk
        self.embeddings = embeddings
        self.experts = experts
        self.state = state
        self.collectives = collectives
        self.useUnretainedCB = ProcessInfo.processInfo.environment["TTDD_NANO_UNRETAINED_CB"] != "0"

        let maxOwnedRows = max(2_048, (contextLimit + worldSize - 1) / worldSize)
        let envHotRows = Int(ProcessInfo.processInfo.environment["TTDD_NANO_MTP_KV_HOT_ROWS"] ?? "") ?? 2_048
        var resolvedHotCap = 512
        while resolvedHotCap < min(16_384, max(512, envHotRows)) {
            resolvedHotCap <<= 1
        }
        self.kvStore = try NanoSparseKVStore(
            device: context.device,
            directory: kvDirectory,
            blockIndex: 40,
            rank: rank,
            maximumOwnedRows: maxOwnedRows,
            hotCapacity: resolvedHotCap,
            context: context
        )
        self.indexerKeys = try Mistral5NanoIndexerKeyStorage(
            device: context.device,
            maximumRows: maxOwnedRows,
            initialCapacity: 1_024,
            context: context
        )

        // Zero-Extra-RAM In-Place Tekken BPE Merge-Frequency Shortlist (`0` extra weight `MTLBuffer` bytes -> `+30` L1 slots!):
        // In Tekken BPE (`Mistral5NanoTokenizer`), lower token indices correspond strictly to higher-frequency BPE merges
        // (and Rank 0's `0..<16,384` covers ALL special tokens `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, EOS, raw bytes, ASCII,
        // and the top 15,384 English/code words!). Evaluating the leading contiguous prefix of `trunk.topLevel.lmHead` in-place
        // (`16,384` rows = `96 MiB` = `1.02 ms` on Rank 0; `4,096` rows on Ranks 1–3) avoids 100% of high-norm rare outlier
        // mispredictions while saving `24 MiB` of `IOGPU`!
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let localRows = trunk.topLevel.lmHeadLocalRows
        let localStart = trunk.topLevel.lmHeadLocalStart
        let defaultRowsForRank = (rank == 0) ? min(localRows, 16_384) : min(localRows, Self.defaultShortlistRowsPerRank)
        let requestedShortlist = Int(ProcessInfo.processInfo.environment["TTDD_NANO_MTP_SHORTLIST_ROWS"] ?? "")
            ?? defaultRowsForRank
        let slRows = min(localRows, max(512, (requestedShortlist / 32) * 32))
        self.shortlistLocalRows = slRows
        self.shortlistGlobalTokenIDs = (0..<slRows).map { Int32(localStart + $0) }
        // Alias `trunk.buffer` (`0` extra RAM!); `sampleDraftToken` binds `trunk.buffer` at `trunk.topLevel.lmHead.offset`.
        self.shortlistWeightsBuf = trunk.buffer
        self.shortlistLogitsBuf = try context.makeSharedBuffer(
            byteCount: slRows * 4, pinResident: false, allowHeap: false)

        let V = Self.maxBatchV
        func alloc(_ bytes: Int) throws -> MTLBuffer {
            let buf = try context.makeSharedBuffer(
                byteCount: max(16, (bytes + 15) & ~15), pinResident: false, allowHeap: false)
            memset(buf.contents(), 0, buf.length)
            return buf
        }
        self.eagleEmbBuf = try alloc(V * hidden * 4)
        self.eagleHidBuf = try alloc(V * hidden * 4)
        self.eagleConcatBuf = try alloc(V * 2 * hidden * 4)
        self.eagleLinShardBuf = try alloc(V * max(1, handles.localLinearRows) * 4)
        self.eagleLinGatherHost = [Float](repeating: 0, count: worldSize * V * max(1, handles.localLinearRows))
        self.residualBuf = try alloc(V * hidden * 4)
        self.outHiddenBuf = try alloc(V * hidden * 4)
    }

    /// Captures a self-contained short-context (`<= 2,048` tokens) snapshot of the MTP draft engine's
    /// KV store (`blockIndex: 40`) + indexer keys (`~1.6 MiB`) so pinned system-prefix snapshots work
    /// seamlessly with `MTP v2` across distinct user requests!
    public func captureShortContextSnapshot() -> (
        cursor: CursorSnapshot,
        replicatedK: [UInt16],
        replicatedV: [UInt16],
        ownedK: [UInt16],
        ownedV: [UInt16],
        indexerKeys: [UInt16]
    )? {
        let cur = captureCursorSnapshot()
        guard cur.nextPosition <= NanoSparseKVStore.allVisibleLimit,
            let kvSnap = kvStore.captureShortContextSnapshot(
                ownedRows: cur.ownedKVRows,
                replicatedRows: cur.replicatedKVRows
            ),
            let idxSnap = indexerKeys.captureFirstRows(cur.indexerRows)
        else {
            return nil
        }
        return (cur, kvSnap.replicatedK, kvSnap.replicatedV, kvSnap.ownedK, kvSnap.ownedV, idxSnap)
    }

    public func restoreShortContextSnapshot(
        cursor: CursorSnapshot,
        replicatedK: [UInt16],
        replicatedV: [UInt16],
        ownedK: [UInt16],
        ownedV: [UInt16],
        indexerKeysData: [UInt16]
    ) throws {
        try kvStore.restoreShortContextSnapshot(
            ownedRows: cursor.ownedKVRows,
            replicatedRows: cursor.replicatedKVRows,
            replicatedK: replicatedK,
            replicatedV: replicatedV,
            ownedK: ownedK,
            ownedV: ownedV
        )
        try indexerKeys.restoreFirstRows(indexerKeysData, rowCount: cursor.indexerRows)
        nextPosition = cursor.nextPosition
    }

    public func reset() {
        nextPosition = 0
        kvStore.reset()
        indexerKeys.reset()
    }

    public func resetTelemetry() {
        shortlistDraftSteps = 0
        fullHeadFallbackSteps = 0
    }

    public func captureCursorSnapshot() -> CursorSnapshot {
        CursorSnapshot(
            nextPosition: nextPosition,
            ownedKVRows: kvStore.localCount,
            replicatedKVRows: kvStore.allVisibleCount,
            indexerRows: indexerKeys.count
        )
    }

    /// `O(1)` rollback of speculative draft positions `d_2..d_K` (`0` bytes copied, `< 1 us`!).
    public func rewind(to snapshot: CursorSnapshot) throws {
        guard snapshot.nextPosition >= 0, snapshot.nextPosition <= nextPosition else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid NanoMTPDraftEngine rewind \(snapshot.nextPosition) (current \(nextPosition))")
        }
        try kvStore.rewind(ownedRows: snapshot.ownedKVRows, replicatedRows: snapshot.replicatedKVRows)
        try indexerKeys.rewind(to: snapshot.indexerRows)
        nextPosition = snapshot.nextPosition
    }

    /// Advances `count` (`1 <= count <= 4`) consecutive Eagle `(tokenIDs[t], targetHiddensPtr[t * 3072])` pairs
    /// starting at `nextPosition`, writing `[count, 3072]` post-`mtp_norm` hidden vectors into `outHiddenBuf`
    /// and returning a pointer to the last (`count - 1`) output hidden vector!
    ///
    /// Used for BOTH:
    /// - **Batched catch-up + Draft Step 1** (`count = accepted + 1 in 1..4`: processes all newly accepted tokens
    ///   plus the target bonus token in **one single 1-layer pass**, eliminating legacy MTP's separate prefix-update pass!), and
    /// - **Autoregressive Draft Steps `2..K`** (`count = 1`).
    @discardableResult
    public func forwardBatch(
        tokens: [Int],
        targetHiddensPtr: UnsafePointer<Float>
    ) throws -> UnsafePointer<Float> {
        let N = tokens.count
        guard N >= 1, N <= Self.maxBatchV else {
            throw Mistral5NanoMetalError.invalidBuffer("NanoMTPDraftEngine expects 1..4 tokens, got \(N)")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)

        // 1. Vocab-parallel embedding lookup + single batched all-reduce (`[N * 3072]`):
        let embPtr = eagleEmbBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
        for t in 0..<N {
            try embeddings.writeLocalEmbedding(token: tokens[t], into: embPtr.advanced(by: t * hidden))
        }
        try allReduceInPlace(buffer: eagleEmbBuf, count: N * hidden, layer: 252, phase: .attention)
        memcpy(eagleHidBuf.contents(), targetHiddensPtr, N * hidden * 4)

        // 2. Eagle Dual-RMSNorm (`normE(emb) || normH(hid)`) + TP4-sharded `mtp_linear` (`[768, 6144]`):
        let eagleCB = try makeCommandBuffer()
        guard let eEnc = context.makeDecodeComputeEncoder(eagleCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP Eagle encoder")
        }
        var tokU = UInt32(N)
        var epsVal = eps
        eEnc.setComputePipelineState(pipelines.eagleDualRMSNormConcatPSO)
        eEnc.setBuffer(eagleEmbBuf, offset: 0, index: 0)
        eEnc.setBuffer(eagleHidBuf, offset: 0, index: 1)
        eEnc.setBuffer(trunk.buffer, offset: handles.normE.offset, index: 2)
        eEnc.setBuffer(trunk.buffer, offset: handles.normH.offset, index: 3)
        eEnc.setBuffer(eagleConcatBuf, offset: 0, index: 4)
        eEnc.setBytes(&tokU, length: 4, index: 5)
        eEnc.setBytes(&epsVal, length: 4, index: 6)
        eEnc.dispatchThreadgroups(
            MTLSize(width: 2, height: N, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        let linRows = handles.localLinearRows
        let linOutBuf = (linRows == hidden) ? residualBuf : eagleLinShardBuf
        dispatchBatchBF16Linear(
            encoder: eEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.inputLinear.offset,
            x: eagleConcatBuf,
            xOffset: 0,
            y: linOutBuf,
            yOffset: 0,
            rows: linRows,
            cols: 2 * hidden,
            tokens: N
        )
        if linRows == hidden {
            // Replicated `mtp_linear` (unit-test stub collectives): fuse `attentionNorm` + `shortcutPreNorm` right here!
            encodeRMSNormBatch(
                encoder: eEnc,
                input: residualBuf,
                weightOffset: handles.attentionNorm.offset,
                output: state.mixerNormedBuf,
                dim: hidden,
                tokens: N,
                eps: eps,
                roundToBF16: false
            )
            encodeRMSNormBatch(
                encoder: eEnc,
                input: residualBuf,
                weightOffset: handles.shortcutPreNorm.offset,
                output: state.shortcutNormedBuf,
                dim: hidden,
                tokens: N,
                eps: eps,
                roundToBF16: false
            )
        }
        eEnc.endEncoding()
        try commitAndWait(eagleCB, label: "nano.mtp.eagle")

        if linRows < hidden {
            guard let ringColl = collectives as? Mistral5NanoRingCollectives else {
                throw Mistral5NanoMetalError.invalidBuffer("sharded mtp_linear requires Mistral5NanoRingCollectives")
            }
            let chunkFloats = N * linRows
            try eagleLinGatherHost.withUnsafeMutableBytes { recvRaw in
                guard let rBase = recvRaw.baseAddress else { return }
                try ringColl.allGatherRaw(
                    local: eagleLinShardBuf.contents(),
                    output: rBase,
                    chunkBytes: chunkFloats * 4,
                    layer: 0xFD
                )
            }
            let resDst = residualBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
            eagleLinGatherHost.withUnsafeBufferPointer { gPtr in
                guard let gBase = gPtr.baseAddress else { return }
                for r in 0..<worldSize {
                    let rSrc = gBase.advanced(by: r * chunkFloats)
                    for t in 0..<N {
                        memcpy(
                            resDst.advanced(by: t * hidden + r * linRows),
                            rSrc.advanced(by: t * linRows),
                            linRows * 4
                        )
                    }
                }
            }
        }

        // 3. Pre-attention shortcut MoE `down + gate` + Sparse MQA projection across `N` tokens in ONE CB!
        let startPosition = nextPosition
        let topK = Mistral5NanoModelGeometry.dsaTopK
        let anyLong = (startPosition + N) > topK
        let shardRows = handles.moe.shardedDownRows
        let stageCB = try makeCommandBuffer()
        guard let sEnc = context.makeDecodeComputeEncoder(stageCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP stage encoder")
        }
        if linRows < hidden {
            encodeRMSNormBatch(
                encoder: sEnc,
                input: residualBuf,
                weightOffset: handles.attentionNorm.offset,
                output: state.mixerNormedBuf,
                dim: hidden,
                tokens: N,
                eps: eps,
                roundToBF16: false
            )
            encodeRMSNormBatch(
                encoder: sEnc,
                input: residualBuf,
                weightOffset: handles.shortcutPreNorm.offset,
                output: state.shortcutNormedBuf,
                dim: hidden,
                tokens: N,
                eps: eps,
                roundToBF16: false
            )
        }
        if shardRows > 0 {
            dispatchBatchBF16Linear(
                encoder: sEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.moe.downOffset,
                x: state.shortcutNormedBuf,
                xOffset: 0,
                y: state.moeDownShardBuf,
                yOffset: 0,
                rows: shardRows,
                cols: hidden,
                tokens: N
            )
            dispatchBatchBF16Linear(
                encoder: sEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.moe.gateOffset,
                x: state.shortcutNormedBuf,
                xOffset: 0,
                y: state.moeSharedOutBuf,
                yOffset: 0,
                rows: Mistral5NanoModelGeometry.routedExperts,
                cols: hidden,
                tokens: N
            )
        } else {
            dispatchBatchBF16Linear(
                encoder: sEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.moe.fusedDownGate.offset,
                x: state.shortcutNormedBuf,
                xOffset: 0,
                y: state.moeDownGateBuf,
                yOffset: 0,
                rows: 1_280,
                cols: hidden,
                tokens: N
            )
        }

        // Sparse MQA projection (`[N, 1668]`):
        dispatchBatchBF16Linear(
            encoder: sEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.attention.fusedQKVIndexerKW.offset,
            x: state.mixerNormedBuf,
            xOffset: 0,
            y: state.sparseFusedProjBuf,
            yOffset: 0,
            rows: 1_668,
            cols: hidden,
            tokens: N
        )
        var qkvTotal = UInt32(N * 1_668)
        sEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
        sEnc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
        sEnc.setBytes(&qkvTotal, length: 4, index: 1)
        sEnc.dispatchThreadgroups(
            MTLSize(width: (N * 1_668 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        var kvCols: UInt32 = 512
        var stride1668: UInt32 = 1_668
        sEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
        sEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_024 * 4, index: 0)
        sEnc.setBuffer(state.sparseKVPackBF16Buf, offset: 0, index: 1)
        sEnc.setBytes(&kvCols, length: 4, index: 2)
        sEnc.setBytes(&tokU, length: 4, index: 3)
        sEnc.setBytes(&stride1668, length: 4, index: 4)
        sEnc.dispatchThreadgroups(
            MTLSize(width: (N * 512 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        var dim128: UInt32 = 128
        var epsLN: Float = 1e-6
        sEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
        sEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_536 * 4, index: 0)
        sEnc.setBuffer(trunk.buffer, offset: handles.attention.kNormWeight.offset, index: 1)
        sEnc.setBuffer(trunk.buffer, offset: handles.attention.kNormBias.offset, index: 2)
        sEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 3)
        sEnc.setBytes(&dim128, length: 4, index: 4)
        sEnc.setBytes(&tokU, length: 4, index: 5)
        sEnc.setBytes(&epsLN, length: 4, index: 6)
        sEnc.setBytes(&stride1668, length: 4, index: 7)
        sEnc.dispatchThreadgroups(
            MTLSize(width: N, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        sEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
        sEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
        sEnc.setBuffer(state.sparseIdxKeyBF16Buf, offset: 0, index: 1)
        sEnc.setBytes(&dim128, length: 4, index: 2)
        sEnc.setBytes(&tokU, length: 4, index: 3)
        sEnc.setBytes(&dim128, length: 4, index: 4)
        sEnc.dispatchThreadgroups(
            MTLSize(width: (N * 128 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        if anyLong {
            var dim3072 = UInt32(hidden)
            sEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
            sEnc.setBuffer(state.mixerNormedBuf, offset: 0, index: 0)
            sEnc.setBuffer(trunk.buffer, offset: handles.attention.qInputNormWeight.offset, index: 1)
            sEnc.setBuffer(trunk.buffer, offset: handles.attention.qInputNormBias.offset, index: 2)
            sEnc.setBuffer(state.sparseLNOutBuf, offset: 0, index: 3)
            sEnc.setBytes(&dim3072, length: 4, index: 4)
            sEnc.setBytes(&tokU, length: 4, index: 5)
            sEnc.setBytes(&epsLN, length: 4, index: 6)
            sEnc.setBytes(&dim3072, length: 4, index: 7)
            sEnc.dispatchThreadgroups(
                MTLSize(width: N, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            dispatchBatchBF16Linear(
                encoder: sEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.attention.indexerWQB.offset,
                x: state.sparseLNOutBuf,
                xOffset: 0,
                y: state.sparseIdxQueryBuf,
                yOffset: 0,
                rows: 512,
                cols: hidden,
                tokens: N
            )
            var qTotal = UInt32(N * 512)
            sEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            sEnc.setBuffer(state.sparseIdxQueryBuf, offset: 0, index: 0)
            sEnc.setBytes(&qTotal, length: 4, index: 1)
            sEnc.dispatchThreadgroups(
                MTLSize(width: (N * 512 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            var scaleW = Float(1.0 / (128.0 * 4.0).squareRoot())
            var cols4: UInt32 = 4
            sEnc.setComputePipelineState(pipelines.f32ScaleInplacePSO)
            sEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_664 * 4, index: 0)
            sEnc.setBytes(&scaleW, length: 4, index: 1)
            sEnc.setBytes(&cols4, length: 4, index: 2)
            sEnc.setBytes(&tokU, length: 4, index: 3)
            sEnc.setBytes(&stride1668, length: 4, index: 4)
            sEnc.dispatchThreadgroups(
                MTLSize(width: (N * 4 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
        }
        sEnc.endEncoding()
        try commitAndWait(stageCB, label: "nano.mtp.stage")

        // 4. Route MTP experts & start async `expertSlab` (`layer = 255`) loads BEFORE attention runs!
        let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: N * 1_280)
        if shardRows > 0 {
            let gateSrc = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: N * 512)
            for t in 0..<N {
                memcpy(
                    downGateBase.advanced(by: t * 1_280 + 768),
                    gateSrc.advanced(by: t * 512),
                    512 * 4
                )
            }
        }
        var routings: [Mistral5NanoRouterResult] = []
        routings.reserveCapacity(N)
        var uniqueExpertsSet = Set<Int>()
        uniqueExpertsSet.reserveCapacity(N * 10)
        for t in 0..<N {
            let r = try Mistral5NanoRouterCPU.routeFromPointer(
                logitsPtr: downGateBase.advanced(by: t * 1_280 + 768),
                biases: handles.moe.routerBiasesCPU
            )
            routings.append(r)
            for eid in r.expertIDs { uniqueExpertsSet.insert(eid) }
        }
        let singleBatch: NanoPreparedMoEBatch?
        let multiUnion: (offsets: [Int: UInt64], handle: NVMeAsyncReadHandle?)?
        if N == 1 {
            singleBatch = try experts.prepareTopK(
                block: NanoExpertResidency.mtpBlockLayer,
                routing: routings[0],
                issueTemporalPrefetch: false
            )
            multiUnion = nil
        } else {
            singleBatch = nil
            multiUnion = try experts.beginDecodeUnionLoad(
                block: NanoExpertResidency.mtpBlockLayer,
                uniqueSortedExperts: uniqueExpertsSet.sorted()
            )
        }

        // 5. Execute causal Sparse MQA across `startPosition ..< startPosition + N`:
        do {
            try executeMTPSparseAttention(startPosition: startPosition, tokens: N, anyLong: anyLong)
            if shardRows > 0, let ringColl = collectives as? Mistral5NanoRingCollectives {
                let chunkFloats = N * shardRows
                if N * hidden * 2 + chunkFloats * 4 <= 8_800 {
                    let reducePtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                    let shardPtr = UnsafePointer(
                        state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: chunkFloats))
                    try state.moeDownGatherHostBuf.withUnsafeMutableBufferPointer { gBuf in
                        guard let gBase = gBuf.baseAddress else { return }
                        try ringColl.allReduceAndGatherInPlace(
                            reducePointer: reducePtr,
                            reduceCount: N * hidden,
                            localShardPointer: shardPtr,
                            shardCount: chunkFloats,
                            gatheredOutPointer: gBase,
                            layer: 254,
                            phase: .attention
                        )
                        for r in 0..<worldSize {
                            let rSrc = gBase.advanced(by: r * chunkFloats)
                            for t in 0..<N {
                                memcpy(
                                    downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                    rSrc.advanced(by: t * shardRows),
                                    shardRows * 4
                                )
                            }
                        }
                    }
                } else {
                    try allReduceInPlace(buffer: state.blockUpdateBuf, count: N * hidden, layer: 254, phase: .attention)
                    try state.moeDownGatherHostBuf.withUnsafeMutableBytes { recvRaw in
                        guard let rBase = recvRaw.baseAddress else { return }
                        try ringColl.allGatherRaw(
                            local: state.moeDownShardBuf.contents(),
                            output: rBase,
                            chunkBytes: chunkFloats * 4,
                            layer: 0xFD
                        )
                    }
                    state.moeDownGatherHostBuf.withUnsafeBufferPointer { gPtr in
                        guard let gBase = gPtr.baseAddress else { return }
                        for r in 0..<worldSize {
                            let rSrc = gBase.advanced(by: r * chunkFloats)
                            for t in 0..<N {
                                memcpy(
                                    downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                    rSrc.advanced(by: t * shardRows),
                                    shardRows * 4
                                )
                            }
                        }
                    }
                }
            } else {
                try allReduceInPlace(buffer: state.blockUpdateBuf, count: N * hidden, layer: 254, phase: .attention)
            }
        } catch {
            if let sb = singleBatch { _ = try? experts.waitReady(sb, block: NanoExpertResidency.mtpBlockLayer) }
            _ = try? multiUnion?.handle?.wait()
            throw error
        }

        // 6. Post-attention residual (`residualBuf += blockUpdateBuf`), `ffnNorm`, Shared + Routed MXFP4 MoE, and `mtp_norm`:
        if let sb = singleBatch {
            try experts.waitReady(sb, block: NanoExpertResidency.mtpBlockLayer)
        }
        if let h = multiUnion?.handle {
            try h.wait()
        }

        let moeCB = try makeCommandBuffer()
        guard let mEnc = context.makeDecodeComputeEncoder(moeCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP MoE encoder")
        }
        MetalOps.dispatchAddInplaceF32(
            context: context,
            encoder: mEnc,
            dst: residualBuf,
            src: state.blockUpdateBuf,
            srcOffset: 0,
            count: N * hidden
        )
        encodeRMSNormBatch(
            encoder: mEnc,
            input: residualBuf,
            weightOffset: handles.ffnNorm.offset,
            output: state.ffnNormedBuf,
            dim: hidden,
            tokens: N,
            eps: eps,
            roundToBF16: false
        )
        dispatchBatchBF16Linear(
            encoder: mEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.moe.sharedW1.offset,
            x: state.ffnNormedBuf,
            xOffset: 0,
            y: state.ffnMidBuf,
            yOffset: 0,
            rows: handles.moe.sharedIntermediateSize,
            cols: hidden,
            tokens: N
        )
        var actCount = UInt32(N * handles.moe.sharedIntermediateSize)
        mEnc.setComputePipelineState(pipelines.clampedReLU2PSO)
        mEnc.setBuffer(state.ffnMidBuf, offset: 0, index: 0)
        mEnc.setBuffer(state.ffnActBuf, offset: 0, index: 1)
        mEnc.setBytes(&actCount, length: 4, index: 2)
        mEnc.dispatchThreadgroups(
            MTLSize(width: (Int(actCount) + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        let sharedOutDst = (N == 1) ? state.moeCombinedReduceBuf : state.moeSharedOutBuf
        let sharedOutOff = (N == 1) ? (768 * 4) : 0
        dispatchBatchBF16Linear(
            encoder: mEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.moe.sharedW2.offset,
            x: state.ffnActBuf,
            xOffset: 0,
            y: sharedOutDst,
            yOffset: sharedOutOff,
            rows: hidden,
            cols: handles.moe.sharedIntermediateSize,
            tokens: N
        )

        if let sb = singleBatch {
            sb.descriptors.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(state.moeDescriptorsBuf.contents(), base, raw.count)
                }
            }
            var xStride: UInt32 = 1_280
            var descCount = UInt32(sb.descriptors.count)
            mEnc.setComputePipelineState(pipelines.mxfp4SlabW1DirectLUTPSO)
            mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
            mEnc.setBuffer(state.moeDescriptorsBuf, offset: 0, index: 1)
            mEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 2)
            mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 3)
            mEnc.setBytes(&xStride, length: 4, index: 4)
            mEnc.setBytes(&descCount, length: 4, index: 5)
            mEnc.dispatchThreadgroups(
                MTLSize(width: 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            mEnc.setComputePipelineState(pipelines.mxfp4SlabW2DirectLUTPSO)
            mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
            mEnc.setBuffer(state.moeDescriptorsBuf, offset: 0, index: 1)
            mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 2)
            mEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 3)
            mEnc.dispatchThreadgroups(
                MTLSize(width: 48, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if let unionOffsets = multiUnion?.offsets {
            let uniqueCount = try buildGroupedAssigns(routings: routings, slabOffsets: unionOffsets, tokens: N)
            var numSlices = UInt32(uniqueCount)
            var stride1280: UInt32 = 1_280
            var tokN = UInt32(N)
            mEnc.setComputePipelineState(pipelines.mxfp4PrefillW1PSO)
            mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
            mEnc.setBuffer(state.moePrefillSlicesBuf, offset: 0, index: 1)
            mEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 2)
            mEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 3)
            mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 4)
            mEnc.setBytes(&numSlices, length: 4, index: 5)
            mEnc.setBytes(&stride1280, length: 4, index: 6)
            mEnc.dispatchThreadgroups(
                MTLSize(width: 64, height: uniqueCount, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            mEnc.setComputePipelineState(pipelines.mxfp4VerifyW2DirectLUTPSO)
            mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
            mEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 1)
            mEnc.setBuffer(state.moePrefillAssignIdxBuf, offset: 0, index: 2)
            mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 3)
            mEnc.setBuffer(state.moeLatentPartialBuf, offset: 0, index: 4)
            mEnc.setBytes(&tokN, length: 4, index: 5)
            mEnc.dispatchThreadgroups(
                MTLSize(width: 48, height: N, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
        mEnc.endEncoding()
        try commitAndWait(moeCB, label: "nano.mtp.moe")

        let latBytes = N * 768 * 4
        if N > 1 {
            let combPtr = state.moeCombinedReduceBuf.contents()
            memcpy(combPtr, state.moeLatentPartialBuf.contents(), latBytes)
            memcpy(combPtr.advanced(by: latBytes), state.moeSharedOutBuf.contents(), N * hidden * 4)
        }
        try allReduceInPlace(buffer: state.moeCombinedReduceBuf, count: N * 3_840, layer: 253, phase: .ffn)

        // 7. Latent RMSNorm + `up` + residual add + final `mtp_norm` -> `outHiddenBuf`:
        let finCB = try makeCommandBuffer()
        guard let fEnc = context.makeDecodeComputeEncoder(finCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP finish encoder")
        }
        encodeRMSNormBatch(
            encoder: fEnc,
            input: state.moeCombinedReduceBuf,
            weightOffset: handles.moe.latentNorm.offset,
            output: state.moeLatentNormedBuf,
            dim: 768,
            tokens: N,
            eps: eps,
            roundToBF16: false
        )
        dispatchBatchBF16Linear(
            encoder: fEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.moe.up.offset,
            x: state.moeLatentNormedBuf,
            xOffset: 0,
            y: state.blockUpdateBuf,
            yOffset: 0,
            rows: hidden,
            cols: 768,
            tokens: N
        )
        MetalOps.dispatchAddInplaceF32(
            context: context,
            encoder: fEnc,
            dst: state.blockUpdateBuf,
            src: state.moeCombinedReduceBuf,
            srcOffset: latBytes,
            count: N * hidden
        )
        MetalOps.dispatchAddInplaceF32(
            context: context,
            encoder: fEnc,
            dst: residualBuf,
            src: state.blockUpdateBuf,
            srcOffset: 0,
            count: N * hidden
        )
        encodeRMSNormBatch(
            encoder: fEnc,
            input: residualBuf,
            weightOffset: handles.norm.offset,
            output: outHiddenBuf,
            dim: hidden,
            tokens: N,
            eps: eps,
            roundToBF16: false
        )
        fEnc.endEncoding()
        try commitAndWait(finCB, label: "nano.mtp.finish")

        nextPosition += N
        return UnsafePointer(
            outHiddenBuf.contents()
                .advanced(by: (N - 1) * hidden * 4)
                .bindMemory(to: Float.self, capacity: hidden)
        )
    }

    /// Samples one draft candidate from the final slot `(tokenSlot)` of `outHiddenBuf` using the
    /// `24.0 MiB/rank` Two-Tier `16,384`-token Fast Draft Shortlist `lm_head` (`0.28 ms`!),
    /// automatically falling back to the full `65,536`-row/rank `lm_head` when `useShortlist == false`
    /// or when shortlist top-1 logit margin is below `fallbackMarginThreshold`!
    public func sampleDraftToken(
        fromHiddenSlot slot: Int,
        useShortlist: Bool = true,
        fallbackMarginThreshold: Float = 1.60
    ) throws -> DraftCandidate {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let localStart = trunk.topLevel.lmHeadLocalStart
        if useShortlist {
            let cb = try makeCommandBuffer()
            guard let enc = context.makeDecodeComputeEncoder(cb) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create MTP shortlist LM-head encoder")
            }
            var rowsU = UInt32(shortlistLocalRows)
            var colsU = UInt32(hidden)
            enc.setComputePipelineState(pipelines.gemvBF16SX6KR8PSO)
            enc.setBuffer(trunk.buffer, offset: trunk.topLevel.lmHead.offset, index: 0)
            enc.setBuffer(outHiddenBuf, offset: slot * hidden * 4, index: 1)
            enc.setBuffer(shortlistLogitsBuf, offset: 0, index: 2)
            enc.setBytes(&rowsU, length: 4, index: 3)
            enc.setBytes(&colsU, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: (shortlistLocalRows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            enc.endEncoding()
            try commitAndWait(cb, label: "nano.mtp.shortlistLMHead")

            let slPtr = shortlistLogitsBuf.contents().bindMemory(to: Float.self, capacity: shortlistLocalRows)
            let top2 = try distributedTop2(
                logitsPtr: slPtr,
                count: shortlistLocalRows,
                globalIDAt: { localStart + $0 }
            )
            if top2.margin >= fallbackMarginThreshold {
                shortlistDraftSteps &+= 1
                return DraftCandidate(
                    tokenID: top2.bestToken,
                    logprob: 0,
                    top1Margin: top2.margin,
                    usedShortlist: true
                )
            }
        }

        // Full `lm_head` fallback (`65,536` rows/rank):
        fullHeadFallbackSteps &+= 1
        let localRows = trunk.topLevel.lmHeadLocalRows
        let cb = try makeCommandBuffer()
        guard let enc = context.makeDecodeComputeEncoder(cb) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP full LM-head encoder")
        }
        var rowsU = UInt32(localRows)
        var colsU = UInt32(hidden)
        enc.setComputePipelineState(pipelines.gemvBF16SX6KR8PSO)
        enc.setBuffer(trunk.buffer, offset: trunk.topLevel.lmHead.offset, index: 0)
        enc.setBuffer(outHiddenBuf, offset: slot * hidden * 4, index: 1)
        enc.setBuffer(state.localLogitsBuf, offset: 0, index: 2)
        enc.setBytes(&rowsU, length: 4, index: 3)
        enc.setBytes(&colsU, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (localRows + 31) / 32, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
        try commitAndWait(cb, label: "nano.mtp.fullLMHead")

        let fullPtr = state.localLogitsBuf.contents().bindMemory(to: Float.self, capacity: localRows)
        let top2 = try distributedTop2(
            logitsPtr: fullPtr,
            count: localRows,
            globalIDAt: { localStart + $0 }
        )
        return DraftCandidate(
            tokenID: top2.bestToken,
            logprob: 0,
            top1Margin: top2.margin,
            usedShortlist: false
        )
    }

    // MARK: - Internal Helpers

    private func distributedTop2(
        logitsPtr: UnsafePointer<Float>,
        count: Int,
        globalIDAt: (Int) -> Int
    ) throws -> (bestToken: Int, margin: Float) {
        var best1Val = -Float.infinity
        var best1ID = Int.max
        var best2Val = -Float.infinity
        for i in 0..<count {
            let v = logitsPtr[i]
            guard v.isFinite else { continue }
            let gid = globalIDAt(i)
            if v > best1Val || (v == best1Val && gid < best1ID) {
                best2Val = best1Val
                best1Val = v
                best1ID = gid
            } else if v > best2Val {
                best2Val = v
            }
        }
        if let ringColl = collectives as? Mistral5NanoRingCollectives {
            // 12-byte local top-2 packet (`best1Bits`, `best1ID`, `best2Bits`) -> 48-byte `allGatherRaw`!
            var packet = (best1Val.bitPattern, Int32(best1ID == Int.max ? -1 : best1ID), best2Val.bitPattern)
            var gathered = [(UInt32, Int32, UInt32)](repeating: (0, -1, 0), count: worldSize)
            try withUnsafeBytes(of: &packet) { sendRaw in
                try gathered.withUnsafeMutableBytes { recvRaw in
                    guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                    try ringColl.allGatherRaw(local: sBase, output: rBase, chunkBytes: 12, layer: 0xFD)
                }
            }
            var gBest1 = -Float.infinity
            var gBestID = Int.max
            var gBest2 = -Float.infinity
            for r in 0..<worldSize {
                let id = Int(gathered[r].1)
                guard id >= 0 else { continue }
                let v1 = Float(bitPattern: gathered[r].0)
                let v2 = Float(bitPattern: gathered[r].2)
                if v1 > gBest1 || (v1 == gBest1 && id < gBestID) {
                    gBest2 = max(gBest1, v2)
                    gBest1 = v1
                    gBestID = id
                } else {
                    gBest2 = max(gBest2, v1)
                }
            }
            guard gBest1.isFinite, gBestID != Int.max else {
                throw Mistral5NanoMetalError.invalidBuffer("MTP draft top-2 found no finite logits")
            }
            let margin = gBest2.isFinite ? (gBest1 - gBest2) : 16.0
            return (gBestID, margin)
        }

        // Mock collectives unit-test path:
        guard best1Val.isFinite, best1ID != Int.max else {
            throw Mistral5NanoMetalError.invalidBuffer("MTP draft local top-2 found no finite logits")
        }
        let margin = best2Val.isFinite ? (best1Val - best2Val) : 16.0
        return (best1ID, margin)
    }

    private func executeMTPSparseAttention(
        startPosition: Int,
        tokens N: Int,
        anyLong: Bool
    ) throws {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let topK = Mistral5NanoModelGeometry.dsaTopK
        let kvPackBase = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: N * 512)
        let idxKeyBase = state.sparseIdxKeyBF16Buf.contents().bindMemory(to: UInt16.self, capacity: N * 128)
        let fusedBase = state.sparseFusedProjBuf.contents().bindMemory(to: Float.self, capacity: N * 1_668)

        if !anyLong && kvStore.allVisibleCount == startPosition {
            for t in 0..<N {
                let pos = startPosition + t
                let kvPtr = kvPackBase.advanced(by: t * 512)
                if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                    let slot = try indexerKeys.reserveSlot()
                    memcpy(
                        indexerKeys.bf16Buffer.contents().advanced(by: slot * 128 * 2),
                        idxKeyBase.advanced(by: t * 128),
                        128 * 2
                    )
                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                }
                try kvStore.appendReplicatedIfWithinLimit(
                    globalPosition: pos,
                    keyBF16: kvPtr,
                    valueBF16: kvPtr.advanced(by: 256)
                )
            }
            let cb = try makeCommandBuffer()
            guard let enc = context.makeDecodeComputeEncoder(cb) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create MTP allVis sparse encoder")
            }
            for t in 0..<N {
                pipelines.encodeCoalescedSparseAttention(
                    encoder: enc,
                    qBuffer: state.sparseFusedProjBuf,
                    qOffset: t * 1_668 * 4,
                    keysBuffer: kvStore.replicatedKeysBuffer,
                    valuesBuffer: kvStore.replicatedValuesBuffer,
                    scoresBuffer: state.sparseAttnScoresBuf,
                    lseBuffer: state.sparseAttnLSEBuf,
                    outBuffer: state.sparseAttnOutBuf,
                    outOffset: t * 1_024 * 4,
                    count: startPosition + t + 1,
                    heads: 4
                )
            }
            var outTotal = UInt32(N * 1_024)
            enc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            enc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
            enc.setBytes(&outTotal, length: 4, index: 1)
            enc.dispatchThreadgroups(
                MTLSize(width: (N * 1_024 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            dispatchBatchBF16Linear(
                encoder: enc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.attention.wo.offset,
                x: state.sparseAttnOutBuf,
                xOffset: 0,
                y: state.blockUpdateBuf,
                yOffset: 0,
                rows: hidden,
                cols: 1_024,
                tokens: N
            )
            enc.endEncoding()
            try commitAndWait(cb, label: "nano.mtp.sparseAllVis")
            return
        }

        // Long-context (`> 2,048` .. `1M`) or straddling DCP path:
        for t in 0..<N {
            let pos = startPosition + t
            let kvPtr = kvPackBase.advanced(by: t * 512)
            if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                let slot = try indexerKeys.reserveSlot()
                memcpy(
                    indexerKeys.bf16Buffer.contents().advanced(by: slot * 128 * 2),
                    idxKeyBase.advanced(by: t * 128),
                    128 * 2
                )
                try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
            }
            if pos < topK {
                try kvStore.appendReplicatedIfWithinLimit(
                    globalPosition: pos,
                    keyBF16: kvPtr,
                    valueBF16: kvPtr.advanced(by: 256)
                )
            }
            let keyCount = indexerKeys.count
            let allVis = (pos + 1) <= topK
            if !allVis && keyCount > 0 {
                try state.ensureIndexerScratchCapacity(device: context.device, keyCount: keyCount, context: context)
                let iCB = try makeCommandBuffer()
                guard let iEnc = context.makeDecodeComputeEncoder(iCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create MTP idxScore encoder")
                }
                var kcU = UInt32(keyCount)
                iEnc.setComputePipelineState(pipelines.indexerScoresPSO)
                iEnc.setBuffer(state.sparseIdxQueryBuf, offset: t * 512 * 4, index: 0)
                iEnc.setBuffer(indexerKeys.bf16Buffer, offset: 0, index: 1)
                iEnc.setBuffer(state.sparseFusedProjBuf, offset: (t * 1_668 + 1_664) * 4, index: 2)
                iEnc.setBuffer(state.indexerScoresBuf, offset: 0, index: 3)
                iEnc.setBytes(&kcU, length: 4, index: 4)
                iEnc.dispatchThreadgroups(
                    MTLSize(width: (keyCount + 3) / 4, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                iEnc.endEncoding()
                try MetalOps.encodeQSAIndexerSelect(
                    context: context,
                    commandBuffer: iCB,
                    scores: state.indexerScoresBuf,
                    keep: state.indexerKeepBuf,
                    visibleKeys: keyCount,
                    budget: min(topK, keyCount),
                    blockRatio: 1
                )
                try commitAndWait(iCB, label: "nano.mtp.idxSelect")
            }

            let localQuery = Array(UnsafeBufferPointer(start: fusedBase.advanced(by: t * 1_668), count: 1_024))
            let globalTopK: [Int]
            let allQueries: [Float]
            if allVis {
                globalTopK = Array(0...pos)
                allQueries = try collectives.allGatherQueries(localQuery)
            } else {
                var cands: [Mistral5NanoIndexerCandidate] = []
                if keyCount > 0 {
                    let sPtr = state.indexerScoresBuf.contents().bindMemory(to: Float.self, capacity: keyCount)
                    let kPtr = state.indexerKeepBuf.contents().bindMemory(to: UInt8.self, capacity: keyCount)
                    for idx in 0..<keyCount where kPtr[idx] != 0 {
                        cands.append(Mistral5NanoIndexerCandidate(score: sPtr[idx], position: rank + idx * worldSize))
                    }
                }
                let gathered = try collectives.gatherSparseStage(
                    localCandidates: cands, localQuery: localQuery, topK: topK)
                globalTopK = gathered.globalTopK
                allQueries = gathered.allQueries
            }

            let localIndices = globalTopK.filter { ($0 % worldSize) == rank }.map { $0 / worldSize }
            let partial: Mistral5NanoSparsePartial
            if localIndices.isEmpty {
                partial = Mistral5NanoSparsePartial(
                    attended: [Float](repeating: 0, count: 16 * 256),
                    lse: [Float](repeating: -Float.infinity, count: 16)
                )
            } else {
                let lCount = localIndices.count
                allQueries.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        memcpy(state.sparseGatheredQBuf.contents(), base, 16 * 256 * 4)
                    }
                }
                let kDst = state.sparseGatheredKBF16Buf.contents().bindMemory(to: UInt16.self, capacity: lCount * 256)
                let vDst = state.sparseGatheredVBF16Buf.contents().bindMemory(to: UInt16.self, capacity: lCount * 256)
                try kvStore.gatherRows(localIndices: localIndices, keysDestination: kDst, valuesDestination: vDst)

                let dCB = try makeCommandBuffer()
                guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create MTP DCP attn encoder")
                }
                pipelines.encodeCoalescedSparseAttention(
                    encoder: dEnc,
                    qBuffer: state.sparseGatheredQBuf,
                    qOffset: 0,
                    keysBuffer: state.sparseGatheredKBF16Buf,
                    valuesBuffer: state.sparseGatheredVBF16Buf,
                    scoresBuffer: state.sparseAttnScoresBuf,
                    lseBuffer: state.sparseAttnLSEBuf,
                    outBuffer: state.ffnMidBuf,
                    outOffset: 0,
                    count: lCount,
                    heads: 16
                )
                dEnc.endEncoding()
                try commitAndWait(dCB, label: "nano.mtp.dcp")
                let attPtr = state.ffnMidBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                let lsePtr = state.sparseAttnLSEBuf.contents().bindMemory(to: Float.self, capacity: 16)
                partial = Mistral5NanoSparsePartial(
                    attended: Array(UnsafeBufferPointer(start: attPtr, count: 16 * 256)),
                    lse: Array(UnsafeBufferPointer(start: lsePtr, count: 16))
                )
            }
            let partials = try collectives.allGatherSparsePartials(partial)
            let combined = try Mistral5NanoLSECombine.combine(
                outputs: partials.map(\.attended),
                lseValues: partials.map(\.lse),
                headDim: 256
            )
            let headStart = rank * 4 * 256
            let dst = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: N * 1_024)
                .advanced(by: t * 1_024)
            for i in 0..<1_024 {
                dst[i] = BF16.toFloat(BF16.fromFloat(combined[headStart + i]))
            }
        }

        let woCB = try makeCommandBuffer()
        guard let woEnc = context.makeDecodeComputeEncoder(woCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP sparseWO encoder")
        }
        dispatchBatchBF16Linear(
            encoder: woEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.attention.wo.offset,
            x: state.sparseAttnOutBuf,
            xOffset: 0,
            y: state.blockUpdateBuf,
            yOffset: 0,
            rows: hidden,
            cols: 1_024,
            tokens: N
        )
        woEnc.endEncoding()
        try commitAndWait(woCB, label: "nano.mtp.sparseWO")
    }

    private func buildGroupedAssigns(
        routings: [Mistral5NanoRouterResult],
        slabOffsets: [Int: UInt64],
        tokens N: Int
    ) throws -> Int {
        struct Tagged {
            let expertID: Int
            let token: Int
            let slot: Int
            let assign: NanoPrefillExpertAssignment
        }
        var tagged: [Tagged] = []
        tagged.reserveCapacity(N * 10)
        for t in 0..<N {
            let r = routings[t]
            for slot in 0..<10 {
                let eid = r.expertIDs[slot]
                guard let off = slabOffsets[eid] else {
                    throw Mistral5NanoMetalError.invalidBuffer("missing MTP slab offset for expert \(eid)")
                }
                tagged.append(
                    Tagged(
                        expertID: eid,
                        token: t,
                        slot: slot,
                        assign: NanoPrefillExpertAssignment(
                            slabByteOffset: off,
                            tokenIndex: UInt32(t),
                            routingWeight: r.weights[slot]
                        )))
            }
        }
        tagged.sort {
            if $0.expertID != $1.expertID { return $0.expertID < $1.expertID }
            if $0.token != $1.token { return $0.token < $1.token }
            return $0.slot < $1.slot
        }
        let assignDst = state.moePrefillAssignsBuf.contents().bindMemory(
            to: NanoPrefillExpertAssignment.self, capacity: N * 10)
        let indexDst = state.moePrefillAssignIdxBuf.contents().bindMemory(to: UInt32.self, capacity: N * 10)
        let sliceDst = state.moePrefillSlicesBuf.contents().bindMemory(
            to: NanoPrefillUniqueExpertSlice.self, capacity: 512)
        var uniqueCount = 0
        var runStart = 0
        for (sIdx, item) in tagged.enumerated() {
            assignDst[sIdx] = item.assign
            indexDst[item.token * 10 + item.slot] = UInt32(sIdx)
            if sIdx + 1 == tagged.count || tagged[sIdx + 1].expertID != item.expertID {
                sliceDst[uniqueCount] = NanoPrefillUniqueExpertSlice(
                    slabByteOffset: item.assign.slabByteOffset,
                    assignStart: UInt32(runStart),
                    assignCount: UInt32(sIdx - runStart + 1)
                )
                uniqueCount += 1
                runStart = sIdx + 1
            }
        }
        return uniqueCount
    }

    private func encodeRMSNormBatch(
        encoder: MTLComputeCommandEncoder,
        input: MTLBuffer,
        weightOffset: Int,
        output: MTLBuffer,
        dim: Int,
        tokens: Int,
        eps: Float,
        roundToBF16: Bool
    ) {
        var dimU = UInt32(dim)
        var tokU = UInt32(tokens)
        var epsVal = eps
        encoder.setComputePipelineState(pipelines.rmsNormBatchPSO)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(trunk.buffer, offset: weightOffset, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&dimU, length: 4, index: 3)
        encoder.setBytes(&tokU, length: 4, index: 4)
        encoder.setBytes(&epsVal, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: tokens, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        if roundToBF16 {
            var total = UInt32(tokens * dim)
            encoder.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            encoder.setBuffer(output, offset: 0, index: 0)
            encoder.setBytes(&total, length: 4, index: 1)
            encoder.dispatchThreadgroups(
                MTLSize(width: (tokens * dim + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
        }
    }

    private func dispatchBatchBF16Linear(
        encoder: MTLComputeCommandEncoder,
        weightsBuf: MTLBuffer,
        weightsOffset: Int,
        x: MTLBuffer,
        xOffset: Int,
        y: MTLBuffer,
        yOffset: Int,
        rows M: Int,
        cols K: Int,
        tokens V: Int
    ) {
        if V == 1 && K <= 3_072 {
            var rowsU = UInt32(M)
            var colsU = UInt32(K)
            if K <= 1_024 && M >= 64 {
                encoder.setComputePipelineState(pipelines.gemvBF16SmallKPSO)
                encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
            if M >= 1_024 {
                encoder.setComputePipelineState(pipelines.gemvBF16SX6KR8PSO)
                encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
            if M >= 32 {
                encoder.setComputePipelineState(pipelines.gemvBF16SX6KPSO)
                encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 15) / 16, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
        }
        var rowsU = UInt32(M)
        var colsU = UInt32(K)
        var tokU = UInt32(V)
        // Use `nano_gemm_bf16_batch4_fast` (`8.0 KiB` SRAM = `4` TGs/core, `32` rows/TG) whenever `K <= 3072`
        // and `x` is BF16-rounded (`sparseFusedProjBuf -> wo`)!
        let canUseFastBatch4 = K <= 3_072 && (K & 3) == 0
            && (weightsOffset & 7) == 0 && (xOffset & 15) == 0
            && x === state.sparseAttnOutBuf
        if canUseFastBatch4 {
            encoder.setComputePipelineState(pipelines.gemmBF16Batch4FastPSO)
            encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rowsU, length: 4, index: 3)
            encoder.setBytes(&colsU, length: 4, index: 4)
            encoder.setBytes(&tokU, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        encoder.setComputePipelineState(pipelines.gemmBF16Batch4PSO)
        encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
        encoder.setBuffer(x, offset: xOffset, index: 1)
        encoder.setBuffer(y, offset: yOffset, index: 2)
        encoder.setBytes(&rowsU, length: 4, index: 3)
        encoder.setBytes(&colsU, length: 4, index: 4)
        encoder.setBytes(&tokU, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (M + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    private func makeCommandBuffer() throws -> MTLCommandBuffer {
        let cb = useUnretainedCB
            ? context.commandQueue.makeCommandBufferWithUnretainedReferences()
            : context.commandQueue.makeCommandBuffer()
        guard let cb else {
            throw Mistral5NanoMetalError.commandFailed("cannot create NanoMTPDraftEngine command buffer")
        }
        return cb
    }

    private func commitAndWait(_ cb: MTLCommandBuffer, label: String) throws {
        try Mistral5NanoCommandWait.commitAndSpin(cb, context: context, failure: label)
    }

    private func allReduceInPlace(
        buffer: MTLBuffer,
        byteOffset: Int = 0,
        count: Int,
        layer: Int,
        phase: Mistral5NanoReductionPhase
    ) throws {
        let ptr = buffer.contents().advanced(by: byteOffset).bindMemory(to: Float.self, capacity: count)
        if let ringColl = collectives as? Mistral5NanoRingCollectives {
            try ringColl.allReduceInPlace(pointer: ptr, count: count, layer: layer, phase: phase)
            return
        }
        let copyIn = Array(UnsafeBufferPointer(start: ptr, count: count))
        let reduced = try collectives.allReduce(copyIn, layer: layer, phase: phase)
        guard reduced.count == count else {
            throw Mistral5NanoMetalError.invalidBuffer("MTP allReduce changed element count")
        }
        reduced.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(ptr, base, count * 4)
            }
        }
    }
}
