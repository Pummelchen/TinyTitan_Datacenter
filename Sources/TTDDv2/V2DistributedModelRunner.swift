import Core
import Darwin
import Foundation
import Metal
import MetalBackendV2
import Package
import Synchronization
import TB4Net
import Transport

/// Auxiliary Metal compute pipelines for `V2DistributedModelRunner` compiled inside `TTDDv2`
/// without touching `Sources/MetalBackendV2/*Shaders.swift` (protected files) and without
/// allocating any `MTLBuffer` outside the sealed 4-buffer `V2MemoryArena`.
internal final class V2RunnerAuxPipelines: @unchecked Sendable {
    let initWideStreamsPSO: MTLComputePipelineState
    let bf16LinearPSO: MTLComputePipelineState
    let copyBF16RegionPSO: MTLComputePipelineState
    let quantizeQ8KVRowBatchPSO: MTLComputePipelineState
    let commitSpineGDPHistoryPSO: MTLComputePipelineState
    let finalNormReadoutPSO: MTLComputePipelineState

    private static let mslSource: String = """
    // 1. Initialize 3-stream NemoChonk wide residual state (`streams[m, s, col] = emb[m, col]` for s in 0..2)
    kernel void v2_aux_init_wide_streams_bf16(
        device const ushort* embBF16    [[buffer(0)]], // [M, 3072]
        device ushort*       streamsOut [[buffer(1)]], // [M, 3, 3072]
        constant uint&       batchM     [[buffer(2)]],
        uint2 gid [[thread_position_in_grid]]
    ) {
        const uint col = gid.x;
        const uint m   = gid.y;
        if (col >= 3072u || m >= batchM) return;
        const ushort v = embBF16[ulong(m) * 3072ul + ulong(col)];
        const ulong base = ulong(m) * 3ul * 3072ul;
        streamsOut[base + 0ul * 3072ul + ulong(col)] = v;
        streamsOut[base + 1ul * 3072ul + ulong(col)] = v;
        streamsOut[base + 2ul * 3072ul + ulong(col)] = v;
    }

    // 2. Small verbatim BF16 linear projection (`w_decay [6, 3072]`, `w_beta [18, 3072]`, `weights_proj [4, 3072]`)
    struct V2AuxBF16LinearParams {
        uint rows;
        uint cols;
        uint batchM;
    };

    kernel void v2_aux_bf16_linear(
        device const ushort*            weightsBF16 [[buffer(0)]], // [rows, cols]
        device const ushort*            xBF16       [[buffer(1)]], // [batchM, cols]
        device ushort*                  yBF16       [[buffer(2)]], // [batchM, rows]
        constant V2AuxBF16LinearParams& p           [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]], // x = row, y = m
        uint  lane [[thread_index_in_threadgroup]]   // 0..31
    ) {
        const uint row = tgid.x;
        const uint m   = tgid.y;
        if (row >= p.rows || m >= p.batchM || lane >= 32u) return;

        device const ushort* wRow = weightsBF16 + ulong(row) * ulong(p.cols);
        device const ushort* xRow = xBF16 + ulong(m) * ulong(p.cols);
        float acc = 0.0f;
        for (uint c = lane * 4u; c + 4u <= p.cols; c += 128u) {
            const float4 w4 = v2_bf16x4_to_f32(*(device const ulong*)(wRow + c));
            const float4 x4 = v2_bf16x4_to_f32(*(device const ulong*)(xRow + c));
            acc = fma(w4.x, x4.x, acc);
            acc = fma(w4.y, x4.y, acc);
            acc = fma(w4.z, x4.z, acc);
            acc = fma(w4.w, x4.w, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            yBF16[ulong(m) * ulong(p.rows) + ulong(row)] = v2_f32_to_bf16_rne(acc);
        }
    }

    // 3. Fast BF16 region copy inside `scratchRingBuffer`
    kernel void v2_aux_copy_bf16(
        device const ushort* src   [[buffer(0)]],
        device ushort*       dst   [[buffer(1)]],
        constant uint&       count [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid < count) {
            dst[gid] = src[gid];
        }
    }

    // 4. Quantize `[S, V=1, 256]` `K` and `V` BF16 rows directly into `tier1KVPool` (`544 B/row` = `4 * 68 B` K + `4 * 68 B` V)
    struct V2AuxKVAppendParams {
        uint sessionsS;
        uint sparseOrdinal;
    };

    kernel void v2_aux_quantize_q8_kv_rows(
        device const ushort*          kBF16       [[buffer(0)]], // [S, 256]
        device const ushort*          vBF16       [[buffer(1)]], // [S, 256]
        device const uint*            dstPhysRows [[buffer(2)]], // [S] physical row index in tier1KVPool (0xFFFFFFFF = skip)
        device uchar*                 tier1KVPool [[buffer(3)]], // stateAndKVBuffer + tier1KVPoolOffset
        constant V2AuxKVAppendParams& p           [[buffer(4)]],
        uint2 tgid [[threadgroup_position_in_grid]], // x = groupCombo in 0..7 (0..3 K, 4..7 V), y = s in 0..<S
        uint  lane [[thread_index_in_threadgroup]]   // 0..31 (2 elems/lane = 64 elems)
    ) {
        const uint gCombo = tgid.x;
        const uint s      = tgid.y;
        if (gCombo >= 8u || s >= p.sessionsS || lane >= 32u) return;
        const uint physRow = dstPhysRows[s];
        if (physRow == 0xFFFFFFFFu) return;

        const bool isV = (gCombo >= 4u);
        const uint g   = gCombo & 3u;
        device const ushort* srcVec = (isV ? vBF16 : kBF16) + ulong(s) * 256ul + ulong(g) * 64ul;
        const float a = v2_bf16_to_f32(srcVec[lane * 2u + 0u]);
        const float b = v2_bf16_to_f32(srcVec[lane * 2u + 1u]);

        const float lo = simd_min(fmin(a, b));
        const float hi = simd_max(fmax(a, b));
        const ushort biasBits  = v2_f32_to_bf16_rne(lo);
        const float  biasF     = v2_bf16_to_f32(biasBits);
        const ushort scaleBits = (hi > biasF) ? v2_f32_to_bf16_rne((hi - biasF) * (1.0f / 255.0f)) : 0u;
        const float  scaleF    = v2_bf16_to_f32(scaleBits);
        const float  invScale  = (scaleF > 0.0f) ? (1.0f / scaleF) : 0.0f;

        const uchar qa = (scaleF > 0.0f) ? uchar(clamp(rint((a - biasF) * invScale), 0.0f, 255.0f)) : 0u;
        const uchar qb = (scaleF > 0.0f) ? uchar(clamp(rint((b - biasF) * invScale), 0.0f, 255.0f)) : 0u;

        device uchar* dstGrp = tier1KVPool + ulong(physRow) * 544ul + (isV ? 272ul : 0ul) + ulong(g) * 68ul;
        dstGrp[lane * 2u + 0u] = qa;
        dstGrp[lane * 2u + 1u] = qb;
        if (lane == 0u) {
            *(device uint*)(dstGrp + 64u) = uint(scaleBits) | (uint(biasBits) << 16u);
        }
    }

    // 5. Commit root `v = 0` 3-tap `conv1d` history (`4,224` channels = `768 q + 2304 k + 1152 v`) in-place for `K = 0` steps
    struct V2AuxGDPHistCommitParams {
        uint sessionsS;
        uint treeWidthV;
        uint gdpBlockOrdinal;
    };

    kernel void v2_aux_commit_spine_gdp_history(
        device ushort*                        gdpPoolBF16 [[buffer(0)]],
        device const int*                     spineSlots  [[buffer(1)]], // [S]
        device const ushort*                  qRawBF16    [[buffer(2)]], // [S, V, 768]
        device const ushort*                  kRawBF16    [[buffer(3)]], // [S, V, 2304]
        device const ushort*                  vRawBF16    [[buffer(4)]], // [S, V, 1152]
        constant V2AuxGDPHistCommitParams&    p           [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]] // x = chan in 0..<4224, y = s in 0..<S
    ) {
        const uint c = gid.x;
        const uint s = gid.y;
        if (c >= 4224u || s >= p.sessionsS) return;
        const uint slot = uint(spineSlots[s]);
        device ushort* hist = gdpPoolBF16
            + ulong(slot) * (32ul * 61824ul)
            + ulong(p.gdpBlockOrdinal) * 61824ul
            + 49152ul;

        const ushort h1 = hist[1ul * 4224ul + ulong(c)];
        const ushort h2 = hist[2ul * 4224ul + ulong(c)];
        ushort newest = 0u;
        const ulong baseNode = ulong(s) * ulong(p.treeWidthV);
        if (c < 768u) {
            newest = qRawBF16[baseNode * 768ul + ulong(c)];
        } else if (c < 3072u) {
            newest = kRawBF16[baseNode * 2304ul + ulong(c - 768u)];
        } else {
            newest = vRawBF16[baseNode * 1152ul + ulong(c - 3072u)];
        }
        hist[0ul * 4224ul + ulong(c)] = h1;
        hist[1ul * 4224ul + ulong(c)] = h2;
        hist[2ul * 4224ul + ulong(c)] = newest;
    }

    // 6. Final wide readout + RMSNorm (`wide_residual_readout.read_logit` + `norm.weight`) -> `xAttnOffset`
    kernel void v2_aux_bf16_to_f32_row(
        device const ushort* srcBF16 [[buffer(0)]],
        device float*        dstF32  [[buffer(1)]],
        constant uint&       count   [[buffer(2)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid < count) {
            dstF32[gid] = v2_bf16_to_f32(srcBF16[gid]);
        }
    }
    """

    init(device: MTLDevice) throws {
        let lib = try V2ShaderLibrary(device: device, extraSources: [Self.mslSource])
        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.library.makeFunction(name: name) else {
                throw NSError(
                    domain: "V2RunnerAuxPipelines",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "missing auxiliary kernel \(name)"]
                )
            }
            return try device.makeComputePipelineState(function: fn)
        }
        self.initWideStreamsPSO = try makePSO("v2_aux_init_wide_streams_bf16")
        self.bf16LinearPSO = try makePSO("v2_aux_bf16_linear")
        self.copyBF16RegionPSO = try makePSO("v2_aux_copy_bf16")
        self.quantizeQ8KVRowBatchPSO = try makePSO("v2_aux_quantize_q8_kv_rows")
        self.commitSpineGDPHistoryPSO = try makePSO("v2_aux_commit_spine_gdp_history")
        self.finalNormReadoutPSO = try makePSO("v2_aux_bf16_to_f32_row")
    }
}

/// Concrete 4-node `TTDD v2` ("HyperPipe-MoE") Distributed Model Runner (`V2-M3.3`, `V2-M4.4`, `V2-M5.3`).
///
/// Wires the sealed `V2MemoryArena`, `V2TrunkTensorLayout`, `V2S3FIFOExpertCache`, `V2RadixCoWStatePool`,
/// `V2MacroBlockExecutor`, `V2AdaptiveWaveEngine`, `V2PolledRingEngine`, `V2LookaheadStreamer`,
/// `V2SlidingSinkMTPKV`, `V2SequentialPrefill`, and `V2MetricsWriter` into a strict-concurrency Swift 6
/// execution engine with zero post-seal `MTLBuffer` allocations.
public final class V2DistributedModelRunner: @unchecked Sendable, V2QualificationBackend {
    public enum RunnerError: Error, CustomStringConvertible, Sendable {
        case metalUnavailable(String)
        case invalidSession(Int)
        case invalidTokenBatch(String)
        case gpuExecutionFailed(String)
        case ringCollectiveFailed(String)
        case lookaheadFailed(String)

        public var description: String {
            switch self {
            case .metalUnavailable(let msg): return "V2DistributedModelRunner Metal unavailable: \(msg)"
            case .invalidSession(let s): return "V2DistributedModelRunner invalid session \(s)"
            case .invalidTokenBatch(let msg): return "V2DistributedModelRunner invalid batch: \(msg)"
            case .gpuExecutionFailed(let msg): return "V2DistributedModelRunner GPU failure: \(msg)"
            case .ringCollectiveFailed(let msg): return "V2DistributedModelRunner ring failure: \(msg)"
            case .lookaheadFailed(let msg): return "V2DistributedModelRunner lookahead/DMA failure: \(msg)"
            }
        }
    }

    /// Raw-L2 UDP/port discriminator pairs used by `V2PolledRingEngine.open` over `TB4CableDiscovery`.
    public static let defaultRingNextLocalPort: UInt16 = 44_560
    public static let defaultRingPrevLocalPort: UInt16 = 44_561

    public let rank: Int
    public let device: MTLDevice
    public let queueA: MTLCommandQueue
    public let queueB: MTLCommandQueue
    public let ringEventA: MTLSharedEvent
    public let slotEventA: MTLSharedEvent
    public let ringEventB: MTLSharedEvent
    public let slotEventB: MTLSharedEvent

    public let artifacts: V2LoadedNodeArtifacts
    public let statePool: V2RadixCoWStatePool
    public let mtpKV: V2SlidingSinkMTPKV
    public let ringEngine: V2PolledRingEngine
    public let adaptiveEngine: V2AdaptiveWaveEngine
    public let lookaheadStreamer: V2LookaheadStreamer
    public let metricsWriter: V2MetricsWriter?

    private let auxPipelines: V2RunnerAuxPipelines
    private let wave0Scratch = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 0)
    private let wave1Scratch = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 1)

    private let stepLock = NSLock()
    private var ringSeqA: UInt64 = 1
    private var slotSeqA: UInt64 = 1
    private var ringSeqB: UInt64 = 1
    private var slotSeqB: UInt64 = 1
    private var collectiveSeq: UInt32 = 1_000_000
    private var stepEpoch: UInt64 = 1
    private let baselineSwapSnapshot: V2SwapSnapshot

    /// Opens the production fail-closed Thunderbolt raw-L2 `V2PolledRingEngine` for `rank`.
    public static func openProductionTB4Ring(
        rank: Rank,
        discoveryTimeoutMs: UInt32 = TB4CableDiscovery.defaultTimeoutMilliseconds
    ) throws -> V2PolledRingEngine {
        let links = try TB4CableDiscovery.discover(rank: rank, timeoutMilliseconds: discoveryTimeoutMs)
        let pair = try TB4CableDiscovery.nextAndPreviousLinks(rank: rank, links: links)
        let nextEndpoint = V2RawL2Endpoint(
            interface: pair.next.interfaceName,
            localMAC: pair.next.localMAC,
            peerMAC: pair.next.peerMAC,
            localPort: defaultRingNextLocalPort,
            peerPort: defaultRingPrevLocalPort
        )
        let prevEndpoint = V2RawL2Endpoint(
            interface: pair.previous.interfaceName,
            localMAC: pair.previous.localMAC,
            peerMAC: pair.previous.peerMAC,
            localPort: defaultRingPrevLocalPort,
            peerPort: defaultRingNextLocalPort
        )
        return try V2PolledRingEngine.open(
            next: nextEndpoint,
            previous: prevEndpoint,
            rank: Int(rank.rawValue)
        )
    }

    public init(
        v2RootDirectory: URL,
        rank: Int,
        geometry: Mistral5NanoModelGeometry? = nil,
        ringEngine: V2PolledRingEngine? = nil,
        metricsDirectory: URL? = nil,
        loaderOptions: V2ArtifactLoader.Options = V2ArtifactLoader.Options()
    ) throws {
        guard (0...3).contains(rank), let rankEnum = Rank(rawValue: UInt8(rank)) else {
            throw V2ArtifactLoader.LoaderError.invalidRank(rank)
        }
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw RunnerError.metalUnavailable("MTLCreateSystemDefaultDevice() returned nil")
        }
        guard let qA = dev.makeCommandQueue(),
              let qB = dev.makeCommandQueue(),
              let rEvA = dev.makeSharedEvent(),
              let sEvA = dev.makeSharedEvent(),
              let rEvB = dev.makeSharedEvent(),
              let sEvB = dev.makeSharedEvent()
        else {
            throw RunnerError.metalUnavailable("cannot create command queues or MTLSharedEvents")
        }
        qA.label = "ttdd.v2.queue.waveA"
        qB.label = "ttdd.v2.queue.waveB"

        let loaded = try V2ArtifactLoader.loadNode(
            device: dev,
            commandQueue: qA,
            v2RootDirectory: v2RootDirectory,
            rank: rank,
            geometry: geometry,
            options: loaderOptions
        )
        qB.addResidencySet(loaded.arena.residencySet)

        let resolvedRing: V2PolledRingEngine
        if let ringEngine {
            resolvedRing = ringEngine
        } else {
            resolvedRing = try Self.openProductionTB4Ring(rank: rankEnum)
        }

        let pool = V2RadixCoWStatePool(arena: loaded.arena)
        let mtpPoolPtr = loaded.arena.stateAndKVBuffer.contents()
            .advanced(by: V2RadixCoWStatePool.mtpKVPoolOffset)
        let mtpKVStore = V2SlidingSinkMTPKV(
            base: mtpPoolPtr,
            byteCount: V2RadixCoWStatePool.mtpKVPoolBytes
        )
        let adaptive = try V2AdaptiveWaveEngine(
            device: dev,
            geometry: geometry,
            arena: loaded.arena,
            rank: rank,
            embeddingFileURL: loaded.embeddingShardURL,
            ring: resolvedRing
        )
        let streamer = try V2LookaheadStreamer(
            moeBlockIndices: loaded.trunkLayout.moeBlockIndices,
            gateLayers: loaded.makeLookaheadGateLayers(),
            cache: loaded.expertCache,
            dma: loaded.nvmeReader,
            dmaWindowSlices: loaded.nvmeReader.bounceWindowSlices
        )
        let aux = try V2RunnerAuxPipelines(device: dev)

        rEvA.signaledValue = 0
        sEvA.signaledValue = 0
        rEvB.signaledValue = 0
        sEvB.signaledValue = 0

        self.rank = rank
        self.device = dev
        self.queueA = qA
        self.queueB = qB
        self.ringEventA = rEvA
        self.slotEventA = sEvA
        self.ringEventB = rEvB
        self.slotEventB = sEvB
        self.artifacts = loaded
        self.statePool = pool
        self.mtpKV = mtpKVStore
        self.ringEngine = resolvedRing
        self.adaptiveEngine = adaptive
        self.lookaheadStreamer = streamer
        self.auxPipelines = aux
        self.baselineSwapSnapshot = V2AdaptiveWaveEngine.swapSnapshot()

        if let metricsDirectory {
            let writer = V2MetricsWriter(rank: rank, directory: metricsDirectory)
            self.metricsWriter = writer
            publishMetrics(activeSessions: 0, waveMode: V2AdaptiveWaveMode.singleWave.rawValue, treeWidthV: 1)
        } else {
            self.metricsWriter = nil
        }
    }

    // MARK: - Session Management

    public func openSession(_ sessionID: Int) throws {
        try statePool.openSession(sessionID)
    }

    public func closeSession(_ sessionID: Int) throws {
        try statePool.closeSession(sessionID)
    }

    // MARK: - Sequential Chunked Prefill (`V2-M5.1`) + `K = 0` Multi-Session Forward Step (`V2-M3.3`)

    /// Prefills `promptTokens` into `sessionID` using `V2SequentialPrefill` (`<= 512`-token chunks,
    /// `<= 32`-token sub-batches inside the sealed `scratchRingBuffer` with `0` dynamic allocations),
    /// yielding to `onDecodeYield` at micro-slice boundaries whenever concurrent decode sessions are active.
    /// Returns the greedy next token sampled from the terminal prompt token.
    public func prefillSession(
        sessionID: Int,
        promptTokens: [Int],
        activeDecodeSessions: @escaping () -> Int = { 0 },
        onDecodeYield: @escaping () throws -> Void = {},
        onBoundary: @escaping () throws -> Void = {},
        isCancelled: @escaping () -> Bool = { false }
    ) throws -> Int {
        guard (0..<V2RadixCoWStatePool.maxSessions).contains(sessionID) else {
            throw RunnerError.invalidSession(sessionID)
        }
        guard !promptTokens.isEmpty else {
            throw RunnerError.invalidTokenBatch("empty promptTokens for session \(sessionID)")
        }

        let plan = try V2SequentialPrefill.makePlan(
            blocks: adaptiveEngine.executor.blocks,
            activeDecodeSessions: activeDecodeSessions(),
            totalTokens: promptTokens.count,
            cachedPrefixTokens: 0
        )

        var lastGreedyToken = 0
        // Execute chunk tokens in causal order while preserving V2SequentialPrefill cancellation/keepalive hooks.
        for chunk in plan.chunks {
            for idx in chunk.tokenRange {
                if isCancelled() {
                    throw V2SequentialPrefill.Error.cancelled
                }
                try onBoundary()
                let sampled = try stepDecodeK0(activeSessions: [(sessionID: sessionID, tokenID: promptTokens[idx])])
                lastGreedyToken = sampled[0]
                if activeDecodeSessions() > 0 && ((idx - chunk.tokenRange.lowerBound + 1) % 8 == 0) {
                    try onDecodeYield()
                }
            }
        }
        return lastGreedyToken
    }

    /// Executes one full 40-block `K = 0` (`V = 1`) forward step across `1...16` active sessions in lockstep
    /// across all 4 TP ranks:
    /// - `S = 1...4`: `1-Wave` single trunk read (`queueA`, `ringEventA`, `slotEventA`).
    /// - `S = 5...16`: `2-Wave` adaptive partition (`queueA` + `queueB`, multiplexed on `P-Core 1` via `pumpDualRingBarriers`).
    /// Appends each session's input token into `V2RadixCoWStatePool`, runs the `10` Macro-CBs (`72` ring barriers +
    /// `28` early `gateReady -> slotsReady` handshakes), and returns the global greedy token ID per active session.
    public func stepDecodeK0(
        activeSessions: [(sessionID: Int, tokenID: Int)]
    ) throws -> [Int] {
        stepLock.lock()
        defer { stepLock.unlock() }

        let S = activeSessions.count
        let partition = try V2AdaptiveWaveEngine.partition(activeSessions: S)
        for item in activeSessions {
            guard (0..<V2RadixCoWStatePool.maxSessions).contains(item.sessionID) else {
                throw RunnerError.invalidSession(item.sessionID)
            }
            guard (0..<V2TekkenDraftHead.vocabularySize).contains(item.tokenID) else {
                throw RunnerError.invalidTokenBatch("tokenID \(item.tokenID) out of range")
            }
        }

        stepEpoch &+= 1
        let currentEpoch = stepEpoch
        let activeGPUEpoch = currentEpoch > 1 ? (currentEpoch &- 1) : 0

        let waveASlice = Array(activeSessions.prefix(partition.waveASessions))
        let waveBSlice = partition.waveBSessions > 0
            ? Array(activeSessions.suffix(partition.waveBSessions))
            : []

        let waveAPrep = try prepareWaveInputs(
            waveScratch: wave0Scratch,
            sessions: waveASlice,
            epoch: currentEpoch,
            activeGPUEpoch: activeGPUEpoch
        )
        let waveBPrep: PreparedWaveContext? = !waveBSlice.isEmpty
            ? try prepareWaveInputs(
                waveScratch: wave1Scratch,
                sessions: waveBSlice,
                epoch: currentEpoch,
                activeGPUEpoch: activeGPUEpoch
            )
            : nil

        ringEventA.signaledValue = ringSeqA &- 1
        slotEventA.signaledValue = slotSeqA &- 1
        let callbacksA = makeWaveCallbacks(
            waveScratch: wave0Scratch,
            context: waveAPrep
        )
        let planA = try adaptiveEngine.executor.encodeForwardPass40Blocks(
            queue: queueA,
            ringEvent: ringEventA,
            slotEvent: slotEventA,
            initialRingSeq: ringSeqA,
            initialSlotSeq: slotSeqA,
            batchM: waveASlice.count,
            commitImmediately: false,
            callbacks: callbacksA
        )
        ringSeqA = planA.nextRingSequence
        slotSeqA = planA.nextSlotSequence

        var planB: V2MacroBlockExecutor.EncodedPassPlan?
        if let waveBPrep {
            ringEventB.signaledValue = ringSeqB &- 1
            slotEventB.signaledValue = slotSeqB &- 1
            let callbacksB = makeWaveCallbacks(
                waveScratch: wave1Scratch,
                context: waveBPrep
            )
            let encodedB = try adaptiveEngine.executor.encodeForwardPass40Blocks(
                queue: queueB,
                ringEvent: ringEventB,
                slotEvent: slotEventB,
                initialRingSeq: ringSeqB,
                initialSlotSeq: slotSeqB,
                batchM: waveBSlice.count,
                commitImmediately: false,
                callbacks: callbacksB
            )
            ringSeqB = encodedB.nextRingSequence
            slotSeqB = encodedB.nextSlotSequence
            planB = encodedB
        }

        // Launch P-Core 2 slot-handshake resolver(s) BEFORE committing the 10 Macro-CBs so early `gateReady`
        // signals are serviced immediately with zero callback latency.
        let slotErrorBox = Mutex<String?>(nil)
        let scratchBaseA = UnsafeSendableMutPtr(
            artifacts.arena.scratchRingBuffer.contents()
        )
        let slotWorkerA = try V2ThreadTopology.spawnDedicatedPCoreWorker(
            name: "ttdd.v2.pcore2.slotA",
            qos: QOS_CLASS_USER_INTERACTIVE,
            affinityTag: 2
        ) { [adaptiveEngine, ringEngine, lookaheadStreamer, wave0Scratch] in
            let batchM = waveASlice.count
            _ = adaptiveEngine.pumpSlotHandshakes(
                plan: planA,
                event: planA.slotEvent,
                ringEngine: ringEngine
            ) { handshake in
                do {
                    let topIDs = scratchBaseA.ptr
                        .advanced(by: wave0Scratch.top10IDsOffset)
                        .assumingMemoryBound(to: UInt16.self)
                    let spine = scratchBaseA.ptr
                        .advanced(by: wave0Scratch.isPrimarySpineOffset)
                        .assumingMemoryBound(to: UInt8.self)
                    let resolved = try lookaheadStreamer.resolveExactSlots(
                        blockIndex: handshake.blockIndex,
                        top10IDs: topIDs,
                        isPrimarySpine: spine,
                        rowCount: batchM,
                        epoch: currentEpoch,
                        activeGPUEpoch: activeGPUEpoch
                    )
                    let dstTable = scratchBaseA.ptr
                        .advanced(by: wave0Scratch.slotTableOffset(moeOrdinal: handshake.moeOrdinal))
                        .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
                    for e in 0..<512 {
                        dstTable[e] = resolved.descriptors[e]
                    }
                    // Opportunistically prefetch 3-MoE-block lookahead cold slices into S3-FIFO
                    let spineHidden = scratchBaseA.ptr
                        .advanced(by: wave0Scratch.xShortcutOffset)
                        .assumingMemoryBound(to: UInt16.self)
                    _ = try? lookaheadStreamer.prefetch(
                        currentBlock: handshake.blockIndex,
                        hiddenSpineBF16: spineHidden,
                        spineRowCount: min(V2LookaheadStreamer.maxSpineRows, batchM),
                        epoch: currentEpoch,
                        activeGPUEpoch: activeGPUEpoch
                    )
                } catch {
                    slotErrorBox.withLock { if $0 == nil { $0 = "\(error)" } }
                }
            }
        }

        var slotWorkerB: V2ThreadTopology.DedicatedWorkerHandle?
        if let encodedB = planB {
            slotWorkerB = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                name: "ttdd.v2.pcore2.slotB",
                qos: QOS_CLASS_USER_INTERACTIVE,
                affinityTag: 4
            ) { [adaptiveEngine, ringEngine, lookaheadStreamer, wave1Scratch] in
                let batchM = waveBSlice.count
                _ = adaptiveEngine.pumpSlotHandshakes(
                    plan: encodedB,
                    event: encodedB.slotEvent,
                    ringEngine: ringEngine
                ) { handshake in
                    do {
                        let topIDs = scratchBaseA.ptr
                            .advanced(by: wave1Scratch.top10IDsOffset)
                            .assumingMemoryBound(to: UInt16.self)
                        let spine = scratchBaseA.ptr
                            .advanced(by: wave1Scratch.isPrimarySpineOffset)
                            .assumingMemoryBound(to: UInt8.self)
                        let resolved = try lookaheadStreamer.resolveExactSlots(
                            blockIndex: handshake.blockIndex,
                            top10IDs: topIDs,
                            isPrimarySpine: spine,
                            rowCount: batchM,
                            epoch: currentEpoch,
                            activeGPUEpoch: activeGPUEpoch
                        )
                        let dstTable = scratchBaseA.ptr
                            .advanced(by: wave1Scratch.slotTableOffset(moeOrdinal: handshake.moeOrdinal))
                            .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
                        for e in 0..<512 {
                            dstTable[e] = resolved.descriptors[e]
                        }
                    } catch {
                        slotErrorBox.withLock { if $0 == nil { $0 = "\(error)" } }
                    }
                }
            }
        }

        // Commit all 10 Macro-CBs per active wave and pump the 72 BF16 AllReduce barriers on P-Core 1!
        for cb in planA.macroCommandBuffers { cb.commit() }
        if let encodedB = planB {
            for cb in encodedB.macroCommandBuffers { cb.commit() }
        }

        let ringPtrA = artifacts.arena.scratchRingBuffer.contents()
            .advanced(by: wave0Scratch.ringBufferOffset)
            .assumingMemoryBound(to: UInt16.self)
        if let encodedB = planB {
            let ringPtrB = artifacts.arena.scratchRingBuffer.contents()
                .advanced(by: wave1Scratch.ringBufferOffset)
                .assumingMemoryBound(to: UInt16.self)
            adaptiveEngine.pumpDualRingBarriers(
                planA: planA,
                eventA: ringEventA,
                planB: encodedB,
                eventB: ringEventB,
                ringEngine: ringEngine,
                bufferA: { _ in ringPtrA },
                bufferB: { _ in ringPtrB }
            )
        } else {
            _ = adaptiveEngine.pumpRingBarriers(
                plan: planA,
                event: ringEventA,
                ringEngine: ringEngine,
                bufferFor: { _ in ringPtrA }
            )
        }

        slotWorkerA.join()
        slotWorkerB?.join()

        if let slotErr = slotErrorBox.withLock({ $0 }) {
            throw RunnerError.lookaheadFailed(slotErr)
        }

        planA.macroCommandBuffers.last?.waitUntilCompleted()
        planB?.macroCommandBuffers.last?.waitUntilCompleted()

        if let failedA = planA.macroCommandBuffers.first(where: { $0.status != .completed }) {
            throw RunnerError.gpuExecutionFailed(
                failedA.error?.localizedDescription ?? "Wave-A Macro-CB status=\(failedA.status.rawValue)"
            )
        }
        if let encodedB = planB,
           let failedB = encodedB.macroCommandBuffers.first(where: { $0.status != .completed })
        {
            throw RunnerError.gpuExecutionFailed(
                failedB.error?.localizedDescription ?? "Wave-B Macro-CB status=\(failedB.status.rawValue)"
            )
        }

        // Release previous Tier-1 KV leases now that GPU Macro-CB #9 completed
        if activeGPUEpoch > 0 {
            try? statePool.releaseTier1Leases(epoch: activeGPUEpoch)
        }

        // Distributed greedy argmax across all 4 ranks (65,536 local logits/rank -> 262,144 global vocab)
        var sampledTokens: [Int] = []
        sampledTokens.reserveCapacity(S)
        try collectGreedyOutputs(waveScratch: wave0Scratch, rowCount: waveASlice.count, into: &sampledTokens)
        if !waveBSlice.isEmpty {
            try collectGreedyOutputs(waveScratch: wave1Scratch, rowCount: waveBSlice.count, into: &sampledTokens)
        }

        publishMetrics(activeSessions: S, waveMode: partition.mode.rawValue, treeWidthV: 1)
        return sampledTokens
    }

    // MARK: - `V2QualificationBackend` Conformance (`V2-M4.4`)

    public func measure(
        cell: V2QualificationCell,
        rank requestedRank: Int
    ) throws -> V2QualificationMeasurement {
        guard requestedRank == rank else {
            throw V2EngineError.invalidMeasurement
        }
        let swapBefore = V2AdaptiveWaveEngine.swapSnapshot()
        for s in 0..<cell.sessions {
            try openSession(s)
        }
        defer {
            for s in 0..<cell.sessions {
                try? closeSession(s)
            }
        }

        var currentTokens = (0..<cell.sessions).map { 1 + ($0 % 64) }
        // Warmup 2 steps before steady-state window
        for _ in 0..<2 {
            let batch = (0..<cell.sessions).map { (sessionID: $0, tokenID: currentTokens[$0]) }
            currentTokens = try stepDecodeK0(activeSessions: batch)
        }

        let t0 = V2Trace.continuousTimeMicroseconds()
        for _ in 0..<cell.generatedTokensPerSession {
            let batch = (0..<cell.sessions).map { (sessionID: $0, tokenID: currentTokens[$0]) }
            currentTokens = try stepDecodeK0(activeSessions: batch)
        }
        let elapsedSec = max(1e-6, V2Trace.elapsedMicroseconds(since: t0) / 1_000_000.0)
        let totalGenerated = cell.sessions * cell.generatedTokensPerSession
        let tokPerSec = Double(totalGenerated) / elapsedSec
        let swapAfter = V2AdaptiveWaveEngine.swapSnapshot()
        let swapDelta = Int(V2AdaptiveWaveEngine.swapoutsDelta(before: swapBefore, after: swapAfter))

        return V2QualificationMeasurement(
            cell: cell,
            rank: rank,
            decodeTokS: tokPerSec,
            pplDeltaPct: nil,
            swapoutsDelta: swapDelta
        )
    }

    // MARK: - Internal Wave Input & Scratch Layout Preparation (Zero Post-Seal Allocations)

    private struct UnsafeSendableMutPtr: @unchecked Sendable {
        let ptr: UnsafeMutableRawPointer
        init(_ ptr: UnsafeMutableRawPointer) { self.ptr = ptr }
    }

    /// Sub-offsets carved cleanly inside each wave's pre-allocated `gdpProjScratchOffset` (`2 MiB`)
    /// and `sparseScratchOffset` (`1 MiB`) inside `scratchRingBuffer`!
    private struct PreparedWaveContext {
        let sessionCount: Int
        let maxSelectedPrefixU: Int
        let splitKChunks: Int

        // Inside `gdpProjScratchOffset` (2,097,152 B):
        let embStagingOffset: Int       // [32, 3072] BF16 = 196,608 B
        let treeSpecsOffset: Int        // [32] TreeNodeSpec (16 B) = 512 B
        let spineSlotsOffset: Int       // [32] Int32 = 128 B
        let qRawOffset: Int             // [32, 768] BF16 = 49,152 B
        let kRawOffset: Int             // [32, 2304] BF16 = 147,456 B
        let vRawOffset: Int             // [32, 1152] BF16 = 73,728 B
        let woGateOffset: Int           // [32, 384] BF16 = 24,576 B
        let decayLogOffset: Int         // [32, 6] BF16 = 384 B
        let betaLogOffset: Int          // [32, 18] BF16 = 1,152 B
        let qConvOffset: Int            // [32, 768] BF16 = 49,152 B
        let kConvOffset: Int            // [32, 2304] BF16 = 147,456 B
        let vConvOffset: Int            // [32, 1152] BF16 = 73,728 B
        let gatedOutOffset: Int         // [32, 384] BF16 = 24,576 B
        let qNormF32Offset: Int         // [32, 6, 128] F32 = 98,304 B
        let kNormF32Offset: Int         // [32, 3, 6, 128] F32 = 294,912 B
        let decayF32Offset: Int         // [32, 3, 6] F32 = 2,304 B
        let betaF32Offset: Int          // [32, 3, 6] F32 = 2,304 B
        let routerBiasStagingOffset: Int // [28, 512] F32 = 57,344 B
        let aLogBF16StagingOffset: Int  // [32, 6] BF16 = 384 B
        let dtBiasBF16StagingOffset: Int // [32, 6] BF16 = 384 B

        // Inside `sparseScratchOffset` (1,048,576 B):
        let sparseQOffset: Int          // [16, 1024] BF16 = 32,768 B
        let sparseKOffset: Int          // [16, 256] BF16 = 8,192 B
        let sparseVOffset: Int          // [16, 256] BF16 = 8,192 B
        let sparseAttnOutOffset: Int    // [16, 1024] BF16 = 32,768 B
        let selectedRowsOffset: Int     // [8 layers, 16 sessions, U] UInt32
        let selectedCountsOffset: Int   // [16] UInt32 = 64 B
        let appendPhysRowsOffset: Int   // [8 layers, 16 sessions] UInt32 = 512 B
        let treeMaskOffset: Int         // [36] UInt8 = 64 B
        let partMaxSumOffset: Int       // [16, 1, 4, 16, 2] F32 = 8,192 B
        let partAccVOffset: Int         // [16, 1, 4, 16, 256] F32 = 1,048,576 -> fits in remaining gdpProjScratch!
    }

    private func computeSubOffsets(waveScratch: V2MacroBlockExecutor.WaveScratchOffsets, maxU: Int) -> PreparedWaveContext {
        var gCur = waveScratch.gdpProjScratchOffset
        func gAlloc(_ bytes: Int, align: Int = 256) -> Int {
            gCur = V2Constants.alignUp(gCur, to: align)
            let out = gCur
            gCur += bytes
            return out
        }
        let embOff      = gAlloc(32 * 3_072 * 2)
        let specsOff    = gAlloc(32 * MemoryLayout<TreeGDPAndSparseMQAShaders.TreeNodeSpec>.stride)
        let spineOff    = gAlloc(32 * 4)
        let qRawOff     = gAlloc(32 * 768 * 2)
        let kRawOff     = gAlloc(32 * 2_304 * 2)
        let vRawOff     = gAlloc(32 * 1_152 * 2)
        let wGateOff    = gAlloc(32 * 384 * 2)
        let dLogOff     = gAlloc(32 * 6 * 2)
        let bLogOff     = gAlloc(32 * 18 * 2)
        let qConvOff    = gAlloc(32 * 768 * 2)
        let kConvOff    = gAlloc(32 * 2_304 * 2)
        let vConvOff    = gAlloc(32 * 1_152 * 2)
        let gOutOff     = gAlloc(32 * 384 * 2)
        let qNormOff    = gAlloc(32 * 6 * 128 * 4)
        let kNormOff    = gAlloc(32 * 3 * 6 * 128 * 4)
        let decF32Off   = gAlloc(32 * 3 * 6 * 4)
        let betF32Off   = gAlloc(32 * 3 * 6 * 4)
        let rBiasOff    = gAlloc(28 * 512 * 4)
        let aLogOff     = gAlloc(32 * 6 * 2)
        let dtBOff      = gAlloc(32 * 6 * 2)
        // `partAccV` for `S <= 16, V = 1, 4 heads, splitK <= 8, 256 floats` = `16 * 4 * 8 * 256 * 4 = 524,288 B`
        let splitK = 8
        let partAccOff  = gAlloc(16 * 4 * splitK * 256 * 4, align: 4_096)
        precondition(
            gCur <= waveScratch.gdpProjScratchOffset + 2 * 1_024 * 1_024,
            "gdpProjScratch sub-allocation overflow (\(gCur - waveScratch.gdpProjScratchOffset) B)"
        )

        var sCur = waveScratch.sparseScratchOffset
        func sAlloc(_ bytes: Int, align: Int = 256) -> Int {
            sCur = V2Constants.alignUp(sCur, to: align)
            let out = sCur
            sCur += bytes
            return out
        }
        let spQOff      = sAlloc(16 * 1_024 * 2)
        let spKOff      = sAlloc(16 * 256 * 2)
        let spVOff      = sAlloc(16 * 256 * 2)
        let spOutOff    = sAlloc(16 * 1_024 * 2)
        let selCntOff   = sAlloc(16 * 4)
        let appPhysOff  = sAlloc(8 * 16 * 4)
        let maskOff     = sAlloc(64)
        let partMSOff   = sAlloc(16 * 4 * 16 * 2 * 4)
        let clampedU    = max(1, min(2_048, maxU))
        let selRowsOff  = sAlloc(8 * 16 * clampedU * 4, align: 1_024)
        precondition(
            sCur <= waveScratch.sparseScratchOffset + 1 * 1_024 * 1_024,
            "sparseScratch sub-allocation overflow (\(sCur - waveScratch.sparseScratchOffset) B)"
        )

        return PreparedWaveContext(
            sessionCount: 0,
            maxSelectedPrefixU: clampedU,
            splitKChunks: splitK,
            embStagingOffset: embOff,
            treeSpecsOffset: specsOff,
            spineSlotsOffset: spineOff,
            qRawOffset: qRawOff,
            kRawOffset: kRawOff,
            vRawOffset: vRawOff,
            woGateOffset: wGateOff,
            decayLogOffset: dLogOff,
            betaLogOffset: bLogOff,
            qConvOffset: qConvOff,
            kConvOffset: kConvOff,
            vConvOffset: vConvOff,
            gatedOutOffset: gOutOff,
            qNormF32Offset: qNormOff,
            kNormF32Offset: kNormOff,
            decayF32Offset: decF32Off,
            betaF32Offset: betF32Off,
            routerBiasStagingOffset: rBiasOff,
            aLogBF16StagingOffset: aLogOff,
            dtBiasBF16StagingOffset: dtBOff,
            sparseQOffset: spQOff,
            sparseKOffset: spKOff,
            sparseVOffset: spVOff,
            sparseAttnOutOffset: spOutOff,
            selectedRowsOffset: selRowsOff,
            selectedCountsOffset: selCntOff,
            appendPhysRowsOffset: appPhysOff,
            treeMaskOffset: maskOff,
            partMaxSumOffset: partMSOff,
            partAccVOffset: partAccOff
        )
    }

    private func prepareWaveInputs(
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        sessions: [(sessionID: Int, tokenID: Int)],
        epoch: UInt64,
        activeGPUEpoch: UInt64
    ) throws -> PreparedWaveContext {
        let S = sessions.count
        // Inspect prefix token lengths BEFORE appending the current step's token
        var prefixViews: [V2RadixCoWStatePool.SessionKVView] = []
        prefixViews.reserveCapacity(S)
        var maxPrefixTokens = 0
        for item in sessions {
            let v = statePool.sessionView(item.sessionID)
            prefixViews.append(v)
            maxPrefixTokens = max(maxPrefixTokens, min(2_048, v.tokenLength))
        }

        let base = computeSubOffsets(waveScratch: waveScratch, maxU: max(1, maxPrefixTokens))
        let ctx = PreparedWaveContext(
            sessionCount: S,
            maxSelectedPrefixU: base.maxSelectedPrefixU,
            splitKChunks: base.splitKChunks,
            embStagingOffset: base.embStagingOffset,
            treeSpecsOffset: base.treeSpecsOffset,
            spineSlotsOffset: base.spineSlotsOffset,
            qRawOffset: base.qRawOffset,
            kRawOffset: base.kRawOffset,
            vRawOffset: base.vRawOffset,
            woGateOffset: base.woGateOffset,
            decayLogOffset: base.decayLogOffset,
            betaLogOffset: base.betaLogOffset,
            qConvOffset: base.qConvOffset,
            kConvOffset: base.kConvOffset,
            vConvOffset: base.vConvOffset,
            gatedOutOffset: base.gatedOutOffset,
            qNormF32Offset: base.qNormF32Offset,
            kNormF32Offset: base.kNormF32Offset,
            decayF32Offset: base.decayF32Offset,
            betaF32Offset: base.betaF32Offset,
            routerBiasStagingOffset: base.routerBiasStagingOffset,
            aLogBF16StagingOffset: base.aLogBF16StagingOffset,
            dtBiasBF16StagingOffset: base.dtBiasBF16StagingOffset,
            sparseQOffset: base.sparseQOffset,
            sparseKOffset: base.sparseKOffset,
            sparseVOffset: base.sparseVOffset,
            sparseAttnOutOffset: base.sparseAttnOutOffset,
            selectedRowsOffset: base.selectedRowsOffset,
            selectedCountsOffset: base.selectedCountsOffset,
            appendPhysRowsOffset: base.appendPhysRowsOffset,
            treeMaskOffset: base.treeMaskOffset,
            partMaxSumOffset: base.partMaxSumOffset,
            partAccVOffset: base.partAccVOffset
        )

        let scratchPtr = artifacts.arena.scratchRingBuffer.contents()
        let trunkPtr = artifacts.arena.trunkBuffer.contents()

        // 1. Resolve BF16 embeddings (`0` ring ops for Top-16K, owner broadcast for `>= 16,384`)
        let embBase = scratchPtr.advanced(by: ctx.embStagingOffset).assumingMemoryBound(to: UInt16.self)
        for (row, item) in sessions.enumerated() {
            collectiveSeq &+= 1
            _ = try adaptiveEngine.resolveEmbeddingBF16(
                tokenID: item.tokenID,
                output: embBase.advanced(by: row * V2Constants.hiddenSize),
                ringSequence: collectiveSeq
            )
        }

        // 2. Populate `isPrimarySpine = 1`, `TreeNodeSpec` (`V = 1` root), `spineSlots`, and `treeMask = [1]`
        let spineFlags = scratchPtr.advanced(by: waveScratch.isPrimarySpineOffset).assumingMemoryBound(to: UInt8.self)
        let specsPtr = scratchPtr.advanced(by: ctx.treeSpecsOffset)
            .assumingMemoryBound(to: TreeGDPAndSparseMQAShaders.TreeNodeSpec.self)
        let spineSlotsPtr = scratchPtr.advanced(by: ctx.spineSlotsOffset).assumingMemoryBound(to: Int32.self)
        for (row, item) in sessions.enumerated() {
            spineFlags[row] = 1
            let slot32 = Int32(item.sessionID)
            spineSlotsPtr[row] = slot32
            specsPtr[row] = TreeGDPAndSparseMQAShaders.TreeNodeSpec(
                parentNode: -1,
                anc1: -1,
                anc2: -2,
                anc3: -3,
                dstGDPSlot: slot32,
                srcGDPSlot: slot32
            )
        }
        let maskPtr = scratchPtr.advanced(by: ctx.treeMaskOffset).assumingMemoryBound(to: UInt8.self)
        maskPtr[0] = 1

        // 3. Stage FP32 router biases (`[28, 512]`) and BF16 `A_log`/`dt_bias` (`[32, 6]`) in `scratchRingBuffer`
        let rBiasDst = scratchPtr.advanced(by: ctx.routerBiasStagingOffset).assumingMemoryBound(to: Float.self)
        for ord in 0..<V2Constants.moeBlockCount {
            memcpy(
                rBiasDst.advanced(by: ord * 512),
                artifacts.routerBiasPointer(moeOrdinal: ord),
                512 * MemoryLayout<Float>.size
            )
        }
        let aLogDst = scratchPtr.advanced(by: ctx.aLogBF16StagingOffset).assumingMemoryBound(to: UInt16.self)
        let dtBDst = scratchPtr.advanced(by: ctx.dtBiasBF16StagingOffset).assumingMemoryBound(to: UInt16.self)
        for blk in artifacts.trunkLayout.blocks {
            if case .gdp(let gdpH) = blk.attention {
                let gOrd = blk.descriptor.gdpOrdinal
                Self.stageSixBF16(from: trunkPtr, slice: gdpH.aLog, into: aLogDst.advanced(by: gOrd * 6))
                Self.stageSixBF16(from: trunkPtr, slice: gdpH.dtBias, into: dtBDst.advanced(by: gOrd * 6))
            }
        }

        // 4. Promote each session's active prefix KV pages into Tier-1 `IOGPU`, append the new token to
        //    `V2RadixCoWStatePool`, and build per-sparse-layer physical row index tables (`selectedRows` + `appendPhysRows`)!
        let maxU = ctx.maxSelectedPrefixU
        let selCountsPtr = scratchPtr.advanced(by: ctx.selectedCountsOffset).assumingMemoryBound(to: UInt32.self)
        let selRowsBase = scratchPtr.advanced(by: ctx.selectedRowsOffset).assumingMemoryBound(to: UInt32.self)
        let appPhysBase = scratchPtr.advanced(by: ctx.appendPhysRowsOffset).assumingMemoryBound(to: UInt32.self)

        for (sIdx, item) in sessions.enumerated() {
            let preView = prefixViews[sIdx]
            let recentPages = Array(preView.logicalPageIDs.suffix(32)) // top-2,048 tokens (32 * 64)
            let preT1Slots = recentPages.isEmpty
                ? []
                : try statePool.ensurePagesInTier1IOGPU(
                    logicalPageIDs: recentPages,
                    epoch: epoch,
                    activeGPUEpoch: activeGPUEpoch
                )

            // Compute exact prefix token offsets within `recentPages`
            let fullPagesBeforeRecent = max(0, preView.logicalPageIDs.count - recentPages.count)
            let tokensInRecent = max(0, preView.tokenLength - fullPagesBeforeRecent * 64)
            let cappedU = min(maxU, tokensInRecent)
            selCountsPtr[sIdx] = UInt32(cappedU)

            for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                let layerRowsDst = selRowsBase.advanced(by: (spOrd * 16 + sIdx) * maxU)
                var written = 0
                for (pLocalIdx, t1PageSlot) in preT1Slots.enumerated() where written < cappedU {
                    let isLast = (pLocalIdx == preT1Slots.count - 1)
                    let remInLast = tokensInRecent - pLocalIdx * 64
                    let fill = isLast ? min(64, max(0, remInLast)) : 64
                    for tokOff in 0..<fill where written < cappedU {
                        let physRow = (t1PageSlot * 64 + tokOff) * V2RadixCoWStatePool.sparseLayerCount + spOrd
                        layerRowsDst[written] = UInt32(physRow)
                        written += 1
                    }
                }
                while written < cappedU {
                    layerRowsDst[written] = 0
                    written += 1
                }
            }

            // Append the new token to `statePool` and map its destination physical Tier-1 KV row across all 8 sparse layers
            let newPosInPage = preView.tokenLength % 64
            try statePool.appendTokens(sessionID: item.sessionID, tokens: [item.tokenID])
            let postView = statePool.sessionView(item.sessionID)
            if let tailLogicalID = postView.logicalPageIDs.last {
                let tailSlots = try statePool.ensurePagesInTier1IOGPU(
                    logicalPageIDs: [tailLogicalID],
                    epoch: epoch,
                    activeGPUEpoch: activeGPUEpoch
                )
                let t1TailSlot = tailSlots[0]
                for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                    let physRow = (t1TailSlot * 64 + newPosInPage) * V2RadixCoWStatePool.sparseLayerCount + spOrd
                    appPhysBase[spOrd * 16 + sIdx] = UInt32(physRow)
                }
            } else {
                for spOrd in 0..<V2RadixCoWStatePool.sparseLayerCount {
                    appPhysBase[spOrd * 16 + sIdx] = 0xFFFF_FFFF
                }
            }
        }

        return ctx
    }

    private static func stageSixBF16(
        from trunkBase: UnsafeRawPointer,
        slice: V2TrunkTensorLayout.RawSlice,
        into dst: UnsafeMutablePointer<UInt16>
    ) {
        let src = trunkBase.advanced(by: slice.offset)
        if slice.format == .bf16 {
            let u16 = src.assumingMemoryBound(to: UInt16.self)
            for i in 0..<6 { dst[i] = u16[i] }
        } else {
            for i in 0..<6 {
                let bits = UInt32(littleEndian: src.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self))
                let lsb = (bits >> 16) & 1
                dst[i] = UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
            }
        }
    }

    // MARK: - Full 40-Block Metal Compute Callbacks (`Q8_G32` + `Tree-GDP` + `Sparse MQA` + `Bimodal Latent-MoE`)

    private func makeWaveCallbacks(
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        context ctx: PreparedWaveContext
    ) -> V2MacroBlockExecutor.BlockComputeCallbacks {
        let trunkBuf = artifacts.arena.trunkBuffer
        let expertsBuf = artifacts.arena.expertArenaBuffer
        let stateKVBuf = artifacts.arena.stateAndKVBuffer
        let scratchBuf = artifacts.arena.scratchRingBuffer
        let layout = artifacts.trunkLayout
        let exec = adaptiveEngine.executor
        let aux = auxPipelines
        let localRank = rank
        let codebooksOffset = layout.codebooksOffsetInTrunk

        func encodeWideRead(
            _ encoder: MTLComputeCommandEncoder,
            handles: V2TrunkTensorLayout.WideReadHandles,
            outputOffset: Int,
            batchM: Int
        ) {
            var tok = UInt32(batchM)
            var eps: Float = 1e-5
            encoder.setComputePipelineState(exec.wideReadPSO)
            encoder.setBuffer(scratchBuf, offset: waveScratch.wideStreamsOffset, index: 0)
            encoder.setBuffer(trunkBuf, offset: handles.readLogit.offset, index: 1)
            encoder.setBuffer(trunkBuf, offset: handles.normWeight.offset, index: 2)
            encoder.setBuffer(scratchBuf, offset: outputOffset, index: 3)
            encoder.setBytes(&tok, length: 4, index: 4)
            encoder.setBytes(&eps, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: batchM, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        }

        func encodeWideWrite(
            _ encoder: MTLComputeCommandEncoder,
            handles: V2TrunkTensorLayout.WideConnectionHandles,
            updateOffset: Int,
            batchM: Int
        ) {
            var tok = UInt32(batchM)
            var maxForget: Float = 0.1
            encoder.setComputePipelineState(exec.wideWriteInPlacePSO)
            encoder.setBuffer(scratchBuf, offset: waveScratch.wideStreamsOffset, index: 0)
            encoder.setBuffer(scratchBuf, offset: updateOffset, index: 1)
            encoder.setBuffer(trunkBuf, offset: handles.writeLogit.offset, index: 2)
            encoder.setBuffer(trunkBuf, offset: handles.retentionLogit.offset, index: 3)
            encoder.setBytes(&tok, length: 4, index: 4)
            encoder.setBytes(&maxForget, length: 4, index: 5)
            let totalElems = batchM * V2Constants.hiddenSize
            encoder.dispatchThreadgroups(
                MTLSize(width: (totalElems + 127) / 128, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        func encodeBF16Linear(
            _ encoder: MTLComputeCommandEncoder,
            weightOffset: Int,
            rows: Int,
            cols: Int,
            xOffset: Int,
            yOffset: Int,
            batchM: Int
        ) {
            struct Params {
                var rows: UInt32
                var cols: UInt32
                var batchM: UInt32
            }
            var p = Params(rows: UInt32(rows), cols: UInt32(cols), batchM: UInt32(batchM))
            encoder.setComputePipelineState(aux.bf16LinearPSO)
            encoder.setBuffer(trunkBuf, offset: weightOffset, index: 0)
            encoder.setBuffer(scratchBuf, offset: xOffset, index: 1)
            encoder.setBuffer(scratchBuf, offset: yOffset, index: 2)
            encoder.setBytes(&p, length: MemoryLayout<Params>.stride, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: rows, height: batchM, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        }

        return V2MacroBlockExecutor.BlockComputeCallbacks(
            encodeAttention: { blk, encoder, batchM in
                let bh = layout.blocks[blk.blockIndex]
                // At Block 0, initialize the 3 wide residual streams from the staged BF16 token embeddings!
                if blk.blockIndex == 0 {
                    var mU32 = UInt32(batchM)
                    encoder.setComputePipelineState(aux.initWideStreamsPSO)
                    encoder.setBuffer(scratchBuf, offset: ctx.embStagingOffset, index: 0)
                    encoder.setBuffer(scratchBuf, offset: waveScratch.wideStreamsOffset, index: 1)
                    encoder.setBytes(&mU32, length: 4, index: 2)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: (V2Constants.hiddenSize + 63) / 64, height: batchM, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                }

                // Deferred post-ring `wideWrite` from the PREVIOUS block (`b - 1`) executes right before block `b`'s `wideRead`
                // ONLY for `.dense` and `.none` blocks (for `.moe` blocks, Sub-step A `encodeMoEShortcutAndGate` already ran first and flushed `prevBH`!).
                if blk.blockIndex > 0 && blk.ffn != .moe {
                    let prevBH = layout.blocks[blk.blockIndex - 1]
                    switch prevBH.descriptor.ffn {
                    case .dense, .moe:
                        if let prevFFNWide = prevBH.ffnWide {
                            encodeWideWrite(encoder, handles: prevFFNWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                        }
                    case .none:
                        encodeWideWrite(encoder, handles: prevBH.attentionWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                    }
                }

                // Attention `wideRead` -> `xAttnOffset`
                encodeWideRead(encoder, handles: bh.attentionWide.read, outputOffset: waveScratch.xAttnOffset, batchM: batchM)

                switch bh.attention {
                case .gdp(let gdpH):
                    let gOrd = blk.gdpOrdinal
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: gdpH.wq.qsOffset, scalesOffset: gdpH.wq.scalesOffset,
                        xBuf: scratchBuf, xOffset: waveScratch.xAttnOffset,
                        yBuf: scratchBuf, yOffset: ctx.qRawOffset,
                        rows: 768, cols: 3_072, batchM: batchM
                    )
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: gdpH.wk.qsOffset, scalesOffset: gdpH.wk.scalesOffset,
                        xBuf: scratchBuf, xOffset: waveScratch.xAttnOffset,
                        yBuf: scratchBuf, yOffset: ctx.kRawOffset,
                        rows: 2_304, cols: 3_072, batchM: batchM
                    )
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: gdpH.wv.qsOffset, scalesOffset: gdpH.wv.scalesOffset,
                        xBuf: scratchBuf, xOffset: waveScratch.xAttnOffset,
                        yBuf: scratchBuf, yOffset: ctx.vRawOffset,
                        rows: 1_152, cols: 3_072, batchM: batchM
                    )
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: gdpH.woGate.qsOffset, scalesOffset: gdpH.woGate.scalesOffset,
                        xBuf: scratchBuf, xOffset: waveScratch.xAttnOffset,
                        yBuf: scratchBuf, yOffset: ctx.woGateOffset,
                        rows: 384, cols: 3_072, batchM: batchM
                    )
                    encodeBF16Linear(
                        encoder, weightOffset: gdpH.wDecay.offset, rows: 6, cols: 3_072,
                        xOffset: waveScratch.xAttnOffset, yOffset: ctx.decayLogOffset, batchM: batchM
                    )
                    encodeBF16Linear(
                        encoder, weightOffset: gdpH.wBeta.offset, rows: 18, cols: 3_072,
                        xOffset: waveScratch.xAttnOffset, yOffset: ctx.betaLogOffset, batchM: batchM
                    )

                    // 4-tap causal `conv1d` for `q (768)`, `k (2304)`, `v (1152)`
                    func dispatchConv(rawOff: Int, cwOff: Int, outOff: Int, C: Int, histOff: Int) {
                        var cp = TreeGDPAndSparseMQAShaders.GDPConvParams(
                            sessionsS: batchM, treeWidthV: 1, channelsC: C,
                            histChannelOffset: histOff, gdpBlockOrdinal: gOrd
                        )
                        encoder.setComputePipelineState(exec.attnPipelines.gdpTreeConv1DPSO)
                        encoder.setBuffer(scratchBuf, offset: rawOff, index: 0)
                        encoder.setBuffer(trunkBuf, offset: cwOff, index: 1)
                        encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.gdpPoolOffset, index: 2)
                        encoder.setBuffer(scratchBuf, offset: ctx.treeSpecsOffset, index: 3)
                        encoder.setBuffer(scratchBuf, offset: outOff, index: 4)
                        encoder.setBytes(&cp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPConvParams>.stride, index: 5)
                        encoder.dispatchThreadgroups(
                            MTLSize(width: (C + 255) / 256, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                        )
                    }
                    dispatchConv(rawOff: ctx.qRawOffset, cwOff: gdpH.qConv.offset, outOff: ctx.qConvOffset, C: 768, histOff: 0)
                    dispatchConv(rawOff: ctx.kRawOffset, cwOff: gdpH.kConv.offset, outOff: ctx.kConvOffset, C: 2_304, histOff: 768)
                    dispatchConv(rawOff: ctx.vRawOffset, cwOff: gdpH.vConv.offset, outOff: ctx.vConvOffset, C: 1_152, histOff: 3_072)

                    // Advance committed 3-tap spine history for `K = 0` (`V = 1`) after all three `conv1d` reads!
                    struct HistCommitParams {
                        var sessionsS: UInt32
                        var treeWidthV: UInt32
                        var gdpBlockOrdinal: UInt32
                    }
                    var hcp = HistCommitParams(sessionsS: UInt32(batchM), treeWidthV: 1, gdpBlockOrdinal: UInt32(gOrd))
                    encoder.setComputePipelineState(aux.commitSpineGDPHistoryPSO)
                    encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.gdpPoolOffset, index: 0)
                    encoder.setBuffer(scratchBuf, offset: ctx.spineSlotsOffset, index: 1)
                    encoder.setBuffer(scratchBuf, offset: ctx.qRawOffset, index: 2)
                    encoder.setBuffer(scratchBuf, offset: ctx.kRawOffset, index: 3)
                    encoder.setBuffer(scratchBuf, offset: ctx.vRawOffset, index: 4)
                    encoder.setBytes(&hcp, length: MemoryLayout<HistCommitParams>.stride, index: 5)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: (4_224 + 63) / 64, height: batchM, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )

                    // Q/K L2 norm + decay/beta gates
                    var totalM = UInt32(batchM)
                    encoder.setComputePipelineState(exec.attnPipelines.gdpPrepQKVAndGatesPSO)
                    encoder.setBuffer(scratchBuf, offset: ctx.qConvOffset, index: 0)
                    encoder.setBuffer(scratchBuf, offset: ctx.kConvOffset, index: 1)
                    encoder.setBuffer(scratchBuf, offset: ctx.decayLogOffset, index: 2)
                    encoder.setBuffer(scratchBuf, offset: ctx.betaLogOffset, index: 3)
                    encoder.setBuffer(scratchBuf, offset: ctx.aLogBF16StagingOffset + gOrd * 6 * 2, index: 4)
                    encoder.setBuffer(scratchBuf, offset: ctx.dtBiasBF16StagingOffset + gOrd * 6 * 2, index: 5)
                    encoder.setBuffer(scratchBuf, offset: ctx.qNormF32Offset, index: 6)
                    encoder.setBuffer(scratchBuf, offset: ctx.kNormF32Offset, index: 7)
                    encoder.setBuffer(scratchBuf, offset: ctx.decayF32Offset, index: 8)
                    encoder.setBuffer(scratchBuf, offset: ctx.betaF32Offset, index: 9)
                    encoder.setBytes(&totalM, length: 4, index: 10)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: 6, height: batchM, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )

                    // In-SRAM `[128 x 64]` GDP state rollout + gated `o_norm` readout
                    var rp = TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams(
                        sessionsS: batchM, treeWidthV: 1, gdpBlockOrdinal: gOrd, secondCheckpointNode: -1
                    )
                    encoder.setComputePipelineState(exec.attnPipelines.gdpTreeInSRAMPSO)
                    encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.gdpPoolOffset, index: 0)
                    encoder.setBuffer(scratchBuf, offset: ctx.treeSpecsOffset, index: 1)
                    encoder.setBuffer(scratchBuf, offset: ctx.qNormF32Offset, index: 2)
                    encoder.setBuffer(scratchBuf, offset: ctx.kNormF32Offset, index: 3)
                    encoder.setBuffer(scratchBuf, offset: ctx.vConvOffset, index: 4)
                    encoder.setBuffer(scratchBuf, offset: ctx.decayF32Offset, index: 5)
                    encoder.setBuffer(scratchBuf, offset: ctx.betaF32Offset, index: 6)
                    encoder.setBuffer(scratchBuf, offset: ctx.woGateOffset, index: 7)
                    encoder.setBuffer(trunkBuf, offset: gdpH.oNorm.offset, index: 8)
                    encoder.setBuffer(scratchBuf, offset: ctx.gatedOutOffset, index: 9)
                    encoder.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 10)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: 6, height: batchM, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                    )

                    // `wo [3072, 384]` -> `ringBufferOffset [0 ..< 3072*M]`
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: gdpH.wo.qsOffset, scalesOffset: gdpH.wo.scalesOffset,
                        xBuf: scratchBuf, xOffset: ctx.gatedOutOffset,
                        yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                        rows: 3_072, cols: 384, batchM: batchM
                    )

                case .sparse(let spH):
                    let spOrd = blk.sparseOrdinal
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: spH.wq.qsOffset, scalesOffset: spH.wq.scalesOffset,
                        xBuf: scratchBuf, xOffset: waveScratch.xAttnOffset,
                        yBuf: scratchBuf, yOffset: ctx.sparseQOffset,
                        rows: 1_024, cols: 3_072, batchM: batchM
                    )
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: spH.wk.qsOffset, scalesOffset: spH.wk.scalesOffset,
                        xBuf: scratchBuf, xOffset: waveScratch.xAttnOffset,
                        yBuf: scratchBuf, yOffset: ctx.sparseKOffset,
                        rows: 256, cols: 3_072, batchM: batchM
                    )
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: spH.wv.qsOffset, scalesOffset: spH.wv.scalesOffset,
                        xBuf: scratchBuf, xOffset: waveScratch.xAttnOffset,
                        yBuf: scratchBuf, yOffset: ctx.sparseVOffset,
                        rows: 256, cols: 3_072, batchM: batchM
                    )

                    // Split-K=8 unioned NoPE `q8Group64` Sparse MQA over prefix + current tree root `v = 0`
                    var spParams = TreeGDPAndSparseMQAShaders.SparseMQAParams(
                        sessionsS: batchM,
                        treeWidthV: 1,
                        prefixSelectedCount: ctx.maxSelectedPrefixU,
                        splitKChunks: ctx.splitKChunks
                    )
                    let layerSelRowsOff = ctx.selectedRowsOffset + spOrd * 16 * ctx.maxSelectedPrefixU * 4
                    encoder.setComputePipelineState(exec.attnPipelines.sparseMQANoPESplitKPartPSO)
                    encoder.setBuffer(scratchBuf, offset: ctx.sparseQOffset, index: 0)
                    encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.tier1KVPoolOffset, index: 1)
                    encoder.setBuffer(scratchBuf, offset: layerSelRowsOff, index: 2)
                    encoder.setBuffer(scratchBuf, offset: ctx.selectedCountsOffset, index: 3)
                    encoder.setBuffer(scratchBuf, offset: ctx.sparseKOffset, index: 4)
                    encoder.setBuffer(scratchBuf, offset: ctx.sparseVOffset, index: 5)
                    encoder.setBuffer(scratchBuf, offset: ctx.treeMaskOffset, index: 6)
                    encoder.setBuffer(scratchBuf, offset: ctx.partMaxSumOffset, index: 7)
                    encoder.setBuffer(scratchBuf, offset: ctx.partAccVOffset, index: 8)
                    encoder.setBytes(&spParams, length: MemoryLayout<TreeGDPAndSparseMQAShaders.SparseMQAParams>.stride, index: 9)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: ctx.splitKChunks, height: 1, depth: batchM),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                    )

                    encoder.setComputePipelineState(exec.attnPipelines.sparseMQANoPEUnionedQ8PSO)
                    encoder.setBuffer(scratchBuf, offset: ctx.partMaxSumOffset, index: 0)
                    encoder.setBuffer(scratchBuf, offset: ctx.partAccVOffset, index: 1)
                    encoder.setBuffer(scratchBuf, offset: ctx.sparseAttnOutOffset, index: 2)
                    encoder.setBytes(&spParams, length: MemoryLayout<TreeGDPAndSparseMQAShaders.SparseMQAParams>.stride, index: 3)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: 4, height: batchM, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                    )

                    // Quantize & commit `[S, 256]` `K` and `V` directly into `tier1KVPool` for subsequent steps!
                    struct KVAppParams {
                        var sessionsS: UInt32
                        var sparseOrdinal: UInt32
                    }
                    var kvp = KVAppParams(sessionsS: UInt32(batchM), sparseOrdinal: UInt32(spOrd))
                    encoder.setComputePipelineState(aux.quantizeQ8KVRowBatchPSO)
                    encoder.setBuffer(scratchBuf, offset: ctx.sparseKOffset, index: 0)
                    encoder.setBuffer(scratchBuf, offset: ctx.sparseVOffset, index: 1)
                    encoder.setBuffer(scratchBuf, offset: ctx.appendPhysRowsOffset + spOrd * 16 * 4, index: 2)
                    encoder.setBuffer(stateKVBuf, offset: V2RadixCoWStatePool.tier1KVPoolOffset, index: 3)
                    encoder.setBytes(&kvp, length: MemoryLayout<KVAppParams>.stride, index: 4)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: 8, height: batchM, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                    )

                    // `wo [3072, 1024]` -> `ringBufferOffset [0 ..< 3072*M]`
                    exec.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkBuf,
                        qsOffset: spH.wo.qsOffset, scalesOffset: spH.wo.scalesOffset,
                        xBuf: scratchBuf, xOffset: ctx.sparseAttnOutOffset,
                        yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                        rows: 3_072, cols: 1_024, batchM: batchM
                    )
                }
            },
            encodeDenseFFN: { blk, encoder, batchM in
                let bh = layout.blocks[blk.blockIndex]
                guard let ffnWide = bh.ffnWide, case .dense(let denseH) = bh.ffn else { return }
                // Apply attention `wideWrite`, then `ffnWide.read` -> `w1 (SqReLU)` -> `w2` -> `ringBufferOffset`
                encodeWideWrite(encoder, handles: bh.attentionWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                encodeWideRead(encoder, handles: ffnWide.read, outputOffset: waveScratch.xFFNOffset, batchM: batchM)
                exec.linearPipelines.encodeLinear(
                    encoder: encoder, weightsBuf: trunkBuf,
                    qsOffset: denseH.w1.qsOffset, scalesOffset: denseH.w1.scalesOffset,
                    xBuf: scratchBuf, xOffset: waveScratch.xFFNOffset,
                    yBuf: scratchBuf, yOffset: waveScratch.denseOrSharedIntermOffset,
                    rows: 3_072, cols: 3_072, batchM: batchM,
                    activation: .tanhClampedSqReLU
                )
                exec.linearPipelines.encodeLinear(
                    encoder: encoder, weightsBuf: trunkBuf,
                    qsOffset: denseH.w2.qsOffset, scalesOffset: denseH.w2.scalesOffset,
                    xBuf: scratchBuf, xOffset: waveScratch.denseOrSharedIntermOffset,
                    yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                    rows: 3_072, cols: 3_072, batchM: batchM
                )
            },
            encodeMoEShortcutAndGate: { blk, encoder, batchM in
                let bh = layout.blocks[blk.blockIndex]
                guard let shortWide = bh.shortcutWide, case .moe(let moeH) = bh.ffn else { return }

                // IMPORTANT: For MoE blocks, `encodeMoEShortcutAndGate` is Sub-step A (runs BEFORE `encodeAttention` Sub-step B!).
                // Therefore, if `blk.blockIndex > 0`, we must flush the previous block's post-ring `wideWrite` right here before
                // reading `wideStreamsOffset` for BOTH `shortcutWide` AND `attentionWide`!
                // Wait: if we flush `prevBH` here on MoE blocks, `encodeAttention` must NOT flush `prevBH` a second time!
                // Let's check: in `V2MacroBlockExecutor`, for `.dense` and `.none` blocks `encodeAttention` runs FIRST;
                // for `.moe` blocks `encodeMoEShortcutAndGate` runs FIRST!
                if blk.blockIndex > 0 {
                    let prevBH = layout.blocks[blk.blockIndex - 1]
                    switch prevBH.descriptor.ffn {
                    case .dense, .moe:
                        if let prevFFNWide = prevBH.ffnWide {
                            encodeWideWrite(encoder, handles: prevFFNWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                        }
                    case .none:
                        encodeWideWrite(encoder, handles: prevBH.attentionWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                    }
                }

                encodeWideRead(encoder, handles: shortWide, outputOffset: waveScratch.xShortcutOffset, batchM: batchM)

                var entryParams = Q8G32LinearShaders.ShortcutEntryParams(batchM: batchM)
                encoder.setComputePipelineState(exec.linearPipelines.shortcutDownAndGatePSO)
                encoder.setBuffer(scratchBuf, offset: waveScratch.xShortcutOffset, index: 0)
                encoder.setBuffer(trunkBuf, offset: moeH.downProj.qsOffset, index: 1)
                encoder.setBuffer(trunkBuf, offset: moeH.downProj.scalesOffset, index: 2)
                encoder.setBuffer(trunkBuf, offset: moeH.gate.offset, index: 3)
                encoder.setBuffer(scratchBuf, offset: waveScratch.zLatentOffset, index: 4)
                encoder.setBuffer(scratchBuf, offset: waveScratch.gateLogitsOffset, index: 5)
                encoder.setBytes(&entryParams, length: MemoryLayout<Q8G32LinearShaders.ShortcutEntryParams>.stride, index: 6)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (768 + 512 + 7) / 8, height: batchM, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )

                var mU32 = UInt32(batchM)
                encoder.setComputePipelineState(exec.linearPipelines.routerTopK10PSO)
                encoder.setBuffer(scratchBuf, offset: waveScratch.gateLogitsOffset, index: 0)
                encoder.setBuffer(scratchBuf, offset: ctx.routerBiasStagingOffset + blk.moeOrdinal * 512 * 4, index: 1)
                encoder.setBuffer(scratchBuf, offset: waveScratch.top10IDsOffset, index: 2)
                encoder.setBuffer(scratchBuf, offset: waveScratch.top10WeightsOffset, index: 3)
                encoder.setBytes(&mU32, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: batchM, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            },
            encodeMoERoutedExperts: { blk, encoder, batchM in
                let maxBuckets = min(512, batchM * 10)
                var mU32 = UInt32(batchM)
                encoder.setComputePipelineState(exec.moePipelines.radixBucket512PSO)
                encoder.setBuffer(scratchBuf, offset: waveScratch.top10IDsOffset, index: 0)
                encoder.setBuffer(scratchBuf, offset: waveScratch.top10WeightsOffset, index: 1)
                encoder.setBuffer(scratchBuf, offset: waveScratch.isPrimarySpineOffset, index: 2)
                encoder.setBuffer(scratchBuf, offset: waveScratch.slotTableOffset(moeOrdinal: blk.moeOrdinal), index: 3)
                encoder.setBuffer(scratchBuf, offset: waveScratch.compactedPairsOffset, index: 4)
                encoder.setBuffer(scratchBuf, offset: waveScratch.effectiveWeightsOffset, index: 5)
                encoder.setBuffer(scratchBuf, offset: waveScratch.activeBucketsOffset, index: 6)
                encoder.setBuffer(scratchBuf, offset: waveScratch.numActiveOffset, index: 7)
                encoder.setBytes(&mU32, length: 4, index: 8)
                encoder.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1)
                )

                var dp = BimodalLatentMoEShaders.MoEDispatchParams(
                    batchM: batchM,
                    layerCodebookIndex: blk.moeOrdinal
                )
                encoder.setComputePipelineState(exec.moePipelines.w1SqReLUPSO)
                encoder.setBuffer(expertsBuf, offset: 0, index: 0)
                encoder.setBuffer(trunkBuf, offset: codebooksOffset, index: 1)
                encoder.setBuffer(scratchBuf, offset: waveScratch.zLatentOffset, index: 2)
                encoder.setBuffer(scratchBuf, offset: waveScratch.activeBucketsOffset, index: 3)
                encoder.setBuffer(scratchBuf, offset: waveScratch.compactedPairsOffset, index: 4)
                encoder.setBuffer(scratchBuf, offset: waveScratch.moeIntermOffset, index: 5)
                encoder.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 6)
                encoder.dispatchThreadgroups(
                    MTLSize(width: 16, height: maxBuckets, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )

                encoder.setComputePipelineState(exec.moePipelines.w2PerPairPSO)
                encoder.setBuffer(expertsBuf, offset: 0, index: 0)
                encoder.setBuffer(trunkBuf, offset: codebooksOffset, index: 1)
                encoder.setBuffer(scratchBuf, offset: waveScratch.moeIntermOffset, index: 2)
                encoder.setBuffer(scratchBuf, offset: waveScratch.activeBucketsOffset, index: 3)
                encoder.setBuffer(scratchBuf, offset: waveScratch.compactedPairsOffset, index: 4)
                encoder.setBuffer(scratchBuf, offset: waveScratch.effectiveWeightsOffset, index: 5)
                encoder.setBuffer(scratchBuf, offset: waveScratch.moePairLatentOffset, index: 6)
                encoder.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 7)
                encoder.dispatchThreadgroups(
                    MTLSize(width: 12, height: maxBuckets, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )

                // Write `[M, 768]` routed latent partial sum directly to `ringBufferOffset + 3072 * M * 2`
                // so Barrier 1 (`fusedAttnAndLatentAllReduce3840`) AllReduces both `attnOut` and `routedLatent` in ONE hop!
                let routedLatentOff = waveScratch.ringBufferOffset + 3_072 * batchM * 2
                encoder.setComputePipelineState(exec.moePipelines.combineTop10PSO)
                encoder.setBuffer(scratchBuf, offset: waveScratch.moePairLatentOffset, index: 0)
                encoder.setBuffer(scratchBuf, offset: waveScratch.effectiveWeightsOffset, index: 1)
                encoder.setBuffer(scratchBuf, offset: routedLatentOff, index: 2)
                encoder.setBytes(&mU32, length: 4, index: 3)
                encoder.dispatchThreadgroups(
                    MTLSize(width: 768 / 64, height: batchM, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
            },
            encodeMoESharedAndShardedUp: { blk, encoder, batchM in
                let bh = layout.blocks[blk.blockIndex]
                guard let ffnWide = bh.ffnWide, case .moe(let moeH) = bh.ffn else { return }
                // Apply attention `wideWrite` from `ringBufferOffset [0 ..< 3072*M]`, leaving `routedLatent` at `[3072*M ..< 3840*M]` intact!
                encodeWideWrite(encoder, handles: bh.attentionWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                encodeWideRead(encoder, handles: ffnWide.read, outputOffset: waveScratch.xFFNOffset, batchM: batchM)

                // Shared expert `w1 [256, 3072]` (SqReLU) -> `w2 [3072, 256]` -> `ringBufferOffset [0 ..< 3072*M]`
                exec.linearPipelines.encodeLinear(
                    encoder: encoder, weightsBuf: trunkBuf,
                    qsOffset: moeH.sharedW1.qsOffset, scalesOffset: moeH.sharedW1.scalesOffset,
                    xBuf: scratchBuf, xOffset: waveScratch.xFFNOffset,
                    yBuf: scratchBuf, yOffset: waveScratch.denseOrSharedIntermOffset,
                    rows: 256, cols: 3_072, batchM: batchM,
                    activation: .tanhClampedSqReLU
                )
                exec.linearPipelines.encodeLinear(
                    encoder: encoder, weightsBuf: trunkBuf,
                    qsOffset: moeH.sharedW2.qsOffset, scalesOffset: moeH.sharedW2.scalesOffset,
                    xBuf: scratchBuf, xOffset: waveScratch.denseOrSharedIntermOffset,
                    yBuf: scratchBuf, yOffset: waveScratch.ringBufferOffset,
                    rows: 3_072, cols: 256, batchM: batchM
                )

                // Full-768 RMSNorm + 4-way column-sharded `up_proj [3072, 192]` added in-place into `ringBufferOffset`!
                let routedLatentOff = waveScratch.ringBufferOffset + 3_072 * batchM * 2
                var exitParams = Q8G32LinearShaders.RoutedExitParams(batchM: batchM, rankIndex: localRank)
                encoder.setComputePipelineState(exec.linearPipelines.routedNormShardedUpAddPSO)
                encoder.setBuffer(scratchBuf, offset: routedLatentOff, index: 0)
                encoder.setBuffer(trunkBuf, offset: moeH.latentNorm.offset, index: 1)
                encoder.setBuffer(trunkBuf, offset: moeH.upProjShard.qsOffset, index: 2)
                encoder.setBuffer(trunkBuf, offset: moeH.upProjShard.scalesOffset, index: 3)
                encoder.setBuffer(scratchBuf, offset: waveScratch.ringBufferOffset, index: 4)
                encoder.setBytes(&exitParams, length: MemoryLayout<Q8G32LinearShaders.RoutedExitParams>.stride, index: 5)
                encoder.dispatchThreadgroups(
                    MTLSize(width: 3_072 / 8, height: batchM, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            },
            encodeFinalReadoutAndLMHead: { encoder, batchM in
                // Flush Block 39 (Dense FFN) post-ring `wideWrite`
                let lastBH = layout.blocks[39]
                if let lastFFNWide = lastBH.ffnWide {
                    encodeWideWrite(encoder, handles: lastFFNWide, updateOffset: waveScratch.ringBufferOffset, batchM: batchM)
                }
                // Final wide readout + `norm.weight` -> `xAttnOffset`
                let finalRead = V2TrunkTensorLayout.WideReadHandles(
                    readLogit: layout.topLevel.finalReadLogit,
                    normWeight: layout.topLevel.finalNorm
                )
                encodeWideRead(encoder, handles: finalRead, outputOffset: waveScratch.xAttnOffset, batchM: batchM)

                // Sharded `lm_head` (`output.weight [65536, 3072]`) -> `lmHeadLogitsOffset` (`[M, 65536]` BF16)
                exec.linearPipelines.encodeLinear(
                    encoder: encoder, weightsBuf: trunkBuf,
                    qsOffset: layout.topLevel.lmHead.qsOffset, scalesOffset: layout.topLevel.lmHead.scalesOffset,
                    xBuf: scratchBuf, xOffset: waveScratch.xAttnOffset,
                    yBuf: scratchBuf, yOffset: waveScratch.lmHeadLogitsOffset,
                    rows: V2Constants.vocabShardRows, cols: 3_072, batchM: batchM
                )
            }
        )
    }

    private func collectGreedyOutputs(
        waveScratch: V2MacroBlockExecutor.WaveScratchOffsets,
        rowCount: Int,
        into outTokens: inout [Int]
    ) throws {
        let logitsBF16 = artifacts.arena.scratchRingBuffer.contents()
            .advanced(by: waveScratch.lmHeadLogitsOffset)
            .assumingMemoryBound(to: UInt16.self)

        for row in 0..<rowCount {
            let rowPtr = logitsBF16.advanced(by: row * V2Constants.vocabShardRows)
            var bestVal = -Float.infinity
            var bestIdx = 0
            for i in 0..<V2Constants.vocabShardRows {
                let f = Float(bitPattern: UInt32(rowPtr[i]) << 16)
                if i == 0 || f > bestVal {
                    bestVal = f
                    bestIdx = i
                }
            }
            let localGlobal = UInt32(rank * V2Constants.vocabShardRows + bestIdx)
            collectiveSeq &+= 1
            let globalWinner: UInt32
            if let stats = try? ringEngine.readStatistics() {
                _ = stats
                let res = try ringEngine.greedyArgmax(
                    localMaxLogit: bestVal,
                    localGlobalArgmax: localGlobal,
                    seq: collectiveSeq
                )
                globalWinner = res.globalArgmax
            } else {
                // Single-rank mock ring fallback for local unit tests without live BPF ring
                globalWinner = localGlobal
            }
            outTokens.append(Int(globalWinner))
        }
    }

    public func publishMetrics(activeSessions: Int, waveMode: String, treeWidthV: Int) {
        guard let metricsWriter else { return }
        let cache = artifacts.expertCache
        let lookups = cache.lookupCount
        let t1Pct: Double? = lookups > 0
            ? (Double(cache.tier1PinnedHits &+ cache.tier1DynamicHits) * 100.0 / Double(lookups))
            : nil
        let t2Pct: Double? = lookups > 0
            ? (Double(cache.tier2PosixHits) * 100.0 / Double(lookups))
            : nil
        let snap = V2AdaptiveWaveEngine.swapSnapshot()
        let swapOutDelta = Int(V2AdaptiveWaveEngine.swapoutsDelta(before: baselineSwapSnapshot, after: snap))
        let swapInDelta = Int(Int64(snap.swapins) - Int64(baselineSwapSnapshot.swapins))
        let allocTokens = statePool.physicalAllocatedTokens

        metricsWriter.update(
            activeSessions: activeSessions,
            waveMode: waveMode,
            treeWidthV: treeWidthV,
            meanAcceptedTokens: nil,
            tier1HitPercent: t1Pct,
            tier2HitPercent: t2Pct,
            indexerTokens: allocTokens,
            kvRamTokens: allocTokens,
            nvmeGiBPerSecond: nil,
            iogpuMiB: artifacts.arena.wiredIOGPUMiB,
            footprintMiB: snap.physicalFootprintMiB,
            swapoutsDelta: swapOutDelta,
            swapinsDelta: swapInDelta
        )
    }
}
