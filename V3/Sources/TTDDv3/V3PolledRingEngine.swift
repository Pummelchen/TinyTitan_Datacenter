import Foundation
import Metal

@_silgen_name("wt_tb4_message_channel_open_l2")
private func tb4OpenL2(
    _ interface: UnsafePointer<CChar>,
    _ localMAC: UnsafePointer<UInt8>,
    _ peerMAC: UnsafePointer<UInt8>,
    _ localPort: UInt16,
    _ peerPort: UInt16,
    _ chunkSize: UInt32,
    _ fecK: UInt32,
    _ timeoutMilliseconds: UInt32,
    _ maxMessageBytes: UInt32,
    _ maxQueuedMessages: UInt32,
    _ outChannel: UnsafeMutablePointer<OpaquePointer?>
) -> Int32

@_silgen_name("wt_tb4_message_channel_last_error")
private func tb4LastError() -> Int32

@_silgen_name("wt_tb4_message_channel_destroy")
private func tb4DestroyChannel(_ channel: OpaquePointer)

@_silgen_name("tb4_v2_ring_wrap")
private func tb4RingWrap(
    _ next: OpaquePointer,
    _ previous: OpaquePointer,
    _ rank: UInt8,
    _ outRing: UnsafeMutablePointer<OpaquePointer?>
) -> Int32

@_silgen_name("tb4_v2_ring_destroy")
private func tb4RingDestroy(_ ring: OpaquePointer)

@_silgen_name("tb4_v2_ring_get_stats")
private func tb4RingGetStats(
    _ ring: OpaquePointer,
    _ outStats: UnsafeMutablePointer<RawV2RingStats>
) -> Int32

@_silgen_name("tb4_v2_allreduce_bf16_chained")
private func tb4AllReduceBF16(
    _ ring: OpaquePointer,
    _ buffer: UnsafeMutablePointer<UInt16>,
    _ count: Int,
    _ stepSequence: UInt32
) -> Int32

@_silgen_name("tb4_v2_allreduce_bf16_pair_chained")
private func tb4AllReduceBF16Pair(
    _ ring: OpaquePointer,
    _ bufferA: UnsafeMutablePointer<UInt16>,
    _ countA: Int,
    _ bufferB: UnsafeMutablePointer<UInt16>,
    _ countB: Int,
    _ stepSequence: UInt32
) -> Int32

@_silgen_name("tb4_v2_allreduce_bf16_pipelined_submit")
private func tb4AllReduceBF16PipeSubmit(
    _ ring: OpaquePointer,
    _ buffer: UnsafeMutablePointer<UInt16>,
    _ count: Int,
    _ stepSequence: UInt32
) -> Int32

@_silgen_name("tb4_v2_allreduce_bf16_pipelined_finish")
private func tb4AllReduceBF16PipeFinish(
    _ ring: OpaquePointer,
    _ buffer: UnsafeMutablePointer<UInt16>,
    _ count: Int,
    _ stepSequence: UInt32
) -> Int32

@_silgen_name("tb4_v2_wait_ring_publish_pump")
private func tb4WaitRingPublishPump(
    _ ring: OpaquePointer?,
    _ src: UnsafePointer<UInt32>,
    _ tag16: UInt32,
    _ count: Int,
    _ timeoutMs: UInt32,
    _ sleepUs: UInt32
) -> Int32

@_silgen_name("tb4_v2_broadcast_bf16")
private func tb4BroadcastBF16(
    _ ring: OpaquePointer,
    _ buffer: UnsafeMutablePointer<UInt16>,
    _ count: Int,
    _ stepSequence: UInt32,
    _ ownerRank: UInt8
) -> Int32

@_silgen_name("tb4_v2_allgather_bf16")
private func tb4AllGatherBF16(
    _ ring: OpaquePointer,
    _ packets: UnsafeMutablePointer<UInt16>,
    _ countPerRank: Int,
    _ stepSequence: UInt32
) -> Int32

@_silgen_name("tb4_v2_greedy_argmax")
private func tb4GreedyArgmax(
    _ ring: OpaquePointer,
    _ localMaxLogit: Float,
    _ localGlobalArgmax: UInt32,
    _ stepSequence: UInt32,
    _ outMaxLogit: UnsafeMutablePointer<Float>,
    _ outGlobalArgmax: UnsafeMutablePointer<UInt32>
) -> Int32

@_silgen_name("tb4_v2_bf16_add_inplace")
private func tb4BF16AddInplace(
    _ destination: UnsafeMutablePointer<UInt16>,
    _ source: UnsafePointer<UInt16>,
    _ count: Int
)

@_silgen_name("tb4_v2_arm64_yield")
private func tb4Yield()

@_silgen_name("tb4_v2_fence_acquire")
private func tb4AcquireFence()

@_silgen_name("tb4_v2_fence_release")
private func tb4ReleaseFence()

@_silgen_name("tb4_v2_ring_set_helper_pause")
private func tb4SetHelperPause(_ ring: OpaquePointer?, _ pause: Int32)

public func tb4V2FenceAcquire() { tb4AcquireFence() }
public func tb4V2FenceRelease() { tb4ReleaseFence() }

@_silgen_name("tb4_v2_flag_load_acquire")
public func tb4V2FlagLoadAcquire(_ ptr: UnsafePointer<UInt32>) -> UInt32

@_silgen_name("tb4_v2_flag_load_relaxed")
public func tb4V2FlagLoadRelaxed(_ ptr: UnsafePointer<UInt32>) -> UInt32

@_silgen_name("tb4_v2_wait_ring_publish")
public func tb4V2WaitRingPublish(
    _ src: UnsafePointer<UInt32>,
    _ tag16: UInt32,
    _ count: Int,
    _ timeoutMs: UInt32,
    _ sleepUs: UInt32
) -> Int32

@_silgen_name("tb4_v2_try_ring_publish")
public func tb4V2TryRingPublish(
    _ src: UnsafePointer<UInt32>,
    _ tag16: UInt32,
    _ count: Int
) -> Int32

@_silgen_name("tb4_v2_decode_ring_publish")
public func tb4V2DecodeRingPublish(_ src: UnsafePointer<UInt32>, _ dst: UnsafeMutablePointer<UInt16>, _ count: Int)

@_silgen_name("tb4_v2_flag_store_release")
public func tb4V2FlagStoreRelease(_ ptr: UnsafeMutablePointer<UInt32>, _ value: UInt32)

@_silgen_name("ttdd_cpu_wide_write_inplace_bf16")
public func ttddCPUWideWriteInplaceBF16(
    _ streams: UnsafeMutablePointer<UInt16>,
    _ update: UnsafePointer<UInt16>,
    _ writeLogit: UnsafePointer<UInt16>,
    _ retentionLogit: UnsafePointer<UInt16>,
    _ tokens: Int32,
    _ maxForget: Float
)

@_silgen_name("ttdd_cpu_wide_read_norm_bf16")
public func ttddCPUWideReadNormBF16(
    _ streams: UnsafePointer<UInt16>,
    _ readLogit: UnsafePointer<UInt16>,
    _ normWeight: UnsafePointer<UInt16>,
    _ output: UnsafeMutablePointer<UInt16>,
    _ tokens: Int32,
    _ eps: Float
)

@_silgen_name("ttdd_cpu_shortcut_down_gate_rows")
public func ttddCPUShortcutDownGateRows(
    _ xSc: UnsafePointer<UInt16>,
    _ downQs: UnsafePointer<Int8>,
    _ downScales: UnsafePointer<UInt16>,
    _ gateBF16: UnsafePointer<UInt16>,
    _ zLatent: UnsafeMutablePointer<UInt16>,
    _ gateLogits: UnsafeMutablePointer<Float>,
    _ M: Int32,
    _ latentRows: Int32,
    _ gateRows: Int32,
    _ cols: Int32,
    _ rowStart: Int32,
    _ rowEnd: Int32
)

@_silgen_name("ttdd_cpu_shortcut_prep_x")
public func ttddCPUShortcutPrepX(
    _ xSc: UnsafePointer<UInt16>,
    _ xf: UnsafeMutablePointer<Float>,
    _ M: Int32,
    _ cols: Int32
)

@_silgen_name("ttdd_cpu_shortcut_down_gate_rows_pre")
public func ttddCPUShortcutDownGateRowsPre(
    _ xf: UnsafePointer<Float>,
    _ downQs: UnsafePointer<Int8>,
    _ downScales: UnsafePointer<UInt16>,
    _ gateBF16: UnsafePointer<UInt16>,
    _ zLatent: UnsafeMutablePointer<UInt16>,
    _ gateLogits: UnsafeMutablePointer<Float>,
    _ M: Int32,
    _ latentRows: Int32,
    _ gateRows: Int32,
    _ cols: Int32,
    _ rowStart: Int32,
    _ rowEnd: Int32
)

@_silgen_name("ttdd_cpu_router_topk10")
public func ttddCPURouterTopK10(
    _ gateLogits: UnsafePointer<Float>,
    _ biases: UnsafePointer<Float>,
    _ top10IDs: UnsafeMutablePointer<UInt16>,
    _ top10Wts: UnsafeMutablePointer<Float>,
    _ M: Int32
)

@_silgen_name("ttdd_shortcut_pool_create")
public func ttddShortcutPoolCreate(
    _ pWorkers: Int32,
    _ eWorkers: Int32
) -> OpaquePointer?

@_silgen_name("ttdd_shortcut_pool_destroy")
public func ttddShortcutPoolDestroy(
    _ pool: OpaquePointer?
)

@_silgen_name("ttdd_shortcut_pool_run_sync")
public func ttddShortcutPoolRunSync(
    _ pool: OpaquePointer?,
    _ xSc: UnsafePointer<UInt16>?,
    _ xfPre: UnsafePointer<Float>?,
    _ downQs: UnsafePointer<Int8>,
    _ downScales: UnsafePointer<UInt16>,
    _ gateBF16: UnsafePointer<UInt16>,
    _ zLatent: UnsafeMutablePointer<UInt16>,
    _ gateLogits: UnsafeMutablePointer<Float>,
    _ M: Int32,
    _ latentRows: Int32,
    _ gateRows: Int32,
    _ cols: Int32,
    _ rowStart: Int32,
    _ rowEnd: Int32,
    _ chunkRows: Int32,
    _ callerParticipates: Int32
)

@_silgen_name("ttdd_shortcut_pool_submit_async")
public func ttddShortcutPoolSubmitAsync(
    _ pool: OpaquePointer?,
    _ xSc: UnsafePointer<UInt16>?,
    _ xfPre: UnsafePointer<Float>?,
    _ downQs: UnsafePointer<Int8>,
    _ downScales: UnsafePointer<UInt16>,
    _ gateBF16: UnsafePointer<UInt16>,
    _ zLatent: UnsafeMutablePointer<UInt16>,
    _ gateLogits: UnsafeMutablePointer<Float>,
    _ M: Int32,
    _ latentRows: Int32,
    _ gateRows: Int32,
    _ cols: Int32,
    _ rowStart: Int32,
    _ rowEnd: Int32,
    _ chunkRows: Int32
)

@_silgen_name("ttdd_shortcut_pool_wait_async")
public func ttddShortcutPoolWaitAsync(
    _ pool: OpaquePointer?
)

@_silgen_name("ttdd_kv_pack_q8_to_q4_groups")
public func ttddKVPackQ8ToQ4Groups(
    _ srcQ8: UnsafePointer<UInt8>,
    _ dstQ4: UnsafeMutablePointer<UInt8>,
    _ groups: Int32
)

@_silgen_name("ttdd_kv_unpack_q4_to_q8_groups")
public func ttddKVUnpackQ4ToQ8Groups(
    _ srcQ4: UnsafePointer<UInt8>,
    _ dstQ8: UnsafeMutablePointer<UInt8>,
    _ groups: Int32
)

@_silgen_name("ttdd_dsa_sum_layer_page_max")
public func ttddDSASumLayerPageMax(
    _ scoresBase: UnsafePointer<Float>,
    _ numLayers: Int32,
    _ clampedTokens: Int32,
    _ tokStart: Int32,
    _ tokEnd: Int32
) -> Float

@_silgen_name("ttdd_cpu_init_wide_streams_bf16")
public func ttddCPUInitWideStreamsBF16(
    _ embBF16: UnsafePointer<UInt16>,
    _ streamsOut: UnsafeMutablePointer<UInt16>,
    _ tokens: Int32
)

@_silgen_name("ttdd_cpu_bf16_linear")
public func ttddCPUBF16Linear(
    _ weightsBF16: UnsafePointer<UInt16>,
    _ xBF16: UnsafePointer<UInt16>,
    _ yBF16: UnsafeMutablePointer<UInt16>,
    _ rows: Int32,
    _ cols: Int32,
    _ M: Int32
)

@_silgen_name("ttdd_cpu_q8_gemv_exact_bf16")
public func ttddCPUQ8GemvExactBF16(
    _ qs: UnsafePointer<Int8>,
    _ scalesHalf: UnsafePointer<UInt16>,
    _ xBF16: UnsafePointer<UInt16>,
    _ yBF16: UnsafeMutablePointer<UInt16>,
    _ rows: Int32,
    _ cols: Int32,
    _ M: Int32,
    _ activationMode: Int32,
    _ rowStart: Int32,
    _ rowEnd: Int32
)

@_silgen_name("ttdd_cpu_top8_pack_bf16")
public func ttddV2CpuTop8Pack(
    _ seg0: UnsafePointer<UInt16>, _ rows0: Int32, _ base0: UInt32,
    _ seg1: UnsafePointer<UInt16>, _ rows1: Int32, _ base1: UInt32,
    _ F: Int32, _ outPack: UnsafeMutablePointer<UInt16>
)

@_silgen_name("ttdd_cpu_top8_pack_multi_bf16")
public func ttddV2CpuTop8PackMulti(
    _ seg0: UnsafePointer<UInt16>, _ rows0: Int32, _ base0: UInt32,
    _ seg1: UnsafePointer<UInt16>, _ rows1: Int32, _ base1: UInt32,
    _ seg2: UnsafePointer<UInt16>, _ rows2: Int32, _ base2: UInt32,
    _ seg3: UnsafePointer<UInt16>, _ rows3: Int32, _ base3: UInt32,
    _ F: Int32, _ outPack: UnsafeMutablePointer<UInt16>
)

@_silgen_name("ttdd_cpu_q8_gemv_m4_sdot")
public func ttddV2CpuQ8GemvM4Sdot(
    _ qs: UnsafePointer<CChar>, _ scales: UnsafePointer<UInt16>,
    _ x: UnsafePointer<UInt16>, _ out: UnsafeMutablePointer<UInt16>,
    _ rows: Int32, _ cols: Int32, _ M: Int32, _ outStride: Int32
)

@_silgen_name("ttdd_cpu_mtp_copy_dual_rmsnorm_bf16")
public func ttddV2CpuCopyDualRmsNorm(
    _ xRing: UnsafePointer<UInt16>,
    _ wSc: UnsafePointer<UInt16>,
    _ wAttn: UnsafePointer<UInt16>,
    _ h0Out: UnsafeMutablePointer<UInt16>,
    _ xScOut: UnsafeMutablePointer<UInt16>,
    _ xAttnOut: UnsafeMutablePointer<UInt16>,
    _ M: Int32,
    _ cols: Int32,
    _ eps: Float
)

@_silgen_name("ttdd_cpu_mtp_add_rmsnorm_bf16")
public func ttddV2CpuAddRmsNorm(
    _ a: UnsafePointer<UInt16>, _ b: UnsafePointer<UInt16>,
    _ w: UnsafePointer<UInt16>, _ normOut: UnsafeMutablePointer<UInt16>,
    _ M: Int32, _ cols: Int32, _ eps: Float
)

@_silgen_name("ttdd_cpu_prequant_x_m4_bf16")
public func ttddV2CpuPrequantXM4(
    _ x: UnsafePointer<UInt16>, _ cols: Int32, _ M: Int32,
    _ xq: UnsafeMutablePointer<Int8>, _ xs: UnsafeMutablePointer<Float>
)

@_silgen_name("ttdd_cpu_q8_gemv_m4_sdot_pre")
public func ttddV2CpuQ8GemvM4SdotPre(
    _ qs: UnsafePointer<CChar>, _ scales: UnsafePointer<UInt16>,
    _ xq: UnsafePointer<Int8>, _ xs: UnsafePointer<Float>,
    _ out: UnsafeMutablePointer<UInt16>,
    _ rows: Int32, _ cols: Int32, _ M: Int32, _ outStride: Int32
)

@_silgen_name("ttdd_cpu_q8_gemv_m4_sdot_pre2")
public func ttddV2CpuQ8GemvM4SdotPre2(
    _ qs: UnsafePointer<CChar>, _ scales: UnsafePointer<UInt16>,
    _ xq: UnsafePointer<Int8>, _ xs: UnsafePointer<Float>,
    _ out: UnsafeMutablePointer<UInt16>,
    _ rows: Int32, _ cols: Int32, _ M: Int32, _ outStride: Int32
)

@_silgen_name("ttdd_cpu_q8_gemv_m4_sdot_pre3")
public func ttddV2CpuQ8GemvM4SdotPre3(
    _ qs: UnsafePointer<CChar>, _ scales: UnsafePointer<UInt16>,
    _ xq: UnsafePointer<Int8>, _ xs: UnsafePointer<Float>,
    _ out: UnsafeMutablePointer<UInt16>,
    _ rows: Int32, _ cols: Int32, _ M: Int32, _ outStride: Int32
)

private struct RawV2RingStats {
    var allreduces: UInt64 = 0
    var broadcasts: UInt64 = 0
    var greedyGathers: UInt64 = 0
    var protocolErrors: UInt64 = 0
}

public enum V2DistributedModelRunnerProfileHook {
    public static let enabled: Bool = ProcessInfo.processInfo.environment["TTDD_V3_SLOT_PROFILE"] == "1"
}

public struct V2RawL2Endpoint: Sendable {
    public let interface: String
    public let localMAC: [UInt8]
    public let peerMAC: [UInt8]
    public let localPort: UInt16
    public let peerPort: UInt16

    public init(
        interface: String,
        localMAC: [UInt8],
        peerMAC: [UInt8],
        localPort: UInt16,
        peerPort: UInt16
    ) {
        self.interface = interface
        self.localMAC = localMAC
        self.peerMAC = peerMAC
        self.localPort = localPort
        self.peerPort = peerPort
    }
}

public struct V2PolledRingStats: Equatable, Sendable {
    public let allreduces: UInt64
    public let broadcasts: UInt64
    public let greedyGathers: UInt64
    public let protocolErrors: UInt64
}

public enum V2PolledRingError: Error, Equatable, Sendable {
    case invalidEndpoint(String)
    case invalidRank(Int)
    case openFailed(status: Int32, systemError: Int32)
    case ringFailed(status: Int32)
}

/// Dedicated P-Core 1 userland-polled `MTLSharedEvent` + raw-L2 ring engine.
///
/// No `MTLSharedEventListener`/`notify` callback is used in the hot path.  The
/// C99 wrappers provide the ARM64 yield hint and acquire/release fences.  A
/// ring owns one next-link and one previous-link L2 channel; all ranks must
/// call a collective with the same step sequence.
public final class V2PolledRingEngine: @unchecked Sendable {
    public typealias MockBF16Reduce = (
        UnsafeMutablePointer<UInt16>, Int, UInt32
    ) -> Int32

    /// Env-gated per-collective timing (`TTDD_V2_MTP_PROFILE=1`) measured in
    /// `pollAndAllReduceBF16`: time spent waiting for the GPU event and time
    /// spent inside the raw-L2 AllReduce.
    private static let profileEnabled = ProcessInfo.processInfo.environment["TTDD_V2_MTP_PROFILE"] == "1"
    private static let slotProfilingEnabled = profileEnabled || V2DistributedModelRunnerProfileHook.enabled
    private static let ringTightSpin = ProcessInfo.processInfo.environment["TTDD_V3_RING_TIGHT"] == "1"
    private static let slotTightSpin = ProcessInfo.processInfo.environment["TTDD_V3_SLOT_TIGHT"] == "1"
    private static let pollSleepUs: UInt32 = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_POLL_SLEEP_US"], let v = UInt32(raw) {
            return min(v, 5_000)
        }
        return 0
    }()
    public private(set) var lastPollWaitMicroseconds: Double = 0
    public private(set) var lastCollectiveMicroseconds: Double = 0
    public private(set) var lastSlotPollWaitMicroseconds: Double = 0
    public private(set) var lastSlotResolveMicroseconds: Double = 0

    private let ring: OpaquePointer?
    private let mockReduce: MockBF16Reduce?

    private init(ring: OpaquePointer) {
        self.ring = ring
        self.mockReduce = nil
    }

    /// Test-only seam for event-poller correctness tests.  Production ring
    /// construction always uses `open(next:previous:rank:)`.
    public init(mockReduce: @escaping MockBF16Reduce) {
        self.ring = nil
        self.mockReduce = mockReduce
    }

    public static func open(
        next: V2RawL2Endpoint,
        previous: V2RawL2Endpoint,
        rank: Int
    ) throws -> V2PolledRingEngine {
        guard (0...3).contains(rank) else {
            throw V2PolledRingError.invalidRank(rank)
        }
        let nextChannel = try openChannel(next)
        let previousChannel: OpaquePointer
        do {
            previousChannel = try openChannel(previous)
        } catch {
            tb4DestroyChannel(nextChannel)
            throw error
        }
        var ring: OpaquePointer?
        let status = tb4RingWrap(
            nextChannel, previousChannel, UInt8(rank), &ring
        )
        guard status == 0, let ring else {
            tb4DestroyChannel(nextChannel)
            tb4DestroyChannel(previousChannel)
            throw V2PolledRingError.openFailed(status: status, systemError: tb4LastError())
        }
        return V2PolledRingEngine(ring: ring)
    }

    private static func openChannel(_ endpoint: V2RawL2Endpoint) throws -> OpaquePointer {
        guard !endpoint.interface.isEmpty,
              endpoint.localMAC.count == 6,
              endpoint.peerMAC.count == 6,
              endpoint.localPort != 0,
              endpoint.peerPort != 0
        else {
            throw V2PolledRingError.invalidEndpoint(endpoint.interface)
        }
        var channel: OpaquePointer?
        let status = endpoint.interface.withCString { interface in
            endpoint.localMAC.withUnsafeBufferPointer { local in
                endpoint.peerMAC.withUnsafeBufferPointer { peer in
                    guard let localBase = local.baseAddress,
                          let peerBase = peer.baseAddress
                    else { return Int32(-1) }
                    return tb4OpenL2(
                        interface, localBase, peerBase,
                        endpoint.localPort, endpoint.peerPort,
                        8_832, 1, 10_000, 8_800, 32, &channel
                    )
                }
            }
        }
        guard status == 0, let channel else {
            throw V2PolledRingError.openFailed(status: status, systemError: tb4LastError())
        }
        return channel
    }

    deinit {
        if let ring {
            tb4RingDestroy(ring)
        }
    }

    /// Temporarily pause the background helper spin thread (e.g. during
    /// single-frame M4.1 draft-hop benchmarks that never use it) to free its
    /// P-core from contention.
    public func setHelperPause(_ paused: Bool) {
        if let ring { tb4SetHelperPause(ring, paused ? 1 : 0) }
    }

    public func readStatistics() throws -> V2PolledRingStats {
        guard let ring else { throw V2PolledRingError.ringFailed(status: -1) }
        var raw = RawV2RingStats()
        let status = tb4RingGetStats(ring, &raw)
        guard status == 0 else { throw V2PolledRingError.ringFailed(status: status) }
        return V2PolledRingStats(
            allreduces: raw.allreduces,
            broadcasts: raw.broadcasts,
            greedyGathers: raw.greedyGathers,
            protocolErrors: raw.protocolErrors
        )
    }

    public var statistics: V2PolledRingStats {
        (try? readStatistics()) ?? V2PolledRingStats(
            allreduces: 0, broadcasts: 0, greedyGathers: 0, protocolErrors: 0
        )
    }

    /// Waits by reading `signaledValue`; there is no IOKit listener or callback
    /// in this path.  The release fence is before waking the GPU waiter.
    @inline(__always)
    public func pollAndAllReduceBF16(
        event: MTLSharedEvent,
        waitVal: UInt64,
        ptr: UnsafeMutablePointer<UInt16>,
        count: Int,
        seq: UInt32,
        onGpuReady: (() -> Void)? = nil,
        beforeRelease: (() -> Void)? = nil
    ) {
        let profile = Self.profileEnabled
        let waitStart = profile ? V2Trace.continuousTimeMicroseconds() : 0
        var spins = 0
        while event.signaledValue < waitVal {
            spins &+= 1
            if Self.pollSleepUs > 0 {
                if (spins & 15) == 0 { usleep(Self.pollSleepUs) }
            } else if !Self.ringTightSpin && (spins & 7) == 0 {
                tb4Yield()
            }
        }
        let readyAt = profile ? V2Trace.continuousTimeMicroseconds() : 0
        onGpuReady?()
        reduceReadyEvent(event: event, waitVal: waitVal, ptr: ptr, count: count, seq: seq, beforeRelease: beforeRelease)
        if profile {
            let doneAt = V2Trace.continuousTimeMicroseconds()
            lastPollWaitMicroseconds = readyAt - waitStart
            lastCollectiveMicroseconds = doneAt - readyAt
        }
    }

    /// Raw-L2 BF16 all-reduce without MTLSharedEvent synchronization.  Used by
    /// shared-memory flag polling paths where the caller already observed GPU
    /// stage completion and will publish its own release flag afterwards.
    public func allReduceOnlyBF16(
        ptr: UnsafeMutablePointer<UInt16>,
        count: Int,
        seq: UInt32
    ) {
        let profile = Self.profileEnabled
        let start = profile ? V2Trace.continuousTimeMicroseconds() : 0
        tb4AcquireFence()
        let status: Int32
        if let mockReduce {
            status = mockReduce(ptr, count, seq)
        } else if let ring {
            status = tb4AllReduceBF16(ring, ptr, count, seq)
        } else {
            status = -1
        }
        if status != 0 {
            fputs("TB4 raw-L2 AllReduce failed: status=\(status) count=\(count) seq=\(seq)\n", stderr)
            fflush(stderr)
        }
        precondition(status == 0, "TB4 raw-L2 AllReduce failed: status=\(status) count=\(count) seq=\(seq)")
        tb4ReleaseFence()
        if profile {
            let doneAt = V2Trace.continuousTimeMicroseconds()
            lastPollWaitMicroseconds = 0
            lastCollectiveMicroseconds = doneAt - start
        }
    }

    /// Paired raw-L2 BF16 all-reduce (`V3-IDEA-04`): reduces two disjoint BF16
    /// tensors (`ptrA[0..<countA]` and `ptrB[0..<countB]`) in a single 2-hop
    /// raw-L2 round via 3-segment `writev()` scatter-gather TX, preserving exact
    /// canonical 4-way FP32->BF16 reduction order for both tensors.
    public func allReducePairOnlyBF16(
        ptrA: UnsafeMutablePointer<UInt16>,
        countA: Int,
        ptrB: UnsafeMutablePointer<UInt16>,
        countB: Int,
        seq: UInt32
    ) {
        let profile = Self.profileEnabled
        let start = profile ? V2Trace.continuousTimeMicroseconds() : 0
        tb4AcquireFence()
        let status: Int32
        if let mockReduce {
            let stA = mockReduce(ptrA, countA, seq)
            status = (stA == 0) ? mockReduce(ptrB, countB, seq &+ 1) : stA
        } else if let ring {
            status = tb4AllReduceBF16Pair(ring, ptrA, countA, ptrB, countB, seq)
        } else {
            status = -1
        }
        if status != 0 {
            fputs("TB4 raw-L2 Paired AllReduce failed: status=\(status) countA=\(countA) countB=\(countB) seq=\(seq)\n", stderr)
            fflush(stderr)
        }
        precondition(status == 0, "TB4 raw-L2 Paired AllReduce failed: status=\(status) countA=\(countA) countB=\(countB) seq=\(seq)")
        tb4ReleaseFence()
        if profile {
            let doneAt = V2Trace.continuousTimeMicroseconds()
            lastPollWaitMicroseconds = 0
            lastCollectiveMicroseconds = doneAt - start
        }
    }

    public func waitRingPublishPumping(
        src: UnsafePointer<UInt32>,
        tag16: UInt32,
        count: Int,
        timeoutMs: UInt32,
        sleepUs: UInt32
    ) -> Int32 {
        tb4WaitRingPublishPump(ring, src, tag16, count, timeoutMs, sleepUs)
    }

    public func submitPipelinedAllReduceBF16(
        ptr: UnsafeMutablePointer<UInt16>,
        count: Int,
        seq: UInt32
    ) {
        tb4AcquireFence()
        let status: Int32
        if mockReduce != nil {
            status = 0
        } else if let ring {
            status = tb4AllReduceBF16PipeSubmit(ring, ptr, count, seq)
        } else {
            status = -1
        }
        precondition(status == 0, "TB4 raw-L2 Pipelined Submit failed: status=\(status) count=\(count) seq=\(seq)")
    }

    public func finishPipelinedAllReduceBF16(
        ptr: UnsafeMutablePointer<UInt16>,
        count: Int,
        seq: UInt32
    ) {
        let status: Int32
        if let mockReduce {
            status = mockReduce(ptr, count, seq)
        } else if let ring {
            status = tb4AllReduceBF16PipeFinish(ring, ptr, count, seq)
        } else {
            status = -1
        }
        precondition(status == 0, "TB4 raw-L2 Pipelined Finish failed: status=\(status) count=\(count) seq=\(seq)")
        tb4ReleaseFence()
    }

    /// Polls a generic slot handshake with the same C99 fence discipline as
    /// the ring path.  The resolver runs after acquire and before the release
    /// store that wakes the GPU waiter.
    public func pollAndResolveEvent(
        event: MTLSharedEvent,
        waitVal: UInt64,
        resolve: () -> Void
    ) {
        let profiling = V2PolledRingEngine.slotProfilingEnabled
        let t0 = profiling ? V2Trace.continuousTimeMicroseconds() : 0
        var spins = 0
        while event.signaledValue < waitVal {
            spins &+= 1
            if Self.pollSleepUs > 0 {
                if (spins & 15) == 0 { usleep(Self.pollSleepUs) }
            } else if !Self.slotTightSpin && (spins & 7) == 0 {
                tb4Yield()
            }
        }
        let t1 = profiling ? V2Trace.continuousTimeMicroseconds() : 0
        tb4AcquireFence()
        resolve()
        tb4ReleaseFence()
        event.signaledValue = waitVal &+ 1
        if profiling {
            let t2 = V2Trace.continuousTimeMicroseconds()
            lastSlotPollWaitMicroseconds = t1 - t0
            lastSlotResolveMicroseconds = t2 - t1
        }
    }

    /// Non-blocking selection between two independent wave events.  Returns
    /// `1` for wave A, `2` for wave B.  If both are ready, A has deterministic
    /// priority; the caller can alternate priority at the wave boundary.
    @discardableResult
    public func pollEitherAndAllReduceBF16(
        eventA: MTLSharedEvent,
        waitA: UInt64,
        ptrA: UnsafeMutablePointer<UInt16>,
        countA: Int,
        seqA: UInt32,
        eventB: MTLSharedEvent,
        waitB: UInt64,
        ptrB: UnsafeMutablePointer<UInt16>,
        countB: Int,
        seqB: UInt32
    ) -> UInt8 {
        var spins = 0
        while true {
            if eventA.signaledValue >= waitA {
                reduceReadyEvent(event: eventA, waitVal: waitA, ptr: ptrA, count: countA, seq: seqA)
                return 1
            } else if eventB.signaledValue >= waitB {
                reduceReadyEvent(event: eventB, waitVal: waitB, ptr: ptrB, count: countB, seq: seqB)
                return 2
            }
            spins &+= 1
            if (spins & 7) == 0 {
                tb4Yield()
            }
        }
    }

    @inline(__always)
    private func reduceReadyEvent(
        event: MTLSharedEvent,
        waitVal: UInt64,
        ptr: UnsafeMutablePointer<UInt16>,
        count: Int,
        seq: UInt32,
        beforeRelease: (() -> Void)? = nil
    ) {
        tb4AcquireFence()
        let status: Int32
        if let mockReduce {
            status = mockReduce(ptr, count, seq)
        } else if let ring {
            status = tb4AllReduceBF16(ring, ptr, count, seq)
        } else {
            status = -1
        }
        if status != 0 {
            fputs("TB4 raw-L2 AllReduce failed: status=\(status) count=\(count) seq=\(seq)\n", stderr)
            fflush(stderr)
        }
        precondition(status == 0, "TB4 raw-L2 AllReduce failed: status=\(status) count=\(count) seq=\(seq)")
        beforeRelease?()
        tb4ReleaseFence()
        event.signaledValue = waitVal &+ 1
    }

    /// Collective rare-token embedding broadcast.  All four ranks must call
    /// this with the same token sequence and owner rank.
    public func broadcastBF16(
        ptr: UnsafeMutablePointer<UInt16>,
        count: Int,
        seq: UInt32,
        ownerRank: UInt8
    ) throws {
        guard let ring else { throw V2PolledRingError.ringFailed(status: -1) }
        let status = tb4BroadcastBF16(ring, ptr, count, seq, ownerRank)
        guard status == 0 else { throw V2PolledRingError.ringFailed(status: status) }
    }

    /// 2-hop bidirectional raw-L2 all-gather of a compact fixed-size packet per
    /// rank (`packets` holds `4 * countPerRank` elements; on entry slot `rank`
    /// carries this rank's local data, on exit every rank's slot is filled).
    public func allGatherBF16(
        packets: UnsafeMutablePointer<UInt16>,
        countPerRank: Int,
        seq: UInt32
    ) throws {
        guard let ring else { throw V2PolledRingError.ringFailed(status: -1) }
        let status = tb4AllGatherBF16(ring, packets, countPerRank, seq)
        guard status == 0 else { throw V2PolledRingError.ringFailed(status: status) }
    }

    /// Distributes one `(maxLogit, globalTokenID)` record per rank and selects
    /// the global greedy token with lowest-ID tie breaking.  `localGlobalArgmax`
    /// must already include `rank * 65_536`.
    public func greedyArgmax(
        localMaxLogit: Float,
        localGlobalArgmax: UInt32,
        seq: UInt32
    ) throws -> (maxLogit: Float, globalArgmax: UInt32) {
        guard let ring else { throw V2PolledRingError.ringFailed(status: -1) }
        var maxLogit: Float = 0
        var globalArgmax: UInt32 = 0
        let status = tb4GreedyArgmax(
            ring, localMaxLogit, localGlobalArgmax, seq,
            &maxLogit, &globalArgmax
        )
        guard status == 0 else { throw V2PolledRingError.ringFailed(status: status) }
        return (maxLogit, globalArgmax)
    }

    /// CPU entry point for bit-exact BF16 tests; no network is involved.
    @inline(__always)
    public static func pollYield() {
        tb4Yield()
    }

    public static func bf16AddInplace(
        destination: UnsafeMutablePointer<UInt16>,
        source: UnsafePointer<UInt16>,
        count: Int
    ) {
        tb4BF16AddInplace(destination, source, count)
    }
}
