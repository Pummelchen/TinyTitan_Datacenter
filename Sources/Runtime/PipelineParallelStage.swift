import Foundation
import Core
import Transport

/// Plan V4 Stage 1: 4-stage Pipeline Parallelism topology (12 contiguous layers per node).
/// Eliminates 96 per-token L2 AllReduces (~76 ms/tok) in favor of 4 clockwise 20 KiB
/// `pipelineShift` hops (~1.56 ms/tok total, measured 391.9 us p50 per hop on node1-node4).
public struct PipelineStageAssignment: Equatable, Sendable {
    public static let totalLayers = 48
    public static let stagesCount = 4
    public static let layersPerStage = 12
    public static let residualElements = 10_240
    public static let residualBytesFP16 = 20_480

    public let rank: Rank
    public let layerRange: Range<Int>
    public let ownsEmbeddingAndPLE: Bool
    public let ownsLMHead: Bool

    public init(rank: Rank) {
        self.rank = rank
        let start = Int(rank.rawValue) * Self.layersPerStage
        self.layerRange = start..<(start + Self.layersPerStage)
        self.ownsEmbeddingAndPLE = (rank.rawValue == 0)
        self.ownsLMHead = (rank.rawValue == 3)
    }
}

public protocol PipelineStageLayerExecuting {
    /// Executes all 12 local layers for `streamIndex` at `position` on `residual` (10,240 FP16)
    /// with zero cross-node collectives.
    func executeLocalStage(
        streamIndex: Int,
        position: Int,
        residual: [Float16]
    ) throws -> [Float16]
}

/// 4-stream pipelined decode scheduler over `BidirectionalRingTransport.pipelineShift`.
/// On every tick, all 4 nodes execute their 12-layer stage concurrently for 4 active streams,
/// then perform a single 1-hop clockwise 20 KiB residual shift (`rank -> (rank + 1) % 4`).
public final class PipelineParallelCoordinator {
    public let assignment: PipelineStageAssignment
    private let transport: BidirectionalRingTransport
    private let executor: any PipelineStageLayerExecuting
    private var sendBuffer: [UInt16]
    private var recvBuffer: [UInt16]

    public init(
        rank: Rank,
        transport: BidirectionalRingTransport,
        executor: any PipelineStageLayerExecuting
    ) {
        self.assignment = PipelineStageAssignment(rank: rank)
        self.transport = transport
        self.executor = executor
        self.sendBuffer = [UInt16](repeating: 0, count: PipelineStageAssignment.residualElements)
        self.recvBuffer = [UInt16](repeating: 0, count: PipelineStageAssignment.residualElements)
    }

    /// Executes one pipelined tick: local 12-layer stage compute followed by 1-hop clockwise
    /// 20 KiB residual shift over TB4Net L2. Returns the residual received from `prev` rank.
    public func executeTick(
        streamIndex: Int,
        position: Int,
        inputResidual: [Float16],
        tickID: UInt8
    ) throws -> [Float16] {
        let outputResidual = try executor.executeLocalStage(
            streamIndex: streamIndex,
            position: position,
            residual: inputResidual
        )
        for i in 0..<PipelineStageAssignment.residualElements {
            sendBuffer[i] = outputResidual[i].bitPattern
        }
        try sendBuffer.withUnsafeBytes { sRaw in
            try recvBuffer.withUnsafeMutableBytes { rRaw in
                guard let sRawBase = sRaw.baseAddress, let rRawBase = rRaw.baseAddress else {
                    throw TransportError.invalidElementCount(0)
                }
                try transport.pipelineShift(
                    send: sRawBase,
                    recv: rRawBase,
                    byteCount: PipelineStageAssignment.residualBytesFP16,
                    layer: tickID
                )
            }
        }
        return recvBuffer.map { Float16(bitPattern: $0) }
    }
}
